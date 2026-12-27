//! Bounded decoding: the guard both image pipelines go through before they are allowed to
//! allocate a pixel buffer, and the watchdog every media decode runs under.
//!
//! # Why this exists
//!
//! `image::load_from_memory` — what both preprocessors called before this module — parses the
//! header and then decodes straight into a buffer sized by whatever that header declared. The
//! request path's only ceiling is
//! [`DEFAULT_MAX_MEDIA_PAYLOAD_BYTES`](text_embeddings_backend_core::DEFAULT_MAX_MEDIA_PAYLOAD_BYTES),
//! which bounds the *compressed* payload and therefore bounds nothing at all about the decode:
//! compression ratio is the attacker's free variable.
//!
//! Three separate things had to be bounded, and only the first is what people mean by
//! "decompression bomb":
//!
//! 1. **The decoded image.** A solid-colour 12000x12000 PNG is 0.42 MiB on the wire. Measured
//!    against the unmodified server it returned `200 OK` in 888 ms (OmniDeBERTa) / 1581 ms
//!    (EmbeddingGemma 2) having moved peak RSS by 822 MB / 847 MB — a ~1940x amplification.
//!    `image` does carry a 512 MiB default `max_alloc`, so this was bounded, just not usefully:
//!    half a gigabyte per request, and the refusal above it came back as a *backend* error.
//!
//! 2. **The resize intermediate, which the pixel count does not bound.** Both pipelines resize
//!    with a two-pass separable kernel whose first pass allocates
//!    `source_height * target_width * channels`. That depends on one source *side*, not on the
//!    source area. A `1 x 4_000_000` PNG is **15.6 KiB**, has 4 Mpx — nothing a pixel-count
//!    ceiling would stop, and far under `image`'s `max_alloc` — and drives OmniDeBERTa's
//!    intermediate to `4_000_000 * 256 * 3` = 3.07 GB. Measured against the unmodified server:
//!    `200 OK` in 34.4 s with peak RSS +3024 MB, i.e. **200_000x** amplification, and it scales
//!    linearly in the declared height. This is why [`MAX_MEDIA_IMAGE_SIDE`] exists and why it, not
//!    the pixel ceiling, is the load-bearing limit.
//!
//! 3. **Time.** Size limits bound work, not latency, and media decode runs on the *single*
//!    backend thread — the one that also serves text `/embed` — so one slow decode is
//!    head-of-line blocking for everything. See [`run_guarded`].
//!
//! # The ordering
//!
//! `backends/core`'s media seam is built on "declaration -> budget -> bytes": a token budget is
//! not *expressible* in terms of decoded content, because the type it is computed from
//! (`MediaDeclaration`) holds no bytes. This module extends that one step further in, to the
//! bytes themselves: [`probe_dimensions`] reads only the header, so a shape is admitted before a
//! pixel buffer exists, and [`decode_rgb8`] cannot be called without having gone through it.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::{fmt, thread};

use image::{ImageReader, Limits};
use text_embeddings_backend_core::{
    check_image_decode_limits, MediaDecodeError, MAX_ABANDONED_MEDIA_DECODES,
    MAX_MEDIA_IMAGE_DECODE_BYTES, MAX_MEDIA_IMAGE_SIDE, MEDIA_DECODE_TIMEOUT,
};

/// Why decoding an image payload failed.
#[derive(Debug)]
pub enum DecodeError {
    /// The bytes are not a decodable image: wrong magic, truncated, corrupt.
    Decode(image::ImageError),
    /// The header is readable and describes something this server will not decode.
    Limit(MediaDecodeError),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecodeError::Decode(e) => write!(f, "image decode failed: {e}"),
            DecodeError::Limit(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for DecodeError {}

impl From<image::ImageError> for DecodeError {
    fn from(e: image::ImageError) -> Self {
        DecodeError::Decode(e)
    }
}

impl From<MediaDecodeError> for DecodeError {
    fn from(e: MediaDecodeError) -> Self {
        DecodeError::Limit(e)
    }
}

/// Read `(width, height)` out of the payload's header, decoding no pixels.
///
/// `ImageReader::into_dimensions` constructs the format's decoder and asks it for its dimensions;
/// for every codec compiled in here (PNG, JPEG, WebP) that is a header parse and no pixel buffer
/// is allocated, which is why the probe is deliberately run with no limits at all: the limits are
/// what this function's *result* is used to decide, and borrowing the decoder's own
/// `LimitError` here would replace a message naming the offending dimensions with a bare "memory
/// limit exceeded".
///
/// Fails only if the bytes are not a recognisable image.
pub fn probe_dimensions(bytes: &[u8]) -> Result<(u32, u32), DecodeError> {
    let mut reader = guessed_reader(bytes)?;
    reader.no_limits();
    Ok(reader.into_dimensions()?)
}

/// `ImageReader` over the payload with its format sniffed from the magic bytes.
///
/// `with_guessed_format` reports an `io::Error` (it can fail only on a read from the cursor, which
/// cannot fail here); `image` wraps such a thing as `ImageError::IoError`, so that is what it is
/// reported as rather than inventing a third error shape for an unreachable case.
fn guessed_reader(bytes: &[u8]) -> Result<ImageReader<std::io::Cursor<&[u8]>>, DecodeError> {
    ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| DecodeError::Decode(image::ImageError::IoError(e)))
}

/// Decode `bytes` to RGB8, refusing anything outside the decode limits *before* allocating.
///
/// Equivalent to the `image::load_from_memory(bytes)?.to_rgb8()` both preprocessors used to call,
/// and bit-identical to it for every payload it admits — same format guess, same decoder, same
/// `DynamicImage -> Rgb8` conversion — with three changes:
///
/// * the header's dimensions are checked against [`check_image_decode_limits`] first;
/// * the decoder is handed [`MAX_MEDIA_IMAGE_DECODE_BYTES`] and [`MAX_MEDIA_IMAGE_SIDE`] as its
///   own limits instead of `image`'s 512 MiB default, which catches a file whose colour type is
///   wider than the RGB8 the pipeline wants (a 16-bit RGBA PNG asks for eight bytes per pixel);
/// * `into_rgb8` replaces `to_rgb8`, which is the same conversion with the already-RGB8 case
///   returning the buffer instead of cloning it. That alone halves peak memory for the common
///   case: the 12000x12000 measurement above was 822 MB of RSS for a 412 MiB image precisely
///   because it was held twice.
pub fn decode_rgb8(bytes: &[u8]) -> Result<image::RgbImage, DecodeError> {
    let (width, height) = probe_dimensions(bytes)?;
    check_image_decode_limits(width, height)?;

    let mut reader = guessed_reader(bytes)?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_MEDIA_IMAGE_SIDE);
    limits.max_image_height = Some(MAX_MEDIA_IMAGE_SIDE);
    limits.max_alloc = Some(MAX_MEDIA_IMAGE_DECODE_BYTES);
    reader.limits(limits);
    Ok(reader.decode()?.into_rgb8())
}

/// Decodes that timed out and whose worker has not finished yet.
///
/// Not a count of decodes *in progress*: a decode nobody has given up on is not accounted for at
/// all. Bounding concurrency here would be the wrong knob — the media path is already serialised by
/// the single backend thread — and would let one slow payload refuse the requests behind it.
static ABANDONED_DECODES: AtomicUsize = AtomicUsize::new(0);

/// Where abandoned decodes are counted. Process-wide in production; the tests pass their own, so
/// exercising the cap cannot starve the other tests in the binary — they share one process.
type Abandoned = &'static AtomicUsize;

/// Run one decode-and-preprocess under [`MEDIA_DECODE_TIMEOUT`].
///
/// # Why a thread and not a deadline inside the loop
///
/// Neither `image` nor `hound` exposes an interruption point, so a decode cannot be asked to stop;
/// the only way to stop *waiting* for one is to not be the thread running it. `work` therefore runs
/// on its own thread and the caller waits on a rendezvous channel. On timeout the request is failed
/// and the worker is left to finish and drop its own buffers — abandoned, not cancelled.
///
/// That is the correct trade for the caller (this runs on the single backend thread: a stalled
/// decode stalls text `/embed` too) but it means a timeout leaves work resident, so
/// [`MAX_ABANDONED_MEDIA_DECODES`] bounds how much of it can accumulate.
///
/// # The accounting
///
/// The channel has **no buffer**, so `send` succeeds if and only if the waiter actually received
/// the value. That makes "was this decode abandoned?" a fact the worker reads off its own `send`
/// rather than a flag two threads have to agree about. The waiter increments the count in the
/// timeout branch, *before* returning and therefore before the receiver it still owns is dropped;
/// the worker's `send` cannot fail until that drop, so the decrement is strictly ordered after the
/// increment and the count cannot underflow.
///
/// A worker panic drops the sender without ever sending, which the waiter sees as a disconnect and
/// reports as a failed decode rather than letting the panic take the backend thread down with it.
pub fn run_guarded<T, F>(kind: &'static str, work: F) -> Result<T, MediaDecodeError>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    run_guarded_for(kind, MEDIA_DECODE_TIMEOUT, &ABANDONED_DECODES, work)
}

/// [`run_guarded`] with an explicit deadline and counter, so the timeout and cap paths can be
/// exercised without a ten second test and without the tests fighting over one global.
fn run_guarded_for<T, F>(
    kind: &'static str,
    timeout: std::time::Duration,
    abandoned: Abandoned,
    work: F,
) -> Result<T, MediaDecodeError>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    let stale = abandoned.load(Ordering::SeqCst);
    if stale >= MAX_ABANDONED_MEDIA_DECODES {
        return Err(MediaDecodeError::TooBusy {
            abandoned: stale,
            limit: MAX_ABANDONED_MEDIA_DECODES,
        });
    }

    // Rendezvous, not a one-slot buffer: see "The accounting" above.
    let (sender, receiver) = mpsc::sync_channel::<T>(0);
    let spawned = thread::Builder::new()
        .name(format!("tei-media-{kind}"))
        .spawn(move || {
            let out = work();
            if sender.send(out).is_err() {
                // The waiter gave up and dropped the receiver, so this decode was abandoned and has
                // now drained. Its buffers are dropped here, on this thread, which is the point.
                abandoned.fetch_sub(1, Ordering::SeqCst);
            }
        });

    if spawned.is_err() {
        return Err(MediaDecodeError::DecoderFailed { kind });
    }

    match receiver.recv_timeout(timeout) {
        Ok(out) => Ok(out),
        Err(mpsc::RecvTimeoutError::Timeout) => {
            abandoned.fetch_add(1, Ordering::SeqCst);
            Err(MediaDecodeError::Timeout {
                kind,
                timeout_ms: timeout.as_millis() as u64,
            })
        }
        // The worker panicked: it dropped the sender without reaching `send`, so there is nothing
        // to account for. Its panic message is already on the log.
        Err(mpsc::RecvTimeoutError::Disconnected) => Err(MediaDecodeError::DecoderFailed { kind }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// Encode a solid `w x h` RGB PNG. Solid colour is the point: it is what makes a bomb small.
    pub(crate) fn solid_png(w: u32, h: u32) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        image::RgbImage::from_pixel(w, h, image::Rgb([7, 11, 13]))
            .write_to(&mut out, image::ImageFormat::Png)
            .expect("encode png");
        out.into_inner()
    }

    /// A PNG whose `IHDR` declares `w x h` but whose `IDAT` is a few bytes of nothing.
    ///
    /// This is how a header-only bomb is built: no encoder has to materialise the pixels, so the
    /// file is tens of bytes for any dimensions that fit in the header's `u32` fields. The decode
    /// limits have to fire on the *header*, which is what makes this a 4xx rather than an attempt
    /// to allocate and fail.
    pub(crate) fn png_claiming(w: u32, h: u32) -> Vec<u8> {
        fn chunk(tag: &[u8; 4], data: &[u8]) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            out.extend_from_slice(tag);
            out.extend_from_slice(data);
            out.extend_from_slice(&crc32(tag, data).to_be_bytes());
            out
        }
        fn crc32(tag: &[u8; 4], data: &[u8]) -> u32 {
            let mut table = [0u32; 256];
            for (i, slot) in table.iter_mut().enumerate() {
                let mut c = i as u32;
                for _ in 0..8 {
                    c = if c & 1 != 0 {
                        0xEDB8_8320 ^ (c >> 1)
                    } else {
                        c >> 1
                    };
                }
                *slot = c;
            }
            let mut c = 0xFFFF_FFFFu32;
            for &b in tag.iter().chain(data.iter()) {
                c = table[((c ^ u32::from(b)) & 0xFF) as usize] ^ (c >> 8);
            }
            c ^ 0xFFFF_FFFF
        }

        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&w.to_be_bytes());
        ihdr.extend_from_slice(&h.to_be_bytes());
        // 8-bit, colour type 2 (truecolour), no interlace.
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);

        let mut out = Vec::new();
        out.extend_from_slice(&[0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1A, b'\n']);
        out.extend_from_slice(&chunk(b"IHDR", &ihdr));
        // A valid zlib stream of a handful of zero bytes: enough that the decoder starts work.
        out.extend_from_slice(&chunk(
            b"IDAT",
            &[0x78, 0x9C, 0x63, 0x60, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01],
        ));
        out.extend_from_slice(&chunk(b"IEND", &[]));
        out
    }

    #[test]
    fn a_small_png_round_trips_through_the_guard() {
        let png = solid_png(7, 5);
        let img = decode_rgb8(&png).expect("7x5 decodes");
        assert_eq!((img.width(), img.height()), (7, 5));
        assert_eq!(probe_dimensions(&png).unwrap(), (7, 5));
    }

    /// The header-only bomb: 12000x12000 is 412 MiB of RGB8 and this file is ~90 bytes.
    #[test]
    fn a_header_bomb_is_refused_on_its_declared_pixels() {
        let png = png_claiming(12_000, 12_000);
        assert!(
            png.len() < 200,
            "the bomb should be tiny, got {}",
            png.len()
        );
        match decode_rgb8(&png) {
            Err(DecodeError::Limit(MediaDecodeError::TooManyPixels { pixels, .. })) => {
                assert_eq!(pixels, 144_000_000);
            }
            other => panic!("expected a pixel-ceiling refusal, got {other:?}"),
        }
    }

    /// A single huge side is refused even though the pixel count alone would admit it. This is the
    /// `1 x 4_000_000` strip that drove the resize intermediate to 3 GB.
    #[test]
    fn a_strip_is_refused_on_its_side_even_though_its_area_is_small() {
        let png = png_claiming(1, 4_000_000);
        // The area a pixel-count ceiling would see is 4 Mpx — comfortably admissible. Only the
        // side ceiling stops this.
        const _: () = assert!(4_000_000 < text_embeddings_backend_core::MAX_MEDIA_IMAGE_PIXELS);
        match decode_rgb8(&png) {
            Err(DecodeError::Limit(MediaDecodeError::SideTooLarge { height, limit, .. })) => {
                assert_eq!(height, 4_000_000);
                assert_eq!(limit, MAX_MEDIA_IMAGE_SIDE);
            }
            other => panic!("expected a side refusal, got {other:?}"),
        }
    }

    #[test]
    fn the_largest_admissible_square_is_admitted_by_the_checks() {
        // 9459x9459 = 89_472_681 px, just under the ceiling; 9460x9460 = 89_491_600 is just over.
        assert!(check_image_decode_limits(9_459, 9_459).is_ok());
        assert!(check_image_decode_limits(9_460, 9_460).is_err());
        // And a side at the ceiling with a short other side is fine.
        assert!(check_image_decode_limits(MAX_MEDIA_IMAGE_SIDE, 5_000).is_ok());
        assert!(check_image_decode_limits(MAX_MEDIA_IMAGE_SIDE + 1, 1).is_err());
    }

    #[test]
    fn a_zero_dimension_is_refused() {
        assert!(matches!(
            check_image_decode_limits(0, 10),
            Err(MediaDecodeError::EmptyImage { .. })
        ));
    }

    #[test]
    fn wrong_magic_bytes_are_a_decode_error_not_a_limit_error() {
        assert!(matches!(
            decode_rgb8(b"this is not an image at all"),
            Err(DecodeError::Decode(_))
        ));
    }

    #[test]
    fn a_truncated_png_is_a_decode_error() {
        let png = solid_png(64, 64);
        let cut = &png[..png.len() / 3];
        // The header survives, so the probe succeeds and the limits pass; the pixels do not.
        assert_eq!(probe_dimensions(cut).unwrap(), (64, 64));
        assert!(matches!(decode_rgb8(cut), Err(DecodeError::Decode(_))));
    }

    /// An empty payload has no header to probe.
    #[test]
    fn an_empty_payload_is_a_decode_error() {
        assert!(matches!(decode_rgb8(&[]), Err(DecodeError::Decode(_))));
    }

    #[test]
    fn the_guard_returns_the_workers_value() {
        assert_eq!(run_guarded("test", || 1 + 1), Ok(2));
        // A decode nobody gave up on is not accounted for at all, which is what keeps a slow
        // payload from being able to refuse the ones behind it.
        assert_eq!(ABANDONED_DECODES.load(Ordering::SeqCst), 0);
    }

    /// The whole point of the watchdog: a decode that does not finish is a refusal, not a hang.
    #[test]
    fn a_slow_worker_times_out_instead_of_blocking_the_caller() {
        static ABANDONED: AtomicUsize = AtomicUsize::new(0);
        let started = std::time::Instant::now();
        let out = run_guarded_for(
            "test",
            std::time::Duration::from_millis(50),
            &ABANDONED,
            || {
                std::thread::sleep(std::time::Duration::from_millis(600));
                9u8
            },
        );
        match out {
            Err(MediaDecodeError::Timeout { timeout_ms, .. }) => assert_eq!(timeout_ms, 50),
            other => panic!("expected a timeout, got {other:?}"),
        }
        assert!(
            started.elapsed() < std::time::Duration::from_millis(400),
            "the caller waited for the worker instead of timing out: {:?}",
            started.elapsed()
        );
        // The abandoned worker is counted until it genuinely finishes, which is what bounds how
        // much abandoned work can pile up.
        assert_eq!(ABANDONED.load(Ordering::SeqCst), 1);
        std::thread::sleep(std::time::Duration::from_millis(1_500));
        assert_eq!(ABANDONED.load(Ordering::SeqCst), 0);
    }

    /// Past the cap, a payload is refused rather than spawning another decoder. Four abandoned
    /// decoders is the state a client reaches by repeatedly sending whatever times out.
    #[test]
    fn the_abandoned_cap_refuses_rather_than_piling_up() {
        static ABANDONED: AtomicUsize = AtomicUsize::new(0);
        for _ in 0..MAX_ABANDONED_MEDIA_DECODES {
            let out = run_guarded_for(
                "test",
                std::time::Duration::from_millis(20),
                &ABANDONED,
                || std::thread::sleep(std::time::Duration::from_millis(900)),
            );
            assert!(matches!(out, Err(MediaDecodeError::Timeout { .. })));
        }
        assert_eq!(
            ABANDONED.load(Ordering::SeqCst),
            MAX_ABANDONED_MEDIA_DECODES
        );
        assert!(matches!(
            run_guarded_for("test", std::time::Duration::from_millis(20), &ABANDONED, || 1u8),
            Err(MediaDecodeError::TooBusy { limit, .. }) if limit == MAX_ABANDONED_MEDIA_DECODES
        ));
        // Once the abandoned decoders drain, the path is open again.
        std::thread::sleep(std::time::Duration::from_millis(2_000));
        assert_eq!(ABANDONED.load(Ordering::SeqCst), 0);
        assert_eq!(
            run_guarded_for(
                "test",
                std::time::Duration::from_millis(500),
                &ABANDONED,
                || 1u8
            ),
            Ok(1u8)
        );
    }

    #[test]
    fn a_panicking_worker_does_not_reach_the_caller_as_a_panic() {
        let out = run_guarded("test", || -> u8 { panic!("worker exploded") });
        assert!(matches!(out, Err(MediaDecodeError::DecoderFailed { .. })));
        assert_eq!(ABANDONED_DECODES.load(Ordering::SeqCst), 0);
    }
}
