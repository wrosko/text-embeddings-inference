//! Non-text ("media") input seam.
//!
//! TEI carries `Vec<u32>` token ids end to end. This module is the additive seam that lets a
//! payload that is *not* text — an image, an audio clip — reach a [`crate::Backend`] without
//! being tokenized first. Nothing here encodes anything: it carries still-encoded bytes plus the
//! number of placeholder tokens those bytes will occupy once a backend turns them into one.
//!
//! # The count is exact for this family of models
//!
//! An earlier revision of this seam computed an *upper bound* and documented that conflating it
//! with the exact count would desync the splice. For the OmniDeBERTa graphs there is no such
//! problem: both counts are exactly computable before a single byte is decoded.
//!
//! * **Image.** The processor resizes to a fixed `image_size x image_size` square (aspect ratio is
//!   *not* preserved), so the patch count is `(image_size / patch_size)^2` — **256** at the
//!   shipped 256/16 — whatever resolution the client uploads. See [`IMAGE_PATCH_TOKENS`].
//! * **Audio.** The frame count follows from the sample count
//!   ([`audio_frames_for_samples`]) and the token count from two stride-2 / kernel-3 / pad-1
//!   convolutions over it ([`audio_tokens_for_frames`]). Both are closed-form in the declared
//!   duration.
//!
//! Each is then wrapped in [`MEDIA_WRAPPER_TOKENS`] framing tokens
//! (`[CLS] [EMBED] [BO*] ... [/*] [SEP]`), giving 261 ids for one 256x256 image and 55 for a
//! 2.00 s 16 kHz clip — both verified against the real HF processor.
//!
//! The one place a declaration can still lie is audio duration: a client may declare 1 s and send
//! 60 s. Admission charges the declared duration; a backend that decodes the payload recomputes
//! the real count and must refuse anything that exceeds what it was admitted for. See
//! [`MediaItem::admitted_tokens`].
//!
//! # Ordering rule
//!
//! The count is computed before anything is decoded. A 100 MB upload has to be refused before
//! anything allocates a decoder for it. The types enforce that rather than relying on a comment:
//!
//! * [`MediaDeclaration`] holds no bytes at all. It is the only input to [`media_token_budget`],
//!   so the budget is *not expressible* in terms of decoded content.
//! * [`MediaItem`] holds bytes, and is only constructible from a [`MediaDeclaration`] — i.e.
//!   after a budget has already been computed and granted.
//!
//! So the call order on the request path is always: declarations -> budget -> bytes -> backend.

use crate::BackendError;
use thiserror::Error;

/// `image_size` from `config.json` / `processor_config.json`'s fixed square resize.
pub const IMAGE_SIZE: usize = 256;

/// `patch_size` from `config.json`.
pub const PATCH_SIZE: usize = 16;

/// Placeholder tokens one image occupies: `(image_size / patch_size)^2`.
///
/// Exact, not a bound: the processor resizes every image to a fixed square, so a 100x100 and a
/// 4000x3000 upload both cost exactly this. A backend whose `config.json` implies a different
/// geometry must refuse to serve media rather than splice at the wrong length — see
/// `OrtBackend::new`.
pub const IMAGE_PATCH_TOKENS: usize = (IMAGE_SIZE / PATCH_SIZE) * (IMAGE_SIZE / PATCH_SIZE);

/// Framing tokens around any media run: `[CLS] [EMBED] [BO*] ... [/*] [SEP]`.
pub const MEDIA_WRAPPER_TOKENS: usize = 5;

/// The only sample rate the audio front end accepts.
pub const AUDIO_SAMPLING_RATE: u64 = 16_000;

/// Analysis window, in samples (20 ms at 16 kHz).
pub const AUDIO_FRAME_LENGTH: u64 = 320;

/// Hop, in samples (10 ms at 16 kHz).
pub const AUDIO_HOP_LENGTH: u64 = 160;

/// Number of stride-2 / kernel-3 / pad-1 convolution layers in the audio front end ("SSCP").
pub const AUDIO_SSCP_CONV_LAYERS: u32 = 2;

/// Default ceiling on the declared size of a single media payload (32 MiB).
///
/// Checked against the *declared* size, before any base64 decode.
pub const DEFAULT_MAX_MEDIA_PAYLOAD_BYTES: usize = 32 * 1024 * 1024;

/// Media items allowed in one request.
///
/// One, for now. `pixel_values` is `[images, 3, H, W]` while `input_ids` is `[batch, length]`:
/// the two axes agree only while there is exactly one media item per sequence. Several images in
/// *one* sequence, or several sequences each with their own image, both need a splice policy this
/// seam does not yet define, so a multi-item request is refused with
/// [`MediaBudgetError::TooManyItems`] instead of being silently mis-spliced.
pub const MAX_MEDIA_ITEMS_PER_REQUEST: usize = 1;

/// Mel frames produced for `n_samples` input samples.
///
/// The feature extractor right-pads to at least `frame_length + 1 - frame_length/2` samples, then
/// left-pads by `frame_length / 2` and unfolds with window `frame_length + 1` and hop
/// `hop_length`:
/// `floor((n_samples + hop - (frame_length + 1)) / hop) + 1`.
///
/// Verified: 32000 samples (2.00 s @ 16 kHz) -> 199 frames.
pub const fn audio_frames_for_samples(n_samples: u64) -> u64 {
    let min_len = AUDIO_FRAME_LENGTH + 1 - AUDIO_FRAME_LENGTH / 2;
    let n = if n_samples < min_len {
        min_len
    } else {
        n_samples
    };
    let padded = n + AUDIO_FRAME_LENGTH / 2;
    if padded < AUDIO_FRAME_LENGTH + 1 {
        return 0;
    }
    (padded - (AUDIO_FRAME_LENGTH + 1)) / AUDIO_HOP_LENGTH + 1
}

/// Output length of one stride-2 / kernel-3 / pad-1 convolution over `len` frames.
///
/// `floor((len + 2*1 - 3) / 2) + 1`, i.e. `ceil(len / 2)` for `len >= 1`.
pub const fn sscp_conv_out_len(len: u64) -> u64 {
    if len == 0 {
        0
    } else {
        (len - 1) / 2 + 1
    }
}

/// Audio placeholder tokens for `n_frames` mel frames: the SSCP reduction, applied twice.
///
/// Verified: 199 frames -> 100 -> 50 tokens.
pub const fn audio_tokens_for_frames(n_frames: u64) -> u64 {
    let mut len = n_frames;
    let mut layer = 0;
    while layer < AUDIO_SSCP_CONV_LAYERS {
        len = sscp_conv_out_len(len);
        layer += 1;
    }
    len
}

/// What kind of payload this is, and the one piece of metadata its token count depends on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    /// An image. Costs [`IMAGE_PATCH_TOKENS`] placeholder tokens at any resolution.
    Image,
    /// An audio clip of a client-declared duration.
    Audio { duration_ms: u64 },
}

impl MediaKind {
    /// Placeholder tokens the media run itself occupies, framing excluded.
    ///
    /// Pure, total, and computable without touching a single byte of payload.
    pub fn placeholder_tokens(&self) -> usize {
        match self {
            MediaKind::Image => IMAGE_PATCH_TOKENS,
            MediaKind::Audio { duration_ms } => {
                // Saturating throughout: a hostile client may declare `u64::MAX` milliseconds and
                // must get `OverBudget`, not a panic or a wrap.
                let samples = duration_ms
                    .saturating_mul(AUDIO_SAMPLING_RATE)
                    .saturating_div(1_000);
                let frames = audio_frames_for_samples(samples);
                usize::try_from(audio_tokens_for_frames(frames)).unwrap_or(usize::MAX)
            }
        }
    }

    /// Total sequence length this payload produces, framing included.
    ///
    /// This is the number charged against `--max-batch-tokens`, and — because it is exact rather
    /// than a bound — also the `input_ids` length the backend will build.
    pub fn sequence_tokens(&self) -> usize {
        self.placeholder_tokens()
            .saturating_add(MEDIA_WRAPPER_TOKENS)
    }

    /// `"image"` / `"audio"`, for error messages and metrics labels.
    pub fn as_str(&self) -> &'static str {
        match self {
            MediaKind::Image => "image",
            MediaKind::Audio { .. } => "audio",
        }
    }
}

/// A payload as the client *describes* it, before any of it is read.
///
/// Deliberately byte-free: this is the only thing [`media_token_budget`] is allowed to see, which
/// is what keeps "refuse a 100 MB upload on its declared size" from degrading into "refuse it
/// after decoding 100 MB".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaDeclaration {
    pub kind: MediaKind,
    /// Size the client declared: the length of an inline base64 blob, or an explicit `size_bytes`
    /// field for a payload the server would fetch.
    pub declared_bytes: usize,
}

impl MediaDeclaration {
    pub fn image(declared_bytes: usize) -> Self {
        Self {
            kind: MediaKind::Image,
            declared_bytes,
        }
    }

    pub fn audio(duration_ms: u64, declared_bytes: usize) -> Self {
        Self {
            kind: MediaKind::Audio { duration_ms },
            declared_bytes,
        }
    }
}

/// Why a media batch was refused before it was ever decoded.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum MediaBudgetError {
    #[error("`inputs` cannot be empty")]
    Empty,
    #[error(
        "this build accepts at most {limit} media item(s) per request, got {got}: `pixel_values` \
         is indexed by image while `input_ids` is indexed by sequence, and the two only agree \
         while there is one media item per sequence"
    )]
    TooManyItems { got: usize, limit: usize },
    #[error(
        "media payload at index {index} declares {declared_bytes} bytes, which exceeds the \
         maximum media payload size of {limit} bytes"
    )]
    PayloadTooLarge {
        index: usize,
        declared_bytes: usize,
        limit: usize,
    },
    #[error(
        "media batch needs {needed} tokens, which exceeds `--max-batch-tokens` \
         ({max_batch_tokens})"
    )]
    OverBudget {
        needed: usize,
        max_batch_tokens: usize,
    },
}

/// Tokens a batch of declared media payloads will occupy.
///
/// Checks, in this order and *before* any payload is read:
///
/// 1. the batch is non-empty;
/// 2. it holds at most [`MAX_MEDIA_ITEMS_PER_REQUEST`] items;
/// 3. no single payload declares more than `max_payload_bytes` — the cheap guard that stops a
///    100 MB upload at the door;
/// 4. the summed sequence length fits in `max_batch_tokens`.
///
/// Returns that summed length, i.e. what the batch costs against `max_batch_tokens`. For images
/// it is exact by construction; for audio it is exact in the *declared* duration, which a backend
/// must verify against the decoded payload.
pub fn media_token_budget(
    declarations: &[MediaDeclaration],
    max_batch_tokens: usize,
    max_payload_bytes: usize,
) -> Result<usize, MediaBudgetError> {
    if declarations.is_empty() {
        return Err(MediaBudgetError::Empty);
    }

    if declarations.len() > MAX_MEDIA_ITEMS_PER_REQUEST {
        return Err(MediaBudgetError::TooManyItems {
            got: declarations.len(),
            limit: MAX_MEDIA_ITEMS_PER_REQUEST,
        });
    }

    // Step 1: size, from the declaration alone. Nothing is decoded or fetched yet.
    for (index, declaration) in declarations.iter().enumerate() {
        if declaration.declared_bytes > max_payload_bytes {
            return Err(MediaBudgetError::PayloadTooLarge {
                index,
                declared_bytes: declaration.declared_bytes,
                limit: max_payload_bytes,
            });
        }
    }

    // Step 2: the token count, also from the declaration alone.
    let mut needed: usize = 0;
    for declaration in declarations {
        needed = needed.saturating_add(declaration.kind.sequence_tokens());
    }

    if needed > max_batch_tokens {
        return Err(MediaBudgetError::OverBudget {
            needed,
            max_batch_tokens,
        });
    }

    Ok(needed)
}

/// One media payload on its way to a backend: still-encoded bytes, plus the token count already
/// granted to it.
///
/// Construct only through [`MediaItem::new`], which takes a [`MediaDeclaration`] — the bytes
/// cannot be attached to a count that was not computed from a declaration first.
#[derive(Debug, Clone)]
pub struct MediaItem {
    pub kind: MediaKind,
    /// Declared MIME type, e.g. `image/png`. Advisory: a backend is expected to sniff.
    pub mime_type: String,
    /// Raw, **still-encoded** payload. Decoding happens inside the backend, never on the request
    /// path before the budget is checked.
    pub data: Vec<u8>,
    /// Sequence length this item was *admitted* for, from [`MediaKind::sequence_tokens`].
    ///
    /// For an image this is also the splice length, exactly. For audio it is the splice length
    /// only if the payload really is as long as declared: a backend recomputes the count from the
    /// decoded waveform and refuses anything longer than this.
    pub admitted_tokens: usize,
}

impl MediaItem {
    pub fn new(declaration: MediaDeclaration, mime_type: String, data: Vec<u8>) -> Self {
        Self {
            kind: declaration.kind,
            mime_type,
            data,
            admitted_tokens: declaration.kind.sequence_tokens(),
        }
    }
}

/// A batch of media payloads, shaped like [`crate::Batch`] so a backend can treat placeholder
/// tokens the way it already treats token ids.
///
/// `cumulative_seq_lengths` is the exact analogue of [`crate::Batch::cumulative_seq_lengths`]:
/// `len() + 1` entries starting at 0, built from the admitted counts.
#[derive(Debug)]
pub struct MediaBatch {
    pub items: Vec<MediaItem>,
    pub cumulative_seq_lengths: Vec<u32>,
    /// Total tokens this batch was admitted with. Equal to the last entry of
    /// `cumulative_seq_lengths`, and to what [`media_token_budget`] returned.
    pub token_budget: usize,
    pub pooled_indices: Vec<u32>,
    pub raw_indices: Vec<u32>,
}

impl MediaBatch {
    /// Build a batch from items that have already been budgeted.
    ///
    /// Every item is pooled; nothing on this path asks for raw placeholder-token embeddings.
    pub fn from_items(items: Vec<MediaItem>) -> Self {
        let mut cumulative_seq_lengths = Vec::with_capacity(items.len() + 1);
        cumulative_seq_lengths.push(0);

        let mut running: usize = 0;
        for item in &items {
            running += item.admitted_tokens;
            cumulative_seq_lengths.push(running as u32);
        }

        let pooled_indices = (0..items.len() as u32).collect();

        Self {
            items,
            cumulative_seq_lengths,
            token_budget: running,
            pooled_indices,
            raw_indices: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.cumulative_seq_lengths.len() - 1
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The error a backend without a media encoder returns from [`crate::Backend::embed_media`].
pub fn unsupported_media(backend: &str) -> BackendError {
    BackendError::Unsupported(format!("{backend} does not support media inputs"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAX_BATCH_TOKENS: usize = 2048;
    const MAX_BYTES: usize = DEFAULT_MAX_MEDIA_PAYLOAD_BYTES;

    /// Layouts produced by running the real HF processor. These are the numbers the seam has to
    /// reproduce exactly, not bound.
    mod measured {
        /// One 256x256 image -> 261 ids:
        /// `[CLS] [EMBED] [IMG] [IMG_PATCH]*256 [/IMG] [SEP]`.
        pub const IMAGE_IDS: usize = 261;
        /// 2.00 s @ 16 kHz -> 55 ids:
        /// `[CLS] [EMBED] [AUD] [AUD_FRAME]*50 [/AUD] [SEP]`.
        pub const AUDIO_2S_IDS: usize = 55;
        /// 32000 samples -> 199 mel frames.
        pub const AUDIO_2S_FRAMES: u64 = 199;
    }

    // ---- exactness against the measured layouts ----------------------------------------------

    #[test]
    fn one_image_is_exactly_261_ids() {
        assert_eq!(IMAGE_PATCH_TOKENS, 256);
        assert_eq!(MediaKind::Image.placeholder_tokens(), 256);
        assert_eq!(MediaKind::Image.sequence_tokens(), measured::IMAGE_IDS);
    }

    #[test]
    fn two_seconds_of_audio_is_exactly_55_ids() {
        assert_eq!(
            audio_frames_for_samples(32_000),
            measured::AUDIO_2S_FRAMES,
            "32000 samples -> 199 frames"
        );
        assert_eq!(audio_tokens_for_frames(199), 50);
        let kind = MediaKind::Audio { duration_ms: 2_000 };
        assert_eq!(kind.placeholder_tokens(), 50);
        assert_eq!(kind.sequence_tokens(), measured::AUDIO_2S_IDS);
    }

    /// The patch count does not move with the upload's resolution: the processor resizes to a
    /// fixed square first. This is what makes the image count exact rather than a bound.
    #[test]
    fn image_tokens_do_not_depend_on_resolution() {
        // Nothing in `MediaKind::Image` can carry a resolution, which is the point: there is no
        // way to express a resolution-dependent image cost through this type.
        assert_eq!(
            MediaKind::Image.sequence_tokens(),
            MediaKind::Image.sequence_tokens()
        );
        assert_eq!(IMAGE_PATCH_TOKENS, (IMAGE_SIZE / PATCH_SIZE).pow(2));
    }

    #[test]
    fn sscp_reduction_matches_ceil_div_2() {
        assert_eq!(sscp_conv_out_len(0), 0);
        for n in 1..1_000u64 {
            assert_eq!(sscp_conv_out_len(n), n.div_ceil(2), "n={n}");
        }
        assert_eq!(sscp_conv_out_len(199), 100);
        assert_eq!(sscp_conv_out_len(100), 50);
    }

    /// The frame count is monotonic in the sample count, so a longer declaration can never be
    /// charged less than a shorter one.
    #[test]
    fn audio_token_count_is_monotonic_in_duration() {
        let mut previous = 0usize;
        for ms in 0..5_000u64 {
            let tokens = MediaKind::Audio { duration_ms: ms }.placeholder_tokens();
            assert!(
                tokens >= previous,
                "{ms} ms regressed: {tokens} < {previous}"
            );
            previous = tokens;
        }
    }

    /// Short clips are floored by the extractor's own right-pad to 161 samples, so even a 0 ms
    /// declaration costs one frame's worth of tokens rather than zero.
    #[test]
    fn very_short_audio_is_floored_not_zero() {
        assert_eq!(audio_frames_for_samples(0), 1);
        assert_eq!(MediaKind::Audio { duration_ms: 0 }.placeholder_tokens(), 1);
        assert_eq!(
            MediaKind::Audio { duration_ms: 0 }.sequence_tokens(),
            1 + MEDIA_WRAPPER_TOKENS
        );
    }

    // ---- budget boundaries -------------------------------------------------------------------

    #[test]
    fn an_empty_batch_is_refused() {
        assert_eq!(
            media_token_budget(&[], MAX_BATCH_TOKENS, MAX_BYTES),
            Err(MediaBudgetError::Empty)
        );
    }

    #[test]
    fn a_single_image_is_admitted_for_its_exact_length() {
        assert_eq!(
            media_token_budget(
                &[MediaDeclaration::image(4_096)],
                MAX_BATCH_TOKENS,
                MAX_BYTES
            ),
            Ok(measured::IMAGE_IDS)
        );
    }

    #[test]
    fn two_items_are_refused_until_the_splice_policy_exists() {
        assert_eq!(
            media_token_budget(
                &[
                    MediaDeclaration::image(4_096),
                    MediaDeclaration::image(4_096)
                ],
                MAX_BATCH_TOKENS,
                MAX_BYTES
            ),
            Err(MediaBudgetError::TooManyItems { got: 2, limit: 1 })
        );
    }

    /// The size gate fires on the declaration, before the token count is even reached — so an
    /// oversized payload is refused on its size, not on its (possibly tiny) token cost.
    #[test]
    fn an_oversized_payload_is_refused_on_its_declared_size() {
        let huge = 100 * 1024 * 1024;
        assert_eq!(
            media_token_budget(
                &[MediaDeclaration::image(huge)],
                MAX_BATCH_TOKENS,
                MAX_BYTES
            ),
            Err(MediaBudgetError::PayloadTooLarge {
                index: 0,
                declared_bytes: huge,
                limit: MAX_BYTES,
            })
        );
    }

    #[test]
    fn the_payload_size_boundary_is_inclusive() {
        assert!(media_token_budget(
            &[MediaDeclaration::image(MAX_BYTES)],
            MAX_BATCH_TOKENS,
            MAX_BYTES
        )
        .is_ok());
        assert!(matches!(
            media_token_budget(
                &[MediaDeclaration::image(MAX_BYTES + 1)],
                MAX_BATCH_TOKENS,
                MAX_BYTES
            ),
            Err(MediaBudgetError::PayloadTooLarge { .. })
        ));
    }

    /// Exactly at `max_batch_tokens` is admitted; one token over is not.
    #[test]
    fn the_token_budget_boundary_is_inclusive() {
        let image = MediaDeclaration::image(4_096);
        let exact = measured::IMAGE_IDS;
        assert_eq!(media_token_budget(&[image], exact, MAX_BYTES), Ok(exact));
        assert_eq!(
            media_token_budget(&[image], exact - 1, MAX_BYTES),
            Err(MediaBudgetError::OverBudget {
                needed: exact,
                max_batch_tokens: exact - 1,
            })
        );
    }

    /// The same boundary for audio, where the count moves with the declaration.
    #[test]
    fn a_long_clip_is_refused_over_budget() {
        // 10 minutes: 600 s * 100 frames/s -> 59999 frames -> 15000 tokens.
        let long = MediaDeclaration::audio(600_000, 1_024);
        let needed = long.kind.sequence_tokens();
        assert_eq!(needed, 15_005);
        assert_eq!(
            media_token_budget(&[long], 2_048, MAX_BYTES),
            Err(MediaBudgetError::OverBudget {
                needed,
                max_batch_tokens: 2_048,
            })
        );
        assert_eq!(media_token_budget(&[long], 16_384, MAX_BYTES), Ok(needed));
    }

    /// A hostile duration saturates to `OverBudget` instead of wrapping or panicking.
    #[test]
    fn an_absurd_duration_saturates_to_over_budget() {
        let absurd = MediaDeclaration::audio(u64::MAX, 1_024);
        assert!(matches!(
            media_token_budget(&[absurd], MAX_BATCH_TOKENS, MAX_BYTES),
            Err(MediaBudgetError::OverBudget { .. })
        ));
    }

    // ---- batch shape ---------------------------------------------------------------------------

    #[test]
    fn a_batch_carries_the_admitted_lengths() {
        let item = MediaItem::new(
            MediaDeclaration::image(4_096),
            "image/png".to_string(),
            vec![0u8; 8],
        );
        assert_eq!(item.admitted_tokens, measured::IMAGE_IDS);

        let batch = MediaBatch::from_items(vec![item]);
        assert_eq!(batch.len(), 1);
        assert!(!batch.is_empty());
        assert_eq!(
            batch.cumulative_seq_lengths,
            vec![0, measured::IMAGE_IDS as u32]
        );
        assert_eq!(batch.token_budget, measured::IMAGE_IDS);
        assert_eq!(batch.pooled_indices, vec![0]);
        assert!(batch.raw_indices.is_empty());
    }

    #[test]
    fn unsupported_media_names_the_backend() {
        assert!(matches!(
            unsupported_media("candle"),
            BackendError::Unsupported(message) if message.contains("candle")
        ));
    }
}
