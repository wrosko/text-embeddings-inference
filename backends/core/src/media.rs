//! Non-text ("media") input seam.
//!
//! TEI carries `Vec<u32>` token ids end to end. This module is the additive seam that lets a
//! payload that is *not* text — an image, an audio clip — reach a [`crate::Backend`] without
//! being tokenized first. Nothing here encodes anything: it carries still-encoded bytes plus the
//! soft-token budget those bytes will occupy once some future encoder turns them into soft
//! tokens.
//!
//! # Two different numbers
//!
//! There are two soft-token counts and conflating them is a correctness bug, not a rounding
//! nit:
//!
//! * **The admission-time upper bound** ([`max_soft_tokens_upper_bound`]). Cheap, computed from
//!   what the client *declares* — an image count, an audio duration, a payload size. Provably
//!   `>=` the true count, and may over-count. This is the only number the request path is allowed
//!   to use.
//! * **The exact count.** Needs the model's real pre-processor: an aspect-ratio-preserving resize
//!   for images (`get_aspect_ratio_preserving_size`), and a 2-layer stride-2 / kernel-3 / pad-1
//!   "SSCP" convolution over the real mel-frame count for audio (`compute_sscp`). Only a backend
//!   that has actually decoded the payload can produce it. See [`exact_soft_tokens`].
//!
//! Measured against `google/embeddinggemma-2` (ONNX oracle, see the seam report): a 384x256 RGB
//! image yields **260** image soft tokens, not the 280 maximum; 2.0 s of 16 kHz mono yields 199
//! mel frames and **50** audio soft tokens.
//!
//! If a request is admitted on the bound and then spliced using the bound rather than the exact
//! count the backend reports, the soft-token span and the sequence desync. The bound is an
//! *admission receipt*, never a splice length.
//!
//! # Ordering rule
//!
//! The bound is computed before anything is decoded. A 100 MB upload has to be refused before
//! anything allocates a decoder for it. The types enforce that rather than relying on a comment:
//!
//! * [`MediaDeclaration`] holds no bytes at all. It is the only input to
//!   [`media_soft_token_budget`], so the budget is *not expressible* in terms of decoded content.
//! * [`MediaItem`] holds bytes, and is only constructible from a [`MediaDeclaration`] — i.e.
//!   after a bound has already been computed and granted.
//!
//! So the call order on the request path is always: declarations -> bound -> bytes -> backend.

use crate::BackendError;
use thiserror::Error;

/// Upper bound on the soft tokens one image can cost (`vision_soft_tokens_per_image` in the
/// `embeddinggemma-2` config).
///
/// This is the **maximum**, not the actual count: the real count falls out of an
/// aspect-ratio-preserving resize and is frequently lower (384x256 measures 260). Using the
/// maximum is exactly what makes it sound as a pre-decode admission gate — no image header has to
/// be parsed to know what an image cannot exceed.
pub const VISION_MAX_SOFT_TOKENS_PER_IMAGE: usize = 280;

/// Milliseconds of audio per mel frame: a 160-sample hop at 16 kHz.
pub const AUDIO_MEL_FRAME_MS: u64 = 10;

/// Number of stride-2 / kernel-3 / pad-1 convolution layers in the audio front-end ("SSCP").
///
/// Two stride-2 layers downsample mel frames by 4, which is where the folklore figure of
/// "one token per 40 ms" ([`AUDIO_MS_PER_TOKEN`]) comes from.
pub const AUDIO_SSCP_CONV_LAYERS: u32 = 2;

/// `AUDIO_MEL_FRAME_MS * 2^AUDIO_SSCP_CONV_LAYERS` — the nominal milliseconds of audio behind one
/// soft token.
///
/// Documented for orientation only. `ceil(duration_ms / 40)` happens to be a safe over-estimate of
/// the SSCP recurrence, but it is not the recurrence: it drifts by one token on short and
/// non-round durations, so the bound below runs the recurrence instead.
pub const AUDIO_MS_PER_TOKEN: u64 = AUDIO_MEL_FRAME_MS * 4;

/// Default ceiling on the declared size of a single media payload (32 MiB).
///
/// Checked against the *declared* size, before any base64 decode or network fetch.
pub const DEFAULT_MAX_MEDIA_PAYLOAD_BYTES: usize = 32 * 1024 * 1024;

/// Output length of one stride-2 / kernel-3 / pad-1 convolution over `len` frames.
///
/// `floor((len + 2*pad - kernel) / stride) + 1`, i.e. `floor((len - 1) / 2) + 1`, with an empty
/// input producing an empty output.
const fn sscp_conv_out_len(len: u64) -> u64 {
    if len == 0 {
        0
    } else {
        (len - 1) / 2 + 1
    }
}

/// What kind of payload this is, and the one piece of metadata its cost bound depends on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    /// An image. Its exact cost depends on an aspect-ratio-preserving resize, so admission uses
    /// [`VISION_MAX_SOFT_TOKENS_PER_IMAGE`].
    Image,
    /// An audio clip of a client-declared duration.
    Audio { duration_ms: u64 },
}

impl MediaKind {
    /// Upper bound on the soft tokens this payload will occupy.
    ///
    /// Pure, total, and computable without touching a single byte of payload. Guaranteed `>=` the
    /// exact count the backend will later produce; see the module docs for why the two differ.
    pub fn max_soft_tokens_upper_bound(&self) -> usize {
        match self {
            MediaKind::Image => VISION_MAX_SOFT_TOKENS_PER_IMAGE,
            MediaKind::Audio { duration_ms } => {
                // Upper bound on mel frames. The real feature extractor computes
                // `duration_ms / AUDIO_MEL_FRAME_MS - 1` (2000 ms -> 199 frames); dropping the
                // `- 1` keeps this an over-estimate and avoids an underflow at 0.
                let mut len = duration_ms / AUDIO_MEL_FRAME_MS;

                // Then the SSCP stack, which is monotonic in `len`, so bounding the frame count
                // bounds the token count.
                let mut layer = 0;
                while layer < AUDIO_SSCP_CONV_LAYERS {
                    len = sscp_conv_out_len(len);
                    layer += 1;
                }

                // Saturating: a client may declare `u64::MAX` milliseconds on a 32-bit host.
                usize::try_from(len).unwrap_or(usize::MAX)
            }
        }
    }
}

/// A payload as the client *describes* it, before any of it is read.
///
/// Deliberately byte-free: this is the only thing [`media_soft_token_budget`] is allowed to see,
/// which is what keeps "refuse a 100 MB upload on its declared size" from degrading into "refuse
/// it after decoding 100 MB".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaDeclaration {
    pub kind: MediaKind,
    /// Size the client declared: a `Content-Length`, the length of an inline base64 blob, or an
    /// explicit `size_bytes` field for a payload the server would fetch.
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
        "media payload at index {index} declares {declared_bytes} bytes, which exceeds the \
         maximum media payload size of {limit} bytes"
    )]
    PayloadTooLarge {
        index: usize,
        declared_bytes: usize,
        limit: usize,
    },
    #[error(
        "media batch needs at most {needed} soft tokens, which exceeds `--max-batch-tokens` \
         ({max_batch_tokens})"
    )]
    OverBudget {
        needed: usize,
        max_batch_tokens: usize,
    },
}

/// Upper bound on the soft tokens a batch of declared media payloads can occupy.
///
/// Checks, in this order and *before* any payload is read:
///
/// 1. the batch is non-empty;
/// 2. no single payload declares more than `max_payload_bytes` — the cheap guard that stops a
///    100 MB upload at the door;
/// 3. the summed upper bound fits in `max_batch_tokens`.
///
/// Returns the bound, i.e. the number the queue would have to charge the batch against
/// `max_batch_tokens`. It is an over-estimate by construction: a batch that is admitted may turn
/// out to need fewer soft tokens once the backend decodes it, and a batch is never admitted that
/// turns out to need more.
pub fn media_soft_token_budget(
    declarations: &[MediaDeclaration],
    max_batch_tokens: usize,
    max_payload_bytes: usize,
) -> Result<usize, MediaBudgetError> {
    if declarations.is_empty() {
        return Err(MediaBudgetError::Empty);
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

    // Step 2: the soft-token bound, also from the declaration alone. `saturating_add` because a
    // hostile client can declare an absurd duration and must get `OverBudget`, not a panic.
    let mut needed: usize = 0;
    for declaration in declarations {
        needed = needed.saturating_add(declaration.kind.max_soft_tokens_upper_bound());
    }

    if needed > max_batch_tokens {
        return Err(MediaBudgetError::OverBudget {
            needed,
            max_batch_tokens,
        });
    }

    Ok(needed)
}

/// The **exact** soft-token count for a decoded payload.
///
/// Unimplemented on purpose. Producing it means running the model's real pre-processor: the
/// aspect-ratio-preserving resize for images, and the mel front-end plus SSCP stack for audio.
/// That lives in a backend that has an encoder; there is none in this prototype, and returning a
/// guess here is exactly the desync described in the module docs.
///
/// A backend that implements [`crate::Backend::embed_media`] is expected to compute this itself
/// and report it back, so the splice uses the exact length while admission used the bound.
pub fn exact_soft_tokens(item: &MediaItem) -> Result<usize, BackendError> {
    let _ = item;
    Err(BackendError::Unsupported(
        "exact soft-token counts require decoding the payload with the model's pre-processor \
         (aspect-ratio-preserving resize for images, mel + SSCP for audio); no media encoder is \
         implemented"
            .to_string(),
    ))
}

/// One media payload on its way to a backend: still-encoded bytes, plus the bound already granted
/// to it.
///
/// Construct only through [`MediaItem::new`], which takes a [`MediaDeclaration`] — the bytes
/// cannot be attached to a bound that was not computed from a declaration first.
#[derive(Debug, Clone)]
pub struct MediaItem {
    pub kind: MediaKind,
    /// Declared MIME type, e.g. `image/png`. Advisory: a backend is expected to sniff.
    pub mime_type: String,
    /// Raw, **still-encoded** payload. Decoding happens inside the backend, never on the request
    /// path before the bound is checked.
    pub data: Vec<u8>,
    /// Soft tokens this item was *admitted* for, from
    /// [`MediaKind::max_soft_tokens_upper_bound`]. An over-estimate; not a splice length.
    pub soft_tokens_upper_bound: usize,
}

impl MediaItem {
    pub fn new(declaration: MediaDeclaration, mime_type: String, data: Vec<u8>) -> Self {
        Self {
            kind: declaration.kind,
            mime_type,
            data,
            soft_tokens_upper_bound: declaration.kind.max_soft_tokens_upper_bound(),
        }
    }
}

/// A batch of media payloads, shaped like [`crate::Batch`] so a backend can treat soft tokens the
/// way it already treats token ids.
///
/// `cumulative_soft_token_bounds` is the soft-token analogue of
/// [`crate::Batch::cumulative_seq_lengths`]: `len() + 1` entries starting at 0. It is built from
/// the admission **bounds**, so a backend must recompute the real spans from the exact counts it
/// derives while decoding rather than slicing on these offsets.
#[derive(Debug)]
pub struct MediaBatch {
    pub items: Vec<MediaItem>,
    pub cumulative_soft_token_bounds: Vec<u32>,
    /// Total soft-token bound this batch was admitted with. Equal to the last entry of
    /// `cumulative_soft_token_bounds`, and to what [`media_soft_token_budget`] returned.
    pub soft_token_budget: usize,
    pub pooled_indices: Vec<u32>,
    pub raw_indices: Vec<u32>,
}

impl MediaBatch {
    /// Build a batch from items that have already been budgeted.
    ///
    /// Every item is pooled; nothing in this prototype asks for raw soft-token embeddings.
    pub fn from_items(items: Vec<MediaItem>) -> Self {
        let mut cumulative_soft_token_bounds = Vec::with_capacity(items.len() + 1);
        cumulative_soft_token_bounds.push(0);

        let mut running: usize = 0;
        for item in &items {
            running += item.soft_tokens_upper_bound;
            cumulative_soft_token_bounds.push(running as u32);
        }

        let pooled_indices = (0..items.len() as u32).collect();

        Self {
            items,
            cumulative_soft_token_bounds,
            soft_token_budget: running,
            pooled_indices,
            raw_indices: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.cumulative_soft_token_bounds.len() - 1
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

    const MAX_BATCH_TOKENS: usize = 16384;
    const MAX_BYTES: usize = DEFAULT_MAX_MEDIA_PAYLOAD_BYTES;

    /// Exact counts measured from the `onnx-community/embeddinggemma-2-ONNX` graphs. The bound
    /// must sit at or above each of these and never below.
    mod measured {
        /// 384x256 RGB image -> `image_features` of shape [260, 512]
        pub const IMAGE_384X256_EXACT: usize = 260;
        /// 2.0 s of 16 kHz mono -> 199 mel frames -> `audio_features` of shape [50, 512]
        pub const AUDIO_2S_16KHZ_EXACT: usize = 50;
    }

    // ---- the bound versus the measured exact counts -----------------------------------------

    /// The whole reason the image bound is sound: 280 is the maximum, and a real 384x256 image
    /// costs less than that. A bound below the measured count would admit a request that then
    /// desyncs.
    #[test]
    fn image_bound_is_at_or_above_the_measured_exact_count() {
        let bound = MediaKind::Image.max_soft_tokens_upper_bound();
        assert_eq!(bound, VISION_MAX_SOFT_TOKENS_PER_IMAGE);
        assert_eq!(bound, 280);
        assert!(
            bound >= measured::IMAGE_384X256_EXACT,
            "bound {bound} must be >= measured {}",
            measured::IMAGE_384X256_EXACT
        );
        // And it is a *bound*, not the count: the measured image is genuinely cheaper.
        assert!(measured::IMAGE_384X256_EXACT < bound);
    }

    #[test]
    fn audio_bound_is_at_or_above_the_measured_exact_count() {
        // 2.0 s declared
        let bound = MediaKind::Audio { duration_ms: 2_000 }.max_soft_tokens_upper_bound();
        assert!(
            bound >= measured::AUDIO_2S_16KHZ_EXACT,
            "bound {bound} must be >= measured {}",
            measured::AUDIO_2S_16KHZ_EXACT
        );
        assert_eq!(bound, 50);
    }

    /// The SSCP recurrence, run on the *real* frame count rather than the bound's over-estimate,
    /// reproduces the measured 50 tokens from 199 mel frames. This is the check that the
    /// recurrence itself is right, independent of how frames are estimated from a duration.
    #[test]
    fn sscp_recurrence_reproduces_the_measured_audio_token_count() {
        // 199 mel frames -> 100 -> 50
        let after_first = sscp_conv_out_len(199);
        assert_eq!(after_first, 100);
        let after_second = sscp_conv_out_len(after_first);
        assert_eq!(after_second as usize, measured::AUDIO_2S_16KHZ_EXACT);
        assert_eq!(AUDIO_SSCP_CONV_LAYERS, 2);
    }

    #[test]
    fn sscp_layer_output_lengths() {
        // floor((len - 1) / 2) + 1, empty in -> empty out
        assert_eq!(sscp_conv_out_len(0), 0);
        assert_eq!(sscp_conv_out_len(1), 1);
        assert_eq!(sscp_conv_out_len(2), 1);
        assert_eq!(sscp_conv_out_len(3), 2);
        assert_eq!(sscp_conv_out_len(199), 100);
        assert_eq!(sscp_conv_out_len(100), 50);
    }

    /// `ceil(ms / 40)` is the folklore shortcut. It is a safe over-estimate of the recurrence,
    /// which is why it looks right — but it is not equal to it, and the recurrence is what ships.
    #[test]
    fn naive_division_never_undercounts_but_is_not_the_recurrence() {
        let mut differed = false;
        for ms in 0..5_000u64 {
            let bound = MediaKind::Audio { duration_ms: ms }.max_soft_tokens_upper_bound();
            let naive = ms.div_ceil(AUDIO_MS_PER_TOKEN) as usize;
            assert!(
                naive >= bound,
                "{ms} ms: naive {naive} < recurrence {bound}"
            );
            if naive != bound {
                differed = true;
            }
        }
        assert!(
            differed,
            "if the two agreed everywhere the distinction would not matter"
        );
    }

    // ---- boundary cases ---------------------------------------------------------------------

    #[test]
    fn zero_length_audio_costs_nothing() {
        assert_eq!(
            MediaKind::Audio { duration_ms: 0 }.max_soft_tokens_upper_bound(),
            0
        );
    }

    #[test]
    fn short_audio_rounds_up_to_a_whole_token() {
        // One mel frame survives both stride-2 layers as one soft token
        assert_eq!(
            MediaKind::Audio { duration_ms: 10 }.max_soft_tokens_upper_bound(),
            1
        );
        // Below one mel frame there is nothing to convolve
        assert_eq!(
            MediaKind::Audio { duration_ms: 9 }.max_soft_tokens_upper_bound(),
            0
        );
        // 50 ms -> 5 frames -> 3 -> 2: the extra token appears before 80 ms, which a flat
        // `ms / 40` floor division would miss
        assert_eq!(
            MediaKind::Audio { duration_ms: 50 }.max_soft_tokens_upper_bound(),
            2
        );
        // 10 s
        assert_eq!(
            MediaKind::Audio {
                duration_ms: 10_000
            }
            .max_soft_tokens_upper_bound(),
            250
        );
    }

    /// A hostile duration must be refused, not overflow into a small admissible bound.
    #[test]
    fn absurd_declared_duration_is_refused_not_overflowed() {
        let declarations = [MediaDeclaration::audio(u64::MAX, 16)];
        assert!(matches!(
            media_soft_token_budget(&declarations, MAX_BATCH_TOKENS, MAX_BYTES),
            Err(MediaBudgetError::OverBudget { .. })
        ));
    }

    // ---- the budget gate --------------------------------------------------------------------

    #[test]
    fn empty_batch_is_rejected() {
        assert_eq!(
            media_soft_token_budget(&[], MAX_BATCH_TOKENS, MAX_BYTES),
            Err(MediaBudgetError::Empty)
        );
    }

    #[test]
    fn budget_sums_mixed_media() {
        let declarations = [
            MediaDeclaration::image(1024),
            MediaDeclaration::audio(10_000, 2048),
            MediaDeclaration::image(1024),
        ];
        // 280 + 250 + 280
        assert_eq!(
            media_soft_token_budget(&declarations, MAX_BATCH_TOKENS, MAX_BYTES),
            Ok(810)
        );
    }

    #[test]
    fn budget_is_refused_when_it_exceeds_max_batch_tokens() {
        // 4 images = 1120 soft tokens of headroom, against a 1000 token batch ceiling.
        // Refused even though the *exact* counts (4 x 260 = 1040) would also not have fit.
        let declarations = [
            MediaDeclaration::image(16),
            MediaDeclaration::image(16),
            MediaDeclaration::image(16),
            MediaDeclaration::image(16),
        ];
        assert_eq!(
            media_soft_token_budget(&declarations, 1000, MAX_BYTES),
            Err(MediaBudgetError::OverBudget {
                needed: 1120,
                max_batch_tokens: 1000,
            })
        );
    }

    /// Conservatism has a price, and it should be visible: two 384x256 images really need 520
    /// soft tokens, but are refused at a 560-token ceiling minus one because the bound says 560.
    #[test]
    fn the_bound_can_refuse_a_batch_that_would_have_fit_exactly() {
        let declarations = [MediaDeclaration::image(16), MediaDeclaration::image(16)];
        let exact = 2 * measured::IMAGE_384X256_EXACT; // 520
        assert_eq!(
            media_soft_token_budget(&declarations, 560, MAX_BYTES),
            Ok(560)
        );
        assert_eq!(
            media_soft_token_budget(&declarations, 559, MAX_BYTES),
            Err(MediaBudgetError::OverBudget {
                needed: 560,
                max_batch_tokens: 559,
            })
        );
        // ... even though 520 would have fit in 559. Refusing is the safe direction.
        assert!(exact < 559);
    }

    // ---- the ordering rule ------------------------------------------------------------------

    /// The point of the whole module: a 100 MB upload is refused on its declared size, and the
    /// soft-token arithmetic never runs, let alone a decoder.
    #[test]
    fn oversized_payload_is_refused_on_its_declared_size() {
        let hundred_mb = 100 * 1024 * 1024;
        let declarations = [MediaDeclaration::image(hundred_mb)];
        assert_eq!(
            media_soft_token_budget(&declarations, MAX_BATCH_TOKENS, MAX_BYTES),
            Err(MediaBudgetError::PayloadTooLarge {
                index: 0,
                declared_bytes: hundred_mb,
                limit: MAX_BYTES,
            })
        );
    }

    #[test]
    fn size_is_checked_before_tokens() {
        // This batch is both over the token budget and oversized. The size error must win:
        // that is the one that can be decided without reading anything.
        let declarations = [
            MediaDeclaration::image(16),
            MediaDeclaration::image(100 * 1024 * 1024),
        ];
        assert!(matches!(
            media_soft_token_budget(&declarations, 1, MAX_BYTES),
            Err(MediaBudgetError::PayloadTooLarge { index: 1, .. })
        ));
    }

    // ---- batch assembly ---------------------------------------------------------------------

    #[test]
    fn batch_cumulative_bounds_match_the_granted_budget() {
        let declarations = [
            MediaDeclaration::image(16),
            MediaDeclaration::audio(10_000, 16),
        ];
        let budget =
            media_soft_token_budget(&declarations, MAX_BATCH_TOKENS, MAX_BYTES).expect("budgeted");

        let batch = MediaBatch::from_items(
            declarations
                .iter()
                .map(|d| MediaItem::new(*d, "application/octet-stream".to_string(), vec![0u8; 4]))
                .collect(),
        );

        assert_eq!(batch.len(), 2);
        assert!(!batch.is_empty());
        assert_eq!(batch.soft_token_budget, budget);
        assert_eq!(batch.cumulative_soft_token_bounds, vec![0, 280, 530]);
        assert_eq!(batch.pooled_indices, vec![0, 1]);
        assert!(batch.raw_indices.is_empty());
    }

    #[test]
    fn an_empty_item_list_makes_an_empty_batch() {
        let batch = MediaBatch::from_items(Vec::new());
        assert!(batch.is_empty());
        assert_eq!(batch.len(), 0);
        assert_eq!(batch.soft_token_budget, 0);
    }

    /// The exact count is not available in this prototype, and the seam says so rather than
    /// guessing.
    #[test]
    fn exact_soft_tokens_is_explicitly_unsupported() {
        let item = MediaItem::new(
            MediaDeclaration::image(16),
            "image/png".to_string(),
            vec![0u8; 4],
        );
        assert!(matches!(
            exact_soft_tokens(&item),
            Err(BackendError::Unsupported(_))
        ));
    }
}
