//! Non-text ("media") input seam.
//!
//! TEI carries `Vec<u32>` token ids end to end. This module is the additive seam that lets a
//! payload that is *not* text — an image, an audio clip — reach a [`crate::Backend`] without
//! being tokenized first. Nothing here encodes anything: it carries still-encoded bytes plus the
//! number of placeholder tokens those bytes will occupy once a backend turns them into one.
//!
//! # The count is exact, and it is per-model
//!
//! Two model families are served, and their processors disagree about how an image becomes
//! tokens. [`MediaGeometry`] is the difference, resolved once at start-up from the model
//! directory and published by the backend so the request path can budget against the right rule:
//!
//! * [`MediaGeometry::OmniDeberta`] resizes to a fixed `image_size x image_size` square (aspect
//!   ratio is *not* preserved), so the patch count is `(image_size / patch_size)^2` — 256 at the
//!   shipped 256/16 — whatever resolution the client uploads, and whatever it declares.
//! * [`MediaGeometry::EmbeddingGemma2`] resizes while *preserving* aspect ratio, to a pixel
//!   budget. The soft-token count therefore moves with the image's shape: 260 for the 384x256
//!   fixture, 256 for a square, up to a `max_soft_tokens` cap of 280. It is still **exact** —
//!   [`aspect_ratio_preserving_size`] is closed-form in the declared width and height, with no
//!   decode — so the budget stays a receipt rather than becoming an upper bound.
//!
//! Audio is the same rule for both: the frame count follows from the sample count
//! ([`audio_frames_for_samples`]) and the token count from two stride-2 / kernel-3 / pad-1
//! convolutions over it ([`audio_tokens_for_frames`]). Both are closed-form in the declared
//! duration, and the two families' audio front ends agree to within 4.2e-4 on the mel features.
//!
//! Each run is then wrapped in framing tokens — five for OmniDeBERTa
//! (`[CLS] [EMBED] [BO*] ... [/*] [SEP]`), four for EmbeddingGemma 2 (`<bos> <|image> ... <image|>
//! <eos>`, which has no `[EMBED]` marker) — giving 261 ids for one 256x256 OmniDeBERTa image, 55
//! for a 2.00 s clip, 264 ids for the 384x256 Gemma image and 54 for the same clip. All four
//! layouts were produced by running the real HF processors.
//!
//! # What a declaration can still get wrong
//!
//! Two things, both handled the same way: charge the declared value, then have the backend
//! recompute from the decoded payload and refuse anything *larger* than what was admitted.
//!
//! * **Audio duration.** A client may declare 1 s and send 60 s.
//! * **Image dimensions**, on `EmbeddingGemma2` only. A client may declare 100x100 (paying for
//!   81 soft tokens) and send 4000x3000 (which wants 280). Under `OmniDeberta` the declaration
//!   is ignored outright, because the count cannot depend on it.
//!
//! See [`MediaItem::admitted_tokens`].
//!
//! # Ordering rule
//!
//! The count is computed before anything is decoded. A 100 MB upload has to be refused before
//! anything allocates a decoder for it. The types enforce that rather than relying on a comment:
//!
//! * [`MediaDeclaration`] holds no bytes at all. It is, with [`MediaGeometry`], the only input to
//!   [`media_token_budget`], so the budget is *not expressible* in terms of decoded content.
//! * [`MediaItem`] holds bytes, and is only constructible from a [`MediaDeclaration`] — i.e.
//!   after a budget has already been computed and granted.
//!
//! So the call order on the request path is always: declarations -> budget -> bytes -> backend.

use crate::BackendError;
use thiserror::Error;

/// `image_size` from OmniDeBERTa's `config.json` — its fixed square resize.
pub const IMAGE_SIZE: usize = 256;

/// `patch_size` from OmniDeBERTa's `config.json`.
pub const PATCH_SIZE: usize = 16;

/// Placeholder tokens one image occupies under [`MediaGeometry::OmniDeberta`] at the shipped
/// geometry: `(image_size / patch_size)^2`.
///
/// Exact, not a bound, and independent of the upload: the processor resizes every image to a
/// fixed square, so a 100x100 and a 4000x3000 upload both cost exactly this.
pub const IMAGE_PATCH_TOKENS: usize = (IMAGE_SIZE / PATCH_SIZE) * (IMAGE_SIZE / PATCH_SIZE);

/// Framing tokens around a media run that carries an `[EMBED]` marker:
/// `[CLS] [EMBED] [BO*] ... [/*] [SEP]`. OmniDeBERTa's layout.
pub const WRAPPER_TOKENS_WITH_EMBED: usize = 5;

/// Framing tokens around a media run with no `[EMBED]` marker:
/// `<bos> <|image> ... <image|> <eos>`. EmbeddingGemma 2's layout.
pub const WRAPPER_TOKENS_PLAIN: usize = 4;

/// Back-compatible alias for [`WRAPPER_TOKENS_WITH_EMBED`].
///
/// Kept because it names the only framing that existed before a second model was served; new code
/// should ask [`MediaGeometry::wrapper_tokens`] instead, since the count is per-model.
pub const MEDIA_WRAPPER_TOKENS: usize = WRAPPER_TOKENS_WITH_EMBED;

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
/// `pixel_values` is indexed by image while `input_ids` is indexed by sequence, and the two axes
/// agree only while there is exactly one media item *per sequence*. That is still the rule: this
/// limit admits several items per request by giving each one its **own sequence**, never several
/// images spliced into one. Each item is budgeted, queued and padded independently, so the two
/// axes stay in step at any batch size.
///
/// The number itself is a client-facing convenience rather than a correctness bound — the batch a
/// backend actually sees is assembled by [`crate::MediaBatch`] from whatever the queue admitted,
/// across requests as well as within one — so it is capped only so that one request cannot
/// monopolise a batch. A request whose items do not all fit under `--max-batch-tokens` is refused
/// by [`media_token_budget`] regardless of this limit.
pub const MAX_MEDIA_ITEMS_PER_REQUEST: usize = 8;

/// Mel frames produced for `n_samples` input samples.
///
/// The feature extractor right-pads to at least `frame_length + 1 - frame_length/2` samples, then
/// left-pads by `frame_length / 2` and unfolds with window `frame_length + 1` and hop
/// `hop_length`:
/// `floor((n_samples + hop - (frame_length + 1)) / hop) + 1`.
///
/// Verified: 32000 samples (2.00 s @ 16 kHz) -> 199 frames, for both families.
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

// -------------------------------------------------------------------------------------------
// Geometry
// -------------------------------------------------------------------------------------------

/// Why a declared payload has no computable token count under a given [`MediaGeometry`].
///
/// Distinct from [`MediaBudgetError`] because it carries no request index: these are facts about
/// one declaration, which [`media_token_budget`] then attributes to a position in the batch.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum MediaGeometryError {
    #[error(
        "this model's image token count depends on the image's shape, so `width` and `height` \
         must be declared alongside the payload. They are used only to compute the token budget, \
         before anything is decoded; the backend recomputes the real count from the pixels and \
         refuses a payload that wants more tokens than were declared."
    )]
    DimensionsRequired,
    #[error("declared image dimensions {width}x{height} are not both greater than zero")]
    DimensionsInvalid { width: u32, height: u32 },
    #[error(
        "a {width}x{height} image resizes to {target_width}x{target_height} under this model's \
         aspect-ratio-preserving rule, which yields no poolable patch grid (each side must reach \
         at least {side_mult} px). The image is too small, or too extreme in aspect ratio, to \
         embed."
    )]
    ImageTooSmall {
        width: u32,
        height: u32,
        target_width: usize,
        target_height: usize,
        side_mult: usize,
    },
    #[error(
        "a {width}x{height} image resizes to {target_width}x{target_height}, which is \
         {} px and exceeds this model's {target_px} px budget",
        target_width * target_height
    )]
    BudgetExceeded {
        width: u32,
        height: u32,
        target_width: usize,
        target_height: usize,
        target_px: usize,
    },
}

/// How one model's processor turns a declared payload into placeholder tokens.
///
/// Resolved from the model directory at start-up and published by the backend
/// ([`crate::Backend::media_geometry`]), because the rules genuinely differ between the two
/// families served and a single hardcoded rule would mis-splice one of them while still returning
/// a plausible-looking 768-d vector.
///
/// Variants are named after the model family rather than after the sizing strategy on purpose:
/// the framing length is a per-family fact too, and is not derivable from the sizing rule. Adding
/// a third model means adding a variant here and nothing else on the request path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaGeometry {
    /// OmniDeBERTa: fixed-square resize, `[EMBED]`-carrying framing.
    OmniDeberta {
        /// `image_size` from `config.json`.
        image_size: usize,
        /// `patch_size` from `config.json`.
        patch_size: usize,
    },
    /// EmbeddingGemma 2: aspect-ratio-preserving resize to a pixel budget, plain framing.
    EmbeddingGemma2 {
        /// `vision_config.patch_size` from `config.json` (16).
        patch_size: usize,
        /// `vision_config.pooling_kernel_size` from `config.json` (3).
        pooling_kernel_size: usize,
        /// `vision_soft_tokens_per_image` from `config.json` (280). A **cap** on the soft-token
        /// count, and the thing that fixes the pixel budget — not the count itself.
        max_soft_tokens: usize,
    },
}

impl MediaGeometry {
    /// Framing tokens wrapped around any media run under this geometry.
    pub fn wrapper_tokens(&self) -> usize {
        match self {
            // `[CLS] [EMBED] [BO*] ... [/*] [SEP]`.
            MediaGeometry::OmniDeberta { .. } => WRAPPER_TOKENS_WITH_EMBED,
            // `<bos> <|image> ... <image|> <eos>` — no `[EMBED]` equivalent in this vocabulary.
            MediaGeometry::EmbeddingGemma2 { .. } => WRAPPER_TOKENS_PLAIN,
        }
    }

    /// `max_patches`: the padded first dimension of the vision encoder's `pixel_values`.
    ///
    /// `None` for [`MediaGeometry::OmniDeberta`], whose vision graph takes an image rather than
    /// pre-flattened patches and so has no padded patch axis.
    pub fn max_patches(&self) -> Option<usize> {
        match self {
            MediaGeometry::OmniDeberta { .. } => None,
            MediaGeometry::EmbeddingGemma2 {
                pooling_kernel_size,
                max_soft_tokens,
                ..
            } => Some(max_soft_tokens * pooling_kernel_size * pooling_kernel_size),
        }
    }

    /// Whether an image's token count depends on the declared width and height.
    pub fn image_tokens_depend_on_shape(&self) -> bool {
        matches!(self, MediaGeometry::EmbeddingGemma2 { .. })
    }

    /// Placeholder tokens one image occupies, framing excluded.
    ///
    /// Pure, total, and computable without touching a single byte of payload.
    pub fn image_placeholder_tokens(
        &self,
        width: Option<u32>,
        height: Option<u32>,
    ) -> Result<usize, MediaGeometryError> {
        match *self {
            MediaGeometry::OmniDeberta {
                image_size,
                patch_size,
            } => {
                // Deliberately ignores `width`/`height`: the processor resizes to a fixed square,
                // so a declaration that disagreed with the payload could not change the count.
                if patch_size == 0 {
                    return Ok(0);
                }
                let side = image_size / patch_size;
                Ok(side * side)
            }
            MediaGeometry::EmbeddingGemma2 {
                patch_size,
                pooling_kernel_size,
                max_soft_tokens,
            } => {
                let (width, height) = match (width, height) {
                    (Some(w), Some(h)) => (w, h),
                    _ => return Err(MediaGeometryError::DimensionsRequired),
                };
                if width == 0 || height == 0 {
                    return Err(MediaGeometryError::DimensionsInvalid { width, height });
                }
                let max_patches = max_soft_tokens * pooling_kernel_size * pooling_kernel_size;
                let (target_height, target_width) = aspect_ratio_preserving_size(
                    height as usize,
                    width as usize,
                    patch_size,
                    max_patches,
                    pooling_kernel_size,
                )?;

                let grid_rows = target_height / patch_size;
                let grid_cols = target_width / patch_size;
                let tokens = soft_tokens_for_grid(grid_rows, grid_cols, pooling_kernel_size);
                if tokens == 0 {
                    return Err(MediaGeometryError::ImageTooSmall {
                        width,
                        height,
                        target_width,
                        target_height,
                        side_mult: pooling_kernel_size * patch_size,
                    });
                }
                Ok(tokens)
            }
        }
    }

    /// Placeholder tokens a clip of `duration_ms` occupies, framing excluded.
    ///
    /// Identical for both families; only the framing around it differs.
    pub fn audio_placeholder_tokens(&self, duration_ms: u64) -> usize {
        // Saturating throughout: a hostile client may declare `u64::MAX` milliseconds and must get
        // `OverBudget`, not a panic or a wrap.
        let samples = duration_ms
            .saturating_mul(AUDIO_SAMPLING_RATE)
            .saturating_div(1_000);
        let frames = audio_frames_for_samples(samples);
        usize::try_from(audio_tokens_for_frames(frames)).unwrap_or(usize::MAX)
    }

    /// Total sequence length a declared payload produces, framing included.
    ///
    /// This is the number charged against `--max-batch-tokens`, and — because it is exact rather
    /// than a bound — also the `input_ids` length the backend will build.
    pub fn sequence_tokens(&self, kind: &MediaKind) -> Result<usize, MediaGeometryError> {
        let placeholders = match *kind {
            MediaKind::Image { width, height } => self.image_placeholder_tokens(width, height)?,
            MediaKind::Audio { duration_ms } => self.audio_placeholder_tokens(duration_ms),
        };
        Ok(placeholders.saturating_add(self.wrapper_tokens()))
    }
}

/// Port of `transformers.models.gemma4.image_processing_gemma4.get_aspect_ratio_preserving_size`.
///
/// Returns `(target_height, target_width)`: the largest size that (1) patchifies to at most
/// `max_patches` patches and (2) has both sides divisible by `pooling_kernel_size * patch_size`.
///
/// ```text
/// target_px = max_patches * patch_size^2
/// factor    = sqrt(target_px / (height * width))
/// side_mult = pooling_kernel_size * patch_size
/// target_h  = floor(factor * height / side_mult) * side_mult
/// target_w  = floor(factor * width  / side_mult) * side_mult
/// ```
///
/// It is *not* "fit inside a box": it scales to a pixel *budget*, so it happily **upscales**. For
/// the 384x256 fixture, `target_px = 2520 * 256 = 645120`, `factor = 2.5617...`, `side_mult = 48`,
/// and the result is 624x960 — a 39x60 patch grid, 2340 patches, 260 soft tokens.
///
/// This lives in `backends/core` rather than in the backend because it is the budget: the request
/// path calls it to admit a declaration and the ORT image preprocessor calls it to pick the resize
/// target, so the admitted length and the spliced length cannot drift apart.
///
/// Arithmetic is `f64` throughout, so no product of two `u32` dimensions can overflow.
pub fn aspect_ratio_preserving_size(
    height: usize,
    width: usize,
    patch_size: usize,
    max_patches: usize,
    pooling_kernel_size: usize,
) -> Result<(usize, usize), MediaGeometryError> {
    // The error variants report the source shape, so clamp it back into the `u32` the declaration
    // carried. Callers only ever pass dimensions that came from a `u32` in the first place.
    let (src_w, src_h) = (
        width.min(u32::MAX as usize) as u32,
        height.min(u32::MAX as usize) as u32,
    );
    let side_mult = pooling_kernel_size * patch_size;
    let target_px = max_patches * patch_size * patch_size;
    let total_px = height as f64 * width as f64;
    let factor = (target_px as f64 / total_px).sqrt();

    let mut target_height =
        (factor * height as f64 / side_mult as f64).floor() as usize * side_mult;
    let mut target_width = (factor * width as f64 / side_mult as f64).floor() as usize * side_mult;

    // The reference's degenerate branches: one side flooring to zero is rescued by pinning it to
    // one `side_mult` step and deriving the other from the aspect ratio. Reproduced faithfully so
    // that a shape the real processor would serve is served here too.
    if target_height != 0 && target_width == 0 {
        target_width = side_mult;
        target_height = (((height as f64 / width as f64).floor() as usize)
            .saturating_mul(side_mult))
        .min((max_patches / (pooling_kernel_size * pooling_kernel_size)) * side_mult);
    } else if target_width != 0 && target_height == 0 {
        target_height = side_mult;
        target_width = (((width as f64 / height as f64).floor() as usize)
            .saturating_mul(side_mult))
        .min((max_patches / (pooling_kernel_size * pooling_kernel_size)) * side_mult);
    }

    if target_height == 0 || target_width == 0 {
        // The reference raises only when *both* sides are zero and otherwise goes on to produce an
        // empty patch grid. Refusing here instead: an image that pools to nothing would be served
        // as a four-token prompt wrapped around a zero-row feature tensor, i.e. a confident
        // embedding of no content at all.
        return Err(MediaGeometryError::ImageTooSmall {
            width: src_w,
            height: src_h,
            target_width,
            target_height,
            side_mult,
        });
    }

    if target_height * target_width > target_px {
        return Err(MediaGeometryError::BudgetExceeded {
            width: src_w,
            height: src_h,
            target_width,
            target_height,
            target_px,
        });
    }
    Ok((target_height, target_width))
}

/// Soft tokens a `grid_rows x grid_cols` patch grid pools down to.
///
/// `side_mult = pooling_kernel_size * patch_size` guarantees both grid sides are multiples of
/// `pooling_kernel_size`, so this is exact. 39x60 -> 2340 / 9 = 260.
pub fn soft_tokens_for_grid(
    grid_rows: usize,
    grid_cols: usize,
    pooling_kernel_size: usize,
) -> usize {
    if pooling_kernel_size == 0 {
        return 0;
    }
    grid_rows * grid_cols / (pooling_kernel_size * pooling_kernel_size)
}

// -------------------------------------------------------------------------------------------
// Declarations and budget
// -------------------------------------------------------------------------------------------

/// What kind of payload this is, and the metadata its token count depends on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    /// An image, with the dimensions the client declared.
    ///
    /// `None` is accepted and ignored under [`MediaGeometry::OmniDeberta`], where the count cannot
    /// depend on them; under [`MediaGeometry::EmbeddingGemma2`] it is
    /// [`MediaGeometryError::DimensionsRequired`].
    Image {
        width: Option<u32>,
        height: Option<u32>,
    },
    /// An audio clip of a client-declared duration.
    Audio { duration_ms: u64 },
}

impl MediaKind {
    /// An image whose dimensions were not declared.
    pub fn image() -> Self {
        MediaKind::Image {
            width: None,
            height: None,
        }
    }

    /// An image whose dimensions were declared.
    pub fn sized_image(width: u32, height: u32) -> Self {
        MediaKind::Image {
            width: Some(width),
            height: Some(height),
        }
    }

    /// `"image"` / `"audio"`, for error messages and metrics labels.
    pub fn as_str(&self) -> &'static str {
        match self {
            MediaKind::Image { .. } => "image",
            MediaKind::Audio { .. } => "audio",
        }
    }
}

/// A payload as the client *describes* it, before any of it is read.
///
/// Deliberately byte-free: this and a [`MediaGeometry`] are the only things
/// [`media_token_budget`] is allowed to see, which is what keeps "refuse a 100 MB upload on its
/// declared size" from degrading into "refuse it after decoding 100 MB".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaDeclaration {
    pub kind: MediaKind,
    /// Size the client declared: the length of an inline base64 blob, or an explicit `size_bytes`
    /// field for a payload the server would fetch.
    pub declared_bytes: usize,
}

impl MediaDeclaration {
    /// An image with no declared dimensions.
    pub fn image(declared_bytes: usize) -> Self {
        Self {
            kind: MediaKind::image(),
            declared_bytes,
        }
    }

    /// An image with declared dimensions.
    pub fn sized_image(width: u32, height: u32, declared_bytes: usize) -> Self {
        Self {
            kind: MediaKind::sized_image(width, height),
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
        "this build accepts at most {limit} media item(s) per request, got {got}. Each item is \
         embedded as its own sequence, so split the request or send the items concurrently — they \
         are batched together either way."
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
    #[error("media payload at index {index}: {source}")]
    Geometry {
        index: usize,
        #[source]
        source: MediaGeometryError,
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

/// Tokens a batch of declared media payloads will occupy under `geometry`.
///
/// Checks, in this order and *before* any payload is read:
///
/// 1. the batch is non-empty;
/// 2. it holds at most [`MAX_MEDIA_ITEMS_PER_REQUEST`] items;
/// 3. no single payload declares more than `max_payload_bytes` — the cheap guard that stops a
///    100 MB upload at the door;
/// 4. every declaration has a computable token count under `geometry`;
/// 5. the summed sequence length fits in `max_batch_tokens`.
///
/// Returns that summed length, i.e. what the batch costs against `max_batch_tokens`. Exact in the
/// *declared* dimensions and duration, which a backend must verify against the decoded payload.
pub fn media_token_budget(
    declarations: &[MediaDeclaration],
    geometry: &MediaGeometry,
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
    for (index, declaration) in declarations.iter().enumerate() {
        let tokens = geometry
            .sequence_tokens(&declaration.kind)
            .map_err(|source| MediaBudgetError::Geometry { index, source })?;
        needed = needed.saturating_add(tokens);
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
/// Construct only through [`MediaItem::new`], which takes a [`MediaDeclaration`] and the same
/// [`MediaGeometry`] the budget used — the bytes cannot be attached to a count that was not
/// computed from a declaration first.
#[derive(Debug, Clone)]
pub struct MediaItem {
    pub kind: MediaKind,
    /// Declared MIME type, e.g. `image/png`. Advisory: a backend is expected to sniff.
    pub mime_type: String,
    /// Raw, **still-encoded** payload. Decoding happens inside the backend, never on the request
    /// path before the budget is checked.
    pub data: Vec<u8>,
    /// Sequence length this item was *admitted* for, from [`MediaGeometry::sequence_tokens`].
    ///
    /// Under [`MediaGeometry::OmniDeberta`] an image's splice length is exactly this. Everywhere
    /// else — audio in both families, images under [`MediaGeometry::EmbeddingGemma2`] — it is the
    /// splice length only if the payload really is shaped as declared: a backend recomputes the
    /// count from the decoded payload and refuses anything that wants *more* than this.
    pub admitted_tokens: usize,
}

impl MediaItem {
    /// Attach bytes to an already-budgeted declaration.
    ///
    /// Fails for exactly the reasons [`media_token_budget`] would have failed, so a caller that
    /// budgeted first can treat the error as unreachable.
    pub fn new(
        declaration: MediaDeclaration,
        geometry: &MediaGeometry,
        mime_type: String,
        data: Vec<u8>,
    ) -> Result<Self, MediaGeometryError> {
        let admitted_tokens = geometry.sequence_tokens(&declaration.kind)?;
        Ok(Self {
            kind: declaration.kind,
            mime_type,
            data,
            admitted_tokens,
        })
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

    /// The shipped OmniDeBERTa geometry.
    const OMNI: MediaGeometry = MediaGeometry::OmniDeberta {
        image_size: IMAGE_SIZE,
        patch_size: PATCH_SIZE,
    };

    /// The shipped EmbeddingGemma 2 geometry.
    const GEMMA: MediaGeometry = MediaGeometry::EmbeddingGemma2 {
        patch_size: 16,
        pooling_kernel_size: 3,
        max_soft_tokens: 280,
    };

    /// Layouts produced by running the real HF processors. These are the numbers the seam has to
    /// reproduce exactly, not bound.
    mod measured {
        /// OmniDeBERTa, one 256x256 image -> 261 ids:
        /// `[CLS] [EMBED] [IMG] [IMG_PATCH]*256 [/IMG] [SEP]`.
        pub const OMNI_IMAGE_IDS: usize = 261;
        /// OmniDeBERTa, 2.00 s @ 16 kHz -> 55 ids:
        /// `[CLS] [EMBED] [AUD] [AUD_FRAME]*50 [/AUD] [SEP]`.
        pub const OMNI_AUDIO_2S_IDS: usize = 55;
        /// EmbeddingGemma 2, the 384x256 fixture -> 264 ids:
        /// `<bos> <|image> <|image|>*260 <image|> <eos>`.
        pub const GEMMA_IMAGE_IDS: usize = 264;
        /// EmbeddingGemma 2, 2.00 s @ 16 kHz -> 54 ids:
        /// `<bos> <|audio> <|audio|>*50 <audio|> <eos>`.
        pub const GEMMA_AUDIO_2S_IDS: usize = 54;
        /// 32000 samples -> 199 mel frames, for both families.
        pub const AUDIO_2S_FRAMES: u64 = 199;
    }

    // ---- exactness against the measured layouts ----------------------------------------------

    #[test]
    fn omnideberta_image_is_exactly_261_ids() {
        assert_eq!(IMAGE_PATCH_TOKENS, 256);
        assert_eq!(OMNI.image_placeholder_tokens(None, None), Ok(256));
        assert_eq!(
            OMNI.sequence_tokens(&MediaKind::image()),
            Ok(measured::OMNI_IMAGE_IDS)
        );
    }

    #[test]
    fn omnideberta_audio_is_exactly_55_ids() {
        assert_eq!(
            audio_frames_for_samples(32_000),
            measured::AUDIO_2S_FRAMES,
            "32000 samples -> 199 frames"
        );
        assert_eq!(audio_tokens_for_frames(199), 50);
        assert_eq!(OMNI.audio_placeholder_tokens(2_000), 50);
        assert_eq!(
            OMNI.sequence_tokens(&MediaKind::Audio { duration_ms: 2_000 }),
            Ok(measured::OMNI_AUDIO_2S_IDS)
        );
    }

    /// The whole reason `MediaGeometry` exists: the fixture image costs a *different* number of
    /// tokens under each model, and both numbers are measured.
    #[test]
    fn the_same_image_costs_different_tokens_under_each_geometry() {
        let fixture = MediaKind::sized_image(384, 256);
        assert_eq!(
            OMNI.sequence_tokens(&fixture),
            Ok(measured::OMNI_IMAGE_IDS),
            "fixed square: 256 patches + 5 framing"
        );
        assert_eq!(
            GEMMA.sequence_tokens(&fixture),
            Ok(measured::GEMMA_IMAGE_IDS),
            "aspect preserving: 260 soft tokens + 4 framing"
        );
    }

    #[test]
    fn gemma_audio_is_exactly_54_ids() {
        assert_eq!(GEMMA.audio_placeholder_tokens(2_000), 50);
        assert_eq!(
            GEMMA.sequence_tokens(&MediaKind::Audio { duration_ms: 2_000 }),
            Ok(measured::GEMMA_AUDIO_2S_IDS)
        );
    }

    #[test]
    fn the_wrapper_lengths_are_five_and_four() {
        assert_eq!(OMNI.wrapper_tokens(), 5);
        assert_eq!(GEMMA.wrapper_tokens(), 4);
    }

    // ---- the aspect-ratio-preserving sizing rule ---------------------------------------------

    #[test]
    fn the_fixture_resizes_to_624x960_and_260_soft_tokens() {
        // PIL size is (w, h) = (384, 256); numpy/torch shape is (h, w) = (256, 384).
        let (th, tw) = aspect_ratio_preserving_size(256, 384, 16, 2520, 3).unwrap();
        assert_eq!((th, tw), (624, 960));
        assert_eq!((th / 16, tw / 16), (39, 60));
        assert_eq!(39 * 60, 2340);
        assert_eq!(soft_tokens_for_grid(39, 60, 3), 260);
        assert_eq!(
            GEMMA.image_placeholder_tokens(Some(384), Some(256)),
            Ok(260)
        );
    }

    #[test]
    fn a_square_image_uses_the_full_budget() {
        let (th, tw) = aspect_ratio_preserving_size(512, 512, 16, 2520, 3).unwrap();
        assert_eq!((th, tw), (768, 768));
        assert_eq!(soft_tokens_for_grid(48, 48, 3), 256);
        assert_eq!(
            GEMMA.image_placeholder_tokens(Some(512), Some(512)),
            Ok(256)
        );
    }

    /// No shape may exceed the cap the pixel budget is derived from, which is what makes
    /// `max_soft_tokens` a safe ceiling for the vision encoder's padded patch axis.
    #[test]
    fn no_shape_exceeds_max_soft_tokens() {
        for w in [1u32, 7, 16, 48, 100, 384, 960, 4000, 10_000] {
            for h in [1u32, 7, 16, 48, 100, 256, 624, 3000, 10_000] {
                if let Ok(tokens) = GEMMA.image_placeholder_tokens(Some(w), Some(h)) {
                    assert!(tokens <= 280, "{w}x{h} -> {tokens} soft tokens");
                    assert!(tokens > 0, "{w}x{h} -> 0 soft tokens");
                }
            }
        }
        assert_eq!(GEMMA.max_patches(), Some(2520));
        assert_eq!(OMNI.max_patches(), None);
    }

    /// Under the Gemma rule the count really does move with the shape, so budgeting it as a
    /// constant would be wrong in both directions.
    #[test]
    fn gemma_image_tokens_move_with_shape() {
        let tall = GEMMA
            .image_placeholder_tokens(Some(256), Some(1024))
            .unwrap();
        let square = GEMMA
            .image_placeholder_tokens(Some(512), Some(512))
            .unwrap();
        assert_ne!(tall, square);
        assert!(GEMMA.image_tokens_depend_on_shape());
        assert!(!OMNI.image_tokens_depend_on_shape());
    }

    /// The Gemma geometry cannot be budgeted without dimensions, and says so rather than guessing.
    #[test]
    fn gemma_refuses_an_undeclared_shape() {
        assert_eq!(
            GEMMA.image_placeholder_tokens(None, None),
            Err(MediaGeometryError::DimensionsRequired)
        );
        assert_eq!(
            GEMMA.image_placeholder_tokens(Some(384), None),
            Err(MediaGeometryError::DimensionsRequired)
        );
        // OmniDeBERTa is indifferent: the count cannot depend on them.
        assert_eq!(
            OMNI.image_placeholder_tokens(None, None),
            OMNI.image_placeholder_tokens(Some(4000), Some(3000))
        );
    }

    #[test]
    fn a_zero_dimension_is_refused() {
        assert_eq!(
            GEMMA.image_placeholder_tokens(Some(0), Some(10)),
            Err(MediaGeometryError::DimensionsInvalid {
                width: 0,
                height: 10
            })
        );
    }

    /// The sizing rule is **total** at any sane geometry: no real shape, however extreme, fails.
    ///
    /// Worth asserting because it is not obvious. Both sides flooring to zero would need
    /// `h/w < 1/max_soft_tokens` *and* `w/h < 1/max_soft_tokens`, which is unsatisfiable; and a
    /// single zero side is rescued by the reference's own branch (1x100000 becomes 48x13440, a
    /// 3x840 grid, exactly 280 soft tokens — the cap). So `ImageTooSmall` and `BudgetExceeded`
    /// are unreachable from user input and exist only to catch a malformed `config.json`.
    #[test]
    fn the_sizing_rule_is_total_for_real_shapes() {
        assert_eq!(
            GEMMA.image_placeholder_tokens(Some(1), Some(100_000)),
            Ok(280)
        );
        assert_eq!(
            GEMMA.image_placeholder_tokens(Some(100_000), Some(1)),
            Ok(280)
        );
        // 1x1 is *upscaled* to the budget (768x768, a 48x48 grid): the rule scales to a pixel
        // budget, it does not fit inside a box.
        assert_eq!(GEMMA.image_placeholder_tokens(Some(1), Some(1)), Ok(256));
        for w in [1u32, 2, 3, 17, 48, 49, 383, 384, 1000, 65_535] {
            for h in [1u32, 2, 3, 17, 48, 49, 255, 256, 1000, 65_535] {
                let tokens = GEMMA
                    .image_placeholder_tokens(Some(w), Some(h))
                    .unwrap_or_else(|e| panic!("{w}x{h} refused: {e}"));
                assert!((1..=280).contains(&tokens), "{w}x{h} -> {tokens}");
            }
        }
    }

    /// A `config.json` whose vision geometry is degenerate is refused rather than dividing by zero
    /// or splicing into an empty patch grid. This is the only way the guard can fire.
    #[test]
    fn a_malformed_vision_geometry_is_refused() {
        for broken in [
            MediaGeometry::EmbeddingGemma2 {
                patch_size: 0,
                pooling_kernel_size: 3,
                max_soft_tokens: 280,
            },
            MediaGeometry::EmbeddingGemma2 {
                patch_size: 16,
                pooling_kernel_size: 0,
                max_soft_tokens: 280,
            },
            MediaGeometry::EmbeddingGemma2 {
                patch_size: 16,
                pooling_kernel_size: 3,
                max_soft_tokens: 0,
            },
        ] {
            let err = broken
                .image_placeholder_tokens(Some(384), Some(256))
                .expect_err("a degenerate geometry must not produce a token count");
            assert!(
                matches!(err, MediaGeometryError::ImageTooSmall { .. }),
                "{broken:?} -> {err:?}"
            );
        }
    }

    /// A huge declaration cannot overflow: the sizing math is `f64` throughout.
    #[test]
    fn an_enormous_declaration_does_not_overflow() {
        let result = GEMMA.image_placeholder_tokens(Some(u32::MAX), Some(u32::MAX));
        // Whatever it decides, it must decide it without panicking, and within the cap.
        if let Ok(tokens) = result {
            assert!(tokens <= 280);
        }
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
            let tokens = GEMMA.audio_placeholder_tokens(ms);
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
        assert_eq!(OMNI.audio_placeholder_tokens(0), 1);
        assert_eq!(
            OMNI.sequence_tokens(&MediaKind::Audio { duration_ms: 0 }),
            Ok(1 + WRAPPER_TOKENS_WITH_EMBED)
        );
        assert_eq!(
            GEMMA.sequence_tokens(&MediaKind::Audio { duration_ms: 0 }),
            Ok(1 + WRAPPER_TOKENS_PLAIN)
        );
    }

    // ---- budget boundaries -------------------------------------------------------------------

    #[test]
    fn an_empty_batch_is_refused() {
        assert_eq!(
            media_token_budget(&[], &OMNI, MAX_BATCH_TOKENS, MAX_BYTES),
            Err(MediaBudgetError::Empty)
        );
    }

    #[test]
    fn a_single_image_is_admitted_for_its_exact_length() {
        assert_eq!(
            media_token_budget(
                &[MediaDeclaration::image(4_096)],
                &OMNI,
                MAX_BATCH_TOKENS,
                MAX_BYTES
            ),
            Ok(measured::OMNI_IMAGE_IDS)
        );
        assert_eq!(
            media_token_budget(
                &[MediaDeclaration::sized_image(384, 256, 4_096)],
                &GEMMA,
                MAX_BATCH_TOKENS,
                MAX_BYTES
            ),
            Ok(measured::GEMMA_IMAGE_IDS)
        );
    }

    /// Several items in one request are admitted, and charged the **sum** of their exact counts —
    /// never a padded figure, because every count is exact rather than a bound.
    #[test]
    fn several_items_are_charged_the_sum_of_their_exact_counts() {
        for n in 1..=MAX_MEDIA_ITEMS_PER_REQUEST {
            let declarations = vec![MediaDeclaration::image(4_096); n];
            assert_eq!(
                media_token_budget(&declarations, &OMNI, 4_096, MAX_BYTES),
                Ok(n * measured::OMNI_IMAGE_IDS),
                "{n} items"
            );
        }
    }

    /// One request still cannot monopolise a batch.
    #[test]
    fn more_items_than_the_limit_are_refused() {
        let got = MAX_MEDIA_ITEMS_PER_REQUEST + 1;
        assert_eq!(
            media_token_budget(
                &vec![MediaDeclaration::image(4_096); got],
                &OMNI,
                1 << 20,
                MAX_BYTES
            ),
            Err(MediaBudgetError::TooManyItems {
                got,
                limit: MAX_MEDIA_ITEMS_PER_REQUEST
            })
        );
    }

    /// A multi-item request is refused when its *sum* does not fit, so admitting several items
    /// cannot smuggle a batch past a budget one request would have been refused for.
    #[test]
    fn a_multi_item_request_is_refused_on_its_summed_cost() {
        let declarations = vec![MediaDeclaration::image(4_096); 4];
        let needed = 4 * measured::OMNI_IMAGE_IDS;
        assert_eq!(
            media_token_budget(&declarations, &OMNI, needed, MAX_BYTES),
            Ok(needed)
        );
        assert_eq!(
            media_token_budget(&declarations, &OMNI, needed - 1, MAX_BYTES),
            Err(MediaBudgetError::OverBudget {
                needed,
                max_batch_tokens: needed - 1,
            })
        );
    }

    /// `MediaBatch` lays several items out as consecutive sequences, exactly the way the text
    /// `Batch` lays out token runs.
    #[test]
    fn a_multi_item_batch_carries_consecutive_sequences() {
        let items: Vec<_> = [2_000u64, 1_000, 3_000]
            .iter()
            .map(|&ms| {
                MediaItem::new(
                    MediaDeclaration::audio(ms, 1_024),
                    &OMNI,
                    "audio/wav".to_string(),
                    vec![0u8; 8],
                )
                .expect("budgetable")
            })
            .collect();
        let admitted: Vec<usize> = items.iter().map(|i| i.admitted_tokens).collect();
        let batch = MediaBatch::from_items(items);

        assert_eq!(batch.len(), 3);
        assert_eq!(batch.pooled_indices, vec![0, 1, 2]);
        assert_eq!(batch.token_budget, admitted.iter().sum::<usize>());
        let mut running = 0u32;
        let mut expected = vec![0u32];
        for tokens in &admitted {
            running += *tokens as u32;
            expected.push(running);
        }
        assert_eq!(batch.cumulative_seq_lengths, expected);
    }

    /// The size gate fires on the declaration, before the token count is even reached — so an
    /// oversized payload is refused on its size, not on its (possibly tiny) token cost, and not on
    /// a missing dimension declaration.
    #[test]
    fn an_oversized_payload_is_refused_on_its_declared_size() {
        let huge = 100 * 1024 * 1024;
        assert_eq!(
            media_token_budget(
                &[MediaDeclaration::image(huge)],
                &GEMMA,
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
            &OMNI,
            MAX_BATCH_TOKENS,
            MAX_BYTES
        )
        .is_ok());
        assert!(matches!(
            media_token_budget(
                &[MediaDeclaration::image(MAX_BYTES + 1)],
                &OMNI,
                MAX_BATCH_TOKENS,
                MAX_BYTES
            ),
            Err(MediaBudgetError::PayloadTooLarge { .. })
        ));
    }

    /// A geometry failure is attributed to its position in the batch.
    #[test]
    fn an_unbudgetable_declaration_names_its_index() {
        assert_eq!(
            media_token_budget(
                &[MediaDeclaration::image(4_096)],
                &GEMMA,
                MAX_BATCH_TOKENS,
                MAX_BYTES
            ),
            Err(MediaBudgetError::Geometry {
                index: 0,
                source: MediaGeometryError::DimensionsRequired,
            })
        );
    }

    /// Exactly at `max_batch_tokens` is admitted; one token over is not.
    #[test]
    fn the_token_budget_boundary_is_inclusive() {
        let image = MediaDeclaration::image(4_096);
        let exact = measured::OMNI_IMAGE_IDS;
        assert_eq!(
            media_token_budget(&[image], &OMNI, exact, MAX_BYTES),
            Ok(exact)
        );
        assert_eq!(
            media_token_budget(&[image], &OMNI, exact - 1, MAX_BYTES),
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
        let needed = OMNI.sequence_tokens(&long.kind).unwrap();
        assert_eq!(needed, 15_005);
        assert_eq!(
            media_token_budget(&[long], &OMNI, 2_048, MAX_BYTES),
            Err(MediaBudgetError::OverBudget {
                needed,
                max_batch_tokens: 2_048,
            })
        );
        assert_eq!(
            media_token_budget(&[long], &OMNI, 16_384, MAX_BYTES),
            Ok(needed)
        );
    }

    /// A hostile duration saturates to `OverBudget` instead of wrapping or panicking.
    #[test]
    fn an_absurd_duration_saturates_to_over_budget() {
        let absurd = MediaDeclaration::audio(u64::MAX, 1_024);
        assert!(matches!(
            media_token_budget(&[absurd], &GEMMA, MAX_BATCH_TOKENS, MAX_BYTES),
            Err(MediaBudgetError::OverBudget { .. })
        ));
    }

    // ---- batch shape ---------------------------------------------------------------------------

    #[test]
    fn a_batch_carries_the_admitted_lengths() {
        let item = MediaItem::new(
            MediaDeclaration::image(4_096),
            &OMNI,
            "image/png".to_string(),
            vec![0u8; 8],
        )
        .expect("budgetable");
        assert_eq!(item.admitted_tokens, measured::OMNI_IMAGE_IDS);

        let batch = MediaBatch::from_items(vec![item]);
        assert_eq!(batch.len(), 1);
        assert!(!batch.is_empty());
        assert_eq!(
            batch.cumulative_seq_lengths,
            vec![0, measured::OMNI_IMAGE_IDS as u32]
        );
        assert_eq!(batch.token_budget, measured::OMNI_IMAGE_IDS);
        assert_eq!(batch.pooled_indices, vec![0]);
        assert!(batch.raw_indices.is_empty());
    }

    /// `MediaItem` is admitted for exactly what the budget charged — the two cannot drift, because
    /// they are the same call.
    #[test]
    fn an_item_is_admitted_for_what_the_budget_charged() {
        let declaration = MediaDeclaration::sized_image(384, 256, 4_096);
        let budget =
            media_token_budget(&[declaration], &GEMMA, MAX_BATCH_TOKENS, MAX_BYTES).unwrap();
        let item = MediaItem::new(declaration, &GEMMA, "image/png".to_string(), vec![0u8; 8])
            .expect("budgetable");
        assert_eq!(item.admitted_tokens, budget);
        assert_eq!(budget, measured::GEMMA_IMAGE_IDS);
    }

    #[test]
    fn unsupported_media_names_the_backend() {
        assert!(matches!(
            unsupported_media("candle"),
            BackendError::Unsupported(message) if message.contains("candle")
        ));
    }
}
