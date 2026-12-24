//! Bit-exact Rust reimplementation of the **image** preprocessing of
//! `knowledgator/OmniDeBERTa-100M-A30M-Embedder`.
//!
//! Mirrors `OmniDebertaImageProcessor` (a `transformers` `TorchvisionBackend`) with the
//! settings from `processor_config.json`:
//!
//! | setting | value |
//! |---|---|
//! | `do_convert_rgb` | `true` |
//! | `do_resize` / `size` | `true` / `256 x 256` (fixed square, aspect ratio **not** preserved) |
//! | `resample` | `1` = `PILImageResampling.LANCZOS` |
//! | `do_rescale` / `rescale_factor` | `true` / `1/255` |
//! | `do_normalize` / `mean` / `std` | `true` / `0.5` / `0.5` (JSON overrides the class's IMAGENET_STANDARD_*) |
//! | `patch_size` | `16` |
//!
//! Order of operations: convert to RGB -> resize to 256x256 -> rescale -> normalize.
//!
//! Two details matter for exactness and were both determined empirically against the
//! reference tensor (see `tests/parity.rs`):
//!
//! 1. **The resize happens in `u8` space**, so the result is quantised to integers
//!    before rescaling. The reference tensor is exactly integral when mapped back
//!    through `x * 0.5 + 0.5) * 255`, which proves it.
//! 2. **Weights are quantised to 15 fractional bits** (torchvision's `int16` uint8
//!    kernel), not Pillow's 22. See [`resize::PRECISION_BITS`].

use std::fmt;

pub mod resize;

/// Target edge length (`size.height` == `size.width`).
pub const IMAGE_SIZE: usize = 256;
/// ViT patch size from `processor_config.json`.
pub const PATCH_SIZE: usize = 16;
/// Number of patch tokens for one 256x256 image: `(256/16)^2`.
pub const NUM_PATCHES: usize = (IMAGE_SIZE / PATCH_SIZE) * (IMAGE_SIZE / PATCH_SIZE);

/// `image_mean` from `processor_config.json` (overrides the class attribute).
pub const IMAGE_MEAN: [f64; 3] = [0.5, 0.5, 0.5];
/// `image_std` from `processor_config.json` (overrides the class attribute).
pub const IMAGE_STD: [f64; 3] = [0.5, 0.5, 0.5];
/// `rescale_factor` from `processor_config.json`.
pub const RESCALE_FACTOR: f64 = 0.00392156862745098;

// ---- special token ids (verified against the fixture) ----
/// `[CLS]` / bos.
pub const TOK_BOS: i64 = 1;
/// `[SEP]` / eos.
pub const TOK_EOS: i64 = 2;
/// `[EMBED]`.
pub const TOK_EMBED: i64 = 128009;
/// `[IMG]` / begin-of-image.
pub const TOK_BOI: i64 = 128001;
/// `[/IMG]` / end-of-image.
pub const TOK_EOI: i64 = 128002;
/// `[IMG_PATCH]`, repeated once per patch.
pub const TOK_IMG_PATCH: i64 = 128011;

/// Which resize backend to use. [`ResizeBackend::Exact`] is the only one that
/// reproduces the reference tensor bit-for-bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeBackend {
    /// Hand-written Pillow/torchvision-compatible fixed-point kernel. Bit-exact.
    Exact,
    /// `fast_image_resize` 6.x `Convolution(Lanczos3)`. Requires the `compare` feature.
    ///
    /// **Not** torchvision-equivalent for general input sizes: it keeps a
    /// high-precision intermediate between the two separable passes instead of
    /// round-tripping through `u8`, which costs up to 45 levels once both axes are
    /// resampled. It only coincides with the shipped fixture because that image's
    /// vertical pass is an exact identity.
    #[cfg(feature = "compare")]
    FastImageResize,
    /// The `image` crate's `FilterType::Lanczos3`. Same high-precision-intermediate
    /// caveat as [`ResizeBackend::FastImageResize`].
    ImageCrate,
    /// Fixed-radius Lanczos3 with no support scaling (diagnostic only).
    NoSupportScaling,
}

#[derive(Debug)]
pub enum Error {
    Decode(image::ImageError),
    Resize(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Decode(e) => write!(f, "image decode failed: {e}"),
            Error::Resize(e) => write!(f, "resize failed: {e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<image::ImageError> for Error {
    fn from(e: image::ImageError) -> Self {
        Error::Decode(e)
    }
}

/// Lookup table mapping a resized `u8` sample to its normalized `f32`.
///
/// The arithmetic is done in `f64` and rounded to `f32` exactly once. That single
/// rounding is what makes the output bit-identical to the reference tensor; doing
/// `(v as f32 / 255.0 - 0.5) / 0.5` in `f32` double-rounds and leaves 52737 of 196608
/// elements off by one ULP (5.8e-8).
fn normalize_lut(mean: f64, std: f64) -> [f32; 256] {
    let mut lut = [0f32; 256];
    for (v, slot) in lut.iter_mut().enumerate() {
        *slot = ((v as f64 * RESCALE_FACTOR - mean) / std) as f32;
    }
    lut
}

/// Decode `bytes`, convert to RGB, resize to 256x256 and normalize.
///
/// Returns a `[3, 256, 256]` NCHW `f32` tensor in channel order **RGB**
/// (`196608` elements). This is `pixel_values[0]`.
pub fn preprocess_image(bytes: &[u8]) -> Result<Vec<f32>, Error> {
    preprocess_image_with(bytes, ResizeBackend::Exact)
}

/// Like [`preprocess_image`] but lets you pick the resize backend (for comparison).
pub fn preprocess_image_with(bytes: &[u8], backend: ResizeBackend) -> Result<Vec<f32>, Error> {
    // do_convert_rgb: true — drops alpha / expands grayscale, matching PIL's .convert("RGB").
    let img = image::load_from_memory(bytes)?.to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let src = img.into_raw();

    let resized = resize_rgb(&src, w, h, IMAGE_SIZE, IMAGE_SIZE, backend)?;

    // do_rescale + do_normalize, written out as NCHW.
    let lut_r = normalize_lut(IMAGE_MEAN[0], IMAGE_STD[0]);
    let lut_g = normalize_lut(IMAGE_MEAN[1], IMAGE_STD[1]);
    let lut_b = normalize_lut(IMAGE_MEAN[2], IMAGE_STD[2]);
    let luts = [lut_r, lut_g, lut_b];

    let plane = IMAGE_SIZE * IMAGE_SIZE;
    let mut out = vec![0f32; 3 * plane];
    for c in 0..3 {
        let lut = &luts[c];
        for p in 0..plane {
            out[c * plane + p] = lut[resized[p * 3 + c] as usize];
        }
    }
    Ok(out)
}

/// Resize an interleaved RGB8 buffer with the chosen backend.
pub fn resize_rgb(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    backend: ResizeBackend,
) -> Result<Vec<u8>, Error> {
    match backend {
        ResizeBackend::Exact => Ok(resize::resize_lanczos3_exact(
            src, src_w, src_h, dst_w, dst_h, 3,
        )),
        ResizeBackend::NoSupportScaling => Ok(resize::resize_lanczos3_no_support_scaling(
            src, src_w, src_h, dst_w, dst_h, 3,
        )),
        ResizeBackend::ImageCrate => {
            let buf: image::RgbImage =
                image::ImageBuffer::from_raw(src_w as u32, src_h as u32, src.to_vec())
                    .ok_or_else(|| Error::Resize("bad buffer".into()))?;
            let out = image::imageops::resize(
                &buf,
                dst_w as u32,
                dst_h as u32,
                image::imageops::FilterType::Lanczos3,
            );
            Ok(out.into_raw())
        }
        #[cfg(feature = "compare")]
        ResizeBackend::FastImageResize => {
            use fast_image_resize as fir;
            let src_img = fir::images::Image::from_vec_u8(
                src_w as u32,
                src_h as u32,
                src.to_vec(),
                fir::PixelType::U8x3,
            )
            .map_err(|e| Error::Resize(e.to_string()))?;
            let mut dst_img =
                fir::images::Image::new(dst_w as u32, dst_h as u32, fir::PixelType::U8x3);
            let mut resizer = fir::Resizer::new();
            let opts = fir::ResizeOptions::new()
                .resize_alg(fir::ResizeAlg::Convolution(fir::FilterType::Lanczos3));
            resizer
                .resize(&src_img, &mut dst_img, &opts)
                .map_err(|e| Error::Resize(e.to_string()))?;
            Ok(dst_img.into_vec())
        }
    }
}

/// Build the `input_ids` for a single image with `n_patches` patch tokens.
///
/// Layout (261 tokens for one 256x256 image):
/// `[BOS] [EMBED] [IMG] [IMG_PATCH] * n_patches [/IMG] [EOS]`
pub fn build_image_input_ids(n_patches: usize) -> Vec<i64> {
    let mut ids = Vec::with_capacity(n_patches + 5);
    ids.push(TOK_BOS);
    ids.push(TOK_EMBED);
    ids.push(TOK_BOI);
    ids.extend(std::iter::repeat_n(TOK_IMG_PATCH, n_patches));
    ids.push(TOK_EOI);
    ids.push(TOK_EOS);
    ids
}

/// Attention mask for [`build_image_input_ids`] — all ones.
pub fn build_image_attention_mask(n_patches: usize) -> Vec<i64> {
    vec![1; n_patches + 5]
}

/// Number of patch tokens produced for a `width x height` image after resizing.
pub fn num_patches_for(width: usize, height: usize) -> usize {
    let _ = (width, height); // the processor always resizes to a fixed square
    NUM_PATCHES
}
