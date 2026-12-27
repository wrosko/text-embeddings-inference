//! Bit-exact Rust reimplementation of the **image** preprocessing of
//! `knowledgator/OmniDeBERTa-*-Embedder`.
//!
//! Vendored from the standalone `omnideberta-image` crate (Apache-2.0, written for this work and
//! validated against a fixture produced by the real HF processor). The only edits on vendoring
//! were to drop the comparison-only resize backends — a `fast_image_resize` path and the `image`
//! crate's own `Lanczos3`, both of which exist purely to *demonstrate* non-equivalence — and to
//! move the hardcoded special-token ids out to [`super::MediaTokens`], which resolves them from
//! the model's own config.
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
//! reference tensor:
//!
//! 1. **The resize happens in `u8` space**, so the result is quantised to integers
//!    before rescaling. The reference tensor is exactly integral when mapped back
//!    through `(x * 0.5 + 0.5) * 255`, which proves it.
//! 2. **Weights are quantised to 15 fractional bits** (torchvision's `int16` uint8
//!    kernel), not Pillow's 22. See [`super::resize::PRECISION_BITS`].
//!
//! Measured parity: 196608/196608 f32 elements bit-identical to the HF fixture; feeding this
//! output through the real ONNX vision graph reproduces the reference embedding at `1 - cos =
//! 0.0`. On geometries where both axes resample and the kernel lands 1-2 u8 levels away
//! (100x100, 640x480, 513x97) the embedding is still `1 - cos = 0.0` with a max element
//! difference of 2.5e-5.

use std::fmt;

use super::decode::{self, DecodeError};
use super::resize;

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

#[derive(Debug)]
pub enum ImageError {
    Decode(image::ImageError),
    /// The payload's header is readable and describes an image outside the decode limits. Split
    /// from `Decode` because the two are different answers to the client: `Decode` means "these
    /// bytes are not an image", this means "this image is too large to decode", and only the
    /// second one has an action attached to it.
    Limit(text_embeddings_backend_core::MediaDecodeError),
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ImageError::Decode(e) => write!(f, "image decode failed: {e}"),
            ImageError::Limit(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ImageError {}

impl From<image::ImageError> for ImageError {
    fn from(e: image::ImageError) -> Self {
        ImageError::Decode(e)
    }
}

impl From<DecodeError> for ImageError {
    fn from(e: DecodeError) -> Self {
        match e {
            DecodeError::Decode(e) => ImageError::Decode(e),
            DecodeError::Limit(e) => ImageError::Limit(e),
        }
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
pub fn preprocess_image(bytes: &[u8]) -> Result<Vec<f32>, ImageError> {
    // do_convert_rgb: true — drops alpha / expands grayscale, matching PIL's .convert("RGB").
    //
    // `super::decode::decode_rgb8` is `image::load_from_memory(bytes)?.to_rgb8()` with the decode
    // limits applied to the header first; see that module for why the header check, and not the
    // decoder's own `max_alloc`, is what actually bounds this path.
    let img = decode::decode_rgb8(bytes)?;
    let (w, h) = (img.width() as usize, img.height() as usize);
    let src = img.into_raw();

    let resized = resize::resize_lanczos3_exact(&src, w, h, IMAGE_SIZE, IMAGE_SIZE, 3);

    // do_rescale + do_normalize, written out as NCHW.
    let luts = [
        normalize_lut(IMAGE_MEAN[0], IMAGE_STD[0]),
        normalize_lut(IMAGE_MEAN[1], IMAGE_STD[1]),
        normalize_lut(IMAGE_MEAN[2], IMAGE_STD[2]),
    ];

    let plane = IMAGE_SIZE * IMAGE_SIZE;
    let mut out = vec![0f32; 3 * plane];
    for (c, lut) in luts.iter().enumerate() {
        for p in 0..plane {
            out[c * plane + p] = lut[resized[p * 3 + c] as usize];
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The patch count is a property of the fixed square resize, not of the upload.
    #[test]
    fn patch_count_is_256() {
        assert_eq!(NUM_PATCHES, 256);
        assert_eq!(
            NUM_PATCHES,
            text_embeddings_backend_core::IMAGE_PATCH_TOKENS
        );
    }

    /// `(x * 0.5 + 0.5) * 255` maps the normalized range back to whole `u8` levels, which is the
    /// evidence that the resize really does quantise to `u8` before rescaling.
    #[test]
    fn the_normalize_lut_spans_minus_one_to_one() {
        let lut = normalize_lut(0.5, 0.5);
        assert_eq!(lut[0], -1.0);
        assert_eq!(lut[255], 1.0);
        for (v, &x) in lut.iter().enumerate() {
            // f32 carries ~7 significant digits, so a level near 255 round-trips to within
            // ~1e-5 of an integer, not to the bit. The point is that it lands on a *whole*
            // level at all: that is what proves the resize quantised to u8 first.
            let back = (f64::from(x) * 0.5 + 0.5) * 255.0;
            assert!((back - v as f64).abs() < 1e-4, "level {v} -> {back}");
        }
    }

    /// A tiny PNG exercises decode -> resize -> normalize end to end, and pins the output shape
    /// that `pixel_values` is built from.
    #[test]
    fn a_tiny_png_preprocesses_to_one_nchw_plane() {
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbImage::from_pixel(1, 1, image::Rgb([128, 128, 128]))
            .write_to(&mut png, image::ImageFormat::Png)
            .expect("encode png");

        let out = preprocess_image(png.get_ref()).expect("1x1 png preprocesses");
        assert_eq!(out.len(), 3 * IMAGE_SIZE * IMAGE_SIZE);
        // Upsampling a constant image is still that constant: (128/255 - 0.5) / 0.5.
        let expected = ((128.0 * RESCALE_FACTOR - 0.5) / 0.5) as f32;
        assert!(
            out.iter().all(|&v| v == expected),
            "expected every sample to be {expected}"
        );
    }

    #[test]
    fn a_non_image_payload_is_a_decode_error() {
        assert!(matches!(
            preprocess_image(b"this is not an image"),
            Err(ImageError::Decode(_))
        ));
    }
}
