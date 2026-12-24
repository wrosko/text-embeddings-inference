//! Bit-exact Rust reimplementation of the **image** preprocessing of
//! `google/embeddinggemma-2` (`EmbeddingGemma2Processor` -> `Gemma4ImageProcessor`,
//! a `transformers` `TorchvisionBackend`).
//!
//! The vision encoder does **not** take an image: it takes *pre-flattened patches* plus 2D
//! position ids, and it returns features that are then fed to the text graph as an input.
//!
//! ```text
//! vision_encoder.onnx
//!   IN  pixel_values       f32 [n_img, max_patches, patch_size^2 * 3]
//!   IN  pixel_position_ids i64 [n_img, max_patches, 2]
//!   OUT image_features     f32 [n_soft_tokens, 512]
//! ```
//!
//! # Settings (`processor_config.json` -> `image_processor`)
//!
//! | setting | value |
//! |---|---|
//! | `do_convert_rgb` | `true` |
//! | `do_resize` | `true`, aspect-ratio preserving (no `size` key at all) |
//! | `resample` | `3` = `PILImageResampling.BICUBIC` |
//! | `do_rescale` / `rescale_factor` | `true` / `1/255` |
//! | `do_normalize` | **`false`** (`image_mean` `[0,0,0]`, `image_std` `[1,1,1]`) |
//! | `patch_size` | `16` |
//! | `max_soft_tokens` | `280` |
//! | `pooling_kernel_size` | `3` |
//!
//! Pipeline: convert to RGB -> aspect-ratio-preserving bicubic resize (in `u8` space) -> rescale
//! by `1/255` -> patchify -> pad patches with `0` and positions with `-1` up to
//! `max_patches = max_soft_tokens * pooling_kernel_size^2 = 2520`.
//!
//! # The four details that are easy to get wrong
//!
//! 1. **Target size.** The resize target comes from
//!    [`text_embeddings_backend_core::aspect_ratio_preserving_size`], deliberately the *same*
//!    function the request path budgets with, so the admitted token count and the spliced
//!    placeholder run cannot drift apart. It is not "fit inside a box": it scales to a pixel
//!    *budget* and floors both sides to a multiple of `pooling_kernel_size * patch_size`, so it
//!    happily **upscales**. For the 384x256 fixture it produces 960x624, a 60x39 patch grid.
//! 2. **Patch element order is HWC, patch order is row-major.** See [`patchify`].
//! 3. **Position ids are `(col, row)`, not `(row, col)`.** `torch.meshgrid(..., indexing="xy")`
//!    makes the *first* component the fast-varying one. See [`position_ids`].
//! 4. **The rescale is a single `f32` multiply.** Doing it in `f64` and rounding once at the end
//!    gives a different — and wrong — answer here. That is the exact opposite of the OmniDeBERTa
//!    path in [`super::image`], which needs the `f64` form. See [`super::gemma2_resize`].

use std::fmt;

use text_embeddings_backend_core::{aspect_ratio_preserving_size, soft_tokens_for_grid};

use super::gemma2_resize::{self, ResizeOptions};

/// `patch_size` from `processor_config.json`.
pub const PATCH_SIZE: usize = 16;
/// `pooling_kernel_size` from `processor_config.json`.
pub const POOLING_KERNEL_SIZE: usize = 3;
/// `max_soft_tokens` from `processor_config.json` (== `vision_soft_tokens_per_image` in
/// `config.json`). This is a **cap**, not the actual soft-token count.
pub const MAX_SOFT_TOKENS: usize = 280;
/// `rescale_factor` from `processor_config.json`.
pub const RESCALE_FACTOR: f64 = 0.00392156862745098;
/// Values `max_soft_tokens` is allowed to take (`_SUPPORTED_SOFT_TOKENS`).
pub const SUPPORTED_SOFT_TOKENS: [usize; 5] = [70, 140, 280, 560, 1120];

/// Position id written into the padding rows.
pub const POSITION_PAD: i64 = -1;

/// Everything `Gemma4ImageProcessor` reads off `processor_config.json`.
#[derive(Debug, Clone, Copy)]
pub struct ImageConfig {
    /// `patch_size`.
    pub patch_size: usize,
    /// `pooling_kernel_size`.
    pub pooling_kernel_size: usize,
    /// `max_soft_tokens`; must be one of [`SUPPORTED_SOFT_TOKENS`].
    pub max_soft_tokens: usize,
    /// `do_rescale`.
    pub do_rescale: bool,
    /// `rescale_factor`.
    pub rescale_factor: f64,
    /// `do_normalize`. `false` for this model, in which case `image_mean`/`image_std` are ignored
    /// entirely (`rescale_and_normalize` takes the `elif do_rescale` branch).
    pub do_normalize: bool,
    /// `image_mean`, only used when `do_normalize`.
    pub image_mean: [f64; 3],
    /// `image_std`, only used when `do_normalize`.
    pub image_std: [f64; 3],
    /// Resize kernel configuration; [`ResizeOptions::default`] is the reference.
    pub resize: ResizeOptions,
}

impl Default for ImageConfig {
    fn default() -> Self {
        Self {
            patch_size: PATCH_SIZE,
            pooling_kernel_size: POOLING_KERNEL_SIZE,
            max_soft_tokens: MAX_SOFT_TOKENS,
            do_rescale: true,
            rescale_factor: RESCALE_FACTOR,
            do_normalize: false,
            image_mean: [0.0, 0.0, 0.0],
            image_std: [1.0, 1.0, 1.0],
            resize: ResizeOptions::default(),
        }
    }
}

impl ImageConfig {
    /// Build the processor config from the geometry the request path budgeted against.
    ///
    /// Taking the three numbers from one place is the point: a checkpoint whose
    /// `vision_soft_tokens_per_image` differed from this module's default would otherwise be
    /// budgeted at one size and spliced at another.
    pub fn from_geometry(
        patch_size: usize,
        pooling_kernel_size: usize,
        max_soft_tokens: usize,
    ) -> Self {
        Self {
            patch_size,
            pooling_kernel_size,
            max_soft_tokens,
            ..Self::default()
        }
    }

    /// `max_patches = max_soft_tokens * pooling_kernel_size^2`.
    pub fn max_patches(&self) -> usize {
        self.max_soft_tokens * self.pooling_kernel_size * self.pooling_kernel_size
    }

    /// `patch_size^2 * 3`.
    pub fn patch_dim(&self) -> usize {
        self.patch_size * self.patch_size * 3
    }
}

/// Output of [`preprocess_image`].
#[derive(Debug, Clone)]
pub struct ImageInputs {
    /// `[max_patches * patch_dim]` row-major, i.e. `pixel_values[0]` of the `[1, 2520, 768]`
    /// reference tensor. Padding rows are all zero.
    pub pixel_values: Vec<f32>,
    /// `[max_patches * 2]` row-major `(col, row)` pairs; padding rows are `(-1, -1)`.
    pub position_ids: Vec<i64>,
    /// Padded patch count, `== max_patches` (2520). This is the first dimension the ONNX graph
    /// expects.
    pub n_patches: usize,
    /// Soft tokens actually produced: `real_patches / pooling_kernel_size^2`. 260 for the fixture.
    /// `vision_encoder.onnx` emits this many rows of `image_features`.
    pub n_soft_tokens: usize,
    /// Unpadded patch count (`grid_rows * grid_cols`), 2340 for the fixture.
    pub n_real_patches: usize,
    /// Patch rows, `resized_height / patch_size` (39).
    pub grid_rows: usize,
    /// Patch cols, `resized_width / patch_size` (60).
    pub grid_cols: usize,
    /// Resized height in pixels (624).
    pub resized_height: usize,
    /// Resized width in pixels (960).
    pub resized_width: usize,
    /// Decoded width in pixels, before the resize. Reported so the caller can say what the real
    /// shape was when it disagrees with the declaration.
    pub source_width: usize,
    /// Decoded height in pixels, before the resize.
    pub source_height: usize,
}

/// Errors.
#[derive(Debug)]
pub enum Error {
    /// `image` could not decode the bytes.
    Decode(image::ImageError),
    /// `max_soft_tokens` was not in [`SUPPORTED_SOFT_TOKENS`].
    UnsupportedSoftTokens(usize),
    /// The shared sizing rule refused this shape. Carries its own explanation.
    Size(text_embeddings_backend_core::MediaGeometryError),
    /// The real patch count is not a multiple of `pooling_kernel_size^2`.
    NotPoolable {
        n_patches: usize,
        pooling_kernel_size: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Decode(e) => write!(f, "image decode failed: {e}"),
            Error::UnsupportedSoftTokens(n) => {
                write!(
                    f,
                    "max_soft_tokens must be one of {SUPPORTED_SOFT_TOKENS:?}, got {n}"
                )
            }
            Error::Size(e) => write!(f, "{e}"),
            Error::NotPoolable {
                n_patches,
                pooling_kernel_size,
            } => write!(
                f,
                "{n_patches} patches is not divisible by pooling_kernel_size^2 = {}",
                pooling_kernel_size * pooling_kernel_size
            ),
        }
    }
}

impl std::error::Error for Error {}

impl From<image::ImageError> for Error {
    fn from(e: image::ImageError) -> Self {
        Error::Decode(e)
    }
}

impl From<text_embeddings_backend_core::MediaGeometryError> for Error {
    fn from(e: text_embeddings_backend_core::MediaGeometryError) -> Self {
        Error::Size(e)
    }
}

/// Port of `siglip2.convert_image_to_patches`.
///
/// Input is planar `CHW` (`3 x h x w`). The torch code is
///
/// ```text
/// image.reshape(C, nph, ps, npw, ps).permute(1, 3, 2, 4, 0).reshape(nph * npw, -1)
/// ```
///
/// so, explicitly:
///
/// * **patch iteration order**: row-major over the patch grid,
///   `patch_index = patch_row * grid_cols + patch_col` (the `(1, 3, ...)` prefix of the permute).
/// * **element order inside a patch**: `(py, px, c)` — i.e. **HWC**, channel fastest-varying (the
///   `(..., 2, 4, 0)` tail). A patch row of 16 pixels is 48 contiguous `f32` as `R,G,B,R,G,B,...`,
///   and the 16 pixel rows follow each other. It is *not* CHW-within-patch.
///
/// Output is `[grid_rows * grid_cols][patch_size^2 * 3]` flattened row-major.
pub fn patchify(chw: &[f32], h: usize, w: usize, patch_size: usize) -> Vec<f32> {
    let grid_rows = h / patch_size;
    let grid_cols = w / patch_size;
    let patch_dim = patch_size * patch_size * 3;
    let plane = h * w;
    let mut out = vec![0f32; grid_rows * grid_cols * patch_dim];
    for pr in 0..grid_rows {
        for pc in 0..grid_cols {
            let base = (pr * grid_cols + pc) * patch_dim;
            for py in 0..patch_size {
                let y = pr * patch_size + py;
                for px in 0..patch_size {
                    let x = pc * patch_size + px;
                    let dst = base + (py * patch_size + px) * 3;
                    for c in 0..3 {
                        out[dst + c] = chw[c * plane + y * w + x];
                    }
                }
            }
        }
    }
    out
}

/// 2D position ids for a `grid_rows x grid_cols` grid, padded to `max_patches`.
///
/// The torch code is
///
/// ```text
/// patch_grid = torch.meshgrid(arange(patch_width), arange(patch_height), indexing="xy")
/// stacked_grid = torch.stack(patch_grid, dim=-1)       # (H, W, 2)
/// real_positions = stacked_grid.reshape(n_patches, 2)
/// ```
///
/// With `indexing="xy"`, `meshgrid(a, b)` returns tensors of shape `(len(b), len(a))`, so
/// `stacked_grid[r][c] == (c, r)`. Flattened row-major that gives
/// **`position_ids[k] = (k % grid_cols, k / grid_cols)` = `(col, row)`** — the first component
/// varies fastest, which is why the fixture starts `[0,0],[1,0],[2,0],...` rather than
/// `[0,0],[0,1],...`. Equivalently `(x, y)` in pixel-space convention, in raster order.
///
/// Padding rows get [`POSITION_PAD`] (`-1`) in **both** components, matching
/// `pad_along_first_dim`'s `value=-1`. For the fixture that is `2520 - 2340 = 180` rows.
pub fn position_ids(grid_rows: usize, grid_cols: usize, max_patches: usize) -> Vec<i64> {
    let mut out = vec![POSITION_PAD; max_patches * 2];
    for r in 0..grid_rows {
        for c in 0..grid_cols {
            let k = r * grid_cols + c;
            out[k * 2] = c as i64;
            out[k * 2 + 1] = r as i64;
        }
    }
    out
}

/// Decode `bytes` and run the full reference pipeline.
pub fn preprocess_image(bytes: &[u8], cfg: &ImageConfig) -> Result<ImageInputs, Error> {
    // do_convert_rgb: PIL `.convert("RGB")` — drops alpha, expands grayscale.
    let img = image::load_from_memory(bytes)?.to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let interleaved = img.into_raw();
    // TorchvisionBackend.process_image: HWC -> CHW.
    let plane = w * h;
    let mut chw = vec![0u8; 3 * plane];
    for p in 0..plane {
        for c in 0..3 {
            chw[c * plane + p] = interleaved[p * 3 + c];
        }
    }
    preprocess_rgb_chw(&chw, h, w, cfg)
}

/// The pipeline from an already-decoded planar `CHW` RGB8 buffer.
pub fn preprocess_rgb_chw(
    chw: &[u8],
    h: usize,
    w: usize,
    cfg: &ImageConfig,
) -> Result<ImageInputs, Error> {
    if !SUPPORTED_SOFT_TOKENS.contains(&cfg.max_soft_tokens) {
        return Err(Error::UnsupportedSoftTokens(cfg.max_soft_tokens));
    }
    let max_patches = cfg.max_patches();

    // Step 1: aspect-ratio-preserving resize, in u8 space.
    //
    // Same call the request path budgets with, so the soft-token count below is the one the
    // client was charged for whenever it declared its real dimensions.
    let (th, tw) =
        aspect_ratio_preserving_size(h, w, cfg.patch_size, max_patches, cfg.pooling_kernel_size)?;
    let resized: Vec<u8> = if th == h && tw == w {
        chw.to_vec() // the processor short-circuits identity resizes
    } else {
        gemma2_resize::resize_bicubic(chw, 3, h, w, th, tw, &cfg.resize)
    };

    // Step 2: rescale (and, for this model, *no* normalize).
    //
    // `TorchvisionBackend.rescale` is `image * scale` on the uint8 tensor. Torch promotes
    // (uint8 tensor, python float) to float32 and casts the scalar to float32 first, so the
    // arithmetic is a single f32 multiply — reproduced here exactly. Doing it in f64 and
    // rounding once at the end gives a different (and wrong) answer for some levels.
    let scale = cfg.rescale_factor as f32;
    let mut lut = [[0f32; 256]; 3];
    for (c, channel) in lut.iter_mut().enumerate() {
        for (v, slot) in channel.iter_mut().enumerate() {
            let mut x = v as f32;
            if cfg.do_normalize {
                // Not taken for embeddinggemma-2; kept so the struct is honest.
                let r = if cfg.do_rescale {
                    x as f64 * cfg.rescale_factor
                } else {
                    x as f64
                };
                x = ((r - cfg.image_mean[c]) / cfg.image_std[c]) as f32;
            } else if cfg.do_rescale {
                x *= scale;
            }
            *slot = x;
        }
    }
    // Step 3: patchify.
    let grid_rows = th / cfg.patch_size;
    let grid_cols = tw / cfg.patch_size;
    let n_real = grid_rows * grid_cols;
    let pk2 = cfg.pooling_kernel_size * cfg.pooling_kernel_size;
    if !n_real.is_multiple_of(pk2) {
        return Err(Error::NotPoolable {
            n_patches: n_real,
            pooling_kernel_size: cfg.pooling_kernel_size,
        });
    }
    // Steps 2-5 fused: rescale, patchify and pad in one pass.
    //
    // Written separately they cost three full-size `f32` buffers — the rescaled plane, the
    // patch tensor, and the zero-padded `pixel_values` the patches are then copied into — for a
    // 960x624 image that is about 22 MB of allocation and traffic per request, which was
    // measurably more than the resize it followed. The LUT is applied straight into the final
    // padded tensor at the patch offset it belongs to, so the values are exactly the ones
    // [`patchify`] would have produced from a rescaled plane; the padding rows are the zeros the
    // allocation already provides.
    let patch_dim = cfg.patch_dim();
    let mut pixel_values = vec![0f32; max_patches * patch_dim];
    let rplane = th * tw;
    let patch_size = cfg.patch_size;
    for pr in 0..grid_rows {
        for pc in 0..grid_cols {
            let base = (pr * grid_cols + pc) * patch_dim;
            for py in 0..patch_size {
                let y = pr * patch_size + py;
                let row = y * tw + pc * patch_size;
                let dst = &mut pixel_values[base + py * patch_size * 3..][..patch_size * 3];
                for (px, pixel) in dst.chunks_exact_mut(3).enumerate() {
                    let p = row + px;
                    pixel[0] = lut[0][resized[p] as usize];
                    pixel[1] = lut[1][resized[rplane + p] as usize];
                    pixel[2] = lut[2][resized[2 * rplane + p] as usize];
                }
            }
        }
    }
    let pos = position_ids(grid_rows, grid_cols, max_patches);

    Ok(ImageInputs {
        pixel_values,
        position_ids: pos,
        n_patches: max_patches,
        n_soft_tokens: soft_tokens_for_grid(grid_rows, grid_cols, cfg.pooling_kernel_size),
        n_real_patches: n_real,
        grid_rows,
        grid_cols,
        resized_height: th,
        resized_width: tw,
        source_width: w,
        source_height: h,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use text_embeddings_backend_core::MediaGeometry;

    #[test]
    fn fixture_target_size() {
        // PIL size is (w, h) = (384, 256); numpy/torch shape is (h, w) = (256, 384).
        let (th, tw) = aspect_ratio_preserving_size(256, 384, 16, 2520, 3).unwrap();
        assert_eq!((th, tw), (624, 960));
        assert_eq!((th / 16, tw / 16), (39, 60));
        assert_eq!(39 * 60, 2340);
    }

    /// The fused rescale/patchify/pad writes exactly what the three separate steps wrote.
    ///
    /// [`preprocess_rgb_chw`] no longer materialises a rescaled plane and a patch tensor before
    /// the padded one; it applies the LUT straight into the final offsets. [`patchify`] is kept as
    /// the documented reference for the element order, and this is the check that the fused code
    /// still produces it, on the raw bits, at the shipped geometry.
    #[test]
    fn the_fused_rescale_and_patchify_matches_the_separate_steps() {
        let cfg = ImageConfig::default();
        let (h, w) = (64usize, 96usize);
        let mut state = 0x1234_5678_9abc_def0u64;
        let chw: Vec<u8> = (0..3 * h * w)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (state >> 56) as u8
            })
            .collect();

        let got = preprocess_rgb_chw(&chw, h, w, &cfg).expect("preprocesses");

        // The reference, written out as the three separate steps it used to be: resize, then
        // rescale the whole plane, then patchify it.
        let (th, tw) = (got.resized_height, got.resized_width);
        let resized = gemma2_resize::resize_bicubic(&chw, 3, h, w, th, tw, &cfg.resize);
        let scale = cfg.rescale_factor as f32;
        let scaled: Vec<f32> = resized.iter().map(|&v| v as f32 * scale).collect();
        let want = patchify(&scaled, th, tw, cfg.patch_size);

        let mismatch = got.pixel_values[..want.len()]
            .iter()
            .zip(&want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(mismatch, 0, "{mismatch} patch elements differ");
        assert!(
            got.pixel_values[want.len()..].iter().all(|&v| v == 0.0),
            "the padding rows are not zero"
        );
    }

    #[test]
    fn soft_tokens_60x39_is_260() {
        assert_eq!(soft_tokens_for_grid(39, 60, 3), 260);
        assert!(soft_tokens_for_grid(39, 60, 3) <= MAX_SOFT_TOKENS);
    }

    #[test]
    fn max_patches_is_2520() {
        assert_eq!(ImageConfig::default().max_patches(), 2520);
        assert_eq!(ImageConfig::default().patch_dim(), 16 * 16 * 3);
    }

    /// The processor config and the budget geometry are the same three numbers, read once.
    #[test]
    fn the_processor_config_matches_the_budget_geometry() {
        let geometry = MediaGeometry::EmbeddingGemma2 {
            patch_size: PATCH_SIZE,
            pooling_kernel_size: POOLING_KERNEL_SIZE,
            max_soft_tokens: MAX_SOFT_TOKENS,
        };
        let cfg = ImageConfig::from_geometry(PATCH_SIZE, POOLING_KERNEL_SIZE, MAX_SOFT_TOKENS);
        assert_eq!(Some(cfg.max_patches()), geometry.max_patches());
    }

    #[test]
    fn position_ids_first_component_varies_fastest() {
        let p = position_ids(39, 60, 2520);
        assert_eq!(&p[..16], &[0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0]);
        // wraps to the next row after grid_cols entries
        assert_eq!(&p[118..122], &[59, 0, 0, 1]);
        assert_eq!(&p[2339 * 2..2340 * 2], &[59, 38]);
        assert!(p[2340 * 2..].iter().all(|&v| v == -1));
        assert_eq!(p[2340 * 2..].len(), 180 * 2);
    }

    #[test]
    fn auto_precision_is_14() {
        let o = ResizeOptions::default();
        assert_eq!(gemma2_resize::auto_precision_for_axis(384, 960, &o), 14);
        assert_eq!(gemma2_resize::auto_precision_for_axis(256, 624, &o), 14);
    }

    #[test]
    fn square_image_uses_full_budget() {
        // sqrt(2520*256) = 803.2 -> floor to 16 * 48 = 768
        let (th, tw) = aspect_ratio_preserving_size(512, 512, 16, 2520, 3).unwrap();
        assert_eq!((th, tw), (768, 768));
        assert_eq!(soft_tokens_for_grid(48, 48, 3), 256);
    }

    /// A geometry this module does not implement is refused rather than silently reshaped.
    #[test]
    fn an_unsupported_soft_token_count_is_refused() {
        let cfg = ImageConfig {
            max_soft_tokens: 281,
            ..ImageConfig::default()
        };
        let err = preprocess_rgb_chw(&[0u8; 3 * 64 * 64], 64, 64, &cfg)
            .expect_err("281 is not a supported soft-token count");
        assert!(matches!(err, Error::UnsupportedSoftTokens(281)), "{err}");
    }

    /// End to end on a synthetic image: shapes, padding and the soft-token count all agree with
    /// what the budget would have charged for the same declared dimensions.
    #[test]
    fn a_synthetic_image_produces_the_budgeted_shape() {
        let (w, h) = (384usize, 256usize);
        let mut chw = vec![0u8; 3 * w * h];
        for (i, v) in chw.iter_mut().enumerate() {
            *v = (i % 251) as u8;
        }
        let cfg = ImageConfig::default();
        let out = preprocess_rgb_chw(&chw, h, w, &cfg).expect("preprocesses");

        assert_eq!((out.resized_height, out.resized_width), (624, 960));
        assert_eq!((out.grid_rows, out.grid_cols), (39, 60));
        assert_eq!(out.n_real_patches, 2340);
        assert_eq!(out.n_patches, 2520);
        assert_eq!(out.n_soft_tokens, 260);
        assert_eq!((out.source_width, out.source_height), (384, 256));
        assert_eq!(out.pixel_values.len(), 2520 * 768);
        assert_eq!(out.position_ids.len(), 2520 * 2);
        // The padding rows are exactly zero / -1.
        assert!(out.pixel_values[2340 * 768..].iter().all(|&v| v == 0.0));
        assert!(out.position_ids[2340 * 2..].iter().all(|&v| v == -1));

        let geometry = MediaGeometry::EmbeddingGemma2 {
            patch_size: PATCH_SIZE,
            pooling_kernel_size: POOLING_KERNEL_SIZE,
            max_soft_tokens: MAX_SOFT_TOKENS,
        };
        assert_eq!(
            geometry.image_placeholder_tokens(Some(w as u32), Some(h as u32)),
            Ok(out.n_soft_tokens),
            "the budget and the preprocessor must agree on the soft-token count"
        );
    }

    /// Rescale is a single `f32` multiply, not `f64`-then-round. The two disagree at some levels,
    /// and this model needs the `f32` form (the OmniDeBERTa module needs the other one).
    #[test]
    fn rescale_is_a_single_f32_multiply() {
        let scale = RESCALE_FACTOR as f32;
        let mut differs = 0;
        for v in 0u32..256 {
            let f32_way = v as f32 * scale;
            let f64_way = (v as f64 * RESCALE_FACTOR) as f32;
            if f32_way.to_bits() != f64_way.to_bits() {
                differs += 1;
            }
        }
        assert!(
            differs > 0,
            "if the two roundings agreed everywhere this distinction would not matter, and the \
             fixture would not have needed it"
        );
    }
}
