//! Bit-exact Rust reimplementation of the **image** preprocessing of
//! `google/embeddinggemma-2` (`EmbeddingGemma2Processor` -> `Gemma4ImageProcessor`,
//! a `transformers` `TorchvisionBackend`).
//!
//! The vision encoder does **not** take an image: it takes *pre-flattened patches*
//! plus 2D position ids.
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
//! Pipeline: convert to RGB -> aspect-ratio-preserving bicubic resize (in `u8`
//! space) -> rescale by `1/255` -> patchify -> pad patches with `0` and positions
//! with `-1` up to `max_patches = max_soft_tokens * pooling_kernel_size^2 = 2520`.
//!
//! # The three details that are easy to get wrong
//!
//! 1. **Target size.** [`aspect_ratio_preserving_size`] is a direct port of
//!    `get_aspect_ratio_preserving_size`. It is *not* "fit inside a box": it scales
//!    to a pixel *budget* and floors both sides to a multiple of
//!    `pooling_kernel_size * patch_size`, so it happily **upscales**. For the
//!    384x256 fixture it produces 960x624, i.e. a 60x39 patch grid.
//! 2. **Patch element order is HWC, patch order is row-major.** See
//!    [`patchify`].
//! 3. **Position ids are `(col, row)`, not `(row, col)`.** `torch.meshgrid(...,
//!    indexing="xy")` makes the *first* component the fast-varying one. See
//!    [`position_ids`].

use std::fmt;

pub mod resize;

use resize::ResizeOptions;

/// `patch_size` from `processor_config.json`.
pub const PATCH_SIZE: usize = 16;
/// `pooling_kernel_size` from `processor_config.json`.
pub const POOLING_KERNEL_SIZE: usize = 3;
/// `max_soft_tokens` from `processor_config.json` (== `vision_soft_tokens_per_image`
/// in `config.json`). This is a **cap**, not the actual soft-token count.
pub const MAX_SOFT_TOKENS: usize = 280;
/// `rescale_factor` from `processor_config.json`.
pub const RESCALE_FACTOR: f64 = 0.00392156862745098;
/// Values `max_soft_tokens` is allowed to take (`_SUPPORTED_SOFT_TOKENS`).
pub const SUPPORTED_SOFT_TOKENS: [usize; 5] = [70, 140, 280, 560, 1120];

/// Number of `f32` per patch: `patch_size^2 * 3`.
pub const PATCH_DIM: usize = PATCH_SIZE * PATCH_SIZE * 3;
/// `max_soft_tokens * pooling_kernel_size^2` — the padded first dimension of
/// `pixel_values` / `image_position_ids`.
pub const MAX_PATCHES: usize = MAX_SOFT_TOKENS * POOLING_KERNEL_SIZE * POOLING_KERNEL_SIZE;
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
    /// `do_normalize`. `false` for this model, in which case `image_mean`/`image_std`
    /// are ignored entirely (`rescale_and_normalize` takes the `elif do_rescale`
    /// branch).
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
    /// `max_patches = max_soft_tokens * pooling_kernel_size^2`.
    pub fn max_patches(&self) -> usize {
        self.max_soft_tokens * self.pooling_kernel_size * self.pooling_kernel_size
    }
    /// `patch_size^2 * 3`.
    pub fn patch_dim(&self) -> usize {
        self.patch_size * self.patch_size * 3
    }
}

/// Special token ids used to wrap the soft tokens.
///
/// These all come from `config.json`, so nothing is hardcoded in the pipeline; the
/// values below are the ones in the fixture's checkpoint.
#[derive(Debug, Clone, Copy)]
pub struct ImageSpecialIds {
    /// `bos_token` `<bos>` from `tokenizer_config.json`. Fixture: `2`.
    pub bos: i64,
    /// `boi_token_id` (`<|image>`) from `config.json`. Fixture: `255999`.
    pub boi: i64,
    /// `image_token_id` (`<|image|>`) from `config.json`, repeated once per soft
    /// token. Fixture: `258880`.
    pub image: i64,
    /// `eoi_token_id` (`<image|>`) from `config.json`. Fixture: `258882`.
    pub eoi: i64,
    /// `eos_token` `<eos>` from `tokenizer_config.json`. Fixture: `1`.
    pub eos: i64,
}

impl Default for ImageSpecialIds {
    /// The values read from `google/embeddinggemma-2`'s `config.json` /
    /// `tokenizer_config.json`.
    fn default() -> Self {
        Self { bos: 2, boi: 255999, image: 258880, eoi: 258882, eos: 1 }
    }
}

/// Output of [`preprocess_image`].
#[derive(Debug, Clone)]
pub struct ImageInputs {
    /// `[max_patches * patch_dim]` row-major, i.e. `pixel_values[0]` of the
    /// `[1, 2520, 768]` reference tensor. Padding rows are all zero.
    pub pixel_values: Vec<f32>,
    /// `[max_patches * 2]` row-major `(col, row)` pairs; padding rows are
    /// `(-1, -1)`.
    pub position_ids: Vec<i64>,
    /// Padded patch count, `== max_patches` (2520). This is the first dimension the
    /// ONNX graph expects.
    pub n_patches: usize,
    /// Soft tokens actually produced: `real_patches / pooling_kernel_size^2`. 260 for
    /// the fixture. `vision_encoder.onnx` emits this many rows of `image_features`.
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
}

/// Errors.
#[derive(Debug)]
pub enum Error {
    /// `image` could not decode the bytes.
    Decode(image::ImageError),
    /// `max_soft_tokens` was not in [`SUPPORTED_SOFT_TOKENS`].
    UnsupportedSoftTokens(usize),
    /// `get_aspect_ratio_preserving_size` raised: both sides floored to 0.
    ZeroSize { height: usize, width: usize, side_mult: usize },
    /// `get_aspect_ratio_preserving_size` raised: the result exceeds the budget.
    BudgetExceeded { target_height: usize, target_width: usize, target_px: usize },
    /// The real patch count is not a multiple of `pooling_kernel_size^2`.
    NotPoolable { n_patches: usize, pooling_kernel_size: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Decode(e) => write!(f, "image decode failed: {e}"),
            Error::UnsupportedSoftTokens(n) => {
                write!(f, "max_soft_tokens must be one of {SUPPORTED_SOFT_TOKENS:?}, got {n}")
            }
            Error::ZeroSize { height, width, side_mult } => write!(
                f,
                "attempting to resize {height}x{width} to a 0x0 image; resized side must be \
                 divisible by pooling_kernel_size * patch_size = {side_mult}"
            ),
            Error::BudgetExceeded { target_height, target_width, target_px } => write!(
                f,
                "resized to {target_height}x{target_width} which exceeds the {target_px}px budget"
            ),
            Error::NotPoolable { n_patches, pooling_kernel_size } => write!(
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

/// Port of `transformers.models.gemma4.image_processing_gemma4.get_aspect_ratio_preserving_size`.
///
/// Returns `(target_height, target_width)`: the largest size that (1) patchifies to
/// at most `max_patches` patches and (2) has both sides divisible by
/// `pooling_kernel_size * patch_size`.
///
/// ```text
/// total_px  = height * width
/// target_px = max_patches * patch_size^2
/// factor    = sqrt(target_px / total_px)
/// side_mult = pooling_kernel_size * patch_size
/// target_h  = floor(factor * height / side_mult) * side_mult
/// target_w  = floor(factor * width  / side_mult) * side_mult
/// ```
///
/// # Worked example — the fixture
///
/// `384x256` (w x h), `patch_size = 16`, `max_patches = 2520`,
/// `pooling_kernel_size = 3`:
///
/// * `total_px = 256 * 384 = 98304`
/// * `target_px = 2520 * 256 = 645120`
/// * `factor = sqrt(645120 / 98304) = sqrt(6.5625) = 2.5617376914898995`
/// * `ideal = (655.8048490214143, 983.7072735321215)` (h, w)
/// * `side_mult = 48`
/// * `target_height = floor(655.8048/48) * 48 = floor(13.6626) * 48 = 13 * 48 = 624`
/// * `target_width  = floor(983.7073/48) * 48 = floor(20.4939) * 48 = 20 * 48 = 960`
///
/// so the grid is `624/16 = 39` rows by `960/16 = 60` cols. **Why 39 and not 38 or
/// 40**: the height is quantised in steps of `side_mult = 48px = 3 patch rows`, so the
/// only reachable row counts are multiples of 3. 42 rows (672px) overshoots the ideal
/// 655.8px, 36 rows (576px) is one step short of the floor — 39 rows (624px) is the
/// largest multiple of 3 whose pixel height does not exceed 655.8. 38 and 40 are not
/// reachable at all because they are not multiples of `pooling_kernel_size`.
pub fn aspect_ratio_preserving_size(
    height: usize,
    width: usize,
    patch_size: usize,
    max_patches: usize,
    pooling_kernel_size: usize,
) -> Result<(usize, usize), Error> {
    let total_px = (height * width) as f64;
    let target_px = max_patches * patch_size * patch_size;
    let factor = (target_px as f64 / total_px).sqrt();
    let ideal_height = factor * height as f64;
    let ideal_width = factor * width as f64;
    let side_mult = pooling_kernel_size * patch_size;

    let mut target_height = (ideal_height / side_mult as f64).floor() as usize * side_mult;
    let mut target_width = (ideal_width / side_mult as f64).floor() as usize * side_mult;

    if target_height == 0 && target_width == 0 {
        return Err(Error::ZeroSize { height, width, side_mult });
    }

    let max_side_length = (max_patches / (pooling_kernel_size * pooling_kernel_size)) * side_mult;
    if target_height == 0 {
        target_height = side_mult;
        target_width = ((width as f64 / height as f64).floor() as usize * side_mult).min(max_side_length);
    } else if target_width == 0 {
        target_width = side_mult;
        target_height = ((height as f64 / width as f64).floor() as usize * side_mult).min(max_side_length);
    }

    if target_height * target_width > target_px {
        return Err(Error::BudgetExceeded { target_height, target_width, target_px });
    }
    Ok((target_height, target_width))
}

/// Soft tokens produced by a `grid_rows x grid_cols` patch grid under the default
/// 3x3 pooling: `grid_rows * grid_cols / pooling_kernel_size^2`.
///
/// For the fixture, `60 x 39 -> 2340 / 9 = 260`. Note `max_soft_tokens = 280` is only
/// a cap; the vision encoder emits 260 rows and the prompt carries 260 `<|image|>`
/// placeholders.
pub fn soft_tokens_for(grid_rows: usize, grid_cols: usize) -> usize {
    soft_tokens_for_pooling(grid_rows, grid_cols, POOLING_KERNEL_SIZE)
}

/// [`soft_tokens_for`] with an explicit pooling kernel.
pub fn soft_tokens_for_pooling(grid_rows: usize, grid_cols: usize, pooling_kernel_size: usize) -> usize {
    grid_rows * grid_cols / (pooling_kernel_size * pooling_kernel_size)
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
/// * **patch iteration order**: row-major over the patch grid, `patch_index =
///   patch_row * grid_cols + patch_col` (the `(1, 3, ...)` prefix of the permute).
/// * **element order inside a patch**: `(py, px, c)` — i.e. **HWC**, channel
///   fastest-varying (the `(..., 2, 4, 0)` tail). A patch row of 16 pixels is 48
///   contiguous `f32` as `R,G,B,R,G,B,...`, and the 16 pixel rows follow each other.
///   It is *not* CHW-within-patch.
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
/// With `indexing="xy"`, `meshgrid(a, b)` returns tensors of shape `(len(b), len(a))`,
/// so `stacked_grid[r][c] == (c, r)`. Flattened row-major that gives
/// **`position_ids[k] = (k % grid_cols, k / grid_cols)` = `(col, row)`** — the first
/// component varies fastest, which is why the fixture starts
/// `[0,0],[1,0],[2,0],...,[7,0]` rather than `[0,0],[0,1],...`. Equivalently: `(x, y)`
/// in pixel-space convention, laid out in raster order.
///
/// Padding rows get [`POSITION_PAD`] (`-1`) in **both** components, matching
/// `pad_along_first_dim`'s `value=-1`. For the fixture that is
/// `2520 - 2340 = 180` rows.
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

/// Decode `bytes` and run the full reference pipeline with [`ImageConfig::default`].
pub fn preprocess_image(bytes: &[u8]) -> Result<ImageInputs, Error> {
    preprocess_image_with(bytes, &ImageConfig::default())
}

/// [`preprocess_image`] with an explicit config (used by the parity tests to sweep
/// resize variants).
pub fn preprocess_image_with(bytes: &[u8], cfg: &ImageConfig) -> Result<ImageInputs, Error> {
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
pub fn preprocess_rgb_chw(chw: &[u8], h: usize, w: usize, cfg: &ImageConfig) -> Result<ImageInputs, Error> {
    if !SUPPORTED_SOFT_TOKENS.contains(&cfg.max_soft_tokens) {
        return Err(Error::UnsupportedSoftTokens(cfg.max_soft_tokens));
    }
    let max_patches = cfg.max_patches();

    // Step 1: aspect-ratio-preserving resize, in u8 space.
    let (th, tw) =
        aspect_ratio_preserving_size(h, w, cfg.patch_size, max_patches, cfg.pooling_kernel_size)?;
    let resized: Vec<u8> = if th == h && tw == w {
        chw.to_vec() // the processor short-circuits identity resizes
    } else {
        resize::resize_bicubic(chw, 3, h, w, th, tw, &cfg.resize)
    };

    // Step 2: rescale (and, for this model, *no* normalize).
    //
    // `TorchvisionBackend.rescale` is `image * scale` on the uint8 tensor. Torch
    // promotes (uint8 tensor, python float) to float32 and casts the scalar to
    // float32 first, so the arithmetic is a single f32 multiply — reproduced here
    // exactly. Doing it in f64 and rounding once at the end gives a different
    // (and wrong) answer for some levels.
    let scale = cfg.rescale_factor as f32;
    let mut lut = [[0f32; 256]; 3];
    for c in 0..3 {
        for (v, slot) in lut[c].iter_mut().enumerate() {
            let mut x = v as f32;
            if cfg.do_normalize {
                // Not taken for embeddinggemma-2; kept so the struct is honest.
                let r = if cfg.do_rescale { x as f64 * cfg.rescale_factor } else { x as f64 };
                x = ((r - cfg.image_mean[c]) / cfg.image_std[c]) as f32;
            } else if cfg.do_rescale {
                x *= scale;
            }
            *slot = x;
        }
    }
    let rplane = th * tw;
    let mut scaled = vec![0f32; 3 * rplane];
    for c in 0..3 {
        for p in 0..rplane {
            scaled[c * rplane + p] = lut[c][resized[c * rplane + p] as usize];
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
    let patches = patchify(&scaled, th, tw, cfg.patch_size);

    // Step 4+5: pad patches with 0 and positions with -1, up to max_patches.
    let patch_dim = cfg.patch_dim();
    let mut pixel_values = vec![0f32; max_patches * patch_dim];
    pixel_values[..patches.len()].copy_from_slice(&patches);
    let pos = position_ids(grid_rows, grid_cols, max_patches);

    Ok(ImageInputs {
        pixel_values,
        position_ids: pos,
        n_patches: max_patches,
        n_soft_tokens: soft_tokens_for_pooling(grid_rows, grid_cols, cfg.pooling_kernel_size),
        n_real_patches: n_real,
        grid_rows,
        grid_cols,
        resized_height: th,
        resized_width: tw,
    })
}

/// Build `input_ids` for a single image:
/// `[bos] [boi] [image] * n_soft_tokens [eoi] [eos]`.
///
/// With [`ImageSpecialIds::default`] and `n_soft_tokens = 260` this is the fixture's
/// 264-token `[2] [255999] [258880]*260 [258882] [1]`.
pub fn build_image_input_ids(n_soft_tokens: usize, ids: &ImageSpecialIds) -> Vec<i64> {
    let mut out = Vec::with_capacity(n_soft_tokens + 4);
    out.push(ids.bos);
    out.push(ids.boi);
    out.extend(std::iter::repeat_n(ids.image, n_soft_tokens));
    out.push(ids.eoi);
    out.push(ids.eos);
    out
}

/// Attention mask matching [`build_image_input_ids`] — all ones, length
/// `n_soft_tokens + 4`.
pub fn build_image_attention_mask(n_soft_tokens: usize) -> Vec<i64> {
    vec![1; n_soft_tokens + 4]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixture_target_size() {
        // PIL size is (w, h) = (384, 256); numpy/torch shape is (h, w) = (256, 384).
        let (th, tw) = aspect_ratio_preserving_size(256, 384, 16, 2520, 3).unwrap();
        assert_eq!((th, tw), (624, 960));
        assert_eq!((th / 16, tw / 16), (39, 60));
        assert_eq!(39 * 60, 2340);
    }

    #[test]
    fn soft_tokens_60x39_is_260() {
        assert_eq!(soft_tokens_for(39, 60), 260);
        assert_eq!(soft_tokens_for(60, 39), 260);
        assert!(soft_tokens_for(39, 60) <= MAX_SOFT_TOKENS);
    }

    #[test]
    fn max_patches_is_2520() {
        assert_eq!(MAX_PATCHES, 2520);
        assert_eq!(ImageConfig::default().max_patches(), 2520);
        assert_eq!(PATCH_DIM, 768);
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
        assert_eq!(resize::auto_precision_for_axis(384, 960, &o), 14);
        assert_eq!(resize::auto_precision_for_axis(256, 624, &o), 14);
    }

    #[test]
    fn input_ids_shape() {
        let ids = build_image_input_ids(260, &ImageSpecialIds::default());
        assert_eq!(ids.len(), 264);
        assert_eq!(build_image_attention_mask(260).len(), 264);
    }

    #[test]
    fn square_image_uses_full_budget() {
        // A square image: factor*side = sqrt(2520*256) = 803.2 -> floor to 16*48 = 768
        let (th, tw) = aspect_ratio_preserving_size(512, 512, 16, 2520, 3).unwrap();
        assert_eq!((th, tw), (768, 768));
        assert_eq!(soft_tokens_for(48, 48), 256);
    }
}
