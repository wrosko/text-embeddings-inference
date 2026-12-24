//! Gemma 4 vision tower: the image encoder shared by Gemma 4 and EmbeddingGemma 2.
//!
//! Vendored from `candle-transformers/src/models/gemma4/vision.rs` as of candle 0.11.1
//! (MIT OR Apache-2.0, Copyright the candle authors) and ported to the candle 0.8.4 this crate
//! pins. It was then changed wherever `transformers` 5.18 — the implementation that produced the
//! reference embeddings — disagrees with the original port:
//!
//! * **Weight layout.** The released `google/embeddinggemma-2` checkpoint stores every projection
//!   as `Gemma4ClippableLinear`, i.e. `<name>.linear.weight` (plus four clipping scalars when
//!   `use_clipped_linears` is set, which it is not for the vision tower). The original port loads
//!   `<name>.weight` and so cannot load this checkpoint at all. [`ClippableLinear`] accepts both.
//! * **RMSNorm offset.** `Gemma4RMSNorm` is `normed * weight`, with no `1 + weight` offset. The
//!   original port applies the Gemma 2/3-style `weight + 1`, which is a different model.
//! * **Input layout and padding.** `Gemma4ImageProcessor` does not hand the model an image: it
//!   hands it pre-flattened patches `(batch, max_patches, patch_size^2 * 3)` and their 2-D
//!   positions `(batch, max_patches, 2)`, zero-padded to a fixed `max_patches` with positions
//!   `(-1, -1)` marking the padding. The original port takes a `(1, C, H, W)` image, patchifies
//!   it itself and has no notion of padding. This port takes the processor's layout, masks the
//!   padded patches out of the attention, zeroes their position embeddings and hidden states
//!   before pooling (exactly as `Gemma4VisionModel.forward` does), and strips the empty pooling
//!   bins from the output.
//!
//! Everything else — axial 2-D RoPE with `H-H-W-W` frequency layout, Q/K RMSNorm plus an
//! unweighted V norm, attention scale `1.0`, four norms per layer, position-bucketed average
//! pooling scaled by `sqrt(hidden_size)` — is the original port, re-expressed over this crate's
//! `Linear` and `RMSNorm` layers so the CUDA path uses the same cuBLASLt / fused-norm kernels as
//! the text model.

use crate::layers::{HiddenAct, Linear, RMSNorm};
use candle::{DType, Device, IndexOp, Result, Tensor, D};
use candle_nn::VarBuilder;
use serde::Deserialize;

/// `vision_config.rope_parameters` — only `rope_theta` is read; `rope_type` must be `axial`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Gemma4VisionRopeParameters {
    pub rope_theta: f64,
    pub rope_type: Option<String>,
}

/// `vision_config` of a Gemma 4 / EmbeddingGemma 2 `config.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Gemma4VisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub hidden_activation: HiddenAct,
    pub rms_norm_eps: f32,
    pub patch_size: usize,
    pub position_embedding_size: usize,
    pub pooling_kernel_size: usize,
    #[serde(default)]
    pub standardize: bool,
    #[serde(default)]
    pub use_clipped_linears: bool,
    pub rope_parameters: Gemma4VisionRopeParameters,
}

impl Gemma4VisionConfig {
    /// `patch_size^2 * 3`: the width of one flattened patch row.
    pub fn patch_dim(&self) -> usize {
        self.patch_size * self.patch_size * 3
    }
}

/// Additive attention bias for a masked key. Large and finite rather than `-inf`, so that a fully
/// masked row (which cannot happen here, but costs nothing to guard) softmaxes to a uniform
/// distribution instead of `NaN`.
fn mask_value(dtype: DType) -> f32 {
    match dtype {
        DType::F16 => -30000.0,
        _ => -1e30,
    }
}

/// `Gemma4ClippableLinear`: a bias-free linear whose checkpoint name is `<prefix>.linear.weight`,
/// optionally clamping its input and output to four learned scalars.
///
/// Also accepts the plain `<prefix>.weight` layout, so the same type loads both the released
/// EmbeddingGemma 2 checkpoint and a Gemma 4 export that was saved before the wrapper existed.
#[derive(Debug)]
pub(crate) struct ClippableLinear {
    linear: Linear,
    bounds: Option<[f32; 4]>,
}

impl ClippableLinear {
    pub(crate) fn load(vb: VarBuilder, in_features: usize, out_features: usize) -> Result<Self> {
        let weight = if vb.contains_tensor("linear.weight") {
            vb.pp("linear").get((out_features, in_features), "weight")?
        } else {
            vb.get((out_features, in_features), "weight")?
        };
        let bounds = if vb.contains_tensor("input_min") {
            let scalar = |name: &str| -> Result<f32> {
                vb.get((), name)?.to_dtype(DType::F32)?.to_scalar::<f32>()
            };
            Some([
                scalar("input_min")?,
                scalar("input_max")?,
                scalar("output_min")?,
                scalar("output_max")?,
            ])
        } else {
            None
        };
        Ok(Self {
            linear: Linear::new(weight, None, None),
            bounds,
        })
    }

    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self.bounds {
            Some([input_min, input_max, output_min, output_max]) => self
                .linear
                .forward(&x.clamp(input_min, input_max)?)?
                .clamp(output_min, output_max),
            None => self.linear.forward(x),
        }
    }
}

// ── 2-D axial rotary embedding ──────────────────────────────────────────────

/// `Gemma4VisionRotaryEmbedding`: the same `head_dim / 4` inverse frequencies for both axes,
/// laid out `H-H-W-W` over the head dimension.
#[derive(Debug)]
struct VisionRotaryEmbedding {
    inv_freq: Tensor,
}

impl VisionRotaryEmbedding {
    fn new(head_dim: usize, theta: f64, device: &Device) -> Result<Self> {
        // `spatial_dim = head_dim / 2`, `inv_freq = 1 / theta^(arange(0, spatial_dim, 2) / spatial_dim)`
        let spatial_dim = head_dim / 2;
        let inv_freq: Vec<f32> = (0..spatial_dim)
            .step_by(2)
            .map(|i| (1.0 / theta.powf(i as f64 / spatial_dim as f64)) as f32)
            .collect();
        let n = inv_freq.len();
        Ok(Self {
            inv_freq: Tensor::from_vec(inv_freq, (1, 1, n), device)?,
        })
    }

    /// `positions`: `(batch, num_patches, 2)` as `(x, y)`. Returns `cos` and `sin` of shape
    /// `(batch, 1, num_patches, head_dim)`, ready to broadcast over the heads.
    fn forward(&self, positions: &Tensor, dtype: DType) -> Result<(Tensor, Tensor)> {
        let mut parts = Vec::with_capacity(2);
        for axis in 0..2 {
            let pos = positions
                .i((.., .., axis))?
                .to_dtype(DType::F32)?
                .unsqueeze(D::Minus1)?;
            let freqs = pos.broadcast_mul(&self.inv_freq)?;
            parts.push(Tensor::cat(&[&freqs, &freqs], D::Minus1)?);
        }
        let emb = Tensor::cat(&parts, D::Minus1)?;
        Ok((
            emb.cos()?.to_dtype(dtype)?.unsqueeze(1)?,
            emb.sin()?.to_dtype(dtype)?.unsqueeze(1)?,
        ))
    }
}

fn rotate_half(x: &Tensor) -> Result<Tensor> {
    let half = x.dim(D::Minus1)? / 2;
    let x1 = x.narrow(D::Minus1, 0, half)?;
    let x2 = x.narrow(D::Minus1, half, half)?;
    Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)
}

/// `apply_multidimensional_rope` for `ndim = 2`: each axis rotates its own half of the head
/// dimension independently.
fn apply_2d_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let head_dim = x.dim(D::Minus1)?;
    let per_axis = head_dim / 2;
    let mut parts = Vec::with_capacity(2);
    for axis in 0..2 {
        let x_part = x.narrow(D::Minus1, axis * per_axis, per_axis)?;
        let cos_part = cos.narrow(D::Minus1, axis * per_axis, per_axis)?;
        let sin_part = sin.narrow(D::Minus1, axis * per_axis, per_axis)?;
        parts.push(
            (x_part.broadcast_mul(&cos_part)? + rotate_half(&x_part)?.broadcast_mul(&sin_part)?)?,
        );
    }
    Tensor::cat(&parts, D::Minus1)
}

// ── Patch embedder ──────────────────────────────────────────────────────────

#[derive(Debug)]
struct PatchEmbedder {
    input_proj: Linear,
    /// `(2, position_embedding_size, hidden_size)`: one table per axis.
    position_embedding_table: Tensor,
}

impl PatchEmbedder {
    fn load(vb: VarBuilder, config: &Gemma4VisionConfig) -> Result<Self> {
        // NOTE: Unlike every other projection in the tower, `input_proj` is a plain `nn.Linear`
        let input_proj = Linear::new(
            vb.pp("input_proj")
                .get((config.hidden_size, config.patch_dim()), "weight")?,
            None,
            None,
        );
        let position_embedding_table = vb.get(
            (2, config.position_embedding_size, config.hidden_size),
            "position_embedding_table",
        )?;
        Ok(Self {
            input_proj,
            position_embedding_table,
        })
    }

    /// `pixel_values`: `(batch, num_patches, patch_dim)` in `[0, 1]` (rescaled, *not*
    /// normalized — the model does `2 * (x - 0.5)` itself). `positions`: `(batch, num_patches, 2)`
    /// with the lower bound already clamped to `0`. `padding`: `(batch, num_patches, 1)` of
    /// `u8`, `1` for a padded patch.
    fn forward(
        &self,
        pixel_values: &Tensor,
        positions: &Tensor,
        padding: &Tensor,
    ) -> Result<Tensor> {
        let dtype = self.position_embedding_table.dtype();
        let (b, n, _) = pixel_values.dims3()?;
        let hidden = self.position_embedding_table.dim(2)?;

        let patches = ((pixel_values.to_dtype(DType::F32)? - 0.5)? * 2.0)?.to_dtype(dtype)?;
        let patches = self.input_proj.forward(&patches)?;

        let mut position_embeddings = Vec::with_capacity(2);
        for axis in 0..2 {
            let idx = positions
                .i((.., .., axis))?
                .flatten_all()?
                .to_dtype(DType::U32)?;
            let table = self.position_embedding_table.i(axis)?;
            position_embeddings.push(table.index_select(&idx, 0)?.reshape((b, n, hidden))?);
        }
        let position_embeddings = (&position_embeddings[0] + &position_embeddings[1])?;
        // Padding patches get no position embedding at all
        let zeros = position_embeddings.zeros_like()?;
        let position_embeddings = padding
            .broadcast_as(position_embeddings.shape())?
            .where_cond(&zeros, &position_embeddings)?;

        patches + position_embeddings
    }
}

// ── Attention ───────────────────────────────────────────────────────────────

#[derive(Debug)]
struct VisionAttention {
    q_proj: ClippableLinear,
    k_proj: ClippableLinear,
    v_proj: ClippableLinear,
    o_proj: ClippableLinear,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    v_norm: RMSNorm,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,

    span: tracing::Span,
}

impl VisionAttention {
    fn load(vb: VarBuilder, config: &Gemma4VisionConfig) -> Result<Self> {
        let hidden = config.hidden_size;
        let head_dim = config.head_dim;
        let num_heads = config.num_attention_heads;
        let num_kv_heads = config.num_key_value_heads;
        Ok(Self {
            q_proj: ClippableLinear::load(vb.pp("q_proj"), hidden, num_heads * head_dim)?,
            k_proj: ClippableLinear::load(vb.pp("k_proj"), hidden, num_kv_heads * head_dim)?,
            v_proj: ClippableLinear::load(vb.pp("v_proj"), hidden, num_kv_heads * head_dim)?,
            o_proj: ClippableLinear::load(vb.pp("o_proj"), num_heads * head_dim, hidden)?,
            q_norm: RMSNorm::load(vb.pp("q_norm"), head_dim, config.rms_norm_eps)?,
            k_norm: RMSNorm::load(vb.pp("k_norm"), head_dim, config.rms_norm_eps)?,
            // NOTE: The norm over the value states has no weight
            v_norm: RMSNorm::new(
                Tensor::ones(head_dim, vb.dtype(), vb.device())?,
                config.rms_norm_eps,
            ),
            num_heads,
            num_kv_heads,
            head_dim,
            span: tracing::span!(tracing::Level::TRACE, "attention"),
        })
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attention_bias: Option<&Tensor>,
    ) -> Result<Tensor> {
        let _enter = self.span.enter();
        let (b, n, _) = hidden_states.dims3()?;

        let q =
            self.q_proj
                .forward(hidden_states)?
                .reshape((b, n, self.num_heads, self.head_dim))?;
        let k = self.k_proj.forward(hidden_states)?.reshape((
            b,
            n,
            self.num_kv_heads,
            self.head_dim,
        ))?;
        let v = self.v_proj.forward(hidden_states)?.reshape((
            b,
            n,
            self.num_kv_heads,
            self.head_dim,
        ))?;

        let (q, _) = self.q_norm.forward(&q, None)?;
        let (k, _) = self.k_norm.forward(&k, None)?;
        let (v, _) = self.v_norm.forward(&v, None)?;

        let q = apply_2d_rope(&q.transpose(1, 2)?.contiguous()?, cos, sin)?;
        let k = apply_2d_rope(&k.transpose(1, 2)?.contiguous()?, cos, sin)?;
        let v = v.transpose(1, 2)?.contiguous()?;

        let groups = self.num_heads / self.num_kv_heads;
        let k = candle_transformers::utils::repeat_kv(k, groups)?.contiguous()?;
        let v = candle_transformers::utils::repeat_kv(v, groups)?.contiguous()?;

        // NOTE: The attention scaling is 1.0, as both queries and keys are RMS-normalized
        let mut scores = q.matmul(&k.transpose(2, 3)?.contiguous()?)?;
        if let Some(bias) = attention_bias {
            scores = scores.broadcast_add(bias)?;
        }
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        let context = probs.matmul(&v)?;

        let context = context
            .transpose(1, 2)?
            .reshape((b, n, self.num_heads * self.head_dim))?;
        self.o_proj.forward(&context)
    }
}

// ── MLP ─────────────────────────────────────────────────────────────────────

#[derive(Debug)]
struct VisionMlp {
    gate_proj: ClippableLinear,
    up_proj: ClippableLinear,
    down_proj: ClippableLinear,
    act: HiddenAct,

    span: tracing::Span,
}

impl VisionMlp {
    fn load(vb: VarBuilder, config: &Gemma4VisionConfig) -> Result<Self> {
        Ok(Self {
            gate_proj: ClippableLinear::load(
                vb.pp("gate_proj"),
                config.hidden_size,
                config.intermediate_size,
            )?,
            up_proj: ClippableLinear::load(
                vb.pp("up_proj"),
                config.hidden_size,
                config.intermediate_size,
            )?,
            down_proj: ClippableLinear::load(
                vb.pp("down_proj"),
                config.intermediate_size,
                config.hidden_size,
            )?,
            act: config.hidden_activation.clone(),
            span: tracing::span!(tracing::Level::TRACE, "mlp"),
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let gate = self.act.forward(&self.gate_proj.forward(x)?)?;
        let up = self.up_proj.forward(x)?;
        self.down_proj.forward(&(gate * up)?)
    }
}

// ── Encoder layer ───────────────────────────────────────────────────────────

#[derive(Debug)]
struct VisionEncoderLayer {
    self_attn: VisionAttention,
    mlp: VisionMlp,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
    pre_feedforward_layernorm: RMSNorm,
    post_feedforward_layernorm: RMSNorm,

    span: tracing::Span,
}

impl VisionEncoderLayer {
    fn load(vb: VarBuilder, config: &Gemma4VisionConfig) -> Result<Self> {
        let hidden = config.hidden_size;
        let eps = config.rms_norm_eps;
        Ok(Self {
            self_attn: VisionAttention::load(vb.pp("self_attn"), config)?,
            mlp: VisionMlp::load(vb.pp("mlp"), config)?,
            input_layernorm: RMSNorm::load(vb.pp("input_layernorm"), hidden, eps)?,
            post_attention_layernorm: RMSNorm::load(
                vb.pp("post_attention_layernorm"),
                hidden,
                eps,
            )?,
            pre_feedforward_layernorm: RMSNorm::load(
                vb.pp("pre_feedforward_layernorm"),
                hidden,
                eps,
            )?,
            post_feedforward_layernorm: RMSNorm::load(
                vb.pp("post_feedforward_layernorm"),
                hidden,
                eps,
            )?,
            span: tracing::span!(tracing::Level::TRACE, "layer"),
        })
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attention_bias: Option<&Tensor>,
    ) -> Result<Tensor> {
        let _enter = self.span.enter();

        let (attn_states, _) = self.input_layernorm.forward(hidden_states, None)?;
        let attn_states = self
            .self_attn
            .forward(&attn_states, cos, sin, attention_bias)?;
        let (attn_states, _) = self.post_attention_layernorm.forward(&attn_states, None)?;

        // NOTE: Adds the attention output to the residual and normalizes it in a single step
        let (mlp_states, hidden_states) = self
            .pre_feedforward_layernorm
            .forward(&attn_states, Some(hidden_states))?;
        let mlp_states = self.mlp.forward(&mlp_states)?;
        let (mlp_states, _) = self.post_feedforward_layernorm.forward(&mlp_states, None)?;
        hidden_states + mlp_states
    }
}

// ── Pooling geometry (host side) ────────────────────────────────────────────

/// Everything about one batch's padding and pooling that is derived from the position ids alone.
///
/// Computed on the host: the position ids are a few thousand small integers that the processor
/// produced on the host in the first place, and candle 0.8 has no integer division or
/// `one_hot`, so this is both cheaper and clearer than doing it in tensor ops.
struct PoolingPlan {
    /// `(batch, num_patches)` row-major, `1` for a padded patch.
    padding: Vec<u8>,
    /// `(batch, num_patches)` row-major, the pooling bin of each patch (`0` for padding, which
    /// contributes nothing because its hidden state is zeroed first).
    bins: Vec<u32>,
    /// Per batch item, the bins that received at least one real patch, in bin order.
    valid_bins: Vec<Vec<u32>>,
}

impl PoolingPlan {
    fn new(
        position_ids: &[i64],
        batch: usize,
        num_patches: usize,
        k: usize,
        length: usize,
    ) -> Self {
        let mut padding = Vec::with_capacity(batch * num_patches);
        let mut bins = Vec::with_capacity(batch * num_patches);
        let mut valid_bins = Vec::with_capacity(batch);
        for item in 0..batch {
            let rows = &position_ids[item * num_patches * 2..(item + 1) * num_patches * 2];
            // `max_x = clamp(x, 0).max() + 1`, the number of patch columns
            let max_x = rows.chunks_exact(2).map(|p| p[0].max(0)).max().unwrap_or(0) + 1;
            let stride = (max_x as usize) / k;
            let mut filled = vec![false; length];
            for p in rows.chunks_exact(2) {
                let is_padding = p[0] == -1 && p[1] == -1;
                padding.push(is_padding as u8);
                let (x, y) = (p[0].max(0) as usize, p[1].max(0) as usize);
                let bin = (x / k + stride * (y / k)).min(length.saturating_sub(1));
                bins.push(bin as u32);
                // NOTE: Mirrors `~(weights == 0).all(dim=1)`: a padding patch is clamped to bin
                // 0 and so marks it filled, exactly as `F.one_hot` of the clamped index does
                filled[bin] = true;
            }
            valid_bins.push(
                filled
                    .iter()
                    .enumerate()
                    .filter_map(|(bin, &f)| f.then_some(bin as u32))
                    .collect(),
            );
        }
        Self {
            padding,
            bins,
            valid_bins,
        }
    }
}

// ── Vision tower ────────────────────────────────────────────────────────────

/// The Gemma 4 vision encoder, from flattened patches to soft tokens.
#[derive(Debug)]
pub struct Gemma4VisionTower {
    patch_embedder: PatchEmbedder,
    layers: Vec<VisionEncoderLayer>,
    rotary: VisionRotaryEmbedding,
    std_bias: Option<Tensor>,
    std_scale: Option<Tensor>,
    hidden_size: usize,
    pooling_kernel_size: usize,

    dtype: DType,
    device: Device,
    span: tracing::Span,
}

impl Gemma4VisionTower {
    pub fn load(vb: VarBuilder, config: &Gemma4VisionConfig) -> Result<Self> {
        if let Some(rope_type) = config.rope_parameters.rope_type.as_deref() {
            if rope_type != "axial" {
                candle::bail!(
                    "the Gemma 4 vision tower only supports `axial` RoPE, got `{rope_type}`"
                );
            }
        }
        if config.head_dim % 4 != 0 {
            candle::bail!(
                "the Gemma 4 vision tower needs `head_dim` divisible by 4 for axial RoPE, got {}",
                config.head_dim
            );
        }

        let patch_embedder = PatchEmbedder::load(vb.pp("patch_embedder"), config)?;
        let layers = (0..config.num_hidden_layers)
            .map(|i| VisionEncoderLayer::load(vb.pp(format!("encoder.layers.{i}")), config))
            .collect::<Result<Vec<_>>>()?;
        let rotary = VisionRotaryEmbedding::new(
            config.head_dim,
            config.rope_parameters.rope_theta,
            vb.device(),
        )?;
        let (std_bias, std_scale) = if config.standardize {
            (
                Some(
                    vb.get(config.hidden_size, "std_bias")?
                        .to_dtype(DType::F32)?,
                ),
                Some(
                    vb.get(config.hidden_size, "std_scale")?
                        .to_dtype(DType::F32)?,
                ),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            patch_embedder,
            layers,
            rotary,
            std_bias,
            std_scale,
            hidden_size: config.hidden_size,
            pooling_kernel_size: config.pooling_kernel_size,
            dtype: vb.dtype(),
            device: vb.device().clone(),
            span: tracing::span!(tracing::Level::TRACE, "vision_tower"),
        })
    }

    /// Encode a batch of images.
    ///
    /// `pixel_values`: `(batch, max_patches, patch_size^2 * 3)`, `f32` in `[0, 1]`, padding rows
    /// zero. `position_ids`: `(batch, max_patches, 2)` `i64` `(x, y)` pairs, padding rows
    /// `(-1, -1)`. Both exactly as `Gemma4ImageProcessor` produces them.
    ///
    /// Returns one `(num_soft_tokens, hidden_size)` tensor per image, in the model dtype, with
    /// the padding bins already stripped — `Gemma4VisionModel.forward`'s `last_hidden_state`
    /// split per image the way `EmbeddingGemma2Model.get_image_features` splits it.
    pub fn forward(&self, pixel_values: &Tensor, position_ids: &Tensor) -> Result<Vec<Tensor>> {
        let _enter = self.span.enter();

        let (batch, num_patches, _) = pixel_values.dims3()?;
        let k = self.pooling_kernel_size;
        let output_length = num_patches / (k * k);
        if output_length * k * k != num_patches {
            candle::bail!(
                "cannot pool {num_patches} patches with a {k}x{k} kernel: not a multiple of {}",
                k * k
            );
        }

        let position_ids = position_ids.to_device(&self.device)?;
        let pixel_values = pixel_values.to_device(&self.device)?;
        let plan = PoolingPlan::new(
            &position_ids.flatten_all()?.to_vec1::<i64>()?,
            batch,
            num_patches,
            k,
            output_length,
        );

        let padding = Tensor::from_slice(&plan.padding, (batch, num_patches, 1), &self.device)?;
        let clamped_positions = position_ids.clamp(0i64, i64::MAX)?;

        let hidden_states =
            self.patch_embedder
                .forward(&pixel_values, &clamped_positions, &padding)?;

        // Keys at padded patches are masked out; padded queries run but are discarded
        let attention_bias = if plan.padding.iter().any(|&p| p == 1) {
            let bias: Vec<f32> = plan
                .padding
                .iter()
                .map(|&p| if p == 1 { mask_value(self.dtype) } else { 0.0 })
                .collect();
            Some(
                Tensor::from_vec(bias, (batch, 1, 1, num_patches), &self.device)?
                    .to_dtype(self.dtype)?,
            )
        } else {
            None
        };

        let (cos, sin) = self.rotary.forward(&position_ids, self.dtype)?;

        let mut hidden_states = hidden_states;
        for layer in &self.layers {
            hidden_states = layer.forward(&hidden_states, &cos, &sin, attention_bias.as_ref())?;
        }

        // `Gemma4VisionPooler`: zero the padding, average each k x k bucket, scale by sqrt(hidden)
        let hidden_states = padding
            .broadcast_as(hidden_states.shape())?
            .where_cond(&hidden_states.zeros_like()?, &hidden_states)?
            .to_dtype(DType::F32)?;
        let pooled = if num_patches == output_length {
            hidden_states
        } else {
            let bins = Tensor::from_slice(&plan.bins, (batch, num_patches, 1), &self.device)?
                .broadcast_as((batch, num_patches, self.hidden_size))?
                .contiguous()?;
            Tensor::zeros(
                (batch, output_length, self.hidden_size),
                DType::F32,
                &self.device,
            )?
            .scatter_add(&bins, &(hidden_states / ((k * k) as f64))?, 1)?
        };
        let pooled = (pooled * (self.hidden_size as f64).sqrt())?;

        plan.valid_bins
            .iter()
            .enumerate()
            .map(|(item, valid)| {
                let indices = Tensor::from_slice(valid, valid.len(), &self.device)?;
                let mut tokens = pooled.i(item)?.index_select(&indices, 0)?;
                if let (Some(bias), Some(scale)) = (&self.std_bias, &self.std_scale) {
                    tokens = tokens.broadcast_sub(bias)?.broadcast_mul(scale)?;
                }
                tokens.to_dtype(self.dtype)
            })
            .collect()
    }
}
