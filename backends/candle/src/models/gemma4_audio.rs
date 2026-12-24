//! Gemma 4 audio tower: the Conformer speech encoder shared by Gemma 4 and EmbeddingGemma 2.
//!
//! Vendored from `candle-transformers/src/models/gemma4/audio.rs` as of candle 0.11.1 (MIT OR
//! Apache-2.0, Copyright the candle authors), with the fixes from
//! `michaelfeil/candle` pull request #9 ("Fix shared Gemma 4 audio encoder for EmbeddingGemma 2",
//! merged 2026-10-07 into that fork, same MIT OR Apache-2.0 licence) folded in, then ported to
//! the candle 0.8.4 this crate pins. The shipped 0.11.1 encoder cannot load the released
//! `google/embeddinggemma-2` weights; the four changes that PR makes are each load-bearing here:
//!
//! * **Clipped nested linears.** Every projection is a `Gemma4ClippableLinear`: the weight is
//!   `<name>.linear.weight` and four scalars `input_min` / `input_max` / `output_min` /
//!   `output_max` clamp the activations around it. `relative_k_proj` and `output_proj` are the
//!   only plain linears.
//! * **Weighted SSCP normalization.** `subsample_conv_projection.layer{0,1}.norm.weight` is a
//!   learned `LayerNorm` scale (no bias). The original port used an unweighted norm.
//! * **Strict attention horizon.** `transformers`' `sliding_window_mask_function((left, right))`
//!   admits a key at distance `d = q - k` iff `0 <= d < left` or `0 < -d < right`. With
//!   `attention_context_left = 13` that is **12** keys per query; the original port admitted 13.
//!   This changes the output and was verified against the reference embeddings.
//! * **FP32 convolutions and activations.** The convolution weights are kept in `f32` (candle's
//!   CUDA conv has no bf16/f16 kernels for these shapes) and SiLU / GLU / the norms evaluate in
//!   `f32` before a single rounding to the activation dtype, as PyTorch does.
//!
//! Mask convention: this port takes and returns **validity** masks (`1` = real frame), matching
//! `Gemma4AudioModel.forward`'s `attention_mask` input and `attention_mask` output. The original
//! port used `1` = padding internally; every site that read a mask was flipped.

use crate::layers::{Linear, RMSNorm};
use crate::models::gemma4_vision::ClippableLinear;
use candle::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{Conv2d, Conv2dConfig, VarBuilder};
use serde::Deserialize;

/// `audio_config` of a Gemma 4 / EmbeddingGemma 2 `config.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Gemma4AudioConfig {
    #[serde(default = "default_input_feat_size")]
    pub input_feat_size: usize,
    pub hidden_size: usize,
    pub output_proj_dims: Option<usize>,
    pub attention_chunk_size: usize,
    pub attention_context_left: usize,
    pub attention_context_right: usize,
    pub attention_invalid_logits_value: f64,
    pub attention_logit_cap: f64,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub conv_kernel_size: usize,
    pub residual_weight: f64,
    pub subsampling_conv_channels: Vec<usize>,
    pub rms_norm_eps: f32,
    pub gradient_clipping: f64,
    #[serde(default)]
    pub use_clipped_linears: bool,
}

fn default_input_feat_size() -> usize {
    128
}

impl Gemma4AudioConfig {
    /// Width of the soft tokens this tower emits: `output_proj_dims` if the final projection
    /// exists, else `hidden_size`.
    pub fn output_dim(&self) -> usize {
        self.output_proj_dims.unwrap_or(self.hidden_size)
    }
}

/// `nn.LayerNorm(elementwise_affine=True, bias=False)` over the channel axis of the SSCP blocks,
/// evaluated in `f32`.
#[derive(Debug)]
struct SscpLayerNorm {
    weight: Tensor,
    eps: f64,
}

impl SscpLayerNorm {
    fn load(vb: VarBuilder, dim: usize, eps: f32) -> Result<Self> {
        let weight = if vb.contains_tensor("weight") {
            vb.get(dim, "weight")?.to_dtype(DType::F32)?
        } else {
            // A Gemma 4 export saved before the norm had a weight
            Tensor::ones(dim, DType::F32, vb.device())?
        };
        Ok(Self {
            weight,
            eps: eps as f64,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dtype = x.dtype();
        let x = x.to_dtype(DType::F32)?;
        let dim = x.dim(D::Minus1)? as f64;
        let mean = x.mean_keepdim(D::Minus1)?;
        let x = x.broadcast_sub(&mean)?;
        let var = (x.sqr()?.sum_keepdim(D::Minus1)? / dim)?;
        let x = x.broadcast_div(&(var + self.eps)?.sqrt()?)?;
        x.broadcast_mul(&self.weight)?.to_dtype(dtype)
    }
}

/// `x.silu()` evaluated in `f32` and rounded once, as PyTorch does for every activation dtype.
fn silu_f32(x: &Tensor) -> Result<Tensor> {
    x.to_dtype(DType::F32)?.silu()?.to_dtype(x.dtype())
}

// ── Sub-sampling convolutional projection ───────────────────────────────────

/// One `Gemma4AudioSubSampleConvProjectionLayer`: masked 3x3 / stride-2 conv, channel
/// `LayerNorm`, ReLU.
#[derive(Debug)]
struct SscpConvBlock {
    conv: Conv2d,
    norm: SscpLayerNorm,
}

impl SscpConvBlock {
    fn load(vb: VarBuilder, in_channels: usize, out_channels: usize, eps: f32) -> Result<Self> {
        // NOTE: `padding = 1` is applied symmetrically on both axes, as `nn.Conv2d(padding=1)`
        // does; the weights are kept in `f32` and the input is cast around the convolution
        let conv = candle_nn::conv2d_no_bias(
            in_channels,
            out_channels,
            3,
            Conv2dConfig {
                padding: 1,
                stride: 2,
                dilation: 1,
                groups: 1,
            },
            vb.pp("conv").to_dtype(DType::F32),
        )?;
        let norm = SscpLayerNorm::load(vb.pp("norm"), out_channels, eps)?;
        Ok(Self { conv, norm })
    }

    /// `x`: `(batch, channels, time, freq)`. `valid`: `(batch, time)` `u8`, `1` for a real
    /// frame. Returns the activations and the validity mask sub-sampled by the time stride.
    fn forward(&self, x: &Tensor, valid: &Tensor) -> Result<(Tensor, Tensor)> {
        let dtype = x.dtype();
        // Zero the padded frames before they can leak into their neighbours through the kernel
        let x = x.broadcast_mul(&valid.to_dtype(dtype)?.unsqueeze(1)?.unsqueeze(D::Minus1)?)?;
        let x = self
            .conv
            .forward(&x.to_dtype(DType::F32)?)?
            .to_dtype(dtype)?;
        let t_out = x.dim(2)?;

        // `mask[:, ::2]`
        let t_in = valid.dim(1)?;
        let indices: Vec<u32> = (0..t_out).map(|i| (i * 2).min(t_in - 1) as u32).collect();
        let valid = valid.index_select(&Tensor::from_vec(indices, t_out, valid.device())?, 1)?;

        // Norm over the channel axis: `(b, c, t, f) -> (b, t, f, c) -> norm -> back`, then ReLU
        let x = self.norm.forward(&x.permute((0, 2, 3, 1))?.contiguous()?)?;
        let x = x.permute((0, 3, 1, 2))?.contiguous()?.relu()?;
        Ok((x, valid))
    }
}

#[derive(Debug)]
struct SubSampleConvProjection {
    layer0: SscpConvBlock,
    layer1: SscpConvBlock,
    input_proj_linear: Linear,
}

impl SubSampleConvProjection {
    fn load(vb: VarBuilder, config: &Gemma4AudioConfig) -> Result<Self> {
        let [c0, c1] = match config.subsampling_conv_channels[..] {
            [c0, c1] => [c0, c1],
            _ => candle::bail!(
                "the Gemma 4 audio tower expects two `subsampling_conv_channels`, got {:?}",
                config.subsampling_conv_channels
            ),
        };
        // Two stride-2 / kernel-3 / pad-1 convolutions over the frequency axis
        let f0 = (config.input_feat_size + 2 - 3) / 2 + 1;
        let f1 = (f0 + 2 - 3) / 2 + 1;

        let layer0 = SscpConvBlock::load(vb.pp("layer0"), 1, c0, config.rms_norm_eps)?;
        let layer1 = SscpConvBlock::load(vb.pp("layer1"), c0, c1, config.rms_norm_eps)?;
        let input_proj_linear = Linear::new(
            vb.pp("input_proj_linear")
                .get((config.hidden_size, c1 * f1), "weight")?,
            None,
            None,
        );
        Ok(Self {
            layer0,
            layer1,
            input_proj_linear,
        })
    }

    /// `features`: `(batch, time, mel)`. Returns `(batch, time / 4, hidden)` and its validity.
    fn forward(&self, features: &Tensor, valid: &Tensor) -> Result<(Tensor, Tensor)> {
        let x = features.unsqueeze(1)?;
        let (x, valid) = self.layer0.forward(&x, valid)?;
        let (x, valid) = self.layer1.forward(&x, &valid)?;

        // `(b, c, t, f) -> (b, t, f, c) -> (b, t, f * c)`
        let (b, c, t, f) = x.dims4()?;
        let x = x
            .permute((0, 2, 3, 1))?
            .contiguous()?
            .reshape((b, t, f * c))?;
        Ok((self.input_proj_linear.forward(&x)?, valid))
    }
}

// ── Relative position bias ──────────────────────────────────────────────────

/// `Gemma4AudioRelPositionalEncoding` plus the `relative_k_proj` and the `_rel_shift` of
/// `Gemma4AudioAttention`: the Transformer-XL style position term of the blocked attention.
#[derive(Debug)]
struct RelativePositionEmbedding {
    relative_k_proj: Linear,
    /// `(1, span, hidden)` sinusoidal embedding of the relative positions
    /// `context_size / 2, ..., 0`, precomputed once in `f32`.
    position_embeddings: Tensor,
    context_size: usize,
}

impl RelativePositionEmbedding {
    fn load(vb: VarBuilder, config: &Gemma4AudioConfig, context_size: usize) -> Result<Self> {
        let hidden = config.hidden_size;
        let num_heads = config.num_attention_heads;
        let head_dim = hidden / num_heads;
        let relative_k_proj = Linear::new(
            vb.pp("relative_k_proj")
                .get((num_heads * head_dim, hidden), "weight")?,
            None,
            None,
        );

        // `position_ids = arange(context_size // 2, -1, -1)`
        let positions: Vec<f32> = (0..=(context_size / 2)).rev().map(|p| p as f32).collect();
        let span = positions.len();
        let num_timescales = hidden / 2;
        let log_increment = (10_000f64.ln()) / (num_timescales.saturating_sub(1).max(1)) as f64;
        let inv_timescales: Vec<f32> = (0..num_timescales)
            .map(|i| (-(log_increment * i as f64)).exp() as f32)
            .collect();
        let positions = Tensor::from_vec(positions, (span, 1), vb.device())?;
        let inv_timescales = Tensor::from_vec(inv_timescales, (1, num_timescales), vb.device())?;
        let scaled = positions.broadcast_mul(&inv_timescales)?;
        let position_embeddings =
            Tensor::cat(&[scaled.sin()?, scaled.cos()?], D::Minus1)?.unsqueeze(0)?;

        Ok(Self {
            relative_k_proj,
            position_embeddings,
            context_size,
        })
    }

    /// `queries`: `(batch, blocks, chunk, heads, head_dim)`, `keys`: `(batch, blocks, context,
    /// heads, head_dim)`, both `f32`. Returns the attention logits `(batch, heads, blocks,
    /// chunk, context)` before soft-capping.
    fn forward(&self, queries: &Tensor, keys: &Tensor, dtype: DType) -> Result<Tensor> {
        let (b, blocks, chunk, heads, head_dim) = queries.dims5()?;
        let context = keys.dim(2)?;

        // `relative_k_proj(position_embeddings)` is evaluated in the model dtype, as in PyTorch
        let span = self.position_embeddings.dim(1)?;
        let rel_keys = self
            .relative_k_proj
            .forward(&self.position_embeddings.to_dtype(dtype)?)?
            .to_dtype(DType::F32)?
            .reshape((span, heads, head_dim))?;

        // `(b, blocks, chunk, heads, hd) -> (b, heads, blocks, chunk, hd)`
        let q = queries.permute((0, 3, 1, 2, 4))?.contiguous()?;
        // `(b, blocks, context, heads, hd) -> (b, heads, blocks, hd, context)`
        let k = keys.permute((0, 3, 1, 4, 2))?.contiguous()?;

        let term_ac = q
            .reshape((b * heads * blocks, chunk, head_dim))?
            .matmul(&k.reshape((b * heads * blocks, head_dim, context))?)?
            .reshape((b, heads, blocks, chunk, context))?;

        // `(span, heads, hd) -> (heads, hd, span)`, broadcast over the batch
        let rel_keys = rel_keys
            .permute((1, 2, 0))?
            .contiguous()?
            .unsqueeze(0)?
            .broadcast_as((b, heads, head_dim, span))?
            .contiguous()?
            .reshape((b * heads, head_dim, span))?;
        let term_bd = q
            .reshape((b * heads, blocks * chunk, head_dim))?
            .matmul(&rel_keys)?
            .reshape((b, heads, blocks, chunk, span))?;

        // `_rel_shift`: pad to `context + 1`, flatten the last two axes, drop the tail, reshape
        let term_bd = term_bd
            .pad_with_zeros(D::Minus1, 0, self.context_size + 1 - span)?
            .reshape((b, heads, blocks, chunk * (self.context_size + 1)))?
            .narrow(D::Minus1, 0, chunk * self.context_size)?
            .reshape((b, heads, blocks, chunk, self.context_size))?;

        term_ac + term_bd
    }
}

// ── Blocked local attention ─────────────────────────────────────────────────

#[derive(Debug)]
struct ConformerAttention {
    q_proj: ClippableLinear,
    k_proj: ClippableLinear,
    v_proj: ClippableLinear,
    post: ClippableLinear,
    relative_position_embedding: RelativePositionEmbedding,
    /// `softplus(per_dim_scale)`, `(1, 1, 1, head_dim)` in `f32`.
    per_dim_scale: Tensor,
    norm_pre_attn: RMSNorm,
    norm_post_attn: RMSNorm,
    /// `(1, 1, 1, chunk, context)` `u8`: `1` where the strict `(left, right)` horizon admits the
    /// key, independent of padding.
    horizon_mask: Tensor,
    num_heads: usize,
    head_dim: usize,
    chunk_size: usize,
    max_past_horizon: usize,
    max_future_horizon: usize,
    context_size: usize,
    q_scale: f64,
    k_scale: f64,
    softcap: f64,
    invalid_logits_value: f64,
    gradient_clipping: f64,

    span: tracing::Span,
}

impl ConformerAttention {
    fn load(vb: VarBuilder, config: &Gemma4AudioConfig) -> Result<Self> {
        let hidden = config.hidden_size;
        let num_heads = config.num_attention_heads;
        let head_dim = hidden / num_heads;
        let chunk_size = config.attention_chunk_size;
        let max_past_horizon = config.attention_context_left.saturating_sub(1);
        let max_future_horizon = config.attention_context_right;
        let context_size = chunk_size + max_past_horizon + max_future_horizon;

        let attn = vb.pp("self_attn");
        let relative_position_embedding =
            RelativePositionEmbedding::load(attn.clone(), config, context_size)?;
        let per_dim_scale = attn.get(head_dim, "per_dim_scale")?.to_dtype(DType::F32)?;
        // `softplus(x) = log(1 + exp(x))`
        let per_dim_scale = (per_dim_scale.exp()? + 1.0)?
            .log()?
            .reshape((1, 1, 1, head_dim))?;

        // `sliding_window_mask_function((left - 1, right))` in block coordinates: query `i` of a
        // block sits at context offset `i + max_past_horizon`, so `d = i + past - j`
        let mut horizon = vec![0u8; chunk_size * context_size];
        for i in 0..chunk_size {
            for j in 0..context_size {
                let d = i as isize + max_past_horizon as isize - j as isize;
                let admitted = (d >= 0 && d < max_past_horizon as isize)
                    || (d < 0 && -d < max_future_horizon as isize);
                horizon[i * context_size + j] = admitted as u8;
            }
        }
        let horizon_mask =
            Tensor::from_vec(horizon, (1, 1, 1, chunk_size, context_size), vb.device())?;

        Ok(Self {
            q_proj: ClippableLinear::load(attn.pp("q_proj"), hidden, num_heads * head_dim)?,
            k_proj: ClippableLinear::load(attn.pp("k_proj"), hidden, num_heads * head_dim)?,
            v_proj: ClippableLinear::load(attn.pp("v_proj"), hidden, num_heads * head_dim)?,
            post: ClippableLinear::load(attn.pp("post"), hidden, hidden)?,
            relative_position_embedding,
            per_dim_scale,
            norm_pre_attn: RMSNorm::load(vb.pp("norm_pre_attn"), hidden, config.rms_norm_eps)?,
            norm_post_attn: RMSNorm::load(vb.pp("norm_post_attn"), hidden, config.rms_norm_eps)?,
            horizon_mask,
            num_heads,
            head_dim,
            chunk_size,
            max_past_horizon,
            max_future_horizon,
            context_size,
            q_scale: (head_dim as f64).powf(-0.5) / 2f64.ln(),
            k_scale: (1.0 + std::f64::consts::E).ln() / 2f64.ln(),
            softcap: config.attention_logit_cap,
            invalid_logits_value: config.attention_invalid_logits_value,
            gradient_clipping: config.gradient_clipping,
            span: tracing::span!(tracing::Level::TRACE, "attention"),
        })
    }

    /// `(b, t, ...) -> (b, blocks, chunk, ...)`, zero-padding the time axis up to a whole block.
    fn convert_to_block(&self, x: &Tensor) -> Result<Tensor> {
        let dims = x.dims();
        let (b, t) = (dims[0], dims[1]);
        let blocks = t.div_ceil(self.chunk_size);
        let x = x.pad_with_zeros(1, 0, blocks * self.chunk_size - t)?;
        let mut shape = vec![b, blocks, self.chunk_size];
        shape.extend_from_slice(&dims[2..]);
        x.reshape(shape)
    }

    /// `(b, t, ...) -> (b, blocks, context, ...)`: for every block, the keys from
    /// `max_past_horizon` before it to `max_future_horizon` after it.
    fn extract_block_context(&self, x: &Tensor, blocks: usize) -> Result<Tensor> {
        let x = x.pad_with_zeros(
            1,
            self.max_past_horizon,
            self.max_future_horizon + self.chunk_size - 1,
        )?;
        let windows = (0..blocks)
            .map(|i| x.narrow(1, i * self.chunk_size, self.context_size))
            .collect::<Result<Vec<_>>>()?;
        Tensor::stack(&windows, 1)
    }

    /// `x`: `(b, t, hidden)`, `valid`: `(b, t)` `u8`. Includes the pre/post norms, the clamps
    /// and the residual of `Gemma4AudioLayer` around the attention.
    fn forward(&self, x: &Tensor, valid: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let residual = x;
        let (b, t, _) = x.dims3()?;
        let dtype = x.dtype();

        let x = x.clamp(-self.gradient_clipping, self.gradient_clipping)?;
        let (x, _) = self.norm_pre_attn.forward(&x, None)?;

        let shape = (b, t, self.num_heads, self.head_dim);
        let q = self
            .q_proj
            .forward(&x)?
            .to_dtype(DType::F32)?
            .reshape(shape)?;
        let k = self
            .k_proj
            .forward(&x)?
            .to_dtype(DType::F32)?
            .reshape(shape)?;
        let v = self
            .v_proj
            .forward(&x)?
            .to_dtype(DType::F32)?
            .reshape(shape)?;

        let q = (q * self.q_scale)?.broadcast_mul(&self.per_dim_scale)?;
        let k = (k * self.k_scale)?;

        let q = self.convert_to_block(&q)?;
        let blocks = q.dim(1)?;
        let k = self.extract_block_context(&k, blocks)?;
        let v = self.extract_block_context(&v, blocks)?;

        let logits = self.relative_position_embedding.forward(&q, &k, dtype)?;
        let logits = ((logits / self.softcap)?.tanh()? * self.softcap)?;

        // Mask: the key is a real frame *and* inside the strict horizon of the query
        let key_valid = self
            .extract_block_context(&valid.unsqueeze(D::Minus1)?, blocks)?
            .reshape((b, 1, blocks, 1, self.context_size))?;
        let mask = key_valid
            .broadcast_mul(&self.horizon_mask)?
            .broadcast_as(logits.shape())?
            .contiguous()?;
        let invalid = Tensor::new(self.invalid_logits_value as f32, logits.device())?
            .broadcast_as(logits.shape())?;
        let logits = mask.where_cond(&logits, &invalid)?;
        let probs = candle_nn::ops::softmax_last_dim(&logits)?;

        // `(b, heads, blocks, chunk, context) @ (b, heads, blocks, context, hd)`
        let v = v.permute((0, 3, 1, 2, 4))?.contiguous()?;
        let context = probs
            .reshape((
                b * self.num_heads * blocks,
                self.chunk_size,
                self.context_size,
            ))?
            .matmul(&v.reshape((
                b * self.num_heads * blocks,
                self.context_size,
                self.head_dim,
            ))?)?
            .reshape((b, self.num_heads, blocks, self.chunk_size, self.head_dim))?
            // `-> (b, blocks, chunk, heads, hd) -> (b, blocks * chunk, hidden)`
            .permute((0, 2, 3, 1, 4))?
            .contiguous()?
            .reshape((b, blocks * self.chunk_size, self.num_heads * self.head_dim))?
            .narrow(1, 0, t)?
            .to_dtype(dtype)?;

        let out = self
            .post
            .forward(&context)?
            .clamp(-self.gradient_clipping, self.gradient_clipping)?;
        let (out, _) = self.norm_post_attn.forward(&out, None)?;
        residual + out
    }
}

// ── Feed-forward ────────────────────────────────────────────────────────────

#[derive(Debug)]
struct ConformerFeedForward {
    pre_layer_norm: RMSNorm,
    ffw_layer_1: ClippableLinear,
    ffw_layer_2: ClippableLinear,
    post_layer_norm: RMSNorm,
    residual_weight: f64,
    gradient_clipping: f64,

    span: tracing::Span,
}

impl ConformerFeedForward {
    fn load(vb: VarBuilder, config: &Gemma4AudioConfig) -> Result<Self> {
        let hidden = config.hidden_size;
        Ok(Self {
            pre_layer_norm: RMSNorm::load(vb.pp("pre_layer_norm"), hidden, config.rms_norm_eps)?,
            ffw_layer_1: ClippableLinear::load(vb.pp("ffw_layer_1"), hidden, hidden * 4)?,
            ffw_layer_2: ClippableLinear::load(vb.pp("ffw_layer_2"), hidden * 4, hidden)?,
            post_layer_norm: RMSNorm::load(vb.pp("post_layer_norm"), hidden, config.rms_norm_eps)?,
            residual_weight: config.residual_weight,
            gradient_clipping: config.gradient_clipping,
            span: tracing::span!(tracing::Level::TRACE, "feed_forward"),
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let residual = x;
        let x = x.clamp(-self.gradient_clipping, self.gradient_clipping)?;
        let (x, _) = self.pre_layer_norm.forward(&x, None)?;
        let x = silu_f32(&self.ffw_layer_1.forward(&x)?)?;
        let x = self
            .ffw_layer_2
            .forward(&x)?
            .clamp(-self.gradient_clipping, self.gradient_clipping)?;
        let (x, _) = self.post_layer_norm.forward(&x, None)?;
        residual + (x * self.residual_weight)?
    }
}

// ── Light convolution ───────────────────────────────────────────────────────

#[derive(Debug)]
struct ConformerLightConv1d {
    pre_layer_norm: RMSNorm,
    linear_start: ClippableLinear,
    /// `depthwise_conv1d.weight` `(hidden, 1, kernel)` re-laid as `kernel` rows of `(1, 1, hidden)`
    /// in `f32`, one per tap. See `forward` for why this is not a `candle_nn::Conv1d`.
    depthwise_taps: Vec<Tensor>,
    conv_norm: RMSNorm,
    linear_end: ClippableLinear,
    gradient_clipping: f64,

    span: tracing::Span,
}

impl ConformerLightConv1d {
    fn load(vb: VarBuilder, config: &Gemma4AudioConfig) -> Result<Self> {
        let hidden = config.hidden_size;
        Ok(Self {
            pre_layer_norm: RMSNorm::load(vb.pp("pre_layer_norm"), hidden, config.rms_norm_eps)?,
            linear_start: ClippableLinear::load(vb.pp("linear_start"), hidden, hidden * 2)?,
            depthwise_taps: {
                let kernel = config.conv_kernel_size;
                let weight = vb
                    .pp("depthwise_conv1d")
                    .get((hidden, 1, kernel), "weight")?
                    .to_dtype(DType::F32)?
                    .reshape((hidden, kernel))?;
                (0..kernel)
                    .map(|tap| weight.narrow(1, tap, 1)?.reshape((1, 1, hidden)))
                    .collect::<Result<Vec<_>>>()?
            },
            conv_norm: RMSNorm::load(vb.pp("conv_norm"), hidden, config.rms_norm_eps)?,
            linear_end: ClippableLinear::load(vb.pp("linear_end"), hidden, hidden)?,
            gradient_clipping: config.gradient_clipping,
            span: tracing::span!(tracing::Level::TRACE, "light_conv"),
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let residual = x;
        let dtype = x.dtype();
        let (x, _) = self.pre_layer_norm.forward(x, None)?;
        let x = self.linear_start.forward(&x)?;

        // `F.glu`: `a * sigmoid(b)`, evaluated in `f32` and rounded once
        let half = x.dim(D::Minus1)? / 2;
        let a = x.narrow(D::Minus1, 0, half)?.to_dtype(DType::F32)?;
        let b = x.narrow(D::Minus1, half, half)?.to_dtype(DType::F32)?;
        let x = (a * candle_nn::ops::sigmoid(&b)?)?;

        // Causal depth-wise conv over time, in `f32`: `out[t, c] = sum_j w[c, j] * x[t + j - (k - 1), c]`
        // with zeros before the clip. Written as `k` shifted multiply-adds over the `(b, t, c)`
        // layout rather than through `candle_nn::Conv1d`, because candle 0.8 runs a grouped conv
        // as `groups` separate convolutions — 1024 im2col + matmul launches per layer here, which
        // made the audio tower slower on CUDA than on CPU
        let (_, t, _) = x.dims3()?;
        let kernel = self.depthwise_taps.len();
        let padded = x.pad_with_zeros(1, kernel - 1, 0)?;
        let mut acc = padded
            .narrow(1, 0, t)?
            .broadcast_mul(&self.depthwise_taps[0])?;
        for (tap, weight) in self.depthwise_taps.iter().enumerate().skip(1) {
            acc = (acc + padded.narrow(1, tap, t)?.broadcast_mul(weight)?)?;
        }
        let x = acc
            .to_dtype(dtype)?
            .clamp(-self.gradient_clipping, self.gradient_clipping)?;

        let (x, _) = self.conv_norm.forward(&x, None)?;
        let x = silu_f32(&x)?;
        let x = self.linear_end.forward(&x)?;
        residual + x
    }
}

// ── Conformer block ─────────────────────────────────────────────────────────

#[derive(Debug)]
struct ConformerBlock {
    feed_forward1: ConformerFeedForward,
    attention: ConformerAttention,
    lconv1d: ConformerLightConv1d,
    feed_forward2: ConformerFeedForward,
    norm_out: RMSNorm,
    gradient_clipping: f64,

    span: tracing::Span,
}

impl ConformerBlock {
    fn load(vb: VarBuilder, config: &Gemma4AudioConfig) -> Result<Self> {
        Ok(Self {
            feed_forward1: ConformerFeedForward::load(vb.pp("feed_forward1"), config)?,
            attention: ConformerAttention::load(vb.clone(), config)?,
            lconv1d: ConformerLightConv1d::load(vb.pp("lconv1d"), config)?,
            feed_forward2: ConformerFeedForward::load(vb.pp("feed_forward2"), config)?,
            norm_out: RMSNorm::load(vb.pp("norm_out"), config.hidden_size, config.rms_norm_eps)?,
            gradient_clipping: config.gradient_clipping,
            span: tracing::span!(tracing::Level::TRACE, "layer"),
        })
    }

    fn forward(&self, x: &Tensor, valid: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let x = self.feed_forward1.forward(x)?;
        let x = self.attention.forward(&x, valid)?;
        let x = self.lconv1d.forward(&x)?;
        let x = self
            .feed_forward2
            .forward(&x)?
            .clamp(-self.gradient_clipping, self.gradient_clipping)?;
        let (x, _) = self.norm_out.forward(&x, None)?;
        Ok(x)
    }
}

// ── Audio tower ─────────────────────────────────────────────────────────────

/// The Gemma 4 audio encoder, from log-mel frames to soft tokens.
#[derive(Debug)]
pub struct Gemma4AudioTower {
    subsample_conv_projection: SubSampleConvProjection,
    layers: Vec<ConformerBlock>,
    output_proj: Option<Linear>,

    dtype: DType,
    device: Device,
    span: tracing::Span,
}

impl Gemma4AudioTower {
    pub fn load(vb: VarBuilder, config: &Gemma4AudioConfig) -> Result<Self> {
        if !config
            .hidden_size
            .is_multiple_of(config.num_attention_heads)
        {
            candle::bail!(
                "the Gemma 4 audio tower needs `hidden_size` ({}) divisible by `num_attention_heads` ({})",
                config.hidden_size,
                config.num_attention_heads
            );
        }
        let subsample_conv_projection =
            SubSampleConvProjection::load(vb.pp("subsample_conv_projection"), config)?;
        let layers = (0..config.num_hidden_layers)
            .map(|i| ConformerBlock::load(vb.pp(format!("layers.{i}")), config))
            .collect::<Result<Vec<_>>>()?;
        let output_proj = match config.output_proj_dims {
            Some(dim) => Some(Linear::new(
                vb.pp("output_proj")
                    .get((dim, config.hidden_size), "weight")?,
                Some(vb.pp("output_proj").get(dim, "bias")?),
                None,
            )),
            None => None,
        };
        Ok(Self {
            subsample_conv_projection,
            layers,
            output_proj,
            dtype: vb.dtype(),
            device: vb.device().clone(),
            span: tracing::span!(tracing::Level::TRACE, "audio_tower"),
        })
    }

    /// Encode a batch of clips.
    ///
    /// `input_features`: `(batch, frames, mel)` log-mel features, `f32`, exactly as
    /// `Gemma4AudioFeatureExtractor` produces them. `features_mask`: `(batch, frames)`, non-zero
    /// for a real frame.
    ///
    /// Returns one `(num_soft_tokens, output_dim)` tensor per clip in the model dtype, the padded
    /// frames already stripped — `Gemma4AudioModel.forward`'s `last_hidden_state` filtered by its
    /// `attention_mask`, the way `EmbeddingGemma2Model.forward` does before scattering.
    pub fn forward(&self, input_features: &Tensor, features_mask: &Tensor) -> Result<Vec<Tensor>> {
        let _enter = self.span.enter();

        let features = input_features
            .to_device(&self.device)?
            .to_dtype(self.dtype)?;
        let valid = features_mask
            .to_device(&self.device)?
            .ne(0u8)?
            .to_dtype(DType::U8)?;

        let (mut x, valid) = self.subsample_conv_projection.forward(&features, &valid)?;
        for layer in &self.layers {
            x = layer.forward(&x, &valid)?;
        }
        if let Some(output_proj) = &self.output_proj {
            x = output_proj.forward(&x)?;
        }

        // Strip the padded frames, per clip
        let valid = valid.to_vec2::<u8>()?;
        valid
            .iter()
            .enumerate()
            .map(|(item, valid)| {
                let indices: Vec<u32> = valid
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &v)| (v != 0).then_some(i as u32))
                    .collect();
                let n = indices.len();
                let indices = Tensor::from_vec(indices, n, &self.device)?;
                x.get(item)?.index_select(&indices, 0)
            })
            .collect()
    }
}
