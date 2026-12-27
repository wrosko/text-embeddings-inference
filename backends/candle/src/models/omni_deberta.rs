//! OmniDeBERTa: a DeBERTa-v2 derivative that encodes text, images and audio in one sequence.
//!
//! What it shares with [`super::debertav2`] — and therefore reads the same way — is the trunk:
//! factorized word embeddings (`embedding_size` 256 projected to `hidden_size` 768), disentangled
//! `c2p` relative attention over log-bucketed positions, and the layer-normalized
//! `rel_embeddings` table. What it adds, and why this is a separate model rather than a few
//! branches in `debertav2.rs`:
//!
//! * **Modal experts.** Every layer holds three feed-forward blocks (text, image, audio) instead
//!   of one, and each token passes through exactly one of them. That is what makes the checkpoint
//!   100M parameters with 30M active. See [`ExpertRouting`].
//! * **2-D relative positions** on the layers named by `relative_2d_layers`, where image patches
//!   are a grid rather than a line. See [`OmniDebertaModel::positions_2d`].
//! * **`[EMBED]` pooling.** The sequence embedding is the final hidden state *at the `[EMBED]`
//!   token*, pushed through a trained `pooler` projection and L2-normalized. This is part of the
//!   checkpoint's forward pass (it is what HF returns as `pooler_output`), not a pooling strategy
//!   the caller picks, so it lives here rather than in `Pool`. See
//!   [`OmniDebertaModel::pool_positions`].
//! * **Media stems**, which turn pixels and log-mel frames into tokens that sit in the same
//!   sequence as the words.
//!
//! Attention is materialized rather than flash-attended on purpose: the disentangled bias is a
//! dense `[batch, heads, len, len]` tensor and neither FA2's API nor `candle-flash-attn` takes an
//! additive bias. At batch 1 this model is launch-bound anyway.

use candle::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{Embedding, VarBuilder};
use serde::Deserialize;

use text_embeddings_backend_core::{Batch, MediaGeometry, ModelType, Pool};

use crate::layers::{LayerNorm, Linear};
use crate::models::debertav2::make_log_bucket_position;
use crate::models::{Model, PreparedMedia};

/// Rows of `modality_embeddings`, and the order of the feed-forward experts in a layer.
const TEXT: u32 = 0;
const IMAGE: u32 = 1;
const AUDIO: u32 = 2;
const NUM_MODALITIES: usize = 3;

fn default_true() -> bool {
    true
}

fn default_modalities() -> Vec<String> {
    vec!["text".to_string(), "image".to_string(), "audio".to_string()]
}

fn default_projection_dim() -> usize {
    768
}

fn default_num_channels() -> usize {
    3
}

fn default_num_mel_bins() -> usize {
    128
}

fn default_audio_conv_channels() -> Vec<usize> {
    vec![128, 32]
}

fn default_relative_2d_stride() -> usize {
    32
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct OmniDebertaConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    #[serde(default)]
    pub embedding_size: Option<usize>,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub hidden_act: String,
    pub layer_norm_eps: f64,
    pub max_position_embeddings: usize,

    #[serde(default = "default_true")]
    pub relative_attention: bool,
    #[serde(default)]
    pub max_relative_positions: isize,
    #[serde(default)]
    pub position_buckets: isize,
    #[serde(default)]
    pub norm_rel_ebd: Option<String>,
    #[serde(default = "default_true")]
    pub share_att_key: bool,
    #[serde(default)]
    pub pos_att_type: Vec<String>,
    #[serde(default)]
    pub position_biased_input: bool,

    // Media geometry.
    #[serde(default)]
    pub image_size: usize,
    #[serde(default)]
    pub patch_size: usize,
    #[serde(default = "default_num_channels")]
    pub num_channels: usize,
    #[serde(default = "default_num_mel_bins")]
    pub num_mel_bins: usize,
    #[serde(default = "default_audio_conv_channels")]
    pub audio_conv_channels: Vec<usize>,
    #[serde(default)]
    pub relative_2d_layers: Vec<usize>,
    #[serde(default = "default_relative_2d_stride")]
    pub relative_2d_stride: usize,

    // Experts and pooling.
    #[serde(default)]
    pub modal_experts: bool,
    #[serde(default)]
    pub expert_routed_token_ids: Vec<u32>,
    #[serde(default = "default_true")]
    pub embed_token_pooling: bool,
    #[serde(default = "default_projection_dim")]
    pub projection_dim: usize,
    #[serde(default = "default_modalities")]
    pub modalities: Vec<String>,

    // Special token ids.
    #[serde(default)]
    pub pad_token_id: Option<u32>,
    #[serde(default)]
    pub embed_token_id: Option<u32>,
    #[serde(default)]
    pub image_token_id: Option<u32>,
    #[serde(default)]
    pub audio_token_id: Option<u32>,
}

impl OmniDebertaConfig {
    fn embedding_size(&self) -> usize {
        self.embedding_size.unwrap_or(self.hidden_size)
    }

    fn has_modality(&self, name: &str) -> bool {
        self.modalities.iter().any(|m| m == name)
    }

    /// Patches per side of an image, i.e. the grid the stem lays out.
    fn grid(&self) -> usize {
        self.image_size / self.patch_size
    }

    /// `max_relative_positions`, resolved the way the reference does (`max_position_embeddings`
    /// when not positive).
    fn max_relative_positions(&self) -> usize {
        if self.max_relative_positions < 1 {
            self.max_position_embeddings
        } else {
            self.max_relative_positions as usize
        }
    }

    /// Half the number of rows in `rel_embeddings`: the largest bucket distance either way.
    fn position_span(&self) -> usize {
        if self.position_buckets > 0 {
            self.position_buckets as usize
        } else {
            self.max_relative_positions()
        }
    }
}

/// Image -> patch tokens: a linear projection of every patch plus a learned row and column
/// embedding, then a layer norm.
struct ImageStem {
    patch_proj: Linear,
    row_embeddings: Embedding,
    column_embeddings: Embedding,
    layer_norm: LayerNorm,
    patch_size: usize,
    grid: usize,
    num_channels: usize,
    span: tracing::Span,
}

impl ImageStem {
    fn load(vb: VarBuilder, config: &OmniDebertaConfig) -> Result<Self> {
        let grid = config.grid();
        let patch_dim = config.num_channels * config.patch_size * config.patch_size;
        let patch_proj = Linear::new(
            vb.pp("patch_proj")
                .get((config.hidden_size, patch_dim), "weight")?,
            None,
            None,
        );
        Ok(Self {
            patch_proj,
            row_embeddings: Embedding::new(
                vb.pp("row_embeddings")
                    .get((grid, config.hidden_size), "weight")?,
                config.hidden_size,
            ),
            column_embeddings: Embedding::new(
                vb.pp("column_embeddings")
                    .get((grid, config.hidden_size), "weight")?,
                config.hidden_size,
            ),
            layer_norm: LayerNorm::load(
                vb.pp("layer_norm"),
                config.hidden_size,
                config.layer_norm_eps as f32,
            )?,
            patch_size: config.patch_size,
            grid,
            num_channels: config.num_channels,
            span: tracing::span!(tracing::Level::TRACE, "image-stem"),
        })
    }

    /// `(images, channels, height, width)` -> `(images, patches, hidden_size)`, row-major.
    fn forward(&self, pixel_values: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let images = pixel_values.dim(0)?;
        let (grid, patch) = (self.grid, self.patch_size);

        // (images, channels, grid, patch, grid, patch) -> (images, grid, grid, patch, patch, channels)
        let patches = pixel_values
            .reshape((images, self.num_channels, grid, patch, grid, patch))?
            .permute((0, 2, 4, 3, 5, 1))?
            .contiguous()?
            .reshape((images, grid * grid, patch * patch * self.num_channels))?;
        let patches = self.patch_proj.forward(&patches)?;

        let index = Tensor::arange(0u32, grid as u32, patches.device())?;
        let rows = self.row_embeddings.forward(&index)?.unsqueeze(1)?;
        let columns = self.column_embeddings.forward(&index)?.unsqueeze(0)?;
        let position = rows
            .broadcast_add(&columns)?
            .reshape((1, grid * grid, ()))?
            .to_dtype(patches.dtype())?;

        self.layer_norm
            .forward(&patches.broadcast_add(&position)?, None)
    }
}

/// Log-mel frames -> audio tokens: two 3x3 stride-2 convolutions and a projection, so four mel
/// frames become one token.
struct AudioStem {
    conv1: Tensor,
    norm1: LayerNorm,
    conv2: Tensor,
    norm2: LayerNorm,
    proj: Linear,
    layer_norm: LayerNorm,
    channels: (usize, usize),
    num_mel_bins: usize,
    span: tracing::Span,
}

impl AudioStem {
    fn load(vb: VarBuilder, config: &OmniDebertaConfig) -> Result<Self> {
        if config.audio_conv_channels.len() != 2 {
            candle::bail!(
                "`audio_conv_channels` must name two channel counts, got {:?}",
                config.audio_conv_channels
            );
        }
        let (first, second) = (
            config.audio_conv_channels[0],
            config.audio_conv_channels[1],
        );
        let eps = config.layer_norm_eps as f32;
        Ok(Self {
            conv1: vb.pp("conv1").get((first, 1, 3, 3), "weight")?,
            norm1: LayerNorm::load(vb.pp("norm1"), first, eps)?,
            conv2: vb.pp("conv2").get((second, first, 3, 3), "weight")?,
            norm2: LayerNorm::load(vb.pp("norm2"), second, eps)?,
            proj: Linear::new(
                vb.pp("proj").get(
                    (config.hidden_size, second * (config.num_mel_bins / 4)),
                    "weight",
                )?,
                None,
                None,
            ),
            layer_norm: LayerNorm::load(vb.pp("layer_norm"), config.hidden_size, eps)?,
            channels: (first, second),
            num_mel_bins: config.num_mel_bins,
            span: tracing::span!(tracing::Level::TRACE, "audio-stem"),
        })
    }

    /// Audio tokens made from `num_frames` mel frames: two stride-2 halvings, rounded up.
    fn num_tokens(num_frames: usize) -> usize {
        let tokens = num_frames.div_ceil(2);
        tokens.div_ceil(2)
    }

    /// `(clips, frames, mel)` plus the frame mask -> `(real_tokens, hidden_size)`, clips
    /// concatenated in order, exactly as the reference's boolean index does.
    fn forward(&self, input_features: &Tensor, features_mask: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let (clips, frames, mel) = input_features.dims3()?;
        if mel != self.num_mel_bins {
            candle::bail!(
                "audio features have {mel} mel bins but the model expects {}",
                self.num_mel_bins
            );
        }
        let dtype = input_features.dtype();
        let mask = features_mask.to_dtype(dtype)?;

        // Zero the padded frames, then (clips, 1, frames, mel) for the convolution.
        let hidden = input_features
            .broadcast_mul(&mask.reshape((clips, frames, 1))?)?
            .reshape((clips, 1, frames, mel))?;

        // Both convolutions are 3x3, stride 2, padding 1, and both norms run over the channel
        // axis, so the tensor is moved to channels-last around them, like the reference's
        // `permute`s.
        let hidden = hidden.conv2d(&self.conv1.to_dtype(dtype)?, 1, 2, 1, 1)?;
        let hidden = self
            .norm1
            .forward(&hidden.permute((0, 2, 3, 1))?.contiguous()?, None)?
            .relu()?
            .permute((0, 3, 1, 2))?
            .contiguous()?;

        // Mask again on the halved frame axis, matching `mask[:, ::2]`.
        let half = hidden.dim(2)?;
        let kept: Vec<u32> = (0..half as u32).map(|i| i * 2).collect();
        let kept = Tensor::from_vec(kept, half, hidden.device())?;
        let half_mask = mask
            .index_select(&kept, 1)?
            .reshape((clips, 1, half, 1))?
            .to_dtype(dtype)?;
        let hidden = hidden.broadcast_mul(&half_mask)?;

        let hidden = hidden.conv2d(&self.conv2.to_dtype(dtype)?, 1, 2, 1, 1)?;
        // (clips, tokens, mel / 4, channels)
        let hidden = self
            .norm2
            .forward(&hidden.permute((0, 2, 3, 1))?.contiguous()?, None)?
            .relu()?;
        let tokens = hidden.dim(1)?;
        let hidden = hidden.reshape((clips, tokens, self.channels.1 * (self.num_mel_bins / 4)))?;
        let hidden = self
            .layer_norm
            .forward(&self.proj.forward(&hidden)?, None)?;

        // Keep only the tokens that come from real frames, clip by clip.
        let frames_per_clip = features_mask
            .to_dtype(DType::F32)?
            .sum(1)?
            .to_vec1::<f32>()?;
        let mut keep: Vec<u32> = Vec::new();
        for (clip, count) in frames_per_clip.iter().enumerate() {
            let valid = Self::num_tokens(*count as usize);
            if valid > tokens {
                candle::bail!(
                    "clip {clip} needs {valid} audio tokens but the features only hold {tokens}"
                );
            }
            for token in 0..valid {
                keep.push((clip * tokens + token) as u32);
            }
        }
        let keep_len = keep.len();
        let keep = Tensor::from_vec(keep, keep_len, hidden.device())?;
        hidden
            .reshape((clips * tokens, ()))?
            .index_select(&keep, 0)?
            .contiguous()
    }
}

/// Words, patches and audio frames -> one sequence of `hidden_size` vectors.
struct OmniDebertaEmbeddings {
    word_embeddings: Embedding,
    embed_proj: Option<Linear>,
    layer_norm: LayerNorm,
    modality_embeddings: Embedding,
    image_stem: Option<ImageStem>,
    audio_stem: Option<AudioStem>,
    span: tracing::Span,
}

impl OmniDebertaEmbeddings {
    fn load(vb: VarBuilder, config: &OmniDebertaConfig) -> Result<Self> {
        let embedding_size = config.embedding_size();
        let word_embeddings = Embedding::new(
            vb.pp("word_embeddings")
                .get((config.vocab_size, embedding_size), "weight")?,
            embedding_size,
        );
        let embed_proj = if embedding_size == config.hidden_size {
            None
        } else {
            Some(Linear::new(
                vb.pp("embed_proj")
                    .get((config.hidden_size, embedding_size), "weight")?,
                None,
                None,
            ))
        };
        Ok(Self {
            word_embeddings,
            embed_proj,
            layer_norm: LayerNorm::load(
                vb.pp("LayerNorm"),
                config.hidden_size,
                config.layer_norm_eps as f32,
            )?,
            modality_embeddings: Embedding::new(
                vb.pp("modality_embeddings")
                    .get((NUM_MODALITIES, config.hidden_size), "weight")?,
                config.hidden_size,
            ),
            image_stem: config
                .has_modality("image")
                .then(|| ImageStem::load(vb.pp("image_stem"), config))
                .transpose()?,
            audio_stem: config
                .has_modality("audio")
                .then(|| AudioStem::load(vb.pp("audio_stem"), config))
                .transpose()?,
            span: tracing::span!(tracing::Level::TRACE, "embeddings"),
        })
    }

    /// `attention_mask` is `(batch, len, 1)` in the model dtype, `modality_ids` `(batch, len)`.
    fn forward(
        &self,
        input_ids: &Tensor,
        attention_mask: &Tensor,
        modality_ids: &Tensor,
        media: Option<&MediaInputs>,
    ) -> Result<Tensor> {
        let _enter = self.span.enter();

        let mut embeddings = self.word_embeddings.forward(input_ids)?;
        if let Some(embed_proj) = &self.embed_proj {
            embeddings = embed_proj.forward(&embeddings)?;
        }
        embeddings = self.layer_norm.forward(&embeddings, None)?;

        if let Some(media) = media {
            // The stems write over the placeholder rows. `scatter_rows` keeps the reference's
            // `masked_scatter` semantics: the n-th true position takes the n-th stem row.
            match media {
                MediaInputs::Image { pixel_values } => {
                    let stem = self
                        .image_stem
                        .as_ref()
                        .ok_or_else(|| candle::Error::msg("this model has no image stem"))?;
                    // A caller holding host tensors (the fixture tests, a different front end) is
                    // explicitly supported, so the stem inputs are moved here rather than assumed
                    // to be on the model's device already — the same seam the EmbeddingGemma 2
                    // towers use.
                    let pixel_values = pixel_values
                        .to_device(embeddings.device())?
                        .to_dtype(embeddings.dtype())?;
                    let patches = stem.forward(&pixel_values)?;
                    let hidden = patches.dim(D::Minus1)?;
                    let patches = patches.reshape(((), hidden))?;
                    embeddings = scatter_rows(&embeddings, modality_ids, IMAGE, &patches)?;
                }
                MediaInputs::Audio {
                    input_features,
                    features_mask,
                } => {
                    let stem = self
                        .audio_stem
                        .as_ref()
                        .ok_or_else(|| candle::Error::msg("this model has no audio stem"))?;
                    let input_features = input_features
                        .to_device(embeddings.device())?
                        .to_dtype(embeddings.dtype())?;
                    let features_mask = features_mask.to_device(embeddings.device())?;
                    let frames = stem
                        .forward(&input_features, &features_mask)?
                        .to_dtype(embeddings.dtype())?;
                    embeddings = scatter_rows(&embeddings, modality_ids, AUDIO, &frames)?;
                }
            }
        }

        embeddings = embeddings.add(
            &self
                .modality_embeddings
                .forward(modality_ids)?
                .to_dtype(embeddings.dtype())?,
        )?;
        embeddings.broadcast_mul(attention_mask)
    }
}

/// The prepared tensors of a single media payload, already in the model's layout.
pub(crate) enum MediaInputs {
    Image {
        /// `(images, channels, image_size, image_size)`.
        pixel_values: Tensor,
    },
    Audio {
        /// `(clips, frames, num_mel_bins)`.
        input_features: Tensor,
        /// `(clips, frames)`, non-zero for a real frame.
        features_mask: Tensor,
    },
}

/// Replace the rows of `hidden` whose modality is `modality` with the rows of `rows`, in order.
///
/// `index_select` + `slice_assign` rather than a scatter: candle has no `masked_scatter`, and the
/// positions of one modality are contiguous within a sequence in every layout the processor
/// produces, but this does not rely on that.
fn scatter_rows(
    hidden: &Tensor,
    modality_ids: &Tensor,
    modality: u32,
    rows: &Tensor,
) -> Result<Tensor> {
    let (batch, len, hidden_size) = hidden.dims3()?;
    let ids = modality_ids.flatten_all()?.to_vec1::<u32>()?;
    let targets: Vec<u32> = ids
        .iter()
        .enumerate()
        .filter(|(_, id)| **id == modality)
        .map(|(index, _)| index as u32)
        .collect();
    if targets.len() != rows.dim(0)? {
        candle::bail!(
            "got {} stem rows for {} placeholder tokens of modality {modality}",
            rows.dim(0)?,
            targets.len()
        );
    }
    if targets.is_empty() {
        return Ok(hidden.clone());
    }

    // Build the full flat table once: start from the word embeddings and overwrite the
    // placeholder rows by index. `index_select` on the *complement* would need two gathers, so
    // instead the rows are woven in with a single `index_select` over a permutation of
    // `[text rows ; stem rows]`.
    let flat = hidden.reshape((batch * len, hidden_size))?;
    let combined = Tensor::cat(&[&flat, rows], 0)?;
    let mut pick: Vec<u32> = (0..(batch * len) as u32).collect();
    for (row, target) in targets.iter().enumerate() {
        pick[*target as usize] = (batch * len + row) as u32;
    }
    let pick = Tensor::from_vec(pick, batch * len, hidden.device())?;
    combined
        .index_select(&pick, 0)?
        .reshape((batch, len, hidden_size))
}

/// Disentangled self-attention. The relative position of every query-key pair is an input: the
/// gather indices are built once per forward pass by the encoder and shared by every layer.
struct OmniDebertaSelfAttention {
    query_proj: Linear,
    key_proj: Linear,
    value_proj: Linear,
    num_attention_heads: usize,
    attention_head_size: usize,
    /// `sqrt(head_size * (1 + number of disentangled terms))`.
    scale: f64,
    is_c2p: bool,
    is_p2c: bool,
    pos_key_proj: Option<Linear>,
    pos_query_proj: Option<Linear>,
    share_att_key: bool,
    span: tracing::Span,
}

impl OmniDebertaSelfAttention {
    fn load(vb: VarBuilder, config: &OmniDebertaConfig) -> Result<Self> {
        let hidden_size = config.hidden_size;
        let num_attention_heads = config.num_attention_heads;
        if !hidden_size.is_multiple_of(num_attention_heads) {
            candle::bail!(
                "hidden_size {hidden_size} is not a multiple of num_attention_heads \
                 {num_attention_heads}"
            );
        }
        let attention_head_size = hidden_size / num_attention_heads;

        let projection = |name: &str| -> Result<Linear> {
            Ok(Linear::new(
                vb.pp(name).get((hidden_size, hidden_size), "weight")?,
                Some(vb.pp(name).get(hidden_size, "bias")?),
                None,
            ))
        };

        let (is_c2p, is_p2c) = if config.relative_attention {
            (
                config.pos_att_type.iter().any(|t| t == "c2p"),
                config.pos_att_type.iter().any(|t| t == "p2c"),
            )
        } else {
            (false, false)
        };
        let terms = usize::from(is_c2p) + usize::from(is_p2c);
        let scale = ((attention_head_size * (1 + terms)) as f64).sqrt();

        let share_att_key = config.share_att_key;
        let pos_key_proj = (!share_att_key && is_c2p)
            .then(|| projection("pos_key_proj"))
            .transpose()?;
        let pos_query_proj = (!share_att_key && is_p2c)
            .then(|| projection("pos_query_proj"))
            .transpose()?;

        Ok(Self {
            query_proj: projection("query_proj")?,
            key_proj: projection("key_proj")?,
            value_proj: projection("value_proj")?,
            num_attention_heads,
            attention_head_size,
            scale,
            is_c2p,
            is_p2c,
            pos_key_proj,
            pos_query_proj,
            share_att_key,
            span: tracing::span!(tracing::Level::TRACE, "attention"),
        })
    }

    /// `(batch, len, hidden)` -> `(batch, heads, len, head_size)`.
    fn split_heads(&self, xs: &Tensor) -> Result<Tensor> {
        let (batch, len, _) = xs.dims3()?;
        xs.reshape((batch, len, self.num_attention_heads, self.attention_head_size))?
            .transpose(1, 2)?
            .contiguous()
    }

    /// The disentangled terms divided by `self.scale`, `(batch, heads, len, len)`.
    ///
    /// `rel_embeddings` is the layer-normalized position table, `relative_pos` the gather indices
    /// the encoder built once for this position layout, already shaped `(batch, heads, len, len)`.
    fn position_bias(
        &self,
        query: &Tensor,
        key: &Tensor,
        relative_pos: &RelativeIndices,
        rel_embeddings: &Tensor,
    ) -> Result<Option<Tensor>> {
        if !self.is_c2p && !self.is_p2c {
            return Ok(None);
        }
        let rel_embeddings = rel_embeddings.unsqueeze(0)?;
        let mut bias: Option<Tensor> = None;
        if self.is_c2p {
            let projection = if self.share_att_key {
                &self.key_proj
            } else {
                self.pos_key_proj
                    .as_ref()
                    .ok_or_else(|| candle::Error::msg("c2p without pos_key_proj"))?
            };
            let pos_key = self.split_heads(&projection.forward(&rel_embeddings)?)?;
            // The trained c2p term carries a large constant per query (the query against the mean
            // position key) that the softmax ignores; centering the keys removes it exactly and
            // keeps the informative part representable in half precision.
            let pos_key = pos_key.broadcast_sub(&pos_key.mean_keepdim(D::Minus2)?)?;
            // The scale is applied to the `2 * span`-row table before the gather, not to the
            // `(len, len)` bias, so the division is over 1024 rows rather than len x len entries.
            let pos_key = (pos_key.transpose(D::Minus1, D::Minus2)? / self.scale)?;
            let c2p = query.broadcast_matmul(&pos_key)?;
            let index = relative_pos
                .c2p
                .as_ref()
                .ok_or_else(|| candle::Error::msg("c2p without its gather indices"))?;
            bias = Some(c2p.gather(index, D::Minus1)?);
        }
        if self.is_p2c {
            let projection = if self.share_att_key {
                &self.query_proj
            } else {
                self.pos_query_proj
                    .as_ref()
                    .ok_or_else(|| candle::Error::msg("p2c without pos_query_proj"))?
            };
            let pos_query = self.split_heads(&projection.forward(&rel_embeddings)?)?;
            let pos_query = (pos_query.transpose(D::Minus1, D::Minus2)? / self.scale)?;
            let p2c = key.broadcast_matmul(&pos_query)?;
            let index = relative_pos
                .p2c
                .as_ref()
                .ok_or_else(|| candle::Error::msg("p2c without its gather indices"))?;
            let p2c = p2c
                .gather(index, D::Minus1)?
                .transpose(D::Minus1, D::Minus2)?
                .contiguous()?;
            bias = Some(match bias {
                Some(bias) => bias.add(&p2c)?,
                None => p2c,
            });
        }
        Ok(bias)
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        attention_bias: &Tensor,
        relative_pos: &RelativeIndices,
        rel_embeddings: Option<&Tensor>,
    ) -> Result<Tensor> {
        let _enter = self.span.enter();
        let (batch, len, hidden_size) = hidden_states.dims3()?;

        let query = self.split_heads(&self.query_proj.forward(hidden_states)?)?;
        let key = self.split_heads(&self.key_proj.forward(hidden_states)?)?;
        let value = self.split_heads(&self.value_proj.forward(hidden_states)?)?;

        let mut scores = (query
            .matmul(&key.transpose(D::Minus1, D::Minus2)?.contiguous()?)?
            * (1.0 / self.scale))?;
        if let Some(rel_embeddings) = rel_embeddings {
            if let Some(bias) = self.position_bias(&query, &key, relative_pos, rel_embeddings)? {
                scores = scores.add(&bias)?;
            }
        }
        scores = scores.broadcast_add(attention_bias)?;

        let probabilities = candle_nn::ops::softmax_last_dim(&scores.contiguous()?)?;
        probabilities
            .matmul(&value)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, len, hidden_size))
    }
}

/// `dense` + residual + layer norm, shared by the attention output and every expert's output.
struct DenseOutput {
    dense: Linear,
    layer_norm: LayerNorm,
}

impl DenseOutput {
    fn load(vb: VarBuilder, input_size: usize, config: &OmniDebertaConfig) -> Result<Self> {
        Ok(Self {
            dense: Linear::new(
                vb.pp("dense")
                    .get((config.hidden_size, input_size), "weight")?,
                Some(vb.pp("dense").get(config.hidden_size, "bias")?),
                None,
            ),
            layer_norm: LayerNorm::load(
                vb.pp("LayerNorm"),
                config.hidden_size,
                config.layer_norm_eps as f32,
            )?,
        })
    }

    fn forward(&self, hidden_states: &Tensor, residual: &Tensor) -> Result<Tensor> {
        self.layer_norm
            .forward(&self.dense.forward(hidden_states)?, Some(residual))
    }
}

/// One feed-forward expert: `intermediate` + activation + `output`.
struct Expert {
    intermediate: Linear,
    output: DenseOutput,
}

impl Expert {
    /// `intermediate_prefix` / `output_prefix` are the checkpoint's names for this modality's
    /// blocks (`intermediate`/`output` for text, `image_intermediate`/`image_output`, ...).
    fn load(
        vb: &VarBuilder,
        intermediate_prefix: &str,
        output_prefix: &str,
        config: &OmniDebertaConfig,
    ) -> Result<Self> {
        let intermediate_vb = vb.pp(intermediate_prefix).pp("dense");
        Ok(Self {
            intermediate: Linear::new(
                intermediate_vb.get((config.intermediate_size, config.hidden_size), "weight")?,
                Some(intermediate_vb.get(config.intermediate_size, "bias")?),
                None,
            ),
            output: DenseOutput::load(
                vb.pp(output_prefix),
                config.intermediate_size,
                config,
            )?,
        })
    }

    fn forward(&self, hidden_states: &Tensor) -> Result<Tensor> {
        // `hidden_act` is `"gelu"`, which in transformers is the *exact* erf GeLU, not the tanh
        // approximation `HiddenAct::Gelu` applies. The two differ by ~1e-3, far above the parity
        // this model is checked at, so the activation is spelled out here.
        let intermediate = self.intermediate.forward(hidden_states)?.gelu_erf()?;
        self.output.forward(&intermediate, hidden_states)
    }
}

struct OmniDebertaLayer {
    attention: OmniDebertaSelfAttention,
    attention_output: DenseOutput,
    /// Text, image and audio experts, in the order the router groups tokens by. A model built
    /// without a modality has `None` in its slot.
    experts: [Option<Expert>; NUM_MODALITIES],
    span: tracing::Span,
}

impl OmniDebertaLayer {
    fn load(vb: VarBuilder, config: &OmniDebertaConfig) -> Result<Self> {
        let attention = OmniDebertaSelfAttention::load(vb.pp("attention").pp("self"), config)?;
        let attention_output =
            DenseOutput::load(vb.pp("attention").pp("output"), config.hidden_size, config)?;

        let text = config.has_modality("text") || !config.modal_experts;
        let experts = if config.modal_experts {
            [
                text.then(|| Expert::load(&vb, "intermediate", "output", config))
                    .transpose()?,
                config
                    .has_modality("image")
                    .then(|| Expert::load(&vb, "image_intermediate", "image_output", config))
                    .transpose()?,
                config
                    .has_modality("audio")
                    .then(|| Expert::load(&vb, "audio_intermediate", "audio_output", config))
                    .transpose()?,
            ]
        } else {
            [
                Some(Expert::load(&vb, "intermediate", "output", config)?),
                None,
                None,
            ]
        };

        Ok(Self {
            attention,
            attention_output,
            experts,
            span: tracing::span!(tracing::Level::TRACE, "layer"),
        })
    }

    fn expert(&self, modality: usize) -> Result<&Expert> {
        self.experts[modality].as_ref().ok_or_else(|| {
            candle::Error::msg(format!(
                "this model is built without the expert for modality {modality}"
            ))
        })
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        attention_bias: &Tensor,
        relative_pos: &RelativeIndices,
        rel_embeddings: Option<&Tensor>,
        routing: &ExpertRouting,
    ) -> Result<Tensor> {
        let _enter = self.span.enter();
        let attention = self.attention.forward(
            hidden_states,
            attention_bias,
            relative_pos,
            rel_embeddings,
        )?;
        let attention = self.attention_output.forward(&attention, hidden_states)?;

        match routing {
            // Every token of the batch takes the same expert, so the permutation is the identity
            // and is skipped entirely. This is not an approximation: a single-modality request
            // routes every token, special tokens included, to its medium's expert.
            ExpertRouting::Single(modality) => self.expert(*modality)?.forward(&attention),
            ExpertRouting::Grouped {
                order,
                inverse,
                counts,
            } => {
                let (batch, len, hidden) = attention.dims3()?;
                let flat = attention.reshape((batch * len, hidden))?;
                let permuted = flat.index_select(order, 0)?;
                let mut outputs: Vec<Tensor> = Vec::with_capacity(NUM_MODALITIES);
                let mut offset = 0usize;
                for (modality, count) in counts.iter().enumerate() {
                    if *count == 0 {
                        continue;
                    }
                    let group = permuted.narrow(0, offset, *count)?;
                    outputs.push(self.expert(modality)?.forward(&group)?);
                    offset += *count;
                }
                Tensor::cat(&outputs, 0)?
                    .index_select(inverse, 0)?
                    .reshape((batch, len, hidden))
            }
        }
    }
}

/// The gather indices of the disentangled terms, `(batch, heads, len, len)` `u32`.
///
/// Built once per forward pass and reused by every layer that reads the same position layout —
/// `candle`'s `gather` wants an index of the output's own shape, so expanding and compacting these
/// per layer would copy the same few megabytes `num_hidden_layers` times over. Only the terms
/// `pos_att_type` actually names are materialized; the shipped checkpoints name `c2p` alone, so
/// `p2c` stays `None` and costs nothing.
struct RelativeIndices {
    c2p: Option<Tensor>,
    p2c: Option<Tensor>,
}

impl RelativeIndices {
    /// An empty placeholder for a model without relative attention.
    fn none() -> Self {
        Self {
            c2p: None,
            p2c: None,
        }
    }

    /// `positions` is `(batch, len)` `i64`: the position each token occupies. For the ordinary
    /// layers that is `0..len`; for `relative_2d_layers` it is the grid layout.
    ///
    /// `bucket_size` is `config.position_buckets` as written (`<= 0` disables bucketing, as in
    /// DeBERTa-v2), while `span` is the resolved half-width of the `rel_embeddings` table.
    fn build(
        positions: &Tensor,
        bucket_size: isize,
        span: usize,
        max_position: usize,
        heads: usize,
        terms: (bool, bool),
        device: &Device,
    ) -> Result<Self> {
        let (batch, len) = positions.dims2()?;
        // relative[i][j] = position_i - position_j, log-bucketed.
        let relative = positions
            .unsqueeze(D::Minus1)?
            .broadcast_sub(&positions.unsqueeze(1)?)?;
        let relative = if bucket_size > 0 && max_position > 0 {
            make_log_bucket_position(relative, bucket_size, max_position as isize, device)?
        } else {
            relative.to_dtype(DType::F32)?
        };
        let span = span as f64;
        let limit = (2.0 * span - 1.0) as f32;
        let shape = (batch, heads, len, len);
        let expand = |index: Tensor| -> Result<Tensor> {
            index
                .clamp(0f32, limit)?
                .to_dtype(DType::U32)?
                .unsqueeze(1)?
                .broadcast_as(shape)?
                .contiguous()
        };
        let (is_c2p, is_p2c) = terms;
        Ok(Self {
            c2p: is_c2p.then(|| expand((&relative + span)?)).transpose()?,
            p2c: is_p2c.then(|| expand((relative.neg()? + span)?)).transpose()?,
        })
    }
}

/// How the tokens of a batch are split across the feed-forward experts.
enum ExpertRouting {
    /// Every token takes the same expert; the layers run one batched GEMM and no permutation.
    Single(usize),
    /// Tokens sorted by expert, as the reference's `argsort` + `split` does.
    Grouped {
        /// Flattened token indices, sorted by expert (stable).
        order: Tensor,
        /// Where every token sits in `order`.
        inverse: Tensor,
        /// Tokens per expert, in `[text, image, audio]` order.
        counts: [usize; NUM_MODALITIES],
    },
}

struct OmniDebertaEncoder {
    layer: Vec<OmniDebertaLayer>,
    rel_embeddings: Option<Embedding>,
    layer_norm: Option<LayerNorm>,
    /// 1-based layer indices that use 2-D relative positions.
    relative_2d_layers: Vec<usize>,
    span: tracing::Span,
}

impl OmniDebertaEncoder {
    fn load(vb: VarBuilder, config: &OmniDebertaConfig) -> Result<Self> {
        let layer = (0..config.num_hidden_layers)
            .map(|index| OmniDebertaLayer::load(vb.pp(format!("layer.{index}")), config))
            .collect::<Result<Vec<_>>>()?;

        let rel_embeddings = if config.relative_attention {
            Some(Embedding::new(
                vb.pp("rel_embeddings")
                    .get((2 * config.position_span(), config.hidden_size), "weight")?,
                config.hidden_size,
            ))
        } else {
            None
        };
        let normalizes = config
            .norm_rel_ebd
            .as_deref()
            .unwrap_or("none")
            .split('|')
            .any(|part| part.trim().eq_ignore_ascii_case("layer_norm"));
        let layer_norm = if config.relative_attention && normalizes {
            Some(LayerNorm::load(
                vb.pp("LayerNorm"),
                config.hidden_size,
                config.layer_norm_eps as f32,
            )?)
        } else {
            None
        };

        Ok(Self {
            layer,
            rel_embeddings,
            layer_norm,
            relative_2d_layers: config.relative_2d_layers.clone(),
            span: tracing::span!(tracing::Level::TRACE, "encoder"),
        })
    }

    fn rel_embeddings(&self) -> Result<Option<Tensor>> {
        let Some(rel_embeddings) = &self.rel_embeddings else {
            return Ok(None);
        };
        let weight = rel_embeddings.embeddings();
        match &self.layer_norm {
            Some(layer_norm) => Ok(Some(layer_norm.forward(weight, None)?)),
            None => Ok(Some(weight.clone())),
        }
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        attention_bias: &Tensor,
        sequential: &RelativeIndices,
        grid: Option<&RelativeIndices>,
        routing: &ExpertRouting,
    ) -> Result<Tensor> {
        let _enter = self.span.enter();
        let rel_embeddings = self.rel_embeddings()?;
        let mut hidden_states = hidden_states.clone();
        for (index, layer) in self.layer.iter().enumerate() {
            let relative_pos = match grid {
                Some(grid) if self.relative_2d_layers.contains(&(index + 1)) => grid,
                _ => sequential,
            };
            hidden_states = layer.forward(
                &hidden_states,
                attention_bias,
                relative_pos,
                rel_embeddings.as_ref(),
                routing,
            )?;
        }
        Ok(hidden_states)
    }
}

pub struct OmniDebertaModel {
    embeddings: OmniDebertaEmbeddings,
    encoder: OmniDebertaEncoder,
    pooler: Linear,
    config: OmniDebertaConfig,
    position_span: usize,
    max_relative_positions: usize,
    /// Which disentangled terms `pos_att_type` names, as `(c2p, p2c)`. Only those get gather
    /// indices built.
    terms: (bool, bool),
    pub device: Device,
    pub dtype: DType,
    span: tracing::Span,
}

impl OmniDebertaModel {
    pub fn load(
        vb: VarBuilder,
        config: &OmniDebertaConfig,
        model_type: ModelType,
    ) -> Result<Self> {
        match model_type {
            ModelType::Classifier => {
                candle::bail!("`classifier` model type is not supported for OmniDeBERTa")
            }
            // OmniDeBERTa pools itself: `embed_token_pooling` makes the sequence embedding the
            // state at `[EMBED]`, through a trained `pooler` projection, L2-normalized. That is
            // part of the checkpoint's forward pass, not a strategy the caller picks, so the
            // only accepted request is TEI's default (`Cls`, since the repository ships no
            // `1_Pooling` module) and it is honoured as `[EMBED]` pooling.
            ModelType::Embedding(Pool::Cls) => {}
            ModelType::Embedding(pool) => candle::bail!(
                "OmniDeBERTa pools at its `[EMBED]` token (`embed_token_pooling`), so it does not \
                 support {pool:?} pooling; leave the pooling unset"
            ),
        }

        if config.embed_token_pooling && config.embed_token_id.is_none() {
            candle::bail!("`embed_token_pooling` is set but `config.json` has no `embed_token_id`");
        }
        if config.hidden_act != "gelu" {
            candle::bail!(
                "OmniDeBERTa expects `hidden_act` `\"gelu\"`, got {:?}",
                config.hidden_act
            );
        }

        // Every weight of the released checkpoints sits under `model.`; a bare layout (an export
        // of `OmniDebertaModel` on its own) is accepted too.
        let root = if vb.pp("model").pp("embeddings").contains_tensor("LayerNorm.weight") {
            vb.pp("model")
        } else {
            vb.clone()
        };

        let embeddings = OmniDebertaEmbeddings::load(root.pp("embeddings"), config)?;
        let encoder = OmniDebertaEncoder::load(root.pp("encoder"), config)?;
        let pooler_vb = root.pp("pooler");
        let pooler = Linear::new(
            pooler_vb.get((config.projection_dim, config.hidden_size), "weight")?,
            Some(pooler_vb.get(config.projection_dim, "bias")?),
            None,
        );

        let terms = if config.relative_attention {
            (
                config.pos_att_type.iter().any(|t| t == "c2p"),
                config.pos_att_type.iter().any(|t| t == "p2c"),
            )
        } else {
            (false, false)
        };

        Ok(Self {
            embeddings,
            encoder,
            pooler,
            position_span: config.position_span(),
            max_relative_positions: config.max_relative_positions(),
            terms,
            config: config.clone(),
            device: vb.device().clone(),
            dtype: vb.dtype(),
            span: tracing::span!(tracing::Level::TRACE, "model"),
        })
    }

    /// 0 for text, 1 for an image patch placeholder, 2 for an audio placeholder.
    fn modality_ids(&self, input_ids: &[u32]) -> Vec<u32> {
        let image = self.config.image_token_id;
        let audio = self.config.audio_token_id;
        input_ids
            .iter()
            .map(|id| {
                if Some(*id) == image {
                    IMAGE
                } else if Some(*id) == audio {
                    AUDIO
                } else {
                    TEXT
                }
            })
            .collect()
    }

    /// Token positions in the `relative_2d_layers`, or `None` when the batch holds no patches.
    ///
    /// The patch at `(row, column)` of an image sits at
    /// `first + row * relative_2d_stride + column`, and whatever follows an image continues after
    /// its last patch, so positions stay unique inside a sequence.
    fn positions_2d(&self, modality_ids: &[u32], batch: usize, len: usize) -> Option<Vec<i64>> {
        if self.config.relative_2d_layers.is_empty()
            || !modality_ids.contains(&IMAGE)
        {
            return None;
        }
        let grid = self.config.grid();
        let extra = self.config.relative_2d_stride.saturating_sub(grid) as i64;
        let patches = (grid * grid) as i64;

        let mut positions = Vec::with_capacity(batch * len);
        for sequence in 0..batch {
            let ids = &modality_ids[sequence * len..(sequence + 1) * len];
            // `index` counts the patches of this sequence seen before this token.
            let mut index = 0i64;
            for (offset, id) in ids.iter().enumerate() {
                let is_patch = *id == IMAGE;
                let finished = index / patches;
                let row = if is_patch { (index % patches) / grid as i64 } else { 0 };
                let shift = extra * ((grid as i64 - 1) * finished + row);
                positions.push(offset as i64 + shift);
                if is_patch {
                    index += 1;
                }
            }
        }
        Some(positions)
    }

    /// Which expert every token takes, grouped the way the layers consume it.
    ///
    /// The rule (from `config.modal_experts`): patches take the image expert, audio positions the
    /// audio expert, words the text expert, and the twelve `expert_routed_token_ids` — padding,
    /// `[CLS]`, `[SEP]`, the media boundaries, `[EMBED]` and the task markers — the expert of
    /// *their sequence's medium* (image if it holds an image, else audio if it holds a clip, else
    /// text).
    fn expert_routing(
        &self,
        input_ids: &[u32],
        modality_ids: &[u32],
        batch: usize,
        len: usize,
    ) -> Result<ExpertRouting> {
        if !self.config.modal_experts {
            return Ok(ExpertRouting::Single(TEXT as usize));
        }

        let routed = &self.config.expert_routed_token_ids;
        let mut expert_ids = Vec::with_capacity(batch * len);
        for sequence in 0..batch {
            let range = sequence * len..(sequence + 1) * len;
            let ids = &modality_ids[range.clone()];
            let medium = if ids.contains(&IMAGE) {
                IMAGE
            } else if ids.contains(&AUDIO) {
                AUDIO
            } else {
                TEXT
            };
            for (id, modality) in input_ids[range].iter().zip(ids) {
                let special = *modality == TEXT && routed.contains(id);
                expert_ids.push(if special { medium } else { *modality });
            }
        }

        let mut counts = [0usize; NUM_MODALITIES];
        for id in &expert_ids {
            counts[*id as usize] += 1;
        }
        // A single-modality request puts every token in one group — the profiled case, and the
        // common one. Skipping the permutation then is bit-exact, not an approximation.
        if let Some(modality) = counts.iter().position(|count| *count == expert_ids.len()) {
            return Ok(ExpertRouting::Single(modality));
        }

        // Stable sort by expert, i.e. the reference's `argsort(stable=True)`.
        let mut starts = [0usize; NUM_MODALITIES];
        let mut running = 0usize;
        for (modality, count) in counts.iter().enumerate() {
            starts[modality] = running;
            running += count;
        }
        let mut order = vec![0u32; expert_ids.len()];
        let mut inverse = vec![0u32; expert_ids.len()];
        let mut cursors = starts;
        for (token, expert) in expert_ids.iter().enumerate() {
            let slot = cursors[*expert as usize];
            cursors[*expert as usize] += 1;
            order[slot] = token as u32;
            inverse[token] = slot as u32;
        }
        let length = order.len();
        Ok(ExpertRouting::Grouped {
            order: Tensor::from_vec(order, length, &self.device)?,
            inverse: Tensor::from_vec(inverse, length, &self.device)?,
            counts,
        })
    }

    /// The position the sequence embedding is read at: the first `[EMBED]` of each sequence, 0
    /// when it has none (which is what `(input_ids == embed_token_id).argmax(1)` returns).
    fn pool_positions(&self, input_ids: &[u32], batch: usize, len: usize) -> Vec<u32> {
        if !self.config.embed_token_pooling {
            return vec![0; batch];
        }
        let embed = self.config.embed_token_id;
        (0..batch)
            .map(|sequence| {
                input_ids[sequence * len..(sequence + 1) * len]
                    .iter()
                    .position(|id| Some(*id) == embed)
                    .unwrap_or(0) as u32
            })
            .collect()
    }

    /// `pooler` projection of the pooled states, L2-normalized in f32 as the reference does.
    fn pool(&self, hidden_states: &Tensor, positions: &[u32]) -> Result<Tensor> {
        let positions = Tensor::from_vec(positions.to_vec(), positions.len(), &self.device)?;
        let (batch, len, hidden) = hidden_states.dims3()?;
        let pooled = hidden_states
            .reshape((batch * len, hidden))?
            .index_select(
                &positions
                    .to_dtype(DType::U32)?
                    .add(&Tensor::from_vec(
                        (0..batch as u32).map(|i| i * len as u32).collect::<Vec<_>>(),
                        batch,
                        &self.device,
                    )?)?,
                0,
            )?;
        let pooled = self.pooler.forward(&pooled)?;
        let normalized = {
            let pooled = pooled.to_dtype(DType::F32)?;
            // A zero projection would divide by zero and poison the row with NaN, and the
            // router's own guard cannot undo that: it returns early on a zero norm, and
            // `NaN == 0.0` is false, so a NaN produced here passes straight through it.
            // Flooring the norm at the smallest normal f32 leaves a zero vector zero and is
            // bit-exact for every norm a real embedding produces.
            let norm = pooled
                .sqr()?
                .sum_keepdim(D::Minus1)?
                .sqrt()?
                .maximum(f32::MIN_POSITIVE)?;
            pooled.broadcast_div(&norm)?
        };
        normalized.to_dtype(pooled.dtype())
    }

    /// The shared trunk: `input_ids` already padded to `(batch, len)`, `attention_mask` the
    /// `(batch, len)` 0/1 mask in the model dtype.
    fn encode(
        &self,
        input_ids: &[u32],
        attention_mask: &[f32],
        batch: usize,
        len: usize,
        media: Option<&MediaInputs>,
    ) -> Result<Tensor> {
        let shape = (batch, len);
        let modality_ids = self.modality_ids(input_ids);

        let input_ids_tensor = Tensor::from_vec(input_ids.to_vec(), shape, &self.device)?;
        let modality_tensor = Tensor::from_vec(modality_ids.clone(), shape, &self.device)?;
        let mask = Tensor::from_vec(attention_mask.to_vec(), (batch, len, 1), &self.device)?
            .to_dtype(self.dtype)?;

        let hidden_states = self.embeddings.forward(
            &input_ids_tensor,
            &mask,
            &modality_tensor,
            media,
        )?;

        // Additive attention bias, `(batch, 1, 1, len)`: a key is masked for every query of its
        // sequence. The magnitude is kept finite and inside the compute dtype's range rather than
        // reaching for `-inf` or `f32::MIN`: scores here are O(100), so a gap of 1e4 already makes
        // `exp` underflow to exactly zero, while `-inf` would turn a fully padded query row into
        // NaN (`-inf` minus the row max) instead of a harmless row that is thrown away.
        let masked = match self.dtype {
            DType::F16 | DType::BF16 => 1e4f64,
            _ => 1e9f64,
        };
        let keys = mask.reshape((batch, 1, 1, len))?;
        let attention_bias = ((keys.to_dtype(DType::F32)? - 1.0)? * masked)?.to_dtype(self.dtype)?;

        // One set of gather indices per position layout, shared by every layer that reads it.
        // `positions` is broadcast over the batch for the ordinary layers (every sequence counts
        // 0..len) but is per-sequence for the 2-D layers, where an image's patches form a grid.
        let heads = self.config.num_attention_heads;
        let terms = self.terms;
        let sequential = if self.config.relative_attention {
            let order = Tensor::arange(0i64, len as i64, &self.device)?
                .unsqueeze(0)?
                .broadcast_as((batch, len))?
                .contiguous()?;
            RelativeIndices::build(
                &order,
                self.config.position_buckets,
                self.position_span,
                self.max_relative_positions,
                heads,
                terms,
                &self.device,
            )?
        } else {
            RelativeIndices::none()
        };
        let grid = match (
            self.config.relative_attention,
            self.positions_2d(&modality_ids, batch, len),
        ) {
            (true, Some(positions)) => Some(RelativeIndices::build(
                &Tensor::from_vec(positions, shape, &self.device)?,
                self.config.position_buckets,
                self.position_span,
                self.max_relative_positions,
                heads,
                terms,
                &self.device,
            )?),
            _ => None,
        };

        let routing = self.expert_routing(input_ids, &modality_ids, batch, len)?;
        self.encoder.forward(
            &hidden_states,
            &attention_bias,
            &sequential,
            grid.as_ref(),
            &routing,
        )
    }

    pub fn forward(&self, batch: Batch) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let _enter = self.span.enter();
        let batch_size = batch.len();
        let max_length = batch.max_length as usize;

        let mut input_ids = Vec::with_capacity(batch_size * max_length);
        let mut attention_mask = Vec::with_capacity(batch_size * max_length);
        let pad = self.config.pad_token_id.unwrap_or(0);
        for index in 0..batch_size {
            let start = batch.cumulative_seq_lengths[index] as usize;
            let end = batch.cumulative_seq_lengths[index + 1] as usize;
            input_ids.extend_from_slice(&batch.input_ids[start..end]);
            attention_mask.extend(std::iter::repeat_n(1.0f32, end - start));
            let padding = max_length - (end - start);
            input_ids.extend(std::iter::repeat_n(pad, padding));
            attention_mask.extend(std::iter::repeat_n(0.0f32, padding));
        }

        let hidden_states = self.encode(
            &input_ids,
            &attention_mask,
            batch_size,
            max_length,
            None,
        )?;

        let has_pooling_requests = !batch.pooled_indices.is_empty();
        let has_raw_requests = !batch.raw_indices.is_empty();

        let pooled_embeddings = if has_pooling_requests {
            let positions = self.pool_positions(&input_ids, batch_size, max_length);
            let pooled = if has_raw_requests {
                let selected: Vec<u32> = batch
                    .pooled_indices
                    .iter()
                    .map(|index| positions[*index as usize])
                    .collect();
                let indices = Tensor::from_vec(
                    batch.pooled_indices.clone(),
                    batch.pooled_indices.len(),
                    &self.device,
                )?;
                let outputs = hidden_states.index_select(&indices, 0)?;
                self.pool(&outputs, &selected)?
            } else {
                self.pool(&hidden_states, &positions)?
            };
            Some(pooled)
        } else {
            None
        };

        let raw_embeddings = if has_raw_requests {
            let (b, l, h) = hidden_states.dims3()?;
            let outputs = hidden_states.reshape((b * l, h))?;
            if batch_size > 1 {
                let mut indices: Vec<u32> = Vec::with_capacity(batch_size * max_length);
                for index in batch.raw_indices.iter() {
                    let start = index * batch.max_length;
                    let index = *index as usize;
                    let length = batch.cumulative_seq_lengths[index + 1]
                        - batch.cumulative_seq_lengths[index];
                    indices.extend(start..start + length);
                }
                let length = indices.len();
                let indices = Tensor::from_vec(indices, length, &self.device)?;
                Some(outputs.index_select(&indices, 0)?)
            } else {
                Some(outputs)
            }
        } else {
            None
        };

        Ok((pooled_embeddings, raw_embeddings))
    }

    /// One pooled embedding for a prepared media payload: the prompt's token ids plus the stem
    /// tensors, as the processor would hand them to `forward`.
    pub(crate) fn forward_media_inputs(
        &self,
        input_ids: &[u32],
        media: &MediaInputs,
    ) -> Result<Tensor> {
        let len = input_ids.len();
        let attention_mask = vec![1.0f32; len];
        let hidden_states = self.encode(input_ids, &attention_mask, 1, len, Some(media))?;
        let positions = self.pool_positions(input_ids, 1, len);
        self.pool(&hidden_states, &positions)
    }

    /// Pooled embeddings `(items, projection_dim)` for prepared media payloads.
    ///
    /// Each item is encoded on its own rather than padded into one batch: the sequences differ in
    /// length (an image is a fixed 261 ids, a clip whatever its duration needs), and padding them
    /// together would only grow the `[len, len]` disentangled bias every layer materializes.
    fn forward_media(&self, items: &[PreparedMedia]) -> Result<Tensor> {
        let pooled = items
            .iter()
            .map(|item| match item {
                PreparedMedia::OmniDebertaImage {
                    input_ids,
                    pixel_values,
                } => self.forward_media_inputs(
                    input_ids,
                    &MediaInputs::Image {
                        pixel_values: pixel_values.clone(),
                    },
                ),
                PreparedMedia::Audio {
                    input_ids,
                    input_features,
                    features_mask,
                } => self.forward_media_inputs(
                    input_ids,
                    &MediaInputs::Audio {
                        input_features: input_features.clone(),
                        features_mask: features_mask.clone(),
                    },
                ),
                PreparedMedia::Image { .. } => candle::bail!(
                    "OmniDeBERTa takes whole images (`OmniDebertaImage`), not the pre-flattened \
                     patch layout EmbeddingGemma 2 uses"
                ),
            })
            .collect::<Result<Vec<_>>>()?;
        Tensor::cat(&pooled, 0)
    }
}

impl Model for OmniDebertaModel {
    fn is_padded(&self) -> bool {
        true
    }

    fn embed(&self, batch: Batch) -> Result<(Option<Tensor>, Option<Tensor>)> {
        self.forward(batch)
    }

    fn media_geometry(&self) -> Option<MediaGeometry> {
        // Only when a stem actually loaded: `media_geometry` and `embed_media` must never
        // disagree about what is served.
        let has_stem = self.embeddings.image_stem.is_some() || self.embeddings.audio_stem.is_some();
        has_stem.then_some(MediaGeometry::OmniDeberta {
            image_size: self.config.image_size,
            patch_size: self.config.patch_size,
        })
    }

    fn embed_media(&self, items: &[PreparedMedia]) -> Result<Tensor> {
        self.forward_media(items)
    }
}
