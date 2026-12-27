#[cfg(feature = "accelerate")]
extern crate accelerate_src;

#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

use crate::layers::RopeParameters;
use candle::{Result, Tensor};
use serde::Deserialize;
use text_embeddings_backend_core::{Batch, MediaGeometry};

mod bert;
mod debertav2;
mod dense;
mod distilbert;
mod embedding_gemma2;
mod gemma3;
mod gemma4_audio;
mod gemma4_vision;
mod gte;
mod jina;
mod jina_code;
mod llama;
mod mistral;
mod modernbert;
mod mpnet;
mod nomic;
mod omni_deberta;
mod pplx1;
mod qwen2;
mod qwen3;

#[cfg(feature = "cuda")]
mod flash_bert;

#[cfg(feature = "cuda")]
mod flash_distilbert;

#[cfg(feature = "cuda")]
mod flash_embedding_gemma2;

#[cfg(feature = "cuda")]
mod flash_gte;

#[cfg(feature = "cuda")]
mod flash_jina;

#[cfg(feature = "cuda")]
mod flash_jina_code;

#[cfg(feature = "cuda")]
mod flash_mistral;

#[cfg(feature = "cuda")]
mod flash_modernbert;

#[cfg(feature = "cuda")]
mod flash_nomic;

#[cfg(feature = "cuda")]
mod flash_qwen2;

#[cfg(feature = "cuda")]
mod flash_qwen3;

pub use bert::{BertConfig, BertModel, PositionEmbeddingType};
pub use debertav2::{DebertaV2Config, DebertaV2Model};
pub use dense::{Dense, DenseConfig, DenseLayer};
pub use distilbert::{DistilBertConfig, DistilBertModel};
pub use embedding_gemma2::{EmbeddingGemma2Config, EmbeddingGemma2Model};
pub use gemma3::{Gemma3Config, Gemma3Model};
pub use gte::{GTEConfig, GTEModel};
pub use jina::JinaBertModel;
pub use jina_code::JinaCodeBertModel;
pub use llama::LlamaConfig;
pub use mistral::MistralConfig;
pub use modernbert::{ModernBertConfig, ModernBertModel};
pub use mpnet::{MPNetConfig, MPNetModel};
pub use nomic::{NomicBertModel, NomicConfig};
pub use omni_deberta::{OmniDebertaConfig, OmniDebertaModel};
pub use pplx1::{Pplx1Config, Pplx1Model};
pub use qwen2::Qwen2Config;
pub use qwen3::{Qwen3Config, Qwen3Model};

#[cfg(feature = "cuda")]
pub use flash_bert::FlashBertModel;

#[cfg(feature = "cuda")]
pub use flash_distilbert::FlashDistilBertModel;

#[cfg(feature = "cuda")]
pub use flash_embedding_gemma2::FlashEmbeddingGemma2Model;

#[cfg(feature = "cuda")]
pub use flash_gte::FlashGTEModel;

#[cfg(feature = "cuda")]
pub use flash_jina::FlashJinaBertModel;

#[cfg(feature = "cuda")]
pub use flash_jina_code::FlashJinaCodeBertModel;

#[cfg(feature = "cuda")]
pub use flash_mistral::FlashMistralModel;

#[cfg(feature = "cuda")]
pub use flash_modernbert::FlashModernBertModel;

#[cfg(feature = "cuda")]
pub use flash_nomic::FlashNomicBertModel;

#[cfg(feature = "cuda")]
pub use flash_qwen2::FlashQwen2Model;

#[cfg(feature = "cuda")]
pub use flash_qwen3::FlashQwen3Model;

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum AttentionType {
    FullAttention,
    SlidingAttention,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub(crate) struct RopeParametersByAttention {
    full_attention: Option<RopeParameters>,
    sliding_attention: Option<RopeParameters>,
}

impl RopeParametersByAttention {
    fn get(&self, attention_type: AttentionType) -> Option<&RopeParameters> {
        match attention_type {
            AttentionType::FullAttention => self.full_attention.as_ref(),
            AttentionType::SlidingAttention => self.sliding_attention.as_ref(),
        }
    }
}

/// One media payload after preprocessing: the placeholder-framed prompt plus the encoder's input
/// tensors, exactly as the model's processor would hand them to `forward`.
///
/// Public so that a caller holding already-prepared tensors (the fixture tests, a different
/// front end) can drive the towers without going through the byte decoders.
///
/// The *image* layouts are per-family, because the two vision towers take genuinely different
/// inputs: EmbeddingGemma 2 wants patches already flattened and placed, OmniDeBERTa wants the
/// whole resized square and cuts the patches itself. Audio is one variant because both families
/// read the same `(1, frames, mel)` log-mel features from `media::prepare_audio`.
#[derive(Debug)]
pub enum PreparedMedia {
    /// EmbeddingGemma 2: pre-flattened, pre-placed patches.
    Image {
        /// `<bos> <boi> <image> x n <eoi> <eos>`.
        input_ids: Vec<u32>,
        /// `(1, max_patches, patch_size^2 * 3)` `f32` in `[0, 1]`, padding rows zero.
        pixel_values: Tensor,
        /// `(1, max_patches, 2)` `i64` `(x, y)` patch positions, padding rows `(-1, -1)`.
        position_ids: Tensor,
    },
    /// OmniDeBERTa: the whole image, resized to a fixed square. There is no padded patch axis and
    /// no position ids — the stem cuts the grid and adds its own row and column embeddings.
    OmniDebertaImage {
        /// `[CLS] [EMBED] [IMG] <image> x n [/IMG] [SEP]`.
        input_ids: Vec<u32>,
        /// `(images, 3, image_size, image_size)` `f32` NCHW, normalized by the image processor.
        pixel_values: Tensor,
    },
    Audio {
        /// `<bos> <boa> <audio> x n <eoa> <eos>`, or OmniDeBERTa's `[EMBED]`-carrying framing.
        input_ids: Vec<u32>,
        /// `(1, frames, mel)` `f32` log-mel features.
        input_features: Tensor,
        /// `(1, frames)`, non-zero for a real frame.
        features_mask: Tensor,
    },
}

impl PreparedMedia {
    pub fn input_ids(&self) -> &[u32] {
        match self {
            PreparedMedia::Image { input_ids, .. }
            | PreparedMedia::OmniDebertaImage { input_ids, .. }
            | PreparedMedia::Audio { input_ids, .. } => input_ids,
        }
    }
}

pub(crate) trait Model {
    fn is_padded(&self) -> bool;

    fn embed(&self, _batch: Batch) -> Result<(Option<Tensor>, Option<Tensor>)> {
        candle::bail!("`embed` is not implemented for this model");
    }

    fn predict(&self, _batch: Batch) -> Result<Tensor> {
        candle::bail!("`predict` is not implemented for this model");
    }

    /// How this model's processor turns a media payload into placeholder tokens, or `None` when
    /// it has no media encoder loaded.
    fn media_geometry(&self) -> Option<MediaGeometry> {
        None
    }

    /// Pooled embeddings `(num_items, embedding_dim)` for a batch of prepared media items.
    fn embed_media(&self, _items: &[PreparedMedia]) -> Result<Tensor> {
        candle::bail!("`embed_media` is not implemented for this model");
    }
}
