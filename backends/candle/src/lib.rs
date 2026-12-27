mod alibi;
#[cfg(feature = "cuda")]
mod compute_cap;
#[cfg(feature = "cuda")]
mod flash_attn;
mod layers;
mod models;

use anyhow::Context;
use candle::{DType, Device};
use candle_nn::VarBuilder;
use nohash_hasher::BuildNoHashHasher;
use serde::{de::Deserializer, Deserialize};
use std::collections::HashMap;
use std::path::Path;
use text_embeddings_backend_core::{
    Backend, BackendError, Batch, Embedding, Embeddings, MediaBatch, MediaGeometry, MediaKind,
    ModelType, Predictions,
};
use text_embeddings_backend_media::{
    audio::FEATURE_SIZE, gemma2_image::ImageConfig, prepare_audio, prepare_gemma2_image,
    prepare_image,
    MediaTokenIds, MediaTokens,
};

#[cfg(feature = "cuda")]
use crate::compute_cap::{
    compatible_compute_cap, get_compile_compute_cap, get_runtime_compute_cap,
};
pub use crate::models::PreparedMedia;
use crate::models::{
    BertConfig, BertModel, DebertaV2Config, DebertaV2Model, Dense, DenseConfig, DenseLayer,
    DistilBertConfig, DistilBertModel, EmbeddingGemma2Config, EmbeddingGemma2Model, GTEConfig,
    GTEModel, Gemma3Config, Gemma3Model, JinaBertModel, JinaCodeBertModel, LlamaConfig,
    MPNetConfig, MPNetModel, MistralConfig, Model, ModernBertConfig, ModernBertModel,
    NomicBertModel, NomicConfig, OmniDebertaConfig, OmniDebertaModel, Pplx1Config, Pplx1Model,
    Qwen2Config, Qwen3Config, Qwen3Model,
};
#[cfg(feature = "cuda")]
use crate::models::{
    FlashBertModel, FlashDistilBertModel, FlashEmbeddingGemma2Model, FlashGTEModel,
    FlashJinaBertModel, FlashJinaCodeBertModel, FlashMistralModel, FlashModernBertModel,
    FlashNomicBertModel, FlashQwen2Model, FlashQwen3Model,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FlashAttn {
    V1,
    V2,
}

#[allow(unused)]
fn use_flash_attn(supported: &[FlashAttn]) -> bool {
    #[cfg(not(feature = "cuda"))]
    {
        tracing::warn!("Flash Attention is not supported on CPU yet");
        false
    }
    #[cfg(feature = "cuda")]
    {
        if std::env::var("USE_FLASH_ATTENTION")
            .unwrap_or_else(|_| "True".to_string())
            .to_lowercase()
            != "true"
        {
            false
        } else {
            supported.iter().any(|v| match v {
                FlashAttn::V1 => cfg!(feature = "flash-attn-v1"),
                FlashAttn::V2 => {
                    cfg!(feature = "flash-attn") && get_runtime_compute_cap().is_ok_and(|x| x >= 80)
                }
            })
        }
    }
}

/// This enum is needed to be able to differentiate between jina models that also use
/// the `bert` model type and valid Bert models.
#[derive(Debug, Clone, PartialEq)]
pub enum BertConfigWrapper {
    JinaBert(BertConfig),
    JinaCodeBert(BertConfig),
    Bert(BertConfig),
}

/// Custom deserializer is required as we need to capture both whether the `_name_or_path` value
/// is any of the JinaBERT alternatives, or alternatively to also support fine-tunes and re-uploads
/// with Sentence Transformers, we also need to check the value for the `auto_map.AutoConfig`
/// configuration file, and see if that points to the relevant remote code repositories on the Hub
impl<'de> Deserialize<'de> for BertConfigWrapper {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        use serde::de::Error;

        #[allow(unused_mut)]
        let mut value = serde_json::Value::deserialize(deserializer)?;

        let name_or_path = value
            .get("_name_or_path")
            .and_then(|v| v.as_str())
            .map(ToString::to_string)
            .unwrap_or_default();

        let auto_config = value
            .get("auto_map")
            .and_then(|v| v.get("AutoConfig"))
            .and_then(|v| v.as_str())
            .map(ToString::to_string)
            .unwrap_or_default();

        let config = BertConfig::deserialize(value).map_err(Error::custom)?;

        if name_or_path == "jinaai/jina-bert-implementation"
            || auto_config.contains("jinaai/jina-bert-implementation")
        {
            // https://huggingface.co/jinaai/jina-bert-implementation
            Ok(Self::JinaBert(config))
        } else if name_or_path == "jinaai/jina-bert-v2-qk-post-norm"
            || auto_config.contains("jinaai/jina-bert-v2-qk-post-norm")
        {
            // https://huggingface.co/jinaai/jina-bert-v2-qk-post-norm
            Ok(Self::JinaCodeBert(config))
        } else {
            Ok(Self::Bert(config))
        }
    }
}

#[derive(Deserialize)]
#[serde(tag = "model_type", rename_all = "kebab-case")]
enum Config {
    Bert(BertConfigWrapper),
    DebertaV2(DebertaV2Config),
    Camembert(BertConfig),
    #[serde(rename(deserialize = "distilbert"))]
    DistilBert(DistilBertConfig),
    #[serde(rename(deserialize = "embedding_gemma2"))]
    EmbeddingGemma2(EmbeddingGemma2Config),
    #[serde(rename(deserialize = "gemma3_text"))]
    Gemma3(Gemma3Config),
    #[serde(alias = "new")]
    Gte(GTEConfig),
    #[serde(rename = "mpnet")]
    MPNet(MPNetConfig),
    #[allow(dead_code)] // NOTE: As it's only used when `cuda` feature is enabled
    Mistral(MistralConfig),
    #[serde(rename(deserialize = "modernbert"))]
    ModernBert(ModernBertConfig),
    #[serde(rename(deserialize = "nomic_bert"))]
    NomicBert(NomicConfig),
    #[serde(rename(deserialize = "omni_deberta"))]
    OmniDeberta(OmniDebertaConfig),
    #[allow(dead_code)] // NOTE: As it's only used when `cuda` feature is enabled
    Qwen2(Qwen2Config),
    Qwen3(Qwen3Config),
    #[serde(rename(deserialize = "bidirectional_pplx_qwen3"))]
    Pplx1(Pplx1Config),
    Roberta(BertConfig),
    XlmRoberta(BertConfig),
    #[allow(dead_code)]
    #[serde(alias = "llama_bidirec")]
    Llama(LlamaConfig),
}

/// The byte-to-tensor front end for a model whose media towers loaded: the placeholder ids its
/// prompts are framed with and the image processor settings, both resolved once at start-up.
struct MediaFrontEnd {
    geometry: MediaGeometry,
    tokens: MediaTokens,
    /// EmbeddingGemma 2's aspect-ratio-preserving resize settings. `None` under
    /// [`MediaGeometry::OmniDeberta`], whose processor resizes to a fixed square and needs no
    /// configuration beyond the geometry itself.
    image_config: Option<ImageConfig>,
}

pub struct CandleBackend {
    device: Device,
    model: Box<dyn Model + Send>,
    dense_layers: Vec<Box<dyn DenseLayer + Send>>,
    media: Option<MediaFrontEnd>,
}

impl CandleBackend {
    pub fn new(
        model_path: &Path,
        dtype: String,
        model_type: ModelType,
        dense_paths: Option<Vec<String>>,
    ) -> Result<Self, BackendError> {
        // Default files
        let default_safetensors = model_path.join("model.safetensors");
        let default_pytorch = model_path.join("pytorch_model.bin");

        // Single Files
        let model_files = if default_safetensors.exists() {
            vec![default_safetensors]
        } else if default_pytorch.exists() {
            vec![default_pytorch]
        }
        // Sharded weights
        else {
            // Get index file
            let index_file = model_path.join("model.safetensors.index.json");

            // Parse file
            let index_file_string: String = std::fs::read_to_string(&index_file)
                .map_err(|err| BackendError::Start(err.to_string()))?;
            let json: serde_json::Value = serde_json::from_str(&index_file_string)
                .map_err(|err| BackendError::Start(err.to_string()))?;

            let weight_map = match json.get("weight_map") {
                None => {
                    return Err(BackendError::Start(format!(
                        "no weight map in {index_file:?}"
                    )));
                }
                Some(serde_json::Value::Object(map)) => map,
                Some(_) => {
                    return Err(BackendError::Start(format!(
                        "weight map in {index_file:?} is not a map"
                    )));
                }
            };
            let mut safetensors_files = std::collections::HashSet::new();
            for value in weight_map.values() {
                if let Some(file) = value.as_str() {
                    safetensors_files.insert(file.to_string());
                }
            }

            // Collect paths
            safetensors_files
                .iter()
                .map(|n| model_path.join(n))
                .collect()
        };

        // Load config
        let config: String = std::fs::read_to_string(model_path.join("config.json"))
            .context("Unable to read config file")
            .map_err(|err| BackendError::Start(format!("{err:?}")))?;

        let config_value: serde_json::Value = serde_json::from_str(&config)
            .context("Unable to parse config.json")
            .map_err(|err| BackendError::Start(format!("{err:?}")))?;

        if let Some(hidden_act) = config_value.get("hidden_act").and_then(|v| v.as_str()) {
            if hidden_act == "gelu" {
                // NOTE: https://github.com/huggingface/text-embeddings-inference/pull/753
                tracing::warn!("The `config.json` contains `hidden_act=gelu` and GeLU + tanh approximation will be used instead of exact GeLU (aka. GeLU erf), which might lead to subtle differences with Transformers or Sentence Transformers outputs which use exact GeLU when `hidden_act=gelu`, unless specified otherwise. GeLU + tanh is more efficient and more consistent across devices (e.g., cuBLASLt comes with fused GeLU + tanh), and will have negligible impact on the inference quality.");
            }
        }

        let media_token_ids = MediaTokenIds::from_config_json(&config_value);
        let config: Config = serde_json::from_value(config_value)
            .context("Model is not supported")
            .map_err(|err| BackendError::Start(format!("{err:?}")))?;

        // Get candle device
        let device = if candle::utils::cuda_is_available() {
            #[cfg(feature = "cuda")]
            match compatible_compute_cap() {
                Ok(true) => Device::new_cuda(0),
                Ok(false) => {
                    return Err(BackendError::Start(format!(
                        "Runtime compute cap {} is not compatible with compile time compute cap {}",
                        get_runtime_compute_cap().unwrap(),
                        get_compile_compute_cap().unwrap()
                    )));
                }
                Err(err) => {
                    tracing::warn!("Could not find a compatible CUDA device on host: {err:?}");
                    tracing::warn!("Using CPU instead");
                    Ok(Device::Cpu)
                }
            }
            #[cfg(not(feature = "cuda"))]
            Ok(Device::Cpu)
        } else if candle::utils::metal_is_available() {
            Device::new_metal(0)
        } else {
            Ok(Device::Cpu)
        }
        .map_err(|err| BackendError::Start(err.to_string()))?;

        // Get candle dtype
        let dtype = if &dtype == "float32" {
            Ok(DType::F32)
        } else if &dtype == "float16" {
            Ok(DType::F16)
        } else {
            Err(BackendError::Start(format!(
                "DType {dtype} is not supported"
            )))
        }?;

        let vb = if model_files.len() == 1 && model_files[0].extension().unwrap() == "bin" {
            VarBuilder::from_pth(&model_files[0], dtype, &device)
        } else {
            unsafe { VarBuilder::from_mmaped_safetensors(&model_files, dtype, &device) }
        }
        .s()?;

        let model: Result<Box<dyn Model + Send>, BackendError> = match (config, &device) {
            #[cfg(not(feature = "cuda"))]
            (_, Device::Cuda(_)) => Err(BackendError::Start(
                "`cuda` feature is not enabled".to_string(),
            )),
            (Config::Bert(config), Device::Cpu | Device::Metal(_)) => match config {
                BertConfigWrapper::JinaBert(config) => {
                    tracing::info!("Starting JinaBert model on {:?}", device);
                    Ok(Box::new(JinaBertModel::load(vb, &config, model_type).s()?))
                }
                BertConfigWrapper::JinaCodeBert(config) => {
                    tracing::info!("Starting JinaCodeBert model on {:?}", device);
                    Ok(Box::new(
                        JinaCodeBertModel::load(vb, &config, model_type).s()?,
                    ))
                }
                BertConfigWrapper::Bert(config) => {
                    tracing::info!("Starting Bert model on {:?}", device);
                    Ok(Box::new(BertModel::load(vb, &config, model_type).s()?))
                }
            },
            (Config::DebertaV2(config), Device::Cpu | Device::Metal(_)) => {
                tracing::info!("Starting DebertaV2 model on {:?}", device);
                Ok(Box::new(DebertaV2Model::load(vb, &config, model_type).s()?))
            }
            (Config::OmniDeberta(config), Device::Cpu | Device::Metal(_)) => {
                tracing::info!("Starting OmniDeBERTa model on {:?}", device);
                Ok(Box::new(
                    OmniDebertaModel::load(vb, &config, model_type).s()?,
                ))
            }
            (
                Config::Camembert(config) | Config::Roberta(config) | Config::XlmRoberta(config),
                Device::Cpu | Device::Metal(_),
            ) => {
                tracing::info!("Starting Bert model on {:?}", device);
                Ok(Box::new(
                    BertModel::load_roberta(vb, &config, model_type).s()?,
                ))
            }
            (Config::DistilBert(config), Device::Cpu | Device::Metal(_)) => {
                tracing::info!("Starting DistilBert model on {:?}", device);
                Ok(Box::new(
                    DistilBertModel::load(vb, &config, model_type).s()?,
                ))
            }
            (Config::EmbeddingGemma2(config), Device::Cpu | Device::Metal(_)) => {
                if !matches!(dtype, DType::F32 | DType::F16) {
                    Err(BackendError::Start(
                        "EmbeddingGemma2 is only supported in fp32 or fp16 precision".to_string(),
                    ))
                } else {
                    tracing::info!("Starting EmbeddingGemma2 model on {:?}", device);
                    Ok(Box::new(
                        EmbeddingGemma2Model::load(vb, &config, model_type).s()?,
                    ))
                }
            }
            (Config::Gemma3(config), Device::Cpu | Device::Metal(_)) => {
                // TODO(alvarobartt): Enable Flash Attention with BF16 once supported on Metal
                if dtype != DType::F32 {
                    Err(BackendError::Start(
                        "Gemma3 is only supported in fp32 precision".to_string(),
                    ))
                } else {
                    tracing::info!("Starting Gemma3 model on {:?}", device);
                    Ok(Box::new(Gemma3Model::load(vb, &config, model_type).s()?))
                }
            }
            (Config::Gte(config), Device::Cpu | Device::Metal(_)) => {
                tracing::info!("Starting GTE model on {:?}", device);
                Ok(Box::new(GTEModel::load(vb, &config, model_type).s()?))
            }
            (Config::MPNet(config), _) => {
                tracing::info!("Starting MPNet model on {:?}", device);
                Ok(Box::new(MPNetModel::load(vb, &config, model_type).s()?))
            }
            (Config::Llama(_), Device::Cpu | Device::Metal(_)) => Err(BackendError::Start(
                "Llama is only supported on Cuda devices in fp16 with flash attention enabled"
                    .to_string(),
            )),
            (Config::Mistral(_), Device::Cpu | Device::Metal(_)) => Err(BackendError::Start(
                "Mistral is only supported on Cuda devices in fp16 with flash attention enabled"
                    .to_string(),
            )),
            (Config::ModernBert(config), Device::Cpu | Device::Metal(_)) => {
                tracing::info!("Starting ModernBert model on {:?}", device);
                Ok(Box::new(
                    ModernBertModel::load(vb, &config, model_type).s()?,
                ))
            }
            (Config::NomicBert(config), Device::Cpu | Device::Metal(_)) => {
                tracing::info!("Starting NomicBert model on {:?}", device);
                Ok(Box::new(NomicBertModel::load(vb, &config, model_type).s()?))
            }
            (Config::Qwen2(_), Device::Cpu | Device::Metal(_)) => Err(BackendError::Start(
                "Qwen2 is only supported on Cuda devices in fp16 with flash attention enabled"
                    .to_string(),
            )),
            (Config::Qwen3(config), Device::Cpu | Device::Metal(_)) => {
                tracing::info!("Starting Qwen3 model on {:?}", device);
                Ok(Box::new(Qwen3Model::load(vb, &config, model_type).s()?))
            }
            (Config::Pplx1(config), Device::Cpu | Device::Metal(_)) => {
                // TODO(alvarobartt): Enable Flash Attention with BF16 once supported on Metal
                if dtype != DType::F32 {
                    Err(BackendError::Start(
                        "Pplx1 is only supported in fp32 precision".to_string(),
                    ))
                } else {
                    tracing::info!("Starting Pplx1 model on {:?}", device);
                    Ok(Box::new(Pplx1Model::load(vb, &config, model_type).s()?))
                }
            }
            #[cfg(feature = "cuda")]
            (Config::Bert(config), Device::Cuda(_)) => {
                if dtype == DType::F16 && use_flash_attn(&[FlashAttn::V1, FlashAttn::V2]) {
                    match config {
                        BertConfigWrapper::JinaBert(config) => {
                            tracing::info!("Starting FlashJinaBert model on {:?}", device);
                            Ok(Box::new(
                                FlashJinaBertModel::load(vb, &config, model_type).s()?,
                            ))
                        }
                        BertConfigWrapper::JinaCodeBert(config) => {
                            tracing::info!("Starting FlashJinaCodeBert model on {:?}", device);
                            Ok(Box::new(
                                FlashJinaCodeBertModel::load(vb, &config, model_type).s()?,
                            ))
                        }
                        BertConfigWrapper::Bert(config) => {
                            tracing::info!("Starting FlashBert model on {:?}", device);
                            Ok(Box::new(FlashBertModel::load(vb, &config, model_type).s()?))
                        }
                    }
                } else {
                    match config {
                        BertConfigWrapper::JinaBert(config) => {
                            tracing::info!("Starting JinaBert model on {:?}", device);
                            Ok(Box::new(JinaBertModel::load(vb, &config, model_type).s()?))
                        }
                        BertConfigWrapper::JinaCodeBert(config) => {
                            tracing::info!("Starting JinaCodeBert model on {:?}", device);
                            Ok(Box::new(
                                JinaCodeBertModel::load(vb, &config, model_type).s()?,
                            ))
                        }
                        BertConfigWrapper::Bert(config) => {
                            tracing::info!("Starting Bert model on {:?}", device);
                            Ok(Box::new(BertModel::load(vb, &config, model_type).s()?))
                        }
                    }
                }
            }
            #[cfg(feature = "cuda")]
            (
                Config::Camembert(config) | Config::Roberta(config) | Config::XlmRoberta(config),
                Device::Cuda(_),
            ) => {
                if dtype == DType::F16 && use_flash_attn(&[FlashAttn::V1, FlashAttn::V2]) {
                    tracing::info!("Starting FlashBert model on {:?}", device);
                    Ok(Box::new(
                        FlashBertModel::load_roberta(vb, &config, model_type).s()?,
                    ))
                } else {
                    tracing::info!("Starting Bert model on {:?}", device);
                    Ok(Box::new(
                        BertModel::load_roberta(vb, &config, model_type).s()?,
                    ))
                }
            }
            #[cfg(feature = "cuda")]
            (Config::DebertaV2(config), Device::Cuda(_)) => {
                tracing::info!("Starting DebertaV2 model on {:?}", device);
                Ok(Box::new(DebertaV2Model::load(vb, &config, model_type).s()?))
            }
            // NOTE: no flash-attention variant. OmniDeBERTa's disentangled attention adds a
            // dense `[batch, heads, len, len]` bias to the scores, which neither FA2's API nor
            // `candle-flash-attn` accepts, so the bias is materialized and fed to a plain
            // attention on every device.
            #[cfg(feature = "cuda")]
            (Config::OmniDeberta(config), Device::Cuda(_)) => {
                tracing::info!("Starting OmniDeBERTa model on {:?}", device);
                Ok(Box::new(
                    OmniDebertaModel::load(vb, &config, model_type).s()?,
                ))
            }
            #[cfg(feature = "cuda")]
            (Config::DistilBert(config), Device::Cuda(_)) => {
                if dtype == DType::F16 && use_flash_attn(&[FlashAttn::V2]) {
                    tracing::info!("Starting FlashDistilBert model on {:?}", device);
                    Ok(Box::new(
                        FlashDistilBertModel::load(vb, &config, model_type).s()?,
                    ))
                } else {
                    tracing::info!("Starting DistilBertModel model on {:?}", device);
                    Ok(Box::new(
                        DistilBertModel::load(vb, &config, model_type).s()?,
                    ))
                }
            }
            #[cfg(feature = "cuda")]
            (Config::EmbeddingGemma2(config), Device::Cuda(_)) => {
                if !matches!(dtype, DType::F32 | DType::F16) {
                    Err(BackendError::Start(
                        "EmbeddingGemma2 is only supported in fp32 or fp16 precision".to_string(),
                    ))
                } else if dtype == DType::F16 && use_flash_attn(&[FlashAttn::V2]) {
                    tracing::info!("Starting FlashEmbeddingGemma2 model on {:?}", device);
                    Ok(Box::new(
                        FlashEmbeddingGemma2Model::load(vb, &config, model_type).s()?,
                    ))
                } else {
                    tracing::info!("Starting EmbeddingGemma2 model on {:?}", device);
                    Ok(Box::new(
                        EmbeddingGemma2Model::load(vb, &config, model_type).s()?,
                    ))
                }
            }
            #[cfg(feature = "cuda")]
            (Config::Gemma3(config), Device::Cuda(_)) => {
                // TODO(alvarobartt): Enable Flash Attention with BF16 once supported on CUDA
                if dtype != DType::F32 {
                    Err(BackendError::Start(
                        "Gemma3 is only supported in fp32 precision".to_string(),
                    ))
                } else {
                    tracing::info!("Starting Gemma3 model on {:?}", device);
                    Ok(Box::new(Gemma3Model::load(vb, &config, model_type).s()?))
                }
            }
            #[cfg(feature = "cuda")]
            (Config::Gte(config), Device::Cuda(_)) => {
                if dtype == DType::F16 && use_flash_attn(&[FlashAttn::V1, FlashAttn::V2]) {
                    tracing::info!("Starting FlashGTE model on {:?}", device);
                    Ok(Box::new(FlashGTEModel::load(vb, &config, model_type).s()?))
                } else {
                    tracing::info!("Starting GTE model on {:?}", device);
                    Ok(Box::new(GTEModel::load(vb, &config, model_type).s()?))
                }
            }
            #[cfg(feature = "cuda")]
            (Config::Mistral(config), Device::Cuda(_)) => {
                if !(dtype == DType::F16 && use_flash_attn(&[FlashAttn::V2])) {
                    return Err(BackendError::Start("Mistral is only supported on Cuda devices in fp16 with flash attention v2 enabled".to_string()));
                }
                tracing::info!("Starting FlashMistral model on {:?}", device);
                Ok(Box::new(
                    FlashMistralModel::load(vb, &config, model_type).s()?,
                ))
            }
            #[cfg(feature = "cuda")]
            (Config::ModernBert(config), Device::Cuda(_)) => {
                if dtype == DType::F16 && use_flash_attn(&[FlashAttn::V2]) {
                    tracing::info!("Starting FlashModernBert model on {:?}", device);
                    Ok(Box::new(
                        FlashModernBertModel::load(vb, &config, model_type).s()?,
                    ))
                } else {
                    #[cfg(feature = "flash-attn-v1")]
                    tracing::warn!("Flash attention V1 cannot be used with ModernBert because it lacks windowing support.");
                    tracing::info!("Starting ModernBert model on {:?}", device);
                    Ok(Box::new(
                        ModernBertModel::load(vb, &config, model_type).s()?,
                    ))
                }
            }
            #[cfg(feature = "cuda")]
            (Config::NomicBert(config), Device::Cuda(_)) => {
                if dtype == DType::F16 && use_flash_attn(&[FlashAttn::V2]) {
                    tracing::info!("Starting FlashNomicBert model on {:?}", device);
                    Ok(Box::new(
                        FlashNomicBertModel::load(vb, &config, model_type).s()?,
                    ))
                } else {
                    tracing::info!("Starting NomicBert model on {:?}", device);
                    Ok(Box::new(NomicBertModel::load(vb, &config, model_type).s()?))
                }
            }
            #[cfg(feature = "cuda")]
            (Config::Qwen2(config), Device::Cuda(_)) => {
                if !(dtype == DType::F16 && use_flash_attn(&[FlashAttn::V1, FlashAttn::V2])) {
                    return Err(BackendError::Start("Qwen2 is only supported on Cuda devices in fp16 with flash attention v2 enabled".to_string()));
                }
                tracing::info!("Starting FlashQwen2 model on {:?}", device);
                Ok(Box::new(
                    FlashQwen2Model::load(vb, &config, model_type).s()?,
                ))
            }
            #[cfg(feature = "cuda")]
            (Config::Qwen3(config), Device::Cuda(_)) => {
                if dtype == DType::F16 && use_flash_attn(&[FlashAttn::V1, FlashAttn::V2]) {
                    tracing::info!("Starting FlashQwen3 model on {:?}", device);
                    Ok(Box::new(
                        FlashQwen3Model::load(vb, &config, model_type).s()?,
                    ))
                } else {
                    tracing::info!("Starting Qwen3 model on {:?}", device);
                    Ok(Box::new(Qwen3Model::load(vb, &config, model_type).s()?))
                }
            }
            #[cfg(feature = "cuda")]
            (Config::Pplx1(config), Device::Cuda(_)) => {
                // TODO(alvarobartt): Enable Flash Attention with BF16 once supported on CUDA
                if dtype != DType::F32 {
                    Err(BackendError::Start(
                        "Pplx1 is only supported in fp32 precision".to_string(),
                    ))
                } else {
                    tracing::info!("Starting Pplx1 model on {:?}", device);
                    Ok(Box::new(Pplx1Model::load(vb, &config, model_type).s()?))
                }
            }
            #[cfg(feature = "cuda")]
            (Config::Llama(config), Device::Cuda(_)) => match config.rope_scaling {
                Some(_) => Err(BackendError::Start(
                    "Rope scaling is not supported for FlashLlama yet".to_string(),
                )),
                None => {
                    let config = MistralConfig {
                        vocab_size: config.vocab_size,
                        hidden_size: config.hidden_size,
                        intermediate_size: config.intermediate_size,
                        num_hidden_layers: config.num_hidden_layers,
                        num_attention_heads: config.num_attention_heads,
                        num_key_value_heads: config.num_key_value_heads,
                        hidden_act: config.hidden_act,
                        max_position_embeddings: config.max_position_embeddings,
                        initializer_range: config.initializer_range,
                        rms_norm_eps: config.rms_norm_eps,
                        model_type: config.model_type.clone(),
                        rope_theta: config.rope_theta,
                        rope_parameters: config.rope_parameters,
                        sliding_window: config.sliding_window,
                        rope_scaling: config.rope_scaling,
                        use_bidirectional_attention: config.use_bidirectional_attention,
                    };
                    Ok(Box::new(
                        FlashMistralModel::load(vb, &config, model_type).s()?,
                    ))
                }
            },
        };

        let mut dense_layers = Vec::new();
        if let Some(dense_paths) = dense_paths {
            if !dense_paths.is_empty() {
                tracing::info!("Loading Dense module/s from path/s: {dense_paths:?}");

                for dense_path in dense_paths.iter() {
                    let dense_safetensors =
                        model_path.join(format!("{dense_path}/model.safetensors"));
                    let dense_pytorch = model_path.join(format!("{dense_path}/pytorch_model.bin"));

                    if dense_safetensors.exists() || dense_pytorch.exists() {
                        let dense_config_path =
                            model_path.join(format!("{dense_path}/config.json"));

                        let dense_config_str = std::fs::read_to_string(&dense_config_path)
                            .map_err(|err| {
                                BackendError::Start(format!(
                                    "Unable to read `{dense_path}/config.json` file: {err:?}",
                                ))
                            })?;
                        let dense_config: DenseConfig = serde_json::from_str(&dense_config_str)
                            .map_err(|err| {
                                BackendError::Start(format!(
                                    "Unable to parse `{dense_path}/config.json`: {err:?}",
                                ))
                            })?;

                        let dense_vb = if dense_safetensors.exists() {
                            unsafe {
                                VarBuilder::from_mmaped_safetensors(
                                    &[dense_safetensors],
                                    dtype,
                                    &device,
                                )
                            }
                            .s()?
                        } else {
                            VarBuilder::from_pth(&dense_pytorch, dtype, &device).s()?
                        };

                        let dense_layer = Box::new(Dense::load(dense_vb, &dense_config).s()?)
                            as Box<dyn DenseLayer + Send>;
                        dense_layers.push(dense_layer);

                        tracing::info!("Loaded Dense module from path: {dense_path}");
                    } else {
                        tracing::warn!("Dense module files not found for path: {dense_path}",);
                    }
                }
            }
        }

        let model = model?;

        // The media front end exists exactly when the model loaded a media tower, so
        // `media_geometry` and `embed_media` can never disagree about what is served
        let media = match model.media_geometry() {
            Some(geometry) => {
                let tokens = MediaTokens::resolve(model_path, &media_token_ids, &geometry)?;
                let image_config = match geometry {
                    MediaGeometry::EmbeddingGemma2 {
                        patch_size,
                        pooling_kernel_size,
                        max_soft_tokens,
                    } => Some(ImageConfig::from_geometry(
                        patch_size,
                        pooling_kernel_size,
                        max_soft_tokens,
                    )),
                    MediaGeometry::OmniDeberta { .. } => None,
                };
                tracing::info!("Media inputs are enabled with geometry {geometry:?}");
                Some(MediaFrontEnd {
                    geometry,
                    tokens,
                    image_config,
                })
            }
            None => None,
        };

        Ok(Self {
            device,
            model,
            dense_layers,
            media,
        })
    }

    /// Embed media items whose tensors are already prepared, bypassing the byte decoders.
    ///
    /// Returns one pooled embedding per item, in item order, with the Dense modules applied.
    pub fn embed_media_tensors(
        &self,
        items: &[PreparedMedia],
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        let mut pooled = self.model.embed_media(items).e()?;
        for dense in &self.dense_layers {
            pooled = dense.forward(&pooled).e()?;
        }
        pooled.to_dtype(DType::F32).e()?.to_vec2().e()
    }

    /// Decode one admitted payload into the tensors its tower takes.
    fn prepare_media(
        &self,
        item: &text_embeddings_backend_core::MediaItem,
    ) -> Result<PreparedMedia, BackendError> {
        let front_end = self
            .media
            .as_ref()
            .ok_or_else(|| text_embeddings_backend_core::unsupported_media("this model"))?;
        let as_u32 = |ids: Vec<i64>| -> Result<Vec<u32>, BackendError> {
            ids.into_iter()
                .map(|id| {
                    u32::try_from(id).map_err(|_| {
                        BackendError::Inference(format!("placeholder token id {id} is not a u32"))
                    })
                })
                .collect()
        };
        match item.kind {
            // The two vision towers take different inputs, so the decoder is chosen by the
            // geometry the model published rather than by the payload kind alone.
            MediaKind::Image { .. } => match front_end.geometry {
                MediaGeometry::OmniDeberta {
                    image_size,
                    patch_size: _,
                } => {
                    let inputs = prepare_image(item, &front_end.tokens)?;
                    Ok(PreparedMedia::OmniDebertaImage {
                        input_ids: as_u32(inputs.input_ids)?,
                        pixel_values: candle::Tensor::from_vec(
                            inputs.pixel_values,
                            (1, 3, image_size, image_size),
                            &self.device,
                        )
                        .e()?,
                    })
                }
                MediaGeometry::EmbeddingGemma2 { .. } => {
                    let image_config = front_end.image_config.as_ref().ok_or_else(|| {
                        BackendError::Inference(
                            "the EmbeddingGemma 2 image geometry loaded without its image                              configuration"
                                .to_string(),
                        )
                    })?;
                    let inputs = prepare_gemma2_image(item, &front_end.tokens, image_config)?;
                    let n_patches = inputs.n_patches;
                    let patch_dim = image_config.patch_dim();
                    Ok(PreparedMedia::Image {
                        input_ids: as_u32(inputs.input_ids)?,
                        pixel_values: candle::Tensor::from_vec(
                            inputs.pixel_values,
                            (1, n_patches, patch_dim),
                            &self.device,
                        )
                        .e()?,
                        position_ids: candle::Tensor::from_vec(
                            inputs.position_ids,
                            (1, n_patches, 2),
                            &self.device,
                        )
                        .e()?,
                    })
                }
            },
            MediaKind::Audio { .. } => {
                let inputs = prepare_audio(item, &front_end.tokens)?;
                let n_frames = inputs.n_frames;
                let mask: Vec<u8> = inputs.features_mask.iter().map(|&m| m as u8).collect();
                Ok(PreparedMedia::Audio {
                    input_ids: as_u32(inputs.input_ids)?,
                    input_features: candle::Tensor::from_vec(
                        inputs.features,
                        (1, n_frames, FEATURE_SIZE),
                        &self.device,
                    )
                    .e()?,
                    features_mask: candle::Tensor::from_vec(mask, (1, n_frames), &self.device)
                        .e()?,
                })
            }
        }
    }
}

impl Backend for CandleBackend {
    fn max_batch_size(&self) -> Option<usize> {
        // Limit max batch size to 4 on CPU
        if matches!(self.device, Device::Cpu) {
            return Some(4);
        }
        None
    }

    fn health(&self) -> Result<(), BackendError> {
        Ok(())
    }

    fn is_padded(&self) -> bool {
        self.model.is_padded()
    }

    fn media_geometry(&self) -> Option<MediaGeometry> {
        self.media.as_ref().map(|front_end| front_end.geometry)
    }

    fn embed_media(&self, batch: MediaBatch) -> Result<Embeddings, BackendError> {
        if batch.is_empty() {
            return Err(BackendError::Inference(
                "`embed_media` was given an empty batch".to_string(),
            ));
        }
        let items = batch
            .items
            .iter()
            .map(|item| self.prepare_media(item))
            .collect::<Result<Vec<_>, _>>()?;
        let pooled = self.embed_media_tensors(&items)?;

        let mut embeddings =
            HashMap::with_capacity_and_hasher(pooled.len(), BuildNoHashHasher::default());
        for (i, e) in batch.pooled_indices.into_iter().zip(pooled) {
            embeddings.insert(i as usize, Embedding::Pooled(e));
        }
        Ok(embeddings)
    }

    fn embed(&self, batch: Batch) -> Result<Embeddings, BackendError> {
        let batch_size = batch.len();
        let pooled_indices = batch.pooled_indices.clone();
        let raw_indices = batch.raw_indices.clone();

        // Used for indexing in the raw_embeddings tensor
        let input_lengths: Vec<usize> = (0..batch.len())
            .map(|i| {
                (batch.cumulative_seq_lengths[i + 1] - batch.cumulative_seq_lengths[i]) as usize
            })
            .collect();

        // Run forward
        let (pooled_embeddings, raw_embeddings) = self.model.embed(batch).e()?;

        // Apply Dense layers sequentially if available
        let pooled_embeddings = match pooled_embeddings {
            None => None,
            Some(mut pooled_embeddings) => {
                for dense in &self.dense_layers {
                    pooled_embeddings = dense.forward(&pooled_embeddings).e()?;
                }
                Some(pooled_embeddings)
            }
        };

        // Device => Host data transfer
        let pooled_embeddings = match pooled_embeddings {
            None => vec![],
            Some(pooled_embeddings) => pooled_embeddings.to_dtype(DType::F32).e()?.to_vec2().e()?,
        };

        // This transfer is expensive...
        let raw_embeddings = match raw_embeddings {
            None => vec![],
            Some(raw_embeddings) => raw_embeddings.to_dtype(DType::F32).e()?.to_vec2().e()?,
        };

        let mut embeddings =
            HashMap::with_capacity_and_hasher(batch_size, BuildNoHashHasher::default());
        for (i, e) in pooled_indices.into_iter().zip(pooled_embeddings) {
            embeddings.insert(i as usize, Embedding::Pooled(e));
        }

        let mut cumulative_length = 0;
        for i in raw_indices.into_iter() {
            let length = input_lengths[i as usize];
            let e = raw_embeddings[cumulative_length..cumulative_length + length].to_vec();
            embeddings.insert(i as usize, Embedding::All(e));
            cumulative_length += length;
        }

        Ok(embeddings)
    }

    fn predict(&self, batch: Batch) -> Result<Predictions, BackendError> {
        let batch_size = batch.len();

        let results = self.model.predict(batch).e()?;

        let results = results.to_dtype(DType::F32).e()?.to_vec2().e()?;

        let mut predictions =
            HashMap::with_capacity_and_hasher(batch_size, BuildNoHashHasher::default());
        for (i, r) in results.into_iter().enumerate() {
            predictions.insert(i, r);
        }

        Ok(predictions)
    }
}

pub trait WrapErr<O> {
    fn s(self) -> Result<O, BackendError>;
    fn e(self) -> Result<O, BackendError>;
}

impl<O> WrapErr<O> for Result<O, candle::Error> {
    fn s(self) -> Result<O, BackendError> {
        self.map_err(|e| BackendError::Start(e.to_string()))
    }
    fn e(self) -> Result<O, BackendError> {
        self.map_err(|e| BackendError::Inference(e.to_string()))
    }
}
