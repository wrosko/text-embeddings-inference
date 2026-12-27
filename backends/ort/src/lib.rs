use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::{Div, Mul};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use ndarray::{s, Axis};
use nohash_hasher::BuildNoHashHasher;
use ort::environment::Environment;
use ort::logging::LogLevel;
use ort::session::{builder::GraphOptimizationLevel, Session, SessionInputValue};
use serde::Deserialize;

use text_embeddings_backend_core::{
    unsupported_media, Backend, BackendError, Batch, Embedding, Embeddings, MediaBatch, MediaKind,
    ModelType, Pool, Predictions, IMAGE_PATCH_TOKENS, MAX_MEDIA_ITEMS_PER_REQUEST,
};

mod media;
use crate::media::MediaTokens;

#[cfg(test)]
mod tests;

const TOKEN_EMBEDDING_OUTPUTS: [&str; 2] = ["last_hidden_state", "token_embeddings"];

/// The process-wide ONNX Runtime environment.
///
/// `Session::builder` needs an explicit `Environment`, and ONNX Runtime allows exactly one per
/// process, so it is built once on first use and shared by every backend instance.
fn ort_environment() -> Result<&'static Environment, BackendError> {
    static ENVIRONMENT: OnceLock<Result<Environment, String>> = OnceLock::new();

    ENVIRONMENT
        .get_or_init(|| {
            let environment = ort::init()
                .with_name("text-embeddings-inference")
                .build()
                .map_err(|e| e.to_string())?;
            // ONNX Runtime's own log is forwarded to `tracing`, but `ort` opens the environment at
            // `Verbose`, which buries everything else under per-allocation chatter. Clamp it to
            // warnings unless `ORT_LOG` asks for more.
            environment.set_log_level(match std::env::var("ORT_LOG").as_deref() {
                Ok("fatal") => LogLevel::Fatal,
                Ok("error") => LogLevel::Error,
                Ok("info") => LogLevel::Info,
                Ok("verbose") => LogLevel::Verbose,
                _ => LogLevel::Warning,
            });
            Ok(environment)
        })
        .as_ref()
        .map_err(|e| {
            BackendError::Start(format!(
                "Failed to initialize the ONNX Runtime environment: {e}"
            ))
        })
}

/// Build and commit one ONNX Runtime session, with the execution-provider setup every graph in
/// a model directory shares.
///
/// Factored out so the text graph and the media graphs are provably configured the same way: they
/// share the one process-wide `Environment`, the same thread count, the same optimization level,
/// and — crucially — the same CUDA registration, including its `error_on_failure` behaviour. A
/// media session quietly landing on CPU while the text session held VRAM would be invisible in
/// every output except the latency.
fn commit_session(onnx_path: &Path, label: &str) -> Result<Session, BackendError> {
    #[allow(unused_mut)]
    let mut builder = Session::builder(ort_environment()?)
        .s()?
        .with_intra_threads(num_cpus::get())
        .s()?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .s()?;

    // Opt-in GPU execution.
    //
    // ONNX Runtime's default on a failed execution provider registration is to log and carry
    // on with CPU, which makes "I asked for CUDA" worthless as evidence: the server reaches
    // Ready and returns correct vectors while holding zero VRAM. `error_on_failure` turns that
    // into a propagated `Err`, so a build that explicitly enabled the `cuda` feature refuses to
    // start rather than silently serving CPU results. Set `ORT_CUDA_REQUIRED=0` to opt back
    // into the silent CPU fallback.
    #[cfg(feature = "cuda")]
    {
        let device_id: i32 = std::env::var("ORT_CUDA_DEVICE_ID")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let required = !matches!(
            std::env::var("ORT_CUDA_REQUIRED").as_deref(),
            Ok("0") | Ok("false") | Ok("no")
        );

        let cuda = ort::ep::CUDA::default().with_device_id(device_id).build();
        let cuda = if required {
            cuda.error_on_failure()
        } else {
            cuda.fail_silently()
        };

        builder = builder.with_execution_providers([cuda]).map_err(|e| {
            BackendError::Start(format!(
                "Failed to register the ONNX Runtime CUDA execution provider on device \
                 {device_id} for the {label} graph: {e}. Check that the CUDA 13 and cuDNN 9 \
                 runtime libraries are on the loader path. Set `ORT_CUDA_REQUIRED=0` to fall back \
                 to CPU instead."
            ))
        })?;

        if required {
            // Only provable in this branch: with `fail_silently` an `Ok` here says nothing
            // about whether the provider actually registered.
            tracing::info!(
                "Registered the ONNX Runtime CUDA execution provider on device {device_id} for \
                 the {label} graph"
            );
        } else {
            tracing::warn!(
                "`ORT_CUDA_REQUIRED=0`: a failed CUDA execution provider registration will \
                 fall back to CPU. Check the `ort::ep` log to see whether it registered."
            );
        }
    }

    #[cfg(not(feature = "cuda"))]
    let _ = label;

    builder.commit_from_file(onnx_path).s()
}

/// Fail start-up unless `session` declares every one of `required` as an input.
///
/// Guards against pointing the media loader at a graph that happens to sit at the probed path but
/// is not the graph this code knows how to feed. The alternative is an `ort` run error on the
/// first request, long after the server has reported itself Ready.
fn require_inputs(session: &Session, label: &str, required: &[&str]) -> Result<(), BackendError> {
    let present: Vec<&str> = session.inputs().iter().map(|input| input.name()).collect();
    for name in required {
        if !present.contains(name) {
            return Err(BackendError::Start(format!(
                "the {label} graph does not take `{name}`; it takes {present:?}. This does not \
                 look like an OmniDeBERTa {label} export."
            )));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Config {
    pub pad_token_id: Option<usize>,
    pub eos_token_id: Option<usize>,
    pub bos_token_id: Option<usize>,

    // NOTE: the ids of the media placeholder tokens. Present on `omni_deberta`, absent on every
    // text-only model, which is why they are all optional: `media::MediaTokens` cross-checks
    // whichever of these are present against `tokenizer_config.json` + `tokenizer.json`, and only
    // a model with a media graph ever needs them to resolve.
    pub embed_token_id: Option<usize>,
    pub boi_token_id: Option<usize>,
    pub eoi_token_id: Option<usize>,
    pub image_token_id: Option<usize>,
    pub boa_token_id: Option<usize>,
    pub eoa_token_id: Option<usize>,
    pub audio_token_id: Option<usize>,

    // NOTE: the image geometry the processor resizes to. Used to verify that this checkpoint's
    // patch count really is the one the request path budgets against.
    pub image_size: Option<usize>,
    pub patch_size: Option<usize>,

    // NOTE: `bidirectional_pplx_qwen3` produces `pooler_output_int8` embeddings besides
    // `last_hidden_state` (+ pooling), which should be used until there's native support for a
    // quantization or precision parameter
    pub model_type: Option<String>,

    // NOTE: The fields below are only required when the ONNX model expects the `past_key_values`
    // as input i.e., whenever the ONNX model has been exported with optimized MHA/MQA nodes
    // NOTE: `n_embd`, `n_layer`, and `n_head` are read for some edge cases as e.g.
    // `nomic-ai/nomic-embed-text-v1`, and are not aliases since both names can be present
    pub hidden_size: Option<usize>,
    pub n_embd: Option<usize>,
    pub num_hidden_layers: Option<usize>,
    pub n_layer: Option<usize>,
    pub num_attention_heads: Option<usize>,
    pub n_head: Option<usize>,
    pub num_key_value_heads: Option<usize>,
    pub head_dim: Option<usize>,
}

impl Config {
    /// Number of layers, key/value heads, and head size of the `past_key_values` inputs
    fn past_key_values_shape(&self) -> Result<(usize, usize, usize), BackendError> {
        let required = |value: Option<usize>, names: &str| {
            value.ok_or_else(|| {
                BackendError::Start(format!(
                    "{names} is required in `config.json` to build the `past_key_values` inputs"
                ))
            })
        };
        let num_hidden_layers = required(
            self.num_hidden_layers.or(self.n_layer),
            "`num_hidden_layers` or `n_layer`",
        )?;
        let num_attention_heads = required(
            self.num_attention_heads.or(self.n_head),
            "`num_attention_heads` or `n_head`",
        )?;
        // NOTE: with GQA/MQA the key/value heads are shared, but they keep the size of the
        // attention heads
        let num_key_value_heads = self.num_key_value_heads.unwrap_or(num_attention_heads);
        let head_size = match self.head_dim {
            Some(head_dim) => head_dim,
            None => {
                required(
                    self.hidden_size.or(self.n_embd),
                    "`hidden_size` or `n_embd`",
                )? / num_attention_heads
            }
        };
        Ok((num_hidden_layers, num_key_value_heads, head_size))
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum PaddingSide {
    Left,
    #[default]
    Right,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TokenizerConfig {
    #[serde(default)]
    padding_side: PaddingSide,
}

struct ModelInputs {
    pub input_ids: ndarray::Array2<i64>,
    pub attention_mask: ndarray::Array2<i64>,
    pub token_type_ids: Option<ndarray::Array2<i64>>,
    pub position_ids: Option<ndarray::Array2<i64>>,
    pub input_lengths: ndarray::Array1<f32>,
    pub past_key_values: Option<Vec<(ndarray::Array4<f32>, ndarray::Array4<f32>)>>,
}

pub struct OrtBackend {
    session: Mutex<Session>,
    /// `onnx/vision_model.onnx`, when the model directory ships one.
    ///
    /// Discovered by probing, never by a flag: a repository either has a media graph next to its
    /// text graph or it does not, and a model without one must behave exactly as it did before
    /// this existed.
    vision_session: Option<Mutex<Session>>,
    /// `onnx/audio_model.onnx`, same discovery rule.
    audio_session: Option<Mutex<Session>>,
    /// Placeholder token ids, resolved from the model directory. `Some` iff at least one media
    /// session loaded.
    media_tokens: Option<MediaTokens>,
    config: Config,
    tokenizer_config: TokenizerConfig,

    token_type_ids: bool,
    // NOTE: required since the key can either be `token_type_ids` or `input_type`
    token_type_ids_key: String,
    position_ids: bool,
    past_key_values: Option<(usize, usize, usize)>,

    pool: Pool,
}

impl OrtBackend {
    pub fn new(
        model_path: &Path,
        dtype: String,
        model_type: ModelType,
    ) -> Result<Self, BackendError> {
        if dtype != "float32" {
            return Err(BackendError::Start(format!(
                "Dtype {dtype} is not supported for `ort`, only float32."
            )));
        };

        let pool = match model_type {
            ModelType::Classifier => Pool::Cls,
            ModelType::Embedding(pool) => match pool {
                Pool::Splade => {
                    return Err(BackendError::Start(format!(
                        "Pooling {pool} is not supported for `ort`, use `candle` instead."
                    )));
                }
                _ => pool,
            },
        };

        let onnx_path = {
            let default_path = model_path.join("model.onnx");
            match default_path.exists() {
                true => default_path,
                false => model_path.join("onnx/model.onnx"),
            }
        };

        let config: Config = {
            let content = std::fs::read_to_string(model_path.join("config.json"))
                .map_err(|e| BackendError::Start(format!("Failed to read `config.json`: {}", e)))?;
            serde_json::from_str(&content)
                .map_err(|e| BackendError::Start(format!("Failed to parse `config.json`: {}", e)))?
        };

        let tokenizer_config_path = model_path.join("tokenizer_config.json");
        let tokenizer_config: TokenizerConfig = if tokenizer_config_path.exists() {
            let content = std::fs::read_to_string(&tokenizer_config_path).map_err(|e| {
                BackendError::Start(format!("Failed to read `tokenizer_config.json`: {}", e))
            })?;
            serde_json::from_str(&content).map_err(|e| {
                BackendError::Start(format!("Failed to parse `tokenizer_config.json`: {}", e))
            })?
        } else {
            TokenizerConfig {
                padding_side: PaddingSide::default(),
            }
        };

        let session = commit_session(&onnx_path, "text")?;

        let mut token_type_ids = false;
        let mut token_type_ids_key = String::from("token_type_ids");
        let mut position_ids = false;
        let mut past_key_values = false;

        for input in session.inputs() {
            match input.name() {
                "token_type_ids" | "input_type" => {
                    token_type_ids = true;
                    token_type_ids_key = String::from("token_type_ids");
                }
                "position_ids" => {
                    position_ids = true;
                }
                name if name.starts_with("past_key_values.") => {
                    past_key_values = true;
                }
                // NOTE: no need to handle `inputs_ids` and `attention_mask` since those are always
                // required
                _ => {}
            }
        }

        let past_key_values = if past_key_values {
            Some(config.past_key_values_shape()?)
        } else {
            None
        };

        // `--pooling` is inert whenever the graph pools for us.
        //
        // The pooled-embedding path prefers the graph's own `sentence_embedding` output over
        // anything `self.pool` would compute, which is exactly right for an export that already
        // emits a mean-pooled, L2-normalized vector — but it also means a `--pooling` flag on such
        // a model changes nothing at all. Say so, rather than accepting a flag that does nothing.
        if session
            .outputs()
            .iter()
            .any(|output| output.name() == "sentence_embedding")
        {
            tracing::warn!(
                "This ONNX export provides a `sentence_embedding` output, which is used verbatim. \
                 `--pooling {pool}` has no effect on it, and none on media input either."
            );
        }

        // Media graphs, by probe rather than by flag.
        //
        // `onnx/vision_model.onnx` and `onnx/audio_model.onnx` are the layout the OmniDeBERTa
        // repositories use on the Hub. A model directory that has neither loads exactly as it did
        // before media existed: no extra session, no extra VRAM, `supports_media() == false`.
        let graph_dir = onnx_path.parent().unwrap_or(model_path);
        let vision_path = graph_dir.join("vision_model.onnx");
        let audio_path = graph_dir.join("audio_model.onnx");

        let vision_session = if vision_path.exists() {
            tracing::info!("Found a vision graph at {}", vision_path.display());
            let session = commit_session(&vision_path, "vision")?;
            require_inputs(&session, "vision", &["pixel_values"])?;
            Some(session)
        } else {
            None
        };

        let audio_session = if audio_path.exists() {
            tracing::info!("Found an audio graph at {}", audio_path.display());
            let session = commit_session(&audio_path, "audio")?;
            require_inputs(
                &session,
                "audio",
                &["input_features", "input_features_mask"],
            )?;
            Some(session)
        } else {
            None
        };

        // Resolve the placeholder token ids once, and only when they are actually needed: it
        // parses `tokenizer.json`, which is megabytes.
        let media_tokens = if vision_session.is_some() || audio_session.is_some() {
            // The request path charges an image `IMAGE_PATCH_TOKENS + MEDIA_WRAPPER_TOKENS`
            // tokens. That is exact for the shipped 256/16 geometry and wrong for any other, so a
            // checkpoint that disagrees refuses to serve media rather than splicing into a run of
            // the wrong length.
            if vision_session.is_some() {
                let image_size = config.image_size.unwrap_or(media::image::IMAGE_SIZE);
                let patch_size = config.patch_size.unwrap_or(media::image::PATCH_SIZE);
                let patches = (image_size / patch_size) * (image_size / patch_size);
                if patch_size == 0 || patches != IMAGE_PATCH_TOKENS {
                    return Err(BackendError::Start(format!(
                        "`config.json` declares image_size={image_size} / patch_size={patch_size}, \
                         i.e. {patches} patch tokens, but this build admits media requests at \
                         {IMAGE_PATCH_TOKENS}. Serving the vision graph would splice features into \
                         a placeholder run of the wrong length."
                    )));
                }
            }
            Some(MediaTokens::resolve(model_path, &config)?)
        } else {
            None
        };

        Ok(Self {
            session: Mutex::new(session),
            vision_session: vision_session.map(Mutex::new),
            audio_session: audio_session.map(Mutex::new),
            media_tokens,
            config,
            tokenizer_config,
            token_type_ids,
            token_type_ids_key,
            position_ids,
            past_key_values,
            pool,
        })
    }
}

impl OrtBackend {
    fn prepare_inputs(
        &self,
        batch: &Batch,
        padding_side: &PaddingSide,
    ) -> Result<(ModelInputs, bool), BackendError> {
        let batch_size = batch.len();
        let max_length = batch.max_length as usize;
        let elems = batch_size * max_length;

        let pad_token_id = self
            .config
            .pad_token_id
            .unwrap_or(self.config.eos_token_id.unwrap_or(0)) as i64;

        let (input_ids, attention_mask, token_type_ids, position_ids, input_lengths, masking) =
            if batch_size > 1 {
                let mut input_ids = Vec::with_capacity(elems);
                let mut attention_mask = Vec::with_capacity(elems);
                let mut token_type_ids = Vec::with_capacity(elems);
                let mut position_ids = Vec::with_capacity(elems);
                let mut input_lengths = Vec::with_capacity(batch_size);

                // Whether at least one of the request in the batch is padded
                let mut masking = false;

                match padding_side {
                    PaddingSide::Right => {
                        for i in 0..batch_size {
                            let start = batch.cumulative_seq_lengths[i] as usize;
                            let end = batch.cumulative_seq_lengths[i + 1] as usize;
                            let seq_length = (end - start) as u32;
                            input_lengths.push(seq_length as f32);

                            for (pos, j) in (start..end).enumerate() {
                                input_ids.push(batch.input_ids[j] as i64);
                                attention_mask.push(1_i64);
                                token_type_ids.push(batch.token_type_ids[j] as i64);
                                position_ids.push(pos as i64);
                            }

                            let padding = batch.max_length - seq_length;
                            if padding > 0 {
                                // NOTE: Set `masking=true` to use attention mask as not all the
                                // sequences in the batch have the same length
                                masking = true;
                                for pad_pos in 0..padding {
                                    input_ids.push(pad_token_id);
                                    attention_mask.push(0_i64);
                                    token_type_ids.push(0);
                                    position_ids.push((seq_length + pad_pos) as i64);
                                }
                            }
                        }

                        (
                            input_ids,
                            attention_mask,
                            token_type_ids,
                            position_ids,
                            input_lengths,
                            masking,
                        )
                    }
                    PaddingSide::Left => {
                        for i in 0..batch_size {
                            let start = batch.cumulative_seq_lengths[i] as usize;
                            let end = batch.cumulative_seq_lengths[i + 1] as usize;
                            let seq_length = (end - start) as u32;
                            input_lengths.push(seq_length as f32);

                            let padding = batch.max_length - seq_length;
                            if padding > 0 {
                                // NOTE: Set `masking=true` to use attention mask as not all the
                                // sequences in the batch have the same length
                                masking = true;
                                for _ in 0..padding {
                                    input_ids.push(pad_token_id);
                                    attention_mask.push(0_i64);
                                    token_type_ids.push(0);
                                    position_ids.push(0);
                                }
                            }

                            for (pos, j) in (start..end).enumerate() {
                                input_ids.push(batch.input_ids[j] as i64);
                                attention_mask.push(1_i64);
                                token_type_ids.push(batch.token_type_ids[j] as i64);
                                position_ids.push((padding + pos as u32) as i64);
                            }
                        }

                        (
                            input_ids,
                            attention_mask,
                            token_type_ids,
                            position_ids,
                            input_lengths,
                            masking,
                        )
                    }
                }
            } else {
                let attention_mask = vec![1_i64; elems];
                let position_ids: Vec<i64> = (0..max_length as i64).collect();

                (
                    batch.input_ids.iter().map(|v| *v as i64).collect(),
                    attention_mask,
                    batch.token_type_ids.iter().map(|v| *v as i64).collect(),
                    position_ids,
                    vec![batch.max_length as f32],
                    // NOTE: no need to mask the inputs when the batch only contains one element
                    false,
                )
            };

        let input_ids = ndarray::Array2::from_shape_vec((batch_size, max_length), input_ids).e()?;
        let attention_mask =
            ndarray::Array2::from_shape_vec((batch_size, max_length), attention_mask).e()?;

        let token_type_ids = if self.token_type_ids {
            Some(ndarray::Array2::from_shape_vec((batch_size, max_length), token_type_ids).e()?)
        } else {
            None
        };

        let position_ids = if self.position_ids {
            Some(ndarray::Array2::from_shape_vec((batch_size, max_length), position_ids).e()?)
        } else {
            None
        };

        let input_lengths = ndarray::Array1::from_vec(input_lengths);

        let past_key_values =
            self.past_key_values
                .map(|(num_hidden_layers, num_key_value_heads, head_size)| {
                    let mut arrays = Vec::with_capacity(num_hidden_layers);

                    for _ in 0..num_hidden_layers {
                        let shape = (batch_size, num_key_value_heads, 0, head_size);
                        let key_array = ndarray::Array4::<f32>::zeros(shape);
                        let value_array = ndarray::Array4::<f32>::zeros(shape);
                        arrays.push((key_array, value_array));
                    }

                    arrays
                });

        Ok((
            ModelInputs {
                input_ids,
                attention_mask,
                token_type_ids,
                position_ids,
                input_lengths,
                past_key_values,
            },
            masking,
        ))
    }

    fn prepare_ort_inputs(
        &self,
        input_ids: ndarray::Array2<i64>,
        attention_mask: ndarray::Array2<i64>,
        token_type_ids: Option<ndarray::Array2<i64>>,
        position_ids: Option<ndarray::Array2<i64>>,
        past_key_values: Option<Vec<(ndarray::Array4<f32>, ndarray::Array4<f32>)>>,
    ) -> Result<Vec<(Cow<'_, str>, SessionInputValue<'_>)>, BackendError> {
        let mut inputs = ort::inputs![
            "input_ids" => ort::value::Tensor::from_array(input_ids).e()?,
            "attention_mask" => ort::value::Tensor::from_array(attention_mask).e()?,
        ];

        if let Some(token_type_ids) = token_type_ids {
            let token_type_ids = ort::value::Tensor::from_array(token_type_ids).e()?;
            inputs.push((
                self.token_type_ids_key.clone().into(),
                token_type_ids.into(),
            ));
        }

        if let Some(position_ids) = position_ids {
            let position_ids = ort::value::Tensor::from_array(position_ids).e()?;
            inputs.push(("position_ids".into(), position_ids.into()));
        }

        if let Some(past_key_values) = past_key_values {
            for (layer_idx, (key, value)) in past_key_values.into_iter().enumerate() {
                let key = ort::value::Tensor::from_array(key).e()?;
                let value = ort::value::Tensor::from_array(value).e()?;

                inputs.push((
                    format!("past_key_values.{}.key", layer_idx).into(),
                    key.into(),
                ));
                inputs.push((
                    format!("past_key_values.{}.value", layer_idx).into(),
                    value.into(),
                ));
            }
        }

        Ok(inputs)
    }
}

impl Backend for OrtBackend {
    fn max_batch_size(&self) -> Option<usize> {
        Some(8)
    }

    fn health(&self) -> Result<(), BackendError> {
        Ok(())
    }

    fn is_padded(&self) -> bool {
        true
    }

    fn supports_token_embeddings(&self) -> bool {
        self.session
            .lock()
            .unwrap()
            .outputs()
            .iter()
            .any(|output| TOKEN_EMBEDDING_OUTPUTS.contains(&output.name()))
    }

    /// True once at least one media graph loaded.
    ///
    /// Queried exactly once at start-up and cached by the `text-embeddings-backend` wrapper, so
    /// the router can refuse a media request without a round trip to the backend thread.
    fn supports_media(&self) -> bool {
        self.vision_session.is_some() || self.audio_session.is_some()
    }

    fn embed_media(&self, batch: MediaBatch) -> Result<Embeddings, BackendError> {
        if batch.is_empty() {
            return Err(BackendError::Inference(
                "`embed_media` was given an empty batch".to_string(),
            ));
        }
        if batch.len() > MAX_MEDIA_ITEMS_PER_REQUEST {
            // Open question, settled conservatively: `pixel_values` is `[images, 3, H, W]` while
            // `input_ids` is `[batch, length]`. The two axes agree only at one media item per
            // sequence. Batching several *sequences*, each with its own single image, would also
            // need right-padding of the placeholder runs, and audio would additionally need
            // `input_features` padded to a common frame count with `input_features_mask` carrying
            // the difference. Neither is exercised by any fixture, so rather than ship an
            // unverified splice this refuses and says why.
            return Err(BackendError::Inference(format!(
                "this build embeds {MAX_MEDIA_ITEMS_PER_REQUEST} media item per request, got {}",
                batch.len()
            )));
        }

        let tokens = self
            .media_tokens
            .as_ref()
            .ok_or_else(|| unsupported_media("this model directory"))?;
        let item = &batch.items[0];

        let embedding = match item.kind {
            MediaKind::Image => {
                let session = self.vision_session.as_ref().ok_or_else(|| {
                    BackendError::Unsupported(
                        "this model directory has no `vision_model.onnx`, so image input cannot be \
                         embedded"
                            .to_string(),
                    )
                })?;
                let inputs = media::prepare_image(item, tokens)?;
                let length = inputs.input_ids.len();

                let input_ids =
                    ndarray::Array2::from_shape_vec((1, length), inputs.input_ids).e()?;
                let attention_mask =
                    ndarray::Array2::from_shape_vec((1, length), inputs.attention_mask).e()?;
                let pixel_values = ndarray::Array4::from_shape_vec(
                    (1, 3, media::image::IMAGE_SIZE, media::image::IMAGE_SIZE),
                    inputs.pixel_values,
                )
                .e()?;

                let ort_inputs = ort::inputs![
                    "input_ids" => ort::value::Tensor::from_array(input_ids).e()?,
                    "attention_mask" => ort::value::Tensor::from_array(attention_mask).e()?,
                    "pixel_values" => ort::value::Tensor::from_array(pixel_values).e()?,
                ];

                let mut session = session.lock().unwrap();
                let outputs = session.run(ort_inputs).e()?;
                sentence_embedding(&outputs)?
            }
            MediaKind::Audio { .. } => {
                let session = self.audio_session.as_ref().ok_or_else(|| {
                    BackendError::Unsupported(
                        "this model directory has no `audio_model.onnx`, so audio input cannot be \
                         embedded"
                            .to_string(),
                    )
                })?;
                let inputs = media::prepare_audio(item, tokens)?;
                let length = inputs.input_ids.len();
                let n_frames = inputs.n_frames;

                let input_ids =
                    ndarray::Array2::from_shape_vec((1, length), inputs.input_ids).e()?;
                let attention_mask =
                    ndarray::Array2::from_shape_vec((1, length), inputs.attention_mask).e()?;
                let features = ndarray::Array3::from_shape_vec(
                    (1, n_frames, media::audio::FEATURE_SIZE),
                    inputs.features,
                )
                .e()?;
                let features_mask =
                    ndarray::Array2::from_shape_vec((1, n_frames), inputs.features_mask).e()?;

                let ort_inputs = ort::inputs![
                    "input_ids" => ort::value::Tensor::from_array(input_ids).e()?,
                    "attention_mask" => ort::value::Tensor::from_array(attention_mask).e()?,
                    "input_features" => ort::value::Tensor::from_array(features).e()?,
                    "input_features_mask" => ort::value::Tensor::from_array(features_mask).e()?,
                ];

                let mut session = session.lock().unwrap();
                let outputs = session.run(ort_inputs).e()?;
                sentence_embedding(&outputs)?
            }
        };

        let mut embeddings = HashMap::with_capacity_and_hasher(1, BuildNoHashHasher::default());
        embeddings.insert(0, Embedding::Pooled(embedding));
        Ok(embeddings)
    }

    fn embed(&self, batch: Batch) -> Result<Embeddings, BackendError> {
        let batch_size = batch.len();
        let max_length = batch.max_length as usize;

        let (model_inputs, masking) =
            self.prepare_inputs(&batch, &self.tokenizer_config.padding_side)?;

        let inputs = self.prepare_ort_inputs(
            model_inputs.input_ids,
            model_inputs.attention_mask.clone(),
            model_inputs.token_type_ids,
            model_inputs.position_ids,
            model_inputs.past_key_values,
        )?;

        // Run model
        let mut session = self.session.lock().unwrap();
        let outputs = session.run(inputs).e()?;

        let mut embeddings =
            HashMap::with_capacity_and_hasher(batch_size, BuildNoHashHasher::default());

        let has_pooling_requests = !batch.pooled_indices.is_empty();
        let has_raw_requests = !batch.raw_indices.is_empty();
        let token_embeddings = || {
            TOKEN_EMBEDDING_OUTPUTS
                .iter()
                .find_map(|name| outputs.get(name))
                .ok_or_else(|| {
                    BackendError::Inference(
                        "The ONNX model does not provide token embeddings (last_hidden_state or token_embeddings)"
                            .to_string(),
                    )
                })?
                .try_extract_array::<f32>()
                .e()
        };

        if has_raw_requests {
            let values = token_embeddings()?;
            if !matches!(values.shape(), [b, s, _] if *b == batch_size && *s >= max_length) {
                return Err(BackendError::Inference(format!(
                    "Unexpected ONNX token embedding shape: {:?}",
                    values.shape()
                )));
            }
            for &index in &batch.raw_indices {
                let i = index as usize;
                let length = (batch.cumulative_seq_lengths[i + 1] - batch.cumulative_seq_lengths[i])
                    as usize;
                let start = match self.tokenizer_config.padding_side {
                    PaddingSide::Left => max_length - length,
                    PaddingSide::Right => 0,
                };
                let rows = values.slice(s![i, start..start + length, ..]);
                let tokens = rows.rows().into_iter().map(|row| row.to_vec()).collect();
                embeddings.insert(i, Embedding::All(tokens));
            }
        }

        let int8_model = self.config.model_type.as_deref() == Some("bidirectional_pplx_qwen3");
        let int8_pooled = outputs.get("pooler_output_int8").filter(|_| int8_model);
        let sentence_pooled = outputs.get("sentence_embedding");
        if int8_model && int8_pooled.is_none() && sentence_pooled.is_none() {
            tracing::warn!("`model_type` in `config.json` is set to `bidirectional_pplx_qwen3` but the output key `pooler_output_int8` is missing from the ONNX export, which might lead to degraded performance given that tanh should be applied to the pooled embeddings and then scaled to INT8.");
        }

        if has_pooling_requests {
            if let Some(output) = int8_pooled {
                // Preserve the quantized model output, converted to the response type.
                insert_pooled_embeddings(
                    output.try_extract_array::<i8>().e()?,
                    &batch,
                    &mut embeddings,
                )?;
            } else if let Some(output) = sentence_pooled {
                insert_pooled_embeddings(
                    output.try_extract_array::<f32>().e()?,
                    &batch,
                    &mut embeddings,
                )?;
            } else {
                let mut outputs = token_embeddings()?.to_owned();

                // Only use pooled_indices if at least one member of the batch ask for raw embeddings
                let indices = if has_raw_requests {
                    let indices: Vec<usize> =
                        batch.pooled_indices.iter().map(|v| *v as usize).collect();

                    // Select values in the batch
                    outputs = outputs.select(Axis(0), &indices);
                    Some(indices)
                } else {
                    None
                };

                let input_lengths = match &indices {
                    Some(indices) => model_inputs.input_lengths.select(Axis(0), indices),
                    None => model_inputs.input_lengths,
                };
                let pooled_embeddings = match self.pool {
                    Pool::Cls => match self.tokenizer_config.padding_side {
                        PaddingSide::Left => {
                            if masking {
                                let mut cls_embeddings = Vec::new();
                                for (batch_idx, &seq_length) in input_lengths.iter().enumerate() {
                                    let padding = max_length as f32 - seq_length;
                                    let cls_pos = padding as usize;
                                    cls_embeddings
                                        .push(outputs.slice(s![batch_idx, cls_pos, ..]).to_owned());
                                }
                                ndarray::stack(
                                    Axis(0),
                                    &cls_embeddings.iter().map(|x| x.view()).collect::<Vec<_>>(),
                                )
                                .unwrap()
                                .into_dyn()
                            } else {
                                outputs.slice(s![.., 0, ..]).into_owned().into_dyn()
                            }
                        }
                        PaddingSide::Right => outputs.slice(s![.., 0, ..]).into_owned().into_dyn(),
                    },
                    Pool::LastToken => match self.tokenizer_config.padding_side {
                        // NOTE: when using left-padding, the last-token is always in the last position
                        // as the padding tokens are on the left (note that given that the last token
                        // in the sequence is the EOS token we need to use the last - 1.
                        PaddingSide::Left => {
                            let axis_len = outputs.len_of(Axis(1));
                            outputs
                                .slice(s![.., axis_len - 1, ..])
                                .into_owned()
                                .into_dyn()
                        }
                        PaddingSide::Right => {
                            if masking {
                                let mut last_token_embeddings = Vec::new();
                                for (batch_idx, &seq_length) in input_lengths.iter().enumerate() {
                                    let last_pos = seq_length as usize - 1;
                                    last_token_embeddings.push(
                                        outputs.slice(s![batch_idx, last_pos, ..]).to_owned(),
                                    );
                                }
                                ndarray::stack(
                                    Axis(0),
                                    &last_token_embeddings
                                        .iter()
                                        .map(|x| x.view())
                                        .collect::<Vec<_>>(),
                                )
                                .unwrap()
                                .into_dyn()
                            } else {
                                let axis_len = outputs.len_of(Axis(1));
                                outputs
                                    .slice(s![.., axis_len - 1, ..])
                                    .into_owned()
                                    .into_dyn()
                            }
                        }
                    },
                    Pool::Mean => {
                        if masking {
                            let mut attention_mask = model_inputs.attention_mask;

                            if let Some(indices) = indices {
                                // Select values in the batch
                                attention_mask = attention_mask.select(Axis(0), &indices);
                            };

                            match self.tokenizer_config.padding_side {
                                PaddingSide::Left => {
                                    let mut mean_embeddings = Vec::new();
                                    for (batch_idx, &seq_length) in input_lengths.iter().enumerate()
                                    {
                                        let padding = max_length as f32 - seq_length;
                                        let start_pos = padding as usize;
                                        let valid_embeddings =
                                            outputs.slice(s![batch_idx, start_pos.., ..]);
                                        mean_embeddings
                                            .push(valid_embeddings.mean_axis(Axis(0)).unwrap());
                                    }
                                    ndarray::stack(
                                        Axis(0),
                                        &mean_embeddings
                                            .iter()
                                            .map(|x| x.view())
                                            .collect::<Vec<_>>(),
                                    )
                                    .unwrap()
                                    .into_dyn()
                                }
                                PaddingSide::Right => {
                                    let attention_mask =
                                        attention_mask.mapv(|x| x as f32).insert_axis(Axis(2));
                                    outputs = outputs.mul(attention_mask);
                                    outputs
                                        .sum_axis(Axis(1))
                                        .div(input_lengths.insert_axis(Axis(1)))
                                }
                            }
                        } else {
                            outputs.mean_axis(Axis(1)).unwrap()
                        }
                    }
                    Pool::Splade => unreachable!(),
                };

                for (i, e) in batch
                    .pooled_indices
                    .into_iter()
                    .zip(pooled_embeddings.rows())
                {
                    embeddings.insert(i as usize, Embedding::Pooled(e.to_vec()));
                }
            }
        }

        Ok(embeddings)
    }

    fn predict(&self, batch: Batch) -> Result<Predictions, BackendError> {
        let batch_size = batch.len();

        let (model_inputs, _) = self.prepare_inputs(&batch, &self.tokenizer_config.padding_side)?;

        let inputs = self.prepare_ort_inputs(
            model_inputs.input_ids,
            model_inputs.attention_mask.clone(),
            model_inputs.token_type_ids,
            model_inputs.position_ids,
            model_inputs.past_key_values,
        )?;

        // Run model
        let mut session = self.session.lock().unwrap();
        let outputs = session.run(inputs).e()?;

        // Get last_hidden_state ndarray
        let outputs = outputs["logits"].try_extract_array::<f32>().e()?.to_owned();

        let mut predictions =
            HashMap::with_capacity_and_hasher(batch_size, BuildNoHashHasher::default());
        for (i, r) in outputs.rows().into_iter().enumerate() {
            predictions.insert(i, r.to_vec());
        }

        Ok(predictions)
    }
}

/// Pull the single pooled vector out of a media graph's outputs.
///
/// Both media graphs emit `sentence_embedding` directly — already mean-pooled and L2-normalized
/// inside the graph, norm exactly 1.0 — which is why the media path needs none of the pooling
/// machinery the text path carries. `token_embeddings` is also exported, but a media request has
/// no use for per-placeholder-token vectors, so it is ignored.
fn sentence_embedding(outputs: &ort::session::SessionOutputs) -> Result<Vec<f32>, BackendError> {
    let values = outputs
        .get("sentence_embedding")
        .ok_or_else(|| {
            BackendError::Inference(
                "the media graph did not return a `sentence_embedding` output".to_string(),
            )
        })?
        .try_extract_array::<f32>()
        .e()?;

    let mut rows = values.rows().into_iter();
    let row = match (rows.next(), rows.next()) {
        (Some(row), None) => row,
        _ => {
            return Err(BackendError::Inference(format!(
                "unexpected media sentence embedding shape: {:?}",
                values.shape()
            )))
        }
    };
    Ok(row.to_vec())
}

fn insert_pooled_embeddings<T: Copy + Into<f32>>(
    values: ndarray::ArrayViewD<'_, T>,
    batch: &Batch,
    embeddings: &mut Embeddings,
) -> Result<(), BackendError> {
    // The last axis holds each vector, including exports with singleton dimensions.
    let rows = values.rows().into_iter();
    if rows.len() != batch.len() {
        return Err(BackendError::Inference(format!(
            "Unexpected ONNX sentence embedding shape: {:?}",
            values.shape()
        )));
    }
    for (i, values) in rows.enumerate() {
        if batch.pooled_indices.contains(&(i as u32)) {
            let row = values.iter().copied().map(Into::into).collect();
            embeddings.insert(i, Embedding::Pooled(row));
        }
    }
    Ok(())
}

pub trait WrapErr<O> {
    fn s(self) -> Result<O, BackendError>;
    fn e(self) -> Result<O, BackendError>;
}

impl<O, R> WrapErr<O> for Result<O, ort::Error<R>> {
    fn s(self) -> Result<O, BackendError> {
        self.map_err(|e| BackendError::Start(e.to_string()))
    }
    fn e(self) -> Result<O, BackendError> {
        self.map_err(|e| BackendError::Inference(e.to_string()))
    }
}

impl<O> WrapErr<O> for Result<O, ndarray::ShapeError> {
    fn s(self) -> Result<O, BackendError> {
        self.map_err(|e| BackendError::Start(e.to_string()))
    }
    fn e(self) -> Result<O, BackendError> {
        self.map_err(|e| BackendError::Inference(e.to_string()))
    }
}
