use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::{Div, Mul};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use ndarray::{s, Axis};
use nohash_hasher::BuildNoHashHasher;
use ort::environment::Environment;
use ort::logging::LogLevel;
use ort::session::{builder::GraphOptimizationLevel, Session, SessionInputValue};
use serde::Deserialize;

use ort::value::ValueType;
use text_embeddings_backend_core::{
    unsupported_media, Backend, BackendError, Batch, Embedding, Embeddings, MediaBatch,
    MediaGeometry, MediaKind, ModelType, Pool, Predictions, IMAGE_PATCH_TOKENS,
    MAX_MEDIA_ITEMS_PER_REQUEST,
};

pub mod media;
use crate::media::{gemma2_image, MediaTokens};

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

        // The CUDA EP's own options are left at their defaults deliberately. Every one that could
        // plausibly apply here was measured on both models and none moved the median outside the
        // run-to-run spread; see the commit that added this note for the numbers. Briefly:
        // `prefer_nhwc` and `cudnn_conv_algo_search` only touch `Conv` nodes, and the two image
        // graphs contain none at all (the ViT patch embedding is a `MatMul` on pre-extracted
        // patches); `use_tf32` left the embeddings bit-identical, i.e. it never engaged; and
        // `enable_cuda_graph` needs `IoBinding` with stable input *addresses*, which a server that
        // decodes a different payload per request cannot provide.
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

    // `ORT_PROFILE=<dir>` writes one ONNX Runtime profile JSON per graph into `<dir>`, named
    // after the graph. Off unless asked for: it instruments every node and roughly quadruples
    // the per-request time, so it is a diagnostic, never a serving configuration.
    if let Ok(dir) = std::env::var("ORT_PROFILE") {
        builder = builder.with_profiling(format!("{dir}/{label}")).s()?;
        tracing::warn!(
            "`ORT_PROFILE` is set: the {label} graph will write a node-level profile to {dir} and \
             run considerably slower than it otherwise would."
        );
    }

    builder.commit_from_file(onnx_path).s()
}

/// Which precision variant of a graph to load.
///
/// ONNX Runtime takes the precision from the **file**, not from a session option: a repository
/// ships `vision_model.onnx` and `vision_model_fp16.onnx` side by side and the dtype flag picks
/// between them. Both of the repositories this backend serves export their fp16 variants with
/// `float32` graph *inputs and outputs* — the cast to half happens inside the graph — so nothing
/// about feeding or reading a session changes with this. Only the file does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Precision {
    Float32,
    Float16,
}

impl Precision {
    /// The filename suffix this precision's export carries, before `.onnx`.
    fn suffix(self) -> &'static str {
        match self {
            Precision::Float32 => "",
            Precision::Float16 => "_fp16",
        }
    }
}

/// Resolve the file for one graph, preferring this precision's variant.
///
/// `None` means the directory ships neither variant, which is how media discovery concludes a
/// modality simply is not exported. A requested fp16 variant that is missing while the fp32 one
/// is there falls back with a warning rather than refusing to start: a repository is allowed to
/// quantize some components and not others, and half of a model served at the wrong precision is
/// still better diagnosed from a log line than from a failed start-up.
fn resolve_graph(dir: &Path, stem: &str, precision: Precision, label: &str) -> Option<PathBuf> {
    let preferred = dir.join(format!("{stem}{}.onnx", precision.suffix()));
    if preferred.exists() {
        return Some(preferred);
    }
    let fallback = dir.join(format!("{stem}.onnx"));
    if precision != Precision::Float32 && fallback.exists() {
        tracing::warn!(
            "no {} next to the {label} graph; falling back to the float32 export at {}",
            preferred.display(),
            fallback.display()
        );
        return Some(fallback);
    }
    None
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
                 look like the {label} export this backend knows how to feed."
            )));
        }
    }
    Ok(())
}

/// The nested `text_config` EmbeddingGemma 2 puts its token ids under.
///
/// OmniDeBERTa is flat, so each of these is also read from the top level and the two are merged by
/// the `resolved_*` accessors below.
/// A rank-2 `*_features` input the text graph declares, i.e. a modality whose encoded features
/// are handed to it as a graph input rather than computed inside it.
///
/// Discovered from the graph, never from a list of names: a rank-2 `f32` input called
/// `<something>_features` is exactly the chained hand-off, and the rank is what separates it from
/// a raw front-end input like `input_features`, which is rank 3 `[clips, frames, mel_bins]`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct FeatureInput {
    /// The graph's own name for it, used verbatim when feeding.
    name: String,
    /// The feature width, from the declared shape's last dimension. 512 for EmbeddingGemma 2.
    dim: usize,
}

/// Collect the text graph's rank-2 `*_features` inputs.
///
/// An empty result means the text graph computes its own media features (or has none), which is
/// the self-contained layout. A non-empty result means the export is **chained**: the text graph
/// cannot run at all — not even for a plain text request — without a tensor for each of these,
/// which is why they are discovered here rather than inside the media path.
fn feature_inputs(session: &Session, label: &str) -> Result<Vec<FeatureInput>, BackendError> {
    let mut found = Vec::new();
    for input in session.inputs() {
        let name = input.name();
        if !name.ends_with("_features") {
            continue;
        }
        let ValueType::Tensor { ty, shape, .. } = input.dtype() else {
            continue;
        };
        if shape.len() != 2 || *ty != ort::value::TensorElementType::Float32 {
            continue;
        }
        let dim = *shape.last().expect("a rank-2 shape has a last dimension");
        if dim <= 0 {
            return Err(BackendError::Start(format!(
                "the {label} graph declares `{name}` with a dynamic feature width ({dim}). This \
                 backend has to build a zero-length tensor of the right width for every modality \
                 the graph does not receive, and cannot do that without a static width."
            )));
        }
        found.push(FeatureInput {
            name: name.to_string(),
            dim: dim as usize,
        });
    }
    found.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(found)
}

/// The single output name a chained encoder produces.
fn sole_output_name(session: &Session, label: &str) -> Result<String, BackendError> {
    let outputs: Vec<&str> = session.outputs().iter().map(|o| o.name()).collect();
    match outputs.as_slice() {
        [only] => Ok((*only).to_string()),
        _ => Err(BackendError::Start(format!(
            "the {label} encoder returns {outputs:?}; a chained encoder must return exactly one \
             tensor, which is then fed to the text graph as an input of the same name."
        ))),
    }
}

/// Fail start-up unless the text graph actually takes the tensor this encoder produces.
///
/// This is the check that makes the chained hand-off graph-derived rather than name-derived: the
/// encoder's declared output has to be one of the text graph's declared feature inputs, or the two
/// files do not compose and nothing good can come of running them in sequence.
fn require_feature_sink(
    feature_inputs: &[FeatureInput],
    output: &str,
    label: &str,
) -> Result<(), BackendError> {
    if feature_inputs.iter().any(|f| f.name == output) {
        return Ok(());
    }
    let names: Vec<&str> = feature_inputs.iter().map(|f| f.name.as_str()).collect();
    Err(BackendError::Start(format!(
        "the {label} encoder produces `{output}`, which the text graph does not take; it takes \
         {names:?}. These two exports do not compose."
    )))
}

/// A zero-row feature tensor, `[0, dim]`.
///
/// **This is load-bearing, not a formality.** `model.onnx` requires a tensor for *every* modality
/// it declares, including the ones a given request does not use, and including on the plain-text
/// path. Omitting one is a hard run failure; giving one the wrong width is worse, because the
/// graph's gather over the placeholder positions can still succeed and return a confident,
/// entirely wrong 768-d vector. The width therefore comes from the graph's own declared shape
/// (see [`feature_inputs`]) rather than from a constant here.
fn empty_features(dim: usize) -> ndarray::Array2<f32> {
    ndarray::Array2::<f32>::zeros((0, dim))
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq, Eq)]
pub struct TextConfig {
    pub pad_token_id: Option<usize>,
    pub eos_token_id: Option<usize>,
    pub bos_token_id: Option<usize>,
}

/// The nested `vision_config` EmbeddingGemma 2 puts its patch geometry under.
#[derive(Debug, Clone, Default, Deserialize, PartialEq, Eq)]
pub struct VisionConfig {
    pub patch_size: Option<usize>,
    pub pooling_kernel_size: Option<usize>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Config {
    pub pad_token_id: Option<usize>,
    pub eos_token_id: Option<usize>,
    pub bos_token_id: Option<usize>,

    // NOTE: EmbeddingGemma 2 nests the three ids above under `text_config` and its patch geometry
    // under `vision_config`. Both are absent on a flat config, and the `resolved_*` accessors
    // prefer the top level so nothing about the existing models changes.
    pub text_config: Option<TextConfig>,
    pub vision_config: Option<VisionConfig>,

    // NOTE: the ids of the media placeholder tokens. Present on `omni_deberta` and
    // `embedding_gemma2`, absent on every text-only model, which is why they are all optional:
    // `media::MediaTokens` cross-checks whichever of these are present against
    // `tokenizer_config.json` + `tokenizer.json`, and only a model with a media graph ever needs
    // them to resolve. Which *subset* is required depends on the layout — EmbeddingGemma 2 has no
    // `embed_token` at all.
    pub embed_token_id: Option<usize>,
    pub boi_token_id: Option<usize>,
    pub eoi_token_id: Option<usize>,
    pub image_token_id: Option<usize>,
    pub boa_token_id: Option<usize>,
    pub eoa_token_id: Option<usize>,
    // NOTE: `google/embeddinggemma-2` spells the end-of-audio id `eoa_token_index`, not
    // `eoa_token_id`. Read both rather than renaming either, since OmniDeBERTa uses the `_id`
    // spelling and a checkpoint could carry either.
    pub eoa_token_index: Option<usize>,
    pub audio_token_id: Option<usize>,

    // NOTE: the image geometry OmniDeBERTa's processor resizes to. Used to verify that this
    // checkpoint's patch count really is the one the request path budgets against.
    pub image_size: Option<usize>,
    pub patch_size: Option<usize>,

    // NOTE: EmbeddingGemma 2's soft-token cap. The pixel budget its aspect-ratio-preserving
    // resize targets is derived from this, so it is what fixes the whole image token count.
    pub vision_soft_tokens_per_image: Option<usize>,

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
    /// `pad_token_id`, top level first then `text_config`.
    pub fn resolved_pad_token_id(&self) -> Option<usize> {
        self.pad_token_id
            .or_else(|| self.text_config.as_ref().and_then(|c| c.pad_token_id))
    }

    /// `bos_token_id`, top level first then `text_config`.
    pub fn resolved_bos_token_id(&self) -> Option<usize> {
        self.bos_token_id
            .or_else(|| self.text_config.as_ref().and_then(|c| c.bos_token_id))
    }

    /// `eos_token_id`, top level first then `text_config`.
    pub fn resolved_eos_token_id(&self) -> Option<usize> {
        self.eos_token_id
            .or_else(|| self.text_config.as_ref().and_then(|c| c.eos_token_id))
    }

    /// The end-of-audio id under either spelling.
    pub fn resolved_eoa_token_id(&self) -> Option<usize> {
        self.eoa_token_id.or(self.eoa_token_index)
    }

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

/// How a model directory's media graphs relate to its text graph.
///
/// Which one a directory is, is read off the **text graph's declared inputs** rather than off
/// filenames or `config.json`'s `model_type`. See `OrtBackend::new` for why.
enum MediaGraphs {
    /// OmniDeBERTa. Each media graph is self-contained: it takes `input_ids` / `attention_mask` /
    /// the raw media tensor and returns `sentence_embedding` by itself. The text session is not
    /// involved.
    SelfContained {
        /// `onnx/vision_model.onnx`, when the directory ships one.
        vision: Option<Mutex<Session>>,
        /// `onnx/audio_model.onnx`, same discovery rule.
        audio: Option<Mutex<Session>>,
    },
    /// EmbeddingGemma 2. Each media graph is an *encoder* whose output is an input to the text
    /// graph, so a media request is two sequential `Session::run` calls:
    ///
    /// ```text
    /// vision_encoder(pixel_values, pixel_position_ids) -> image_features [n_soft_tokens, 512]
    /// model(input_ids, attention_mask, image_features, video_features, audio_features)
    ///                                                -> sentence_embedding [1, 768]
    /// ```
    ///
    /// The hand-off lives entirely here: nothing about the second session reaches the router,
    /// which still sees one `embed_media` call returning one vector.
    Chained {
        /// `onnx/vision_encoder.onnx`, when the directory ships one, paired with the text graph
        /// input its output feeds.
        vision: Option<(Mutex<Session>, String)>,
        /// `onnx/audio_encoder.onnx`, same.
        audio: Option<(Mutex<Session>, String)>,
        /// The image processor settings, taken from the same geometry the request path budgets
        /// with so the two cannot drift.
        image_config: gemma2_image::ImageConfig,
    },
}

impl MediaGraphs {
    fn has_any(&self) -> bool {
        match self {
            MediaGraphs::SelfContained { vision, audio } => vision.is_some() || audio.is_some(),
            MediaGraphs::Chained { vision, audio, .. } => vision.is_some() || audio.is_some(),
        }
    }
}

pub struct OrtBackend {
    session: Mutex<Session>,
    /// The media graphs found next to the text graph, if any.
    ///
    /// Discovered by probing, never by a flag: a repository either has media graphs next to its
    /// text graph or it does not, and a model without them must behave exactly as it did before
    /// this existed.
    media_graphs: Option<MediaGraphs>,
    /// Placeholder token ids, resolved from the model directory. `Some` iff at least one media
    /// session loaded.
    media_tokens: Option<MediaTokens>,
    /// How this model's processor turns a declared payload into placeholder tokens. `Some` iff at
    /// least one media session loaded; published to the request path so it budgets against the
    /// right rule.
    media_geometry: Option<MediaGeometry>,
    /// The text graph's rank-2 `*_features` inputs, in name order.
    ///
    /// Fed on **every** call, text included: a chained export's text graph cannot run without
    /// them. The media path overrides exactly one of them with real features and leaves the rest
    /// zero-length.
    feature_inputs: Vec<FeatureInput>,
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
        let precision = match dtype.as_str() {
            "float32" => Precision::Float32,
            "float16" => Precision::Float16,
            other => {
                return Err(BackendError::Start(format!(
                    "Dtype {other} is not supported for `ort`, only float32 and float16."
                )));
            }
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

        // The text graph sits either at the model root or under `onnx/`. Each location is asked
        // for this precision's variant first; the fp32 name is the fallback within each, so a
        // directory that ships `onnx/model_fp16.onnx` is not beaten by a root `model.onnx`.
        let onnx_path = resolve_graph(model_path, "model", precision, "text")
            .or_else(|| resolve_graph(&model_path.join("onnx"), "model", precision, "text"))
            // Keep the pre-existing "not found" behaviour: `commit_from_file` reports the missing
            // path, which is a better message than anything invented here.
            .unwrap_or_else(|| model_path.join("onnx/model.onnx"));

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

        // ---- Media graphs -------------------------------------------------------------------
        //
        // Two questions, answered in this order: *which layout is this*, and *what files does it
        // have*.
        //
        // The layout is read from the TEXT graph's own declared inputs, because that is the thing
        // this code actually has to feed. A graph that declares rank-2 `image_features` /
        // `audio_features` inputs is a chained export: its encoders live in separate files and
        // their outputs are handed back to it. A graph that declares none computes its media
        // features internally, and its media graphs are self-contained.
        //
        // Filenames (`vision_encoder.onnx` vs `vision_model.onnx`) do agree with that split in
        // both repositories, but they are repository convention: a renamed, re-exported or
        // quantized file (`vision_encoder_fp16.onnx`) would change the name without changing the
        // protocol, and `onnx/` holds several such variants for this model. `config.json`'s
        // `model_type` is a better signal than the filename but still describes the *checkpoint*
        // rather than the export, and an ONNX graph is perfectly capable of being exported in a
        // shape its config does not imply. So: names are used only to FIND candidate files, and
        // every candidate is then validated against the graph contract before it is accepted —
        // its declared inputs must be the ones this backend knows how to build, and, for a chained
        // encoder, its single output must be one of the text graph's feature inputs. A file that
        // sits at the probed path but speaks a different protocol fails at start-up with a message
        // naming both sides, rather than on the first request.
        let feature_inputs = feature_inputs(&session, "text")?;
        let chained = !feature_inputs.is_empty();
        if chained {
            tracing::info!(
                "The text graph takes {} encoded-feature input(s) ({}), so this is a chained \
                 export: media encoders run first and hand their output back to it",
                feature_inputs.len(),
                feature_inputs
                    .iter()
                    .map(|f| format!("{}[*, {}]", f.name, f.dim))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }

        let graph_dir = onnx_path.parent().unwrap_or(model_path);

        // The geometry has to be settled before the encoders load, because the image config a
        // chained vision encoder is fed comes from it.
        let media_geometry = if chained {
            let vision = config.vision_config.clone().unwrap_or_default();
            Some(MediaGeometry::EmbeddingGemma2 {
                patch_size: vision.patch_size.unwrap_or(gemma2_image::PATCH_SIZE),
                pooling_kernel_size: vision
                    .pooling_kernel_size
                    .unwrap_or(gemma2_image::POOLING_KERNEL_SIZE),
                max_soft_tokens: config
                    .vision_soft_tokens_per_image
                    .unwrap_or(gemma2_image::MAX_SOFT_TOKENS),
            })
        } else {
            Some(MediaGeometry::OmniDeberta {
                image_size: config.image_size.unwrap_or(media::image::IMAGE_SIZE),
                patch_size: config.patch_size.unwrap_or(media::image::PATCH_SIZE),
            })
        };

        let media_graphs = if chained {
            let vision_path = resolve_graph(graph_dir, "vision_encoder", precision, "vision");
            let audio_path = resolve_graph(graph_dir, "audio_encoder", precision, "audio");

            let vision = if let Some(vision_path) = vision_path {
                tracing::info!("Found a vision encoder at {}", vision_path.display());
                let encoder = commit_session(&vision_path, "vision")?;
                require_inputs(&encoder, "vision", &["pixel_values", "pixel_position_ids"])?;
                let output = sole_output_name(&encoder, "vision")?;
                require_feature_sink(&feature_inputs, &output, "vision")?;
                Some((Mutex::new(encoder), output))
            } else {
                None
            };

            let audio = if let Some(audio_path) = audio_path {
                tracing::info!("Found an audio encoder at {}", audio_path.display());
                let encoder = commit_session(&audio_path, "audio")?;
                require_inputs(
                    &encoder,
                    "audio",
                    &["input_features", "input_features_mask"],
                )?;
                let output = sole_output_name(&encoder, "audio")?;
                require_feature_sink(&feature_inputs, &output, "audio")?;
                Some((Mutex::new(encoder), output))
            } else {
                None
            };

            let (patch_size, pooling_kernel_size, max_soft_tokens) = match media_geometry {
                Some(MediaGeometry::EmbeddingGemma2 {
                    patch_size,
                    pooling_kernel_size,
                    max_soft_tokens,
                }) => (patch_size, pooling_kernel_size, max_soft_tokens),
                _ => unreachable!("a chained export resolves to the EmbeddingGemma2 geometry"),
            };

            MediaGraphs::Chained {
                vision,
                audio,
                image_config: gemma2_image::ImageConfig::from_geometry(
                    patch_size,
                    pooling_kernel_size,
                    max_soft_tokens,
                ),
            }
        } else {
            let vision_path = resolve_graph(graph_dir, "vision_model", precision, "vision");
            let audio_path = resolve_graph(graph_dir, "audio_model", precision, "audio");

            let vision = if let Some(vision_path) = vision_path {
                tracing::info!("Found a vision graph at {}", vision_path.display());
                let graph = commit_session(&vision_path, "vision")?;
                // A self-contained media graph takes the prompt itself, which is precisely what
                // distinguishes it from a chained encoder.
                require_inputs(&graph, "vision", &["input_ids", "pixel_values"])?;
                Some(Mutex::new(graph))
            } else {
                None
            };

            let audio = if let Some(audio_path) = audio_path {
                tracing::info!("Found an audio graph at {}", audio_path.display());
                let graph = commit_session(&audio_path, "audio")?;
                require_inputs(
                    &graph,
                    "audio",
                    &["input_ids", "input_features", "input_features_mask"],
                )?;
                Some(Mutex::new(graph))
            } else {
                None
            };

            MediaGraphs::SelfContained { vision, audio }
        };

        // Resolve the placeholder token ids once, and only when they are actually needed: it
        // parses `tokenizer.json`, which is megabytes.
        let (media_graphs, media_tokens, media_geometry) = if media_graphs.has_any() {
            let geometry = media_geometry.expect("a geometry is resolved for either layout");

            if let MediaGraphs::SelfContained {
                vision: Some(_), ..
            } = &media_graphs
            {
                // The request path charges an OmniDeBERTa image `(image_size / patch_size)^2 + 5`
                // tokens. That is exact for the shipped 256/16 geometry and wrong for any other, so
                // a checkpoint that disagrees with the vendored preprocessor refuses to serve media
                // rather than splicing into a run of the wrong length. (Under the chained layout
                // there is nothing to check: the preprocessor reads the geometry the budget uses.)
                let patches = geometry
                    .image_placeholder_tokens(None, None)
                    .map_err(|e| BackendError::Start(e.to_string()))?;
                if patches != IMAGE_PATCH_TOKENS {
                    return Err(BackendError::Start(format!(
                        "`config.json` implies {patches} image patch tokens, but the vendored \
                         preprocessor produces {IMAGE_PATCH_TOKENS}. Serving the vision graph \
                         would splice features into a placeholder run of the wrong length."
                    )));
                }
            }

            let tokens = MediaTokens::resolve(model_path, &config, &geometry)?;
            (Some(media_graphs), Some(tokens), Some(geometry))
        } else {
            (None, None, None)
        };

        Ok(Self {
            session: Mutex::new(session),
            media_graphs,
            media_tokens,
            media_geometry,
            feature_inputs,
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

        let pad_token_id =
            self.config
                .resolved_pad_token_id()
                .unwrap_or(self.config.resolved_eos_token_id().unwrap_or(0)) as i64;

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

    /// OmniDeBERTa: one self-contained media graph produces the sentence embedding directly.
    ///
    /// Unchanged behaviour from before a second model was served.
    fn embed_media_self_contained(
        &self,
        item: &text_embeddings_backend_core::MediaItem,
        tokens: &MediaTokens,
        vision: &Option<Mutex<Session>>,
        audio: &Option<Mutex<Session>>,
    ) -> Result<Vec<f32>, BackendError> {
        match item.kind {
            MediaKind::Image { .. } => {
                let session = vision.as_ref().ok_or_else(|| {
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
                sentence_embedding(&outputs)
            }
            MediaKind::Audio { .. } => {
                let session = audio.as_ref().ok_or_else(|| {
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
                sentence_embedding(&outputs)
            }
        }
    }

    /// EmbeddingGemma 2: run the modality's encoder, then feed its output to the text graph.
    ///
    /// Two sequential `Session::run` calls behind one `embed_media`. The locks are taken one at a
    /// time and never nested — the encoder's output is copied out of its session before the text
    /// session is locked — so the chain cannot deadlock against a concurrent text batch.
    fn embed_media_chained(
        &self,
        item: &text_embeddings_backend_core::MediaItem,
        tokens: &MediaTokens,
        vision: &Option<(Mutex<Session>, String)>,
        audio: &Option<(Mutex<Session>, String)>,
        image_config: &gemma2_image::ImageConfig,
    ) -> Result<Vec<f32>, BackendError> {
        // Stage 1: the modality's encoder. Produces `(input_ids, attention_mask, feature rows)`.
        let (input_ids, attention_mask, feature_name, features) = match item.kind {
            MediaKind::Image { .. } => {
                let (session, output_name) = vision.as_ref().ok_or_else(|| {
                    BackendError::Unsupported(
                        "this model directory has no `vision_encoder.onnx`, so image input cannot \
                         be embedded"
                            .to_string(),
                    )
                })?;
                let inputs = media::prepare_gemma2_image(item, tokens, image_config)?;
                let n_patches = inputs.n_patches;
                let patch_dim = image_config.patch_dim();

                let pixel_values =
                    ndarray::Array3::from_shape_vec((1, n_patches, patch_dim), inputs.pixel_values)
                        .e()?;
                let position_ids =
                    ndarray::Array3::from_shape_vec((1, n_patches, 2), inputs.position_ids).e()?;

                let encoder_inputs = ort::inputs![
                    "pixel_values" => ort::value::Tensor::from_array(pixel_values).e()?,
                    "pixel_position_ids" => ort::value::Tensor::from_array(position_ids).e()?,
                ];

                let features = {
                    let mut session = session.lock().unwrap();
                    let outputs = session.run(encoder_inputs).e()?;
                    feature_rows(&outputs, output_name, "vision")?
                };
                // The encoder emits one row per soft token. If it disagreed with the prompt this
                // code just built, the text graph's gather over the placeholder positions would
                // still succeed against whatever rows it was given, and return a confident wrong
                // vector — so it is checked rather than assumed.
                if features.0 != inputs.n_soft_tokens {
                    return Err(BackendError::Inference(format!(
                        "the vision encoder returned {} feature rows but the prompt carries {} \
                         image placeholders",
                        features.0, inputs.n_soft_tokens
                    )));
                }
                (
                    inputs.input_ids,
                    inputs.attention_mask,
                    output_name.as_str(),
                    features,
                )
            }
            MediaKind::Audio { .. } => {
                let (session, output_name) = audio.as_ref().ok_or_else(|| {
                    BackendError::Unsupported(
                        "this model directory has no `audio_encoder.onnx`, so audio input cannot \
                         be embedded"
                            .to_string(),
                    )
                })?;
                let inputs = media::prepare_audio(item, tokens)?;
                let n_frames = inputs.n_frames;

                let input_features = ndarray::Array3::from_shape_vec(
                    (1, n_frames, media::audio::FEATURE_SIZE),
                    inputs.features,
                )
                .e()?;
                let features_mask =
                    ndarray::Array2::from_shape_vec((1, n_frames), inputs.features_mask).e()?;

                let encoder_inputs = ort::inputs![
                    "input_features" => ort::value::Tensor::from_array(input_features).e()?,
                    "input_features_mask" => ort::value::Tensor::from_array(features_mask).e()?,
                ];

                let features = {
                    let mut session = session.lock().unwrap();
                    let outputs = session.run(encoder_inputs).e()?;
                    feature_rows(&outputs, output_name, "audio")?
                };
                let placeholders = inputs
                    .input_ids
                    .len()
                    .saturating_sub(text_embeddings_backend_core::WRAPPER_TOKENS_PLAIN);
                if features.0 != placeholders {
                    return Err(BackendError::Inference(format!(
                        "the audio encoder returned {} feature rows but the prompt carries {} \
                         audio placeholders",
                        features.0, placeholders
                    )));
                }
                (
                    inputs.input_ids,
                    inputs.attention_mask,
                    output_name.as_str(),
                    features,
                )
            }
        };

        // Stage 2: the text graph, with the encoded features spliced in by name.
        let length = input_ids.len();
        let input_ids = ndarray::Array2::from_shape_vec((1, length), input_ids).e()?;
        let attention_mask = ndarray::Array2::from_shape_vec((1, length), attention_mask).e()?;

        let mut ort_inputs = ort::inputs![
            "input_ids" => ort::value::Tensor::from_array(input_ids).e()?,
            "attention_mask" => ort::value::Tensor::from_array(attention_mask).e()?,
        ];

        let (rows, dim, values) = features;
        for feature in &self.feature_inputs {
            let array = if feature.name == feature_name {
                if dim != feature.dim {
                    return Err(BackendError::Inference(format!(
                        "the encoder produced {dim}-wide features but the text graph declares \
                         `{}` as {}-wide",
                        feature.name, feature.dim
                    )));
                }
                ndarray::Array2::from_shape_vec((rows, dim), values.clone()).e()?
            } else {
                // Every modality the graph declares but this request does not use. Required, and
                // required at the declared width — see `empty_features`.
                empty_features(feature.dim)
            };
            ort_inputs.push((
                feature.name.clone().into(),
                ort::value::Tensor::from_array(array).e()?.into(),
            ));
        }

        let mut session = self.session.lock().unwrap();
        let outputs = session.run(ort_inputs).e()?;
        sentence_embedding(&outputs)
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

        // A chained export's text graph requires a tensor for every modality it declares, even on
        // a pure text request: `model.onnx` takes `image_features`, `video_features` and
        // `audio_features` unconditionally and fails to run if any is missing. A plain text
        // sequence contains no placeholder tokens, so every one of them is zero-length — which is
        // also why `/embed` works at all on this model. `feature_inputs` is empty for every other
        // export, making this loop a no-op there.
        for feature in &self.feature_inputs {
            let array = empty_features(feature.dim);
            inputs.push((
                feature.name.clone().into(),
                ort::value::Tensor::from_array(array).e()?.into(),
            ));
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

    /// The geometry of whichever media layout loaded, or `None` for a text-only directory.
    ///
    /// Queried exactly once at start-up and cached by the `text-embeddings-backend` wrapper, so
    /// the router can both refuse a media request and budget an accepted one without a round trip
    /// to the backend thread.
    fn media_geometry(&self) -> Option<MediaGeometry> {
        self.media_geometry
    }

    fn embed_media(&self, batch: MediaBatch) -> Result<Embeddings, BackendError> {
        if batch.is_empty() {
            return Err(BackendError::Inference(
                "`embed_media` was given an empty batch".to_string(),
            ));
        }
        if batch.len() > MAX_MEDIA_ITEMS_PER_REQUEST {
            // Open question, settled conservatively: the media tensors are indexed by image or
            // clip while `input_ids` is indexed by sequence. The two axes agree only at one media
            // item per sequence. Batching several *sequences*, each with its own single image,
            // would also need right-padding of the placeholder runs, and audio would additionally
            // need `input_features` padded to a common frame count with `input_features_mask`
            // carrying the difference. Neither is exercised by any fixture, so rather than ship an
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
        let graphs = self
            .media_graphs
            .as_ref()
            .ok_or_else(|| unsupported_media("this model directory"))?;
        let item = &batch.items[0];

        let embedding = match graphs {
            MediaGraphs::SelfContained { vision, audio } => {
                self.embed_media_self_contained(item, tokens, vision, audio)?
            }
            MediaGraphs::Chained {
                vision,
                audio,
                image_config,
            } => self.embed_media_chained(item, tokens, vision, audio, image_config)?,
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
/// Extract one chained encoder's `[rows, dim]` feature matrix as `(rows, dim, values)`.
///
/// Copied out of the session's own output so the encoder's lock can be released before the text
/// session is taken.
fn feature_rows(
    outputs: &ort::session::SessionOutputs,
    name: &str,
    label: &str,
) -> Result<(usize, usize, Vec<f32>), BackendError> {
    let values = outputs
        .get(name)
        .ok_or_else(|| {
            BackendError::Inference(format!(
                "the {label} encoder did not return its declared `{name}` output"
            ))
        })?
        .try_extract_array::<f32>()
        .e()?;

    match values.shape() {
        [rows, dim] => {
            let (rows, dim) = (*rows, *dim);
            let flat = values
                .to_shape((rows, dim))
                .map_err(|e| BackendError::Inference(e.to_string()))?
                .iter()
                .copied()
                .collect();
            Ok((rows, dim, flat))
        }
        shape => Err(BackendError::Inference(format!(
            "the {label} encoder returned `{name}` with shape {shape:?}; a chained encoder must \
             return a rank-2 `[tokens, features]` tensor"
        ))),
    }
}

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
    // A graph that overflows returns a confident vector of NaNs, which the router would hand to
    // the client as an embedding and a vector store would happily index. This is not theoretical:
    // `knowledgator/OmniDeBERTa-100M-A30M-Embedder`'s shipped `*_fp16.onnx` exports do exactly
    // that on the CUDA execution provider — the half-precision relative-position MatMul in
    // `encoder/layer.2` overflows to infinity, and everything downstream is NaN. (The same files
    // are finite on the CPU provider, which computes fp16 ops in float32, so the export alone
    // does not reveal it; only running it on the device does.) 768 floats is nothing next to a
    // graph run, so this is checked on every media embedding rather than hoped about.
    let row = row.to_vec();
    if let Some(bad) = row.iter().position(|v| !v.is_finite()) {
        return Err(BackendError::Inference(format!(
            "the media graph returned a non-finite embedding (element {bad} is {}). This is \
             usually a float16 export overflowing on the GPU: try `--dtype float32`.",
            row[bad]
        )));
    }
    Ok(row)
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
