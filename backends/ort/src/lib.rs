use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::{Div, Mul};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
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

/// Images a chained vision encoder is given per `Session::run`. **One, and this is a measurement.**
///
/// Every other media graph here gets faster when batched. This one does not, because it is already
/// compute-saturated by a single image: EmbeddingGemma 2 pads every image to 2520 patches, and its
/// encoder's self-attention over that is enough work to fill the device on its own. Measured on an
/// RTX 5060 Ti, `--max-batch-tokens 2048`, 384x256 input:
///
/// ```text
/// per-run images    1        4
/// throughput        7.4      7.5    img/s   (identical, at every concurrency 1..16)
/// peak VRAM         6.9      13.3   GB
/// ```
///
/// Batching it is therefore all cost: the attention score tensor is `[batch, heads, 2520, 2520]`,
/// about 0.6 GB per image, so four images spend an extra 6.4 GB to return the same vectors at the
/// same rate — and `--max-batch-tokens 2048` would happily admit *seven* of them, because that
/// budget measures sequence length (264 tokens for this image) and sequence length says nothing
/// about a vision encoder's patch count.
///
/// Kept as a knob rather than hardcoded to 1, because "saturated at one" is a property of this
/// export on this class of device, not a law: a smaller vision tower, a shorter patch axis or a
/// much larger card could all make batching worthwhile. `TEI_ORT_MEDIA_BATCH_LIMIT` raises it (`0`
/// means "whatever the queue admitted"), and a run that then does not fit halves the limit and
/// retries rather than failing the request — see [`OrtBackend::embed_media`].
///
/// The audio encoder, which shares the chained layout, is deliberately *not* bounded: its frame
/// axis is two orders of magnitude shorter, and batching it is where most of this model's media
/// win comes from (50.8 -> 128.9 clip/s at concurrency 8).
const CHAINED_IMAGE_BATCH_LIMIT: usize = 1;

/// `TEI_ORT_MEDIA_BATCH_LIMIT`, parsed once.
///
/// `0` is read as "no limit": the group then goes to the graph exactly as the queue admitted it.
/// The adaptive shrink still applies — this sets the ceiling, not a floor.
fn media_batch_limit_override() -> Option<usize> {
    static OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        let raw = std::env::var("TEI_ORT_MEDIA_BATCH_LIMIT").ok()?;
        let parsed: usize = raw.parse().ok()?;
        tracing::info!("`TEI_ORT_MEDIA_BATCH_LIMIT={parsed}`: media runs start capped at this many items per `Session::run`");
        Some(if parsed == 0 { usize::MAX } else { parsed })
    })
}

/// Which media session a group of items goes to.
///
/// Image and audio payloads reach *different* graphs — `pixel_values` versus `input_features` —
/// so a batch is split by modality before anything is shaped. This is the type that makes
/// "never put an image and a clip in one `Session::run`" a compile-time fact rather than a rule to
/// remember.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Modality {
    Image,
    Audio,
}

impl Modality {
    fn of(kind: &MediaKind) -> Self {
        match kind {
            MediaKind::Image { .. } => Modality::Image,
            MediaKind::Audio { .. } => Modality::Audio,
        }
    }
}

/// Preprocess every item of a group, concurrently, preserving order.
///
/// Decoding a payload, resizing it and patchifying it is pure, independent CPU work. It runs on
/// the single `BackendThread` that also owns the GPU sessions, so at a batch of eight a serial
/// loop would put seven images' worth of resize latency in front of every inference. Scoped
/// threads rather than a thread pool: the group is at most `--max-batch-requests` items, the
/// closure borrows the batch, and no dependency is added for it.
///
/// Numerically this is a no-op — each item was always preprocessed independently — so it cannot
/// change a single output bit.
fn prepare_each<T, F>(indices: &[usize], prepare: F) -> Result<Vec<T>, BackendError>
where
    T: Send,
    F: Fn(usize) -> Result<T, BackendError> + Sync,
{
    if let [only] = indices {
        // The common single-item case, with no thread spawned at all.
        return Ok(vec![prepare(*only)?]);
    }

    let prepare = &prepare;
    let results: Vec<Result<T, BackendError>> = std::thread::scope(|scope| {
        let handles: Vec<_> = indices
            .iter()
            .map(|&index| scope.spawn(move || prepare(index)))
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle.join().unwrap_or_else(|_| {
                    Err(BackendError::Inference(
                        "a media preprocessing task panicked".to_string(),
                    ))
                })
            })
            .collect()
    });

    results.into_iter().collect()
}

/// A batch of media prompts, **right**-padded to a common length.
///
/// Padding side is not a preference here. For the chained layout the text graph receives features
/// as one rank-2 `[tokens, 512]` matrix and consumes it in the row-major order of the placeholder
/// positions in `input_ids`; right-padding is what keeps that order equal to the order the
/// encoders emitted rows in. Padded positions carry `attention_mask == 0`, which both families'
/// graphs honour — verified by embedding the same input alone and inside a batch and comparing.
struct PaddedPrompts {
    /// `[batch, max_length]`.
    input_ids: ndarray::Array2<i64>,
    /// `[batch, max_length]`, 1 on real tokens and 0 on padding.
    attention_mask: ndarray::Array2<i64>,
}

impl PaddedPrompts {
    fn right_padded(prompts: &[Vec<i64>], pad_token_id: i64) -> Result<Self, BackendError> {
        let batch_size = prompts.len();
        let max_length = prompts.iter().map(Vec::len).max().unwrap_or(0);
        if batch_size == 0 || max_length == 0 {
            return Err(BackendError::Inference(
                "a media batch produced no placeholder tokens".to_string(),
            ));
        }

        let mut input_ids = Vec::with_capacity(batch_size * max_length);
        let mut attention_mask = Vec::with_capacity(batch_size * max_length);
        for prompt in prompts {
            input_ids.extend_from_slice(prompt);
            attention_mask.extend(std::iter::repeat_n(1_i64, prompt.len()));
            let padding = max_length - prompt.len();
            input_ids.extend(std::iter::repeat_n(pad_token_id, padding));
            attention_mask.extend(std::iter::repeat_n(0_i64, padding));
        }

        Ok(Self {
            input_ids: ndarray::Array2::from_shape_vec((batch_size, max_length), input_ids).e()?,
            attention_mask: ndarray::Array2::from_shape_vec(
                (batch_size, max_length),
                attention_mask,
            )
            .e()?,
        })
    }
}

/// A batch of log-mel features, right-padded to a common frame count.
///
/// `input_features` is `[clips, frames, 128]`: one axis shared by clips of different lengths. The
/// padding is zeros and `input_features_mask` is `false` over it, which is precisely what that
/// input exists for — the front end's two stride-2 convolutions reduce the mask alongside the
/// features, so a padded frame contributes no placeholder token and no feature row.
struct PaddedFrames {
    /// `[clips, max_frames, 128]`.
    features: ndarray::Array3<f32>,
    /// `[clips, max_frames]`.
    mask: ndarray::Array2<bool>,
}

impl PaddedFrames {
    fn build(prepared: &[media::AudioInputs]) -> Result<Self, BackendError> {
        let clips = prepared.len();
        let max_frames = prepared.iter().map(|item| item.n_frames).max().unwrap_or(0);
        if clips == 0 || max_frames == 0 {
            return Err(BackendError::Inference(
                "an audio batch produced no mel frames".to_string(),
            ));
        }
        let width = media::audio::FEATURE_SIZE;

        let mut features = vec![0f32; clips * max_frames * width];
        let mut mask = vec![false; clips * max_frames];
        for (slot, item) in prepared.iter().enumerate() {
            if item.features.len() != item.n_frames * width
                || item.features_mask.len() != item.n_frames
            {
                return Err(BackendError::Inference(format!(
                    "clip {slot} reports {} frames but carries {} feature values and {} mask \
                     entries",
                    item.n_frames,
                    item.features.len(),
                    item.features_mask.len()
                )));
            }
            let row = slot * max_frames;
            features[row * width..row * width + item.features.len()]
                .copy_from_slice(&item.features);
            // Copied rather than filled with `true`: the front end owns this mask, and padding a
            // clip's real mask with `false` must not quietly promote a `false` it put there.
            mask[row..row + item.n_frames].copy_from_slice(&item.features_mask);
        }

        Ok(Self {
            features: ndarray::Array3::from_shape_vec((clips, max_frames, width), features).e()?,
            mask: ndarray::Array2::from_shape_vec((clips, max_frames), mask).e()?,
        })
    }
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

/// Borrowed view of [`MediaGraphs::Chained`]'s three fields.
///
/// They always travel together — the image config is read while shaping the vision encoder's
/// input — so they are passed as one thing rather than as three positional parameters that could
/// be swapped.
struct ChainedGraphs<'a> {
    vision: &'a Option<(Mutex<Session>, String)>,
    audio: &'a Option<(Mutex<Session>, String)>,
    image_config: &'a gemma2_image::ImageConfig,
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
    /// Items the chained vision encoder is given per `Session::run`, shrunk in place by
    /// [`OrtBackend::shrink_media_batch_limit`] when a run does not fit. Inert for every other
    /// layout and modality — see [`CHAINED_IMAGE_BATCH_LIMIT`].
    chained_image_batch_limit: AtomicUsize,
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
            let vision_path = graph_dir.join("vision_encoder.onnx");
            let audio_path = graph_dir.join("audio_encoder.onnx");

            let vision = if vision_path.exists() {
                tracing::info!("Found a vision encoder at {}", vision_path.display());
                let encoder = commit_session(&vision_path, "vision")?;
                require_inputs(&encoder, "vision", &["pixel_values", "pixel_position_ids"])?;
                let output = sole_output_name(&encoder, "vision")?;
                require_feature_sink(&feature_inputs, &output, "vision")?;
                Some((Mutex::new(encoder), output))
            } else {
                None
            };

            let audio = if audio_path.exists() {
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
            let vision_path = graph_dir.join("vision_model.onnx");
            let audio_path = graph_dir.join("audio_model.onnx");

            let vision = if vision_path.exists() {
                tracing::info!("Found a vision graph at {}", vision_path.display());
                let graph = commit_session(&vision_path, "vision")?;
                // A self-contained media graph takes the prompt itself, which is precisely what
                // distinguishes it from a chained encoder.
                require_inputs(&graph, "vision", &["input_ids", "pixel_values"])?;
                Some(Mutex::new(graph))
            } else {
                None
            };

            let audio = if audio_path.exists() {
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
            chained_image_batch_limit: AtomicUsize::new(
                media_batch_limit_override().unwrap_or(CHAINED_IMAGE_BATCH_LIMIT),
            ),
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

    /// Whether `modality` has a per-run limit beyond what the queue already applied.
    ///
    /// Only the chained vision encoder does — see [`CHAINED_IMAGE_BATCH_LIMIT`], which explains why
    /// batching that one graph is measured to be pure cost. Every other media graph is bounded by
    /// `--max-batch-tokens` and `--max-batch-requests` alone, which is what the queue applied.
    fn media_batch_limit(&self, modality: Modality) -> Option<&AtomicUsize> {
        match (&self.media_graphs, modality) {
            (Some(MediaGraphs::Chained { .. }), Modality::Image) => {
                Some(&self.chained_image_batch_limit)
            }
            _ => None,
        }
    }

    /// Items of `modality` to attempt in the next `Session::run`.
    fn media_run_size(&self, modality: Modality, remaining: usize) -> usize {
        match self.media_batch_limit(modality) {
            Some(limit) => remaining.min(limit.load(Ordering::Relaxed)).max(1),
            None => remaining,
        }
    }

    /// Halve the per-run limit for `modality` after a run of `attempted` items failed.
    ///
    /// Returns `true` when a smaller run is worth trying. Only the modalities that *have* a limit
    /// can shrink: for the others a failure is a real failure, not a memory bound, and retrying it
    /// smaller would just hide the error behind extra latency.
    fn shrink_media_batch_limit(&self, modality: Modality, attempted: usize) -> bool {
        if attempted <= 1 {
            return false;
        }
        let Some(limit) = self.media_batch_limit(modality) else {
            return false;
        };
        let smaller = attempted / 2;
        limit.fetch_min(smaller, Ordering::Relaxed);
        tracing::warn!(
            "a media run of {attempted} item(s) failed; retrying at {smaller}. The chained vision \
             encoder's attention is quadratic in its padded patch count, so this is usually the \
             card running out of room rather than a bad payload. Set \
             `TEI_ORT_MEDIA_BATCH_LIMIT` to pin the per-run size."
        );
        true
    }

    /// The id a padded media prompt position carries.
    ///
    /// Only ever read where `attention_mask` is 0, so its value cannot reach an output — verified
    /// against both graphs, which return bit-identical vectors for two different pad ids. It still
    /// comes from the config rather than being hardcoded, so a graph that ever did look would see
    /// the same id the text path pads with.
    fn media_pad_token_id(&self) -> i64 {
        self.config
            .resolved_pad_token_id()
            .unwrap_or_else(|| self.config.resolved_eos_token_id().unwrap_or(0)) as i64
    }

    /// OmniDeBERTa: one self-contained media graph produces the sentence embeddings directly.
    ///
    /// `indices` names the items of one modality, so `pixel_values` `[images, 3, 256, 256]` and
    /// `input_ids` `[batch, length]` have the same first axis — one media item per sequence, which
    /// is the invariant the whole seam rests on.
    fn embed_media_self_contained(
        &self,
        items: &[text_embeddings_backend_core::MediaItem],
        indices: &[usize],
        modality: Modality,
        tokens: &MediaTokens,
        vision: &Option<Mutex<Session>>,
        audio: &Option<Mutex<Session>>,
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        let pad = self.media_pad_token_id();
        match modality {
            Modality::Image => {
                let session = vision.as_ref().ok_or_else(|| {
                    BackendError::Unsupported(
                        "this model directory has no `vision_model.onnx`, so image input cannot be \
                         embedded"
                            .to_string(),
                    )
                })?;
                let prepared =
                    prepare_each(indices, |i| media::prepare_image(&items[i], tokens))?;
                let batch_size = prepared.len();

                let side = media::image::IMAGE_SIZE;
                let mut pixels = Vec::with_capacity(batch_size * 3 * side * side);
                let mut prompts = Vec::with_capacity(batch_size);
                for item in prepared {
                    prompts.push(item.input_ids);
                    pixels.extend(item.pixel_values);
                }

                let prompt = PaddedPrompts::right_padded(&prompts, pad)?;
                let pixel_values =
                    ndarray::Array4::from_shape_vec((batch_size, 3, side, side), pixels).e()?;

                let ort_inputs = ort::inputs![
                    "input_ids" => ort::value::Tensor::from_array(prompt.input_ids).e()?,
                    "attention_mask" => ort::value::Tensor::from_array(prompt.attention_mask).e()?,
                    "pixel_values" => ort::value::Tensor::from_array(pixel_values).e()?,
                ];

                let mut session = session.lock().unwrap();
                let outputs = session.run(ort_inputs).e()?;
                sentence_embeddings(&outputs, batch_size)
            }
            Modality::Audio => {
                let session = audio.as_ref().ok_or_else(|| {
                    BackendError::Unsupported(
                        "this model directory has no `audio_model.onnx`, so audio input cannot be \
                         embedded"
                            .to_string(),
                    )
                })?;
                let prepared =
                    prepare_each(indices, |i| media::prepare_audio(&items[i], tokens))?;
                let batch_size = prepared.len();
                let frames = PaddedFrames::build(&prepared)?;
                let prompts: Vec<Vec<i64>> =
                    prepared.into_iter().map(|item| item.input_ids).collect();
                let prompt = PaddedPrompts::right_padded(&prompts, pad)?;

                let ort_inputs = ort::inputs![
                    "input_ids" => ort::value::Tensor::from_array(prompt.input_ids).e()?,
                    "attention_mask" => ort::value::Tensor::from_array(prompt.attention_mask).e()?,
                    "input_features" => ort::value::Tensor::from_array(frames.features).e()?,
                    "input_features_mask" => ort::value::Tensor::from_array(frames.mask).e()?,
                ];

                let mut session = session.lock().unwrap();
                let outputs = session.run(ort_inputs).e()?;
                sentence_embeddings(&outputs, batch_size)
            }
        }
    }

    /// EmbeddingGemma 2: run the modality's encoder over the whole group, then feed its output to
    /// the text graph.
    ///
    /// Two sequential `Session::run` calls behind one `embed_media`. The locks are taken one at a
    /// time and never nested — the encoder's output is copied out of its session before the text
    /// session is locked — so the chain cannot deadlock against a concurrent text batch.
    ///
    /// The hand-off is **rank-2**: `image_features` / `audio_features` are
    /// `[num_*_tokens, 512]` with no batch axis, so a batch's features are the per-item rows
    /// concatenated in item order, and the text graph consumes them in the row-major order of the
    /// placeholder positions in `input_ids`. Right-padding keeps those two orders identical —
    /// item 0's placeholders all precede item 1's — which is exactly why the padding is on the
    /// right and not the left.
    fn embed_media_chained(
        &self,
        items: &[text_embeddings_backend_core::MediaItem],
        indices: &[usize],
        modality: Modality,
        tokens: &MediaTokens,
        graphs: ChainedGraphs<'_>,
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        // Stage 1: the modality's encoder. Produces `(prompts, feature name, feature rows)`.
        let (prompts, feature_name, features) = match modality {
            Modality::Image => {
                let (session, output_name) = graphs.vision.as_ref().ok_or_else(|| {
                    BackendError::Unsupported(
                        "this model directory has no `vision_encoder.onnx`, so image input cannot \
                         be embedded"
                            .to_string(),
                    )
                })?;
                let prepared = prepare_each(indices, |i| {
                    media::prepare_gemma2_image(&items[i], tokens, graphs.image_config)
                })?;
                let batch_size = prepared.len();
                let patch_dim = graphs.image_config.patch_dim();

                // The processor pads every image's patch axis to `max_patches`, so the axis
                // already agrees across a batch whatever each image's real geometry was — the
                // per-image soft-token count varies, the padded patch count does not. Asserted
                // rather than assumed: a group whose axes disagreed would reshape into a
                // plausible, wrongly-strided tensor.
                let n_patches = prepared[0].n_patches;
                for (slot, item) in prepared.iter().enumerate() {
                    if item.n_patches != n_patches {
                        return Err(BackendError::Inference(format!(
                            "image {slot} of this batch padded to {} patches but image 0 padded to \
                             {n_patches}; the vision encoder's patch axis is shared across a batch",
                            item.n_patches
                        )));
                    }
                }

                let mut pixels = Vec::with_capacity(batch_size * n_patches * patch_dim);
                let mut positions = Vec::with_capacity(batch_size * n_patches * 2);
                let mut prompts = Vec::with_capacity(batch_size);
                let mut expected_rows = 0usize;
                for item in prepared {
                    expected_rows += item.n_soft_tokens;
                    prompts.push(item.input_ids);
                    pixels.extend(item.pixel_values);
                    positions.extend(item.position_ids);
                }

                let pixel_values =
                    ndarray::Array3::from_shape_vec((batch_size, n_patches, patch_dim), pixels)
                        .e()?;
                let position_ids =
                    ndarray::Array3::from_shape_vec((batch_size, n_patches, 2), positions).e()?;

                let encoder_inputs = ort::inputs![
                    "pixel_values" => ort::value::Tensor::from_array(pixel_values).e()?,
                    "pixel_position_ids" => ort::value::Tensor::from_array(position_ids).e()?,
                ];

                let features = {
                    let mut session = session.lock().unwrap();
                    let outputs = session.run(encoder_inputs).e()?;
                    feature_rows(&outputs, output_name, "vision")?
                };
                // The encoder emits one row per soft token, summed over the batch. If it
                // disagreed with the prompts this code just built, the text graph's gather over
                // the placeholder positions would still succeed against whatever rows it was
                // given, and return a confident wrong vector — so it is checked rather than
                // assumed, and the check gets stricter with batch size rather than weaker.
                if features.0 != expected_rows {
                    return Err(BackendError::Inference(format!(
                        "the vision encoder returned {} feature rows but the {batch_size} \
                         prompt(s) carry {expected_rows} image placeholders in total",
                        features.0
                    )));
                }
                (prompts, output_name.as_str(), features)
            }
            Modality::Audio => {
                let (session, output_name) = graphs.audio.as_ref().ok_or_else(|| {
                    BackendError::Unsupported(
                        "this model directory has no `audio_encoder.onnx`, so audio input cannot \
                         be embedded"
                            .to_string(),
                    )
                })?;
                let prepared =
                    prepare_each(indices, |i| media::prepare_audio(&items[i], tokens))?;
                let batch_size = prepared.len();
                let frames = PaddedFrames::build(&prepared)?;

                let mut expected_rows = 0usize;
                let mut prompts = Vec::with_capacity(batch_size);
                for item in prepared {
                    expected_rows += item
                        .input_ids
                        .len()
                        .saturating_sub(text_embeddings_backend_core::WRAPPER_TOKENS_PLAIN);
                    prompts.push(item.input_ids);
                }

                let encoder_inputs = ort::inputs![
                    "input_features" => ort::value::Tensor::from_array(frames.features).e()?,
                    "input_features_mask" => ort::value::Tensor::from_array(frames.mask).e()?,
                ];

                let features = {
                    let mut session = session.lock().unwrap();
                    let outputs = session.run(encoder_inputs).e()?;
                    feature_rows(&outputs, output_name, "audio")?
                };
                if features.0 != expected_rows {
                    return Err(BackendError::Inference(format!(
                        "the audio encoder returned {} feature rows but the {batch_size} prompt(s) \
                         carry {expected_rows} audio placeholders in total",
                        features.0
                    )));
                }
                (prompts, output_name.as_str(), features)
            }
        };

        // Stage 2: the text graph, with the encoded features spliced in by name.
        let batch_size = prompts.len();
        let prompt = PaddedPrompts::right_padded(&prompts, self.media_pad_token_id())?;

        let mut ort_inputs = ort::inputs![
            "input_ids" => ort::value::Tensor::from_array(prompt.input_ids).e()?,
            "attention_mask" => ort::value::Tensor::from_array(prompt.attention_mask).e()?,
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
        sentence_embeddings(&outputs, batch_size)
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

    /// Embed a batch of media items, grouped by modality.
    ///
    /// Each item is one sequence with its own single payload, so the media tensors' first axis
    /// (images, clips) and `input_ids`' first axis (sequences) are the same axis — the invariant
    /// the seam has always rested on, now held at any batch size rather than only at one.
    ///
    /// Two things make that safe, and both are checked rather than trusted:
    ///
    /// * **Ragged lengths.** Placeholder runs are right-padded to a common length with
    ///   `attention_mask == 0` over the padding, and clips' mel frames to a common frame count
    ///   with `input_features_mask == false` over theirs.
    /// * **Mixed modalities.** Image and audio go to different sessions, so the batch is split by
    ///   [`Modality`] and each group gets its own run. A batch of four images and four clips is two
    ///   runs, not one of eight.
    fn embed_media(&self, batch: MediaBatch) -> Result<Embeddings, BackendError> {
        if batch.is_empty() {
            return Err(BackendError::Inference(
                "`embed_media` was given an empty batch".to_string(),
            ));
        }

        let tokens = self
            .media_tokens
            .as_ref()
            .ok_or_else(|| unsupported_media("this model directory"))?;
        let graphs = self
            .media_graphs
            .as_ref()
            .ok_or_else(|| unsupported_media("this model directory"))?;

        // Group by modality, keeping each item's position in the batch so the results can be
        // returned against the index the caller asked under.
        let mut groups: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        for (index, item) in batch.items.iter().enumerate() {
            match Modality::of(&item.kind) {
                Modality::Image => groups[0].push(index),
                Modality::Audio => groups[1].push(index),
            }
        }

        let mut embeddings =
            HashMap::with_capacity_and_hasher(batch.len(), BuildNoHashHasher::default());

        for (modality, indices) in [Modality::Image, Modality::Audio].into_iter().zip(&groups) {
            if indices.is_empty() {
                continue;
            }

            // Split the group where a graph's *memory* needs it to be split, independently of what
            // the token budget admitted. Each item's row depends only on its own payload, so this
            // changes nothing but peak allocation — `tests/media_equivalence.rs` exercises exactly
            // this splitting and asserts the rows are unchanged by it.
            //
            // The run size is re-read every iteration because a failed run halves it: the limit
            // converges on what this card has free rather than on a constant measured elsewhere,
            // which matters when the card is shared and the free memory moves under us.
            let mut start = 0;
            while start < indices.len() {
                let end = start + self.media_run_size(modality, indices.len() - start);
                let chunk = &indices[start..end];

                let attempt = match graphs {
                    MediaGraphs::SelfContained { vision, audio } => self
                        .embed_media_self_contained(
                            &batch.items,
                            chunk,
                            modality,
                            tokens,
                            vision,
                            audio,
                        ),
                    MediaGraphs::Chained {
                        vision,
                        audio,
                        image_config,
                    } => self.embed_media_chained(
                        &batch.items,
                        chunk,
                        modality,
                        tokens,
                        ChainedGraphs {
                            vision,
                            audio,
                            image_config,
                        },
                    ),
                };

                let rows = match attempt {
                    Ok(rows) => rows,
                    Err(err) => {
                        // Retried rather than sniffed for: `ort` flattens the allocator's failure
                        // into the same `Inference(String)` as everything else, and matching on its
                        // wording would silently stop working on an ONNX Runtime upgrade. A
                        // genuinely broken payload simply fails again at the smaller size — and
                        // does so with a message naming fewer items — so retrying costs latency on
                        // an already-failing request and nothing else.
                        if self.shrink_media_batch_limit(modality, chunk.len()) {
                            continue;
                        }
                        return Err(err);
                    }
                };

                if rows.len() != chunk.len() {
                    return Err(BackendError::Inference(format!(
                        "the {modality:?} media graph returned {} embeddings for {} items",
                        rows.len(),
                        chunk.len()
                    )));
                }
                for (&index, row) in chunk.iter().zip(rows) {
                    embeddings.insert(index, Embedding::Pooled(row));
                }
                start = end;
            }
        }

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

/// Pull one pooled vector per batch row out of a media graph's `sentence_embedding` output.
///
/// `expected` is the group's size, and a mismatch is an error rather than a silent truncation: a
/// graph that returned the wrong number of rows would otherwise hand some item the vector of
/// another, which is the single most plausible-looking way a batched splice can be wrong.
fn sentence_embeddings(
    outputs: &ort::session::SessionOutputs,
    expected: usize,
) -> Result<Vec<Vec<f32>>, BackendError> {
    let values = outputs
        .get("sentence_embedding")
        .ok_or_else(|| {
            BackendError::Inference(
                "the media graph did not return a `sentence_embedding` output".to_string(),
            )
        })?
        .try_extract_array::<f32>()
        .e()?;

    let rows: Vec<Vec<f32>> = values.rows().into_iter().map(|row| row.to_vec()).collect();
    if rows.len() != expected {
        return Err(BackendError::Inference(format!(
            "the media graph returned {} sentence embedding(s) of shape {:?} for {expected} item(s)",
            rows.len(),
            values.shape()
        )));
    }
    Ok(rows)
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
