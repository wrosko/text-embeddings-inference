//! Media (image / audio) preprocessing for the two multimodal ONNX layouts the ORT backend
//! serves: **OmniDeBERTa** and **EmbeddingGemma 2**.
//!
//! Vendored, independently validated preprocessors plus the glue that turns a
//! [`text_embeddings_backend_core::MediaItem`] into the tensors the graphs want:
//!
//! * [`image`] — OmniDeBERTa: decode, fixed-square Lanczos3 resize, rescale, normalize ->
//!   `pixel_values` `[1, 3, 256, 256]`.
//! * [`resize`] — the bit-exact PIL `uint8` antialias kernel [`image`] resizes with.
//! * [`gemma2_image`] — EmbeddingGemma 2: decode, aspect-ratio-preserving bicubic resize,
//!   rescale, patchify -> `pixel_values` `[1, 2520, 768]` + `pixel_position_ids` `[1, 2520, 2]`.
//! * [`gemma2_resize`] — the bit-exact torchvision `uint8` antialias kernel [`gemma2_image`]
//!   resizes with. **A different kernel**, not a parameterisation of [`resize`]; see its docs.
//! * [`audio`] — WAV decode and the log-mel front end -> `input_features` +
//!   `input_features_mask`. **Shared by both models, unchanged.** Verified: EmbeddingGemma 2's
//!   `input_features` for the fixture clip are `(1, 199, 128)` with an identical mask, and this
//!   Rust front end is closer to Gemma's own output (max 4.196e-4) than OmniDeBERTa's reference
//!   HF extractor is (3.817e-3). Only the placeholder ids and the extra encoder session differ.
//!
//! # The placeholder run
//!
//! No graph takes media features alone. All of them take `input_ids` / `attention_mask` as well,
//! and splice the encoded features into a *placeholder run* of repeated tokens. The two families
//! frame that run differently — OmniDeBERTa carries an `[EMBED]` marker and Gemma has no
//! equivalent — so the same clip is 55 ids under one and 54 under the other:
//!
//! ```text
//! OmniDeBERTa, 256x256 image : [CLS] [EMBED] [IMG] [IMG_PATCH] x 256 [/IMG] [SEP]   -> 261 ids
//! OmniDeBERTa, 2.00 s clip   : [CLS] [EMBED] [AUD] [AUD_FRAME] x  50 [/AUD] [SEP]   ->  55 ids
//! Gemma 2,     384x256 image : <bos> <|image> <|image|> x 260 <image|> <eos>         -> 264 ids
//! Gemma 2,     2.00 s clip   : <bos> <|audio> <|audio|> x  50 <audio|> <eos>         ->  54 ids
//! ```
//!
//! with an all-ones attention mask. All four layouts were produced by running the real HF
//! processors.
//!
//! # Why none of those ids is a literal
//!
//! The ids above are correct for the checkpoints they were measured on and would quietly
//! mis-splice a sibling variant. [`MediaTokens`] resolves every one of them from the model
//! directory — from `config.json`'s `*_token_id` fields and from `tokenizer_config.json`'s
//! `model_specific_special_tokens` looked up in `tokenizer.json` — and refuses to start when the
//! two sources disagree.

pub mod audio;
pub mod decode;
pub mod gemma2_image;
pub mod gemma2_resize;
pub mod image;
pub mod resize;

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;
use text_embeddings_backend_core::{
    BackendError, MediaGeometry, MediaItem, MediaKind, WRAPPER_TOKENS_PLAIN,
    WRAPPER_TOKENS_WITH_EMBED,
};

use crate::Config;

/// Special-token ids for the media placeholder runs, resolved from the model directory.
///
/// One variant per ONNX layout, because the framing differs: OmniDeBERTa wraps a media run in
/// five tokens including an `[EMBED]` marker, EmbeddingGemma 2 in four with no such marker. A
/// single struct with an optional `embed` field would make the framing length a consequence of
/// whether a token happened to resolve, which is exactly the kind of coupling that returns a
/// plausible vector from a mis-spliced prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaTokens {
    OmniDeberta(OmniDebertaTokens),
    EmbeddingGemma2(Gemma2Tokens),
}

/// OmniDeBERTa's placeholder ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OmniDebertaTokens {
    /// `[CLS]` — `bos_token` / `bos_token_id`.
    pub bos: i64,
    /// `[SEP]` — `eos_token` / `eos_token_id`.
    pub eos: i64,
    /// `[EMBED]` — marks the sequence as an embedding request.
    pub embed: i64,
    /// `[IMG]` — begin-of-image.
    pub boi: i64,
    /// `[/IMG]` — end-of-image.
    pub eoi: i64,
    /// `[IMG_PATCH]` — one per patch.
    pub image_patch: i64,
    /// `[AUD]` — begin-of-audio.
    pub boa: i64,
    /// `[/AUD]` — end-of-audio.
    pub eoa: i64,
    /// `[AUD_FRAME]` — one per audio token.
    pub audio_frame: i64,
}

/// EmbeddingGemma 2's placeholder ids.
///
/// There is no `[EMBED]` analogue in this vocabulary, which is why the framing is four tokens
/// rather than five.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gemma2Tokens {
    /// `<bos>` — `bos_token` / `text_config.bos_token_id`. Fixture: 2.
    pub bos: i64,
    /// `<eos>` — `eos_token` / `text_config.eos_token_id`. Fixture: 1.
    pub eos: i64,
    /// `<|image>` — `boi_token_id`. Fixture: 255999.
    pub boi: i64,
    /// `<image|>` — `eoi_token_id`. Fixture: 258882.
    pub eoi: i64,
    /// `<|image|>` — `image_token_id`, one per soft token. Fixture: 258880.
    pub image: i64,
    /// `<|audio>` — `boa_token_id`. Fixture: 256000.
    pub boa: i64,
    /// `<audio|>` — `eoa_token_index` (note: `_index`, not `_id`, in this checkpoint's
    /// `config.json`). Fixture: 258883.
    pub eoa: i64,
    /// `<|audio|>` — `audio_token_id`, one per audio token. Fixture: 258881.
    pub audio: i64,
}

/// `tokenizer_config.json`, as far as the media token names go.
#[derive(Debug, Deserialize)]
struct MediaTokenizerConfig {
    bos_token: Option<String>,
    eos_token: Option<String>,
    #[serde(default)]
    model_specific_special_tokens: HashMap<String, String>,
}

/// `tokenizer.json`, as far as the added-token table goes.
///
/// Every media token is an *added* token, never a piece in the SPM vocabulary, so the
/// `added_tokens` array is the only table that has to be read.
#[derive(Debug, Deserialize)]
struct TokenizerJson {
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
}

#[derive(Debug, Deserialize)]
struct AddedToken {
    id: i64,
    content: String,
}

/// One token's resolution: which id each source gave it.
struct Resolution {
    /// What `config.json`'s `*_token_id` field says.
    from_config: Option<i64>,
    /// What `tokenizer_config.json` + `tokenizer.json` say.
    from_tokenizer: Option<i64>,
}

impl Resolution {
    /// Reconcile the two sources.
    ///
    /// Either alone is enough; both together must agree. Disagreement is a hard start-up failure
    /// rather than a preference, because whichever one loses would splice features into the wrong
    /// positions and still return a plausible-looking 768-d vector.
    fn resolve(&self, name: &str) -> Result<i64, BackendError> {
        match (self.from_config, self.from_tokenizer) {
            (Some(config), Some(tokenizer)) if config != tokenizer => {
                Err(BackendError::Start(format!(
                    "`{name}` resolves to {config} through `config.json` but to {tokenizer} \
                     through `tokenizer_config.json` + `tokenizer.json`. Refusing to guess which \
                     one the graph splices on."
                )))
            }
            (Some(id), _) | (None, Some(id)) => Ok(id),
            (None, None) => Err(BackendError::Start(format!(
                "cannot resolve the media placeholder token `{name}`: it is in neither \
                 `config.json` (as a `*_token_id`) nor `tokenizer_config.json` + `tokenizer.json`. \
                 A media graph cannot be served without it."
            ))),
        }
    }
}

/// Resolves one named token against both sources.
struct TokenResolver<'a> {
    config: &'a Config,
    tokenizer_ids: &'a HashMap<String, i64>,
}

impl TokenResolver<'_> {
    fn resolve(&self, name: &str, from_config: Option<usize>) -> Result<i64, BackendError> {
        let _ = self.config;
        Resolution {
            from_config: from_config.map(|v| v as i64),
            from_tokenizer: self.tokenizer_ids.get(name).copied(),
        }
        .resolve(name)
    }
}

/// `bos embed begin placeholder*n end eos` — five framing tokens.
#[allow(clippy::too_many_arguments)]
fn with_embed_marker(
    bos: i64,
    embed: i64,
    begin: i64,
    placeholder: i64,
    end: i64,
    eos: i64,
    count: usize,
) -> Vec<i64> {
    let mut ids = Vec::with_capacity(count + WRAPPER_TOKENS_WITH_EMBED);
    ids.push(bos);
    ids.push(embed);
    ids.push(begin);
    ids.extend(std::iter::repeat_n(placeholder, count));
    ids.push(end);
    ids.push(eos);
    ids
}

/// `bos begin placeholder*n end eos` — four framing tokens.
fn plain(bos: i64, begin: i64, placeholder: i64, end: i64, eos: i64, count: usize) -> Vec<i64> {
    let mut ids = Vec::with_capacity(count + WRAPPER_TOKENS_PLAIN);
    ids.push(bos);
    ids.push(begin);
    ids.extend(std::iter::repeat_n(placeholder, count));
    ids.push(end);
    ids.push(eos);
    ids
}

impl MediaTokens {
    /// Resolve every placeholder token id from the model directory, for the layout `geometry`
    /// names.
    ///
    /// Reads `config.json` (already parsed, passed in) and, when present, `tokenizer_config.json`
    /// plus `tokenizer.json`. Called once, only when a media graph was actually found, so a
    /// text-only model never pays for the `tokenizer.json` parse.
    ///
    /// The geometry decides *which* tokens are required. OmniDeBERTa needs an `[EMBED]` marker and
    /// EmbeddingGemma 2 has none, so asking for the union would make one of the two models fail to
    /// start on a token its prompt never contains.
    pub fn resolve(
        model_path: &Path,
        config: &Config,
        geometry: &MediaGeometry,
    ) -> Result<Self, BackendError> {
        let tokenizer_ids = Self::tokenizer_ids(model_path)?;
        let resolver = TokenResolver {
            config,
            tokenizer_ids: &tokenizer_ids,
        };

        match geometry {
            MediaGeometry::OmniDeberta { .. } => Ok(MediaTokens::OmniDeberta(OmniDebertaTokens {
                bos: resolver.resolve("bos_token", config.resolved_bos_token_id())?,
                eos: resolver.resolve("eos_token", config.resolved_eos_token_id())?,
                embed: resolver.resolve("embed_token", config.embed_token_id)?,
                boi: resolver.resolve("boi_token", config.boi_token_id)?,
                eoi: resolver.resolve("eoi_token", config.eoi_token_id)?,
                image_patch: resolver.resolve("image_token", config.image_token_id)?,
                boa: resolver.resolve("boa_token", config.boa_token_id)?,
                eoa: resolver.resolve("eoa_token", config.resolved_eoa_token_id())?,
                audio_frame: resolver.resolve("audio_token", config.audio_token_id)?,
            })),
            MediaGeometry::EmbeddingGemma2 { .. } => {
                Ok(MediaTokens::EmbeddingGemma2(Gemma2Tokens {
                    bos: resolver.resolve("bos_token", config.resolved_bos_token_id())?,
                    eos: resolver.resolve("eos_token", config.resolved_eos_token_id())?,
                    boi: resolver.resolve("boi_token", config.boi_token_id)?,
                    eoi: resolver.resolve("eoi_token", config.eoi_token_id)?,
                    image: resolver.resolve("image_token", config.image_token_id)?,
                    boa: resolver.resolve("boa_token", config.boa_token_id)?,
                    eoa: resolver.resolve("eoa_token", config.resolved_eoa_token_id())?,
                    audio: resolver.resolve("audio_token", config.audio_token_id)?,
                }))
            }
        }
    }

    /// Framing ids wrapped around a placeholder run under this layout.
    ///
    /// The same number [`MediaGeometry::wrapper_tokens`] returns, reached from the resolved token
    /// set rather than from the geometry. Needed so a sequence length can be *priced* without
    /// building the id vector it would price: a payload whose header claims an hour of audio must
    /// be refused without first allocating the three million placeholder ids that hour implies.
    pub fn wrapper_len(&self) -> usize {
        match self {
            MediaTokens::OmniDeberta(_) => WRAPPER_TOKENS_WITH_EMBED,
            MediaTokens::EmbeddingGemma2(_) => WRAPPER_TOKENS_PLAIN,
        }
    }

    /// The framing-plus-placeholder id run for one image.
    pub fn image_input_ids(&self, n_placeholders: usize) -> Vec<i64> {
        match self {
            // `[CLS] [EMBED] [IMG] [IMG_PATCH]*n [/IMG] [SEP]`.
            MediaTokens::OmniDeberta(t) => with_embed_marker(
                t.bos,
                t.embed,
                t.boi,
                t.image_patch,
                t.eoi,
                t.eos,
                n_placeholders,
            ),
            // `<bos> <|image> <|image|>*n <image|> <eos>`.
            MediaTokens::EmbeddingGemma2(t) => {
                plain(t.bos, t.boi, t.image, t.eoi, t.eos, n_placeholders)
            }
        }
    }

    /// The framing-plus-placeholder id run for one audio clip.
    pub fn audio_input_ids(&self, n_placeholders: usize) -> Vec<i64> {
        match self {
            // `[CLS] [EMBED] [AUD] [AUD_FRAME]*n [/AUD] [SEP]`.
            MediaTokens::OmniDeberta(t) => with_embed_marker(
                t.bos,
                t.embed,
                t.boa,
                t.audio_frame,
                t.eoa,
                t.eos,
                n_placeholders,
            ),
            // `<bos> <|audio> <|audio|>*n <audio|> <eos>`.
            MediaTokens::EmbeddingGemma2(t) => {
                plain(t.bos, t.boa, t.audio, t.eoa, t.eos, n_placeholders)
            }
        }
    }

    /// Map `tokenizer_config.json` token *names* to ids, through `tokenizer.json`'s added tokens.
    ///
    /// Returns an empty map when either file is absent: `config.json` alone is then the only
    /// source, which [`Resolution::resolve`] accepts.
    fn tokenizer_ids(model_path: &Path) -> Result<HashMap<String, i64>, BackendError> {
        let config_path = model_path.join("tokenizer_config.json");
        let tokenizer_path = model_path.join("tokenizer.json");
        if !config_path.exists() || !tokenizer_path.exists() {
            return Ok(HashMap::new());
        }

        let tokenizer_config: MediaTokenizerConfig = {
            let content = std::fs::read_to_string(&config_path).map_err(|e| {
                BackendError::Start(format!("Failed to read `tokenizer_config.json`: {e}"))
            })?;
            serde_json::from_str(&content).map_err(|e| {
                BackendError::Start(format!("Failed to parse `tokenizer_config.json`: {e}"))
            })?
        };

        let tokenizer: TokenizerJson = {
            let content = std::fs::read_to_string(&tokenizer_path).map_err(|e| {
                BackendError::Start(format!("Failed to read `tokenizer.json`: {e}"))
            })?;
            serde_json::from_str(&content).map_err(|e| {
                BackendError::Start(format!("Failed to parse `tokenizer.json`: {e}"))
            })?
        };

        let vocab: HashMap<&str, i64> = tokenizer
            .added_tokens
            .iter()
            .map(|t| (t.content.as_str(), t.id))
            .collect();

        // `bos_token` / `eos_token` sit at the top level; the media tokens sit in
        // `model_specific_special_tokens`. Both are token *strings* that have to go through the
        // tokenizer to become ids.
        let mut names: HashMap<&str, &str> = HashMap::new();
        if let Some(token) = tokenizer_config.bos_token.as_deref() {
            names.insert("bos_token", token);
        }
        if let Some(token) = tokenizer_config.eos_token.as_deref() {
            names.insert("eos_token", token);
        }
        for (key, token) in &tokenizer_config.model_specific_special_tokens {
            names.insert(key.as_str(), token.as_str());
        }

        Ok(names
            .into_iter()
            .filter_map(|(key, token)| vocab.get(token).map(|&id| (key.to_string(), id)))
            .collect())
    }
}

/// `input_ids` / `attention_mask` / `pixel_values` for one image.
#[derive(Debug)]
pub struct ImageInputs {
    pub input_ids: Vec<i64>,
    pub attention_mask: Vec<i64>,
    /// `[1, 3, 256, 256]` NCHW, flattened.
    pub pixel_values: Vec<f32>,
}

/// `input_ids` / `attention_mask` / `input_features` / `input_features_mask` for one clip.
#[derive(Debug)]
pub struct AudioInputs {
    pub input_ids: Vec<i64>,
    pub attention_mask: Vec<i64>,
    /// `[1, n_frames, 128]` row-major, flattened.
    pub features: Vec<f32>,
    /// `[1, n_frames]`.
    pub features_mask: Vec<bool>,
    pub n_frames: usize,
}

/// `input_ids` / `attention_mask` / `pixel_values` / `pixel_position_ids` for one
/// EmbeddingGemma 2 image.
#[derive(Debug)]
pub struct Gemma2ImageInputs {
    pub input_ids: Vec<i64>,
    pub attention_mask: Vec<i64>,
    /// `[1, max_patches, patch_size^2 * 3]` row-major, flattened. Padding rows are zero.
    pub pixel_values: Vec<f32>,
    /// `[1, max_patches, 2]` `(col, row)` pairs. Padding rows are `(-1, -1)`.
    pub position_ids: Vec<i64>,
    /// Padded patch count, the first non-batch dimension of both tensors above.
    pub n_patches: usize,
    /// Rows of `image_features` the vision encoder will emit, i.e. the placeholder-run length.
    pub n_soft_tokens: usize,
}

/// Report a payload the client sent as the client's problem.
///
/// Everything reachable through `embed_media` is attacker-controlled bytes, and every refusal of
/// them used to be a `BackendError::Inference`, which the router maps to `424 Failed Dependency` —
/// "the server's dependency failed, retry" about a request that can never succeed as sent, and a
/// metric that reads as a sick backend when the backend is fine. Measured against the unmodified
/// server, *all* of these came back 424: a truncated PNG, wrong magic bytes, a header above the
/// decode ceiling, a WAV whose data chunk overstates its length, and the understated audio
/// duration. They are all 422.
fn invalid_payload(message: String) -> BackendError {
    BackendError::InvalidMediaPayload(message)
}

/// The declared image dimensions this item was budgeted on, if it is an image at all.
fn declared_image_size(item: &MediaItem) -> (Option<u32>, Option<u32>) {
    match item.kind {
        MediaKind::Image { width, height } => (width, height),
        MediaKind::Audio { .. } => (None, None),
    }
}

/// The declared clip duration this item was budgeted on.
fn declared_duration_ms(item: &MediaItem) -> u64 {
    match item.kind {
        MediaKind::Audio { duration_ms } => duration_ms,
        MediaKind::Image { .. } => 0,
    }
}

/// Run one decode-and-preprocess on a watchdog thread, under [`decode::run_guarded`].
///
/// The payload is copied into the worker because the worker outlives this call when it times out —
/// a `'static` closure cannot borrow `item.data`. The copy is bounded by the payload ceiling the
/// request path already enforced (and by `--payload-limit`, 2 MB by default, well below it), and
/// it buys the property that matters: a decode that does not finish becomes a refusal instead of a
/// stalled backend thread. The backend thread is *the* backend thread — text `/embed` queues
/// behind it — so this is not a per-request nicety.
fn guarded_decode<T, E, F>(
    kind: &'static str,
    bytes: &[u8],
    work: F,
) -> Result<T, GuardedDecodeError<E>>
where
    T: Send + 'static,
    E: Send + 'static,
    F: FnOnce(&[u8]) -> Result<T, E> + Send + 'static,
{
    let owned = bytes.to_vec();
    match decode::run_guarded(kind, move || work(&owned)) {
        Ok(Ok(out)) => Ok(out),
        Ok(Err(e)) => Err(GuardedDecodeError::Work(e)),
        Err(e) => Err(GuardedDecodeError::Guard(e)),
    }
}

/// Either the decode itself failed, or it never got to finish.
enum GuardedDecodeError<E> {
    Work(E),
    Guard(text_embeddings_backend_core::MediaDecodeError),
}

impl<E: std::fmt::Display> std::fmt::Display for GuardedDecodeError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GuardedDecodeError::Work(e) => write!(f, "{e}"),
            GuardedDecodeError::Guard(e) => write!(f, "{e}"),
        }
    }
}

/// Decode one OmniDeBERTa image payload into graph inputs.
///
/// The sequence length is `(image_size / patch_size)^2 + 5` whatever the upload's resolution —
/// the processor resizes to a fixed square — which is why it can be, and is, checked for
/// **equality** against the admitted count rather than merely for fitting inside it.
pub fn prepare_image(item: &MediaItem, tokens: &MediaTokens) -> Result<ImageInputs, BackendError> {
    let pixel_values = guarded_decode("image", &item.data, image::preprocess_image)
        .map_err(|e| invalid_payload(format!("Failed to preprocess the image: {e}")))?;

    let n_patches = image::NUM_PATCHES;
    let input_ids = tokens.image_input_ids(n_patches);
    let attention_mask = vec![1_i64; input_ids.len()];

    if input_ids.len() != item.admitted_tokens {
        // Unreachable while the admission geometry and the processor agree; `OrtBackend::new`
        // refuses to load a media session whose geometry would break that. Checked anyway: a
        // silent mismatch here is a wrong vector, not a crash.
        return Err(BackendError::Inference(format!(
            "image produced {} tokens but was admitted for {}",
            input_ids.len(),
            item.admitted_tokens
        )));
    }

    Ok(ImageInputs {
        input_ids,
        attention_mask,
        pixel_values,
    })
}

/// Decode one EmbeddingGemma 2 image payload into vision-encoder inputs.
///
/// Unlike OmniDeBERTa, the soft-token count follows from the image's real shape, which may differ
/// from the width and height the client declared and was charged for. The audio rule is reused
/// verbatim: a payload that wants **more** tokens than were admitted is refused rather than served
/// at a size that never passed `--max-batch-tokens`; one that wants fewer is served, the client
/// having simply over-declared.
pub fn prepare_gemma2_image(
    item: &MediaItem,
    tokens: &MediaTokens,
    cfg: &gemma2_image::ImageConfig,
) -> Result<Gemma2ImageInputs, BackendError> {
    // Step 1: price the payload against the shape its *header* declares, before a pixel buffer
    // exists. The declared width and height the budget was granted on may be a lie, and under this
    // geometry that changes the soft-token count; decoding, resizing and patchifying a 4000x3000
    // upload only to find it was admitted as 100x100 is paying for the lie in full before
    // refusing it. The header is free — see `gemma2_image::probe_dimensions`.
    let (real_width, real_height) = gemma2_image::probe_dimensions(&item.data)
        .map_err(|e| invalid_payload(format!("Failed to read the image header: {e}")))?;
    let geometry = MediaGeometry::EmbeddingGemma2 {
        patch_size: cfg.patch_size,
        pooling_kernel_size: cfg.pooling_kernel_size,
        max_soft_tokens: cfg.max_soft_tokens,
    };
    // The identical call the request path budgeted with, on the real shape instead of the declared
    // one, so "what this payload costs" is computed by one function and not two.
    let real_tokens = geometry
        .sequence_tokens(&MediaKind::sized_image(real_width, real_height))
        .map_err(|e| invalid_payload(e.to_string()))?;
    if real_tokens > item.admitted_tokens {
        let (declared_width, declared_height) = declared_image_size(item);
        return Err(invalid_payload(format!(
            "the image payload's header declares {real_width}x{real_height}, which needs \
             {real_tokens} ids under this model's aspect-ratio-preserving rule, but it was \
             admitted for {} on a declared size of {}x{}. Declare the real dimensions.",
            item.admitted_tokens,
            declared_width.map_or_else(|| "?".to_string(), |v| v.to_string()),
            declared_height.map_or_else(|| "?".to_string(), |v| v.to_string()),
        )));
    }

    // Step 2: only now are any pixels read.
    // `ImageConfig` is `Copy`, so the worker gets its own and borrows nothing from this frame.
    let cfg = *cfg;
    let prepared = guarded_decode("image", &item.data, move |bytes| {
        gemma2_image::preprocess_image(bytes, &cfg)
    })
    .map_err(|e| invalid_payload(format!("Failed to preprocess the image: {e}")))?;

    let input_ids = tokens.image_input_ids(prepared.n_soft_tokens);
    let attention_mask = vec![1_i64; input_ids.len()];

    if input_ids.len() > item.admitted_tokens {
        // Unreachable: the header check above priced the same shape with the same function, and
        // the decoder cannot produce dimensions its own header did not declare. Kept because a
        // silent disagreement between the two would be a mis-spliced sequence, not a crash.
        let (declared_width, declared_height) = declared_image_size(item);
        return Err(invalid_payload(format!(
            "the image payload decodes to {}x{}, which resizes to {}x{} — a {}x{} patch grid, {} \
             patches padded to {}, {} soft tokens, {} ids — but it was admitted for {} on a \
             declared size of {}x{}. Declare the real dimensions.",
            prepared.source_width,
            prepared.source_height,
            prepared.resized_width,
            prepared.resized_height,
            prepared.grid_cols,
            prepared.grid_rows,
            prepared.n_real_patches,
            prepared.n_patches,
            prepared.n_soft_tokens,
            input_ids.len(),
            item.admitted_tokens,
            declared_width.map_or_else(|| "?".to_string(), |v| v.to_string()),
            declared_height.map_or_else(|| "?".to_string(), |v| v.to_string()),
        )));
    }

    Ok(Gemma2ImageInputs {
        input_ids,
        attention_mask,
        pixel_values: prepared.pixel_values,
        position_ids: prepared.position_ids,
        n_patches: prepared.n_patches,
        n_soft_tokens: prepared.n_soft_tokens,
    })
}

/// Decode one audio payload into graph inputs.
///
/// Unlike an image, the token count follows from the payload's real length, which may be shorter
/// *or longer* than the duration the client declared and was charged for. Longer is refused: the
/// request would otherwise be served at a size that was never admitted against
/// `--max-batch-tokens`.
pub fn prepare_audio(item: &MediaItem, tokens: &MediaTokens) -> Result<AudioInputs, BackendError> {
    // Step 1: price the clip against its own header, before a sample buffer exists.
    //
    // The declared duration a client was charged for may be a lie, and the check for that used to
    // run *after* `log_mel` had FFT'd and mel-projected every frame of the real clip: a payload at
    // the 32 MiB ceiling is ~1048 s of 16 kHz audio, 104_857 frames, about 3.4 billion
    // multiply-accumulates, all of it spent on the one backend thread before the refusal. The WAV
    // header carries the sample count, so the same refusal is reachable for the cost of parsing 44
    // bytes. `probe_wav` also checks the sample rate here rather than inside `log_mel`.
    let probe = audio::probe_wav(&item.data)
        .map_err(|e| invalid_payload(format!("Failed to read the audio header: {e}")))?;
    let declared_tokens = usize::try_from(text_embeddings_backend_core::audio_tokens_for_frames(
        text_embeddings_backend_core::audio_frames_for_samples(probe.n_samples),
    ))
    .unwrap_or(usize::MAX)
    .saturating_add(tokens.wrapper_len());
    if declared_tokens > item.admitted_tokens {
        let declared = declared_duration_ms(item);
        return Err(invalid_payload(format!(
            "the audio payload's header declares {} samples at {} Hz, which needs {} ids, but it \
             was admitted for {} on a declared duration of {declared} ms. Declare the real \
             duration.",
            probe.n_samples, probe.sample_rate, declared_tokens, item.admitted_tokens,
        )));
    }

    // Step 2: only now are any samples read.
    let (features, features_mask, n_frames, n_samples, sample_rate) =
        guarded_decode("audio", &item.data, |bytes| {
            let waveform = audio::decode_wav(bytes)?;
            let (features, mask, n_frames) =
                audio::log_mel(&waveform.samples, waveform.sample_rate)?;
            Ok::<_, audio::AudioError>((
                features,
                mask,
                n_frames,
                waveform.samples.len(),
                waveform.sample_rate,
            ))
        })
        .map_err(|e| invalid_payload(format!("Failed to decode the audio clip: {e}")))?;

    let n_audio_tokens = usize::try_from(text_embeddings_backend_core::audio_tokens_for_frames(
        n_frames as u64,
    ))
    .unwrap_or(usize::MAX);
    let input_ids = tokens.audio_input_ids(n_audio_tokens);
    let attention_mask = vec![1_i64; input_ids.len()];

    if input_ids.len() > item.admitted_tokens {
        // Reachable only if the header understated the data it was followed by, which `hound`
        // refuses on its own (the sample iterator stops at the declared count), so this is the
        // same belt-and-braces check the image path keeps.
        let declared = declared_duration_ms(item);
        return Err(invalid_payload(format!(
            "the audio payload decodes to {n_samples} samples at {sample_rate} Hz, which needs {} \
             tokens, but it was admitted for {} on a declared duration of {declared} ms. Declare \
             the real duration.",
            input_ids.len(),
            item.admitted_tokens,
        )));
    }

    Ok(AudioInputs {
        input_ids,
        attention_mask,
        features,
        features_mask,
        n_frames,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TextConfig;
    use text_embeddings_backend_core::{
        MediaDeclaration, WRAPPER_TOKENS_PLAIN, WRAPPER_TOKENS_WITH_EMBED,
    };

    /// The verified OmniDeBERTa 100M layout. Written once, here, as a *test* constant: nothing in
    /// the shipping path may contain these numbers.
    const OMNI_IDS: MediaTokens = MediaTokens::OmniDeberta(OmniDebertaTokens {
        bos: 1,
        eos: 2,
        embed: 128_009,
        boi: 128_001,
        eoi: 128_002,
        image_patch: 128_011,
        boa: 128_003,
        eoa: 128_004,
        audio_frame: 128_012,
    });

    /// The verified `google/embeddinggemma-2` layout, likewise a test-only constant.
    const GEMMA_IDS: MediaTokens = MediaTokens::EmbeddingGemma2(Gemma2Tokens {
        bos: 2,
        eos: 1,
        boi: 255_999,
        eoi: 258_882,
        image: 258_880,
        boa: 256_000,
        eoa: 258_883,
        audio: 258_881,
    });

    const OMNI_GEOMETRY: MediaGeometry = MediaGeometry::OmniDeberta {
        image_size: 256,
        patch_size: 16,
    };
    const GEMMA_GEOMETRY: MediaGeometry = MediaGeometry::EmbeddingGemma2 {
        patch_size: 16,
        pooling_kernel_size: 3,
        max_soft_tokens: 280,
    };

    // ---- placeholder layouts ------------------------------------------------------------------

    #[test]
    fn the_omnideberta_image_layout_is_261_ids() {
        let ids = OMNI_IDS.image_input_ids(256);
        assert_eq!(ids.len(), 261);
        assert_eq!(&ids[..3], &[1, 128_009, 128_001]);
        assert_eq!(&ids[259..], &[128_002, 2]);
        assert!(ids[3..259].iter().all(|&t| t == 128_011));
    }

    #[test]
    fn the_omnideberta_audio_layout_is_55_ids() {
        let ids = OMNI_IDS.audio_input_ids(50);
        assert_eq!(ids.len(), 55);
        assert_eq!(&ids[..3], &[1, 128_009, 128_003]);
        assert_eq!(&ids[53..], &[128_004, 2]);
        assert!(ids[3..53].iter().all(|&t| t == 128_012));
    }

    /// The exact 264-id run the real `EmbeddingGemma2Processor` produces for the fixture image:
    /// `[2] [255999] [258880]*260 [258882] [1]`.
    #[test]
    fn the_gemma_image_layout_is_264_ids() {
        let ids = GEMMA_IDS.image_input_ids(260);
        assert_eq!(ids.len(), 264);
        assert_eq!(&ids[..2], &[2, 255_999]);
        assert_eq!(&ids[262..], &[258_882, 1]);
        assert!(ids[2..262].iter().all(|&t| t == 258_880));
    }

    /// And the 54-id run for the fixture clip: `[2] [256000] [258881]*50 [258883] [1]`.
    #[test]
    fn the_gemma_audio_layout_is_54_ids() {
        let ids = GEMMA_IDS.audio_input_ids(50);
        assert_eq!(ids.len(), 54);
        assert_eq!(&ids[..2], &[2, 256_000]);
        assert_eq!(&ids[52..], &[258_883, 1]);
        assert!(ids[2..52].iter().all(|&t| t == 258_881));
    }

    /// The framing length is a property of the layout, and matches what the budget charges.
    #[test]
    fn the_wrapper_length_matches_the_geometry_at_any_run_length() {
        for n in [0usize, 1, 50, 256, 260, 1_000] {
            assert_eq!(
                OMNI_IDS.image_input_ids(n).len(),
                n + OMNI_GEOMETRY.wrapper_tokens()
            );
            assert_eq!(
                OMNI_IDS.audio_input_ids(n).len(),
                n + WRAPPER_TOKENS_WITH_EMBED
            );
            assert_eq!(
                GEMMA_IDS.image_input_ids(n).len(),
                n + GEMMA_GEOMETRY.wrapper_tokens()
            );
            assert_eq!(GEMMA_IDS.audio_input_ids(n).len(), n + WRAPPER_TOKENS_PLAIN);
        }
    }

    // ---- id resolution ------------------------------------------------------------------------

    /// Two sources that disagree is a start-up failure, not a preference order.
    #[test]
    fn disagreeing_sources_refuse_to_start() {
        let clash = Resolution {
            from_config: Some(128_011),
            from_tokenizer: Some(128_012),
        };
        let err = clash.resolve("image_token").expect_err("must not resolve");
        assert!(matches!(err, BackendError::Start(_)));
        let message = err.to_string();
        assert!(
            message.contains("128011") && message.contains("128012"),
            "{message}"
        );
    }

    #[test]
    fn either_source_alone_resolves() {
        let resolved = |from_config, from_tokenizer| {
            Resolution {
                from_config,
                from_tokenizer,
            }
            .resolve("x")
            .ok()
        };
        assert_eq!(resolved(Some(7), None), Some(7));
        assert_eq!(resolved(None, Some(9)), Some(9));
        assert_eq!(resolved(Some(9), Some(9)), Some(9));
    }

    #[test]
    fn no_source_at_all_refuses_to_start() {
        assert!(matches!(
            Resolution {
                from_config: None,
                from_tokenizer: None
            }
            .resolve("image_token"),
            Err(BackendError::Start(_))
        ));
    }

    fn scratch_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tei-ort-media-tokens-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    /// Resolution reads the real files, with the real `model_specific_special_tokens` ->
    /// `tokenizer.json` indirection, and lands on the verified OmniDeBERTa ids.
    #[test]
    fn omnideberta_tokens_resolve_from_a_model_directory() {
        let dir = scratch_dir("omni");

        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{
                "bos_token": "[CLS]",
                "eos_token": "[SEP]",
                "model_specific_special_tokens": {
                    "embed_token": "[EMBED]",
                    "boi_token": "[IMG]",
                    "eoi_token": "[/IMG]",
                    "image_token": "[IMG_PATCH]",
                    "boa_token": "[AUD]",
                    "eoa_token": "[/AUD]",
                    "audio_token": "[AUD_FRAME]"
                }
            }"#,
        )
        .expect("write tokenizer_config.json");
        std::fs::write(
            dir.join("tokenizer.json"),
            r#"{"added_tokens": [
                {"id": 1, "content": "[CLS]"},
                {"id": 2, "content": "[SEP]"},
                {"id": 128001, "content": "[IMG]"},
                {"id": 128002, "content": "[/IMG]"},
                {"id": 128003, "content": "[AUD]"},
                {"id": 128004, "content": "[/AUD]"},
                {"id": 128009, "content": "[EMBED]"},
                {"id": 128011, "content": "[IMG_PATCH]"},
                {"id": 128012, "content": "[AUD_FRAME]"}
            ]}"#,
        )
        .expect("write tokenizer.json");

        // Config carries no ids: the tokenizer is the only source here.
        let resolved =
            MediaTokens::resolve(&dir, &Config::default(), &OMNI_GEOMETRY).expect("resolves");
        assert_eq!(resolved, OMNI_IDS);

        // And with config.json agreeing, it still resolves to the same thing.
        let config = Config {
            bos_token_id: Some(1),
            eos_token_id: Some(2),
            embed_token_id: Some(128_009),
            boi_token_id: Some(128_001),
            eoi_token_id: Some(128_002),
            image_token_id: Some(128_011),
            boa_token_id: Some(128_003),
            eoa_token_id: Some(128_004),
            audio_token_id: Some(128_012),
            ..Config::default()
        };
        assert_eq!(
            MediaTokens::resolve(&dir, &config, &OMNI_GEOMETRY).expect("resolves"),
            OMNI_IDS
        );

        // One disagreement is enough to refuse.
        let clash = Config {
            image_token_id: Some(128_012),
            ..config
        };
        assert!(matches!(
            MediaTokens::resolve(&dir, &clash, &OMNI_GEOMETRY),
            Err(BackendError::Start(_))
        ));

        std::fs::remove_dir_all(&dir).ok();
    }

    /// The Gemma layout resolves from the *same* machinery, including the two wrinkles this
    /// checkpoint has: `bos`/`eos` live under `text_config`, and the end-of-audio id is spelled
    /// `eoa_token_index` rather than `eoa_token_id`.
    #[test]
    fn gemma_tokens_resolve_from_a_model_directory() {
        let dir = scratch_dir("gemma");

        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "model_specific_special_tokens": {
                    "boi_token": "<|image>",
                    "eoi_token": "<image|>",
                    "image_token": "<|image|>",
                    "boa_token": "<|audio>",
                    "eoa_token": "<audio|>",
                    "audio_token": "<|audio|>"
                }
            }"#,
        )
        .expect("write tokenizer_config.json");
        std::fs::write(
            dir.join("tokenizer.json"),
            r#"{"added_tokens": [
                {"id": 1, "content": "<eos>"},
                {"id": 2, "content": "<bos>"},
                {"id": 255999, "content": "<|image>"},
                {"id": 256000, "content": "<|audio>"},
                {"id": 258880, "content": "<|image|>"},
                {"id": 258881, "content": "<|audio|>"},
                {"id": 258882, "content": "<image|>"},
                {"id": 258883, "content": "<audio|>"}
            ]}"#,
        )
        .expect("write tokenizer.json");

        // Tokenizer alone.
        assert_eq!(
            MediaTokens::resolve(&dir, &Config::default(), &GEMMA_GEOMETRY).expect("resolves"),
            GEMMA_IDS
        );

        // With `config.json` agreeing, through the nested and oddly-spelled fields.
        let config = Config {
            text_config: Some(TextConfig {
                bos_token_id: Some(2),
                eos_token_id: Some(1),
                pad_token_id: Some(0),
            }),
            boi_token_id: Some(255_999),
            eoi_token_id: Some(258_882),
            image_token_id: Some(258_880),
            boa_token_id: Some(256_000),
            eoa_token_index: Some(258_883),
            audio_token_id: Some(258_881),
            ..Config::default()
        };
        assert_eq!(
            MediaTokens::resolve(&dir, &config, &GEMMA_GEOMETRY).expect("resolves"),
            GEMMA_IDS
        );

        // The Gemma layout must NOT require an `[EMBED]` marker: this checkpoint has none, and
        // demanding one would make the model fail to start on a token its prompt never contains.
        assert!(
            MediaTokens::resolve(&dir, &config, &OMNI_GEOMETRY).is_err(),
            "the OmniDeBERTa layout needs an embed_token that this directory does not have"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    // ---- admission re-checks at use -------------------------------------------------------------

    fn wav_bytes(n_samples: usize) -> Vec<u8> {
        let mut bytes = Vec::new();
        {
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: 16_000,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let cursor = std::io::Cursor::new(&mut bytes);
            let mut writer = hound::WavWriter::new(cursor, spec).expect("writer");
            for _ in 0..n_samples {
                writer.write_sample(0i16).expect("write");
            }
            writer.finalize().expect("finalize");
        }
        bytes
    }

    /// A lying duration declaration is refused rather than served at an unadmitted size.
    #[test]
    fn an_understated_audio_duration_is_refused() {
        let bytes = wav_bytes(32_000);

        let honest = MediaItem::new(
            MediaDeclaration::audio(2_000, bytes.len()),
            &OMNI_GEOMETRY,
            "audio/wav".to_string(),
            bytes.clone(),
        )
        .expect("budgetable");
        let prepared = prepare_audio(&honest, &OMNI_IDS).expect("honest declaration is served");
        assert_eq!(prepared.input_ids.len(), 55);
        assert_eq!(prepared.n_frames, 199);
        assert_eq!(prepared.features.len(), 199 * audio::FEATURE_SIZE);
        assert_eq!(prepared.features_mask.len(), 199);

        let liar = MediaItem::new(
            MediaDeclaration::audio(100, bytes.len()),
            &OMNI_GEOMETRY,
            "audio/wav".to_string(),
            bytes,
        )
        .expect("budgetable");
        let err = prepare_audio(&liar, &OMNI_IDS).expect_err("understated duration is refused");
        // A client error, not a backend failure: this is a 422, not a 424.
        assert!(matches!(err, BackendError::InvalidMediaPayload(_)), "{err}");
        assert!(err.to_string().contains("admitted for"), "{err}");
        // And it is refused from the header, before the log-mel front end runs over the clip.
        assert!(err.to_string().contains("header declares"), "{err}");
    }

    /// The same clip under the Gemma layout: identical features, one id shorter.
    #[test]
    fn the_same_clip_is_54_ids_under_the_gemma_layout() {
        let bytes = wav_bytes(32_000);
        let item = MediaItem::new(
            MediaDeclaration::audio(2_000, bytes.len()),
            &GEMMA_GEOMETRY,
            "audio/wav".to_string(),
            bytes,
        )
        .expect("budgetable");
        let prepared = prepare_audio(&item, &GEMMA_IDS).expect("served");
        assert_eq!(prepared.input_ids.len(), 54);
        assert_eq!(prepared.n_frames, 199);
        assert_eq!(prepared.features.len(), 199 * audio::FEATURE_SIZE);
        assert_eq!(item.admitted_tokens, 54);
    }

    /// Over-declaring is fine — the client simply paid for more than it used.
    #[test]
    fn an_overstated_audio_duration_is_served() {
        let bytes = wav_bytes(16_000);
        let item = MediaItem::new(
            MediaDeclaration::audio(5_000, bytes.len()),
            &OMNI_GEOMETRY,
            "audio/wav".to_string(),
            bytes,
        )
        .expect("budgetable");
        let prepared = prepare_audio(&item, &OMNI_IDS).expect("served");
        assert!(prepared.input_ids.len() < item.admitted_tokens);
    }

    /// A 256x256 PNG encoded in memory, so the image paths can be exercised without a fixture.
    fn png_bytes(width: u32, height: u32) -> Vec<u8> {
        // `image` names the sibling module here, so the crate needs its absolute path.
        let mut buffer = ::image::RgbImage::new(width, height);
        for (x, y, pixel) in buffer.enumerate_pixels_mut() {
            *pixel = ::image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8]);
        }
        let mut bytes = std::io::Cursor::new(Vec::new());
        ::image::DynamicImage::ImageRgb8(buffer)
            .write_to(&mut bytes, ::image::ImageFormat::Png)
            .expect("encode png");
        bytes.into_inner()
    }

    /// An image declared smaller than it is wants more soft tokens than it was admitted for, and
    /// is refused — the image analogue of the understated audio duration, and the reason the
    /// Gemma budget can stay exact without trusting the client.
    #[test]
    fn an_understated_image_size_is_refused() {
        let bytes = png_bytes(384, 256);
        let cfg = gemma2_image::ImageConfig::default();

        let honest = MediaItem::new(
            MediaDeclaration::sized_image(384, 256, bytes.len()),
            &GEMMA_GEOMETRY,
            "image/png".to_string(),
            bytes.clone(),
        )
        .expect("budgetable");
        let prepared =
            prepare_gemma2_image(&honest, &GEMMA_IDS, &cfg).expect("honest declaration is served");
        assert_eq!(prepared.n_soft_tokens, 260);
        assert_eq!(prepared.input_ids.len(), 264);
        assert_eq!(honest.admitted_tokens, 264);
        assert_eq!(prepared.n_patches, 2520);
        assert_eq!(prepared.pixel_values.len(), 2520 * 768);
        assert_eq!(prepared.position_ids.len(), 2520 * 2);

        // Declared square (256 soft tokens, 260 ids) but really 384x256 (260 soft tokens, 264).
        let liar = MediaItem::new(
            MediaDeclaration::sized_image(512, 512, bytes.len()),
            &GEMMA_GEOMETRY,
            "image/png".to_string(),
            bytes,
        )
        .expect("budgetable");
        assert_eq!(liar.admitted_tokens, 260);
        let err =
            prepare_gemma2_image(&liar, &GEMMA_IDS, &cfg).expect_err("understated size is refused");
        // A client error, not a backend failure: this is a 422, not a 424.
        assert!(matches!(err, BackendError::InvalidMediaPayload(_)), "{err}");
        assert!(err.to_string().contains("admitted for 260"), "{err}");
        assert!(err.to_string().contains("384x256"), "{err}");
        // And it is refused from the header, before the resize and patchify run.
        assert!(err.to_string().contains("header declares"), "{err}");
    }

    /// Over-declaring an image is served, exactly like over-declaring a duration.
    #[test]
    fn an_overstated_image_size_is_served() {
        let bytes = png_bytes(384, 256);
        let item = MediaItem::new(
            // A 1x100000 declaration costs the full 280-token cap.
            MediaDeclaration::sized_image(1, 100_000, bytes.len()),
            &GEMMA_GEOMETRY,
            "image/png".to_string(),
            bytes,
        )
        .expect("budgetable");
        assert_eq!(item.admitted_tokens, 284);
        let prepared =
            prepare_gemma2_image(&item, &GEMMA_IDS, &gemma2_image::ImageConfig::default())
                .expect("served");
        assert!(prepared.input_ids.len() < item.admitted_tokens);
        assert_eq!(prepared.n_soft_tokens, 260);
    }

    /// The OmniDeBERTa image path ignores the declaration entirely, because its count cannot
    /// depend on it — the same payload declared at two different sizes produces the same run.
    #[test]
    fn the_omnideberta_image_path_ignores_the_declaration() {
        let bytes = png_bytes(123, 456);
        let a = MediaItem::new(
            MediaDeclaration::image(bytes.len()),
            &OMNI_GEOMETRY,
            "image/png".to_string(),
            bytes.clone(),
        )
        .expect("budgetable");
        let b = MediaItem::new(
            MediaDeclaration::sized_image(4_000, 3_000, bytes.len()),
            &OMNI_GEOMETRY,
            "image/png".to_string(),
            bytes,
        )
        .expect("budgetable");
        assert_eq!(a.admitted_tokens, b.admitted_tokens);
        let pa = prepare_image(&a, &OMNI_IDS).expect("served");
        let pb = prepare_image(&b, &OMNI_IDS).expect("served");
        assert_eq!(pa.input_ids.len(), 261);
        assert_eq!(pa.input_ids, pb.input_ids);
        assert_eq!(pa.pixel_values.len(), 3 * 256 * 256);
    }

    // ---- hostile payloads --------------------------------------------------------------------
    //
    // Every case below is a refusal, and the thing being asserted is as much *which* refusal as
    // that there is one: `BackendError::InvalidMediaPayload` is the variant the router maps to
    // `422 Unprocessable Entity`, and `BackendError::Inference` — what all of these returned before
    // — is the one it maps to `424 Failed Dependency`. A 424 tells a caller to retry a request
    // that can never succeed as sent.

    /// A PNG whose `IHDR` claims `w x h` and whose `IDAT` is a few bytes of nothing.
    ///
    /// The real shape of a decompression bomb: nothing has to encode the pixels, so the file is
    /// under 100 bytes for any dimensions the header's `u32` fields can hold. A limit that fires
    /// only once the decoder asks for memory is a limit on how much memory this is *allowed* to
    /// waste; the limits here fire on the header, so none is asked for.
    fn png_claiming(w: u32, h: u32) -> Vec<u8> {
        fn crc32(bytes: &[u8]) -> u32 {
            let mut c = 0xFFFF_FFFFu32;
            for &b in bytes {
                c ^= u32::from(b);
                for _ in 0..8 {
                    c = if c & 1 != 0 {
                        0xEDB8_8320 ^ (c >> 1)
                    } else {
                        c >> 1
                    };
                }
            }
            c ^ 0xFFFF_FFFF
        }
        fn chunk(tag: &[u8; 4], data: &[u8]) -> Vec<u8> {
            let mut framed = tag.to_vec();
            framed.extend_from_slice(data);
            let mut out = (data.len() as u32).to_be_bytes().to_vec();
            out.extend_from_slice(&framed);
            out.extend_from_slice(&crc32(&framed).to_be_bytes());
            out
        }
        let mut ihdr = w.to_be_bytes().to_vec();
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit truecolour, no interlace
        let mut out = vec![0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1A, b'\n'];
        out.extend_from_slice(&chunk(b"IHDR", &ihdr));
        out.extend_from_slice(&chunk(
            b"IDAT",
            &[0x78, 0x9C, 0x63, 0x60, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01],
        ));
        out.extend_from_slice(&chunk(b"IEND", &[]));
        out
    }

    /// A WAV header with hand-chosen fields, so a crafted one can declare things `hound::WavWriter`
    /// would never write.
    fn wav_header(channels: u16, sample_rate: u32, bits: u16, data_len: u32) -> Vec<u8> {
        let block_align = channels * (bits / 8);
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&(36u32.wrapping_add(data_len)).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes()); // PCMWAVEFORMAT
        out.extend_from_slice(&1u16.to_le_bytes()); // WAVE_FORMAT_PCM
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&(sample_rate * u32::from(block_align)).to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        out
    }

    fn omni_image_item(bytes: Vec<u8>) -> MediaItem {
        MediaItem::new(
            MediaDeclaration::image(bytes.len()),
            &OMNI_GEOMETRY,
            "image/png".to_string(),
            bytes,
        )
        .expect("budgetable")
    }

    fn audio_item(duration_ms: u64, bytes: Vec<u8>) -> MediaItem {
        MediaItem::new(
            MediaDeclaration::audio(duration_ms, bytes.len()),
            &OMNI_GEOMETRY,
            "audio/wav".to_string(),
            bytes,
        )
        .expect("budgetable")
    }

    /// The demonstrated bomb: 12000x12000 is 412 MiB of RGB8 and it used to be served `200 OK`.
    #[test]
    fn a_decompression_bomb_is_refused_as_a_client_error() {
        let bomb = png_claiming(12_000, 12_000);
        assert!(bomb.len() < 200, "{} bytes is not a bomb", bomb.len());

        let err = prepare_image(&omni_image_item(bomb.clone()), &OMNI_IDS)
            .expect_err("a 144 Mpx payload is refused");
        assert!(matches!(err, BackendError::InvalidMediaPayload(_)), "{err}");
        assert!(err.to_string().contains("144000000 pixels"), "{err}");

        // The same payload through the other pipeline, which prices it from the header first.
        let item = MediaItem::new(
            MediaDeclaration::sized_image(12_000, 12_000, bomb.len()),
            &GEMMA_GEOMETRY,
            "image/png".to_string(),
            bomb,
        )
        .expect("budgetable");
        let err = prepare_gemma2_image(&item, &GEMMA_IDS, &gemma2_image::ImageConfig::default())
            .expect_err("a 144 Mpx payload is refused");
        assert!(matches!(err, BackendError::InvalidMediaPayload(_)), "{err}");
    }

    /// The one the pixel ceiling does not catch, and the reason `MAX_MEDIA_IMAGE_SIDE` exists.
    ///
    /// `1 x 4_000_000` is 4 Mpx — under any pixel ceiling worth setting, and under `image`'s own
    /// 512 MiB `max_alloc` — but the resize's first pass allocates `source_height * 256 * 3` for
    /// OmniDeBERTa, which is 3.07 GB. Measured against the unmodified server from a 15.6 KiB
    /// payload: `200 OK`, 34.4 s, peak RSS +3024 MB. It scales linearly in the declared height.
    #[test]
    fn a_tall_strip_is_refused_before_the_resize_allocates() {
        let strip = png_claiming(1, 4_000_000);
        let err = prepare_image(&omni_image_item(strip.clone()), &OMNI_IDS)
            .expect_err("a 4-million-pixel-tall strip is refused");
        assert!(matches!(err, BackendError::InvalidMediaPayload(_)), "{err}");
        assert!(err.to_string().contains("16383"), "{err}");

        let item = MediaItem::new(
            MediaDeclaration::sized_image(1, 4_000_000, strip.len()),
            &GEMMA_GEOMETRY,
            "image/png".to_string(),
            strip,
        )
        .expect("budgetable");
        let err = prepare_gemma2_image(&item, &GEMMA_IDS, &gemma2_image::ImageConfig::default())
            .expect_err("a 4-million-pixel-tall strip is refused");
        assert!(matches!(err, BackendError::InvalidMediaPayload(_)), "{err}");
    }

    /// Both legitimate extremes of the fixture set still decode: nothing in the ceilings touches a
    /// real geometry. `1000x50` is the widest test geometry and `1920x1280` the largest.
    #[test]
    fn the_real_geometries_are_all_still_served() {
        let cfg = gemma2_image::ImageConfig::default();
        for (w, h) in [
            (384u32, 256u32),
            (256, 384),
            (640, 480),
            (100, 100),
            (513, 97),
            (1024, 768),
            (1000, 50),
            (300, 900),
            (512, 512),
            (40, 30),
            (1920, 1280),
        ] {
            let bytes = png_bytes(w, h);
            prepare_image(&omni_image_item(bytes.clone()), &OMNI_IDS)
                .unwrap_or_else(|e| panic!("omnideberta {w}x{h}: {e}"));

            let item = MediaItem::new(
                MediaDeclaration::sized_image(w, h, bytes.len()),
                &GEMMA_GEOMETRY,
                "image/png".to_string(),
                bytes,
            )
            .expect("budgetable");
            prepare_gemma2_image(&item, &GEMMA_IDS, &cfg)
                .unwrap_or_else(|e| panic!("gemma2 {w}x{h}: {e}"));
        }
    }

    /// A side one pixel over the ceiling is refused and one pixel under it is served, so the
    /// boundary is where it is documented to be rather than approximately there.
    #[test]
    fn the_side_ceiling_is_exact() {
        use text_embeddings_backend_core::MAX_MEDIA_IMAGE_SIDE;
        let over = png_claiming(MAX_MEDIA_IMAGE_SIDE + 1, 4);
        assert!(prepare_image(&omni_image_item(over), &OMNI_IDS).is_err());
        // At the ceiling the header passes; the payload is still a truncated IDAT, so what comes
        // back is a decode failure rather than a limit refusal — which is the point: the limit is
        // no longer the thing stopping it.
        let at = png_claiming(MAX_MEDIA_IMAGE_SIDE, 4);
        let err = prepare_image(&omni_image_item(at), &OMNI_IDS).expect_err("truncated IDAT");
        assert!(err.to_string().contains("image decode failed"), "{err}");
    }

    #[test]
    fn a_truncated_png_is_a_client_error() {
        let bytes = png_bytes(64, 64);
        let cut = bytes[..bytes.len() / 3].to_vec();
        let err = prepare_image(&omni_image_item(cut), &OMNI_IDS).expect_err("truncated");
        assert!(matches!(err, BackendError::InvalidMediaPayload(_)), "{err}");
        assert!(err.to_string().contains("image decode failed"), "{err}");
    }

    #[test]
    fn wrong_magic_bytes_are_a_client_error() {
        let mut bytes = png_bytes(16, 16);
        bytes[..8].copy_from_slice(b"NOTAPNG!");
        let err = prepare_image(&omni_image_item(bytes), &OMNI_IDS).expect_err("wrong magic");
        assert!(matches!(err, BackendError::InvalidMediaPayload(_)), "{err}");
    }

    #[test]
    fn a_malformed_png_header_is_a_client_error() {
        // A valid signature followed by a chunk length that is not a chunk.
        let mut bytes = vec![0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1A, b'\n'];
        bytes.extend_from_slice(&[0xFF; 32]);
        let err = prepare_image(&omni_image_item(bytes), &OMNI_IDS).expect_err("malformed header");
        assert!(matches!(err, BackendError::InvalidMediaPayload(_)), "{err}");
    }

    /// A WAV whose `data` chunk declares 4 GiB with eight bytes behind it.
    ///
    /// The thing being checked is that nothing sizes an allocation from the declared count.
    /// `hound` computes `num_samples = data_len / bytes_per_sample` from the header and its sample
    /// iterator reports that as an exact `size_hint`, so `collect::<Result<Vec<_>, _>>()` looked
    /// like it would reserve two billion samples. It does not: collecting into a `Result` goes
    /// through an adapter whose `size_hint` lower bound is zero, so the `Vec` grows geometrically
    /// and stops at the short read. Verified rather than assumed — and this payload is now refused
    /// from the header anyway, because 2.1 billion samples is not 1000 ms of audio.
    #[test]
    fn a_wav_declaring_four_gibibytes_of_samples_is_refused_from_its_header() {
        let mut bytes = wav_header(1, 16_000, 16, 0xFFFF_FFF0);
        bytes.extend_from_slice(&[1, 0, 1, 0, 1, 0, 1, 0]);

        let probe = audio::probe_wav(&bytes).expect("the header parses");
        assert_eq!(probe.n_samples, 0xFFFF_FFF0 / 2);

        let err = prepare_audio(&audio_item(1_000, bytes), &OMNI_IDS).expect_err("refused");
        assert!(matches!(err, BackendError::InvalidMediaPayload(_)), "{err}");
        assert!(err.to_string().contains("header declares"), "{err}");
    }

    /// The same lie, declared honestly: the clip is still refused, now by the budget, because
    /// 2.1 billion samples cannot fit in any `--max-batch-tokens`.
    #[test]
    fn a_wav_declaring_four_gibibytes_cannot_be_declared_honestly_either() {
        use text_embeddings_backend_core::{media_token_budget, DEFAULT_MAX_MEDIA_PAYLOAD_BYTES};
        let declaration = MediaDeclaration::audio(0xFFFF_FFF0 / 2 / 16, 52);
        assert!(media_token_budget(
            &[declaration],
            &OMNI_GEOMETRY,
            2048,
            DEFAULT_MAX_MEDIA_PAYLOAD_BYTES
        )
        .is_err());
    }

    /// A `data` chunk that is shorter than the file claims: refused on the short read, with no
    /// allocation sized from the claim.
    #[test]
    fn a_wav_with_a_short_data_chunk_is_a_client_error() {
        let mut bytes = wav_header(1, 16_000, 16, 64_000);
        bytes.extend_from_slice(&[0u8; 200]);
        let err = prepare_audio(&audio_item(2_000, bytes), &OMNI_IDS).expect_err("short read");
        assert!(matches!(err, BackendError::InvalidMediaPayload(_)), "{err}");
    }

    /// An absurd channel count is refused rather than being downmixed.
    #[test]
    fn a_wav_declaring_thousands_of_channels_is_refused() {
        let channels = 32_767u16;
        let mut bytes = wav_header(channels, 16_000, 16, u32::from(channels) * 2);
        bytes.extend_from_slice(&vec![0u8; channels as usize * 2]);
        let err = prepare_audio(&audio_item(1_000, bytes), &OMNI_IDS).expect_err("too many");
        assert!(matches!(err, BackendError::InvalidMediaPayload(_)), "{err}");
        assert!(err.to_string().contains("32767 channels"), "{err}");

        // A real multichannel layout still works: stereo downmixes as it always did.
        let mut stereo = wav_header(2, 16_000, 16, 4 * 32_000);
        stereo.extend_from_slice(&vec![0u8; 4 * 32_000]);
        prepare_audio(&audio_item(2_000, stereo), &OMNI_IDS).expect("stereo is served");
    }

    /// Wrong sample rate is refused from the header, not from inside the front end.
    #[test]
    fn a_wav_at_the_wrong_sample_rate_is_refused_from_its_header() {
        let mut bytes = wav_header(1, 44_100, 16, 64_000);
        bytes.extend_from_slice(&vec![0u8; 64_000]);
        let err = prepare_audio(&audio_item(2_000, bytes), &OMNI_IDS).expect_err("44.1 kHz");
        assert!(matches!(err, BackendError::InvalidMediaPayload(_)), "{err}");
        assert!(err.to_string().contains("16000 Hz"), "{err}");
    }

    #[test]
    fn a_truncated_wav_is_a_client_error() {
        let bytes = wav_bytes(32_000);
        let cut = bytes[..bytes.len() / 3].to_vec();
        let err = prepare_audio(&audio_item(2_000, cut), &OMNI_IDS).expect_err("truncated");
        assert!(matches!(err, BackendError::InvalidMediaPayload(_)), "{err}");
    }

    #[test]
    fn a_non_wav_payload_is_a_client_error() {
        let err = prepare_audio(&audio_item(1_000, b"RIFFnope".to_vec()), &OMNI_IDS)
            .expect_err("not a wav");
        assert!(matches!(err, BackendError::InvalidMediaPayload(_)), "{err}");
    }

    /// An image payload sent down the audio path, and the reverse: both are the client's problem.
    #[test]
    fn a_payload_of_the_wrong_kind_is_a_client_error() {
        let png = png_bytes(16, 16);
        let err = prepare_audio(&audio_item(1_000, png), &OMNI_IDS).expect_err("png is not a wav");
        assert!(matches!(err, BackendError::InvalidMediaPayload(_)), "{err}");

        let wav = wav_bytes(1_000);
        let err = prepare_image(&omni_image_item(wav), &OMNI_IDS).expect_err("wav is not an image");
        assert!(matches!(err, BackendError::InvalidMediaPayload(_)), "{err}");
    }
}
