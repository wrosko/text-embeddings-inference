use crate::ErrorType;
use serde::de::{SeqAccess, Visitor};
use serde::{de, Deserialize, Deserializer, Serialize};
use serde_json::json;
use std::fmt::Formatter;
#[cfg(test)]
use text_embeddings_backend::{
    media_token_budget, MediaBudgetError, DEFAULT_MAX_MEDIA_PAYLOAD_BYTES,
    MAX_MEDIA_ITEMS_PER_REQUEST,
};
use text_embeddings_backend::{MediaDeclaration, MediaKind};
use text_embeddings_core::tokenization::EncodingInput;
use utoipa::openapi::{RefOr, Schema};
use utoipa::ToSchema;

#[derive(Debug)]
pub(crate) enum Sequence {
    Single(String),
    Pair(String, String),
}

impl Sequence {
    pub(crate) fn count_chars(&self) -> usize {
        match self {
            Sequence::Single(s) => s.chars().count(),
            Sequence::Pair(s1, s2) => s1.chars().count() + s2.chars().count(),
        }
    }
}

impl From<Sequence> for EncodingInput {
    fn from(value: Sequence) -> Self {
        match value {
            Sequence::Single(s) => Self::Single(s),
            Sequence::Pair(s1, s2) => Self::Dual(s1, s2),
        }
    }
}

#[derive(Debug)]
pub(crate) enum PredictInput {
    Single(Sequence),
    Batch(Vec<Sequence>),
}

impl<'de> Deserialize<'de> for PredictInput {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Internal {
            Single(String),
            Multiple(Vec<String>),
        }

        struct PredictInputVisitor;

        impl<'de> Visitor<'de> for PredictInputVisitor {
            type Value = PredictInput;

            fn expecting(&self, formatter: &mut Formatter) -> std::fmt::Result {
                formatter.write_str(
                    "a string, \
                    a pair of strings [string, string] \
                    or a batch of mixed strings and pairs [[string], [string, string], ...]",
                )
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(PredictInput::Single(Sequence::Single(v.to_string())))
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let sequence_from_vec = |mut value: Vec<String>| {
                    // Validate that value is correct
                    match value.len() {
                        1 => Ok(Sequence::Single(value.pop().unwrap())),
                        2 => {
                            // Second element is last
                            let second = value.pop().unwrap();
                            let first = value.pop().unwrap();
                            Ok(Sequence::Pair(first, second))
                        }
                        // Sequence can only be a single string or a pair of strings
                        _ => Err(de::Error::invalid_length(value.len(), &self)),
                    }
                };

                // Get first element
                // This will determine if input is a batch or not
                let s = match seq
                    .next_element::<Internal>()?
                    .ok_or_else(|| de::Error::invalid_length(0, &self))?
                {
                    // Input is not a batch
                    // Return early
                    Internal::Single(value) => {
                        // Option get second element
                        let second = seq.next_element()?;

                        if seq.next_element::<String>()?.is_some() {
                            // Error as we do not accept > 2 elements
                            return Err(de::Error::invalid_length(3, &self));
                        }

                        if let Some(second) = second {
                            // Second element exists
                            // This is a pair
                            return Ok(PredictInput::Single(Sequence::Pair(value, second)));
                        } else {
                            // Second element does not exist
                            return Ok(PredictInput::Single(Sequence::Single(value)));
                        }
                    }
                    // Input is a batch
                    Internal::Multiple(value) => sequence_from_vec(value),
                }?;

                let mut batch = Vec::with_capacity(32);
                // Push first sequence
                batch.push(s);

                // Iterate on all sequences
                while let Some(value) = seq.next_element::<Vec<String>>()? {
                    // Validate sequence
                    let s = sequence_from_vec(value)?;
                    // Push to batch
                    batch.push(s);
                }
                Ok(PredictInput::Batch(batch))
            }
        }

        deserializer.deserialize_any(PredictInputVisitor)
    }
}

impl<'__s> ToSchema<'__s> for PredictInput {
    fn schema() -> (&'__s str, RefOr<Schema>) {
        (
            "PredictInput",
            utoipa::openapi::OneOfBuilder::new()
                .item(
                    utoipa::openapi::ObjectBuilder::new()
                        .schema_type(utoipa::openapi::SchemaType::String)
                        .description(Some("A single string")),
                )
                .item(
                    utoipa::openapi::ArrayBuilder::new()
                        .items(
                            utoipa::openapi::ObjectBuilder::new()
                                .schema_type(utoipa::openapi::SchemaType::String),
                        )
                        .description(Some("A pair of strings"))
                        .min_items(Some(2))
                        .max_items(Some(2)),
                )
                .item(
                    utoipa::openapi::ArrayBuilder::new().items(
                        utoipa::openapi::OneOfBuilder::new()
                            .item(
                                utoipa::openapi::ArrayBuilder::new()
                                    .items(
                                        utoipa::openapi::ObjectBuilder::new()
                                            .schema_type(utoipa::openapi::SchemaType::String),
                                    )
                                    .description(Some("A single string"))
                                    .min_items(Some(1))
                                    .max_items(Some(1)),
                            )
                            .item(
                                utoipa::openapi::ArrayBuilder::new()
                                    .items(
                                        utoipa::openapi::ObjectBuilder::new()
                                            .schema_type(utoipa::openapi::SchemaType::String),
                                    )
                                    .description(Some("A pair of strings"))
                                    .min_items(Some(2))
                                    .max_items(Some(2)),
                            )
                    ).description(Some("A batch")),
                )
                .description(Some(
                    "Model input. \
                Can be either a single string, a pair of strings or a batch of mixed single and pairs \
                of strings.",
                ))
                .example(Some(json!("What is Deep Learning?")))
                .into(),
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, ToSchema, Eq, Default)]
pub(crate) enum TruncationDirection {
    #[serde(alias = "left", alias = "Left")]
    Left,
    #[serde(alias = "right", alias = "Right")]
    #[default]
    Right,
}

impl From<TruncationDirection> for tokenizers::TruncationDirection {
    fn from(value: TruncationDirection) -> Self {
        match value {
            TruncationDirection::Left => Self::Left,
            TruncationDirection::Right => Self::Right,
        }
    }
}

#[derive(Deserialize, ToSchema)]
pub(crate) struct PredictRequest {
    pub inputs: PredictInput,
    /// Whether to truncate inputs that are longer than the maximum supported size. Defaults to
    /// the `--auto-truncate` value of the server, which is `true` unless changed.
    #[schema(example = "false", nullable = true)]
    pub truncate: Option<bool>,
    #[serde(default)]
    #[schema(default = "right", example = "right")]
    pub truncation_direction: TruncationDirection,
    #[serde(default)]
    #[schema(default = "false", example = "false")]
    pub raw_scores: bool,
}

#[derive(Serialize, ToSchema)]
pub(crate) struct Prediction {
    #[schema(example = "0.5")]
    pub score: f32,
    #[schema(example = "admiration")]
    pub label: String,
}

#[derive(Serialize, ToSchema)]
#[serde(untagged)]
pub(crate) enum PredictResponse {
    Single(Vec<Prediction>),
    Batch(Vec<Vec<Prediction>>),
}

#[derive(Deserialize, ToSchema)]
pub(crate) struct RerankRequest {
    #[schema(example = "What is Deep Learning?")]
    pub query: String,
    #[schema(example = json!(["Deep Learning is ..."]))]
    pub texts: Vec<String>,
    #[serde(default)]
    /// Whether to truncate inputs that are longer than the maximum supported size. Defaults to
    /// the `--auto-truncate` value of the server, which is `true` unless changed.
    #[schema(example = "false", nullable = true)]
    pub truncate: Option<bool>,
    #[serde(default)]
    #[schema(default = "right", example = "right")]
    pub truncation_direction: TruncationDirection,
    #[serde(default)]
    #[schema(default = "false", example = "false")]
    pub raw_scores: bool,
    #[serde(default)]
    #[schema(default = "false", example = "false")]
    pub return_text: bool,
}

#[derive(Serialize, ToSchema)]
pub(crate) struct Rank {
    #[schema(example = "0")]
    pub index: usize,
    #[schema(nullable = true, example = "Deep Learning is ...", default = "null")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[schema(example = "1.0")]
    pub score: f32,
}

#[derive(Serialize, ToSchema)]
pub(crate) struct RerankResponse(pub Vec<Rank>);

#[derive(Deserialize, ToSchema, Debug)]
#[serde(untagged)]
pub(crate) enum InputType {
    String(String),
    Ids(Vec<u32>),
}

impl InputType {
    pub(crate) fn count_chars(&self) -> usize {
        match self {
            InputType::String(s) => s.chars().count(),
            InputType::Ids(v) => v.len(),
        }
    }
}

impl From<InputType> for EncodingInput {
    fn from(value: InputType) -> Self {
        match value {
            InputType::String(s) => Self::Single(s),
            InputType::Ids(v) => Self::Ids(v),
        }
    }
}

#[derive(Deserialize, ToSchema)]
#[serde(untagged)]
pub(crate) enum Input {
    Single(InputType),
    Batch(Vec<InputType>),
}

#[derive(Deserialize, ToSchema, Default)]
#[serde(rename_all = "snake_case")]
pub(crate) enum EncodingFormat {
    #[default]
    Float,
    Base64,
}

#[derive(Deserialize, ToSchema)]
pub(crate) struct OpenAICompatRequest {
    pub input: Input,
    #[allow(dead_code)]
    #[schema(nullable = true, example = "null")]
    pub model: Option<String>,
    #[allow(dead_code)]
    #[schema(nullable = true, example = "null")]
    pub user: Option<String>,
    #[schema(default = "float", example = "float")]
    #[serde(default)]
    pub encoding_format: EncodingFormat,
    #[schema(default = "null", example = "null", nullable = true)]
    pub dimensions: Option<usize>,
}

#[derive(Serialize, ToSchema)]
#[serde(untagged)]
pub(crate) enum Embedding {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Serialize, ToSchema)]
pub(crate) struct OpenAICompatEmbedding {
    #[schema(example = "embedding")]
    pub object: &'static str,
    #[schema(example = json!([0.0, 1.0, 2.0]))]
    pub embedding: Embedding,
    #[schema(example = "0")]
    pub index: usize,
}

#[derive(Serialize, ToSchema)]
pub(crate) struct OpenAICompatUsage {
    #[schema(example = "512")]
    pub prompt_tokens: usize,
    #[schema(example = "512")]
    pub total_tokens: usize,
}

#[derive(Serialize, ToSchema)]
pub(crate) struct OpenAICompatResponse {
    #[schema(example = "list")]
    pub object: &'static str,
    pub data: Vec<OpenAICompatEmbedding>,
    #[schema(example = "thenlper/gte-base")]
    pub model: String,
    pub usage: OpenAICompatUsage,
}

#[derive(Deserialize, ToSchema)]
pub(crate) struct SimilarityInput {
    /// The string that you wish to compare the other strings with. This can be a phrase, sentence,
    /// or longer passage, depending on the model being used.
    #[schema(example = "What is Deep Learning?")]
    pub source_sentence: String,
    /// A list of strings which will be compared against the source_sentence.
    #[schema(example = json!(["What is Machine Learning?"]))]
    pub sentences: Vec<String>,
}

#[derive(Deserialize, ToSchema, Default)]
pub(crate) struct SimilarityParameters {
    /// Whether to truncate inputs that are longer than the maximum supported size. Defaults to
    /// the `--auto-truncate` value of the server, which is `true` unless changed.
    #[schema(example = "false", nullable = true)]
    pub truncate: Option<bool>,
    #[serde(default)]
    #[schema(default = "right", example = "right")]
    pub truncation_direction: TruncationDirection,
    /// The name of the prompt that should be used by for encoding. If not set, no prompt
    /// will be applied.
    ///
    /// Must be a key in the `sentence-transformers` configuration `prompts` dictionary.
    ///
    /// For example if ``prompt_name`` is "query" and the ``prompts`` is {"query": "query: ", ...},
    /// then the sentence "What is the capital of France?" will be encoded as
    /// "query: What is the capital of France?" because the prompt text will be prepended before
    /// any text to encode.
    #[schema(default = "null", example = "null", nullable = true)]
    pub prompt_name: Option<String>,
}

#[derive(Deserialize, ToSchema)]
pub(crate) struct SimilarityRequest {
    pub inputs: SimilarityInput,
    /// Additional inference parameters for Sentence Similarity
    #[schema(default = "null", example = "null", nullable = true)]
    pub parameters: Option<SimilarityParameters>,
}

#[derive(Serialize, ToSchema)]
#[schema(example = json!([0.0, 1.0, 0.5]))]
pub(crate) struct SimilarityResponse(pub Vec<f32>);

#[derive(Deserialize, ToSchema)]
pub(crate) struct EmbedRequest {
    pub inputs: Input,

    #[serde(default)]
    /// Whether to truncate inputs that are longer than the maximum supported size. Defaults to
    /// the `--auto-truncate` value of the server, which is `true` unless changed.
    #[schema(example = "false", nullable = true)]
    pub truncate: Option<bool>,

    #[serde(default)]
    #[schema(default = "right", example = "right")]
    pub truncation_direction: TruncationDirection,

    /// The name of the prompt that should be used by for encoding. If not set, no prompt
    /// will be applied.
    ///
    /// Must be a key in the `sentence-transformers` configuration `prompts` dictionary.
    ///
    /// For example if ``prompt_name`` is "query" and the ``prompts`` is {"query": "query: ", ...},
    /// then the sentence "What is the capital of France?" will be encoded as
    /// "query: What is the capital of France?" because the prompt text will be prepended before
    /// any text to encode.
    #[schema(default = "null", example = "null", nullable = true)]
    pub prompt_name: Option<String>,

    #[serde(default = "default_normalize")]
    #[schema(default = "true", example = "true")]
    pub normalize: bool,

    /// The number of dimensions that the output embeddings should have. If not set, the original
    /// shape of the representation will be returned instead.
    #[schema(default = "null", example = "null", nullable = true)]
    pub dimensions: Option<usize>,
}

fn default_normalize() -> bool {
    true
}

#[derive(Serialize, ToSchema)]
#[schema(example = json!([[0.0, 1.0, 2.0]]))]
pub(crate) struct EmbedResponse(pub Vec<Vec<f32>>);

#[derive(Deserialize, ToSchema)]
pub(crate) struct EmbedSparseRequest {
    pub inputs: Input,
    #[serde(default)]
    /// Whether to truncate inputs that are longer than the maximum supported size. Defaults to
    /// the `--auto-truncate` value of the server, which is `true` unless changed.
    #[schema(example = "false", nullable = true)]
    pub truncate: Option<bool>,
    #[serde(default)]
    #[schema(default = "right", example = "right")]
    pub truncation_direction: TruncationDirection,
    /// The name of the prompt that should be used by for encoding. If not set, no prompt
    /// will be applied.
    ///
    /// Must be a key in the `sentence-transformers` configuration `prompts` dictionary.
    ///
    /// For example if ``prompt_name`` is "query" and the ``prompts`` is {"query": "query: ", ...},
    /// then the sentence "What is the capital of France?" will be encoded as
    /// "query: What is the capital of France?" because the prompt text will be prepended before
    /// any text to encode.
    #[schema(default = "null", example = "null", nullable = true)]
    pub prompt_name: Option<String>,
}

#[derive(Serialize, ToSchema)]
pub(crate) struct SparseValue {
    pub index: usize,
    pub value: f32,
}

#[derive(Serialize, ToSchema)]
pub(crate) struct EmbedSparseResponse(pub Vec<Vec<SparseValue>>);

#[derive(Deserialize, ToSchema)]
pub(crate) struct EmbedAllRequest {
    pub inputs: Input,
    #[serde(default)]
    /// Whether to truncate inputs that are longer than the maximum supported size. Defaults to
    /// the `--auto-truncate` value of the server, which is `true` unless changed.
    #[schema(example = "false", nullable = true)]
    pub truncate: Option<bool>,
    #[serde(default)]
    #[schema(default = "right", example = "right")]
    pub truncation_direction: TruncationDirection,
    /// The name of the prompt that should be used by for encoding. If not set, no prompt
    /// will be applied.
    ///
    /// Must be a key in the `sentence-transformers` configuration `prompts` dictionary.
    ///
    /// For example if ``prompt_name`` is "query" and the ``prompts`` is {"query": "query: ", ...},
    /// then the sentence "What is the capital of France?" will be encoded as
    /// "query: What is the capital of France?" because the prompt text will be prepended before
    /// any text to encode.
    #[schema(default = "null", example = "null", nullable = true)]
    pub prompt_name: Option<String>,
}

#[derive(Serialize, ToSchema)]
#[schema(example = json!([[[0.0, 1.0, 2.0]]]))]
pub(crate) struct EmbedAllResponse(pub Vec<Vec<Vec<f32>>>);

#[derive(Serialize, ToSchema)]
pub(crate) struct OpenAICompatErrorResponse {
    pub message: String,
    pub code: u16,
    #[serde(rename(serialize = "type"))]
    pub error_type: ErrorType,
}

#[derive(Deserialize, ToSchema)]
#[serde(untagged)]
pub(crate) enum TokenizeInput {
    Single(String),
    Batch(Vec<String>),
}

#[derive(Deserialize, ToSchema)]
pub(crate) struct TokenizeRequest {
    pub inputs: TokenizeInput,
    #[serde(default = "default_add_special_tokens")]
    #[schema(default = "true", example = "true")]
    pub add_special_tokens: bool,
    /// The name of the prompt that should be used by for encoding. If not set, no prompt
    /// will be applied.
    ///
    /// Must be a key in the `sentence-transformers` configuration `prompts` dictionary.
    ///
    /// For example if ``prompt_name`` is "query" and the ``prompts`` is {"query": "query: ", ...},
    /// then the sentence "What is the capital of France?" will be encoded as
    /// "query: What is the capital of France?" because the prompt text will be prepended before
    /// any text to encode.
    #[schema(default = "null", example = "null", nullable = true)]
    pub prompt_name: Option<String>,
}

fn default_add_special_tokens() -> bool {
    true
}

#[derive(Debug, Serialize, ToSchema)]
pub(crate) struct SimpleToken {
    #[schema(example = 0)]
    pub id: u32,
    #[schema(example = "test")]
    pub text: String,
    #[schema(example = "false")]
    pub special: bool,
    #[schema(example = 0)]
    pub start: Option<usize>,
    #[schema(example = 2)]
    pub stop: Option<usize>,
}

#[derive(Serialize, ToSchema)]
#[schema(example = json!([[{"id": 0, "text": "test", "special": false, "start": 0, "stop": 2}]]))]
pub(crate) struct TokenizeResponse(pub Vec<Vec<SimpleToken>>);

#[derive(Deserialize, ToSchema)]
#[serde(untagged)]
pub(crate) enum InputIds {
    Single(Vec<u32>),
    Batch(Vec<Vec<u32>>),
}

#[derive(Deserialize, ToSchema)]
pub(crate) struct DecodeRequest {
    pub ids: InputIds,
    #[serde(default = "default_skip_special_tokens")]
    #[schema(default = "true", example = "true")]
    pub skip_special_tokens: bool,
}

fn default_skip_special_tokens() -> bool {
    true
}

#[derive(Serialize, ToSchema)]
#[schema(example = json!(["test"]))]
pub(crate) struct DecodeResponse(pub Vec<String>);

#[derive(Deserialize, ToSchema)]
pub(crate) struct VertexRequest {
    pub instances: Vec<serde_json::Value>,
}

#[derive(Serialize, ToSchema)]
#[serde(untagged)]
pub(crate) enum VertexPrediction {
    Embed(EmbedResponse),
    EmbedSparse(EmbedSparseResponse),
    Predict(PredictResponse),
    Rerank(RerankResponse),
}

#[derive(Serialize, ToSchema)]
pub(crate) struct VertexResponse {
    pub predictions: Vec<VertexPrediction>,
}

// ---------------------------------------------------------------------------------------------
// Media seam
//
// Non-text input. Deliberately a *separate* request shape rather than a new variant of the
// untagged `InputType`: `InputType` deserializes `String | Vec<u32>` untagged, and a media variant
// there would either be ambiguous with a plain string or force every text request through a tagged
// representation.
// ---------------------------------------------------------------------------------------------

/// Where the bytes of a media payload come from.
///
/// Both variants are decodable locally and carry their own declared size, so the budget can be
/// computed — and an oversized payload refused — without reading, decoding or fetching anything.
/// There is deliberately no `http(s)://` variant: fetching one would make the server an
/// HTTP client against a client-supplied URL, and the size the budget trusted would then be a
/// number the client promised rather than one the request contains.
#[derive(Deserialize, ToSchema, Debug)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum MediaSource {
    /// Base64-encoded bytes inlined in the request body.
    Bytes { b64: String },
    /// A `data:<mime>;base64,<payload>` URL.
    DataUrl { url: String },
}

/// Why a source could not be turned into bytes.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum MediaSourceError {
    NotBase64DataUrl,
    Base64(String),
}

impl std::fmt::Display for MediaSourceError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            MediaSourceError::NotBase64DataUrl => {
                write!(f, "`data_url` must be a `data:<mime>;base64,<payload>` URL")
            }
            MediaSourceError::Base64(e) => write!(f, "invalid base64 payload: {e}"),
        }
    }
}

impl MediaSource {
    /// Size this payload declares, without decoding it.
    ///
    /// This is the *encoded* length, which over-estimates the decoded size by about a third.
    /// Over-estimating is the safe direction for an admission check.
    pub(crate) fn declared_bytes(&self) -> usize {
        match self {
            MediaSource::Bytes { b64 } => b64.len(),
            MediaSource::DataUrl { url } => url.len(),
        }
    }

    /// MIME type carried by the source itself, if any.
    ///
    /// Only a data URL has one. Advisory either way: the backend sniffs the bytes.
    pub(crate) fn mime_type(&self) -> Option<&str> {
        match self {
            MediaSource::Bytes { .. } => None,
            MediaSource::DataUrl { url } => url
                .strip_prefix("data:")
                .and_then(|rest| rest.split_once(';'))
                .map(|(mime, _)| mime)
                .filter(|mime| !mime.is_empty()),
        }
    }

    /// Decode to raw bytes.
    ///
    /// Called only *after* the budget has been granted — see the ordering rule in
    /// `text_embeddings_backend::media`.
    pub(crate) fn decode(&self) -> Result<Vec<u8>, MediaSourceError> {
        use base64::Engine;

        let b64 = match self {
            MediaSource::Bytes { b64 } => b64.as_str(),
            MediaSource::DataUrl { url } => url
                .strip_prefix("data:")
                .and_then(|rest| rest.split_once(";base64,"))
                .map(|(_, payload)| payload)
                .ok_or(MediaSourceError::NotBase64DataUrl)?,
        };

        base64::engine::general_purpose::STANDARD
            .decode(b64.trim())
            .map_err(|e| MediaSourceError::Base64(e.to_string()))
    }
}

/// One non-text input.
#[derive(Deserialize, ToSchema, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum MediaInput {
    /// An image.
    ///
    /// `width` / `height` are the image's pixel dimensions. Whether they are *required* depends on
    /// the loaded model, which is why they are optional here and validated against the backend's
    /// published geometry:
    ///
    /// * A model whose processor resizes to a fixed square (OmniDeBERTa) costs the same number of
    ///   tokens at any resolution, so they are ignored outright.
    /// * A model whose processor preserves aspect ratio (EmbeddingGemma 2) costs a number of
    ///   tokens that *moves* with the shape, so they are required — exactly as `duration_ms` is
    ///   required for a clip, and for exactly the same reason: the budget has to be computed
    ///   before anything is decoded. The backend recomputes the real count from the pixels and
    ///   refuses a payload that wants more tokens than were declared.
    Image {
        source: MediaSource,
        #[schema(default = "null", example = "384", nullable = true)]
        width: Option<u32>,
        #[schema(default = "null", example = "256", nullable = true)]
        height: Option<u32>,
        #[schema(default = "null", example = "image/png", nullable = true)]
        mime_type: Option<String>,
    },
    /// An audio clip. Its token count follows from the *declared* duration; the backend
    /// recomputes it from the decoded waveform and refuses a clip longer than was admitted.
    Audio {
        source: MediaSource,
        #[schema(example = "2000")]
        duration_ms: u64,
        #[schema(default = "null", example = "audio/wav", nullable = true)]
        mime_type: Option<String>,
    },
}

impl MediaInput {
    pub(crate) fn source(&self) -> &MediaSource {
        match self {
            MediaInput::Image { source, .. } | MediaInput::Audio { source, .. } => source,
        }
    }

    pub(crate) fn mime_type(&self) -> &str {
        let declared = match self {
            MediaInput::Image { mime_type, .. } | MediaInput::Audio { mime_type, .. } => mime_type,
        };
        declared
            .as_deref()
            .or_else(|| self.source().mime_type())
            .unwrap_or("application/octet-stream")
    }

    /// The byte-free description this input is admitted (or refused) on.
    ///
    /// This is the ordering rule made mechanical: a handler can only reach `media_token_budget`
    /// through a `MediaDeclaration`, and a `MediaDeclaration` cannot carry bytes.
    pub(crate) fn declaration(&self) -> MediaDeclaration {
        let declared_bytes = self.source().declared_bytes();
        match self {
            MediaInput::Image { width, height, .. } => MediaDeclaration {
                kind: MediaKind::Image {
                    width: *width,
                    height: *height,
                },
                declared_bytes,
            },
            MediaInput::Audio { duration_ms, .. } => {
                MediaDeclaration::audio(*duration_ms, declared_bytes)
            }
        }
    }
}

/// Batch of non-text inputs. Mirrors `Input` for text.
///
/// `Batch` is accepted so a multi-item request gets a clear "one item per request" refusal from
/// the budget function rather than a deserialization error about the wrong JSON shape.
#[derive(Deserialize, ToSchema, Debug)]
#[serde(untagged)]
pub(crate) enum MediaInputs {
    Single(MediaInput),
    Batch(Vec<MediaInput>),
}

impl MediaInputs {
    pub(crate) fn into_vec(self) -> Vec<MediaInput> {
        match self {
            MediaInputs::Single(input) => vec![input],
            MediaInputs::Batch(inputs) => inputs,
        }
    }
}

#[derive(Deserialize, ToSchema, Debug)]
pub(crate) struct EmbedMediaRequest {
    pub inputs: MediaInputs,

    #[serde(default = "default_normalize")]
    #[schema(default = "true", example = "true")]
    pub normalize: bool,
}

/// Same envelope as `/embed`: one vector per input.
#[derive(Serialize, ToSchema)]
#[schema(example = json!([[0.0, 1.0, 2.0]]))]
pub(crate) struct EmbedMediaResponse(pub Vec<Vec<f32>>);

#[cfg(test)]
mod tests {
    use super::*;
    use text_embeddings_backend::MediaGeometry;

    /// The geometry the OmniDeBERTa checkpoint publishes.
    const OMNI: MediaGeometry = MediaGeometry::OmniDeberta {
        image_size: 256,
        patch_size: 16,
    };
    /// The geometry the EmbeddingGemma 2 checkpoint publishes.
    const GEMMA: MediaGeometry = MediaGeometry::EmbeddingGemma2 {
        patch_size: 16,
        pooling_kernel_size: 3,
        max_soft_tokens: 280,
    };

    #[test]
    fn truncate_schema_does_not_claim_a_false_default() {
        // `truncate` falls back to `--auto-truncate`, which defaults to `true`
        for (name, schema) in [
            PredictRequest::schema(),
            RerankRequest::schema(),
            SimilarityParameters::schema(),
            EmbedRequest::schema(),
            EmbedSparseRequest::schema(),
            EmbedAllRequest::schema(),
        ] {
            let schema = serde_json::to_value(schema).unwrap();
            let truncate = &schema["properties"]["truncate"];
            assert!(truncate.is_object(), "{name}: {schema}");
            assert!(truncate.get("default").is_none(), "{name}: {truncate}");
        }
    }

    /// Both media sources parse, and each yields a byte-free declaration whose declared size is
    /// available without decoding anything.
    #[test]
    fn media_sources_parse_and_declare_their_size() {
        let req: EmbedMediaRequest = serde_json::from_value(json!({
            "inputs": [
                {"type": "image", "source": {"kind": "bytes", "b64": "iVBORw0KGgo="}},
                {"type": "image", "source": {
                    "kind": "data_url", "url": "data:image/png;base64,iVBORw0KGgo="
                }},
                {"type": "audio", "duration_ms": 2000, "mime_type": "audio/wav", "source": {
                    "kind": "bytes", "b64": "UklGRg=="
                }},
            ]
        }))
        .expect("request parses");

        assert!(req.normalize, "`normalize` defaults to true like /embed");

        let inputs = req.inputs.into_vec();
        assert_eq!(inputs.len(), 3);
        assert_eq!(inputs[0].source().declared_bytes(), "iVBORw0KGgo=".len());
        assert_eq!(inputs[0].mime_type(), "application/octet-stream");
        // A data URL carries its own MIME type when the request does not declare one.
        assert_eq!(inputs[1].mime_type(), "image/png");
        assert_eq!(inputs[2].mime_type(), "audio/wav");

        let declarations: Vec<MediaDeclaration> = inputs.iter().map(|i| i.declaration()).collect();
        // Under OmniDeBERTa one image is 256 patch tokens plus the 5-token frame, whatever its
        // resolution and whether or not one was declared.
        assert_eq!(OMNI.sequence_tokens(&declarations[0].kind), Ok(261));
        // 2.00 s at 16 kHz is 199 mel frames -> 50 audio tokens -> 55 ids there, 54 under Gemma.
        assert_eq!(OMNI.sequence_tokens(&declarations[2].kind), Ok(55));
        assert_eq!(GEMMA.sequence_tokens(&declarations[2].kind), Ok(54));
    }

    #[test]
    fn a_single_media_input_needs_no_array() {
        let req: EmbedMediaRequest = serde_json::from_value(json!({
            "inputs": {"type": "image", "source": {"kind": "bytes", "b64": "iVBORw0KGgo="}},
            "normalize": false
        }))
        .expect("request parses");
        assert!(!req.normalize);
        assert_eq!(req.inputs.into_vec().len(), 1);
    }

    /// Several items are admitted — each as its own sequence, so `pixel_values`' image axis and
    /// `input_ids`' sequence axis still agree — and charged the sum of their exact counts. Past the
    /// per-request limit they are refused, so one client cannot monopolise a batch.
    #[test]
    fn items_are_admitted_up_to_the_per_request_limit() {
        let one = [MediaDeclaration::image(4_096)];
        assert_eq!(
            media_token_budget(&one, &OMNI, 2_048, DEFAULT_MAX_MEDIA_PAYLOAD_BYTES),
            Ok(261)
        );

        let two = [
            MediaDeclaration::image(4_096),
            MediaDeclaration::image(4_096),
        ];
        assert_eq!(
            media_token_budget(&two, &OMNI, 2_048, DEFAULT_MAX_MEDIA_PAYLOAD_BYTES),
            Ok(522)
        );

        // The sum is what is charged, so a request whose items do not jointly fit is refused even
        // though each item alone would have been admitted.
        assert!(matches!(
            media_token_budget(&two, &OMNI, 400, DEFAULT_MAX_MEDIA_PAYLOAD_BYTES),
            Err(MediaBudgetError::OverBudget {
                needed: 522,
                max_batch_tokens: 400
            })
        ));

        let too_many =
            vec![MediaDeclaration::image(4_096); MAX_MEDIA_ITEMS_PER_REQUEST + 1];
        assert!(matches!(
            media_token_budget(&too_many, &OMNI, 1 << 20, DEFAULT_MAX_MEDIA_PAYLOAD_BYTES),
            Err(MediaBudgetError::TooManyItems { limit, .. })
                if limit == MAX_MEDIA_ITEMS_PER_REQUEST
        ));
    }

    /// The gate that matters: a 100 MB upload is refused from the declaration alone, with no
    /// base64 decode anywhere in the path.
    #[test]
    fn an_oversized_declared_payload_is_refused_without_decoding() {
        let declarations = [MediaDeclaration::image(100 * 1024 * 1024)];
        // Refused on size under either geometry, and under Gemma *before* it would have
        // complained about the missing dimensions: size is the cheaper gate and fires first.
        for geometry in [&OMNI, &GEMMA] {
            assert!(matches!(
                media_token_budget(
                    &declarations,
                    geometry,
                    16_384,
                    DEFAULT_MAX_MEDIA_PAYLOAD_BYTES
                ),
                Err(MediaBudgetError::PayloadTooLarge { index: 0, .. })
            ));
        }
    }

    /// A clip too long for `--max-batch-tokens` is refused on its declared duration, again with
    /// nothing decoded. 10 minutes needs 15005 tokens.
    #[test]
    fn a_long_clip_is_refused_on_its_declared_duration() {
        let declarations = [MediaDeclaration::audio(600_000, 1_024)];
        assert!(matches!(
            media_token_budget(&declarations, &OMNI, 2_048, DEFAULT_MAX_MEDIA_PAYLOAD_BYTES),
            Err(MediaBudgetError::OverBudget {
                needed: 15_005,
                max_batch_tokens: 2_048
            })
        ));
    }

    #[test]
    fn both_sources_decode_to_the_same_bytes() {
        let inline = MediaSource::Bytes {
            b64: "aGVsbG8=".to_string(),
        };
        let data_url = MediaSource::DataUrl {
            url: "data:image/png;base64,aGVsbG8=".to_string(),
        };
        assert_eq!(inline.decode().expect("decodes"), b"hello");
        assert_eq!(data_url.decode().expect("decodes"), b"hello");
    }

    #[test]
    fn a_malformed_source_is_a_decode_error() {
        assert_eq!(
            MediaSource::Bytes {
                b64: "not base64!!".to_string()
            }
            .decode()
            .expect_err("refuses"),
            MediaSourceError::Base64("Invalid symbol 32, offset 3.".to_string())
        );
        assert_eq!(
            MediaSource::DataUrl {
                url: "https://example.com/cat.png".to_string()
            }
            .decode()
            .expect_err("refuses"),
            MediaSourceError::NotBase64DataUrl
        );
    }
}
