#[cfg(feature = "clap")]
use clap::ValueEnum;
use nohash_hasher::IntMap;
use serde::Deserialize;
use std::fmt;
use thiserror::Error;

mod media;
pub use media::{
    aspect_ratio_preserving_size, audio_frames_for_samples, audio_tokens_for_frames,
    check_image_decode_limits, media_token_budget, soft_tokens_for_grid, sscp_conv_out_len,
    unsupported_media, MediaBatch, MediaBudgetError, MediaDeclaration, MediaDecodeError,
    MediaGeometry, MediaGeometryError, MediaItem, MediaKind, AUDIO_FRAME_LENGTH, AUDIO_HOP_LENGTH,
    AUDIO_SAMPLING_RATE, AUDIO_SSCP_CONV_LAYERS, DEFAULT_MAX_MEDIA_PAYLOAD_BYTES,
    IMAGE_PATCH_TOKENS, IMAGE_SIZE, MAX_ABANDONED_MEDIA_DECODES, MAX_MEDIA_IMAGE_DECODE_BYTES,
    MAX_MEDIA_IMAGE_PIXELS, MAX_MEDIA_IMAGE_SIDE, MAX_MEDIA_ITEMS_PER_REQUEST,
    MEDIA_DECODE_TIMEOUT, MEDIA_WRAPPER_TOKENS, PATCH_SIZE, WRAPPER_TOKENS_PLAIN,
    WRAPPER_TOKENS_WITH_EMBED,
};

#[derive(Debug)]
pub struct Batch {
    pub input_ids: Vec<u32>,
    pub token_type_ids: Vec<u32>,
    pub position_ids: Vec<u32>,
    pub cumulative_seq_lengths: Vec<u32>,
    pub max_length: u32,
    pub pooled_indices: Vec<u32>,
    pub raw_indices: Vec<u32>,
}

impl Batch {
    pub fn len(&self) -> usize {
        self.cumulative_seq_lengths.len() - 1
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

pub enum Embedding {
    Pooled(Vec<f32>),
    All(Vec<Vec<f32>>),
}

pub type Embeddings = IntMap<usize, Embedding>;
pub type Predictions = IntMap<usize, Vec<f32>>;

pub trait Backend {
    fn health(&self) -> Result<(), BackendError>;
    fn max_batch_size(&self) -> Option<usize> {
        None
    }

    fn is_padded(&self) -> bool;

    fn supports_token_embeddings(&self) -> bool {
        true
    }

    /// How this backend's processor turns a declared payload into placeholder tokens, or `None`
    /// when it has no media encoder at all.
    ///
    /// Mirrors `supports_token_embeddings`: queried once at startup and cached by the
    /// `text-embeddings-backend` wrapper, so the router can both reject a media request and budget
    /// an accepted one without a round trip to the backend thread. It has to come from the backend
    /// because the rule is per-model — see [`MediaGeometry`].
    ///
    /// Defaults to `None`: a backend only answers with a geometry once it actually has an encoder.
    fn media_geometry(&self) -> Option<MediaGeometry> {
        None
    }

    /// Whether this backend can embed non-text input.
    ///
    /// Derived from [`Backend::media_geometry`] so the two can never disagree; not meant to be
    /// overridden.
    fn supports_media(&self) -> bool {
        self.media_geometry().is_some()
    }

    fn embed(&self, batch: Batch) -> Result<Embeddings, BackendError>;

    /// Embed a batch of non-text payloads.
    ///
    /// The default implementation refuses, so no existing backend needs to change. A backend that
    /// overrides this must also override [`Backend::media_geometry`].
    ///
    /// The `batch` arrives admitted (see [`media_token_budget`]) and still encoded: decoding the
    /// bytes is this method's job, deliberately after admission control rather than before it.
    /// The admitted counts are exact in what the client *declared*, so an implementation must
    /// recompute the count from the decoded payload and refuse anything that wants more than
    /// [`MediaItem::admitted_tokens`].
    fn embed_media(&self, batch: MediaBatch) -> Result<Embeddings, BackendError> {
        let _ = batch;
        Err(BackendError::Unsupported(
            "this backend does not support media inputs".to_string(),
        ))
    }

    fn predict(&self, batch: Batch) -> Result<Predictions, BackendError>;
}

#[derive(Debug, PartialEq, Clone)]
pub enum ModelType {
    Classifier,
    Embedding(Pool),
}

#[derive(Debug, PartialEq, Clone, Deserialize)]
#[cfg_attr(feature = "clap", derive(ValueEnum))]
#[serde(rename_all = "snake_case")]
pub enum Pool {
    /// Select the CLS token as embedding
    Cls,
    /// Apply Mean pooling to the model embeddings
    Mean,
    /// Apply SPLADE (Sparse Lexical and Expansion) to the model embeddings.
    /// This option is only available if the loaded model is a `ForMaskedLM` Transformer
    /// model.
    Splade,
    /// Select the last token as embedding
    LastToken,
}

impl fmt::Display for Pool {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Pool::Cls => write!(f, "cls"),
            Pool::Mean => write!(f, "mean"),
            Pool::Splade => write!(f, "splade"),
            Pool::LastToken => write!(f, "last_token"),
        }
    }
}

/// Protocol used to export OTLP traces
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "clap", derive(ValueEnum))]
pub enum OtlpProtocol {
    /// OTLP over gRPC
    #[default]
    Grpc,
    /// OTLP over HTTP with protobuf encoding
    HttpProto,
}

impl fmt::Display for OtlpProtocol {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            OtlpProtocol::Grpc => write!(f, "grpc"),
            OtlpProtocol::HttpProto => write!(f, "http-proto"),
        }
    }
}

#[derive(Debug, Error, Clone)]
pub enum BackendError {
    #[error("No backend found")]
    NoBackend,
    #[error("Could not start backend: {0}")]
    Start(String),
    #[error("{0}")]
    Inference(String),
    /// A media payload the client sent cannot be decoded, or decodes to something that was never
    /// admitted. **A client error, not a backend failure**, and the only reason this is a separate
    /// variant from [`BackendError::Inference`]: everything reached through `embed_media` is
    /// attacker-controlled bytes, and reporting "this PNG is truncated" as a backend fault maps it
    /// to `424 Failed Dependency`, which tells a caller to retry something that can never succeed
    /// and tells an operator their backend is sick when it is not. Maps to
    /// `422 Unprocessable Entity`.
    #[error("{0}")]
    InvalidMediaPayload(String),
    #[error("Backend is unhealthy")]
    Unhealthy,
    #[error("Weights not found: {0}")]
    WeightsNotFound(String),
    #[error("Unsupported: {0}")]
    Unsupported(String),
}
