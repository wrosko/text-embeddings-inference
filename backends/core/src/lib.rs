#[cfg(feature = "clap")]
use clap::ValueEnum;
use nohash_hasher::IntMap;
use serde::Deserialize;
use std::fmt;
use thiserror::Error;

mod media;
pub use media::{
    audio_frames_for_samples, audio_tokens_for_frames, media_token_budget, sscp_conv_out_len,
    unsupported_media, MediaBatch, MediaBudgetError, MediaDeclaration, MediaItem, MediaKind,
    AUDIO_FRAME_LENGTH, AUDIO_HOP_LENGTH, AUDIO_SAMPLING_RATE, AUDIO_SSCP_CONV_LAYERS,
    DEFAULT_MAX_MEDIA_PAYLOAD_BYTES, IMAGE_PATCH_TOKENS, IMAGE_SIZE, MAX_MEDIA_ITEMS_PER_REQUEST,
    MEDIA_WRAPPER_TOKENS, PATCH_SIZE,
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

    /// Whether this backend can embed non-text input. Mirrors `supports_token_embeddings`: it is
    /// queried once at startup and cached by the `text-embeddings-backend` wrapper, so the router
    /// can reject media requests without a round trip to the backend thread.
    ///
    /// Defaults to `false`: a backend only answers `true` once it actually has an encoder.
    fn supports_media(&self) -> bool {
        false
    }

    fn embed(&self, batch: Batch) -> Result<Embeddings, BackendError>;

    /// Embed a batch of non-text payloads.
    ///
    /// The default implementation refuses, so no existing backend needs to change. A backend that
    /// overrides this must also override [`Backend::supports_media`].
    ///
    /// The `batch` arrives admitted (see [`media_token_budget`]) and still encoded: decoding the
    /// bytes is this method's job, deliberately after admission control rather than before it.
    /// The admitted counts are exact for images; for audio they are exact in the *declared*
    /// duration, so an implementation must recompute the count from the decoded waveform and
    /// refuse a payload longer than [`MediaItem::admitted_tokens`].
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
    #[error("Backend is unhealthy")]
    Unhealthy,
    #[error("Weights not found: {0}")]
    WeightsNotFound(String),
    #[error("Unsupported: {0}")]
    Unsupported(String),
}
