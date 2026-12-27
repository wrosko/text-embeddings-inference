//! Media (image / audio) preprocessing for the OmniDeBERTa ONNX graphs.
//!
//! Three vendored, independently validated pieces plus the glue that turns a
//! [`text_embeddings_backend_core::MediaItem`] into the tensors the graphs want:
//!
//! * [`image`] — decode, fixed-square Lanczos3 resize, rescale, normalize -> `pixel_values`.
//! * [`resize`] — the bit-exact torchvision `uint8` antialias kernel `image` resizes with.
//! * [`audio`] — WAV decode and the log-mel front end -> `input_features` + `input_features_mask`.
//!
//! # The placeholder run
//!
//! Neither graph takes media features alone. Both take `input_ids` / `attention_mask` as well,
//! and splice the encoded features into a *placeholder run* of repeated tokens inside the graph.
//! One 256x256 image is:
//!
//! ```text
//! [CLS] [EMBED] [IMG] [IMG_PATCH] x 256 [/IMG] [SEP]        -> 261 ids
//! ```
//!
//! and a 2.00 s 16 kHz clip is:
//!
//! ```text
//! [CLS] [EMBED] [AUD] [AUD_FRAME] x 50 [/AUD] [SEP]         ->  55 ids
//! ```
//!
//! with an all-ones attention mask. Both layouts were produced by running the real HF processor.
//!
//! # Why none of those ids is a literal
//!
//! The ids above (1, 128009, 128001, 128011, 128002, 2 and the audio equivalents) are correct for
//! the 100M checkpoint and would quietly mis-splice the 170M/300M variants. [`MediaTokens`]
//! resolves every one of them from the model directory — from `config.json`'s `*_token_id` fields
//! and from `tokenizer_config.json`'s `model_specific_special_tokens` looked up in
//! `tokenizer.json` — and refuses to start when the two sources disagree.

pub mod audio;
pub mod image;
pub mod resize;

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;
use text_embeddings_backend_core::{BackendError, MediaItem, MediaKind};

use crate::Config;

/// Special-token ids for the media placeholder runs, resolved from the model directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaTokens {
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

impl MediaTokens {
    /// Resolve every placeholder token id from the model directory.
    ///
    /// Reads `config.json` (already parsed, passed in) and, when present, `tokenizer_config.json`
    /// plus `tokenizer.json`. Called once, only when a media graph was actually found, so a
    /// text-only model never pays for the `tokenizer.json` parse.
    pub fn resolve(model_path: &Path, config: &Config) -> Result<Self, BackendError> {
        let tokenizer_ids = Self::tokenizer_ids(model_path)?;
        let tokenizer_id = |key: &str| tokenizer_ids.get(key).copied();

        let bos = Resolution {
            from_config: config.bos_token_id.map(|v| v as i64),
            from_tokenizer: tokenizer_id("bos_token"),
        }
        .resolve("bos_token")?;
        let eos = Resolution {
            from_config: config.eos_token_id.map(|v| v as i64),
            from_tokenizer: tokenizer_id("eos_token"),
        }
        .resolve("eos_token")?;
        let embed = Resolution {
            from_config: config.embed_token_id.map(|v| v as i64),
            from_tokenizer: tokenizer_id("embed_token"),
        }
        .resolve("embed_token")?;
        let boi = Resolution {
            from_config: config.boi_token_id.map(|v| v as i64),
            from_tokenizer: tokenizer_id("boi_token"),
        }
        .resolve("boi_token")?;
        let eoi = Resolution {
            from_config: config.eoi_token_id.map(|v| v as i64),
            from_tokenizer: tokenizer_id("eoi_token"),
        }
        .resolve("eoi_token")?;
        let image_patch = Resolution {
            from_config: config.image_token_id.map(|v| v as i64),
            from_tokenizer: tokenizer_id("image_token"),
        }
        .resolve("image_token")?;
        let boa = Resolution {
            from_config: config.boa_token_id.map(|v| v as i64),
            from_tokenizer: tokenizer_id("boa_token"),
        }
        .resolve("boa_token")?;
        let eoa = Resolution {
            from_config: config.eoa_token_id.map(|v| v as i64),
            from_tokenizer: tokenizer_id("eoa_token"),
        }
        .resolve("eoa_token")?;
        let audio_frame = Resolution {
            from_config: config.audio_token_id.map(|v| v as i64),
            from_tokenizer: tokenizer_id("audio_token"),
        }
        .resolve("audio_token")?;

        Ok(Self {
            bos,
            eos,
            embed,
            boi,
            eoi,
            image_patch,
            boa,
            eoa,
            audio_frame,
        })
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

    /// `[CLS] [EMBED] [IMG] [IMG_PATCH]*n [/IMG] [SEP]`.
    pub fn image_input_ids(&self, n_patches: usize) -> Vec<i64> {
        self.media_input_ids(self.boi, self.image_patch, self.eoi, n_patches)
    }

    /// `[CLS] [EMBED] [AUD] [AUD_FRAME]*n [/AUD] [SEP]`.
    pub fn audio_input_ids(&self, n_audio_tokens: usize) -> Vec<i64> {
        self.media_input_ids(self.boa, self.audio_frame, self.eoa, n_audio_tokens)
    }

    fn media_input_ids(&self, begin: i64, placeholder: i64, end: i64, count: usize) -> Vec<i64> {
        let mut ids =
            Vec::with_capacity(count + text_embeddings_backend_core::MEDIA_WRAPPER_TOKENS);
        ids.push(self.bos);
        ids.push(self.embed);
        ids.push(begin);
        ids.extend(std::iter::repeat_n(placeholder, count));
        ids.push(end);
        ids.push(self.eos);
        ids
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

/// Decode one image payload into graph inputs.
///
/// The sequence length is `IMAGE_PATCH_TOKENS + MEDIA_WRAPPER_TOKENS` whatever the upload's
/// resolution, which is why it can be — and is — checked against the admitted count.
pub fn prepare_image(item: &MediaItem, tokens: &MediaTokens) -> Result<ImageInputs, BackendError> {
    let pixel_values = image::preprocess_image(&item.data)
        .map_err(|e| BackendError::Inference(format!("Failed to preprocess the image: {e}")))?;

    let n_patches = image::NUM_PATCHES;
    let input_ids = tokens.image_input_ids(n_patches);
    let attention_mask = vec![1_i64; input_ids.len()];

    if input_ids.len() != item.admitted_tokens {
        // Unreachable while the admission constant and the processor agree; `OrtBackend::new`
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

/// Decode one audio payload into graph inputs.
///
/// Unlike an image, the token count follows from the payload's real length, which may be shorter
/// *or longer* than the duration the client declared and was charged for. Longer is refused: the
/// request would otherwise be served at a size that was never admitted against
/// `--max-batch-tokens`.
pub fn prepare_audio(item: &MediaItem, tokens: &MediaTokens) -> Result<AudioInputs, BackendError> {
    let waveform = audio::decode_wav(&item.data)
        .map_err(|e| BackendError::Inference(format!("Failed to decode the audio clip: {e}")))?;

    let (features, features_mask, n_frames) =
        audio::log_mel(&waveform.samples, waveform.sample_rate).map_err(|e| {
            BackendError::Inference(format!("Failed to compute the audio log-mel features: {e}"))
        })?;

    let n_audio_tokens = usize::try_from(text_embeddings_backend_core::audio_tokens_for_frames(
        n_frames as u64,
    ))
    .unwrap_or(usize::MAX);
    let input_ids = tokens.audio_input_ids(n_audio_tokens);
    let attention_mask = vec![1_i64; input_ids.len()];

    if input_ids.len() > item.admitted_tokens {
        let declared = match item.kind {
            MediaKind::Audio { duration_ms } => duration_ms,
            MediaKind::Image => 0,
        };
        return Err(BackendError::Inference(format!(
            "the audio payload decodes to {} samples at {} Hz, which needs {} tokens, but it was \
             admitted for {} on a declared duration of {declared} ms. Declare the real duration.",
            waveform.samples.len(),
            waveform.sample_rate,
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
    use text_embeddings_backend_core::{MediaDeclaration, MEDIA_WRAPPER_TOKENS};

    /// The verified 100M layout, used as the expectation everywhere below. Written once, here,
    /// as a *test* constant: nothing in the shipping path may contain these numbers.
    const VERIFIED: MediaTokens = MediaTokens {
        bos: 1,
        eos: 2,
        embed: 128_009,
        boi: 128_001,
        eoi: 128_002,
        image_patch: 128_011,
        boa: 128_003,
        eoa: 128_004,
        audio_frame: 128_012,
    };

    #[test]
    fn the_image_layout_is_261_ids() {
        let ids = VERIFIED.image_input_ids(256);
        assert_eq!(ids.len(), 261);
        assert_eq!(&ids[..3], &[1, 128_009, 128_001]);
        assert_eq!(&ids[259..], &[128_002, 2]);
        assert!(ids[3..259].iter().all(|&t| t == 128_011));
    }

    #[test]
    fn the_audio_layout_is_55_ids() {
        let ids = VERIFIED.audio_input_ids(50);
        assert_eq!(ids.len(), 55);
        assert_eq!(&ids[..3], &[1, 128_009, 128_003]);
        assert_eq!(&ids[53..], &[128_004, 2]);
        assert!(ids[3..53].iter().all(|&t| t == 128_012));
    }

    #[test]
    fn the_wrapper_is_five_tokens_at_any_run_length() {
        for n in [0usize, 1, 50, 256, 1_000] {
            assert_eq!(VERIFIED.image_input_ids(n).len(), n + MEDIA_WRAPPER_TOKENS);
            assert_eq!(VERIFIED.audio_input_ids(n).len(), n + MEDIA_WRAPPER_TOKENS);
        }
    }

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

    /// Resolution reads the real files, with the real `model_specific_special_tokens` ->
    /// `tokenizer.json` indirection, and lands on the verified ids.
    #[test]
    fn tokens_resolve_from_a_model_directory() {
        let dir = std::env::temp_dir().join(format!(
            "tei-ort-media-tokens-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");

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
        let resolved = MediaTokens::resolve(&dir, &Config::default()).expect("resolves");
        assert_eq!(resolved, VERIFIED);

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
            MediaTokens::resolve(&dir, &config).expect("resolves"),
            VERIFIED
        );

        // One disagreement is enough to refuse.
        let clash = Config {
            image_token_id: Some(128_012),
            ..config
        };
        assert!(matches!(
            MediaTokens::resolve(&dir, &clash),
            Err(BackendError::Start(_))
        ));

        std::fs::remove_dir_all(&dir).ok();
    }

    /// A lying duration declaration is refused rather than served at an unadmitted size.
    #[test]
    fn an_understated_audio_duration_is_refused() {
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
            // 2 s of silence declared as 100 ms.
            for _ in 0..32_000 {
                writer.write_sample(0i16).expect("write");
            }
            writer.finalize().expect("finalize");
        }

        let honest = MediaItem::new(
            MediaDeclaration::audio(2_000, bytes.len()),
            "audio/wav".to_string(),
            bytes.clone(),
        );
        let prepared = prepare_audio(&honest, &VERIFIED).expect("honest declaration is served");
        assert_eq!(prepared.input_ids.len(), 55);
        assert_eq!(prepared.n_frames, 199);
        assert_eq!(prepared.features.len(), 199 * audio::FEATURE_SIZE);
        assert_eq!(prepared.features_mask.len(), 199);

        let liar = MediaItem::new(
            MediaDeclaration::audio(100, bytes.len()),
            "audio/wav".to_string(),
            bytes,
        );
        let err = prepare_audio(&liar, &VERIFIED).expect_err("understated duration is refused");
        assert!(matches!(err, BackendError::Inference(_)), "{err}");
        assert!(err.to_string().contains("admitted for"), "{err}");
    }

    /// Over-declaring is fine — the client simply paid for more than it used.
    #[test]
    fn an_overstated_audio_duration_is_served() {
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
            for _ in 0..16_000 {
                writer.write_sample(0i16).expect("write");
            }
            writer.finalize().expect("finalize");
        }
        let item = MediaItem::new(
            MediaDeclaration::audio(5_000, bytes.len()),
            "audio/wav".to_string(),
            bytes,
        );
        let prepared = prepare_audio(&item, &VERIFIED).expect("served");
        assert!(prepared.input_ids.len() < item.admitted_tokens);
    }
}
