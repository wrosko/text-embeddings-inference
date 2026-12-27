//! OmniDeBERTa text embeddings through the candle backend, against reference embeddings produced
//! by the real HF tokenizer + ONNX text graph (and cross-checked against PyTorch).
//!
//! Driven by `TEI_OMNIDEBERTA_FIXTURES`, a directory holding `ref_text.json` (`texts` and the
//! matching 768-d `vectors`). Skips when unset.
//!
//! Calibration: the references were produced on CPU. A CPU f32 run of this backend reproduces them
//! to ~1e-11 in cosine. A CUDA f32 run does not — see `threshold` below; the short version is that
//! TEI's `Linear` goes through cuBLASLt, whose f32 compute type `cudarc` pins to TF32.
//!
//! **The `[EMBED]` trap.** `embed_token_pooling` makes the sequence embedding the state *at*
//! `[EMBED]` (id 128009), found by `(input_ids == 128009).argmax(1)`. A plain `tokenizer.json`
//! encode does not insert that token, the `argmax` then returns 0, the model silently pools
//! `[CLS]`, and the cosine lands at 0.83-0.89 — finite, plausible and wrong. So the prompts here
//! are built the way `OmniDebertaProcessor` builds them: `[CLS] [EMBED] ...text... [SEP]`.
//!
//! The token is spliced in after `[CLS]` rather than prefixing the string with `"[EMBED]"`,
//! because `common::load_tokenizer` rewrites the Metaspace pre-tokenizer's `prepend_scheme` to
//! `First`. With a special token in the middle of the string that drops the word-initial `▁` from
//! the segment after it (`task` id 30663 instead of `▁task` id 2204) — one token different from
//! the reference, which on its own costs about 1e-3 of cosine. Encoding the bare text keeps every
//! segment first, so both schemes agree.

use anyhow::Result;
use serde::Deserialize;
use std::path::PathBuf;

use text_embeddings_backend_candle::CandleBackend;
use text_embeddings_backend_core::{Backend, Batch, Embedding, ModelType, Pool};

mod common;
use crate::common::{download_artifacts, load_tokenizer};

const MODEL_ID: &str = "knowledgator/OmniDeBERTa-100M-A30M-Embedder";
const EMBED_TOKEN_ID: u32 = 128009;
const CLS_TOKEN_ID: u32 = 1;

#[derive(Deserialize)]
struct TextReference {
    texts: Vec<String>,
    vectors: Vec<Vec<f32>>,
}

fn fixtures_dir() -> Option<PathBuf> {
    std::env::var_os("TEI_OMNIDEBERTA_FIXTURES").map(PathBuf::from)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut xx, mut yy, mut xy) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x as f64, y as f64);
        xx += x * x;
        yy += y * y;
        xy += x * y;
    }
    xy / (xx * yy).sqrt()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

fn pooled(embedding: &Embedding) -> &[f32] {
    match embedding {
        Embedding::Pooled(values) => values,
        Embedding::All(_) => panic!("expected a pooled embedding"),
    }
}

/// `[CLS] [EMBED] ...text... [SEP]`, as `OmniDebertaProcessor` frames a text request.
fn prompt_ids(tokenizer: &tokenizers::Tokenizer, text: &str) -> Vec<u32> {
    let encoded = tokenizer.encode(text, true).unwrap();
    let ids = encoded.get_ids();
    assert_eq!(
        ids.first(),
        Some(&CLS_TOKEN_ID),
        "expected the encoding to open with [CLS]: {ids:?}"
    );
    let mut prompt = Vec::with_capacity(ids.len() + 1);
    prompt.push(CLS_TOKEN_ID);
    prompt.push(EMBED_TOKEN_ID);
    prompt.extend_from_slice(&ids[1..]);
    prompt
}

fn batch_of(sequences: &[Vec<u32>], pooled_indices: Vec<u32>, raw_indices: Vec<u32>) -> Batch {
    let mut input_ids = Vec::new();
    let mut token_type_ids = Vec::new();
    let mut position_ids = Vec::new();
    let mut cumulative_seq_lengths = vec![0u32];
    let mut max_length = 0u32;
    let mut cumulative = 0u32;
    for ids in sequences {
        let length = ids.len() as u32;
        input_ids.extend_from_slice(ids);
        token_type_ids.extend(std::iter::repeat_n(0u32, ids.len()));
        position_ids.extend(0..length);
        cumulative += length;
        cumulative_seq_lengths.push(cumulative);
        max_length = max_length.max(length);
    }
    Batch {
        input_ids,
        token_type_ids,
        position_ids,
        cumulative_seq_lengths,
        max_length,
        pooled_indices,
        raw_indices,
    }
}

/// Acceptance cosine for this build.
///
/// CPU f32 reproduces the references to ~1e-11. CUDA f32 does not, and not because of anything in
/// this model: `Linear::forward` routes every f32 linear on CUDA through cuBLASLt, and `cudarc`
/// hardcodes `CUBLAS_COMPUTE_32F_FAST_TF32` as the compute type for `Matmul<f32>`
/// (`cudarc/src/cublaslt/safe.rs`, `impl Matmul<f32> for CudaBlasLT`). So the projections run at
/// TF32's ~10 mantissa bits while the attention scores and the disentangled term, which go through
/// `Tensor::matmul`, stay at full f32 (candle defaults `gemm_reduced_precision_f32` to false).
/// Measured here: 1 - cos = 1.0e-5, max |diff| 5.0e-4. EmbeddingGemma 2's own f32 GPU test accepts
/// 0.9999 against its CPU-made references for the same reason.
fn threshold(dtype: &str) -> f64 {
    match (cfg!(feature = "cuda"), dtype) {
        (false, "float32") => 0.999999,
        (true, "float32") => 0.9999,
        _ => 0.9995,
    }
}

fn load_backend(model_root: &std::path::Path) -> Result<CandleBackend> {
    Ok(CandleBackend::new(
        model_root,
        "float32".to_string(),
        ModelType::Embedding(Pool::Cls),
        None,
    )?)
}

#[test]
fn test_omni_deberta_text() -> Result<()> {
    let Some(fixtures) = fixtures_dir() else {
        eprintln!("TEI_OMNIDEBERTA_FIXTURES is unset, skipping");
        return Ok(());
    };
    let reference: TextReference =
        serde_json::from_slice(&std::fs::read(fixtures.join("ref_text.json"))?)?;

    let (model_root, _) = download_artifacts(MODEL_ID, None, None)?;
    let tokenizer = load_tokenizer(&model_root)?;
    let backend = load_backend(&model_root)?;
    let threshold = threshold("float32");
    println!("acceptance cosine > {threshold}");

    // One sequence at a time: the per-request path, and the one the references were made on.
    for (index, text) in reference.texts.iter().enumerate() {
        let ids = prompt_ids(&tokenizer, text);
        let embeddings = backend.embed(batch_of(&[ids], vec![0], vec![]))?;
        let embedding = pooled(&embeddings[&0]);
        let expected = &reference.vectors[index];

        let cos = cosine(embedding, expected);
        let max_abs = max_abs_diff(embedding, expected);
        println!("text {index}: cosine {cos:.12} max_abs {max_abs:.3e}");
        assert!(
            cos >= threshold,
            "text {index} cosine {cos} below {threshold} (max_abs {max_abs})"
        );
    }

    Ok(())
}

#[test]
fn test_omni_deberta_text_batch_matches_single() -> Result<()> {
    let Some(fixtures) = fixtures_dir() else {
        eprintln!("TEI_OMNIDEBERTA_FIXTURES is unset, skipping");
        return Ok(());
    };
    let reference: TextReference =
        serde_json::from_slice(&std::fs::read(fixtures.join("ref_text.json"))?)?;

    let (model_root, _) = download_artifacts(MODEL_ID, None, None)?;
    let tokenizer = load_tokenizer(&model_root)?;
    let backend = load_backend(&model_root)?;

    // The four fixtures have different lengths (23, 21, 16 and 16 tokens), so the short ones are
    // padded inside the batch: this checks that padded keys really are masked out of the
    // disentangled scores and that `[EMBED]` is still located per sequence.
    let sequences: Vec<Vec<u32>> = reference
        .texts
        .iter()
        .map(|text| prompt_ids(&tokenizer, text))
        .collect();
    let indices: Vec<u32> = (0..sequences.len() as u32).collect();
    let embeddings = backend.embed(batch_of(&sequences, indices, vec![]))?;
    let threshold = threshold("float32");

    for (index, expected) in reference.vectors.iter().enumerate() {
        let embedding = pooled(&embeddings[&index]);
        let cos = cosine(embedding, expected);
        let max_abs = max_abs_diff(embedding, expected);
        println!("batched text {index}: cosine {cos:.12} max_abs {max_abs:.3e}");
        assert!(
            cos >= threshold,
            "batched text {index} cosine {cos} below {threshold} (max_abs {max_abs})"
        );
    }

    Ok(())
}

/// Without `[EMBED]` the model pools `[CLS]` and still returns a finite, plausible vector. This
/// pins that failure mode down so a regression cannot pass unnoticed as "close enough".
#[test]
fn test_omni_deberta_without_embed_token_pools_cls() -> Result<()> {
    let Some(fixtures) = fixtures_dir() else {
        eprintln!("TEI_OMNIDEBERTA_FIXTURES is unset, skipping");
        return Ok(());
    };
    let reference: TextReference =
        serde_json::from_slice(&std::fs::read(fixtures.join("ref_text.json"))?)?;

    let (model_root, _) = download_artifacts(MODEL_ID, None, None)?;
    let tokenizer = load_tokenizer(&model_root)?;
    let backend = load_backend(&model_root)?;

    let ids: Vec<u32> = tokenizer
        .encode(reference.texts[0].as_str(), true)
        .unwrap()
        .get_ids()
        .to_vec();
    assert!(!ids.contains(&EMBED_TOKEN_ID));
    let embeddings = backend.embed(batch_of(&[ids], vec![0], vec![]))?;
    let cos = cosine(pooled(&embeddings[&0]), &reference.vectors[0]);
    println!("without [EMBED]: cosine {cos:.6}");
    assert!(
        (0.80..0.95).contains(&cos),
        "expected the known `[CLS]`-pooling cosine band, got {cos}"
    );

    Ok(())
}
