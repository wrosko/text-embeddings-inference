//! Steady-state latency of the OmniDeBERTa candle backend, for comparison against the ort
//! backend's figures on the same machine.
//!
//! Opt-in: set `TEI_OMNIDEBERTA_BENCH` (iteration count, e.g. `50`) as well as
//! `TEI_OMNIDEBERTA_FIXTURES`. Without it the test skips, so it never slows the normal suite.
//!
//! These are **in-process backend** timings: tokenization, HTTP, queueing and the router's
//! batching are all outside them. The ort reference figures quoted in the branch notes
//! (text 9.95 ms, image 6.49 ms, audio 4.80 ms) were taken through the router, so they include
//! that overhead and are not directly comparable — read these as the model's own cost.

use anyhow::Result;
use candle::{Device, Tensor};
use std::path::{Path, PathBuf};
use std::time::Instant;

use text_embeddings_backend_candle::{CandleBackend, PreparedMedia};
use text_embeddings_backend_core::{Backend, Batch, ModelType, Pool};

mod common;
use crate::common::download_artifacts;

const MODEL_ID: &str = "knowledgator/OmniDeBERTa-100M-A30M-Embedder";
const EMBED_TOKEN_ID: u32 = 128009;
const CLS_TOKEN_ID: u32 = 1;
const SEP_TOKEN_ID: u32 = 2;

fn read_f32(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn read_ids(path: &Path) -> Result<Vec<u32>> {
    let bytes = std::fs::read(path)?;
    Ok(bytes
        .chunks_exact(8)
        .map(|c| {
            i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as u32
        })
        .collect())
}

/// Median and p90 of `iterations` timed calls, after `iterations / 5` untimed warm-ups.
fn measure(label: &str, iterations: usize, mut call: impl FnMut() -> Result<()>) -> Result<()> {
    for _ in 0..(iterations / 5).max(1) {
        call()?;
    }
    let mut samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let started = Instant::now();
        call()?;
        samples.push(started.elapsed().as_secs_f64() * 1e3);
    }
    samples.sort_by(f64::total_cmp);
    let median = samples[samples.len() / 2];
    let p90 = samples[(samples.len() * 9 / 10).min(samples.len() - 1)];
    println!(
        "{label:<22} median {median:7.2} ms   p90 {p90:7.2} ms   min {:7.2} ms   n={iterations}",
        samples[0]
    );
    Ok(())
}

fn text_batch(sequences: &[Vec<u32>]) -> Batch {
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
        pooled_indices: (0..sequences.len() as u32).collect(),
        raw_indices: vec![],
    }
}

/// A synthetic `[CLS] [EMBED] ... [SEP]` prompt of `len` tokens, so length can be swept without a
/// tokenizer. The filler ids are ordinary words, which is what matters: they all take the text
/// expert, exactly as a real prompt does.
fn synthetic_prompt(len: usize) -> Vec<u32> {
    let mut ids = Vec::with_capacity(len);
    ids.push(CLS_TOKEN_ID);
    ids.push(EMBED_TOKEN_ID);
    for i in 0..len.saturating_sub(3) {
        ids.push(1000 + (i as u32 % 5000));
    }
    ids.push(SEP_TOKEN_ID);
    ids
}

#[test]
#[serial_test::serial]
fn bench_omni_deberta() -> Result<()> {
    let Ok(iterations) = std::env::var("TEI_OMNIDEBERTA_BENCH") else {
        eprintln!("TEI_OMNIDEBERTA_BENCH is not set; skipping the benchmark");
        return Ok(());
    };
    let iterations: usize = iterations.parse().unwrap_or(50);
    let Some(fixtures) = std::env::var_os("TEI_OMNIDEBERTA_FIXTURES").map(PathBuf::from) else {
        eprintln!("TEI_OMNIDEBERTA_FIXTURES is not set; skipping the benchmark");
        return Ok(());
    };

    let (model_root, dense_paths) = match std::env::var_os("TEI_OMNIDEBERTA_MODEL_DIR") {
        Some(dir) => (PathBuf::from(dir), None),
        None => download_artifacts(MODEL_ID, None, None)?,
    };
    let dtype = std::env::var("TEI_OMNIDEBERTA_DTYPE").unwrap_or_else(|_| "float32".to_string());
    println!("dtype {dtype}, {iterations} timed iterations after warm-up\n");
    let backend = CandleBackend::new(
        &model_root,
        dtype,
        ModelType::Embedding(Pool::Cls),
        dense_paths,
    )?;

    // Text: a length sweep at batch 1, then a batch sweep at a fixed length. The model is
    // launch-bound at these sizes, so both axes are worth seeing side by side.
    for len in [23usize, 64, 128, 256, 512] {
        let prompt = synthetic_prompt(len);
        let sequences = [prompt];
        measure(&format!("text 1x{len}"), iterations, || {
            backend.embed(text_batch(&sequences))?;
            Ok(())
        })?;
    }
    for size in [8usize, 32] {
        let sequences: Vec<Vec<u32>> = (0..size).map(|_| synthetic_prompt(64)).collect();
        measure(&format!("text {size}x64"), iterations, || {
            backend.embed(text_batch(&sequences))?;
            Ok(())
        })?;
    }

    // Media, on the fixtures' exact tensors so the decoders are out of the measurement.
    let device = Device::Cpu;
    let pixel_values = read_f32(&fixtures.join("image_pixel_values.bin"))?;
    let side = ((pixel_values.len() / 3) as f64).sqrt() as usize;
    let image_item = PreparedMedia::OmniDebertaImage {
        input_ids: read_ids(&fixtures.join("image_input_ids.bin"))?,
        pixel_values: Tensor::from_vec(pixel_values, (1, 3, side, side), &device)?,
    };
    let input_features = read_f32(&fixtures.join("audio_input_features.bin"))?;
    let n_frames = input_features.len() / 128;
    let audio_item = PreparedMedia::Audio {
        input_ids: read_ids(&fixtures.join("audio_input_ids.bin"))?,
        input_features: Tensor::from_vec(input_features, (1, n_frames, 128), &device)?,
        features_mask: Tensor::from_vec(
            std::fs::read(fixtures.join("audio_input_features_mask.bin"))?,
            (1, n_frames),
            &device,
        )?,
    };

    println!();
    measure("image 1x261", iterations, || {
        backend.embed_media_tensors(std::slice::from_ref(&image_item))?;
        Ok(())
    })?;
    measure("audio 1x55", iterations, || {
        backend.embed_media_tensors(std::slice::from_ref(&audio_item))?;
        Ok(())
    })?;

    Ok(())
}
