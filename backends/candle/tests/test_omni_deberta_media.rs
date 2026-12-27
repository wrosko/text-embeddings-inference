//! OmniDeBERTa image and audio embeddings through the candle backend, against reference
//! embeddings produced by the real HF processor + ONNX graphs.
//!
//! Driven by `TEI_OMNIDEBERTA_FIXTURES`, a directory holding the `manifest.json`-described
//! fixtures (`image_input_ids.bin`, `image_pixel_values.bin`, `audio_input_ids.bin`,
//! `audio_input_features.bin`, `audio_input_features_mask.bin`, the two `*_sentence_embedding.bin`
//! references, `image.png` and `audio.wav`). Skips when unset.
//!
//! Calibration: the references were produced on CPU from the ONNX graphs. A CPU f32 run of this
//! backend reproduces them to ~7e-12 in cosine. A CUDA f32 run is looser, for a reason that has
//! nothing to do with this model — see `threshold` below. For contrast the ort backend reaches
//! 2.442e-08 (image) and 1.968e-08 (audio) against these same files on GPU, where the graph's
//! matmuls are not routed through cuBLASLt's TF32 path.
//!
//! Unlike the text fixtures there is no `[EMBED]` trap to sidestep here: the media framing
//! (`MediaTokens::image_input_ids` / `audio_input_ids`) carries the token itself, and
//! `image_input_ids.bin` has it at position 1.

use anyhow::Result;
use candle::{Device, Tensor};
use std::path::{Path, PathBuf};

use text_embeddings_backend_candle::{CandleBackend, PreparedMedia};
use text_embeddings_backend_core::{
    Backend, Embedding, MediaBatch, MediaDeclaration, MediaItem, ModelType, Pool,
};

mod common;
use crate::common::download_artifacts;

const MODEL_ID: &str = "knowledgator/OmniDeBERTa-100M-A30M-Embedder";
const EMBED_TOKEN_ID: u32 = 128009;

fn fixtures_dir() -> Option<PathBuf> {
    std::env::var_os("TEI_OMNIDEBERTA_FIXTURES").map(PathBuf::from)
}

fn read_f32(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn read_i64(path: &Path) -> Result<Vec<i64>> {
    let bytes = std::fs::read(path)?;
    Ok(bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect())
}

fn read_ids(path: &Path) -> Result<Vec<u32>> {
    Ok(read_i64(path)?.into_iter().map(|id| id as u32).collect())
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

struct Fixtures {
    image_item: PreparedMedia,
    audio_item: PreparedMedia,
    image_reference: Vec<f32>,
    audio_reference: Vec<f32>,
    image_png: Vec<u8>,
    audio_wav: Vec<u8>,
}

fn load_fixtures(dir: &Path) -> Result<Fixtures> {
    let device = Device::Cpu;

    let image_input_ids = read_ids(&dir.join("image_input_ids.bin"))?;
    assert!(
        image_input_ids.contains(&EMBED_TOKEN_ID),
        "the image framing lost its `[EMBED]` token"
    );
    let pixel_values = read_f32(&dir.join("image_pixel_values.bin"))?;
    let side = (pixel_values.len() / 3) as f64;
    let side = side.sqrt() as usize;
    assert_eq!(side * side * 3, pixel_values.len(), "not a square image");
    let pixel_values = Tensor::from_vec(pixel_values, (1, 3, side, side), &device)?;

    let audio_input_ids = read_ids(&dir.join("audio_input_ids.bin"))?;
    let input_features = read_f32(&dir.join("audio_input_features.bin"))?;
    let n_frames = input_features.len() / 128;
    let input_features = Tensor::from_vec(input_features, (1, n_frames, 128), &device)?;
    let features_mask = Tensor::from_vec(
        std::fs::read(dir.join("audio_input_features_mask.bin"))?,
        (1, n_frames),
        &device,
    )?;

    Ok(Fixtures {
        image_item: PreparedMedia::OmniDebertaImage {
            input_ids: image_input_ids,
            pixel_values,
        },
        audio_item: PreparedMedia::Audio {
            input_ids: audio_input_ids,
            input_features,
            features_mask,
        },
        image_reference: read_f32(&dir.join("image_sentence_embedding.bin"))?,
        audio_reference: read_f32(&dir.join("audio_sentence_embedding.bin"))?,
        image_png: std::fs::read(dir.join("image.png"))?,
        audio_wav: std::fs::read(dir.join("audio.wav"))?,
    })
}

#[test]
#[serial_test::serial]
fn test_omni_deberta_media() -> Result<()> {
    let Some(dir) = fixtures_dir() else {
        eprintln!("TEI_OMNIDEBERTA_FIXTURES is not set; skipping the OmniDeBERTa media test");
        return Ok(());
    };
    let fixtures = load_fixtures(&dir)?;

    // NOTE: `TEI_OMNIDEBERTA_MODEL_DIR` points at a local snapshot directory, for machines that
    // have the checkpoint but no Hub access (a CUDA build container, say).
    let (model_root, dense_paths) = match std::env::var_os("TEI_OMNIDEBERTA_MODEL_DIR") {
        Some(dir) => (PathBuf::from(dir), None),
        None => download_artifacts(MODEL_ID, None, None)?,
    };
    // NOTE: `TEI_OMNIDEBERTA_DTYPE` selects the precision. Half precision is only meaningful on
    // CUDA, and its agreement with the f32 CPU references is necessarily looser.
    let dtype = std::env::var("TEI_OMNIDEBERTA_DTYPE").unwrap_or_else(|_| "float32".to_string());
    let threshold = threshold(&dtype);
    println!("dtype {dtype}, acceptance cosine > {threshold}");

    let backend = CandleBackend::new(
        &model_root,
        dtype,
        ModelType::Embedding(Pool::Cls),
        dense_paths,
    )?;
    assert!(backend.supports_media(), "the media stems did not load");

    // 1. The stems and trunk on the processor's exact tensors, one item at a time. The model
    //    normalizes its own `pooler_output`, so these come back unit-length already.
    let started = std::time::Instant::now();
    let image = backend.embed_media_tensors(std::slice::from_ref(&fixtures.image_item))?;
    let image_ms = started.elapsed().as_secs_f64() * 1e3;
    let started = std::time::Instant::now();
    let audio = backend.embed_media_tensors(std::slice::from_ref(&fixtures.audio_item))?;
    let audio_ms = started.elapsed().as_secs_f64() * 1e3;

    let image = image[0].clone();
    let audio = audio[0].clone();
    let image_cos = cosine(&image, &fixtures.image_reference);
    let audio_cos = cosine(&audio, &fixtures.audio_reference);
    println!(
        "image: cosine {image_cos:.9} (1 - cos = {:.3e}), max |diff| {:.3e}, {image_ms:.1} ms",
        1.0 - image_cos,
        max_abs_diff(&image, &fixtures.image_reference)
    );
    println!(
        "audio: cosine {audio_cos:.9} (1 - cos = {:.3e}), max |diff| {:.3e}, {audio_ms:.1} ms",
        1.0 - audio_cos,
        max_abs_diff(&audio, &fixtures.audio_reference)
    );
    assert!(image_cos > threshold, "image cosine {image_cos}");
    assert!(audio_cos > threshold, "audio cosine {audio_cos}");

    // 2. Both in one call, mixed modalities and lengths (261 and 55 ids). Each item is encoded on
    //    its own, so this pins that the loop keeps item order and does not leak state between
    //    modalities — notably the 2-D relative positions, which only the image sequence uses.
    let both = backend.embed_media_tensors(&[fixtures.audio_item, fixtures.image_item])?;
    let batch_audio_cos = cosine(&both[0], &audio);
    let batch_image_cos = cosine(&both[1], &image);
    println!(
        "mixed batch vs single: audio 1 - cos = {:.3e}, image 1 - cos = {:.3e}",
        1.0 - batch_audio_cos,
        1.0 - batch_image_cos
    );
    assert!(
        batch_audio_cos > 0.9999999,
        "batched audio cosine {batch_audio_cos}"
    );
    assert!(
        batch_image_cos > 0.9999999,
        "batched image cosine {batch_image_cos}"
    );

    // 3. The real `Backend::embed_media` path, bytes in: `backends/media`'s decoders (fixed-square
    //    resize, log-mel) plus the stems and the trunk.
    let geometry = backend.media_geometry().expect("geometry");
    let image_item = MediaItem::new(
        MediaDeclaration::sized_image(256, 256, fixtures.image_png.len()),
        &geometry,
        "image/png".to_string(),
        fixtures.image_png,
    )?;
    let audio_item = MediaItem::new(
        MediaDeclaration::audio(2_000, fixtures.audio_wav.len()),
        &geometry,
        "audio/wav".to_string(),
        fixtures.audio_wav,
    )?;
    let started = std::time::Instant::now();
    let embeddings = backend.embed_media(MediaBatch::from_items(vec![image_item]))?;
    let image_e2e_ms = started.elapsed().as_secs_f64() * 1e3;
    let Some(Embedding::Pooled(image_e2e)) = embeddings.get(&0) else {
        panic!("no pooled image embedding");
    };
    let started = std::time::Instant::now();
    let embeddings = backend.embed_media(MediaBatch::from_items(vec![audio_item]))?;
    let audio_e2e_ms = started.elapsed().as_secs_f64() * 1e3;
    let Some(Embedding::Pooled(audio_e2e)) = embeddings.get(&0) else {
        panic!("no pooled audio embedding");
    };
    let image_e2e_cos = cosine(image_e2e, &fixtures.image_reference);
    let audio_e2e_cos = cosine(audio_e2e, &fixtures.audio_reference);
    println!(
        "image bytes-in: cosine {image_e2e_cos:.9} (1 - cos = {:.3e}), {image_e2e_ms:.1} ms",
        1.0 - image_e2e_cos
    );
    println!(
        "audio bytes-in: cosine {audio_e2e_cos:.9} (1 - cos = {:.3e}), {audio_e2e_ms:.1} ms",
        1.0 - audio_e2e_cos
    );
    assert!(
        image_e2e_cos > threshold,
        "bytes-in image cosine {image_e2e_cos}"
    );
    assert!(
        audio_e2e_cos > threshold,
        "bytes-in audio cosine {audio_e2e_cos}"
    );

    Ok(())
}

/// The sort-and-batch expert router, on a sequence that actually needs it.
///
/// Every shipped fixture is single-modality, so every token — special tokens included — routes to
/// its medium's expert, the permutation collapses to the identity and the fast path answers. This
/// prompt puts real words after the clip: the words take the text expert and everything else the
/// audio expert, so the permutation, the per-group GEMMs, the skipped empty image group and the
/// un-permute are all on the hook. The reference `[8, 0, 55]` grouping comes from the HF
/// implementation's own `get_expert_routing`.
///
/// `audio_text_input_ids.bin` and `audio_text_sentence_embedding.bin` were produced by the HF
/// PyTorch implementation in f32, which agrees with the shipped ONNX-derived fixtures to 1e-11 on
/// all three single-modality paths.
#[test]
#[serial_test::serial]
fn test_omni_deberta_mixed_modality_expert_routing() -> Result<()> {
    let Some(dir) = fixtures_dir() else {
        eprintln!("TEI_OMNIDEBERTA_FIXTURES is not set; skipping");
        return Ok(());
    };
    let ids_path = dir.join("audio_text_input_ids.bin");
    if !ids_path.exists() {
        eprintln!("audio_text_input_ids.bin is absent; skipping the mixed-modality case");
        return Ok(());
    }
    let fixtures = load_fixtures(&dir)?;
    let PreparedMedia::Audio {
        input_features,
        features_mask,
        ..
    } = fixtures.audio_item
    else {
        panic!("the audio fixture is not an audio item");
    };

    let (model_root, dense_paths) = match std::env::var_os("TEI_OMNIDEBERTA_MODEL_DIR") {
        Some(dir) => (PathBuf::from(dir), None),
        None => download_artifacts(MODEL_ID, None, None)?,
    };
    let dtype = std::env::var("TEI_OMNIDEBERTA_DTYPE").unwrap_or_else(|_| "float32".to_string());
    let threshold = threshold(&dtype);
    let backend = CandleBackend::new(
        &model_root,
        dtype,
        ModelType::Embedding(Pool::Cls),
        dense_paths,
    )?;

    let item = PreparedMedia::Audio {
        input_ids: read_ids(&ids_path)?,
        input_features,
        features_mask,
    };
    let expected = read_f32(&dir.join("audio_text_sentence_embedding.bin"))?;
    let embedding = backend.embed_media_tensors(std::slice::from_ref(&item))?;
    let cos = cosine(&embedding[0], &expected);
    println!(
        "audio + text: cosine {cos:.9} (1 - cos = {:.3e}), max |diff| {:.3e}",
        1.0 - cos,
        max_abs_diff(&embedding[0], &expected)
    );
    assert!(cos > threshold, "mixed-modality cosine {cos}");

    Ok(())
}
