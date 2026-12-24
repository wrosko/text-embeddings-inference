//! EmbeddingGemma 2 image and audio embeddings through the candle backend, against reference
//! embeddings produced by the real HF processor + ONNX graphs.
//!
//! Driven by `TEI_GEMMA2_FIXTURES`, a directory holding the `manifest.json`-described fixtures
//! (`image_pixel_values.bin`, `image_image_position_ids.bin`, `image_input_ids.bin`,
//! `audio_input_features.bin`, `audio_input_features_mask.bin`, `audio_input_ids.bin`, the two
//! `*_sentence_embedding.bin` references, `image.png` and `audio.wav`). Skips when unset.
//!
//! Calibration: the references were produced on CPU. A CPU run of this backend is expected to
//! agree to roughly `1e-6` in cosine (different BLAS summation order), a GPU run to roughly
//! `3e-6` (the same residual stock onnxruntime-CUDA shows against the same references).

use anyhow::Result;
use candle::{Device, Tensor};
use std::path::{Path, PathBuf};
use text_embeddings_backend_candle::{CandleBackend, PreparedMedia};
use text_embeddings_backend_core::{
    Backend, Embedding, MediaBatch, MediaDeclaration, MediaItem, ModelType, Pool,
};

mod common;
use crate::common::download_artifacts;

fn fixtures_dir() -> Option<PathBuf> {
    std::env::var_os("TEI_GEMMA2_FIXTURES").map(PathBuf::from)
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

fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let norm = v
        .iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt() as f32;
    v.iter().map(|x| x / norm).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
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

    let image_input_ids: Vec<u32> = read_i64(&dir.join("image_input_ids.bin"))?
        .into_iter()
        .map(|id| id as u32)
        .collect();
    let pixel_values = read_f32(&dir.join("image_pixel_values.bin"))?;
    let n_patches = pixel_values.len() / 768;
    let pixel_values = Tensor::from_vec(pixel_values, (1, n_patches, 768), &device)?;
    let position_ids = Tensor::from_vec(
        read_i64(&dir.join("image_image_position_ids.bin"))?,
        (1, n_patches, 2),
        &device,
    )?;

    let audio_input_ids: Vec<u32> = read_i64(&dir.join("audio_input_ids.bin"))?
        .into_iter()
        .map(|id| id as u32)
        .collect();
    let input_features = read_f32(&dir.join("audio_input_features.bin"))?;
    let n_frames = input_features.len() / 128;
    let input_features = Tensor::from_vec(input_features, (1, n_frames, 128), &device)?;
    let features_mask = Tensor::from_vec(
        std::fs::read(dir.join("audio_input_features_mask.bin"))?,
        (1, n_frames),
        &device,
    )?;

    Ok(Fixtures {
        image_item: PreparedMedia::Image {
            input_ids: image_input_ids,
            pixel_values,
            position_ids,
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
fn test_embedding_gemma2_media() -> Result<()> {
    let Some(dir) = fixtures_dir() else {
        eprintln!("TEI_GEMMA2_FIXTURES is not set; skipping the EmbeddingGemma 2 media test");
        return Ok(());
    };
    let fixtures = load_fixtures(&dir)?;

    // NOTE: `TEI_GEMMA2_MODEL_DIR` points at a local snapshot directory, for machines that have
    // the checkpoint but no Hub access (a CUDA build container, say)
    let (model_root, dense_paths) = match std::env::var_os("TEI_GEMMA2_MODEL_DIR") {
        Some(dir) => (PathBuf::from(dir), None),
        None => download_artifacts("google/embeddinggemma-2", None, None)?,
    };
    // NOTE: `TEI_GEMMA2_DTYPE` selects the precision (`float32` or `float16`). Half precision is
    // only meaningful on CUDA, where it also selects the flash-attention model when that feature
    // is compiled in; its agreement with the f32 CPU references is necessarily looser
    let dtype = std::env::var("TEI_GEMMA2_DTYPE").unwrap_or_else(|_| "float32".to_string());
    let threshold = if dtype == "float16" { 0.999 } else { 0.9999 };
    println!("dtype {dtype}, acceptance cosine > {threshold}");
    let backend = CandleBackend::new(
        &model_root,
        dtype,
        ModelType::Embedding(Pool::Mean),
        dense_paths,
    )?;
    assert!(backend.supports_media(), "the media towers did not load");

    // 1. The towers on the processor's exact tensors, one item at a time
    let started = std::time::Instant::now();
    let image = backend.embed_media_tensors(std::slice::from_ref(&fixtures.image_item))?;
    let image_ms = started.elapsed().as_secs_f64() * 1e3;
    let started = std::time::Instant::now();
    let audio = backend.embed_media_tensors(std::slice::from_ref(&fixtures.audio_item))?;
    let audio_ms = started.elapsed().as_secs_f64() * 1e3;

    let image = l2_normalize(&image[0]);
    let audio = l2_normalize(&audio[0]);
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

    // 2. Both in one ragged batch (264 and 54 tokens, mixed modalities): exercises the flat
    //    index_add scatter and the padding; each must equal its single-item result
    let both = backend.embed_media_tensors(&[fixtures.audio_item, fixtures.image_item])?;
    let batched_audio = l2_normalize(&both[0]);
    let batched_image = l2_normalize(&both[1]);
    let batch_audio_cos = cosine(&batched_audio, &audio);
    let batch_image_cos = cosine(&batched_image, &image);
    println!(
        "mixed batch vs single: audio 1 - cos = {:.3e}, image 1 - cos = {:.3e}",
        1.0 - batch_audio_cos,
        1.0 - batch_image_cos
    );
    assert!(
        batch_audio_cos > 0.99999,
        "batched audio cosine {batch_audio_cos}"
    );
    assert!(
        batch_image_cos > 0.99999,
        "batched image cosine {batch_image_cos}"
    );

    // 3. The real `Backend::embed_media` path, bytes in: decoders + towers + text stack
    let geometry = backend.media_geometry().expect("geometry");
    let image_item = MediaItem::new(
        MediaDeclaration::sized_image(384, 256, fixtures.image_png.len()),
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
    let image_e2e_cos = cosine(&l2_normalize(image_e2e), &fixtures.image_reference);
    let audio_e2e_cos = cosine(&l2_normalize(audio_e2e), &fixtures.audio_reference);
    println!(
        "bytes-in image: 1 - cos = {:.3e}, {image_e2e_ms:.1} ms; bytes-in audio: 1 - cos = {:.3e}, {audio_e2e_ms:.1} ms",
        1.0 - image_e2e_cos,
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

/// Images of five different geometries (strong downscale, square, portrait, strong upscale,
/// extreme aspect ratio) through the vision tower, against CPU ONNX references.
///
/// Driven by `TEI_GEMMA2_FIXTURES_EXTRA`, a directory holding, per case `<name>`,
/// `<name>_pixel_values.bin` (f32 `[2520, 768]`), `<name>_position_ids.bin` (i64 `[2520, 2]`),
/// `<name>_input_ids.bin` (i64) and `<name>_sentence_embedding.bin` (f32 `[768]`). Skips when
/// unset. Each case has a different number of real patches, hence of soft tokens, so the final
/// all-in-one batch exercises several images with different soft-token counts in one scatter.
#[test]
#[serial_test::serial]
fn test_embedding_gemma2_media_image_shapes() -> Result<()> {
    let Some(dir) = std::env::var_os("TEI_GEMMA2_FIXTURES_EXTRA").map(PathBuf::from) else {
        eprintln!(
            "TEI_GEMMA2_FIXTURES_EXTRA is not set; skipping the EmbeddingGemma 2 image shapes test"
        );
        return Ok(());
    };
    const CASES: [&str; 5] = [
        "big_1920x1280",
        "square_512",
        "tall_300x900",
        "tiny_40x30",
        "wide_1000x50",
    ];

    let device = Device::Cpu;
    let mut items = Vec::with_capacity(CASES.len());
    let mut references = Vec::with_capacity(CASES.len());
    for name in CASES {
        let input_ids: Vec<u32> = read_i64(&dir.join(format!("{name}_input_ids.bin")))?
            .into_iter()
            .map(|id| id as u32)
            .collect();
        let pixel_values = read_f32(&dir.join(format!("{name}_pixel_values.bin")))?;
        let n_patches = pixel_values.len() / 768;
        let pixel_values = Tensor::from_vec(pixel_values, (1, n_patches, 768), &device)?;
        let position_ids = read_i64(&dir.join(format!("{name}_position_ids.bin")))?;
        let n_real = position_ids.chunks_exact(2).filter(|p| p[0] >= 0).count();
        let position_ids = Tensor::from_vec(position_ids, (1, n_patches, 2), &device)?;
        // `<bos> <boi> <image> x n_soft <eoi> <eos>`, and 3x3 pooling over the real patches
        let n_soft = input_ids.len() - 4;
        assert_eq!(n_soft * 9, n_real, "{name}: soft tokens vs real patches");
        items.push(PreparedMedia::Image {
            input_ids,
            pixel_values,
            position_ids,
        });
        references.push(read_f32(
            &dir.join(format!("{name}_sentence_embedding.bin")),
        )?);
    }

    let (model_root, dense_paths) = match std::env::var_os("TEI_GEMMA2_MODEL_DIR") {
        Some(dir) => (PathBuf::from(dir), None),
        None => download_artifacts("google/embeddinggemma-2", None, None)?,
    };
    let dtype = std::env::var("TEI_GEMMA2_DTYPE").unwrap_or_else(|_| "float32".to_string());
    let threshold = if dtype == "float16" { 0.999 } else { 0.9999 };
    println!("dtype {dtype}, acceptance cosine > {threshold}");
    let backend = CandleBackend::new(
        &model_root,
        dtype,
        ModelType::Embedding(Pool::Mean),
        dense_paths,
    )?;
    assert!(backend.supports_media(), "the media towers did not load");

    // 1. One image at a time against its reference
    let mut singles = Vec::with_capacity(CASES.len());
    for ((name, item), reference) in CASES.iter().zip(&items).zip(&references) {
        let started = std::time::Instant::now();
        let embedding = backend.embed_media_tensors(std::slice::from_ref(item))?;
        let ms = started.elapsed().as_secs_f64() * 1e3;
        let embedding = l2_normalize(&embedding[0]);
        let cos = cosine(&embedding, reference);
        println!(
            "{name}: n_soft {}, 1 - cos = {:.3e}, max |diff| {:.3e}, {ms:.1} ms",
            item.input_ids().len() - 4,
            1.0 - cos,
            max_abs_diff(&embedding, reference)
        );
        assert!(cos > threshold, "{name}: cosine {cos}");
        singles.push(embedding);
    }

    // 2. All five in one batch (222..266 soft tokens each): each must equal its single-item result
    let started = std::time::Instant::now();
    let batched = backend.embed_media_tensors(&items)?;
    let ms = started.elapsed().as_secs_f64() * 1e3;
    assert_eq!(batched.len(), CASES.len());
    for ((name, single), batched) in CASES.iter().zip(&singles).zip(&batched) {
        let cos = cosine(&l2_normalize(batched), single);
        println!("{name}: batch of 5 vs single 1 - cos = {:.3e}", 1.0 - cos);
        assert!(cos > 0.99999, "{name}: batched cosine {cos}");
    }
    println!("batch of 5: {ms:.1} ms");

    Ok(())
}
