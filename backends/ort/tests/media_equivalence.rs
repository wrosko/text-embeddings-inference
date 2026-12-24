//! Batch-vs-single equivalence for `/embed_media`, against a real model directory.
//!
//! Batching media means padding: placeholder runs right-padded to a common length, mel frames
//! padded to a common frame count. A padding bug there does not raise — it returns a plausible,
//! finite, **wrong** vector. This test is the thing that catches that: every payload is embedded
//! alone and then again inside batches of up to eight, and the two must agree.
//!
//! It needs a multi-gigabyte ONNX directory, so it cannot run unattended in CI and is skipped
//! unless `TEI_ORT_MEDIA_MODEL` is set. Everything it needs comes from the environment:
//!
//! ```text
//! TEI_ORT_MEDIA_MODEL    model directory (`onnx/model.onnx` + the media graphs)
//! TEI_ORT_MEDIA_DIR      directory of payloads, named so their declarations are derivable:
//!                          `<name>_<width>x<height>.png` / `.jpg` / `.webp`
//!                          `<name>_<duration>ms.wav`
//! TEI_ORT_MEDIA_POOLING  `mean` for EmbeddingGemma 2; `cls` (the default) for OmniDeBERTa
//! TEI_ORT_MEDIA_TOL      maximum tolerated `1 - cosine` (default 1e-5)
//! ```
//!
//! The pass/fail criterion is deliberately **cosine against the single-item run**, not against a
//! stored reference: this test asks "does batching change the answer", which is a question about
//! this build alone and stays meaningful on any device, at any arithmetic.

use std::path::{Path, PathBuf};

use text_embeddings_backend_core::{
    Backend, Embedding, MediaBatch, MediaDeclaration, MediaGeometry, MediaItem, ModelType, Pool,
};
use text_embeddings_backend_ort::OrtBackend;

/// One payload plus the declaration a client would send with it.
struct Payload {
    name: String,
    declaration: MediaDeclaration,
    mime_type: String,
    data: Vec<u8>,
}

impl Payload {
    fn item(&self, geometry: &MediaGeometry) -> MediaItem {
        MediaItem::new(
            self.declaration,
            geometry,
            self.mime_type.clone(),
            self.data.clone(),
        )
        .expect("the fixture's declaration is budgetable")
    }
}

/// Parse `name_<w>x<h>.png` / `name_<ms>ms.wav` into a declaration.
///
/// The declaration has to come from somewhere, and a filename keeps this test free of an image
/// decoder of its own — which matters, because an independent decoder here could agree with a
/// *wrong* one in the backend.
fn payload_from_path(path: &Path) -> Option<Payload> {
    let name = path.file_name()?.to_str()?.to_string();
    let stem = path.file_stem()?.to_str()?;
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    let data = std::fs::read(path).ok()?;
    let declared_bytes = data.len();

    let (declaration, mime_type) = match extension.as_str() {
        "wav" => {
            let tail = stem.rsplit('_').next()?;
            let duration_ms: u64 = tail.strip_suffix("ms")?.parse().ok()?;
            (
                MediaDeclaration::audio(duration_ms, declared_bytes),
                "audio/wav".to_string(),
            )
        }
        "png" | "jpg" | "jpeg" | "webp" => {
            let tail = stem.rsplit('_').next()?;
            let (width, height) = tail.split_once('x')?;
            let mime = match extension.as_str() {
                "png" => "image/png",
                "webp" => "image/webp",
                _ => "image/jpeg",
            };
            (
                MediaDeclaration::sized_image(
                    width.parse().ok()?,
                    height.parse().ok()?,
                    declared_bytes,
                ),
                mime.to_string(),
            )
        }
        _ => return None,
    };

    Some(Payload {
        name,
        declaration,
        mime_type,
        data,
    })
}

fn load_payloads(dir: &Path) -> Vec<Payload> {
    let mut payloads: Vec<Payload> = std::fs::read_dir(dir)
        .expect("TEI_ORT_MEDIA_DIR is readable")
        .filter_map(|entry| payload_from_path(&entry.ok()?.path()))
        .collect();
    // Stable order, so a failure names the same slot on a re-run.
    payloads.sort_by(|a, b| a.name.cmp(&b.name));
    payloads
}

fn pooled(backend: &OrtBackend, batch: MediaBatch) -> Vec<Vec<f32>> {
    let len = batch.len();
    let mut embeddings = backend.embed_media(batch).expect("embed_media succeeded");
    (0..len)
        .map(|i| match embeddings.remove(&i) {
            Some(Embedding::Pooled(v)) => v,
            Some(Embedding::All(_)) => panic!("item {i}: expected a pooled embedding, got tokens"),
            None => panic!("item {i}: no embedding returned"),
        })
        .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "embedding dimensions differ");
    let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
    let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
    dot / (na * nb)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0, f32::max)
}

struct Checker {
    tolerance: f64,
    worst: f64,
    worst_label: String,
    checks: usize,
}

impl Checker {
    fn check(&mut self, label: &str, single: &[f32], batched: &[f32]) {
        let residual = 1.0 - cosine(single, batched);
        self.checks += 1;
        println!(
            "    {label}: 1-cos = {residual:.3e}  max|diff| = {:.3e}",
            max_abs_diff(single, batched)
        );
        assert!(
            residual.abs() <= self.tolerance,
            "{label}: batched embedding differs from the single-item embedding by \
             1-cos = {residual:.3e}, over the {:.1e} tolerance. This is the padding bug this test \
             exists to catch.",
            self.tolerance
        );
        if residual.abs() > self.worst {
            self.worst = residual.abs();
            self.worst_label = label.to_string();
        }
    }
}

#[test]
fn the_same_payload_embeds_identically_alone_and_in_a_batch() {
    let Ok(model) = std::env::var("TEI_ORT_MEDIA_MODEL") else {
        println!("TEI_ORT_MEDIA_MODEL is unset: skipping the real-model equivalence test");
        return;
    };
    let dir = PathBuf::from(
        std::env::var("TEI_ORT_MEDIA_DIR").expect("TEI_ORT_MEDIA_DIR must name a payload directory"),
    );
    let tolerance: f64 = std::env::var("TEI_ORT_MEDIA_TOL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1e-5);
    let pool = match std::env::var("TEI_ORT_MEDIA_POOLING").as_deref() {
        Ok("mean") => Pool::Mean,
        _ => Pool::Cls,
    };

    let backend = OrtBackend::new(
        Path::new(&model),
        "float32".to_string(),
        ModelType::Embedding(pool),
    )
    .expect("the model directory loads");
    let geometry = backend
        .media_geometry()
        .expect("the model directory has media graphs");

    let payloads = load_payloads(&dir);
    assert!(
        payloads.len() >= 4,
        "need at least four payloads in {}, found {}",
        dir.display(),
        payloads.len()
    );
    println!(
        "model={model}\npayloads={:?}\ngeometry={geometry:?}\ntolerance={tolerance:.1e}",
        payloads.iter().map(|p| &p.name).collect::<Vec<_>>()
    );

    // Every payload alone. These are the references everything else is compared against.
    println!("-- singles");
    let singles: Vec<Vec<f32>> = payloads
        .iter()
        .map(|payload| {
            let batch = MediaBatch::from_items(vec![payload.item(&geometry)]);
            let mut rows = pooled(&backend, batch);
            assert_eq!(rows.len(), 1);
            let row = rows.remove(0);
            println!("    {}: dim={}", payload.name, row.len());
            row
        })
        .collect();

    let mut checker = Checker {
        tolerance,
        worst: 0.0,
        worst_label: String::new(),
        checks: 0,
    };

    // 1. The whole set as one ragged batch. This is the case the padding exists for: images of
    //    different geometries have different soft-token counts, clips of different durations have
    //    different frame counts, and both land on one shared axis.
    println!("-- one ragged batch of {}", payloads.len());
    let batch = MediaBatch::from_items(payloads.iter().map(|p| p.item(&geometry)).collect());
    for (slot, row) in pooled(&backend, batch).into_iter().enumerate() {
        checker.check(
            &format!("ragged[{slot}] {}", payloads[slot].name),
            &singles[slot],
            &row,
        );
    }

    // 2. The same set reversed. A row-offset error in the feature splice that happened to cancel
    //    at one ordering cannot cancel at both.
    println!("-- the same batch, reversed");
    let order: Vec<usize> = (0..payloads.len()).rev().collect();
    let batch =
        MediaBatch::from_items(order.iter().map(|&i| payloads[i].item(&geometry)).collect());
    for (slot, row) in pooled(&backend, batch).into_iter().enumerate() {
        let original = order[slot];
        checker.check(
            &format!("reversed[{slot}] {}", payloads[original].name),
            &singles[original],
            &row,
        );
    }

    // 2b. The padding-amount test, and the sharpest one here. A batch of the whole set pads every
    //     item to the same maximum, so it cannot distinguish "padding is handled" from "padding
    //     happens to be harmless at this size". Pairing each payload with the *longest* payload of
    //     its own modality, and then with the *shortest*, varies how much padding that payload
    //     carries while holding everything else fixed: if the mask were not doing its job, the two
    //     pairings would disagree with the single run by different amounts.
    println!("-- pairwise, varying how much padding each item carries");
    let is_audio = |i: usize| payloads[i].name.ends_with(".wav");
    for modality_audio in [true, false] {
        let group: Vec<usize> = (0..payloads.len())
            .filter(|&i| is_audio(i) == modality_audio)
            .collect();
        if group.len() < 2 {
            continue;
        }
        // Longest and shortest by admitted sequence length, which is what drives the padding.
        let longest = *group
            .iter()
            .max_by_key(|&&i| payloads[i].item(&geometry).admitted_tokens)
            .expect("non-empty group");
        let shortest = *group
            .iter()
            .min_by_key(|&&i| payloads[i].item(&geometry).admitted_tokens)
            .expect("non-empty group");
        for &i in &group {
            for (partner, label) in [(longest, "padded-to-longest"), (shortest, "pads-partner")] {
                if partner == i {
                    continue;
                }
                let batch = MediaBatch::from_items(vec![
                    payloads[i].item(&geometry),
                    payloads[partner].item(&geometry),
                ]);
                let rows = pooled(&backend, batch);
                checker.check(
                    &format!("{label}[{}+{}]", payloads[i].name, payloads[partner].name),
                    &singles[i],
                    &rows[0],
                );
                checker.check(
                    &format!("{label}[{}+{}] partner", payloads[i].name, payloads[partner].name),
                    &singles[partner],
                    &rows[1],
                );
            }
        }
    }

    // 3. A batch of eight built by repeating the set, so the shortest payload sits next to the
    //    longest at several offsets and every item appears at more than one position.
    println!("-- a batch of eight");
    let eight: Vec<usize> = (0..8).map(|i| i % payloads.len()).collect();
    let batch =
        MediaBatch::from_items(eight.iter().map(|&i| payloads[i].item(&geometry)).collect());
    let rows = pooled(&backend, batch);
    for (slot, row) in rows.iter().enumerate() {
        checker.check(
            &format!("eight[{slot}] {}", payloads[eight[slot]].name),
            &singles[eight[slot]],
            row,
        );
    }
    // The same payload at two positions of one batch must give the same vector bit for bit: both
    // rows came out of one `Session::run`, so any difference is a splice error rather than
    // arithmetic.
    for (a, b) in (0..rows.len()).flat_map(|a| ((a + 1)..rows.len()).map(move |b| (a, b))) {
        if eight[a] == eight[b] {
            assert_eq!(
                rows[a], rows[b],
                "the same payload at slots {a} and {b} of one batch gave different vectors"
            );
        }
    }

    // 4. Each payload alone in a batch of one, again. Compared with the same tolerance rather than
    //    bit for bit: on CUDA a repeated `Session::run` is not bitwise reproducible even at an
    //    identical batch of one — cuDNN/cuBLAS pick algorithms per call and the result moves in the
    //    last ulp. That is a property of the device, not of batching, and asserting exact equality
    //    here would be asserting something this backend never promised. What *is* asserted bit for
    //    bit is the same payload at two slots of one `Session::run`, above.
    println!("-- batches of one, re-run");
    for (slot, payload) in payloads.iter().enumerate() {
        let batch = MediaBatch::from_items(vec![payload.item(&geometry)]);
        let rows = pooled(&backend, batch);
        checker.check(
            &format!("rerun[1] {}", payload.name),
            &singles[slot],
            &rows[0],
        );
    }

    println!(
        "\nOK: {} batched-vs-single comparisons, worst 1-cos = {:.3e} ({})",
        checker.checks, checker.worst, checker.worst_label
    );
}
