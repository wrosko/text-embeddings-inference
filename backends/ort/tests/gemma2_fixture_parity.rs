//! Parity of the vendored EmbeddingGemma 2 image preprocessor against tensors dumped from the
//! real `EmbeddingGemma2Processor`.
//!
//! The fixtures are large binary tensors and are not committed, so the test is driven by
//! `TEI_GEMMA2_FIXTURES`, a directory holding `image.png`, `image_pixel_values.bin`
//! (`f32[1, 2520, 768]`) and `image_image_position_ids.bin` (`i64[1, 2520, 2]`). With the variable
//! unset the test reports that it did nothing rather than passing silently.
use std::path::PathBuf;

fn fixtures() -> Option<PathBuf> {
    std::env::var_os("TEI_GEMMA2_FIXTURES").map(PathBuf::from)
}

fn read_f32(path: &PathBuf) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_i64(path: &PathBuf) -> Vec<i64> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

#[test]
fn pixel_values_and_position_ids_are_bit_identical() {
    let Some(dir) = fixtures() else {
        eprintln!("TEI_GEMMA2_FIXTURES is unset; skipping the reference-tensor parity check");
        return;
    };

    let bytes = std::fs::read(dir.join("image.png")).expect("image.png");
    let cfg = text_embeddings_backend_ort::media::gemma2_image::ImageConfig::default();
    let got = text_embeddings_backend_ort::media::gemma2_image::preprocess_image(&bytes, &cfg)
        .expect("preprocesses");

    assert_eq!((got.resized_width, got.resized_height), (960, 624));
    assert_eq!(got.n_soft_tokens, 260);

    let want_pixels = read_f32(&dir.join("image_pixel_values.bin"));
    assert_eq!(got.pixel_values.len(), want_pixels.len());
    let pixel_mismatch = got
        .pixel_values
        .iter()
        .zip(&want_pixels)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();

    let want_positions = read_i64(&dir.join("image_image_position_ids.bin"));
    assert_eq!(got.position_ids.len(), want_positions.len());
    let position_mismatch = got
        .position_ids
        .iter()
        .zip(&want_positions)
        .filter(|(a, b)| a != b)
        .count();

    let max_abs = got
        .pixel_values
        .iter()
        .zip(&want_pixels)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);

    eprintln!(
        "pixel_values: {}/{} mismatched bit patterns, max|diff| = {max_abs:e}; \
         position_ids: {}/{} mismatched",
        pixel_mismatch,
        want_pixels.len(),
        position_mismatch,
        want_positions.len()
    );

    assert_eq!(position_mismatch, 0, "position ids must match exactly");
    assert_eq!(
        pixel_mismatch, 0,
        "pixel_values must be bit-identical; max|diff| = {max_abs:e}"
    );
}
