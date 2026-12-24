//! Parity against ground-truth fixtures produced by the real HF processor.
//!
//! Point `GEMMA2_FIXTURES` at the fixture directory (defaults to the sibling
//! `../fixtures-gemma2`).

use gemma2_image::resize::{PassOrder, Precision, ResizeOptions};
use gemma2_image::*;
use std::path::PathBuf;

fn fixtures() -> PathBuf {
    match std::env::var_os("GEMMA2_FIXTURES") {
        Some(p) => PathBuf::from(p),
        None => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fixtures-gemma2"),
    }
}

fn read_f32(name: &str) -> Vec<f32> {
    let raw = std::fs::read(fixtures().join(name)).expect("fixture");
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_i64(name: &str) -> Vec<i64> {
    let raw = std::fs::read(fixtures().join(name)).expect("fixture");
    raw.chunks_exact(8)
        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

fn image_bytes() -> Vec<u8> {
    std::fs::read(fixtures().join("image.png")).expect("image.png")
}

#[test]
fn shapes_and_derived_quantities() {
    let out = preprocess_image(&image_bytes()).unwrap();
    assert_eq!((out.resized_height, out.resized_width), (624, 960));
    assert_eq!((out.grid_rows, out.grid_cols), (39, 60));
    assert_eq!(out.n_real_patches, 2340);
    assert_eq!(out.n_patches, 2520);
    assert_eq!(out.n_soft_tokens, 260);
    assert_eq!(out.pixel_values.len(), 2520 * 768);
    assert_eq!(out.position_ids.len(), 2520 * 2);
}

/// Integer data: must be exact.
#[test]
fn position_ids_exact() {
    let out = preprocess_image(&image_bytes()).unwrap();
    let want = read_i64("image_image_position_ids.bin");
    assert_eq!(want.len(), 2520 * 2);
    let mismatches = out
        .position_ids
        .iter()
        .zip(&want)
        .filter(|(a, b)| a != b)
        .count();
    println!("position_ids mismatches: {mismatches} / {}", want.len());
    assert_eq!(mismatches, 0, "position_ids must match exactly");

    // and the documented invariants
    let pad: Vec<_> = want[2340 * 2..].to_vec();
    assert!(pad.iter().all(|&v| v == -1));
    assert_eq!(pad.len(), 180 * 2);
    let min0 = want.iter().step_by(2).min().unwrap();
    let max0 = want.iter().step_by(2).max().unwrap();
    let min1 = want.iter().skip(1).step_by(2).min().unwrap();
    let max1 = want.iter().skip(1).step_by(2).max().unwrap();
    println!("component 0 range [{min0}, {max0}]  component 1 range [{min1}, {max1}]");
    assert_eq!((*min0, *max0, *min1, *max1), (-1, 59, -1, 38));
}

#[test]
fn input_ids_exact() {
    let out = preprocess_image(&image_bytes()).unwrap();
    let ids = build_image_input_ids(out.n_soft_tokens, &ImageSpecialIds::default());
    let want = read_i64("image_input_ids.bin");
    assert_eq!(ids.len(), want.len(), "token count");
    let mismatches = ids.iter().zip(&want).filter(|(a, b)| a != b).count();
    println!("input_ids mismatches: {mismatches} / {}", want.len());
    assert_eq!(mismatches, 0);

    let mask = build_image_attention_mask(out.n_soft_tokens);
    let want_mask = read_i64("image_attention_mask.bin");
    assert_eq!(mask, want_mask);
}

struct Stats {
    max_abs: f32,
    mean_abs: f64,
    within_1e4: f64,
    within_1e6: f64,
    bit_identical: usize,
    total: usize,
}

fn compare(got: &[f32], want: &[f32]) -> Stats {
    assert_eq!(got.len(), want.len());
    let mut max_abs = 0f32;
    let mut sum = 0f64;
    let mut n4 = 0usize;
    let mut n6 = 0usize;
    let mut bit = 0usize;
    for (a, b) in got.iter().zip(want) {
        let d = (a - b).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum += d as f64;
        if d <= 1e-4 {
            n4 += 1;
        }
        if d <= 1e-6 {
            n6 += 1;
        }
        if a.to_bits() == b.to_bits() {
            bit += 1;
        }
    }
    let total = got.len();
    Stats {
        max_abs,
        mean_abs: sum / total as f64,
        within_1e4: n4 as f64 / total as f64,
        within_1e6: n6 as f64 / total as f64,
        bit_identical: bit,
        total,
    }
}

#[test]
fn pixel_values_bit_exact() {
    let out = preprocess_image(&image_bytes()).unwrap();
    let want = read_f32("image_pixel_values.bin");
    let s = compare(&out.pixel_values, &want);
    println!(
        "pixel_values: max_abs={:.3e} mean_abs={:.3e} within_1e-4={:.6} within_1e-6={:.6} \
         bit_identical={}/{}",
        s.max_abs, s.mean_abs, s.within_1e4, s.within_1e6, s.bit_identical, s.total
    );
    assert_eq!(s.total, 1_935_360);
    assert_eq!(s.bit_identical, s.total, "pixel_values must be bit-identical");
    assert_eq!(s.max_abs, 0.0);
}

/// The padding rows must be exactly zero, and the real rows must land in [0, 1].
#[test]
fn padding_and_range() {
    let out = preprocess_image(&image_bytes()).unwrap();
    let pad = &out.pixel_values[2340 * 768..];
    assert_eq!(pad.len(), 180 * 768);
    assert!(pad.iter().all(|&v| v == 0.0));
    let real = &out.pixel_values[..2340 * 768];
    let lo = real.iter().cloned().fold(f32::INFINITY, f32::min);
    let hi = real.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    println!("pixel_values real range: [{lo}, {hi}]");
    assert!(lo >= 0.0 && hi <= 1.0);
    // every value must be exactly an integer / 255 in f32
    let worst = real
        .iter()
        .map(|&v| {
            let k = (v * 255.0).round();
            ((v * 255.0) - k).abs()
        })
        .fold(0f32, f32::max);
    println!("max distance of v*255 from an integer: {worst:.3e}");
    assert!(worst < 1e-4);
}

/// Report the error of every resize variant that was tried, so the choice is
/// justified rather than asserted.
#[test]
fn resize_variant_sweep() {
    let want = read_f32("image_pixel_values.bin");
    let bytes = image_bytes();

    let variants: Vec<(&str, ResizeOptions)> = vec![
        ("reference: A=-0.5, Auto(14) bits, H-first, u8 round-trip", ResizeOptions::default()),
        (
            "A=-0.75 (PyTorch non-antialias bicubic coefficient)",
            ResizeOptions { a: -0.75, ..Default::default() },
        ),
        (
            "A=-0.5, fixed 15 bits (the sibling Lanczos3 fixture's precision)",
            ResizeOptions { precision: Precision::Fixed(15), ..Default::default() },
        ),
        (
            "A=-0.5, fixed 16 bits",
            ResizeOptions { precision: Precision::Fixed(16), ..Default::default() },
        ),
        (
            "A=-0.5, fixed 22 bits (Pillow's PRECISION_BITS)",
            ResizeOptions { precision: Precision::Fixed(22), ..Default::default() },
        ),
        (
            "A=-0.5, f64 weights (no quantisation), u8 round-trip",
            ResizeOptions { precision: Precision::Float, ..Default::default() },
        ),
        (
            "A=-0.5, Auto bits, vertical pass first",
            ResizeOptions { order: PassOrder::VerticalFirst, ..Default::default() },
        ),
        (
            "A=-0.5, f64 end-to-end (no u8 round-trip between passes)",
            ResizeOptions { u8_roundtrip: false, ..Default::default() },
        ),
        (
            "A=-0.5, antialias=false (support/invscale stretching off)",
            ResizeOptions { antialias: false, ..Default::default() },
        ),
    ];

    println!("\n{:<62} {:>10} {:>11} {:>14}", "variant", "max_abs", "mean_abs", "bit_identical");
    let mut reference_exact = false;
    for (name, opts) in &variants {
        let cfg = ImageConfig { resize: *opts, ..Default::default() };
        let out = preprocess_image_with(&bytes, &cfg).unwrap();
        let s = compare(&out.pixel_values, &want);
        println!(
            "{name:<62} {:>10.3e} {:>11.3e} {:>8}/{}",
            s.max_abs, s.mean_abs, s.bit_identical, s.total
        );
        if name.starts_with("reference") {
            reference_exact = s.bit_identical == s.total;
        }
    }
    assert!(reference_exact);
}

/// Also check the rescale arithmetic in isolation: the reference does an f32 multiply
/// by f32(1/255), not an f64 multiply rounded once.
#[test]
fn rescale_is_a_single_f32_multiply() {
    let want = read_f32("image_pixel_values.bin");
    let scale = RESCALE_FACTOR as f32;
    let mut f32_mismatch = 0usize;
    let mut f64_mismatch = 0usize;
    for &v in want.iter().take(200_000) {
        let level = (v * 255.0).round() as u32;
        let a = level as f32 * scale;
        let b = (level as f64 * RESCALE_FACTOR) as f32;
        if a.to_bits() != v.to_bits() {
            f32_mismatch += 1;
        }
        if b.to_bits() != v.to_bits() {
            f64_mismatch += 1;
        }
    }
    println!(
        "over 200000 samples: f32-multiply mismatches={f32_mismatch}, \
         f64-then-round mismatches={f64_mismatch}"
    );
    assert_eq!(f32_mismatch, 0);
}
