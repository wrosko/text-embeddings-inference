//! Parity on additional sizes, generated with the same reference code path.
//!
//! The shipped fixture only exercises an **upscale** on both axes, where the
//! antialias support/invscale stretching is inactive. `big_1920x1280` downscales
//! 1280x1920 -> 624x960, which is the only case here that actually exercises
//! `support = 2 * scale` and `invscale = 1/scale`.
//!
//! Set `GEMMA2_EXTRA_FIXTURES` to override the directory; skipped if absent.

use gemma2_image::*;
use std::path::PathBuf;

fn dir() -> Option<PathBuf> {
    let p = match std::env::var_os("GEMMA2_EXTRA_FIXTURES") {
        Some(p) => PathBuf::from(p),
        None => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fixtures-gemma2-extra"),
    };
    p.is_dir().then_some(p)
}

fn read_f32(p: &std::path::Path) -> Vec<f32> {
    std::fs::read(p)
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_i64(p: &std::path::Path) -> Vec<i64> {
    std::fs::read(p)
        .unwrap()
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

#[test]
fn extra_sizes_bit_exact() {
    let Some(d) = dir() else {
        eprintln!("extra fixtures not present, skipping");
        return;
    };
    let cases = [
        ("big_1920x1280", 624usize, 960usize, 260usize),
        ("tall_300x900", 1344, 432, 252),
        ("square_512", 768, 768, 256),
        ("tiny_40x30", 672, 912, 266),
        ("wide_1000x50", 144, 3552, 222),
    ];
    let mut all_exact = true;
    for (name, th, tw, soft) in cases {
        let bytes = std::fs::read(d.join(format!("{name}.png"))).unwrap();
        let out = preprocess_image(&bytes).unwrap();
        assert_eq!((out.resized_height, out.resized_width), (th, tw), "{name} target size");
        assert_eq!(out.n_soft_tokens, soft, "{name} soft tokens");
        assert_eq!(out.grid_rows * out.grid_cols, out.n_real_patches);
        assert_eq!(soft_tokens_for(out.grid_rows, out.grid_cols), soft);

        let want_pv = read_f32(&d.join(format!("{name}_pixel_values.bin")));
        let want_pos = read_i64(&d.join(format!("{name}_position_ids.bin")));
        let pv_bad = out
            .pixel_values
            .iter()
            .zip(&want_pv)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let pv_max = out
            .pixel_values
            .iter()
            .zip(&want_pv)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let pos_bad = out.position_ids.iter().zip(&want_pos).filter(|(a, b)| a != b).count();
        println!(
            "{name:<16} {th:>5}x{tw:<5} grid {:>3}x{:<3} soft {soft:>4}  \
             pixel_values: {} non-bit-identical (max_abs {pv_max:.3e}) / {}  position_ids: {pos_bad} mismatches",
            out.grid_rows,
            out.grid_cols,
            pv_bad,
            want_pv.len()
        );
        if pv_bad != 0 || pos_bad != 0 {
            all_exact = false;
        }
    }
    assert!(all_exact, "all extra sizes must be bit-exact");
}
