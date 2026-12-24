//! Diagnostic: show that `antialias` only matters when *downscaling*.
//! `cargo run --release --example aa_probe -- <img> <ref_pixel_values.bin>`
use gemma2_image::{resize::ResizeOptions, *};
fn main() {
    let mut a = std::env::args().skip(1);
    let img = std::fs::read(a.next().unwrap()).unwrap();
    let want: Vec<f32> = std::fs::read(a.next().unwrap())
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    for aa in [true, false] {
        let cfg = ImageConfig {
            resize: ResizeOptions { antialias: aa, ..Default::default() },
            ..Default::default()
        };
        let o = preprocess_image_with(&img, &cfg).unwrap();
        let bad = o.pixel_values.iter().zip(&want).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        let mx = o.pixel_values.iter().zip(&want).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        println!("antialias={aa:<5} non-bit-identical={bad}/{} max_abs={mx:.3e}", want.len());
    }
}
