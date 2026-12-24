//! Dump the Rust-produced tensors as little-endian `.bin` so the ONNX end-to-end
//! check can feed them to `vision_encoder.onnx` / `model.onnx`.
//!
//! `cargo run --release --example dump -- <image.png> <out_dir>`

use gemma2_image::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let img = args.next().expect("usage: dump <image> <out_dir>");
    let out = args.next().expect("usage: dump <image> <out_dir>");
    let bytes = std::fs::read(&img)?;
    let r = preprocess_image(&bytes)?;

    eprintln!(
        "resized {}x{} (h x w), grid {}x{} (rows x cols), real patches {}, padded {}, soft tokens {}",
        r.resized_height, r.resized_width, r.grid_rows, r.grid_cols, r.n_real_patches,
        r.n_patches, r.n_soft_tokens
    );

    let dir = std::path::Path::new(&out);
    std::fs::create_dir_all(dir)?;
    let mut pv = Vec::with_capacity(r.pixel_values.len() * 4);
    for v in &r.pixel_values {
        pv.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(dir.join("rs_pixel_values.bin"), &pv)?;

    let mut pos = Vec::with_capacity(r.position_ids.len() * 8);
    for v in &r.position_ids {
        pos.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(dir.join("rs_position_ids.bin"), &pos)?;

    let ids = build_image_input_ids(r.n_soft_tokens, &ImageSpecialIds::default());
    let mut ib = Vec::with_capacity(ids.len() * 8);
    for v in &ids {
        ib.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(dir.join("rs_input_ids.bin"), &ib)?;

    let mask = build_image_attention_mask(r.n_soft_tokens);
    let mut mb = Vec::with_capacity(mask.len() * 8);
    for v in &mask {
        mb.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(dir.join("rs_attention_mask.bin"), &mb)?;

    std::fs::write(
        dir.join("rs_meta.json"),
        format!(
            "{{\"resized_height\":{},\"resized_width\":{},\"grid_rows\":{},\"grid_cols\":{},\
              \"n_real_patches\":{},\"n_patches\":{},\"n_soft_tokens\":{},\"patch_dim\":{}}}\n",
            r.resized_height, r.resized_width, r.grid_rows, r.grid_cols, r.n_real_patches,
            r.n_patches, r.n_soft_tokens, PATCH_DIM
        ),
    )?;
    eprintln!("wrote 5 files to {}", dir.display());
    Ok(())
}
