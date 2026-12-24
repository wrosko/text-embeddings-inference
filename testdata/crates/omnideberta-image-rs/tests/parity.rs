//! Parity tests against ground-truth fixtures generated from the real HuggingFace
//! `OmniDebertaProcessor` (torchvision backend).

use omnideberta_image::{
    build_image_attention_mask, build_image_input_ids, preprocess_image, preprocess_image_with,
    resize, ResizeBackend, IMAGE_SIZE, NUM_PATCHES,
};
use std::path::PathBuf;

fn fixtures() -> PathBuf {
    PathBuf::from(
        std::env::var("OMNIDEBERTA_FIXTURES").unwrap_or_else(|_| {
            "/tmp/claude-1000/-home-klistertips-projects/5d3a4c80-469d-4cc7-a656-f5ef19588bba/scratchpad/fixtures-rs".into()
        }),
    )
}

fn read(name: &str) -> Vec<u8> {
    let p = fixtures().join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("cannot read fixture {}: {e}", p.display()))
}

fn read_f32(name: &str) -> Vec<f32> {
    read(name)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_i64(name: &str) -> Vec<i64> {
    read(name)
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[derive(Debug)]
struct Stats {
    max_abs: f64,
    mean_abs: f64,
    frac_1e4: f64,
    frac_1e2: f64,
    n_exact: usize,
    n: usize,
}

fn compare(got: &[f32], exp: &[f32]) -> Stats {
    assert_eq!(got.len(), exp.len(), "length mismatch");
    let mut max_abs = 0f64;
    let mut sum = 0f64;
    let (mut n1e4, mut n1e2, mut n_exact) = (0usize, 0usize, 0usize);
    for (g, e) in got.iter().zip(exp) {
        let d = (*g as f64 - *e as f64).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum += d;
        if d < 1e-4 {
            n1e4 += 1;
        }
        if d < 1e-2 {
            n1e2 += 1;
        }
        if g.to_bits() == e.to_bits() {
            n_exact += 1;
        }
    }
    let n = got.len();
    Stats {
        max_abs,
        mean_abs: sum / n as f64,
        frac_1e4: n1e4 as f64 / n as f64,
        frac_1e2: n1e2 as f64 / n as f64,
        n_exact,
        n,
    }
}

fn report(label: &str, s: &Stats) {
    println!(
        "{label:<34} max={:.6e}  mean={:.6e}  <1e-4={:.6}  <1e-2={:.6}  bitexact={}/{}",
        s.max_abs, s.mean_abs, s.frac_1e4, s.frac_1e2, s.n_exact, s.n
    );
}

/// The headline test: the default pipeline must match the fixture bit-for-bit.
#[test]
fn pixel_values_match_fixture() {
    let exp = read_f32("image_pixel_values.bin");
    assert_eq!(exp.len(), 3 * IMAGE_SIZE * IMAGE_SIZE, "fixture shape");

    let got = preprocess_image(&read("image.png")).expect("preprocess");
    let s = compare(&got, &exp);
    println!("\n=== pixel_values parity (backend = Exact) ===");
    report("Exact (torchvision-compatible)", &s);

    assert_eq!(
        s.n_exact,
        s.n,
        "expected bit-exact parity, {} of {} elements differ (max {:.3e})",
        s.n - s.n_exact,
        s.n,
        s.max_abs
    );
    assert_eq!(s.max_abs, 0.0);
}

/// Empirical comparison of every resize backend, with concrete numbers.
#[test]
fn compare_resize_backends() {
    let exp = read_f32("image_pixel_values.bin");
    let bytes = read("image.png");

    println!("\n=== resize backend comparison (pixel_values, 196608 elements) ===");
    let mut results = vec![];
    for (name, backend) in [
        ("Exact (15-bit fixed point)", ResizeBackend::Exact),
        ("fast_image_resize Lanczos3", ResizeBackend::FastImageResize),
        ("image crate Lanczos3", ResizeBackend::ImageCrate),
        (
            "Lanczos3 no support scaling",
            ResizeBackend::NoSupportScaling,
        ),
    ] {
        let got = preprocess_image_with(&bytes, backend).expect("preprocess");
        let s = compare(&got, &exp);
        report(name, &s);
        results.push((name, s));
    }

    // Show that Pillow's 22-bit weight precision leaves a handful of pixels off by one
    // u8 level, i.e. the fixture really came from torchvision's 15-bit int16 kernel.
    println!("\n=== weight-precision sweep (same kernel, differing PRECISION_BITS) ===");
    let img = image::load_from_memory(&bytes).unwrap().to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let src = img.into_raw();
    for pb in [12u32, 14, 15, 16, 18, 22] {
        let r = resize::resize_lanczos3_with_precision(&src, w, h, IMAGE_SIZE, IMAGE_SIZE, 3, pb);
        let plane = IMAGE_SIZE * IMAGE_SIZE;
        let mut got = vec![0f32; 3 * plane];
        for c in 0..3 {
            for p in 0..plane {
                got[c * plane + p] = ((r[p * 3 + c] as f64 * (1.0 / 255.0) - 0.5) / 0.5) as f32;
            }
        }
        let s = compare(&got, &exp);
        report(&format!("  PRECISION_BITS = {pb}"), &s);
    }

    let exact = &results[0].1;
    assert_eq!(exact.n_exact, exact.n, "Exact backend must be bit-exact");
}

/// Dump concrete (index, expected, got) triples for the best non-exact backend so a
/// reader can see the residual is a single u8 quantisation step, not a structural bug.
#[test]
fn diagnose_residual_differences() {
    let exp = read_f32("image_pixel_values.bin");
    let bytes = read("image.png");
    // Target the `image` crate backend: it is the one with a residual, so this is
    // where a reader can inspect the nature of the mismatch.
    let got = preprocess_image_with(&bytes, ResizeBackend::ImageCrate).unwrap();

    println!("\n=== every differing element: `image` crate Lanczos3 vs fixture ===");
    let plane = IMAGE_SIZE * IMAGE_SIZE;
    let mut shown = 0;
    for i in 0..exp.len() {
        let d = (got[i] as f64 - exp[i] as f64).abs();
        if d > 1e-7 {
            let (c, rem) = (i / plane, i % plane);
            let (y, x) = (rem / IMAGE_SIZE, rem % IMAGE_SIZE);
            // back to u8 space to make the quantisation step visible
            let e8 = (exp[i] as f64 * 0.5 + 0.5) * 255.0;
            let g8 = (got[i] as f64 * 0.5 + 0.5) * 255.0;
            println!(
                "  (c={c}, y={y:3}, x={x:3})  exp={:+.8} got={:+.8}  diff={d:.3e}  u8: {:.2} vs {:.2} ({:+.2} levels)",
                exp[i], got[i], e8, g8, g8 - e8
            );
            shown += 1;
        }
    }
    if shown == 0 {
        println!("  (none)");
    }
}

/// The reference tensor must be exactly integral when mapped back to u8 space — this
/// is the evidence that torchvision resized in `u8`, not in `f32`.
#[test]
fn fixture_is_quantised_in_u8_space() {
    let exp = read_f32("image_pixel_values.bin");
    let mut max_dev = 0f64;
    for v in &exp {
        let u8v = (*v as f64 * 0.5 + 0.5) * 255.0;
        max_dev = max_dev.max((u8v - u8v.round()).abs());
    }
    println!("\nmax deviation of fixture from integral u8 grid: {max_dev:.3e}");
    assert!(
        max_dev < 1e-4,
        "fixture is not u8-quantised (max deviation {max_dev:.3e}); \
         the resize would then have happened in float space"
    );
}

#[test]
fn input_ids_match_fixture() {
    let exp = read_i64("image_input_ids.bin");
    let got = build_image_input_ids(NUM_PATCHES);
    println!(
        "\ninput_ids: expected {} tokens, got {}",
        exp.len(),
        got.len()
    );
    assert_eq!(got.len(), 261);
    assert_eq!(got, exp, "input_ids mismatch");

    let mask_exp = read_i64("image_attention_mask.bin");
    let mask_got = build_image_attention_mask(NUM_PATCHES);
    assert_eq!(mask_got, mask_exp, "attention_mask mismatch");
    assert!(mask_exp.iter().all(|&v| v == 1), "mask should be all ones");
    println!("input_ids + attention_mask: exact match");
}

#[test]
fn tensor_layout_is_nchw_rgb() {
    // Guard against a silent HWC/CHW or BGR regression: each channel plane of the
    // fixture has a distinct mean because the test image has colour quadrants.
    let exp = read_f32("image_pixel_values.bin");
    let got = preprocess_image(&read("image.png")).unwrap();
    let plane = IMAGE_SIZE * IMAGE_SIZE;
    for c in 0..3 {
        let m = |v: &[f32]| {
            v[c * plane..(c + 1) * plane]
                .iter()
                .map(|x| *x as f64)
                .sum::<f64>()
                / plane as f64
        };
        let (a, b) = (m(&got), m(&exp));
        println!("channel {c} mean: got {a:+.8} exp {b:+.8}");
        assert!((a - b).abs() < 1e-7, "channel {c} mean mismatch");
    }
}

/// Generalisation check against **real torchvision** outputs recorded for several
/// geometries (see `tests/data/PROVENANCE.txt`, torchvision 0.29.2).
///
/// The shipped fixture only resamples the *width* (384x256 -> 256x256; the vertical
/// pass is an exact identity), so it cannot discriminate how the intermediate between
/// the two separable passes is handled. These extra references do. Result:
///
/// * single-axis resample  -> bit-exact,
/// * both axes resampled   -> within 1-2 u8 levels on ~1% of pixels (a documented
///   near-miss; torchvision's exact multi-pass weight quantisation was not fully
///   reverse-engineered),
/// * `fast_image_resize` / `image` diverge by up to 43-44 levels here, because they
///   keep a high-precision intermediate instead of round-tripping through u8.
#[test]
fn generalises_to_other_geometries() {
    use omnideberta_image::{resize_rgb, ResizeBackend};
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let meta = std::fs::read_to_string(dir.join("geometries.json")).expect("geometries.json");

    // Minimal parse: pull out "<W>x<H>" keys and their dimensions.
    let mut cases: Vec<(usize, usize)> = vec![];
    for key in meta.split('"').filter(|t| {
        t.contains('x')
            && t.split('x').count() == 2
            && t.split('x').all(|p| p.parse::<usize>().is_ok())
    }) {
        let mut it = key.split('x');
        cases.push((
            it.next().unwrap().parse().unwrap(),
            it.next().unwrap().parse().unwrap(),
        ));
    }
    cases.sort_unstable();
    cases.dedup();
    assert!(!cases.is_empty(), "no geometries found");

    println!("\n=== vs recorded torchvision 0.29.2 output, other geometries ===");
    println!(
        "{:<14} {:>8} {:>10} {:>9}   backend",
        "geometry", "max(u8)", "ndiff", "exact%"
    );
    let mut failures = vec![];
    for (sw, sh) in cases {
        let src = std::fs::read(dir.join(format!("src_{sw}x{sh}.rgb8"))).unwrap();
        let reference = std::fs::read(dir.join(format!("tv_{sw}x{sh}.rgb8"))).unwrap();
        let two_axis = sw != IMAGE_SIZE && sh != IMAGE_SIZE;
        for (name, backend) in [
            ("Exact", ResizeBackend::Exact),
            ("fast_image_resize", ResizeBackend::FastImageResize),
            ("image crate", ResizeBackend::ImageCrate),
        ] {
            let got = resize_rgb(&src, sw, sh, IMAGE_SIZE, IMAGE_SIZE, backend).unwrap();
            assert_eq!(got.len(), reference.len());
            let mut maxd = 0i32;
            let mut ndiff = 0usize;
            for (g, e) in got.iter().zip(&reference) {
                let d = (*g as i32 - *e as i32).abs();
                if d != 0 {
                    ndiff += 1;
                }
                maxd = maxd.max(d);
            }
            let pct = 100.0 * (1.0 - ndiff as f64 / got.len() as f64);
            println!(
                "{:<14} {maxd:>8} {ndiff:>10} {pct:>8.3}%   {name}",
                format!("{sw}x{sh}")
            );
            if name == "Exact" {
                // Single-axis geometries must be bit-exact; two-axis must stay within
                // 2 levels on at most 5% of bytes.
                if !two_axis && maxd != 0 {
                    failures.push(format!("{sw}x{sh} single-axis not bit-exact (max {maxd})"));
                }
                if two_axis && (maxd > 2 || pct < 95.0) {
                    failures.push(format!(
                        "{sw}x{sh} two-axis regressed (max {maxd}, exact {pct:.2}%)"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Rough throughput comparison of the two bit-exact backends.
#[test]
fn timing_comparison() {
    use std::time::Instant;
    let bytes = read("image.png");
    println!("\n=== timing (full preprocess_image, 384x256 -> 256x256, 50 iters) ===");
    for (name, backend) in [
        ("Exact (hand-written)", ResizeBackend::Exact),
        ("fast_image_resize", ResizeBackend::FastImageResize),
        ("image crate", ResizeBackend::ImageCrate),
    ] {
        // warm up
        for _ in 0..5 {
            let _ = preprocess_image_with(&bytes, backend).unwrap();
        }
        let t = Instant::now();
        for _ in 0..50 {
            let _ = std::hint::black_box(preprocess_image_with(&bytes, backend).unwrap());
        }
        let per = t.elapsed().as_secs_f64() / 50.0 * 1e3;
        println!("  {name:<24} {per:7.3} ms/image");
    }
}
