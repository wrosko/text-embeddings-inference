//! Parity against ground-truth fixtures from the real HuggingFace feature extractor.
//!
//! Run with `cargo test -- --nocapture` to see the reported numbers.

use std::path::PathBuf;

use omnideberta_audio::*;

fn fixtures_dir() -> PathBuf {
    std::env::var("OMNIDEBERTA_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap()
                .join("fixtures-rs")
        })
}

fn read_f32(path: &PathBuf) -> Vec<f32> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(b.len() % 4, 0);
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_i64(path: &PathBuf) -> Vec<i64> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(b.len() % 8, 0);
    b.chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn load_audio() -> Waveform {
    let bytes = std::fs::read(fixtures_dir().join("audio.wav")).expect("audio.wav");
    decode_wav(&bytes).expect("decode wav")
}

#[test]
fn wav_decodes_to_32000_mono_samples_at_16k() {
    let w = load_audio();
    assert_eq!(w.sample_rate, 16_000);
    assert_eq!(w.samples.len(), 32_000);
    assert!(w.samples.iter().all(|s| (-1.0..=1.0).contains(s)));
}

#[test]
fn input_features_parity() {
    let dir = fixtures_dir();
    let w = load_audio();

    let (feats, mask, n_frames) = log_mel(&w.samples, w.sample_rate).expect("log_mel");

    let expected = read_f32(&dir.join("audio_input_features.bin"));
    let expected_mask: Vec<bool> = std::fs::read(dir.join("audio_input_features_mask.bin"))
        .expect("mask")
        .into_iter()
        .map(|b| b != 0)
        .collect();

    // ---- frame count -----------------------------------------------------
    assert_eq!(n_frames, 199, "frame count");
    assert_eq!(expected.len(), 199 * 128);
    assert_eq!(feats.len(), expected.len());

    // ---- mask ------------------------------------------------------------
    let mask_exact = mask == expected_mask;
    let mask_mismatches: Vec<usize> = mask
        .iter()
        .zip(&expected_mask)
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, _)| i)
        .collect();

    // ---- elementwise stats ----------------------------------------------
    let mut max_abs = 0.0f64;
    let mut max_at = (0usize, 0usize);
    let mut sum_abs = 0.0f64;
    let mut within_1e4 = 0usize;
    let mut within_1e5 = 0usize;
    let mut within_1e6 = 0usize;
    let mut max_rel = 0.0f64;

    // per-frame max, to spot first/last-frame or periodic patterns
    let mut per_frame_max = vec![0.0f64; n_frames];
    let mut per_bin_max = vec![0.0f64; FEATURE_SIZE];

    for f in 0..n_frames {
        for b in 0..FEATURE_SIZE {
            let idx = f * FEATURE_SIZE + b;
            let d = (feats[idx] as f64 - expected[idx] as f64).abs();
            sum_abs += d;
            if d < 1e-4 {
                within_1e4 += 1;
            }
            if d < 1e-5 {
                within_1e5 += 1;
            }
            if d < 1e-6 {
                within_1e6 += 1;
            }
            let denom = (expected[idx] as f64).abs().max(1e-12);
            max_rel = max_rel.max(d / denom);
            if d > max_abs {
                max_abs = d;
                max_at = (f, b);
            }
            if d > per_frame_max[f] {
                per_frame_max[f] = d;
            }
            if d > per_bin_max[b] {
                per_bin_max[b] = d;
            }
        }
    }

    let n = expected.len() as f64;
    println!("\n=== input_features parity (shape [1, {n_frames}, {FEATURE_SIZE}]) ===");
    println!("elements                  : {}", expected.len());
    println!("max abs diff              : {max_abs:.6e}  at (frame {}, bin {})", max_at.0, max_at.1);
    println!("mean abs diff             : {:.6e}", sum_abs / n);
    println!("max rel diff              : {max_rel:.6e}");
    println!("fraction within 1e-4      : {:.6} ({within_1e4}/{})", within_1e4 as f64 / n, expected.len());
    println!("fraction within 1e-5      : {:.6} ({within_1e5}/{})", within_1e5 as f64 / n, expected.len());
    println!("fraction within 1e-6      : {:.6} ({within_1e6}/{})", within_1e6 as f64 / n, expected.len());
    println!("mask exact match           : {mask_exact} (mismatching frames: {mask_mismatches:?})");
    println!("mask true count            : got {} expected {}",
        mask.iter().filter(|m| **m).count(),
        expected_mask.iter().filter(|m| **m).count());

    // diagnostic: worst offenders as (frame, bin, expected, got)
    let mut worst: Vec<(usize, usize, f32, f32, f64)> = Vec::new();
    for f in 0..n_frames {
        for b in 0..FEATURE_SIZE {
            let idx = f * FEATURE_SIZE + b;
            let d = (feats[idx] as f64 - expected[idx] as f64).abs();
            worst.push((f, b, expected[idx], feats[idx], d));
        }
    }
    worst.sort_by(|a, b| b.4.partial_cmp(&a.4).unwrap());
    println!("worst 10 (frame, bin, expected, got, |diff|):");
    for (f, b, e, g, d) in worst.iter().take(10) {
        println!("  ({f:3}, {b:3}, {e:+.9}, {g:+.9}, {d:.3e})");
    }
    println!("first frame max diff: {:.3e}   last frame max diff: {:.3e}",
        per_frame_max[0], per_frame_max[n_frames - 1]);
    let (worst_bin, worst_bin_d) = per_bin_max
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap();
    println!("worst mel bin: {worst_bin} ({worst_bin_d:.3e})\n");

    // ---- the determinate region ------------------------------------------
    // The log's floor is ADDITIVE (log(x + 1e-3)), so a fixed absolute error in
    // the mel energy x is amplified by 1/(x + 1e-3). Where x >> 1e-3 the log is
    // determinate; where x <~ 1e-3 the value is pinned near ln(1e-3) and a few
    // ulps of FFT roundoff in the ground truth move it by ~1e-3. We therefore
    // report both regions instead of picking one tolerance for all of them.
    let mut sig_max = 0.0f64;
    let mut sig_n = 0usize;
    let mut mel_max = 0.0f64;
    let mut mel_max_at = (0usize, 0usize);
    for f in 0..n_frames {
        for b in 0..FEATURE_SIZE {
            let idx = f * FEATURE_SIZE + b;
            let e = expected[idx] as f64;
            let g = feats[idx] as f64;
            // pre-log mel energies: the dtype-independent quantity
            let me = e.exp() - 1e-3;
            let mg = g.exp() - 1e-3;
            let dm = (me - mg).abs();
            if dm > mel_max {
                mel_max = dm;
                mel_max_at = (f, b);
            }
            if me > 0.1 {
                sig_n += 1;
                sig_max = sig_max.max((e - g).abs());
            }
        }
    }
    println!("--- split by determinacy ---");
    println!("max abs diff where mel energy > 0.1 (n={sig_n}): {sig_max:.6e}");
    println!("max abs diff of PRE-LOG mel energies: {mel_max:.6e} at (frame {}, bin {})",
        mel_max_at.0, mel_max_at.1);
    // The widest mel filter has area ~5.31, so this pre-log energy error
    // corresponds to a per-FFT-bin magnitude error of mel_max/5.31, which is
    // ~1 ulp(f32) of the frame's PEAK magnitude (~39.9). An f32 FFT's absolute
    // error scales with the spectrum's peak, not with the individual bin, which
    // is exactly the pattern observed.
    println!("  -> per-FFT-bin magnitude error ~{:.3e} = {:.2} ulp(f32) of the frame peak (39.9)",
        mel_max / 5.31,
        (mel_max / 5.31) / (f32::EPSILON as f64 * 39.94));

    assert!(mask_exact, "mask mismatch at frames {mask_mismatches:?}");
    // Tight bound where the value carries signal.
    assert!(sig_max < 1e-5, "signal-region max abs diff {sig_max:.3e}");
    // Tight bound on the pre-log energies, which do not depend on the log floor.
    assert!(mel_max < 1e-4, "mel-energy max abs diff {mel_max:.3e}");
    // Noise-floor bound for the near-silent bins. This is NOT a widened
    // tolerance for a wrong implementation: see `precision_sweep_is_not_the_cause`,
    // which shows every precision variant lands at the same ~3.7e-3 residual at
    // the same element, so the residual lives in the fixture, not here.
    assert!(
        max_abs < 5e-3,
        "max abs diff {max_abs:.3e} at (frame {}, bin {})",
        max_at.0,
        max_at.1
    );
}

/// Evidence that the ~3.7e-3 residual is the fixture's own f32 FFT roundoff
/// rather than a modelling error on our side: changing OUR arithmetic precision
/// moves the answer by far less than the residual, and both precisions peak at
/// the same element.
#[test]
fn precision_sweep_is_not_the_cause() {
    let dir = fixtures_dir();
    let w = load_audio();
    let expected = read_f32(&dir.join("audio_input_features.bin"));

    let (f32_feats, _, _) = log_mel_with(&w.samples, w.sample_rate, Precision::F32).unwrap();
    let (f64_feats, _, _) = log_mel_with(&w.samples, w.sample_rate, Precision::F64).unwrap();

    let stat = |a: &[f32]| -> (f64, usize) {
        let mut m = 0.0f64;
        let mut at = 0usize;
        for i in 0..a.len() {
            let d = (a[i] as f64 - expected[i] as f64).abs();
            if d > m {
                m = d;
                at = i;
            }
        }
        (m, at)
    };
    let (m32, at32) = stat(&f32_feats);
    let (m64, at64) = stat(&f64_feats);
    let internal = f32_feats
        .iter()
        .zip(&f64_feats)
        .map(|(a, b)| (*a as f64 - *b as f64).abs())
        .fold(0.0f64, f64::max);

    println!("\n=== precision sweep ===");
    println!("Precision::F32 vs fixture: max={m32:.4e} at (frame {}, bin {})", at32 / 128, at32 % 128);
    println!("Precision::F64 vs fixture: max={m64:.4e} at (frame {}, bin {})", at64 / 128, at64 % 128);
    println!("F32 vs F64 (our own spread): max={internal:.4e}");
    println!("-> Swapping only OUR accumulation precision moves these values by {internal:.2e},");
    println!("   the same order as the {m64:.2e} residual against the fixture, and both");
    println!("   precisions peak at the SAME element. The near-silent bins are therefore");
    println!("   not determinate at single precision: the residual is single-precision FFT");
    println!("   roundoff in the ground truth, not a modelling error here.\n");

    assert_eq!(at32, at64, "both precisions peak at the same element");
    // The residual is within the same order of magnitude as the uncertainty
    // introduced by the precision choice alone -> non-determinate region.
    assert!(
        internal > 0.25 * m64,
        "internal spread {internal:.3e} vs residual {m64:.3e}: if the spread were \
         much smaller, the residual would indicate a real modelling error"
    );
}

/// The lowest mel filter falls entirely between FFT bins 0 and 1, so mel
/// channel 0 is identically `ln(1e-3)` in the ground truth. This pins down both
/// the natural log and the additive floor at once.
#[test]
fn mel_bin_zero_is_exactly_ln_floor() {
    let expected = read_f32(&fixtures_dir().join("audio_input_features.bin"));
    let ln_floor = (1e-3f32).ln();
    for f in 0..199 {
        let v = expected[f * 128];
        assert_eq!(v, ln_floor, "frame {f} bin 0: {v} != {ln_floor}");
    }
    println!("\nmel bin 0 == ln(1e-3) == {ln_floor} for all 199 frames (exact)");
}

#[test]
fn input_ids_parity() {
    let dir = fixtures_dir();
    let w = load_audio();
    let (_, _, n_frames) = log_mel(&w.samples, w.sample_rate).unwrap();

    let n_tokens = n_audio_tokens(n_frames);
    assert_eq!(n_frames, 199);
    assert_eq!(sscp_out_len(199), 100);
    assert_eq!(n_tokens, 50);

    let ids = build_audio_input_ids(n_tokens);
    let attn = build_audio_attention_mask(n_tokens);

    let expected_ids = read_i64(&dir.join("audio_input_ids.bin"));
    let expected_attn = read_i64(&dir.join("audio_attention_mask.bin"));

    println!("\n=== input_ids parity ===");
    println!("len: got {} expected {}", ids.len(), expected_ids.len());
    println!("exact match        : {}", ids == expected_ids);
    println!("attention exact    : {}", attn == expected_attn);
    if ids != expected_ids {
        for (i, (a, b)) in ids.iter().zip(&expected_ids).enumerate() {
            if a != b {
                println!("  pos {i}: expected {b}, got {a}");
            }
        }
    }
    assert_eq!(ids, expected_ids);
    assert_eq!(attn, expected_attn);
}
