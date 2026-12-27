//! Lanczos3 resize kernels.
//!
//! Vendored from the standalone `omnideberta-image` crate (Apache-2.0, written for this work).
//! Two comparison-only kernels were dropped on vendoring: a variable-precision variant that
//! demonstrates Pillow's 22 bits is *not* what produced the fixture, and a fixed-radius kernel
//! that demonstrates support scaling is required. Both were diagnostics, never production paths.
//!
//! `resize_lanczos3_exact` reproduces the Pillow / torchvision `uint8` antialias
//! convolution **bit-for-bit**. The algorithm:
//!
//! * per output axis, `scale = in_len / out_len`, `filter_scale = max(scale, 1.0)`
//!   (this is the "support scaling" that makes the kernel a true low-pass filter
//!   when downsampling — a fixed-radius Lanczos3 does *not* match),
//! * `support = 3.0 * filter_scale`, window `[center - support, center + support)`,
//! * weights `lanczos3((k + 0.5 - center) / filter_scale)`, normalised to sum 1.0,
//! * weights quantised to **15 fractional bits** (`round(w * 32768)`) — torchvision's
//!   uint8 kernel keeps them in `int16`, which is *lower* precision than Pillow's
//!   22-bit `int32`. This 15-bit quantisation is what reproduces the fixture exactly;
//!   22-bit (Pillow) leaves 3 pixels off by one level.
//! * accumulate in integers, then `clamp((acc + (1 << 14)) >> 15, 0, 255)`.

/// Number of fractional bits in the quantised filter weights.
///
/// torchvision's `uint8` antialias kernel stores weights in `int16`; 15 bits is the
/// precision that reproduces the reference tensor bit-for-bit. Pillow uses 22.
pub const PRECISION_BITS: u32 = 15;

const LANCZOS_A: f64 = 3.0;

#[inline]
fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

/// Lanczos kernel with a = 3, matching `PIL.ImagingResample`'s `lanczos_filter`.
#[inline]
fn lanczos3(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        return 1.0;
    }
    if x.abs() >= LANCZOS_A {
        return 0.0;
    }
    sinc(x) * sinc(x / LANCZOS_A)
}

/// Precomputed, quantised filter taps for one output coordinate.
struct Tap {
    start: usize,
    weights: Vec<i32>,
}

/// Build the quantised filter bank for `in_len -> out_len` along one axis.
fn build_taps(in_len: usize, out_len: usize, precision_bits: u32) -> Vec<Tap> {
    let scale = in_len as f64 / out_len as f64;
    let filter_scale = scale.max(1.0);
    let support = LANCZOS_A * filter_scale;
    let one: f64 = (1i64 << precision_bits) as f64;

    (0..out_len)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            // Pillow: xmin = (int)max(center - support + 0.5, 0)
            //         xmax = (int)min(center + support + 0.5, in_len)
            let xmin = (center - support + 0.5).max(0.0) as usize;
            let xmax = ((center + support + 0.5).min(in_len as f64) as usize).max(xmin);

            let raw: Vec<f64> = (xmin..xmax)
                .map(|k| lanczos3((k as f64 + 0.5 - center) / filter_scale))
                .collect();
            let sum: f64 = raw.iter().sum();

            // Normalise to sum 1.0, then quantise round-half-up (Pillow's
            // `(int)(0.5 + w * (1 << PRECISION_BITS))` for non-negative, and the
            // symmetric form for negative lobes).
            let weights = raw
                .iter()
                .map(|w| {
                    let n = if sum != 0.0 { w / sum } else { 0.0 };
                    (n * one + 0.5).floor() as i32
                })
                .collect();

            Tap {
                start: xmin,
                weights,
            }
        })
        .collect()
}

#[inline]
fn finish(acc: i32, precision_bits: u32) -> u8 {
    let half = 1i32 << (precision_bits - 1);
    // Arithmetic shift right; matches the C kernels' rounding for negative sums.
    ((acc + half) >> precision_bits).clamp(0, 255) as u8
}

/// Bit-exact Pillow/torchvision Lanczos3 resize of an interleaved `CHANNELS`-channel
/// `u8` image. Two separable passes: horizontal, then vertical.
pub fn resize_lanczos3_exact(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    channels: usize,
) -> Vec<u8> {
    assert_eq!(
        src.len(),
        src_w * src_h * channels,
        "source buffer size mismatch"
    );

    // ---- horizontal pass: (src_h, src_w) -> (src_h, dst_w) ----
    let h_taps = build_taps(src_w, dst_w, PRECISION_BITS);
    let mut tmp = vec![0u8; src_h * dst_w * channels];
    for y in 0..src_h {
        let row = &src[y * src_w * channels..(y + 1) * src_w * channels];
        let out = &mut tmp[y * dst_w * channels..(y + 1) * dst_w * channels];
        for (x, tap) in h_taps.iter().enumerate() {
            for c in 0..channels {
                let mut acc = 0i32;
                for (j, &w) in tap.weights.iter().enumerate() {
                    acc += row[(tap.start + j) * channels + c] as i32 * w;
                }
                out[x * channels + c] = finish(acc, PRECISION_BITS);
            }
        }
    }

    // ---- vertical pass: (src_h, dst_w) -> (dst_h, dst_w) ----
    let v_taps = build_taps(src_h, dst_h, PRECISION_BITS);
    let mut dst = vec![0u8; dst_h * dst_w * channels];
    for (y, tap) in v_taps.iter().enumerate() {
        for x in 0..dst_w {
            for c in 0..channels {
                let mut acc = 0i32;
                for (j, &w) in tap.weights.iter().enumerate() {
                    acc += tmp[((tap.start + j) * dst_w + x) * channels + c] as i32 * w;
                }
                dst[(y * dst_w + x) * channels + c] = finish(acc, PRECISION_BITS);
            }
        }
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Quantised weights sum to one unit, to within the rounding Pillow itself leaves behind.
    ///
    /// The weights are normalised to sum 1.0 in `f64` and only *then* quantised round-half-up,
    /// with no renormalisation afterwards — exactly what the C kernel does — so a tap can land a
    /// unit or two either side of `1 << PRECISION_BITS`. Reproducing that residue is part of
    /// being bit-exact, not a defect; it is also why the final shift clamps to `0..=255`.
    #[test]
    fn taps_sum_to_about_one_unit() {
        let one = 1i32 << PRECISION_BITS;
        for (in_len, out_len) in [(100, 256), (640, 256), (513, 256), (256, 256), (97, 256)] {
            for tap in build_taps(in_len, out_len, PRECISION_BITS) {
                let sum: i32 = tap.weights.iter().sum();
                assert!(
                    (sum - one).abs() <= 2,
                    "{in_len}->{out_len} tap sums to {sum}, not ~{one}"
                );
            }
        }
    }

    /// Downsampling scales the filter support, so a 2x reduction reads from roughly twice the
    /// window an upsample does. A fixed-radius Lanczos3 (no support scaling) would not.
    #[test]
    fn downsampling_widens_the_filter_support() {
        let up = build_taps(100, 256, PRECISION_BITS);
        let down = build_taps(512, 256, PRECISION_BITS);
        assert!(
            down[128].weights.len() > up[128].weights.len(),
            "down {} vs up {}",
            down[128].weights.len(),
            up[128].weights.len()
        );
    }

    /// A constant source resizes to the same constant, on both axes at once.
    #[test]
    fn a_constant_image_survives_both_passes() {
        let src = vec![37u8; 97 * 53 * 3];
        let dst = resize_lanczos3_exact(&src, 97, 53, 256, 256, 3);
        assert_eq!(dst.len(), 256 * 256 * 3);
        assert!(dst.iter().all(|&v| v == 37), "constant image changed value");
    }

    /// An exact-identity resize is a no-op, which pins the center/round-half-up convention.
    #[test]
    fn an_identity_resize_is_a_no_op() {
        let src: Vec<u8> = (0..(8 * 8 * 3)).map(|i| (i % 251) as u8).collect();
        assert_eq!(resize_lanczos3_exact(&src, 8, 8, 8, 8, 3), src);
    }
}
