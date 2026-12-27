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

/// The same filter bank with every tap's weights concatenated into one allocation.
///
/// The per-coordinate `Vec<i32>` is 256 separate heap blocks per axis, read once each per output
/// pixel; flattening them removes the allocations and the pointer chase, and lets the inner loop
/// walk one contiguous slice.
struct TapBank {
    /// `(source start, offset into `weights`, tap count)` per output coordinate.
    spans: Vec<(u32, u32, u32)>,
    weights: Vec<i32>,
}

impl TapBank {
    fn build(in_len: usize, out_len: usize, precision_bits: u32) -> Self {
        let taps = build_taps(in_len, out_len, precision_bits);
        let total = taps.iter().map(|t| t.weights.len()).sum();
        let mut spans = Vec::with_capacity(taps.len());
        let mut weights = Vec::with_capacity(total);
        for tap in &taps {
            spans.push((
                tap.start as u32,
                weights.len() as u32,
                tap.weights.len() as u32,
            ));
            weights.extend_from_slice(&tap.weights);
        }
        Self { spans, weights }
    }

    #[inline]
    fn span(&self, i: usize) -> (usize, &[i32]) {
        let (start, offset, len) = self.spans[i];
        let (offset, len) = (offset as usize, len as usize);
        (start as usize, &self.weights[offset..offset + len])
    }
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
    //
    // The channel loop is *inside* the tap loop, so each tap reads the `channels` bytes of one
    // source pixel contiguously instead of walking the row with a stride of `channels` once per
    // channel. Same products, same order, same integers.
    let h_taps = TapBank::build(src_w, dst_w, PRECISION_BITS);
    let src_stride = src_w * channels;
    let tmp_stride = dst_w * channels;
    let mut tmp = vec![0u8; src_h * tmp_stride];
    let mut acc = vec![0i32; channels.max(1)];
    for y in 0..src_h {
        let row = &src[y * src_stride..(y + 1) * src_stride];
        let out = &mut tmp[y * tmp_stride..(y + 1) * tmp_stride];
        if channels == 3 {
            // The one geometry that ships: RGB. Three named accumulators instead of a
            // runtime-length inner loop, which is the difference between three independent
            // dependency chains and a two-instruction loop body the optimiser cannot unroll.
            for x in 0..dst_w {
                let (start, weights) = h_taps.span(x);
                let window = &row[start * 3..(start + weights.len()) * 3];
                let (mut r, mut g, mut b) = (0i32, 0i32, 0i32);
                for (pixel, &w) in window.chunks_exact(3).zip(weights) {
                    r += pixel[0] as i32 * w;
                    g += pixel[1] as i32 * w;
                    b += pixel[2] as i32 * w;
                }
                out[x * 3] = finish(r, PRECISION_BITS);
                out[x * 3 + 1] = finish(g, PRECISION_BITS);
                out[x * 3 + 2] = finish(b, PRECISION_BITS);
            }
        } else {
            for x in 0..dst_w {
                let (start, weights) = h_taps.span(x);
                acc.iter_mut().for_each(|a| *a = 0);
                let window = &row[start * channels..(start + weights.len()) * channels];
                for (pixel, &w) in window.chunks_exact(channels).zip(weights) {
                    for (a, &v) in acc.iter_mut().zip(pixel) {
                        *a += v as i32 * w;
                    }
                }
                for (slot, &a) in out[x * channels..(x + 1) * channels].iter_mut().zip(&acc) {
                    *slot = finish(a, PRECISION_BITS);
                }
            }
        }
    }

    // ---- vertical pass: (src_h, dst_w) -> (dst_h, dst_w) ----
    //
    // One output row at a time, accumulating the whole row for one tap before moving to the next:
    // both the source row and the accumulator are then walked contiguously, which is what the
    // original loop — x outermost, tap innermost, stride `dst_w * channels` between taps — could
    // not do. The arithmetic is integer, so reassociating the row has no effect on the result;
    // every output still sums exactly the same products.
    let v_taps = TapBank::build(src_h, dst_h, PRECISION_BITS);
    let mut dst = vec![0u8; dst_h * tmp_stride];
    let mut row_acc = vec![0i32; tmp_stride];
    for y in 0..dst_h {
        let (start, weights) = v_taps.span(y);
        row_acc.iter_mut().for_each(|a| *a = 0);
        for (j, &w) in weights.iter().enumerate() {
            let row = &tmp[(start + j) * tmp_stride..(start + j + 1) * tmp_stride];
            for (a, &v) in row_acc.iter_mut().zip(row) {
                *a += v as i32 * w;
            }
        }
        let out = &mut dst[y * tmp_stride..(y + 1) * tmp_stride];
        for (slot, &a) in out.iter_mut().zip(&row_acc) {
            *slot = finish(a, PRECISION_BITS);
        }
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The straightforward kernel the shipping one replaced: scalar, strided, one accumulator at a
    /// time. Kept here as the *reference* for
    /// [`tests::the_optimised_kernel_is_bit_identical_to_the_reference`] — never as a second
    /// shipping path.
    fn resize_lanczos3_reference(
        src: &[u8],
        src_w: usize,
        src_h: usize,
        dst_w: usize,
        dst_h: usize,
        channels: usize,
    ) -> Vec<u8> {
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

    /// A deterministic, high-frequency test image: structure in both axes and in every channel, so
    /// a transposed index or a dropped tap cannot hide behind smooth gradients.
    fn noisy_image(w: usize, h: usize, channels: usize) -> Vec<u8> {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        (0..w * h * channels)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (state >> 56) as u8
            })
            .collect()
    }

    /// The restructured kernel returns **exactly** the bytes the straightforward one does.
    ///
    /// This is the gate the whole optimisation rests on. The passes were reordered (channels
    /// hoisted inside the tap loop; the vertical pass accumulates a whole row per tap) and the
    /// taps were flattened into one allocation. All of that is safe only because the arithmetic
    /// is integer — but "only because" is an argument, and this is the check. Geometries cover
    /// one-axis resampling (the fixture's 384x256, where the vertical taps are an identity),
    /// two-axis downsampling, two-axis upsampling, and the lopsided case.
    #[test]
    fn the_optimised_kernel_is_bit_identical_to_the_reference() {
        for (w, h) in [
            (384, 256),
            (640, 480),
            (100, 100),
            (513, 97),
            (97, 513),
            (255, 257),
            (1, 1),
            (17, 3),
        ] {
            let src = noisy_image(w, h, 3);
            let got = resize_lanczos3_exact(&src, w, h, 256, 256, 3);
            let want = resize_lanczos3_reference(&src, w, h, 256, 256, 3);
            let mismatch = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert_eq!(mismatch, 0, "{w}x{h} -> 256x256: {mismatch} bytes differ");
        }

        // A non-square target and a channel count other than 3, because the kernel's signature
        // admits both even though the shipping caller uses neither.
        for channels in [1usize, 2, 4] {
            let src = noisy_image(71, 43, channels);
            let got = resize_lanczos3_exact(&src, 71, 43, 128, 64, channels);
            let want = resize_lanczos3_reference(&src, 71, 43, 128, 64, channels);
            assert_eq!(got, want, "{channels}-channel 71x43 -> 128x64 differs");
        }
    }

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
