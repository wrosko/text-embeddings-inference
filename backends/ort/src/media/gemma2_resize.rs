//! EmbeddingGemma 2's antialiased separable resize, bit-exact against
//! `torchvision.transforms.v2.functional.resize(..., antialias=True)` on a `uint8`
//! `CHW` tensor.
//!
//! # Not the same kernel as [`super::resize`]
//!
//! The sibling module serves OmniDeBERTa, whose processor resizes through **PIL** with
//! `Lanczos3`. This one serves a **torchvision** `BICUBIC` resize. They differ in the
//! filter, in the tap quantisation, in the pass order, and — the trap — in how the
//! rescale that follows is rounded: OmniDeBERTa's path needs `f64`-then-round, this one
//! needs a single `f32` multiply, and swapping them is wrong in both directions. Each was
//! validated against its own model's fixture to the last bit, so they are kept as two
//! modules on purpose. Do not try to unify them.
//!
//! # Where the algorithm comes from
//!
//! `Gemma4ImageProcessor.aspect_ratio_preserving_resize` calls
//! `tvF.resize(image, size=..., interpolation=BICUBIC, antialias=True)` on the
//! **`uint8`** tensor produced by `TorchvisionBackend.process_image` (PIL -> numpy ->
//! `torch.from_numpy` -> `permute(2,0,1)`). `do_rescale` happens *after* the resize,
//! so the resize result is quantised back to `u8`.
//!
//! torchvision forwards that to ATen's `upsample_bicubic2d_aa`, whose CPU `uint8`
//! path (`aten/src/ATen/native/cpu/UpSampleKernel.cpp`, shared with the AVX
//! specialisation in `UpSampleKernelAVXAntialias.h`) is a port of Pillow's
//! `ImagingResample`:
//!
//! * two separable passes, **horizontal first**, each writing back to `u8`;
//! * `scale = in_len / out_len`; `support = 2.0 * scale` when `scale >= 1.0`
//!   (downsampling), else `2.0`; `invscale = 1/scale` when downsampling, else `1.0`;
//! * window `xmin = max(trunc(center - support + 0.5), 0)`,
//!   `xsize = min(trunc(center + support + 0.5), in_len) - xmin`
//!   with `center = scale * (i + 0.5)`;
//! * taps `bicubic((j + xmin - center + 0.5) * invscale)` with Pillow's
//!   **`A = -0.5`** (*not* the `A = -0.75` of the non-antialias bicubic path),
//!   normalised to sum 1;
//! * weights quantised to a **dynamically chosen** number of fractional bits so the
//!   largest tap still fits in `int16` (see [`weights_precision`]);
//! * integer accumulate, then `clamp((acc + (1 << (p-1))) >> p, 0, 255)`.
//!
//! Every one of those choices was verified against the fixture; see `tests/parity.rs`,
//! which also reports the error of the alternatives that were tried and rejected.

/// Pillow / ATen-antialias cubic coefficient. The non-antialias `upsample_bicubic2d`
/// path uses `-0.75` instead; that variant is off by up to 12 `u8` levels here.
pub const BICUBIC_A: f64 = -0.5;

/// The cubic convolution kernel, `A` configurable.
///
/// `A = -0.5` is Pillow's `bicubic_filter` (copied verbatim into
/// `UpSampleKernel.cpp`); `A = -0.75` is Keys' coefficient used by PyTorch's
/// non-antialias bicubic.
#[inline]
pub fn bicubic(x: f64, a: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

/// How the filter taps are quantised to integers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// ATen's rule: the smallest-magnitude shift such that the largest tap on this
    /// axis still fits in `int16`. This is what the reference uses (it evaluates to
    /// **14** for 384->960 and for 256->624).
    Auto,
    /// A fixed number of fractional bits (diagnostic; 22 = Pillow, 15 = the value
    /// that happened to be `Auto` for the sibling Lanczos3 fixture).
    ///
    /// Never constructed in TEI: kept so the rejected alternative stays expressible and
    /// documented, since a fixed shift is the first thing anyone re-deriving this kernel
    /// reaches for. The accumulate path that reads it is live.
    #[allow(dead_code)]
    Fixed(u32),
    /// No quantisation at all: accumulate the normalised `f64` taps directly and
    /// round once at the end (diagnostic). Never constructed in TEI; see `Fixed`.
    #[allow(dead_code)]
    Float,
}

/// Whether the horizontal or the vertical pass runs first. The reference runs
/// **horizontal first**; swapping them costs up to 2 `u8` levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassOrder {
    /// Horizontal, then vertical — matches Pillow / ATen.
    HorizontalFirst,
    /// Vertical, then horizontal.
    ///
    /// Never constructed in TEI: the reference is horizontal-first and swapping costs up to
    /// 2 `u8` levels, which is precisely why the alternative stays nameable.
    #[allow(dead_code)]
    VerticalFirst,
}

/// Knobs for [`resize_bicubic`]. [`ResizeOptions::default`] is the reference
/// configuration.
#[derive(Debug, Clone, Copy)]
pub struct ResizeOptions {
    /// Cubic coefficient. Reference: [`BICUBIC_A`].
    pub a: f64,
    /// Tap quantisation. Reference: [`Precision::Auto`].
    pub precision: Precision,
    /// Pass order. Reference: [`PassOrder::HorizontalFirst`].
    pub order: PassOrder,
    /// Enable the `support`/`invscale` stretching used when downsampling. Reference:
    /// `true`. Inactive for this fixture because both axes are *upscaled*
    /// (`scale < 1`), so `support` stays at `2.0` either way.
    pub antialias: bool,
    /// Round-trip the intermediate buffer through `u8` between the two passes.
    /// Reference: `true`. `false` keeps `f64` precision across passes, which is what
    /// `image`/`fast_image_resize` do and what makes them disagree.
    pub u8_roundtrip: bool,
}

impl Default for ResizeOptions {
    fn default() -> Self {
        Self {
            a: BICUBIC_A,
            precision: Precision::Auto,
            order: PassOrder::HorizontalFirst,
            antialias: true,
            u8_roundtrip: true,
        }
    }
}

/// Normalised `f64` taps for one output coordinate.
struct Tap {
    start: usize,
    weights: Vec<f64>,
}

/// Build the normalised filter bank for `in_len -> out_len` along one axis.
fn build_taps(in_len: usize, out_len: usize, opts: &ResizeOptions) -> Vec<Tap> {
    let scale = in_len as f64 / out_len as f64;
    let downsampling = scale >= 1.0 && opts.antialias;
    let support = if downsampling { 2.0 * scale } else { 2.0 };
    let invscale = if downsampling { 1.0 / scale } else { 1.0 };

    (0..out_len)
        .map(|i| {
            let center = scale * (i as f64 + 0.5);
            // ATen/Pillow truncate toward zero after the +0.5, they do not round.
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = (((center + support + 0.5) as i64).min(in_len as i64) as usize).max(xmin);

            let mut w: Vec<f64> = (xmin..xmax)
                .map(|j| bicubic((j as f64 - center + 0.5) * invscale, opts.a))
                .collect();
            let sum: f64 = w.iter().sum();
            if sum != 0.0 {
                for v in &mut w {
                    *v /= sum;
                }
            }
            Tap {
                start: xmin,
                weights: w,
            }
        })
        .collect()
}

/// ATen's dynamic weight precision.
///
/// ```text
/// for (p = 0; p < 22; ++p)
///     if ((int)(0.5 + wt_max * (1 << (p + 1))) >= (1 << 15)) break;
/// ```
///
/// `wt_max` is the largest absolute tap on the axis. With a normalised bicubic
/// kernel the central tap overshoots 1.0 slightly (1.0991 for 384->960), so `p`
/// lands on **14**, not the 15 the Lanczos3 sibling fixture produced and not
/// Pillow's fixed 22.
pub fn weights_precision(wt_max: f64) -> u32 {
    let mut p = 0u32;
    while p < 22 {
        let next = (0.5 + wt_max * (1u64 << (p + 1)) as f64) as i64;
        if next >= (1 << 15) {
            break;
        }
        p += 1;
    }
    p
}

/// Quantised taps plus the shift that was used.
struct QuantTaps {
    taps: Vec<(usize, Vec<i32>)>,
    precision: u32,
}

fn quantize(taps: &[Tap], precision: Precision) -> QuantTaps {
    let wt_max = taps
        .iter()
        .flat_map(|t| t.weights.iter())
        .fold(0.0f64, |m, w| m.max(w.abs()));
    let p = match precision {
        Precision::Auto => weights_precision(wt_max),
        Precision::Fixed(p) => p,
        Precision::Float => unreachable!("Float precision is handled separately"),
    };
    let one = (1u64 << p) as f64;
    let taps = taps
        .iter()
        .map(|t| {
            let w = t
                .weights
                .iter()
                // Pillow/ATen add 0.5 with the sign of the weight and truncate,
                // i.e. round-half-away-from-zero.
                .map(|w| (w * one + if *w >= 0.0 { 0.5 } else { -0.5 }) as i32)
                .collect();
            (t.start, w)
        })
        .collect();
    QuantTaps { taps, precision: p }
}

/// One separable pass over a planar `CHW` `u8` buffer.
///
/// `horizontal` selects which axis is resampled. The image is `(channels, h, w)`.
#[allow(clippy::too_many_arguments)]
fn pass_u8(
    src: &[u8],
    channels: usize,
    h: usize,
    w: usize,
    out_len: usize,
    qt: &QuantTaps,
    horizontal: bool,
) -> Vec<u8> {
    let p = qt.precision;
    let half = 1i64 << (p.saturating_sub(1));
    let (oh, ow) = if horizontal {
        (h, out_len)
    } else {
        (out_len, w)
    };
    let mut out = vec![0u8; channels * oh * ow];
    // Reused across planes and output rows; only the vertical pass needs it.
    let mut acc_row = if horizontal { Vec::new() } else { vec![0i64; ow] };
    for c in 0..channels {
        let sp = &src[c * h * w..(c + 1) * h * w];
        let op = &mut out[c * oh * ow..(c + 1) * oh * ow];
        if horizontal {
            // Source row outermost: every output pixel of one row reads from that row's own
            // `w` bytes, so the whole pass walks the plane once instead of re-entering it per
            // output column. The tap window is contiguous, which is what lets the reduction
            // vectorise.
            for y in 0..h {
                let row = &sp[y * w..(y + 1) * w];
                let orow = &mut op[y * ow..(y + 1) * ow];
                for (slot, (start, weights)) in orow.iter_mut().zip(qt.taps.iter()) {
                    let window = &row[*start..*start + weights.len()];
                    let acc: i64 = window
                        .iter()
                        .zip(weights)
                        .map(|(&v, &wt)| v as i64 * wt as i64)
                        .sum();
                    *slot = ((acc + half) >> p).clamp(0, 255) as u8;
                }
            }
        } else {
            // One output row at a time, one tap at a time, accumulating across the whole row:
            // source row and accumulator are both contiguous. The original loop had `x`
            // outermost and the taps innermost, so each tap jumped `w` bytes and nothing in the
            // inner loop was adjacent to anything else.
            //
            // Integer arithmetic, so reordering the accumulation is exact: every output still
            // sums exactly the same products.
            for (i, (start, weights)) in qt.taps.iter().enumerate() {
                acc_row.iter_mut().for_each(|a| *a = 0);
                for (j, &wt) in weights.iter().enumerate() {
                    let row = &sp[(start + j) * w..(start + j + 1) * w];
                    let wt = wt as i64;
                    for (a, &v) in acc_row.iter_mut().zip(row) {
                        *a += v as i64 * wt;
                    }
                }
                for (slot, &acc) in op[i * ow..(i + 1) * ow].iter_mut().zip(acc_row.iter()) {
                    *slot = ((acc + half) >> p).clamp(0, 255) as u8;
                }
            }
        }
    }
    out
}

/// Same pass but in `f64`, used by the `Float` / non-`u8_roundtrip` diagnostics.
#[allow(clippy::too_many_arguments)]
fn pass_f64(
    src: &[f64],
    channels: usize,
    h: usize,
    w: usize,
    out_len: usize,
    taps: &[Tap],
    horizontal: bool,
) -> Vec<f64> {
    let (oh, ow) = if horizontal {
        (h, out_len)
    } else {
        (out_len, w)
    };
    let mut out = vec![0f64; channels * oh * ow];
    for c in 0..channels {
        let sp = &src[c * h * w..(c + 1) * h * w];
        let op = &mut out[c * oh * ow..(c + 1) * oh * ow];
        for (i, t) in taps.iter().enumerate() {
            if horizontal {
                for y in 0..h {
                    let row = &sp[y * w..(y + 1) * w];
                    let mut acc = 0f64;
                    for (j, &wt) in t.weights.iter().enumerate() {
                        acc += row[t.start + j] * wt;
                    }
                    op[y * ow + i] = acc;
                }
            } else {
                for x in 0..w {
                    let mut acc = 0f64;
                    for (j, &wt) in t.weights.iter().enumerate() {
                        acc += sp[(t.start + j) * w + x] * wt;
                    }
                    op[i * ow + x] = acc;
                }
            }
        }
    }
    out
}

#[inline]
fn round_u8(v: f64) -> u8 {
    // Pillow's clip8: round-half-up then clamp.
    (v + 0.5).floor().clamp(0.0, 255.0) as u8
}

/// Resize a planar `CHW` `u8` image. `src.len() == channels * src_h * src_w`.
///
/// With [`ResizeOptions::default`] this reproduces
/// `tvF.resize(uint8_chw, [dst_h, dst_w], BICUBIC, antialias=True)` bit-for-bit.
pub fn resize_bicubic(
    src: &[u8],
    channels: usize,
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
    opts: &ResizeOptions,
) -> Vec<u8> {
    assert_eq!(
        src.len(),
        channels * src_h * src_w,
        "source buffer size mismatch"
    );

    let h_taps = build_taps(src_w, dst_w, opts);
    let v_taps = build_taps(src_h, dst_h, opts);

    // Diagnostic paths that keep full precision between passes.
    if opts.precision == Precision::Float || !opts.u8_roundtrip {
        let fsrc: Vec<f64> = src.iter().map(|&v| v as f64).collect();
        let out = match opts.order {
            PassOrder::HorizontalFirst => {
                let t = pass_f64(&fsrc, channels, src_h, src_w, dst_w, &h_taps, true);
                pass_f64(&t, channels, src_h, dst_w, dst_h, &v_taps, false)
            }
            PassOrder::VerticalFirst => {
                let t = pass_f64(&fsrc, channels, src_h, src_w, dst_h, &v_taps, false);
                pass_f64(&t, channels, dst_h, src_w, dst_w, &h_taps, true)
            }
        };
        return out.into_iter().map(round_u8).collect();
    }

    let qh = quantize(&h_taps, opts.precision);
    let qv = quantize(&v_taps, opts.precision);
    match opts.order {
        PassOrder::HorizontalFirst => {
            let t = pass_u8(src, channels, src_h, src_w, dst_w, &qh, true);
            pass_u8(&t, channels, src_h, dst_w, dst_h, &qv, false)
        }
        PassOrder::VerticalFirst => {
            let t = pass_u8(src, channels, src_h, src_w, dst_h, &qv, false);
            pass_u8(&t, channels, dst_h, src_w, dst_w, &qh, true)
        }
    }
}

/// The weight precision that [`Precision::Auto`] picks for one axis — exposed so the
/// tests can assert the reference value of 14.
#[allow(dead_code)] // reachable only from `#[cfg(test)]` code.
pub fn auto_precision_for_axis(in_len: usize, out_len: usize, opts: &ResizeOptions) -> u32 {
    let taps = build_taps(in_len, out_len, opts);
    let wt_max = taps
        .iter()
        .flat_map(|t| t.weights.iter())
        .fold(0.0f64, |m, w| m.max(w.abs()));
    weights_precision(wt_max)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The straightforward `pass_u8` the shipping one replaced: output coordinate outermost,
    /// taps innermost, strided on both axes. Kept as the reference for
    /// [`tests::the_restructured_passes_are_bit_identical_to_the_reference`] only.
    #[allow(clippy::too_many_arguments)]
    fn pass_u8_reference(
        src: &[u8],
        channels: usize,
        h: usize,
        w: usize,
        out_len: usize,
        qt: &QuantTaps,
        horizontal: bool,
    ) -> Vec<u8> {
        let p = qt.precision;
        let half = 1i64 << (p.saturating_sub(1));
        let (oh, ow) = if horizontal {
            (h, out_len)
        } else {
            (out_len, w)
        };
        let mut out = vec![0u8; channels * oh * ow];
        for c in 0..channels {
            let sp = &src[c * h * w..(c + 1) * h * w];
            let op = &mut out[c * oh * ow..(c + 1) * oh * ow];
            for (i, (start, weights)) in qt.taps.iter().enumerate() {
                if horizontal {
                    for y in 0..h {
                        let row = &sp[y * w..(y + 1) * w];
                        let mut acc = 0i64;
                        for (j, &wt) in weights.iter().enumerate() {
                            acc += row[start + j] as i64 * wt as i64;
                        }
                        op[y * ow + i] = ((acc + half) >> p).clamp(0, 255) as u8;
                    }
                } else {
                    for x in 0..w {
                        let mut acc = 0i64;
                        for (j, &wt) in weights.iter().enumerate() {
                            acc += sp[(start + j) * w + x] as i64 * wt as i64;
                        }
                        op[i * ow + x] = ((acc + half) >> p).clamp(0, 255) as u8;
                    }
                }
            }
        }
        out
    }

    fn noisy_plane(channels: usize, h: usize, w: usize) -> Vec<u8> {
        let mut state = 0xdead_beef_cafe_f00du64;
        (0..channels * h * w)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (state >> 56) as u8
            })
            .collect()
    }

    /// Both restructured passes return **exactly** the bytes the strided ones did.
    ///
    /// The horizontal pass moved the source row outermost; the vertical pass now accumulates a
    /// whole output row per tap. Both are safe only because the accumulation is `i64` integer
    /// arithmetic over the same products — this is the check on that reasoning. The geometries
    /// bracket the shipped one (384x256 -> 960x624, pure upscale) with downscales and lopsided
    /// cases, which exercise the wider tap windows.
    #[test]
    fn the_restructured_passes_are_bit_identical_to_the_reference() {
        let opts = ResizeOptions::default();
        for (h, w, dst_h, dst_w) in [
            (256, 384, 624, 960),
            (480, 640, 240, 320),
            (97, 513, 256, 64),
            (33, 33, 33, 33),
            (7, 11, 29, 3),
        ] {
            let src = noisy_plane(3, h, w);
            let h_taps = quantize(&build_taps(w, dst_w, &opts), opts.precision);
            let v_taps = quantize(&build_taps(h, dst_h, &opts), opts.precision);

            let got_h = pass_u8(&src, 3, h, w, dst_w, &h_taps, true);
            let want_h = pass_u8_reference(&src, 3, h, w, dst_w, &h_taps, true);
            assert_eq!(got_h, want_h, "horizontal {h}x{w} -> {dst_w} differs");

            let got_v = pass_u8(&got_h, 3, h, dst_w, dst_h, &v_taps, false);
            let want_v = pass_u8_reference(&want_h, 3, h, dst_w, dst_h, &v_taps, false);
            assert_eq!(got_v, want_v, "vertical {h}x{dst_w} -> {dst_h} differs");
        }
    }
}
