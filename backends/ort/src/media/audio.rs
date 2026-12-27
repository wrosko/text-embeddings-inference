//! Bit-faithful Rust reimplementation of the OmniDeBERTa audio log-mel front end.
//!
//! Vendored from the standalone `omnideberta-audio` crate (MIT, written for this work and
//! validated against a fixture produced by the real HF feature extractor). The only edits on
//! vendoring were to move the hardcoded special-token ids out to [`super::MediaTokens`], which
//! resolves them from the model's own config, and to drop the pre-log `mel_energies` accessor
//! that existed only for the parity diagnosis.
//!
//! Mirrors `feature_extraction_omni_deberta.py` from
//! `knowledgator/OmniDeBERTa-*-Embedder`.
//!
//! Measured parity against the HF fixture: the frame count and validity mask are exact; features
//! differ by at most 3.74e-3, confined to near-silent bins where the additive 1e-3 log floor
//! amplifies the fixture's *own* f32 FFT noise (5.84e-6 wherever mel energy > 0.1). Fed through
//! the real ONNX audio graph that 3.74e-3 becomes an embedding cosine of 0.999999940
//! (1 - cos = 5.96e-8) with identical retrieval ranking.
//!
//! The python forward path, which this crate reproduces verbatim:
//! ```text
//! batch   = pad_sequence(waveforms, batch_first=True)
//! batch   = F.pad(batch, (0, max(0, frame_length + 1 - frame_length//2 - batch.shape[1])))
//! pad     = frame_length // 2                                        # 160
//! frames  = F.pad(batch, (pad, 0)).unfold(-1, frame_length + 1, hop)  # LEFT pad only, win 321
//! frames  = frames[..., :-1] * window                                 # drop last -> 320, then window
//! mag     = torch.fft.rfft(frames, n=fft_length).abs()                # MAGNITUDE, not power
//! feats   = torch.log(mag @ mel_filters + mel_floor)                  # natural log, ADDITIVE floor
//! window_end = arange(n_frames) * hop + frame_length
//! mask    = window_end[None, :] < (lengths[:, None] + pad)
//! feats   = feats.masked_fill(~mask[..., None], padding_value)
//! ```

use std::sync::Arc;

use rustfft::num_complex::Complex64;
use rustfft::FftPlanner;

// ---------------------------------------------------------------------------
// Parameters (OmniDeBERTaFeatureExtractor defaults)
// ---------------------------------------------------------------------------

/// Number of mel bins (`feature_size`).
pub const FEATURE_SIZE: usize = 128;
/// Only sample rate the python extractor accepts.
pub const SAMPLING_RATE: u32 = 16_000;
/// Analysis window in samples (20 ms).
pub const FRAME_LENGTH: usize = 320;
/// Hop in samples (10 ms).
pub const HOP_LENGTH: usize = 160;
/// FFT size; frames are zero-padded from 320 to this.
pub const FFT_LENGTH: usize = 512;
/// Number of rfft bins: `FFT_LENGTH / 2 + 1`.
pub const NUM_FREQUENCY_BINS: usize = FFT_LENGTH / 2 + 1; // 257
pub const MIN_FREQUENCY: f64 = 0.0;
pub const MAX_FREQUENCY: f64 = 8000.0;
/// Additive epsilon inside the log. NOT a `maximum()` clamp.
pub const MEL_FLOOR: f32 = 1e-3;
pub const PADDING_VALUE: f32 = 0.0;

#[derive(Debug)]
pub enum AudioError {
    /// Sample rate differs from 16 kHz (the python code raises here).
    SampleRate {
        got: u32,
        expected: u32,
    },
    Wav(String),
    UnsupportedWav(String),
}

impl std::fmt::Display for AudioError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AudioError::SampleRate { got, expected } => write!(
                f,
                "The model corresponding to this feature extractor was trained using a sampling rate of \
                 {expected} Hz, but got {got} Hz"
            ),
            AudioError::Wav(m) => write!(f, "wav decode error: {m}"),
            AudioError::UnsupportedWav(m) => write!(f, "unsupported wav: {m}"),
        }
    }
}

impl std::error::Error for AudioError {}

pub type Result<T> = std::result::Result<T, AudioError>;

// ---------------------------------------------------------------------------
// Window
// ---------------------------------------------------------------------------

/// `window_function(frame_length, "hann", periodic=True)`.
///
/// GOTCHA: this is the **periodic** Hann, i.e. `0.5 - 0.5*cos(2*pi*n/N)` with
/// denominator `N` (= frame_length), *not* `N - 1`. transformers implements
/// periodic windows by generating `length + 1` points and dropping the last,
/// which is algebraically the same thing. Using the symmetric variant produces a
/// small, *periodic-in-frame* error pattern that is easy to misdiagnose.
pub fn hann_periodic(frame_length: usize) -> Vec<f32> {
    (0..frame_length)
        .map(|n| {
            let x = 2.0 * std::f64::consts::PI * (n as f64) / (frame_length as f64);
            // transformers: 0.5 * (1 - cos(x)) via np.hanning-style power window
            (0.5 - 0.5 * x.cos()) as f32
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Mel filter bank
// ---------------------------------------------------------------------------

/// HTK mel scale: `2595 * log10(1 + f/700)`.
#[inline]
fn hertz_to_mel_htk(freq: f64) -> f64 {
    2595.0 * (1.0 + freq / 700.0).log10()
}

/// Inverse HTK mel scale.
#[inline]
fn mel_to_hertz_htk(mel: f64) -> f64 {
    700.0 * (10f64.powf(mel / 2595.0) - 1.0)
}

/// numpy `linspace(start, stop, num)` — endpoint inclusive.
fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num == 1 {
        return vec![start];
    }
    let step = (stop - start) / ((num - 1) as f64);
    (0..num)
        .map(|i| {
            if i == num - 1 {
                stop // numpy pins the endpoint exactly
            } else {
                start + step * (i as f64)
            }
        })
        .collect()
}

/// Port of `transformers.audio_utils._create_triangular_filter_bank`.
///
/// Returns a row-major `[num_frequency_bins][num_mel_filters]` matrix.
fn create_triangular_filter_bank(fft_freqs: &[f64], filter_freqs: &[f64]) -> Vec<Vec<f64>> {
    let n_mel = filter_freqs.len() - 2;
    // filter_diff = np.diff(filter_freqs)
    let filter_diff: Vec<f64> = filter_freqs.windows(2).map(|w| w[1] - w[0]).collect();

    let mut out = vec![vec![0.0f64; n_mel]; fft_freqs.len()];
    for (i, &f) in fft_freqs.iter().enumerate() {
        for j in 0..n_mel {
            // slopes[i, k] = filter_freqs[k] - fft_freqs[i]
            // down_slopes = -slopes[:, :-2] / filter_diff[:-1]
            let down = -(filter_freqs[j] - f) / filter_diff[j];
            // up_slopes   =  slopes[:, 2:]  / filter_diff[1:]
            let up = (filter_freqs[j + 2] - f) / filter_diff[j + 1];
            out[i][j] = 0.0f64.max(down.min(up));
        }
    }
    out
}

/// Port of `transformers.audio_utils.mel_filter_bank(..., norm=None, mel_scale="htk")`.
///
/// GOTCHAs:
/// * HTK formula, not slaney.
/// * `norm=None` -> **no** slaney area normalization; filter peaks are 1.0.
/// * `fft_freqs = linspace(0, sampling_rate // 2, num_frequency_bins)`.
/// * The top filters are narrower than the 31.25 Hz FFT bin spacing at the
///   bottom of the scale and the *lowest* filter falls entirely between bins
///   0 and 1, so mel channel 0 is identically zero. The python code suppresses
///   the resulting "empty filters" warning; we reproduce the construction
///   faithfully instead of "fixing" it. This is why `features[..., 0]` is
///   exactly `ln(1e-3) = -6.9077554`.
pub fn mel_filter_bank(
    num_frequency_bins: usize,
    num_mel_filters: usize,
    min_frequency: f64,
    max_frequency: f64,
    sampling_rate: u32,
) -> Vec<Vec<f32>> {
    let mel_min = hertz_to_mel_htk(min_frequency);
    let mel_max = hertz_to_mel_htk(max_frequency);

    let mel_freqs = linspace(mel_min, mel_max, num_mel_filters + 2);
    let filter_freqs: Vec<f64> = mel_freqs.iter().map(|&m| mel_to_hertz_htk(m)).collect();

    // NOTE integer division: sampling_rate // 2
    let fft_freqs = linspace(0.0, (sampling_rate / 2) as f64, num_frequency_bins);

    let bank = create_triangular_filter_bank(&fft_freqs, &filter_freqs);
    // .astype(np.float32) in the python constructor
    bank.into_iter()
        .map(|row| row.into_iter().map(|v| v as f32).collect())
        .collect()
}

// ---------------------------------------------------------------------------
// Front end
// ---------------------------------------------------------------------------

/// Number of frames produced for `n_samples` input samples.
///
/// `unfold(-1, frame_length + 1, hop)` over the left-padded signal:
/// `padded_len = n_samples + 160`, window `321`, hop `160`:
/// `n_frames = floor((padded_len - 321) / 160) + 1`.
///
/// Delegates to `text_embeddings_backend_core` on purpose: the request path charges a clip
/// against `--max-batch-tokens` using that same function on the *declared* duration, and the
/// splice length here must come out of the identical arithmetic or the two desync. The local
/// constants are asserted against it below.
pub fn n_frames_for(n_samples: usize) -> usize {
    usize::try_from(text_embeddings_backend_core::audio_frames_for_samples(
        n_samples as u64,
    ))
    .unwrap_or(usize::MAX)
}

/// One FFT bin's non-zero span of the mel bank.
///
/// The triangular bank is sparse: filter `j` is non-zero only between `filter_freqs[j]` and
/// `filter_freqs[j + 2]`, so each of the 257 bins feeds a handful of adjacent mel channels out of
/// 128 — a few hundred non-zero weights in the whole 32 896-entry matrix. Walking the span
/// instead of the row is what turns the mel projection from the dominant cost of the front end
/// into a rounding error on it.
///
/// Dropping a zero weight is exact, not an approximation: the skipped term is `mag * 0.0`, the
/// weights and magnitudes are all non-negative so no accumulator is ever `-0.0`, and `x + 0.0 ==
/// x` for every other finite `x`. The surviving terms are added in the same bin order as before,
/// which is what keeps each sum bit-for-bit identical.
#[derive(Clone, Copy)]
struct BinSpan {
    /// First mel channel this bin contributes to.
    mel_start: u32,
    /// Offset of this bin's weights in [`LogMel::mel_weights`].
    weight_offset: u32,
    /// Number of consecutive mel channels, i.e. of weights.
    len: u32,
}

/// Precomputed, reusable front end (window, mel bank, FFT plan).
pub struct LogMel {
    /// The python constructor's float32 window, promoted to f64 so the inner loop needs no cast.
    /// The *values* are the float32 ones — that is spec — only the accumulation is wider.
    window64: Vec<f64>,
    /// Per-FFT-bin span into `mel_weights`; `[257]`.
    bin_spans: Vec<BinSpan>,
    /// The non-zero mel weights of every bin, concatenated in bin order. The same float32 values
    /// the dense `[257][128]` matrix held, with the same promotion to f64.
    mel_weights: Vec<f64>,
    fft: Arc<dyn rustfft::Fft<f64>>,
}

impl Default for LogMel {
    fn default() -> Self {
        Self::new()
    }
}

impl LogMel {
    /// Build the window, mel filter bank and FFT plan once, for reuse across clips.
    ///
    /// The *constants* (window, mel filters) are the float32 values the python constructor
    /// produces via `.astype(np.float32)` — that part is spec, not a precision choice. The FFT and
    /// the mel projection then accumulate in **f64**. torch's literal dtype there is f32, and the
    /// standalone crate this was vendored from implements both and measures them: f64 comes out
    /// marginally *closer* to the torch fixture, because it does not stack a second layer of f32
    /// FFT noise on top of the ground truth's own. The f32 path was dropped on vendoring rather
    /// than shipped as an unreachable alternative.
    pub fn new() -> Self {
        let window = hann_periodic(FRAME_LENGTH);
        let mel_filters = mel_filter_bank(
            NUM_FREQUENCY_BINS,
            FEATURE_SIZE,
            MIN_FREQUENCY,
            MAX_FREQUENCY,
            SAMPLING_RATE,
        );
        let window64 = window.iter().map(|&v| v as f64).collect();

        // Compress each bin's row to its non-zero span. `mel_filters` is already the float32
        // matrix the python constructor produces; only its zeros are dropped.
        let mut bin_spans = Vec::with_capacity(mel_filters.len());
        let mut mel_weights = Vec::new();
        for row in &mel_filters {
            let span = match row.iter().position(|&v| v != 0.0) {
                Some(start) => {
                    let end = row
                        .iter()
                        .rposition(|&v| v != 0.0)
                        .expect("a first non-zero implies a last");
                    let weight_offset = mel_weights.len() as u32;
                    mel_weights.extend(row[start..=end].iter().map(|&v| v as f64));
                    BinSpan {
                        mel_start: start as u32,
                        weight_offset,
                        len: (end + 1 - start) as u32,
                    }
                }
                // An all-zero row contributes nothing: the lowest filters really are empty, see
                // `mel_filter_bank`.
                None => BinSpan {
                    mel_start: 0,
                    weight_offset: mel_weights.len() as u32,
                    len: 0,
                },
            };
            bin_spans.push(span);
        }

        let fft = FftPlanner::<f64>::new().plan_fft_forward(FFT_LENGTH);

        Self {
            window64,
            bin_spans,
            mel_weights,
            fft,
        }
    }

    /// Build the left-padded, min-length-guaranteed signal.
    ///
    /// Python, in this order:
    /// 1. `F.pad(batch, (0, max(0, 321 - 160 - n)))` -> RIGHT pad to >= 161.
    /// 2. `F.pad(batch, (160, 0))`                   -> LEFT pad 160.
    ///
    /// There is no right padding beyond the min-length guarantee and no
    /// librosa-style centering: frame `i` starts at `i*160 - 160` in
    /// original-signal coordinates, so frame 0 is half zeros.
    fn padded_signal(samples: &[f32]) -> Vec<f32> {
        let pad = FRAME_LENGTH / 2; // 160
        let min_len = FRAME_LENGTH + 1 - pad; // 161
        let n = samples.len();
        let mut sig = Vec::with_capacity(pad + n.max(min_len));
        sig.extend(std::iter::repeat_n(0.0f32, pad));
        sig.extend_from_slice(samples);
        if n < min_len {
            sig.extend(std::iter::repeat_n(0.0f32, min_len - n));
        }
        sig
    }

    /// Compute `[n_frames * 128]` row-major log-mel features plus the per-frame
    /// validity mask.
    pub fn compute(
        &self,
        samples: &[f32],
        sample_rate: u32,
    ) -> Result<(Vec<f32>, Vec<bool>, usize)> {
        if sample_rate != SAMPLING_RATE {
            return Err(AudioError::SampleRate {
                got: sample_rate,
                expected: SAMPLING_RATE,
            });
        }

        let n_samples = samples.len();
        let pad = FRAME_LENGTH / 2;
        let sig = Self::padded_signal(samples);
        let n_frames = n_frames_for(n_samples);
        let mut features = vec![0.0f32; n_frames * FEATURE_SIZE];

        self.fill(&sig, n_frames, &mut features);

        // window_end = arange(n_frames) * hop + frame_length
        // mask = window_end < lengths + pad
        // -> frame i is real iff i*160 + 320 < n_samples + 160
        let mask: Vec<bool> = (0..n_frames)
            .map(|i| i * HOP_LENGTH + FRAME_LENGTH < n_samples + pad)
            .collect();

        for (i, &keep) in mask.iter().enumerate() {
            if !keep {
                for v in &mut features[i * FEATURE_SIZE..(i + 1) * FEATURE_SIZE] {
                    *v = PADDING_VALUE;
                }
            }
        }

        Ok((features, mask, n_frames))
    }

    fn fill(&self, sig: &[f32], n_frames: usize, out: &mut [f32]) {
        let fft = &self.fft;
        // Re-zeroed every frame, not once: `Fft::process` is in-place, so the previous frame's
        // spectrum is sitting in the zero-padding region when the next frame starts.
        let mut buf = vec![Complex64::new(0.0, 0.0); FFT_LENGTH];
        let mut acc = vec![0.0f64; FEATURE_SIZE];
        let floor = MEL_FLOOR as f64;
        for i in 0..n_frames {
            let frame = &sig[i * HOP_LENGTH..i * HOP_LENGTH + FRAME_LENGTH];
            let (windowed, tail) = buf.split_at_mut(FRAME_LENGTH);
            for ((slot, &sample), &w) in windowed.iter_mut().zip(frame).zip(&self.window64) {
                *slot = Complex64::new(sample as f64 * w, 0.0);
            }
            tail.fill(Complex64::new(0.0, 0.0));
            fft.process(&mut buf);
            acc.iter_mut().for_each(|v| *v = 0.0);
            for (bin, span) in buf.iter().zip(&self.bin_spans).take(NUM_FREQUENCY_BINS) {
                let mag = bin.norm();
                if mag == 0.0 || span.len == 0 {
                    continue;
                }
                let start = span.mel_start as usize;
                let offset = span.weight_offset as usize;
                let len = span.len as usize;
                for (a, &w) in acc[start..start + len]
                    .iter_mut()
                    .zip(&self.mel_weights[offset..offset + len])
                {
                    *a += mag * w;
                }
            }
            let row = &mut out[i * FEATURE_SIZE..(i + 1) * FEATURE_SIZE];
            for (slot, &a) in row.iter_mut().zip(acc.iter()) {
                *slot = (a + floor).ln() as f32;
            }
        }
    }
}

/// The process-wide front end.
///
/// The window, the mel bank and the FFT plan depend on nothing but the compile-time constants, so
/// there is exactly one of them for the life of the process. Before this, [`log_mel`] built a
/// fresh one per clip; measured on the 2 s fixture that cost 0.138 ms of the 0.897 ms the call
/// took, which is small next to the projection itself but is pure waste — the constants are
/// identical every time.
fn shared_log_mel() -> &'static LogMel {
    static SHARED: std::sync::OnceLock<LogMel> = std::sync::OnceLock::new();
    SHARED.get_or_init(LogMel::new)
}

/// Compute log-mel features with the process-wide front end (f64 accumulation).
///
/// Returns `(features[n_frames * 128] row-major, mask[n_frames], n_frames)`.
pub fn log_mel(samples: &[f32], sample_rate: u32) -> Result<(Vec<f32>, Vec<bool>, usize)> {
    shared_log_mel().compute(samples, sample_rate)
}

// ---------------------------------------------------------------------------
// WAV decoding
// ---------------------------------------------------------------------------

/// Decoded waveform: mono f32 in `[-1, 1]` plus its sample rate.
pub struct Waveform {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

/// Decode a WAV file from bytes.
///
/// PCM16 is scaled by `1 / 32768.0` (matching how the fixtures were produced).
/// Multi-channel input is downmixed by averaging.
pub fn decode_wav(bytes: &[u8]) -> Result<Waveform> {
    let cursor = std::io::Cursor::new(bytes);
    let mut reader = hound::WavReader::new(cursor).map_err(|e| AudioError::Wav(e.to_string()))?;
    let spec = reader.spec();
    let channels = spec.channels as usize;
    if channels == 0 {
        return Err(AudioError::UnsupportedWav("zero channels".into()));
    }

    let interleaved: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|s| s.map(|v| v as f32 / 32768.0))
            .collect::<std::result::Result<_, _>>()
            .map_err(|e| AudioError::Wav(e.to_string()))?,
        (hound::SampleFormat::Int, 32) => reader
            .samples::<i32>()
            .map(|s| s.map(|v| v as f32 / 2147483648.0))
            .collect::<std::result::Result<_, _>>()
            .map_err(|e| AudioError::Wav(e.to_string()))?,
        (hound::SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .collect::<std::result::Result<_, _>>()
            .map_err(|e| AudioError::Wav(e.to_string()))?,
        (fmt, bits) => return Err(AudioError::UnsupportedWav(format!("{fmt:?}/{bits}-bit"))),
    };

    let samples = if channels == 1 {
        interleaved
    } else {
        interleaved
            .chunks(channels)
            .map(|c| c.iter().sum::<f32>() / channels as f32)
            .collect()
    };

    Ok(Waveform {
        samples,
        sample_rate: spec.sample_rate,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_count_32000_is_199() {
        assert_eq!(n_frames_for(32000), 199);
        // padded_len = 32160, (32160 - 321)/160 + 1 = 199
    }

    #[test]
    fn hann_is_periodic_not_symmetric() {
        let w = hann_periodic(FRAME_LENGTH);
        assert_eq!(w.len(), 320);
        assert_eq!(w[0], 0.0);
        // periodic Hann: w[N/2] == 1.0 exactly; symmetric Hann would not peak here
        assert!((w[160] - 1.0).abs() < 1e-7, "w[160]={}", w[160]);
        // w[n] == w[N-n] for n in 1..N
        for n in 1..320 {
            assert!((w[n] - w[320 - n]).abs() < 1e-6);
        }
    }

    #[test]
    fn mel_bank_shape_and_zero_first_filter() {
        let b = mel_filter_bank(NUM_FREQUENCY_BINS, FEATURE_SIZE, 0.0, 8000.0, 16000);
        assert_eq!(b.len(), 257);
        assert_eq!(b[0].len(), 128);
        // Lowest filter spans (0, 13.8, 27.9) Hz and falls entirely between FFT
        // bins 0 (0 Hz) and 1 (31.25 Hz): identically zero. norm=None, so no
        // area normalization rescues it.
        assert!(b.iter().all(|row| row[0] == 0.0));
    }

    #[test]
    fn rejects_non_16k() {
        assert!(log_mel(&vec![0.0; 1000], 22050).is_err());
    }

    /// The front end's own constants must agree with the ones the request path budgets against,
    /// or an admitted clip would be spliced at a different length than it was charged for.
    #[test]
    fn the_constants_match_the_admission_path() {
        use text_embeddings_backend_core as core;
        assert_eq!(FRAME_LENGTH as u64, core::AUDIO_FRAME_LENGTH);
        assert_eq!(HOP_LENGTH as u64, core::AUDIO_HOP_LENGTH);
        assert_eq!(SAMPLING_RATE as u64, core::AUDIO_SAMPLING_RATE);
        for samples in [0usize, 1, 161, 320, 16_000, 32_000, 160_000] {
            assert_eq!(
                n_frames_for(samples) as u64,
                core::audio_frames_for_samples(samples as u64),
                "samples={samples}"
            );
        }
    }

    /// 2.00 s at 16 kHz is the verified fixture geometry: 199 frames, 50 audio tokens, 55 ids.
    #[test]
    fn two_seconds_gives_the_fixture_geometry() {
        use text_embeddings_backend_core as core;
        let samples = vec![0.0f32; 32_000];
        let (features, mask, n_frames) = log_mel(&samples, SAMPLING_RATE).expect("16 kHz");
        assert_eq!(n_frames, 199);
        assert_eq!(mask.len(), 199);
        assert_eq!(features.len(), 199 * FEATURE_SIZE);
        assert_eq!(core::audio_tokens_for_frames(n_frames as u64), 50);
        // The same clip costs 55 ids under OmniDeBERTa's framing and 54 under Gemma's; the mel
        // features above are shared by both.
        let omni = core::MediaGeometry::OmniDeberta {
            image_size: 256,
            patch_size: 16,
        };
        let gemma = core::MediaGeometry::EmbeddingGemma2 {
            patch_size: 16,
            pooling_kernel_size: 3,
            max_soft_tokens: 280,
        };
        let clip = core::MediaKind::Audio { duration_ms: 2_000 };
        assert_eq!(omni.sequence_tokens(&clip), Ok(55));
        assert_eq!(gemma.sequence_tokens(&clip), Ok(54));
    }

    /// The sparse mel projection is **bit-for-bit** the dense one.
    ///
    /// The shipping `fill` walks only each FFT bin's non-zero span of the triangular bank. This
    /// test recomputes the same features through the dense `[257][128]` matrix — the loop the
    /// sparse one replaced, written out here rather than kept as a second shipping path — and
    /// compares the raw bits. It is the gate on the claim in [`BinSpan`]: dropping a zero weight
    /// changes nothing, because the surviving terms are added in the same order.
    #[test]
    fn the_sparse_mel_projection_matches_the_dense_one_bit_for_bit() {
        let bank = mel_filter_bank(
            NUM_FREQUENCY_BINS,
            FEATURE_SIZE,
            MIN_FREQUENCY,
            MAX_FREQUENCY,
            SAMPLING_RATE,
        );
        let dense: Vec<Vec<f64>> = bank
            .iter()
            .map(|r| r.iter().map(|&v| v as f64).collect())
            .collect();
        let window: Vec<f64> = hann_periodic(FRAME_LENGTH)
            .iter()
            .map(|&v| v as f64)
            .collect();
        let fft = FftPlanner::<f64>::new().plan_fft_forward(FFT_LENGTH);
        let floor = MEL_FLOOR as f64;

        // A deterministic, broadband signal: a cheap LCG mapped to [-1, 1), so every bin carries
        // a non-trivial magnitude and no span is exercised only at zero.
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let samples: Vec<f32> = (0..16_000)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                ((state >> 40) as f32 / 8_388_608.0) - 1.0
            })
            .collect();

        let logmel = LogMel::new();
        let (got, _, n_frames) = logmel.compute(&samples, SAMPLING_RATE).expect("16 kHz");

        let sig = LogMel::padded_signal(&samples);
        let mut want = vec![0.0f32; n_frames * FEATURE_SIZE];
        let mut buf = vec![Complex64::new(0.0, 0.0); FFT_LENGTH];
        let mut acc = vec![0.0f64; FEATURE_SIZE];
        for i in 0..n_frames {
            let frame = &sig[i * HOP_LENGTH..i * HOP_LENGTH + FRAME_LENGTH];
            for (k, slot) in buf.iter_mut().enumerate() {
                *slot = if k < FRAME_LENGTH {
                    Complex64::new(frame[k] as f64 * window[k], 0.0)
                } else {
                    Complex64::new(0.0, 0.0)
                };
            }
            fft.process(&mut buf);
            acc.iter_mut().for_each(|v| *v = 0.0);
            for (b, bin) in buf.iter().enumerate().take(NUM_FREQUENCY_BINS) {
                let mag = bin.norm();
                if mag == 0.0 {
                    continue;
                }
                for j in 0..FEATURE_SIZE {
                    acc[j] += mag * dense[b][j];
                }
            }
            for j in 0..FEATURE_SIZE {
                want[i * FEATURE_SIZE + j] = (acc[j] + floor).ln() as f32;
            }
        }

        // `compute` zeroes the frames past the last valid window; compare only the real ones,
        // which is where the projection actually ran.
        let valid = (0..n_frames)
            .filter(|i| i * HOP_LENGTH + FRAME_LENGTH < samples.len() + FRAME_LENGTH / 2)
            .count();
        assert!(valid > 0, "the signal produced no valid frames");
        let mismatch = got[..valid * FEATURE_SIZE]
            .iter()
            .zip(&want[..valid * FEATURE_SIZE])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let worst = got[..valid * FEATURE_SIZE]
            .iter()
            .zip(&want[..valid * FEATURE_SIZE])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            mismatch,
            0,
            "{mismatch}/{} features differ from the dense projection, worst {worst:e}",
            valid * FEATURE_SIZE
        );
    }

    /// Silence floors at `ln(1e-3)`: the epsilon is *additive* inside the log, not a
    /// `maximum(x, 1e-3)` clamp, so the minimum attainable feature value is -6.9077554 rather
    /// than the log of a clamped input.
    #[test]
    fn silence_floors_at_ln_of_the_additive_epsilon() {
        let samples = vec![0.0f32; 16_000];
        let (features, mask, _) = log_mel(&samples, SAMPLING_RATE).expect("16 kHz");
        let floor = (MEL_FLOOR as f64).ln() as f32;
        assert!((floor - -6.9077554).abs() < 1e-6, "floor={floor}");
        // Frames past the last valid window are zeroed by the mask; check a real one.
        assert!(mask[0], "frame 0 should be valid");
        for v in features.iter().take(FEATURE_SIZE) {
            assert_eq!(*v, floor, "silent bin is not the log floor");
        }
    }

    /// A WAV round trip: 16-bit PCM decodes to the scale the fixtures were produced at.
    #[test]
    fn pcm16_decodes_to_the_fixture_scale() {
        let mut bytes = Vec::new();
        {
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: SAMPLING_RATE,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let cursor = std::io::Cursor::new(&mut bytes);
            let mut writer = hound::WavWriter::new(cursor, spec).expect("writer");
            for v in [0i16, 16_384, -16_384, 32_767] {
                writer.write_sample(v).expect("write");
            }
            writer.finalize().expect("finalize");
        }
        let wave = decode_wav(&bytes).expect("decode");
        assert_eq!(wave.sample_rate, SAMPLING_RATE);
        assert_eq!(wave.samples.len(), 4);
        assert_eq!(wave.samples[0], 0.0);
        assert_eq!(wave.samples[1], 0.5);
        assert_eq!(wave.samples[2], -0.5);
    }

    #[test]
    fn a_non_wav_payload_is_a_decode_error() {
        assert!(matches!(
            decode_wav(b"not a wav file at all"),
            Err(AudioError::Wav(_))
        ));
    }
}
