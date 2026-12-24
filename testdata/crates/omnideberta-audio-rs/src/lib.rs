//! Bit-faithful Rust reimplementation of the OmniDeBERTa audio log-mel front end.
//!
//! Mirrors `feature_extraction_omni_deberta.py` from
//! `knowledgator/OmniDeBERTa-100M-A30M-Embedder`.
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

use rustfft::num_complex::{Complex32, Complex64};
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

// Audio special-token ids (verified against the fixture's `audio_input_ids`).
pub const CLS_TOKEN_ID: i64 = 1;
pub const SEP_TOKEN_ID: i64 = 2;
pub const EMBED_TOKEN_ID: i64 = 128_009;
pub const BOA_TOKEN_ID: i64 = 128_003; // [AUD]
pub const EOA_TOKEN_ID: i64 = 128_004; // [/AUD]
pub const AUD_FRAME_TOKEN_ID: i64 = 128_012;

#[derive(Debug)]
pub enum AudioError {
    /// Sample rate differs from 16 kHz (the python code raises here).
    SampleRate { got: u32, expected: u32 },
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
pub fn n_frames_for(n_samples: usize) -> usize {
    // min-length guarantee: F.pad(batch, (0, max(0, 321 - 160 - n)))
    let n = n_samples.max(FRAME_LENGTH + 1 - FRAME_LENGTH / 2); // >= 161
    let padded_len = n + FRAME_LENGTH / 2;
    if padded_len < FRAME_LENGTH + 1 {
        return 0;
    }
    (padded_len - (FRAME_LENGTH + 1)) / HOP_LENGTH + 1
}

/// Arithmetic precision used for the FFT and the mel projection.
///
/// The *constants* (window, mel filters) are always the float32 values the
/// python constructor produces via `.astype(np.float32)` — that part is spec,
/// not a precision choice. This only selects the accumulation precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// Literal torch dtype: f32 FFT and f32 projection.
    F32,
    /// f64 FFT and projection (default). Mathematically closer to the exact
    /// result and, empirically, marginally closer to the torch fixture too,
    /// because it does not add a second layer of f32 FFT noise on top of the
    /// ground truth's own. See `tests/parity.rs` for the measured difference.
    F64,
}

/// Precomputed, reusable front end (window, mel bank, FFT plan).
pub struct LogMel {
    /// float32 values, exactly as the python constructor holds them.
    window: Vec<f32>,
    /// `[257][128]`, row-major, float32 values.
    mel_filters: Vec<Vec<f32>>,
    /// The same constants promoted to f64 for the F64 path (no new information,
    /// just avoids a cast in the inner loop).
    window64: Vec<f64>,
    mel_filters64: Vec<Vec<f64>>,
    precision: Precision,
    fft32: Option<Arc<dyn rustfft::Fft<f32>>>,
    fft64: Option<Arc<dyn rustfft::Fft<f64>>>,
}

impl Default for LogMel {
    fn default() -> Self {
        Self::new()
    }
}

impl LogMel {
    /// Default front end (f64 accumulation).
    pub fn new() -> Self {
        Self::with_precision(Precision::F64)
    }

    pub fn with_precision(precision: Precision) -> Self {
        let window = hann_periodic(FRAME_LENGTH);
        let mel_filters = mel_filter_bank(
            NUM_FREQUENCY_BINS,
            FEATURE_SIZE,
            MIN_FREQUENCY,
            MAX_FREQUENCY,
            SAMPLING_RATE,
        );
        let window64 = window.iter().map(|&v| v as f64).collect();
        let mel_filters64 = mel_filters
            .iter()
            .map(|r| r.iter().map(|&v| v as f64).collect())
            .collect();

        let (fft32, fft64) = match precision {
            Precision::F32 => (
                Some(FftPlanner::<f32>::new().plan_fft_forward(FFT_LENGTH)),
                None,
            ),
            Precision::F64 => (
                None,
                Some(FftPlanner::<f64>::new().plan_fft_forward(FFT_LENGTH)),
            ),
        };

        Self {
            window,
            mel_filters,
            window64,
            mel_filters64,
            precision,
            fft32,
            fft64,
        }
    }

    pub fn window(&self) -> &[f32] {
        &self.window
    }

    pub fn mel_filters(&self) -> &[Vec<f32>] {
        &self.mel_filters
    }

    pub fn precision(&self) -> Precision {
        self.precision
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
        sig.extend(std::iter::repeat(0.0f32).take(pad));
        sig.extend_from_slice(samples);
        if n < min_len {
            sig.extend(std::iter::repeat(0.0f32).take(min_len - n));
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

        match self.precision {
            Precision::F32 => self.fill_f32(&sig, n_frames, &mut features),
            Precision::F64 => self.fill_f64(&sig, n_frames, &mut features),
        }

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

    fn fill_f32(&self, sig: &[f32], n_frames: usize, out: &mut [f32]) {
        let fft = self.fft32.as_ref().expect("f32 plan");
        let mut buf = vec![Complex32::new(0.0, 0.0); FFT_LENGTH];
        let mut acc = vec![0.0f32; FEATURE_SIZE];
        for i in 0..n_frames {
            let frame = &sig[i * HOP_LENGTH..i * HOP_LENGTH + FRAME_LENGTH];
            for (k, slot) in buf.iter_mut().enumerate() {
                // rfft(n=512) zero-pads the 320-sample frame on the right.
                *slot = if k < FRAME_LENGTH {
                    Complex32::new(frame[k] * self.window[k], 0.0)
                } else {
                    Complex32::new(0.0, 0.0)
                };
            }
            fft.process(&mut buf);
            acc.iter_mut().for_each(|v| *v = 0.0);
            for b in 0..NUM_FREQUENCY_BINS {
                // .abs() -> MAGNITUDE of the complex spectrum, not power.
                let mag = buf[b].norm();
                if mag == 0.0 {
                    continue;
                }
                let filt = &self.mel_filters[b];
                for j in 0..FEATURE_SIZE {
                    acc[j] += mag * filt[j];
                }
            }
            let row = &mut out[i * FEATURE_SIZE..(i + 1) * FEATURE_SIZE];
            for j in 0..FEATURE_SIZE {
                // log(x + 1e-3): ADDITIVE epsilon, not maximum(x, 1e-3). The
                // minimum attainable value is therefore ln(1e-3) = -6.9077554.
                row[j] = (acc[j] + MEL_FLOOR).ln();
            }
        }
    }

    fn fill_f64(&self, sig: &[f32], n_frames: usize, out: &mut [f32]) {
        let fft = self.fft64.as_ref().expect("f64 plan");
        let mut buf = vec![Complex64::new(0.0, 0.0); FFT_LENGTH];
        let mut acc = vec![0.0f64; FEATURE_SIZE];
        let floor = MEL_FLOOR as f64;
        for i in 0..n_frames {
            let frame = &sig[i * HOP_LENGTH..i * HOP_LENGTH + FRAME_LENGTH];
            for (k, slot) in buf.iter_mut().enumerate() {
                *slot = if k < FRAME_LENGTH {
                    Complex64::new(frame[k] as f64 * self.window64[k], 0.0)
                } else {
                    Complex64::new(0.0, 0.0)
                };
            }
            fft.process(&mut buf);
            acc.iter_mut().for_each(|v| *v = 0.0);
            for b in 0..NUM_FREQUENCY_BINS {
                let mag = buf[b].norm();
                if mag == 0.0 {
                    continue;
                }
                let filt = &self.mel_filters64[b];
                for j in 0..FEATURE_SIZE {
                    acc[j] += mag * filt[j];
                }
            }
            let row = &mut out[i * FEATURE_SIZE..(i + 1) * FEATURE_SIZE];
            for j in 0..FEATURE_SIZE {
                row[j] = (acc[j] + floor).ln() as f32;
            }
        }
    }

    /// Mel energies *before* the log, i.e. `magnitude @ mel_filters`.
    ///
    /// Exposed because this is the dtype-independent quantity: the log's
    /// additive 1e-3 floor amplifies tiny absolute errors in near-silent bins
    /// into large log-domain differences, so pre-log energies are the honest
    /// way to compare two implementations.
    pub fn mel_energies(&self, samples: &[f32], sample_rate: u32) -> Result<(Vec<f32>, usize)> {
        let (feats, _, n_frames) = self.compute(samples, sample_rate)?;
        let energies = feats
            .iter()
            .map(|&v| (v as f64).exp() - MEL_FLOOR as f64)
            .map(|v| v as f32)
            .collect();
        Ok((energies, n_frames))
    }
}

/// Convenience wrapper: builds a fresh [`LogMel`] per call (f64 accumulation).
///
/// Returns `(features[n_frames * 128] row-major, mask[n_frames], n_frames)`.
pub fn log_mel(samples: &[f32], sample_rate: u32) -> Result<(Vec<f32>, Vec<bool>, usize)> {
    LogMel::new().compute(samples, sample_rate)
}

/// As [`log_mel`], with an explicit accumulation precision.
pub fn log_mel_with(
    samples: &[f32],
    sample_rate: u32,
    precision: Precision,
) -> Result<(Vec<f32>, Vec<bool>, usize)> {
    LogMel::with_precision(precision).compute(samples, sample_rate)
}

// ---------------------------------------------------------------------------
// SSCP length reduction
// ---------------------------------------------------------------------------

/// One stride-2 / kernel-3 / padding-1 convolution length reduction:
/// `floor((n + 2*1 - 3) / 2) + 1 = floor((n - 1) / 2) + 1`, which equals
/// `ceil(n / 2)` for `n >= 1`.
pub fn sscp_out_len(n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    (n + 2 - 3) / 2 + 1
}

/// Frames -> audio tokens: the SSCP front end applies the reduction twice.
pub fn n_audio_tokens(n_frames: usize) -> usize {
    sscp_out_len(sscp_out_len(n_frames))
}

// ---------------------------------------------------------------------------
// Token layout
// ---------------------------------------------------------------------------

/// `[CLS] [EMBED] [AUD] [AUD_FRAME]*n [/AUD] [SEP]` -> `n + 5` ids.
pub fn build_audio_input_ids(n_audio_tokens: usize) -> Vec<i64> {
    let mut ids = Vec::with_capacity(n_audio_tokens + 5);
    ids.push(CLS_TOKEN_ID);
    ids.push(EMBED_TOKEN_ID);
    ids.push(BOA_TOKEN_ID);
    ids.extend(std::iter::repeat(AUD_FRAME_TOKEN_ID).take(n_audio_tokens));
    ids.push(EOA_TOKEN_ID);
    ids.push(SEP_TOKEN_ID);
    ids
}

/// All-ones attention mask matching [`build_audio_input_ids`].
pub fn build_audio_attention_mask(n_audio_tokens: usize) -> Vec<i64> {
    vec![1i64; n_audio_tokens + 5]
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
    let mut reader =
        hound::WavReader::new(cursor).map_err(|e| AudioError::Wav(e.to_string()))?;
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
        (fmt, bits) => {
            return Err(AudioError::UnsupportedWav(format!("{fmt:?}/{bits}-bit")))
        }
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
    fn sscp_reduction_199_100_50() {
        assert_eq!(sscp_out_len(199), 100);
        assert_eq!(sscp_out_len(100), 50);
        assert_eq!(n_audio_tokens(199), 50);
        // equals ceil(n/2)
        for n in 1..500usize {
            assert_eq!(sscp_out_len(n), n.div_ceil(2), "n={n}");
        }
        assert_eq!(sscp_out_len(0), 0);
    }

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

    #[test]
    fn token_layout() {
        let ids = build_audio_input_ids(50);
        assert_eq!(ids.len(), 55);
        assert_eq!(&ids[..3], &[1, 128009, 128003]);
        assert_eq!(&ids[53..], &[128004, 2]);
        assert!(ids[3..53].iter().all(|&t| t == 128012));
    }
}
