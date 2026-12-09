//! Real-time FFT spectrum analyzer and 6-band musical frequency grouping.
//!
//! When compiled with the `fft` feature, applies a Hann window to the input samples,
//! computes a forward real-to-complex FFT via `realfft`, normalizes bin magnitudes by
//! `2.0 / fft_size`, averages bins into 6 musical frequency bands (Sub-Bass through Treble),
//! and applies an asymmetric attack/release envelope (instant attack, exponential decay
//! with factor `0.65`). When `fft` is disabled, returns empty/zeroed spectrum data.

#[cfg(feature = "fft")]
use realfft::{RealFftPlanner, RealToComplex};
#[cfg(feature = "fft")]
use rustfft::num_complex::Complex32;
#[cfg(feature = "fft")]
use std::sync::Arc;

/// Number of primary musical frequency bands.
pub const NUM_BANDS: usize = 6;

/// Output spectrum containing raw magnitudes and grouped musical frequency bands.
#[derive(Debug, Clone)]
pub struct SpectrumData {
    /// Normalized magnitudes for each FFT bin (`0` Hz to Nyquist `sample_rate / 2`).
    pub raw_bins: Vec<f32>,
    /// Grouped musical bands: `[Sub-Bass, Bass, Low-Mid, Mid, High-Mid, Treble]`.
    pub bands: [f32; NUM_BANDS],
}

/// Real-time FFT spectrum analyzer with pre-allocated scratch buffers.
pub struct SpectrumAnalyzer {
    /// Planned real-to-complex forward FFT instance for `fft_size`.
    #[cfg(feature = "fft")]
    fft: Arc<dyn RealToComplex<f32>>,
    /// Precomputed Hann window coefficients of length `fft_size`.
    #[cfg(feature = "fft")]
    window: Vec<f32>,
    /// Pre-allocated time-domain input buffer (windowed & zero-padded to `fft_size`).
    #[cfg(feature = "fft")]
    input_buffer: Vec<f32>,
    /// Pre-allocated complex frequency-domain output buffer (`fft_size / 2 + 1` bins).
    #[cfg(feature = "fft")]
    output_buffer: Vec<Complex32>,
    /// Pre-allocated FFT scratch workspace required by `realfft`.
    #[cfg(feature = "fft")]
    scratch: Vec<Complex32>,
    /// Per-band smoothed envelope state (instant attack, `0.65` exponential release).
    #[cfg(feature = "fft")]
    smoothed_bands: [f32; NUM_BANDS],
    /// Audio sample rate in Hz (used to map FFT bin indices to frequencies).
    sample_rate: f32,
    /// Number of time-domain samples per FFT frame (e.g. `512`).
    fft_size: usize,
}

impl SpectrumAnalyzer {
    /// Create a new `SpectrumAnalyzer` for given FFT size (e.g. `512`) and sample rate (e.g. `44100.0`).
    ///
    /// Precomputes the Hann window `w[i] = 0.5 * (1 - cos(2*pi*i / (N - 1)))` and allocates
    /// all FFT input/output/scratch buffers up front.
    pub fn new(fft_size: usize, sample_rate: f32) -> Self {
        #[cfg(feature = "fft")]
        {
            let mut planner = RealFftPlanner::<f32>::new();
            let fft = planner.plan_fft_forward(fft_size);
            let scratch_len = fft.get_scratch_len();

            // Precompute Hann window to minimize spectral leakage (flat 1.0 if fft_size <= 1).
            let window: Vec<f32> = if fft_size <= 1 {
                vec![1.0; fft_size]
            } else {
                (0..fft_size)
                    .map(|i| {
                        0.5 * (1.0
                            - (2.0 * std::f32::consts::PI * i as f32 / (fft_size - 1) as f32).cos())
                    })
                    .collect()
            };

            let output_len = fft_size / 2 + 1;

            Self {
                fft,
                window,
                input_buffer: vec![0.0; fft_size],
                output_buffer: vec![Complex32::default(); output_len],
                scratch: vec![Complex32::default(); scratch_len],
                smoothed_bands: [0.0; NUM_BANDS],
                sample_rate,
                fft_size,
            }
        }
        #[cfg(not(feature = "fft"))]
        {
            Self {
                sample_rate,
                fft_size,
            }
        }
    }

    /// Return the configured FFT window size in samples.
    #[inline(always)]
    pub fn fft_size(&self) -> usize {
        self.fft_size
    }

    /// Return the configured audio sample rate in Hz.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Computes FFT and returns the spectrum data.
    ///
    /// Reuses internal FFT/scratch buffers; allocates `raw_bins` in the returned [`SpectrumData`].
    ///
    /// # Pipeline (`fft` feature enabled)
    /// 1. Multiply up to `fft_size` input samples by the Hann window (zero-padding any remainder).
    /// 2. Run `realfft` forward transform into `output_buffer`.
    /// 3. Convert complex bins to normalized magnitudes `|X[k]| * (2.0 / fft_size)`.
    /// 4. Bin-average into 6 musical frequency bands (`20..60`, `60..250`, `250..500`,
    ///    `500..2000`, `2000..6000`, `6000..=20000` Hz).
    /// 5. Apply fast-attack, exponential-decay (`0.65`) temporal smoothing per band.
    #[allow(unused_variables)]
    pub fn compute(&mut self, samples: &[f32]) -> SpectrumData {
        #[cfg(feature = "fft")]
        {
            let len = samples.len().min(self.fft_size);

            // 1. Copy and apply Hann window
            for (i, &sample) in samples.iter().take(len).enumerate() {
                self.input_buffer[i] = sample * self.window[i];
            }
            self.input_buffer[len..self.fft_size].fill(0.0);

            // 2. Execute Real FFT
            let _ = self.fft.process_with_scratch(
                &mut self.input_buffer,
                &mut self.output_buffer,
                &mut self.scratch,
            );

            // 3. Compute magnitudes and normalize
            let norm_factor = 2.0 / self.fft_size as f32;
            let mut raw_bins = Vec::with_capacity(self.output_buffer.len());

            for c in &self.output_buffer {
                let mag = (c.re * c.re + c.im * c.im).sqrt() * norm_factor;
                raw_bins.push(mag);
            }

            // 4. Group into musical bands
            // Band ranges:
            // Sub-Bass: 20 Hz - 60 Hz
            // Bass: 60 Hz - 250 Hz
            // Low-Mid: 250 Hz - 500 Hz
            // Mid: 500 Hz - 2000 Hz
            // High-Mid: 2000 Hz - 6000 Hz
            // Treble: 6000 Hz - 20000 Hz
            let freq_step = self.sample_rate / self.fft_size as f32;
            let mut band_sums = [0.0f32; NUM_BANDS];
            let mut band_counts = [0usize; NUM_BANDS];

            for (idx, &mag) in raw_bins.iter().enumerate() {
                let freq = idx as f32 * freq_step;
                let band_idx = if freq < 20.0 {
                    continue;
                } else if freq < 60.0 {
                    0
                } else if freq < 250.0 {
                    1
                } else if freq < 500.0 {
                    2
                } else if freq < 2000.0 {
                    3
                } else if freq < 6000.0 {
                    4
                } else if freq <= 20000.0 {
                    5
                } else {
                    continue;
                };

                band_sums[band_idx] += mag;
                band_counts[band_idx] += 1;
            }

            let mut instant_bands = [0.0f32; NUM_BANDS];
            for i in 0..NUM_BANDS {
                if band_counts[i] > 0 {
                    instant_bands[i] = band_sums[i] / band_counts[i] as f32;
                }
            }

            // 5. Asymmetric envelope follower: instant rise on peaks, smooth exponential decay.
            const SMOOTHING: f32 = 0.65;
            for (smoothed, &instant) in self.smoothed_bands.iter_mut().zip(&instant_bands) {
                if instant > *smoothed {
                    *smoothed = instant;
                } else {
                    *smoothed = *smoothed * SMOOTHING + instant * (1.0 - SMOOTHING);
                }
            }

            SpectrumData {
                raw_bins,
                bands: self.smoothed_bands,
            }
        }

        #[cfg(not(feature = "fft"))]
        {
            SpectrumData {
                raw_bins: Vec::new(),
                bands: [0.0; NUM_BANDS],
            }
        }
    }
}
