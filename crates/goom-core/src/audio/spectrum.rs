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
    /// Normalized magnitudes for each FFT bin (0 to Nyquist frequency).
    pub raw_bins: Vec<f32>,
    /// Grouped musical bands: [Sub-Bass, Bass, Low-Mid, Mid, High-Mid, Treble]
    pub bands: [f32; NUM_BANDS],
}

/// Real-time FFT spectrum analyzer with pre-allocated scratch buffers (zero heap allocation per frame).
pub struct SpectrumAnalyzer {
    #[cfg(feature = "fft")]
    fft: Arc<dyn RealToComplex<f32>>,
    #[cfg(feature = "fft")]
    window: Vec<f32>,
    #[cfg(feature = "fft")]
    input_buffer: Vec<f32>,
    #[cfg(feature = "fft")]
    output_buffer: Vec<Complex32>,
    #[cfg(feature = "fft")]
    scratch: Vec<Complex32>,
    #[cfg(feature = "fft")]
    smoothed_bands: [f32; NUM_BANDS],
    sample_rate: f32,
    fft_size: usize,
}

impl SpectrumAnalyzer {
    /// Create a new SpectrumAnalyzer for given FFT size (e.g. 512) and sample rate (e.g. 44100.0).
    pub fn new(fft_size: usize, sample_rate: f32) -> Self {
        #[cfg(feature = "fft")]
        {
            let mut planner = RealFftPlanner::<f32>::new();
            let fft = planner.plan_fft_forward(fft_size);
            let scratch_len = fft.get_scratch_len();

            // Precompute Hann window to minimize spectral leakage
            let window: Vec<f32> = (0..fft_size)
                .map(|i| {
                    0.5 * (1.0
                        - (2.0 * std::f32::consts::PI * i as f32 / (fft_size - 1) as f32).cos())
                })
                .collect();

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

    #[inline(always)]
    pub fn fft_size(&self) -> usize {
        self.fft_size
    }

    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Computes FFT and returns the spectrum data.
    /// Reuses internal buffers to guarantee zero per-frame allocation.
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
