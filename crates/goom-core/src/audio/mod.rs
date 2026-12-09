//! Audio ingestion, normalization, beat detection, and spectrum analysis.
//!
//! [`AudioProcessor`] acts as the unified entry point for all supported host audio formats
//! (interleaved mono/stereo `f32`, interleaved mono/stereo `i16`, and Goom 2k4's native
//! dual-channel `[[i16; 512]; 2]`). It maintains pre-allocated `512`-sample buffers for both
//! `f32` (used by [`SpectrumAnalyzer`]) and `i16` (used by [`GoomSoundState`] and the
//! C-parity oscilloscope/tentacle renderers), avoiding per-frame heap allocations.

/// Goom 2k4 beat, momentum, and volume state machine (`sound_tester.c`).
pub mod sound_state;
/// Hann-windowed real-to-complex FFT spectrum analyzer and 6-band musical grouping.
pub mod spectrum;

pub use sound_state::{GoomSoundState, SoundMetrics, AUDIO_SAMPLE_LEN, NUM_AUDIO_CHANNELS};
pub use spectrum::{SpectrumAnalyzer, SpectrumData, NUM_BANDS};

/// Universal audio input processor to handle diverse platform audio inputs
/// (Mono/Stereo, `i16`/`f32`) with zero allocation in the internal sample buffers.
pub struct AudioProcessor {
    /// Beat/momentum/volume state machine updated each frame.
    pub sound_state: GoomSoundState,
    /// Real-time FFT spectrum analyzer operating on the mono mix.
    pub spectrum: SpectrumAnalyzer,
    /// Normalized left-channel samples in `[-1.0, 1.0]` (zero-padded if input < 512).
    left: [f32; AUDIO_SAMPLE_LEN],
    /// Normalized right-channel samples in `[-1.0, 1.0]` (mirrors `left` for mono input).
    right: [f32; AUDIO_SAMPLE_LEN],
    /// Averaged mono mix `(left + right) * 0.5` fed into [`SpectrumAnalyzer`].
    mono_mix: [f32; AUDIO_SAMPLE_LEN],
    /// 16-bit integer PCM left-channel buffer matching C `gint16 data[0][512]`.
    pcm_left: [i16; AUDIO_SAMPLE_LEN],
    /// 16-bit integer PCM right-channel buffer matching C `gint16 data[1][512]`.
    pcm_right: [i16; AUDIO_SAMPLE_LEN],
}

impl Default for AudioProcessor {
    /// Creates an [`AudioProcessor`] configured for a standard `44100.0` Hz sample rate.
    fn default() -> Self {
        Self::new(44100.0)
    }
}

impl AudioProcessor {
    /// Create a new [`AudioProcessor`] for the given audio `sample_rate` (in Hz).
    pub fn new(sample_rate: f32) -> Self {
        Self {
            sound_state: GoomSoundState::new(),
            spectrum: SpectrumAnalyzer::new(AUDIO_SAMPLE_LEN, sample_rate),
            left: [0.0; AUDIO_SAMPLE_LEN],
            right: [0.0; AUDIO_SAMPLE_LEN],
            mono_mix: [0.0; AUDIO_SAMPLE_LEN],
            pcm_left: [0; AUDIO_SAMPLE_LEN],
            pcm_right: [0; AUDIO_SAMPLE_LEN],
        }
    }

    /// Process interleaved stereo or mono `f32` samples (expected range `[-1.0, 1.0]`).
    ///
    /// - If `channels == 1`, duplicates each clamped sample to both `left` and `right`.
    /// - Otherwise, de-interleaves `[L0, R0, L1, R1, ...]` pairs and computes `(L + R) * 0.5`
    ///   for `mono_mix`.
    /// - Converts normalized floats to `i16` via `s * 32767.0` so [`GoomSoundState::evaluate_c_pcm`]
    ///   and the oscilloscope/tentacle renderers receive C-compatible 16-bit PCM.
    /// - Zero-pads any remaining slots up to [`AUDIO_SAMPLE_LEN`] (512).
    pub fn process_f32(
        &mut self,
        samples: &[f32],
        channels: usize,
    ) -> (SoundMetrics, SpectrumData) {
        if channels == 0 {
            self.left.fill(0.0);
            self.right.fill(0.0);
            self.mono_mix.fill(0.0);
            self.pcm_left.fill(0);
            self.pcm_right.fill(0);
        } else if channels == 1 {
            let count = samples.len().min(AUDIO_SAMPLE_LEN);
            for (i, &sample) in samples.iter().take(count).enumerate() {
                let s = sample.clamp(-1.0, 1.0);
                self.left[i] = s;
                self.right[i] = s;
                self.mono_mix[i] = s;
                let isample = (s * 32767.0).clamp(-32768.0, 32767.0) as i16;
                self.pcm_left[i] = isample;
                self.pcm_right[i] = isample;
            }
            self.left[count..AUDIO_SAMPLE_LEN].fill(0.0);
            self.right[count..AUDIO_SAMPLE_LEN].fill(0.0);
            self.mono_mix[count..AUDIO_SAMPLE_LEN].fill(0.0);
            self.pcm_left[count..AUDIO_SAMPLE_LEN].fill(0);
            self.pcm_right[count..AUDIO_SAMPLE_LEN].fill(0);
        } else {
            // Interleaved multi-channel (>= 2): take first two channels (L, R).
            let frame_count = (samples.len() / channels).min(AUDIO_SAMPLE_LEN);
            for i in 0..frame_count {
                let l = samples[i * channels].clamp(-1.0, 1.0);
                let r = samples[i * channels + 1].clamp(-1.0, 1.0);
                self.left[i] = l;
                self.right[i] = r;
                self.mono_mix[i] = (l + r) * 0.5;
                self.pcm_left[i] = (l * 32768.0).clamp(-32768.0, 32767.0) as i16;
                self.pcm_right[i] = (r * 32768.0).clamp(-32768.0, 32767.0) as i16;
            }
            self.left[frame_count..AUDIO_SAMPLE_LEN].fill(0.0);
            self.right[frame_count..AUDIO_SAMPLE_LEN].fill(0.0);
            self.mono_mix[frame_count..AUDIO_SAMPLE_LEN].fill(0.0);
            self.pcm_left[frame_count..AUDIO_SAMPLE_LEN].fill(0);
            self.pcm_right[frame_count..AUDIO_SAMPLE_LEN].fill(0);
        }

        let pcm_data = [self.pcm_left, self.pcm_right];
        let metrics = self.sound_state.evaluate_c_pcm(&pcm_data);
        let spec = self.spectrum.compute(&self.mono_mix);
        (metrics, spec)
    }

    /// Process 16-bit signed PCM integer samples (standard Kodi/CD audio format).
    ///
    /// Stores the raw `i16` values directly in `pcm_left`/`pcm_right` and scales to `f32`
    /// by `1.0 / 32768.0` for `left`, `right`, and `mono_mix`.
    pub fn process_i16(
        &mut self,
        samples: &[i16],
        channels: usize,
    ) -> (SoundMetrics, SpectrumData) {
        /// Reciprocal of `32768.0` to normalize signed 16-bit PCM samples into `[-1.0, 1.0)`.
        const SCALE: f32 = 1.0 / 32768.0;
        if channels == 0 {
            self.pcm_left.fill(0);
            self.pcm_right.fill(0);
            self.left.fill(0.0);
            self.right.fill(0.0);
            self.mono_mix.fill(0.0);
        } else if channels == 1 {
            let count = samples.len().min(AUDIO_SAMPLE_LEN);
            for (i, &sample) in samples.iter().take(count).enumerate() {
                self.pcm_left[i] = sample;
                self.pcm_right[i] = sample;
                let s = sample as f32 * SCALE;
                self.left[i] = s;
                self.right[i] = s;
                self.mono_mix[i] = s;
            }
            self.pcm_left[count..AUDIO_SAMPLE_LEN].fill(0);
            self.pcm_right[count..AUDIO_SAMPLE_LEN].fill(0);
            self.left[count..AUDIO_SAMPLE_LEN].fill(0.0);
            self.right[count..AUDIO_SAMPLE_LEN].fill(0.0);
            self.mono_mix[count..AUDIO_SAMPLE_LEN].fill(0.0);
        } else {
            let frame_count = (samples.len() / channels).min(AUDIO_SAMPLE_LEN);
            for i in 0..frame_count {
                let s0 = samples[i * channels];
                let s1 = samples[i * channels + 1];
                self.pcm_left[i] = s0;
                self.pcm_right[i] = s1;
                let l = s0 as f32 * SCALE;
                let r = s1 as f32 * SCALE;
                self.left[i] = l;
                self.right[i] = r;
                self.mono_mix[i] = (l + r) * 0.5;
            }
            self.pcm_left[frame_count..AUDIO_SAMPLE_LEN].fill(0);
            self.pcm_right[frame_count..AUDIO_SAMPLE_LEN].fill(0);
            self.left[frame_count..AUDIO_SAMPLE_LEN].fill(0.0);
            self.right[frame_count..AUDIO_SAMPLE_LEN].fill(0.0);
            self.mono_mix[frame_count..AUDIO_SAMPLE_LEN].fill(0.0);
        }

        let pcm_data = [self.pcm_left, self.pcm_right];
        let metrics = self.sound_state.evaluate_c_pcm(&pcm_data);
        let spec = self.spectrum.compute(&self.mono_mix);
        (metrics, spec)
    }

    /// Process dual-channel 16-bit PCM arrays directly matching C `gint16 data[2][512]`.
    pub fn process_c_pcm(
        &mut self,
        data: &[[i16; AUDIO_SAMPLE_LEN]; 2],
    ) -> (SoundMetrics, SpectrumData) {
        /// Reciprocal of `32768.0` to normalize signed 16-bit PCM samples into `[-1.0, 1.0)`.
        const SCALE: f32 = 1.0 / 32768.0;
        self.pcm_left.copy_from_slice(&data[0]);
        self.pcm_right.copy_from_slice(&data[1]);
        for i in 0..AUDIO_SAMPLE_LEN {
            let l = data[0][i] as f32 * SCALE;
            let r = data[1][i] as f32 * SCALE;
            self.left[i] = l;
            self.right[i] = r;
            self.mono_mix[i] = (l + r) * 0.5;
        }

        let metrics = self.sound_state.evaluate_c_pcm(data);
        let spec = self.spectrum.compute(&self.mono_mix);
        (metrics, spec)
    }

    /// Return the normalized left-channel `f32` buffer (`[-1.0, 1.0]`).
    #[inline(always)]
    pub fn left_samples(&self) -> &[f32; AUDIO_SAMPLE_LEN] {
        &self.left
    }

    /// Return the normalized right-channel `f32` buffer (`[-1.0, 1.0]`).
    #[inline(always)]
    pub fn right_samples(&self) -> &[f32; AUDIO_SAMPLE_LEN] {
        &self.right
    }

    /// Return the averaged mono `f32` buffer (`[-1.0, 1.0]`).
    #[inline(always)]
    pub fn mono_samples(&self) -> &[f32; AUDIO_SAMPLE_LEN] {
        &self.mono_mix
    }

    /// Return the 16-bit PCM left-channel buffer (`gint16 data[0][512]`).
    #[inline(always)]
    pub fn pcm_left(&self) -> &[i16; AUDIO_SAMPLE_LEN] {
        &self.pcm_left
    }

    /// Return the 16-bit PCM right-channel buffer (`gint16 data[1][512]`).
    #[inline(always)]
    pub fn pcm_right(&self) -> &[i16; AUDIO_SAMPLE_LEN] {
        &self.pcm_right
    }
}
