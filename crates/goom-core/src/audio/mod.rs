pub mod sound_state;
pub mod spectrum;

pub use sound_state::{GoomSoundState, SoundMetrics, AUDIO_SAMPLE_LEN, NUM_AUDIO_CHANNELS};
pub use spectrum::{SpectrumAnalyzer, SpectrumData, NUM_BANDS};

/// Universal audio input processor to handle diverse platform audio inputs
/// (Mono/Stereo, i16/f32) with zero allocation.
pub struct AudioProcessor {
    pub sound_state: GoomSoundState,
    pub spectrum: SpectrumAnalyzer,
    left: [f32; AUDIO_SAMPLE_LEN],
    right: [f32; AUDIO_SAMPLE_LEN],
    mono_mix: [f32; AUDIO_SAMPLE_LEN],
    pcm_left: [i16; AUDIO_SAMPLE_LEN],
    pcm_right: [i16; AUDIO_SAMPLE_LEN],
}

impl Default for AudioProcessor {
    fn default() -> Self {
        Self::new(44100.0)
    }
}

impl AudioProcessor {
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

    /// Process interleaved stereo or mono f32 samples (range [-1.0, 1.0]).
    pub fn process_f32(
        &mut self,
        samples: &[f32],
        channels: usize,
    ) -> (SoundMetrics, SpectrumData) {
        if channels == 1 {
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
            // Interleaved stereo: L, R, L, R...
            let frame_count = (samples.len() / 2).min(AUDIO_SAMPLE_LEN);
            for i in 0..frame_count {
                let l = samples[i * 2].clamp(-1.0, 1.0);
                let r = samples[i * 2 + 1].clamp(-1.0, 1.0);
                self.left[i] = l;
                self.right[i] = r;
                self.mono_mix[i] = (l + r) * 0.5;
                self.pcm_left[i] = (l * 32767.0).clamp(-32768.0, 32767.0) as i16;
                self.pcm_right[i] = (r * 32767.0).clamp(-32768.0, 32767.0) as i16;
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

    /// Process 16-bit PCM integer samples (standard Kodi/CD audio format).
    pub fn process_i16(
        &mut self,
        samples: &[i16],
        channels: usize,
    ) -> (SoundMetrics, SpectrumData) {
        const SCALE: f32 = 1.0 / 32768.0;
        if channels == 1 {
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
            let frame_count = (samples.len() / 2).min(AUDIO_SAMPLE_LEN);
            for i in 0..frame_count {
                let s0 = samples[i * 2];
                let s1 = samples[i * 2 + 1];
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

    #[inline(always)]
    pub fn left_samples(&self) -> &[f32; AUDIO_SAMPLE_LEN] {
        &self.left
    }

    #[inline(always)]
    pub fn right_samples(&self) -> &[f32; AUDIO_SAMPLE_LEN] {
        &self.right
    }

    #[inline(always)]
    pub fn mono_samples(&self) -> &[f32; AUDIO_SAMPLE_LEN] {
        &self.mono_mix
    }

    #[inline(always)]
    pub fn pcm_left(&self) -> &[i16; AUDIO_SAMPLE_LEN] {
        &self.pcm_left
    }

    #[inline(always)]
    pub fn pcm_right(&self) -> &[i16; AUDIO_SAMPLE_LEN] {
        &self.pcm_right
    }
}
