//! Goom 2k4 audio dynamics & adaptive beat-detection state machine (`sound_tester.c`).
//!
//! # DSP & Beat Detection Pipeline
//! Rather than relying on frequency-domain onset detection, Goom 2k4 tracks three coupled
//! time-domain envelope variables per 512-sample frame:
//! 1. **Normalized Volume (`volume`)**: Peak amplitude divided by `all_times_max` (a running
//!    maximum that never decays in [`GoomSoundState::evaluate_c_pcm`] or slowly decays at
//!    `0.9999/frame` in [`GoomSoundState::evaluate_samples`]).
//! 2. **Acceleration (`accelvar`)**: `volume` attenuated by a piecewise-linear function of
//!    current `speedvar` (high momentum dampens sudden acceleration), then smoothed by
//!    `ACCEL_MULT = 0.95`.
//! 3. **Momentum / Speed (`speedvar`)**: Low-pass filtered derivative of acceleration
//!    `difaccel = |accelvar - prev_accelvar|`, blended with `3/4` of the previous speed and
//!    decayed by `SPEED_MULT = 0.99`.
//!
//! A regular **Goom** (beat) triggers whenever `accelvar > goom_limit`. A **Big Goom** (major
//! drop) triggers when `speedvar > biggoom_speed_limit`, `accelvar > big_goom_limit`, and at least
//! `BIG_GOOM_DURATION` (100) frames have elapsed since the last Big Goom.
//!
//! Every 64 frames, `goom_limit` adapts automatically to the track's beat density (`total_gooms`)
//! so quiet passages lower the threshold and dense passages raise it.

/// Number of audio samples per channel expected in each analysis frame.
pub const AUDIO_SAMPLE_LEN: usize = 512;
/// Number of audio channels in Goom's native dual-channel PCM format (Left, Right).
pub const NUM_AUDIO_CHANNELS: usize = 2;

/// Minimum cooldown (in frames) between consecutive "Big Goom" major beat events.
const BIG_GOOM_DURATION: u32 = 100;
/// Per-frame damping factor applied to `accelvar` (`0.95`).
const ACCEL_MULT: f32 = 0.95;
/// Per-frame damping factor applied to `speedvar` (`0.99`).
const SPEED_MULT: f32 = 0.99;

/// Real-time audio metrics generated for a single analyzed frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoundMetrics {
    /// Normalized volume in range `[0.0, 1.0]`.
    pub volume: f32,
    /// RMS volume in range `[0.0, 1.0]` (`0.0` when computed via `evaluate_c_pcm`).
    pub rms: f32,
    /// Acceleration of sound in range `[0.0, 1.0]`.
    pub accel: f32,
    /// Momentum/speed of sound in range `[0.0, 1.0]`.
    pub speed: f32,
    /// Whether a regular beat ("Goom") was detected on this frame.
    pub is_goom: bool,
    /// Whether a major beat ("Big Goom") was detected on this frame.
    pub is_big_goom: bool,
    /// Intensity/power of the current Goom event `[0.0, 1.0]` (`accelvar - goom_limit`).
    pub goom_power: f32,
    /// Frames elapsed since last regular beat (`0` on the frame a Goom triggers).
    pub time_since_last_goom: u32,
    /// Frames elapsed since last major beat (`0` on the frame a Big Goom triggers).
    pub time_since_last_big_goom: u32,
    /// Current adaptive detection threshold.
    pub goom_limit: f32,
}

/// Sound state machine faithfully porting and modernizing Goom 2k4's `sound_tester.c`.
///
/// Tracks volume, momentum (`speedvar`), acceleration (`accelvar`), and adaptive beat thresholds
/// (`goom_limit`, `big_goom_limit`) updated every 64 frames.
#[derive(Debug, Clone)]
pub struct GoomSoundState {
    /// Current normalized peak volume in `[0.0, 1.0]`.
    pub volume: f32,
    /// Current sound acceleration envelope (`0.0..=1.0`).
    pub accelvar: f32,
    /// Current sound momentum/speed envelope (`0.0..=1.0`).
    pub speedvar: f32,
    /// Adaptive threshold above which `accelvar` triggers a regular Goom beat.
    pub goom_limit: f32,
    /// Adaptive threshold (`goom_limit * (1.0 + biggoom_factor)`) required for a Big Goom.
    pub big_goom_limit: f32,
    /// Excess acceleration `accelvar - goom_limit` on the most recent Goom beat.
    pub goom_power: f32,

    /// Frame counter since the last regular Goom beat.
    pub time_since_last_goom: u32,
    /// Frame counter since the last Big Goom beat.
    pub time_since_last_big_goom: u32,
    /// Total number of frames evaluated; triggers adaptive threshold adjustment every 64 frames.
    pub cycle: u64,

    /// Running maximum sample amplitude observed so far (initialized to `1.0`).
    pub all_times_max: f32,
    /// Peak `accelvar` observed within the current 64-frame adaptive window.
    pub prov_max: f32,
    /// Number of regular Goom beats detected within the current 64-frame adaptive window.
    pub total_gooms: u32,

    /// Minimum `speedvar` required to trigger a Big Goom (default `0.10`).
    pub biggoom_speed_limit: f32,
    /// Fractional margin above `goom_limit` for `big_goom_limit` (default `0.02`).
    pub biggoom_factor: f32,
}

impl Default for GoomSoundState {
    /// Creates a [`GoomSoundState`] initialized with Goom 2k4 default parameters.
    fn default() -> Self {
        Self::new()
    }
}

impl GoomSoundState {
    /// Initialize with Goom 2k4 default parameters (`plugin_info.c:81`).
    pub fn new() -> Self {
        let goom_limit = 1.0;
        let biggoom_factor = 0.02; // 10 / 500.0
        Self {
            volume: 0.0,
            accelvar: 0.0,
            speedvar: 0.0,
            goom_limit,
            big_goom_limit: 0.0, // In C plugin_info.c, uninitialized (0.0) until cycle 64 update
            goom_power: 0.0,

            time_since_last_goom: 0,
            time_since_last_big_goom: 0,
            cycle: 0,

            all_times_max: 1.0, // Matches C plugin_info.c:81
            prov_max: 0.0,
            total_gooms: 0,

            biggoom_speed_limit: 0.10, // 10 / 100.0
            biggoom_factor,
        }
    }

    /// Reset internal counters and dynamic state back to [`GoomSoundState::new`].
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Evaluates raw 16-bit PCM stereo audio (`gint16 data[2][512]`) with exact
    /// bit-for-bit behavioral and mathematical parity to Goom 2k4 C `sound_tester.c:evaluate_sound`.
    ///
    /// # Notes on C Parity
    /// - Scans only even-indexed positive samples of channel 0 (`data[0][0], data[0][2], ...`)
    ///   to find `incvar`.
    /// - `all_times_max` is truncated to `i32` and monotonically non-decreasing.
    /// - `rms` is always `0.0`, and `goom_power` remains latched at the last beat's power
    ///   when `is_goom == false`.
    pub fn evaluate_c_pcm(&mut self, data: &[[i16; 512]; 2]) -> SoundMetrics {
        // 1. Find maximum positive sample across even indices of left channel.
        let mut incvar = 0i32;
        for i in (0..512).step_by(2) {
            let sample = data[0][i] as i32;
            if incvar < sample {
                incvar = sample;
            }
        }

        let mut all_times_max = (self.all_times_max as i32).max(1);
        if incvar > all_times_max {
            all_times_max = incvar;
            self.all_times_max = incvar as f32;
        }

        self.volume = incvar as f32 / all_times_max as f32;

        // 2. Acceleration: scale volume by piecewise-linear momentum damping, then * 0.95.
        let difaccel_prev = self.accelvar;
        self.accelvar = self.volume;

        if self.speedvar > 1.0 {
            self.speedvar = 1.0;
        }

        if self.speedvar < 0.1 {
            self.accelvar *= 1.0 - self.speedvar;
        } else if self.speedvar < 0.3 {
            self.accelvar *= 0.9 - (self.speedvar - 0.1) / 2.0;
        } else {
            self.accelvar *= 0.8 - (self.speedvar - 0.3) / 4.0;
        }

        self.accelvar *= ACCEL_MULT;
        if self.accelvar < 0.0 {
            self.accelvar = 0.0;
        }

        let mut difaccel = self.accelvar - difaccel_prev;
        if difaccel < 0.0 {
            difaccel = -difaccel;
        }

        // 3. Momentum/speed: smooth |delta accel| with previous speed and * 0.99.
        let prevspeed = self.speedvar;
        self.speedvar = (self.speedvar + difaccel * 0.5) / 2.0;
        self.speedvar *= SPEED_MULT;
        self.speedvar = (self.speedvar + 3.0 * prevspeed) / 4.0;
        if self.speedvar < 0.0 {
            self.speedvar = 0.0;
        }
        if self.speedvar > 1.0 {
            self.speedvar = 1.0;
        }

        self.time_since_last_goom = self.time_since_last_goom.saturating_add(1);
        self.time_since_last_big_goom = self.time_since_last_big_goom.saturating_add(1);
        self.cycle += 1;

        // 4. Beat detection (Big Goom & regular Goom).
        let mut is_big_goom = false;
        let mut is_goom = false;

        if (self.speedvar > self.biggoom_speed_limit)
            && (self.accelvar > self.big_goom_limit)
            && (self.time_since_last_big_goom > BIG_GOOM_DURATION)
        {
            self.time_since_last_big_goom = 0;
            is_big_goom = true;
        }

        if self.accelvar > self.goom_limit {
            self.total_gooms += 1;
            self.time_since_last_goom = 0;
            self.goom_power = self.accelvar - self.goom_limit;
            is_goom = true;
        }

        if self.accelvar > self.prov_max {
            self.prov_max = self.accelvar;
        }

        if self.goom_limit > 1.0 {
            self.goom_limit = 1.0;
        }

        // 5. Adaptive threshold update every 64 frames.
        if self.cycle % 64 == 0 {
            if self.speedvar < 0.01 {
                self.goom_limit *= 0.91;
            }
            if self.total_gooms > 4 {
                self.goom_limit += 0.02;
            }
            if self.total_gooms > 7 {
                self.goom_limit *= 1.03;
                self.goom_limit += 0.03;
            }
            if self.total_gooms > 16 {
                self.goom_limit *= 1.05;
                self.goom_limit += 0.04;
            }
            if self.total_gooms == 0 {
                self.goom_limit = self.prov_max - 0.02;
            }
            if self.total_gooms == 1 && self.goom_limit > 0.02 {
                self.goom_limit -= 0.01;
            }
            self.total_gooms = 0;
            self.big_goom_limit = self.goom_limit * (1.0 + self.biggoom_factor);
            self.prov_max = 0.0;
        }

        SoundMetrics {
            volume: self.volume,
            rms: 0.0,
            accel: self.accelvar,
            speed: self.speedvar,
            is_goom,
            is_big_goom,
            goom_power: self.goom_power,
            time_since_last_goom: self.time_since_last_goom,
            time_since_last_big_goom: self.time_since_last_big_goom,
            goom_limit: self.goom_limit,
        }
    }

    /// Evaluates incoming normalized audio samples (`[-1.0, 1.0]`).
    ///
    /// Modernized variant of [`GoomSoundState::evaluate_c_pcm`] that computes true RMS,
    /// guards against `NaN`/`Inf`, slowly decays `all_times_max` (`0.9999/frame`) across quiet
    /// songs, resets `goom_power` to `0.0` on non-beat frames, and clamps `goom_limit` to
    /// `[0.01, 1.0]`. Zero-allocation guarantee.
    pub fn evaluate_samples(&mut self, samples: &[f32]) -> SoundMetrics {
        if samples.is_empty() {
            return SoundMetrics {
                volume: 0.0,
                rms: 0.0,
                accel: 0.0,
                speed: 0.0,
                is_goom: false,
                is_big_goom: false,
                goom_power: 0.0,
                time_since_last_goom: self.time_since_last_goom,
                time_since_last_big_goom: self.time_since_last_big_goom,
                goom_limit: self.goom_limit,
            };
        }

        // 1. Calculate Peak and RMS volume
        let mut peak: f32 = 0.0;
        let mut sum_sq: f32 = 0.0;

        for &sample in samples {
            // Guard against NaN or Inf in corrupted audio streams
            if sample.is_finite() {
                let abs = sample.abs();
                if abs > peak {
                    peak = abs;
                }
                sum_sq += abs * abs;
            }
        }

        let rms = (sum_sq / samples.len() as f32).sqrt().clamp(0.0, 1.0);
        peak = peak.clamp(0.0, 1.0);

        // Update all-times max with subtle decay to adapt across song changes
        if peak > self.all_times_max {
            self.all_times_max = peak;
        } else {
            // Very slow decay (0.9999 per frame) so volume doesn't stay permanently stuck
            self.all_times_max = (self.all_times_max * 0.9999).max(0.01);
        }

        self.volume = (peak / self.all_times_max).clamp(0.0, 1.0);

        // 2. Acceleration calculation
        let difaccel_prev = self.accelvar;
        self.accelvar = self.volume;

        // Speed of sound transformations
        if self.speedvar > 1.0 {
            self.speedvar = 1.0;
        }

        if self.speedvar < 0.1 {
            self.accelvar *= 1.0 - self.speedvar;
        } else if self.speedvar < 0.3 {
            self.accelvar *= 0.9 - (self.speedvar - 0.1) / 2.0;
        } else {
            self.accelvar *= 0.8 - (self.speedvar - 0.3) / 4.0;
        }

        // Acceleration smoothing
        self.accelvar *= ACCEL_MULT;
        if self.accelvar < 0.0 {
            self.accelvar = 0.0;
        }

        let difaccel = (self.accelvar - difaccel_prev).abs();

        // 3. Speed update
        let prevspeed = self.speedvar;
        self.speedvar = (self.speedvar + difaccel * 0.5) / 2.0;
        self.speedvar *= SPEED_MULT;
        self.speedvar = (self.speedvar + 3.0 * prevspeed) / 4.0;
        self.speedvar = self.speedvar.clamp(0.0, 1.0);

        // 4. Timers and cycle count
        self.time_since_last_goom = self.time_since_last_goom.saturating_add(1);
        self.time_since_last_big_goom = self.time_since_last_big_goom.saturating_add(1);
        self.cycle += 1;

        // 5. Detection of Gooms (Beats)
        let mut is_big_goom = false;
        let mut is_goom = false;

        if self.speedvar > self.biggoom_speed_limit
            && self.accelvar > self.big_goom_limit
            && self.time_since_last_big_goom > BIG_GOOM_DURATION
        {
            self.time_since_last_big_goom = 0;
            is_big_goom = true;
        }

        if self.accelvar > self.goom_limit {
            self.total_gooms += 1;
            self.time_since_last_goom = 0;
            self.goom_power = (self.accelvar - self.goom_limit).clamp(0.0, 1.0);
            is_goom = true;
        } else {
            self.goom_power = 0.0;
        }

        if self.accelvar > self.prov_max {
            self.prov_max = self.accelvar;
        }

        if self.goom_limit > 1.0 {
            self.goom_limit = 1.0;
        }

        // 6. Adaptive sensitivity adjustment every 64 cycles (Goom 2k4 logic)
        if self.cycle.is_multiple_of(64) {
            if self.speedvar < 0.01 {
                self.goom_limit *= 0.91;
            }
            if self.total_gooms > 4 {
                self.goom_limit += 0.02;
            }
            if self.total_gooms > 7 {
                self.goom_limit *= 1.03;
                self.goom_limit += 0.03;
            }
            if self.total_gooms > 16 {
                self.goom_limit *= 1.05;
                self.goom_limit += 0.04;
            }
            if self.total_gooms == 0 {
                self.goom_limit = self.prov_max - 0.02;
            }
            if self.total_gooms == 1 && self.goom_limit > 0.02 {
                self.goom_limit -= 0.01;
            }

            self.goom_limit = self.goom_limit.clamp(0.01, 1.0);
            self.total_gooms = 0;
            self.big_goom_limit = self.goom_limit * (1.0 + self.biggoom_factor);
            self.prov_max = 0.0;
        }

        SoundMetrics {
            volume: self.volume,
            rms,
            accel: self.accelvar,
            speed: self.speedvar,
            is_goom,
            is_big_goom,
            goom_power: self.goom_power,
            time_since_last_goom: self.time_since_last_goom,
            time_since_last_big_goom: self.time_since_last_big_goom,
            goom_limit: self.goom_limit,
        }
    }
}
