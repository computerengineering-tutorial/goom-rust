//! Sinusoidal water ripple displacement post-processing filter.
//!
//! Modernized port of `sinFilter` from Goom's `filters.c`. Copies the current
//! framebuffer into an internal scratch buffer and resamples pixels with
//! audio-reactive horizontal sine and vertical cosine offsets.

use crate::audio::sound_state::SoundMetrics;
use crate::types::{FrameBuffer, Pixel};

/// Sinusoidal water ripple displacement filter (modernized port of `sinFilter` from `filters.c`).
/// Creates watery fluid distortion waves across the visualizer feedback buffer.
pub struct WaterDistortion {
    /// Pre-allocated snapshot buffer holding the unmodified source frame during
    /// out-of-place displacement sampling.
    scratch: Vec<Pixel>,
    /// Accumulated horizontal wave phase (radians), driving per-scanline `sin` X-shift.
    phase_x: f32,
    /// Accumulated vertical wave phase (radians), driving per-column `cos` Y-shift.
    phase_y: f32,
}

impl WaterDistortion {
    /// Create a new water distortion filter with a pre-allocated `width * height` scratch buffer.
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            scratch: vec![Pixel::BLACK; width * height],
            phase_x: 0.0,
            phase_y: 0.0,
        }
    }

    /// Resize the internal scratch buffer to match a new framebuffer resolution.
    pub fn resize(&mut self, width: usize, height: usize) {
        self.scratch.resize(width * height, Pixel::BLACK);
    }

    /// Apply sinusoidal fluid displacement to `fb` in-place via `self.scratch`.
    ///
    /// # Pipeline
    /// 1. Advance `phase_x` and `phase_y` proportional to `metrics.speed`.
    /// 2. Compute audio-reactive ripple amplitudes `amp_x` and `amp_y = 0.75 * amp_x`
    ///    from `metrics.volume` and `metrics.is_goom` (1.8x boost on beats).
    /// 3. Snapshot `fb` into `self.scratch` so reads are unaffected by writes.
    /// 4. For each pixel `(x, y)`, compute:
    ///    - `disp_x = sin(y * 0.05 + phase_x) * amp_x` (constant per row)
    ///    - `disp_y = cos(x * 0.04 + phase_y) * amp_y` (constant per column)
    ///    and copy the clamped nearest-neighbor pixel from `self.scratch`.
    pub fn apply(&mut self, fb: &mut FrameBuffer, metrics: &SoundMetrics) {
        let width = fb.width();
        let height = fb.height();
        if width == 0 || height == 0 {
            return;
        }
        if self.scratch.len() != width * height {
            self.resize(width, height);
        }

        // Advance wave phases; higher audio speed accelerates ripple propagation.
        self.phase_x = (self.phase_x + 0.06 + metrics.speed * 0.08) % std::f32::consts::TAU;
        self.phase_y = (self.phase_y + 0.04 + metrics.speed * 0.05) % std::f32::consts::TAU;

        // Ripple amplitude surges with volume and spikes 1.8x on detected beats (`is_goom`).
        let amp_base = 3.0 + metrics.volume * 4.0;
        let amp_x = if metrics.is_goom {
            amp_base * 1.8
        } else {
            amp_base
        };
        let amp_y = amp_x * 0.75;

        // 1. Copy source pixels to scratch so displacement reads never sample already-warped pixels.
        self.scratch.copy_from_slice(fb.as_slice());

        let dst_pixels = fb.as_mut_slice();
        let w_i32 = width as i32;
        let h_i32 = height as i32;

        // Spatial angular frequencies (radians per pixel) for vertical and horizontal waves.
        let freq_y = 0.05;
        let freq_x = 0.04;

        // Precompute column-invariant vertical displacement once per frame.
        let disp_y_lut: Vec<i32> = (0..width)
            .map(|x| ((x as f32 * freq_x + self.phase_y).cos() * amp_y) as i32)
            .collect();

        // 2. Scanline displacement mapping (nearest-neighbor backward lookup with edge clamping).
        for y in 0..height {
            let row_offset = y * width;
            // Horizontal displacement is uniform across the entire scanline `y`.
            let disp_x = ((y as f32 * freq_y + self.phase_x).sin() * amp_x) as i32;

            for x in 0..width {
                let src_x = (x as i32 + disp_x).clamp(0, w_i32 - 1) as usize;
                let src_y = (y as i32 + disp_y_lut[x]).clamp(0, h_i32 - 1) as usize;

                dst_pixels[row_offset + x] = self.scratch[src_y * width + src_x];
            }
        }
    }
}
