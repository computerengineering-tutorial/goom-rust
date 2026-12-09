use crate::audio::sound_state::SoundMetrics;
use crate::types::{FrameBuffer, Pixel};

/// Sinusoidal water ripple displacement filter (modernized port of `sinFilter` from `filters.c`).
/// Creates watery fluid distortion waves across the visualizer feedback buffer.
pub struct WaterDistortion {
    scratch: Vec<Pixel>,
    phase_x: f32,
    phase_y: f32,
}

impl WaterDistortion {
    /// Create new water distortion filter with pre-allocated scratch buffer.
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            scratch: vec![Pixel::BLACK; width * height],
            phase_x: 0.0,
            phase_y: 0.0,
        }
    }

    /// Resize internal scratch buffer.
    pub fn resize(&mut self, width: usize, height: usize) {
        self.scratch.resize(width * height, Pixel::BLACK);
    }

    /// Apply sinusoidal fluid displacement to framebuffer.
    pub fn apply(&mut self, fb: &mut FrameBuffer, metrics: &SoundMetrics) {
        let width = fb.width();
        let height = fb.height();
        if width == 0 || height == 0 {
            return;
        }

        // Advance wave phases
        self.phase_x += 0.06 + metrics.speed * 0.08;
        self.phase_y += 0.04 + metrics.speed * 0.05;

        // Ripple amplitude surges with bass and beat acceleration
        let amp_base = 3.0 + metrics.volume * 4.0;
        let amp_x = if metrics.is_goom {
            amp_base * 1.8
        } else {
            amp_base
        };
        let amp_y = amp_x * 0.75;

        // 1. Copy source pixels to scratch
        self.scratch.copy_from_slice(fb.as_slice());

        let dst_pixels = fb.as_mut_slice();
        let w_i32 = width as i32;
        let h_i32 = height as i32;

        let freq_y = 0.05;
        let freq_x = 0.04;

        // 2. Scanline displacement mapping
        for y in 0..height {
            let row_offset = y * width;
            let disp_x = (y as f32 * freq_y + self.phase_x).sin() * amp_x;

            for x in 0..width {
                let disp_y = (x as f32 * freq_x + self.phase_y).cos() * amp_y;

                let src_x = (x as i32 + disp_x as i32).clamp(0, w_i32 - 1) as usize;
                let src_y = (y as i32 + disp_y as i32).clamp(0, h_i32 - 1) as usize;

                dst_pixels[row_offset + x] = self.scratch[src_y * width + src_x];
            }
        }
    }
}
