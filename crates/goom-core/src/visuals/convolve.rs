//! Rotozoom convolution and bright-flash lighting post-processing effect.
//!
//! This module is an authentic port of Goom 2k4's `convolve_fx.c`. Rather than
//! performing a classical spatial kernel convolution, it overlays a rotating,
//! pulsing 128x128 tiled intensity motif (`conv_motif`) onto the framebuffer and
//! scales each pixel's RGB channels by a beat-reactive brightness factor:
//!
//! - **Flash envelope**: `factor_p` spikes on strong beats (`last_goom > 0.8`) and
//!   decays exponentially (`* 0.955` per frame), driving an overall brightness
//!   multiplier `ff = (factor_p * factor_adj + light) / 100.0`.
//! - **Rotozoom texture mapping**: A 512-entry lookup table (`h_cos`, `h_sin`)
//!   stores 16.16 fixed-point stepping vectors whose scale oscillates smoothly with
//!   angle `theta`. Each pixel `(x, y)` walks the 128x128 motif in fixed-point
//!   texture space `(xtex, ytex)` wrapped with `& 0x7f`.
//! - **Motif modulation**: The sampled 4-bit motif value (`0..=15`) indexes a
//!   16-entry `ifftab` brightness table modulated by `visibility` and
//!   `inverse_motif`, producing either bright-cutout or dark-stencil patterns.

use crate::types::{Pixel, GoomRandom};
use crate::visuals::motifs::{CONV_MOTIF1, CONV_MOTIF2};
use std::f64::consts::PI;

/// Number of discrete angular steps in the rotozoom trigonometric lookup tables (`2π / 512`).
const NB_THETA: usize = 512;
/// Width and height (in texels) of the square, power-of-two tiling convolution motif (`128 = 2^7`).
const CONV_MOTIF_W: usize = 128;

/// Authentic port of Goom 2k4's `convolve_fx.c` (Bright Flash Lighting & Rotozoom Convolution).
///
/// Maintains the flash intensity envelope, rotating motif phase, precomputed
/// 16.16 fixed-point rotozoom step tables, and the currently active 128x128 motif.
pub struct ConvolveFx {
    /// Beat-reactive flash envelope accumulator; spikes when `last_goom > 0.8` and decays by `0.955` per frame.
    pub factor_p: f32,
    /// Scaling weight applied to `factor_p` when computing the normalized brightness `ff`.
    pub factor_adj: f32,
    /// Baseline brightness percentage (typically `100.0`, corresponding to `ff = 1.0` when `factor_p == 0.0`).
    pub light: f32,

    /// Current integer index into `h_cos` and `h_sin` (`0..NB_THETA`).
    pub theta: usize,
    /// Continuous floating-point angle accumulator updated by audio energy and `last_goom`.
    pub ftheta: f32,
    /// Precomputed 16.16 fixed-point vertical/cross-axis rotozoom step table for each angle index.
    pub h_sin: [i32; NB_THETA],
    /// Precomputed 16.16 fixed-point horizontal/main-axis rotozoom step table for each angle index.
    pub h_cos: [i32; NB_THETA],
    /// Framebuffer height for which `h_sin` and `h_cos` were last computed (used to avoid redundant recomputation).
    pub h_height: usize,
    /// Current motif contrast/visibility weight (`>= 0.0`), oscillating slowly over `cycle` and boosted by `speedvar`.
    pub visibility: f64,
    /// Active 128x128 motif grid storing 4-bit intensity indices (`0..=15`), stored rotated 180° from the source table.
    pub conv_motif: [[u8; CONV_MOTIF_W]; CONV_MOTIF_W],
    /// When non-zero (`1`), motif values brighten the image (`* (1 + ...)`); when `0`, they darken it (`/ (1 + ...)`).
    pub inverse_motif: i32,
}

impl ConvolveFx {
    /// Creates a new [`ConvolveFx`] instance precomputed for `height` and initialized with [`CONV_MOTIF2`].
    pub fn new(height: usize) -> Self {
        let mut fx = Self {
            factor_p: 0.5,
            factor_adj: 70.0,
            light: 100.0,
            theta: 0,
            ftheta: 0.0,
            h_sin: [0; NB_THETA],
            h_cos: [0; NB_THETA],
            h_height: 0,
            visibility: 1.0,
            conv_motif: [[0; CONV_MOTIF_W]; CONV_MOTIF_W],
            inverse_motif: 0,
        };
        fx.compute_tables(height);
        fx.set_motif(&CONV_MOTIF2);
        fx
    }

    /// Loads a 128x128 motif into `self.conv_motif`, flipping both axes (180° rotation)
    /// to match the texture-coordinate walking direction in `create_output_with_brightness`.
    pub fn set_motif(&mut self, motif: &[[u8; CONV_MOTIF_W]; CONV_MOTIF_W]) {
        for i in 0..CONV_MOTIF_W {
            for j in 0..CONV_MOTIF_W {
                self.conv_motif[i][j] = motif[CONV_MOTIF_W - i - 1][CONV_MOTIF_W - j - 1];
            }
        }
    }

    /// Precomputes the 512-entry 16.16 fixed-point rotozoom step tables (`h_cos`, `h_sin`)
    /// scaled to the target framebuffer `height`.
    ///
    /// Skips work if `self.h_height == height`. The radial scale `h` is normalized
    /// against a reference height of `300` (`screen_coef = 2.0 * 300.0 / height`)
    /// and modulated by a harmonic wobble so the motif breathes as it rotates.
    pub fn compute_tables(&mut self, height: usize) {
        if self.h_height == height {
            return;
        }
        self.h_height = height;
        // Normalize motif texel step size relative to a 300px reference vertical resolution.
        let screen_coef = 2.0 * 300.0 / height as f64;

        for i in 0..NB_THETA {
            let radian = 2.0 * (i as f64) * PI / (NB_THETA as f64);
            // Breathing radial scale factor `h` with harmonic modulation around 0.2.
            let h = (0.2 + (radian.cos() / 15.0) * (radian * 2.0 + 12.123).sin()) * screen_coef;
            // Store 16.16 fixed-point step deltas (65536 = 1.0 texel).
            // Note: `cos^2` and `sin(theta + 1.57)*sin(theta)` produce a warped/sheared
            // rotozoom basis rather than a rigid orthonormal rotation.
            self.h_cos[i] = (65536.0 * (-h * radian.cos() * radian.cos())) as i32;
            self.h_sin[i] = (65536.0 * (h * (radian + 1.57).sin() * radian.sin())) as i32;
        }
    }

    /// Updates flash/rotation/visibility state for the current frame and renders the
    /// brightness-modulated rotozoom pass from `src` into `dest`.
    ///
    /// When the overall brightness multiplier `ff` is within `(0.98, 1.02)`, this
    /// takes a fast pass-through path (`dest.copy_from_slice(src)`).
    pub fn apply(
        &mut self,
        src: &[Pixel],
        dest: &mut [Pixel],
        width: usize,
        height: usize,
        cycle: u64,
        last_goom: f32,
        goom_power: f32,
        speedvar: f32,
        grandom: &mut GoomRandom,
    ) {
        // Compute normalized brightness factor `ff` (1.0 = neutral) and 8-bit fixed-point `iff` (256 = 1.0).
        let ff = (self.factor_p * self.factor_adj + self.light) / 100.0;
        let iff = (ff * 256.0) as i32;

        let fcycle = cycle as f64;
        let increase_rate = 1.5f32;
        let decay_rate = 0.955f32;

        // Trigger a flash spike on strong Goom beat events, then apply exponential decay.
        if (last_goom as f64) > 0.8 {
            self.factor_p += goom_power * increase_rate;
        }
        self.factor_p *= decay_rate;

        // Advance continuous rotation phase based on beat transient + sustained power.
        let mut rotate_param = last_goom as f64;
        if rotate_param < 0.0 {
            rotate_param = 0.0;
        }
        rotate_param += goom_power as f64;
        let rotate_coef = 4.0 + goom_power as f64 * 6.0;

        self.ftheta = (self.ftheta as f64 + rotate_coef * (rotate_param * 6.3).sin()) as f32;
        self.theta = (self.ftheta as i32).rem_euclid(NB_THETA as i32) as usize;

        // Slowly oscillate motif contrast (`visibility`), clamped to >= 0.0.
        self.visibility = ((fcycle * 0.001 + 1.5).cos() * (fcycle * 0.008).sin()
            + (fcycle * 0.011 + 5.0).cos() - 0.8 + speedvar as f64) * 1.5;
        if self.visibility < 0.0 {
            self.visibility = 0.0;
        }

        // Only swap motifs while visibility is near zero so transitions are invisible.
        if self.visibility < 0.01 {
            match grandom.irand(300) {
                1 => {
                    self.set_motif(&CONV_MOTIF1);
                    self.inverse_motif = 1;
                }
                2 => {
                    self.set_motif(&CONV_MOTIF2);
                    self.inverse_motif = 0;
                }
                _ => {}
            }
        }

        // Fast pass-through when brightness is effectively unity.
        if ff > 0.98 && ff < 1.02 {
            dest.copy_from_slice(src);
        } else {
            self.create_output_with_brightness(src, dest, width, height, iff);
        }
    }

    /// Walks the framebuffer in scanline order, sampling `self.conv_motif` via
    /// 16.16 fixed-point rotozoom coordinates and scaling each `src` pixel's RGB
    /// channels by the corresponding `ifftab` brightness entry.
    fn create_output_with_brightness(
        &mut self,
        src: &[Pixel],
        dest: &mut [Pixel],
        width: usize,
        height: usize,
        iff: i32,
    ) {
        self.compute_tables(height);

        let c = self.h_cos[self.theta];
        let s = self.h_sin[self.theta];

        // Start texture coordinates centered at the middle of the screen (`width/2`, `height/2`).
        let xi = -(width as i32 / 2) * c;
        let yi = (width as i32 / 2) * s;

        let xj = -(height as i32 / 2) * s;
        let yj = -(height as i32 / 2) * c;

        let mut xprime = xj;
        let mut yprime = yj;

        // Precompute the 16-entry brightness multiplier table (in 1/256 fixed point)
        // for motif intensity values 0..=15. Note that value 15 maps to `iff` (neutral),
        // while lower values are boosted (`inverse_motif != 0`) or attenuated (`inverse_motif == 0`).
        let mut ifftab = [0i32; 16];
        if self.inverse_motif != 0 {
            for i in 0..16 {
                ifftab[i] = (iff as f64 * (1.0 + self.visibility * (15.0 - i as f64) / 15.0)) as i32;
            }
        } else {
            for i in 0..16 {
                ifftab[i] = (iff as f64 / (1.0 + self.visibility * (15.0 - i as f64) / 15.0)) as i32;
            }
        }

        let mut i = 0usize;
        for _ in 0..height {
            // Offset by half a motif (64.0 texels in 16.16 fixed point) so the motif center
            // aligns with the screen center.
            let mut xtex = xprime + xi + (128 * 0x10000 / 2);
            xprime += s;

            let mut ytex = yprime + yi + (128 * 0x10000 / 2);
            yprime += c;

            for _ in 0..width {
                xtex += c;
                ytex -= s;

                // Extract integer texel coordinates and wrap modulo 128 (`0x7f`).
                let row = ((ytex >> 16) & 0x7f) as usize;
                let col = ((xtex >> 16) & 0x7f) as usize;
                let motif_val = self.conv_motif[row][col] as usize;
                let iff2 = ifftab[motif_val & 0xf].max(0) as u32;

                // Scale R, G, B by `iff2 / 256` with saturation at 255; preserve alpha.
                let p = src[i];
                let r = (((p.r() as u32 * iff2) >> 8).min(255)) as u8;
                let g = (((p.g() as u32 * iff2) >> 8).min(255)) as u8;
                let b = (((p.b() as u32 * iff2) >> 8).min(255)) as u8;
                dest[i] = Pixel::from_rgba(r, g, b, p.a());
                i += 1;
            }
        }
    }
}
