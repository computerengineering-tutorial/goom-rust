use crate::types::{Pixel, GoomRandom};
use crate::visuals::motifs::{CONV_MOTIF1, CONV_MOTIF2};
use std::f64::consts::PI;

const NB_THETA: usize = 512;
const CONV_MOTIF_W: usize = 128;

/// Authentic port of Goom 2k4's `convolve_fx.c` (Bright Flash Lighting & Rotozoom Convolution).
pub struct ConvolveFx {
    pub factor_p: f32,
    pub factor_adj: f32,
    pub light: f32,

    pub theta: usize,
    pub ftheta: f32,
    pub h_sin: [i32; NB_THETA],
    pub h_cos: [i32; NB_THETA],
    pub h_height: usize,
    pub visibility: f64,
    pub conv_motif: [[u8; CONV_MOTIF_W]; CONV_MOTIF_W],
    pub inverse_motif: i32,
}

impl ConvolveFx {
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

    pub fn set_motif(&mut self, motif: &[[u8; CONV_MOTIF_W]; CONV_MOTIF_W]) {
        for i in 0..CONV_MOTIF_W {
            for j in 0..CONV_MOTIF_W {
                self.conv_motif[i][j] = motif[CONV_MOTIF_W - i - 1][CONV_MOTIF_W - j - 1];
            }
        }
    }

    pub fn compute_tables(&mut self, height: usize) {
        if self.h_height == height {
            return;
        }
        self.h_height = height;
        let screen_coef = 2.0 * 300.0 / height as f64;

        for i in 0..NB_THETA {
            let radian = 2.0 * (i as f64) * PI / (NB_THETA as f64);
            let h = (0.2 + (radian.cos() / 15.0) * (radian * 2.0 + 12.123).sin()) * screen_coef;
            self.h_cos[i] = (65536.0 * (-h * radian.cos() * radian.cos())) as i32;
            self.h_sin[i] = (65536.0 * (h * (radian + 1.57).sin() * radian.sin())) as i32;
        }
    }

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
        let ff = (self.factor_p * self.factor_adj + self.light) / 100.0;
        let iff = (ff * 256.0) as i32;

        let fcycle = cycle as f64;
        let increase_rate = 1.5f32;
        let decay_rate = 0.955f32;

        if (last_goom as f64) > 0.8 {
            self.factor_p += goom_power * increase_rate;
        }
        self.factor_p *= decay_rate;

        let mut rotate_param = last_goom as f64;
        if rotate_param < 0.0 {
            rotate_param = 0.0;
        }
        rotate_param += goom_power as f64;
        let rotate_coef = 4.0 + goom_power as f64 * 6.0;

        self.ftheta = (self.ftheta as f64 + rotate_coef * (rotate_param * 6.3).sin()) as f32;
        self.theta = (self.ftheta as u32 % NB_THETA as u32) as usize;

        self.visibility = ((fcycle * 0.001 + 1.5).cos() * (fcycle * 0.008).sin()
            + (fcycle * 0.011 + 5.0).cos() - 0.8 + speedvar as f64) * 1.5;
        if self.visibility < 0.0 {
            self.visibility = 0.0;
        }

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

        if ff > 0.98 && ff < 1.02 {
            dest.copy_from_slice(src);
        } else {
            self.create_output_with_brightness(src, dest, width, height, iff);
        }
    }

    fn create_output_with_brightness(
        &mut self,
        src: &[Pixel],
        dest: &mut [Pixel],
        width: usize,
        height: usize,
        iff: i32,
    ) {
        let c = self.h_cos[self.theta];
        let s = self.h_sin[self.theta];

        let xi = -(width as i32 / 2) * c;
        let yi = (width as i32 / 2) * s;

        let xj = -(height as i32 / 2) * s;
        let yj = -(height as i32 / 2) * c;

        let mut xprime = xj;
        let mut yprime = yj;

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
            let mut xtex = xprime + xi + (128 * 0x10000 / 2);
            xprime += s;

            let mut ytex = yprime + yi + (128 * 0x10000 / 2);
            yprime += c;

            for _ in 0..width {
                xtex += c;
                ytex -= s;

                let row = ((ytex >> 16) & 0x7f) as usize;
                let col = ((xtex >> 16) & 0x7f) as usize;
                let motif_val = self.conv_motif[row][col] as usize;
                let iff2 = ifftab[motif_val & 0xf];

                let p = src[i];
                let r = (((p.r() as u32 * iff2 as u32) >> 8).min(255)) as u8;
                let g = (((p.g() as u32 * iff2 as u32) >> 8).min(255)) as u8;
                let b = (((p.b() as u32 * iff2 as u32) >> 8).min(255)) as u8;
                dest[i] = Pixel::from_rgba(r, g, b, p.a());
                i += 1;
            }
        }

        self.compute_tables(height);
    }
}
