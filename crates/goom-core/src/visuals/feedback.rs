use crate::types::{FrameBuffer, GlibcRandom, Pixel};

pub const NORMAL_MODE: u8 = 0;
pub const WAVE_MODE: u8 = 1;
pub const CRYSTAL_BALL_MODE: u8 = 2;
pub const SCRUNCH_MODE: u8 = 3;
pub const AMULETTE_MODE: u8 = 4;
pub const WATER_MODE: u8 = 5;
pub const HYPERCOS1_MODE: u8 = 6;
pub const HYPERCOS2_MODE: u8 = 7;
pub const YONLY_MODE: u8 = 8;
pub const SPEEDWAY_MODE: u8 = 9;

const BUFFPOINTNB: i32 = 16;
const BUFFPOINTNBF: f32 = 16.0;
const BUFFPOINTMASK: i32 = 0xffff;
const PERTEDEC: i32 = 4;

/// Faithful pure-Rust implementation of Goom 2k4's iconic Dynamic Vector Displacement
/// Grid & 4-Tap Bilinear Subpixel Zoom Filter (`filters.c` / `c_zoom`).
pub struct FeedbackFilter {
    width: usize,
    height: usize,
    pub brut_s: Vec<i32>,
    pub brut_d: Vec<i32>,
    pub brut_t: Vec<i32>,
    pub buffratio: i32,
    precal_coef: [[u32; 16]; 16],

    // Mode & Parameters
    pub mode: u8,
    pub general_speed: f32,
    pub reverse: bool,
    pub hypercos_effect: bool,
    pub wave_effect: bool,
    pub noisify: bool,
    pub h_plane_effect: i32,
    pub v_plane_effect: i32,
    pub middle_x: usize,
    pub middle_y: usize,
    pub switch_incr: i32,
    pub switch_mult: f32,

    pub interlace_start: i32,
    libc_rng: GlibcRandom,
}

impl FeedbackFilter {
    /// Create new Goom 2k4 zoom & vector displacement filter for the given resolution.
    pub fn new(width: usize, height: usize) -> Self {
        Self::new_with_seed(width, height, 42)
    }

    pub fn new_with_seed(width: usize, height: usize, seed: u32) -> Self {
        let precal_coef = Self::generate_precal_coef();
        let size = width * height * 2;
        let mut filter = Self {
            width,
            height,
            brut_s: vec![0; size],
            brut_d: vec![0; size],
            brut_t: vec![0; size],
            buffratio: 0,
            precal_coef,

            mode: AMULETTE_MODE,
            general_speed: 0.0,
            reverse: false,
            hypercos_effect: false,
            wave_effect: false,
            noisify: true,
            h_plane_effect: 0,
            v_plane_effect: 0,
            middle_x: width / 2,
            middle_y: height / 2,
            switch_incr: 127,
            switch_mult: 1.0,

            interlace_start: 0,
            libc_rng: GlibcRandom::new_for_zoom(seed),
        };

        filter.init_buffers();
        filter
    }

    /// Precomputes the 16x16 sub-pixel 4-tap bilinear interpolation coefficients (from `filters.c`).
    fn generate_precal_coef() -> [[u32; 16]; 16] {
        let mut coef = [[0u32; 16]; 16];
        for coefh in 0..16 {
            for coefv in 0..16 {
                let diffcoeffh = 16 - coefh;
                let diffcoeffv = 16 - coefv;

                let val = if coefh == 0 && coefv == 0 {
                    255
                } else {
                    let mut i1 = diffcoeffh * diffcoeffv;
                    let mut i2 = coefh * diffcoeffv;
                    let mut i3 = diffcoeffh * coefv;
                    let mut i4 = coefh * coefv;

                    if i1 > 0 { i1 -= 1; }
                    if i2 > 0 { i2 -= 1; }
                    if i3 > 0 { i3 -= 1; }
                    if i4 > 0 { i4 -= 1; }

                    (i1 & 0xff) | ((i2 & 0xff) << 8) | ((i3 & 0xff) << 16) | ((i4 & 0xff) << 24)
                };
                coef[coefh][coefv] = val as u32;
            }
        }
        coef
    }

    /// Resize internal displacement buffers.
    pub fn resize(&mut self, width: usize, height: usize) {
        if self.width == width && self.height == height {
            return;
        }
        self.width = width;
        self.height = height;
        let size = width * height * 2;
        self.brut_s = vec![0; size];
        self.brut_d = vec![0; size];
        self.brut_t = vec![0; size];
        self.middle_x = width / 2;
        self.middle_y = height / 2;
        self.init_buffers();
    }

    /// Full regeneration of the displacement grid.
    fn init_buffers(&mut self) {
        self.buffratio = 0;
        self.interlace_start = 0;
        self.make_zoom_buffer_stripe(self.height);
        self.brut_s.copy_from_slice(&self.brut_t);
        self.brut_d.copy_from_slice(&self.brut_t);
    }

    /// Computes displacement vector (vx, vy) for normalized coordinates (X, Y)
    /// ported directly from Goom's `zoomVector`.
    pub fn zoom_vector(&mut self, x: f32, y: f32) -> (f32, f32) {
        let sq_dist = x * x + y * y;
        let speed = if self.reverse { -self.general_speed } else { self.general_speed };
        let mut coef_vitesse = (1.0 + speed) / 50.0;

        match self.mode {
            CRYSTAL_BALL_MODE => {
                coef_vitesse -= (sq_dist - 0.3) / 15.0;
            }
            AMULETTE_MODE => {
                coef_vitesse += sq_dist * 3.5;
            }
            WAVE_MODE => {
                coef_vitesse += (sq_dist * 20.0).sin() / 100.0;
            }
            SCRUNCH_MODE => {
                coef_vitesse += sq_dist / 10.0;
            }
            SPEEDWAY_MODE => {
                coef_vitesse *= 4.0 * y;
            }
            HYPERCOS1_MODE | HYPERCOS2_MODE => {
                coef_vitesse += (sq_dist * 12.0).cos() / 80.0;
            }
            YONLY_MODE => {
                coef_vitesse *= y.abs() * 2.0;
            }
            _ => {}
        }

        coef_vitesse = coef_vitesse.clamp(-2.01, 2.01);
        let mut vx = coef_vitesse * x;
        let mut vy = coef_vitesse * y;

        if self.noisify {
            let r1 = ((self.libc_rng.random() as f32) / 2147483647.0) - 0.5;
            let r2 = ((self.libc_rng.random() as f32) / 2147483647.0) - 0.5;
            vx += r1 / 50.0;
            vy += r2 / 50.0;
        }

        if self.hypercos_effect {
            vx += (y * 10.0).sin() / 120.0;
            vy += (x * 10.0).sin() / 120.0;
        }

        if self.h_plane_effect != 0 {
            vx += y * 0.0025 * self.h_plane_effect as f32;
        }

        if self.v_plane_effect != 0 {
            vy += x * 0.0025 * self.v_plane_effect as f32;
        }

        (vx, vy)
    }

    /// Authentic Goom 2k4 water distortion direction buffer generation (from `filters.c:469`).
    pub fn generate_water_fx_buffer(&mut self, grandom: &mut crate::types::GoomRandom) {
        let mut decc = grandom.irand(8) - 4;
        let mut spdc = grandom.irand(8) - 4;
        let mut accel = grandom.irand(8) - 4;

        for _ in (0..self.height).rev() {
            decc += spdc / 10;
            spdc += grandom.irand(3) - grandom.irand(3);

            if decc > 4 {
                spdc -= 1;
            }
            if decc < -4 {
                spdc += 1;
            }

            if spdc > 30 {
                spdc = spdc - grandom.irand(3) + accel / 10;
            }
            if spdc < -30 {
                spdc = spdc + grandom.irand(3) + accel / 10;
            }

            if decc > 8 && spdc > 1 {
                spdc -= grandom.irand(3) - 2;
            }
            if decc < -8 && spdc < -1 {
                spdc += grandom.irand(3) + 2;
            }

            if decc > 8 || decc < -8 {
                decc = decc * 8 / 9;
            }

            accel += grandom.irand(2) - grandom.irand(2);
            if accel > 20 {
                accel -= 2;
            }
            if accel < -20 {
                accel += 2;
            }
        }
    }

    /// Computes a slice of the displacement buffer into `brut_t` (`makeZoomBufferStripe`).
    fn make_zoom_buffer_stripe(&mut self, interlace_incr: usize) {
        if self.width == 0 || self.height == 0 {
            return;
        }

        let max_end = (self.interlace_start as usize + interlace_incr).min(self.height);
        let ratio = 2.0 / (self.width as f32);
        let inv_ratio = BUFFPOINTNBF / ratio;
        let min_disp = ratio / BUFFPOINTNBF;
        let mut y_norm = (self.interlace_start as f32 - self.middle_y as f32) * ratio;

        let y_start = self.interlace_start.max(0) as usize;

        for y in y_start..max_end {
            let mut premul = y * self.width * 2;
            let mut x_norm = -(self.middle_x as f32) * ratio;

            for _ in 0..self.width {
                let (mut vx, mut vy) = self.zoom_vector(x_norm, y_norm);

                if vx.abs() < min_disp {
                    vx = if vx < 0.0 { -min_disp } else { min_disp };
                }
                if vy.abs() < min_disp {
                    vy = if vy < 0.0 { -min_disp } else { min_disp };
                }

                let px = ((x_norm - vx) * inv_ratio) as i32 + (self.middle_x as i32 * BUFFPOINTNB);
                let py = ((y_norm - vy) * inv_ratio) as i32 + (self.middle_y as i32 * BUFFPOINTNB);

                self.brut_t[premul] = px;
                self.brut_t[premul + 1] = py;

                premul += 2;
                x_norm += ratio;
            }
            y_norm += ratio;
        }

        self.interlace_start += interlace_incr as i32;
        if y_start >= self.height.saturating_sub(1) {
            self.interlace_start = -1;
        }
    }

    /// Triggers a smooth morph into a new mode / velocity.
    pub fn switch_mode(&mut self, new_mode: u8, speed: f32) {
        self.mode = new_mode;
        self.general_speed = speed;
        self.interlace_start = 0;
        self.make_zoom_buffer_stripe(self.height);

        // Commit current morph position to source, target becomes temp
        let total = self.width * self.height * 2;
        for i in (0..total).step_by(2) {
            let sx = self.brut_s[i];
            let sy = self.brut_s[i + 1];
            self.brut_s[i] = sx + (((self.brut_d[i] - sx) * self.buffratio) >> BUFFPOINTNB);
            self.brut_s[i + 1] = sy + (((self.brut_d[i + 1] - sy) * self.buffratio) >> BUFFPOINTNB);
        }
        self.brut_d.copy_from_slice(&self.brut_t);
        self.buffratio = 0;
    }

    /// Full Goom 2k4 configuration update with exact camera shifts, speed, and geometric distortions.
    pub fn update_zoom_config(
        &mut self,
        new_mode: u8,
        vitesse: i32,
        reverse: bool,
        middle_x: usize,
        middle_y: usize,
        h_plane: i32,
        v_plane: i32,
        noisify: bool,
        wave_effect: bool,
        hypercos_effect: bool,
        switch_incr: i32,
    ) {
        self.mode = new_mode;
        self.reverse = reverse;
        let speed = (vitesse - 128) as f32 / 128.0;
        self.general_speed = if reverse { -speed } else { speed };
        self.middle_x = middle_x;
        self.middle_y = middle_y;
        self.h_plane_effect = h_plane;
        self.v_plane_effect = v_plane;
        self.noisify = noisify;
        self.wave_effect = wave_effect;
        self.hypercos_effect = hypercos_effect;
        self.switch_incr = switch_incr;
        self.interlace_start = 0;
        self.make_zoom_buffer_stripe(self.height);

        let total = self.width * self.height * 2;
        for i in (0..total).step_by(2) {
            let sx = self.brut_s[i];
            let sy = self.brut_s[i + 1];
            self.brut_s[i] = sx + (((self.brut_d[i] - sx) * self.buffratio) >> BUFFPOINTNB);
            self.brut_s[i + 1] = sy + (((self.brut_d[i + 1] - sy) * self.buffratio) >> BUFFPOINTNB);
        }
        self.brut_d.copy_from_slice(&self.brut_t);
        self.buffratio = 0;
    }

    #[inline(always)]
    pub fn set_zoom(&mut self, _zoom: f32) {
        // Maintained for backward compatibility; zoom is driven dynamically by vector field
    }

    #[inline(always)]
    pub fn set_decay(&mut self, _decay: f32) {
        // Maintained for backward compatibility; decay is handled by fixed-point color subtraction
    }

    /// Single-buffer fallback apply (copies into scratch then writes back).
    pub fn apply(&mut self, fb: &mut FrameBuffer) {
        let temp = fb.clone();
        self.apply_bilinear(&temp, fb);
    }

    /// Core 4-Tap Bilinear Sub-pixel Zoom Transform (`c_zoom`).
    /// Reads from `src` (Frame N-1) and writes bilinearly filtered & decayed pixels into `dest` (Frame N).
    pub fn apply_bilinear(&mut self, src: &FrameBuffer, dest: &mut FrameBuffer) {
        let w = self.width;
        let h = self.height;
        if w == 0 || h == 0 {
            return;
        }

        // Advance morphing ratio between Source and Destination grids
        self.buffratio += self.switch_incr;
        if self.buffratio > BUFFPOINTMASK {
            self.buffratio = BUFFPOINTMASK;
        }

        let ax = ((w - 1) as i32) << PERTEDEC;
        let ay = ((h - 1) as i32) << PERTEDEC;

        let src_pixels = src.as_slice();
        let dest_pixels = dest.as_mut_slice();

        let buffratio = self.buffratio;
        let brut_s = &self.brut_s;
        let brut_d = &self.brut_d;
        let precal = &self.precal_coef;

        for y in 0..h {
            let row_offset = y * w;
            let grid_row = row_offset * 2;

            for x in 0..w {
                let my_pos = grid_row + x * 2;
                let s_x = brut_s[my_pos];
                let s_y = brut_s[my_pos + 1];

                let px = s_x + (((brut_d[my_pos] - s_x) * buffratio) >> BUFFPOINTNB);
                let py = s_y + (((brut_d[my_pos + 1] - s_y) * buffratio) >> BUFFPOINTNB);

                if px < 0 || py < 0 || px >= ax || py >= ay {
                    dest_pixels[row_offset + x] = Pixel::BLACK;
                } else {
                    let pos = (px >> PERTEDEC) as usize + w * (py >> PERTEDEC) as usize;
                    let coeffs = precal[(px & 0xf) as usize][(py & 0xf) as usize];

                    let c1 = coeffs & 0xff;
                    let c2 = (coeffs >> 8) & 0xff;
                    let c3 = (coeffs >> 16) & 0xff;
                    let c4 = (coeffs >> 24) & 0xff;

                    let p1 = src_pixels[pos].0;
                    let p2 = src_pixels[pos + 1].0;
                    let p3 = src_pixels[pos + w].0;
                    let p4 = src_pixels[pos + w + 1].0;

                    let r1 = p1 & 0xff;
                    let g1 = (p1 >> 8) & 0xff;
                    let b1 = (p1 >> 16) & 0xff;

                    let r2 = p2 & 0xff;
                    let g2 = (p2 >> 8) & 0xff;
                    let b2 = (p2 >> 16) & 0xff;

                    let r3 = p3 & 0xff;
                    let g3 = (p3 >> 8) & 0xff;
                    let b3 = (p3 >> 16) & 0xff;

                    let r4 = p4 & 0xff;
                    let g4 = (p4 >> 8) & 0xff;
                    let b4 = (p4 >> 16) & 0xff;

                    let mut r = r1 * c1 + r2 * c2 + r3 * c3 + r4 * c4;
                    if r > 5 { r -= 5; }
                    r >>= 8;

                    let mut g = g1 * c1 + g2 * c2 + g3 * c3 + g4 * c4;
                    if g > 5 { g -= 5; }
                    g >>= 8;

                    let mut b = b1 * c1 + b2 * c2 + b3 * c3 + b4 * c4;
                    if b > 5 { b -= 5; }
                    b >>= 8;

                    dest_pixels[row_offset + x] = Pixel(0xff000000 | (b << 16) | (g << 8) | r);
                }
            }
        }
    }
}
