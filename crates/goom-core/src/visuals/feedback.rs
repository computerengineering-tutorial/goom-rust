//! Dynamic vector-displacement grid and 4-tap bilinear subpixel zoom feedback filter.
//!
//! This module is a pure-Rust port of Goom 2k4's `filters.c` (`c_zoom` / `zoomVector`).
//! It creates the signature recursive tunnel/warp feedback trails by sampling Frame N-1
//! at backward-displaced subpixel coordinates and attenuating the result slightly each frame:
//!
//! 1. **Normalized Vector Field (`zoom_vector`)**: Maps screen coordinates relative to
//!    `(middle_x, middle_y)` using `ratio = 2.0 / width` into a radial/planar displacement
//!    vector `(vx, vy)` governed by the active mode (`AMULETTE_MODE`, `CRYSTAL_BALL_MODE`, etc.)
//!    and optional distortions (`noisify`, `hypercos_effect`, `h_plane_effect`, `v_plane_effect`).
//! 2. **Fixed-Point Displacement Grids (`brut_s`, `brut_d`, `brut_t`)**: Backward-traced
//!    source coordinates `(x_norm - vx, y_norm - vy)` are converted to `1/16`-pixel
//!    (`PERTEDEC = 4`) fixed-point coordinates. Two grids (`brut_s` and `brut_d`) are
//!    linearly morphed over time via `buffratio` (`0..=65535`, `>> 16`) so mode changes
//!    transition smoothly without popping.
//! 3. **4-Tap Bilinear Subpixel Resampling (`apply_bilinear`)**: Each pixel looks up a
//!    2x2 neighborhood in Frame N-1 (`pos`, `pos+1`, `pos+w`, `pos+w+1`), blends them
//!    using precomputed 16x16 subpixel weights (`precal_coef`, summing to ~255), and
//!    subtracts a small fixed-point decay (`5 / 256`) so trails fade into black.

use crate::types::{FrameBuffer, GlibcRandom, Pixel};

/// Standard radial zoom mode (`coef_vitesse = (1 + speed) / 50`).
pub const NORMAL_MODE: u8 = 0;
/// Concentric sinusoidal ripple zoom mode (`+ sin(sq_dist * 20) / 100`).
pub const WAVE_MODE: u8 = 1;
/// Inward/outward lens-like spherical distortion (`- (sq_dist - 0.3) / 15`).
pub const CRYSTAL_BALL_MODE: u8 = 2;
/// Strong quadratic radial pull (`+ sq_dist / 10`).
pub const SCRUNCH_MODE: u8 = 3;
/// Intense quadratic vortex/tunnel expansion (`+ sq_dist * 3.5`), default startup mode.
pub const AMULETTE_MODE: u8 = 4;
/// Water-ripple mode identifier (reserved in filter mode space).
pub const WATER_MODE: u8 = 5;
/// Cosine radial ring distortion (`+ cos(sq_dist * 12) / 80`), variant 1.
pub const HYPERCOS1_MODE: u8 = 6;
/// Cosine radial ring distortion (`+ cos(sq_dist * 12) / 80`), variant 2.
pub const HYPERCOS2_MODE: u8 = 7;
/// Vertical-only speed scaling (`coef_vitesse *= |y| * 2`).
pub const YONLY_MODE: u8 = 8;
/// Asymmetric vertical speedway sweep (`coef_vitesse *= 4 * y`).
pub const SPEEDWAY_MODE: u8 = 9;

/// Subpixel fixed-point precision factor (`2^PERTEDEC = 16` subpixels per pixel),
/// also used as the bit-shift for grid morphing (`>> BUFFPOINTNB`).
const BUFFPOINTNB: i32 = 16;
/// Floating-point equivalent of `BUFFPOINTNB` (`16.0`) for coordinate conversion.
const BUFFPOINTNBF: f32 = 16.0;
/// Maximum 16-bit morphing ratio (`65535`), corresponding to 100% `brut_d`.
const BUFFPOINTMASK: i32 = 0xffff;
/// Bit-shift between integer pixel indices and `1/16`-pixel subpixel coordinates (`1 << 4 = 16`).
const PERTEDEC: i32 = 4;

/// Faithful pure-Rust implementation of Goom 2k4's iconic Dynamic Vector Displacement
/// Grid & 4-Tap Bilinear Subpixel Zoom Filter (`filters.c` / `c_zoom`).
pub struct FeedbackFilter {
    /// Active framebuffer width in pixels.
    width: usize,
    /// Active framebuffer height in pixels.
    height: usize,
    /// Source displacement grid (`width * height * 2` entries of interleaved `(px, py)` in `1/16`-pixel fixed point).
    pub brut_s: Vec<i32>,
    /// Destination displacement grid (`width * height * 2` entries) morphed toward from `brut_s`.
    pub brut_d: Vec<i32>,
    /// Scratch/target displacement grid populated by `make_zoom_buffer_stripe` before committing to `brut_d`.
    pub brut_t: Vec<i32>,
    /// Current 16-bit fixed-point interpolation factor (`0..=BUFFPOINTMASK`) between `brut_s` and `brut_d`.
    pub buffratio: i32,
    /// Precomputed 16x16 table of packed 4-tap bilinear weights (`[c1, c2, c3, c4]` in `u32` bytes).
    precal_coef: [[u32; 16]; 16],

    // Mode & Parameters
    /// Active displacement field mode (`NORMAL_MODE` .. `SPEEDWAY_MODE`).
    pub mode: u8,
    /// Normalized zoom speed offset (typically in `[-1.0, 1.0]`).
    pub general_speed: f32,
    /// When `true`, negates `general_speed` to reverse zoom direction.
    pub reverse: bool,
    /// When `true`, adds sinusoidal cross-axis wave shear (`sin(y*10)/120`, `sin(x*10)/120`).
    pub hypercos_effect: bool,
    /// Wave effect flag stored by `update_zoom_config` (retained for Goom 2k4 config parity).
    pub wave_effect: bool,
    /// When `true`, injects per-pixel pseudo-random jitter (`±1/100`) into `(vx, vy)` via `libc_rng`.
    pub noisify: bool,
    /// Horizontal planar shear coefficient applied proportionally to `y`.
    pub h_plane_effect: i32,
    /// Vertical planar shear coefficient applied proportionally to `x`.
    pub v_plane_effect: i32,
    /// Horizontal zoom center in pixels (defaults to `width / 2`).
    pub middle_x: usize,
    /// Vertical zoom center in pixels (defaults to `height / 2`).
    pub middle_y: usize,
    /// Per-frame increment added to `buffratio` during grid morphing.
    pub switch_incr: i32,
    /// Multiplier for morph switching rate (retained for config parity).
    pub switch_mult: f32,

    /// Current starting scanline for incremental striped grid generation (`-1` when complete).
    pub interlace_start: i32,
    /// Glibc-compatible PRNG used for deterministic `noisify` jitter.
    libc_rng: GlibcRandom,
}

/// Configuration snapshot passed to [`FeedbackFilter::step_zoom_filter`] when zoom parameters change.
#[derive(Clone, Copy, Debug)]
pub struct ZoomFilterConfig {
    /// Active displacement field mode (`NORMAL_MODE` .. `SPEEDWAY_MODE`).
    pub mode: u8,
    /// Integer zoom speed (`0..=255`, `128` neutral).
    pub vitesse: i32,
    /// Reverse zoom direction flag.
    pub reverse: bool,
    /// Horizontal zoom center in pixels.
    pub middle_x: usize,
    /// Vertical zoom center in pixels.
    pub middle_y: usize,
    /// Horizontal planar shear coefficient.
    pub h_plane: i32,
    /// Vertical planar shear coefficient.
    pub v_plane: i32,
    /// Per-pixel pseudo-random jitter flag.
    pub noisify: bool,
    /// Wave effect flag.
    pub wave_effect: bool,
    /// Hypercos cross-axis shear flag.
    pub hypercos_effect: bool,
}

impl FeedbackFilter {
    /// Create new Goom 2k4 zoom & vector displacement filter for the given resolution
    /// using the default RNG seed (`42`).
    pub fn new(width: usize, height: usize) -> Self {
        Self::new_with_seed(width, height, 42)
    }

    /// Creates a new [`FeedbackFilter`] for `(width, height)` with an explicit `seed`
    /// for the `noisify` PRNG, precomputing bilinear tables and initial displacement grids.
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
    ///
    /// For fractional offsets `(coefh, coefv)` in `0..16`, the four weights for
    /// `(top-left, top-right, bottom-left, bottom-right)` are:
    /// - `i1 = (16 - coefh) * (16 - coefv)`
    /// - `i2 = coefh * (16 - coefv)`
    /// - `i3 = (16 - coefh) * coefv`
    /// - `i4 = coefh * coefv`
    ///
    /// Each non-zero weight is decremented by 1 so the sum fits cleanly within 255
    /// (preventing overflow on `>> 8`), and packed into the 4 bytes of a `u32`.
    /// When `(coefh, coefv) == (0, 0)`, `i1` is stored directly as `255`.
    /// Generates the 16x16 subpixel bilinear interpolation weight table (`precal_coef`).
    pub fn generate_precal_coef() -> [[u32; 16]; 16] {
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

    /// Resize internal displacement buffers and regenerate the initial displacement grid.
    ///
    /// No-ops if `width` and `height` are unchanged.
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

    /// Full regeneration of the displacement grid, copying `brut_t` into both `brut_s` and `brut_d`
    /// and resetting `buffratio` to `0`.
    fn init_buffers(&mut self) {
        self.buffratio = 0;
        self.interlace_start = 0;
        self.make_zoom_buffer_stripe(self.height);
        self.brut_s.copy_from_slice(&self.brut_t);
        self.brut_d.copy_from_slice(&self.brut_t);
    }

    /// Computes displacement vector `(vx, vy)` for normalized coordinates `(x, y)`
    /// ported directly from Goom's `zoomVector`.
    ///
    /// `(x, y)` are centered at `(middle_x, middle_y)` and scaled by `2.0 / width`,
    /// so `x` spans roughly `[-1.0, 1.0]`. Positive `(vx, vy)` points outward from
    /// the center; `make_zoom_buffer_stripe` subtracts `(vx, vy)` to sample inward
    /// from Frame N-1 (creating an outward zoom effect).
    pub fn zoom_vector(&mut self, x: f32, y: f32) -> (f32, f32) {
        let sq_dist = x * x + y * y;
        let mut coef_vitesse = (1.0 + self.general_speed) / 50.0;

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
            // HYPERCOS1_MODE, HYPERCOS2_MODE, and YONLY_MODE are commented out in C `filters.c:169-174`
            // and fall through to `default` (no-op).
            HYPERCOS1_MODE | HYPERCOS2_MODE | YONLY_MODE | _ => {}
        }

        // Clamp radial velocity to prevent extreme/unstable jumps near the corners.
        coef_vitesse = coef_vitesse.clamp(-2.01, 2.01);
        let mut vx = coef_vitesse * x;
        let mut vy = coef_vitesse * y;

        // Optional micro-jitter breaks up static fixed-point banding.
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
    ///
    /// Simulates the 1D random-walk scanline acceleration/velocity loop across `self.height`
    /// rows to advance `grandom` deterministically (actual water scanline shifting is
    /// handled separately by [`WaterDistortion`](crate::visuals::water::WaterDistortion)).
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

    /// Computes a slice of `interlace_incr` scanlines of the displacement buffer into
    /// `brut_t` (`makeZoomBufferStripe`).
    ///
    /// Converts normalized displacements `(vx, vy)` back into `1/16`-pixel fixed-point
    /// source coordinates `(px, py)` centered at `(middle_x * 16, middle_y * 16)`.
    /// Enforces a minimum displacement of 1 subpixel (`min_disp`) so pixels never stall.
    fn make_zoom_buffer_stripe(&mut self, interlace_incr: usize) {
        if self.width == 0 || self.height == 0 {
            return;
        }

        let max_end = (self.interlace_start as usize + interlace_incr).min(self.height);
        let ratio = 2.0 / (self.width as f32);
        let inv_ratio = BUFFPOINTNBF / ratio;
        // Minimum displacement equal to 1 subpixel unit (`1/16` pixel) in normalized space.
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

                // Backward-trace from current pixel to previous-frame subpixel coordinate.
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
        if max_end >= self.height {
            self.interlace_start = -1;
        }
    }

    /// Triggers a smooth morph into a new mode and `speed`.
    ///
    /// Bakes the current interpolated grid (`brut_s + (brut_d - brut_s) * buffratio`)
    /// into `brut_s`, writes the newly generated grid into `brut_d`, and resets `buffratio = 0`.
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
    ///
    /// Converts integer `vitesse` (`0..=255`, with `128` neutral) into `general_speed`,
    /// regenerates the target displacement grid, commits the current morph state to `brut_s`,
    /// and begins morphing toward the new `brut_d`.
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

    /// No-op setter retained for API backward compatibility; zoom is driven dynamically by the vector field.
    #[inline(always)]
    pub fn set_zoom(&mut self, _zoom: f32) {
        // Maintained for backward compatibility; zoom is driven dynamically by vector field
    }

    /// No-op setter retained for API backward compatibility; decay is handled by fixed-point color subtraction.
    #[inline(always)]
    pub fn set_decay(&mut self, _decay: f32) {
        // Maintained for backward compatibility; decay is handled by fixed-point color subtraction
    }

    /// Single-buffer fallback apply (clones `fb` into a scratch buffer then writes back via `apply_bilinear`).
    pub fn apply(&mut self, fb: &mut FrameBuffer) {
        let temp = fb.clone();
        self.apply_bilinear(&temp, fb);
    }

    /// Core 4-Tap Bilinear Sub-pixel Zoom Transform (`c_zoom`) using current `switch_incr`.
    pub fn apply_bilinear(&mut self, src: &FrameBuffer, dest: &mut FrameBuffer) {
        self.apply_bilinear_with_morph(src, dest, self.switch_incr, self.switch_mult);
    }

    /// Authentic C `zoomFilterFastRGB` step (`filters.c:551-645`), handling the 16-frame
    /// interlaced `make_zoom_buffer_stripe`, `interlace_start == -2` config gate,
    /// `switch_incr` / `switch_mult` morphing, and 4-tap bilinear zoom.
    pub fn step_zoom_filter(
        &mut self,
        src: &FrameBuffer,
        dest: &mut FrameBuffer,
        mut zf: Option<ZoomFilterConfig>,
        switch_incr: i32,
        switch_mult: f32,
    ) {
        let h = self.height;
        if self.width == 0 || h == 0 {
            return;
        }

        if self.interlace_start != -2 {
            zf = None;
        }

        if let Some(cfg) = zf {
            self.reverse = cfg.reverse;
            let speed = (cfg.vitesse - 128) as f32 / 128.0;
            self.general_speed = if cfg.reverse { -speed } else { speed };
            self.middle_x = cfg.middle_x;
            self.middle_y = cfg.middle_y;
            self.mode = cfg.mode;
            self.h_plane_effect = cfg.h_plane;
            self.v_plane_effect = cfg.v_plane;
            self.wave_effect = cfg.wave_effect;
            self.hypercos_effect = cfg.hypercos_effect;
            self.noisify = cfg.noisify;
            self.interlace_start = 0;
        }

        if self.interlace_start == -1 {
            let total = self.width * h * 2;
            for i in (0..total).step_by(2) {
                let sx = self.brut_s[i];
                let sy = self.brut_s[i + 1];
                self.brut_s[i] = sx + (((self.brut_d[i] - sx) * self.buffratio) >> BUFFPOINTNB);
                self.brut_s[i + 1] = sy + (((self.brut_d[i + 1] - sy) * self.buffratio) >> BUFFPOINTNB);
            }
            self.buffratio = 0;
            std::mem::swap(&mut self.brut_d, &mut self.brut_t);
            self.interlace_start = -2;
        }

        if self.interlace_start >= 0 {
            let stripe = (h / 16).max(1);
            self.make_zoom_buffer_stripe(stripe);
        }

        self.apply_bilinear_with_morph(src, dest, switch_incr, switch_mult);
    }

    /// Core 4-Tap Bilinear Sub-pixel Zoom Transform (`c_zoom`) with explicit morph parameters.
    ///
    /// Reads from `src` (Frame N-1) and writes bilinearly filtered & decayed pixels into `dest` (Frame N).
    /// Out-of-bounds source coordinates (`px < 0`, `py < 0`, `px >= (w-1)<<4`, `py >= (h-1)<<4`)
    /// are clamped to [`Pixel::BLACK`], which guarantees that the 2x2 tap `(pos, pos+1, pos+w, pos+w+1)`
    /// stays strictly within `src_pixels`.
    fn apply_bilinear_with_morph(
        &mut self,
        src: &FrameBuffer,
        dest: &mut FrameBuffer,
        switch_incr: i32,
        switch_mult: f32,
    ) {
        let w = self.width;
        let h = self.height;
        if w == 0 || h == 0 {
            return;
        }

        // Advance morphing ratio between Source and Destination grids
        if switch_incr != 0 {
            self.buffratio += switch_incr;
            if self.buffratio > BUFFPOINTMASK {
                self.buffratio = BUFFPOINTMASK;
            }
        }
        if switch_mult != 1.0 {
            self.buffratio = (BUFFPOINTMASK as f32 * (1.0 - switch_mult)
                + (self.buffratio as f32) * switch_mult) as i32;
        }

        // Upper bounds in 1/16-pixel fixed point so `pos + w + 1` never exceeds `w * h - 1`.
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

                // Interpolate between source and destination displacement grids in 16-bit fixed point.
                let px = s_x + (((brut_d[my_pos] - s_x) * buffratio) >> BUFFPOINTNB);
                let py = s_y + (((brut_d[my_pos + 1] - s_y) * buffratio) >> BUFFPOINTNB);

                if px < 0 || py < 0 || px >= ax || py >= ay {
                    dest_pixels[row_offset + x] = Pixel::BLACK;
                } else {
                    // Integer top-left pixel index and 4-bit fractional subpixel weights.
                    let pos = (px >> PERTEDEC) as usize + w * (py >> PERTEDEC) as usize;
                    let coeffs = precal[(px & 0xf) as usize][(py & 0xf) as usize];

                    let c1 = coeffs & 0xff;
                    let c2 = (coeffs >> 8) & 0xff;
                    let c3 = (coeffs >> 16) & 0xff;
                    let c4 = (coeffs >> 24) & 0xff;

                    // Sample 2x2 neighborhood in endian-agnostic `[r, g, b, a]` byte order.
                    let [r1, g1, b1, _] = src_pixels[pos].to_bytes();
                    let [r2, g2, b2, _] = src_pixels[pos + 1].to_bytes();
                    let [r3, g3, b3, _] = src_pixels[pos + w].to_bytes();
                    let [r4, g4, b4, _] = src_pixels[pos + w + 1].to_bytes();

                    // Weighted sum + fixed-point trail decay (-5/256) before normalizing by >> 8.
                    let mut r = (r1 as u32) * c1 + (r2 as u32) * c2 + (r3 as u32) * c3 + (r4 as u32) * c4;
                    if r > 5 { r -= 5; }
                    r >>= 8;

                    let mut g = (g1 as u32) * c1 + (g2 as u32) * c2 + (g3 as u32) * c3 + (g4 as u32) * c4;
                    if g > 5 { g -= 5; }
                    g >>= 8;

                    let mut b = (b1 as u32) * c1 + (b2 as u32) * c2 + (b3 as u32) * c3 + (b4 as u32) * c4;
                    if b > 5 { b -= 5; }
                    b >>= 8;

                    dest_pixels[row_offset + x] = Pixel::from_rgba(r as u8, g as u8, b as u8, 0xff);
                }
            }
        }
    }
}
