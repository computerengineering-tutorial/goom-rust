//! 3D Tentacle ribbon visualizer (faithful port of `tentacle3d.c` and `surf3d.c`).
//!
//! # Architecture & Kinematics
//! - [`Tentacles3d`] manages [`NB_GRIDS`] (6) [`Grid3d`] ribbon meshes stacked
//!   vertically in 3D space (`center.y` from `-17.0` to `+23.0`).
//! - Each frame, audio PCM samples (scaled by `accelvar` and shifted via the
//!   authentic C `ShiftRight` double-evaluation quirk) drive the front row (`z = 0`)
//!   of each [`Grid3d`], and an IIR wave propagates backward across `z = 1..defz`.
//! - [`Tentacles3d::pretty_move`] runs a smooth camera/orbit state machine with
//!   stochastic `happens` bursts and `lock` cooldowns, interpolating focal
//!   distance (`distt`), depth offset (`distt2`), and shortest-arc Y-rotation (`rot`).
//! - [`Grid3d::draw`] projects the transformed vertices into 2D and draws
//!   longitudinal wireframe ribs to both the destination buffer (`colorlow`) and
//!   the feedback buffer (`color`).

use crate::audio::sound_state::{SoundMetrics, AUDIO_SAMPLE_LEN};
use crate::draw::draw_line;
use crate::types::{FrameBuffer, GoomRandom, Pixel};
use crate::visuals::v3d::Vec3;

/// Number of stacked 3D ribbon grids in [`Tentacles3d`].
pub const NB_GRIDS: usize = 6;
/// Default number of vertices across the width (X) of each ribbon grid.
pub const DEFINITION_X: usize = 15;
/// Default number of vertices along the depth (Z) of a ribbon grid.
pub const DEFINITION_Z: usize = 45;

/// Single 3D ribbon mesh whose front row reacts to audio PCM
/// and ripples backward across depth (port of `surf3d.c`).
#[derive(Debug, Clone)]
pub struct Grid3d {
    /// Local-space mesh vertices (`defx * defz`), updated in-place for Y-wave propagation.
    pub base_vertices: Vec<Vec3>,
    /// World/camera-space vertices after Y-rotation and `center + (0, elev, dist)` translation.
    pub screen_vertices: Vec<Vec3>,
    /// Base 3D anchor position of the grid in world space.
    pub center: Vec3,
    /// Total physical width of the ribbon along local X.
    pub sizex: f32,
    /// Number of columns (samples across X).
    pub defx: usize,
    /// Total physical depth of the ribbon along local Z.
    pub sizez: f32,
    /// Number of rows (wave propagation steps along Z).
    pub defz: usize,
    /// Surface update mode (`0` enables PCM-driven front-row excitation and Z-ripple).
    pub mode: i32,
}

impl Grid3d {
    /// Allocate and initialize a `defx x defz` flat (`y = 0`) ribbon mesh
    /// centered at local `(0, 0, 0)` spanning `sizex` by `sizez`, anchored at `center`.
    pub fn new(sizex: f32, defx: usize, sizez: f32, defz: usize, center: Vec3) -> Self {
        let nbvertex = defx * defz;
        let mut base_vertices = vec![Vec3::default(); nbvertex];
        let screen_vertices = vec![Vec3::default(); nbvertex];

        // Populate vertices centered around (0, 0, 0) in local XZ.
        let mut y = defz;
        while y > 0 {
            y -= 1;
            let mut x = defx;
            while x > 0 {
                x -= 1;
                let vx = ((x as i32 - (defx / 2) as i32) as f32) * sizex / (defx as f32);
                let vz = ((y as i32 - (defz / 2) as i32) as f32) * sizez / (defz as f32);
                base_vertices[x + defx * y] = Vec3::new(vx, 0.0, vz);
            }
        }

        Self {
            base_vertices,
            screen_vertices,
            center,
            sizex,
            defx,
            sizez,
            defz,
            mode: 0,
        }
    }

    /// Propagate the audio-driven wave backward across Z and apply 3D rotation/translation
    /// (`surf3d.c:grid3d_update`).
    ///
    /// - Front row (`0..defx`): `y = 0.2 * y + 0.8 * vals[i]`
    /// - Trailing rows (`z >= 1`): `y[z] = 0.255 * y[z] + 0.777 * y[z - 1]`
    /// - Camera offset: `cam = center + (0, 2 * sin(angle / 4.3), dist)`
    pub fn update(&mut self, angle: f32, vals: &[f32], dist: f32) {
        let mut cam = self.center;
        cam.z += dist;

        let elev_sina = ((angle as f64) / (4.3f32 as f64)).sin() as f32;
        cam.y += elev_sina * 2.0;

        let cosa = (angle as f64).cos() as f32;
        let sina = (angle as f64).sin() as f32;

        if self.mode == 0 {
            // Excite the front row with current audio values (80% new, 20% previous).
            if !vals.is_empty() {
                for i in 0..self.defx.min(vals.len()) {
                    self.base_vertices[i].y =
                        ((self.base_vertices[i].y as f64) * 0.2 + (vals[i] as f64) * 0.8) as f32;
                }
            }

            // Propagate wave from row `z - 1` to row `z` (weights sum to 1.032, slightly amplifying).
            for i in self.defx..self.base_vertices.len() {
                let prev_y = self.base_vertices[i - self.defx].y;
                self.base_vertices[i].y *= 0.255;
                self.base_vertices[i].y += prev_y * 0.777;
            }
        }

        // Authentic Goom 2k4 C behavior:
        // In v3d.h: `#define Y_ROTATE_V3D(vi,vf,sina,cosa) { vf.x = vi.x * cosa - vi.z * sina; vf.z = vi.x * sina + vi.z * cosa; }`
        // In surf3d.c:104: `Y_ROTATE_V3D(s->vertex[i], s->svertex[i], cosa, sina);`
        // The 3rd parameter passed was `cosa` and 4th was `sina`, which swaps them in the macro!
        for i in 0..self.base_vertices.len() {
            let vi = self.base_vertices[i];
            let rot_x = vi.x * sina - vi.z * cosa;
            let rot_z = vi.x * cosa + vi.z * sina;
            let rot_vert = Vec3::new(rot_x, vi.y, rot_z);
            self.screen_vertices[i] = rot_vert.translate(cam);
        }
    }

    /// Project transformed vertices and draw longitudinal 3D wireframe ribs onto both
    /// `buf` (in `colorlow`) and `back` (in `color`) (`surf3d.c:grid3d_draw`).
    pub fn draw(
        &self,
        _grid_idx: usize,
        buf: &mut FrameBuffer,
        back: &mut FrameBuffer,
        colorlow: Pixel,
        color: Pixel,
        dist: f32,
    ) {
        let w = buf.width();
        let h = buf.height();

        // In C surf3d.c:37: `grid3d_draw(..., int dist, ...)`
        // `dist` is truncated to `int` in C!
        let dist = (dist as i32) as f32;

        let mut v2_array = Vec::with_capacity(self.screen_vertices.len());
        for v in &self.screen_vertices {
            v2_array.push(v.project_perspective(w, h, dist));
        }

        // Connect consecutive depth vertices along each column `x` to form ribbon tentacles.
        for x in 0..self.defx {
            let mut v2x = v2_array[x];

            for z in 1..self.defz {
                let v2 = v2_array[z * self.defx + x];
                if let (Some((x0, y0)), Some((x1, y1))) = (v2x, v2) {
                    draw_line(buf, x0, y0, x1, y1, colorlow);
                    draw_line(back, x0, y0, x1, y1, color);
                }
                v2x = v2;
            }
        }
    }
}

/// Evolves each 8-bit channel of `src` toward `dest` by a step of `±1` (`tentacle3d.c:evolutecolor`).
#[inline(always)]
fn evolute_color(src: u32, dest: u32) -> u32 {
    let mut out = 0u32;
    for shift in [0, 8, 16, 24] {
        let mut s = (src >> shift) & 0xff;
        let d = (dest >> shift) & 0xff;
        if s != 0xff && s < d {
            s += 1;
        } else if s > d {
            s -= 1;
        }
        out |= (s & 0xff) << shift;
    }
    out
}

/// Logarithmic channel lightening function matching C (`tentacle3d.c:lighten`).
///
/// Scales `value` by `log10(power) / 2.0`, returning `0` whenever `power <= 1.0`.
#[inline(always)]
fn lighten(value: u8, power: f32) -> u8 {
    let val = value as f32;
    let t = val * power.log10() / 2.0;
    if t > 0.0 {
        t.clamp(0.0, 255.0) as u8
    } else {
        0
    }
}

/// Applies [`lighten`] independently to all 4 packed 8-bit channels (`tentacle3d.c:lightencolor`).
#[inline(always)]
fn lighten_color(col: u32, power: f32) -> u32 {
    let r = lighten((col & 0xff) as u8, power);
    let g = lighten(((col >> 8) & 0xff) as u8, power);
    let b = lighten(((col >> 16) & 0xff) as u8, power);
    let a = lighten(((col >> 24) & 0xff) as u8, power);
    (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | ((a as u32) << 24)
}

/// Goom's iconic 3D Tentacle visualizer (faithful port of `tentacle3d.c`).
/// Creates 6 oscillating 3D perspective ribbon surfaces orbiting in 3D space.
pub struct Tentacles3d {
    /// Six stacked [`Grid3d`] ribbon surfaces at staggered heights and depths.
    pub grids: Vec<Grid3d>,
    /// Palette of 4 target base colors (packed RGB) cycled toward via `evolute_color`.
    pub colors: [u32; 4],
    /// Current smoothly evolving base color (packed `u32`).
    pub col: u32,
    /// Index into `colors` for the current target color.
    pub dstcol: usize,
    /// Current luminance multiplier passed to [`lighten_color`]; visible when `> 1.01`.
    pub lig: f32,
    /// Per-frame step added to `lig` (`±0.1`, inverted at bounds or when `drawit == false`).
    pub ligs: f32,
    /// Smoothed perspective focal distance (`dist`) returned by [`Tentacles3d::pretty_move`].
    pub distt: f32,
    /// Smoothed Z-depth camera offset (`dist2`), approaching `8.0` during `happens` bursts.
    pub distt2: f32,
    /// Smoothed current Y-rotation angle in `[0, 2*pi)`.
    pub rot: f32,
    /// Remaining frames in an active spin/zoom-in burst (`0` when idle).
    pub happens: i32,
    /// Spin direction toggle (`0` = negative pi multiplier, non-zero = positive 2*pi) during `happens`.
    pub rotation: i32,
    /// Cooldown frames remaining before another `happens` burst can trigger.
    pub lock: i32,
    /// Continuous phase accumulator (`+0.01` when drawing, `+0.1` wrapping at `1000.0` when hidden).
    pub cycle: f32,
}

impl Tentacles3d {
    /// Create a new 3D Tentacle visualizer with the authentic 6-ribbon mesh topology.
    pub fn new() -> Self {
        // Authentic grid initialization matching C tentacle3d.c (srand(42))
        let grids = vec![
            Grid3d::new(85.0, 15, 51.0, 46, Vec3::new(0.0, -17.0, 51.0)),
            Grid3d::new(87.0, 15, 66.0, 53, Vec3::new(0.0, -9.0, 66.0)),
            Grid3d::new(85.0, 15, 46.0, 50, Vec3::new(0.0, -1.0, 46.0)),
            Grid3d::new(89.0, 15, 68.0, 48, Vec3::new(0.0, 7.0, 68.0)),
            Grid3d::new(89.0, 15, 72.0, 51, Vec3::new(0.0, 15.0, 72.0)),
            Grid3d::new(87.0, 15, 47.0, 53, Vec3::new(0.0, 23.0, 47.0)),
        ];

        Self {
            grids,
            colors: [
                (0x18) | (0x4c << 8) | (0x2f << 16),
                (0x48) | (0x2c << 8) | (0x6f << 16),
                (0x58) | (0x3c << 8) | (0x0f << 16),
                (0x87) | (0x55 << 8) | (0x74 << 16),
            ],
            col: (0x28) | (0x2c << 8) | (0x5f << 16),
            dstcol: 0,
            lig: 1.15,
            ligs: 0.1,
            distt: 10.0,
            distt2: 0.0,
            rot: 0.0,
            happens: 0,
            rotation: 0,
            lock: 0,
            cycle: 0.0,
        }
    }

    /// Advance the camera orbit and perspective kinematics state machine (`tentacle3d.c:pretty_move`).
    ///
    /// Returns `(dist, dist2, rotangle)`:
    /// - `dist`: smoothed focal distance for [`Grid3d::draw`].
    /// - `dist2`: smoothed Z-offset for [`Grid3d::update`].
    /// - `rotangle`: shortest-arc smoothed Y-rotation angle in `[0, 2*pi)`.
    pub fn pretty_move(&mut self, grandom: &mut GoomRandom) -> (f32, f32, f32) {
        // State machine: `happens > 0` counts down active burst; `lock` enforces cooldown.
        if self.happens > 0 {
            self.happens -= 1;
        } else if self.lock == 0 {
            self.happens = if grandom.irand(200) != 0 {
                0
            } else {
                100 + grandom.irand(60) as i32
            };
            self.lock = self.happens * 3 / 2;
        } else {
            self.lock -= 1;
        }

        // Smoothly pull camera depth offset toward 8.0 during `happens` bursts.
        let tmp2 = if self.happens > 0 { 8.0f32 } else { 0.0f32 };
        self.distt2 = (tmp2 + 15.0 * self.distt2) / 16.0;
        let dist2 = self.distt2;

        // Oscillating focal distance, compressed by 0.6x during `happens` bursts.
        let mut tmp = 30.0 + 256.0 - 90.0 * (1.0 + (self.cycle * 19.0 / 20.0).sin());
        if self.happens > 0 {
            tmp *= 0.6;
        }
        self.distt = (tmp + 3.0 * self.distt) / 4.0;
        let dist = self.distt;

        // Target rotation gently sways around 3*pi/2 when idle, or spins continuously during `happens`.
        let target_rot = if self.happens == 0 {
            std::f32::consts::PI * self.cycle.sin() / 32.0 + 3.0 * std::f32::consts::PI / 2.0
        } else {
            self.rotation = if grandom.irand(500) != 0 {
                self.rotation
            } else {
                grandom.irand(2) as i32
            };
            let mut c = self.cycle;
            if self.rotation != 0 {
                c *= 2.0 * std::f32::consts::PI;
            } else {
                c *= -1.0 * std::f32::consts::PI;
            }
            let two_pi = 2.0 * std::f32::consts::PI;
            c - two_pi * (c / two_pi).floor()
        };

        // Shortest-arc angular IIR interpolation modulo `2*pi` (matching C tentacle3d.c:213 `int abs()`).
        let two_pi = 2.0 * std::f32::consts::PI;
        let diff = ((target_rot - self.rot) as i32).abs();
        let diff_plus = ((target_rot - (self.rot + two_pi)) as i32).abs();
        let diff_minus = ((target_rot - (self.rot - two_pi)) as i32).abs();

        if diff > diff_plus {
            self.rot = (target_rot + 15.0 * (self.rot + two_pi)) / 16.0;
            if self.rot > two_pi {
                self.rot -= two_pi;
            }
        } else if diff > diff_minus {
            self.rot = (target_rot + 15.0 * (self.rot - two_pi)) / 16.0;
            if self.rot < 0.0 {
                self.rot += two_pi;
            }
        } else {
            self.rot = (target_rot + 15.0 * self.rot) / 16.0;
        }
        let rotangle = self.rot;

        (dist, dist2, rotangle)
    }

    /// Authentic double-buffer update and render matching `tentacle3d.c:tentacle_update`.
    ///
    /// Modulates luminance `lig` (fading out when `drawit == false`), evolves `col`
    /// toward `colors[dstcol]`, samples `pcm_data` with the C `ShiftRight` macro's
    /// double-evaluation behavior, updates all 6 [`Grid3d`] meshes, and draws them
    /// into `buf` and `back`.
    pub fn update_and_render_authentic(
        &mut self,
        buf: &mut FrameBuffer,
        back: &mut FrameBuffer,
        pcm_data: &[i16; 512],
        accelvar: f32,
        drawit: bool,
        grandom: &mut GoomRandom,
    ) {
        if !drawit && self.ligs > 0.0 {
            self.ligs = -self.ligs;
        }

        self.lig += self.ligs;

        if self.lig > 1.01 {
            if self.lig > 10.0 || self.lig < 1.1 {
                self.ligs = -self.ligs;
            }

            if self.lig < 6.3 && grandom.irand(30) == 0 {
                self.dstcol = (grandom.irand(4) as usize).min(3);
            }

            self.col = evolute_color(self.col, self.colors[self.dstcol]);

            let color_raw = lighten_color(self.col, self.lig * 2.0 + 2.0);
            let colorlow_raw = lighten_color(self.col, (self.lig / 3.0) + 0.67);

            let [cr, cg, cb, ca] = color_raw.to_le_bytes();
            let [lr, lg, lb, la] = colorlow_raw.to_le_bytes();
            let color = Pixel::from_rgba(cr, cg, cb, ca);
            let colorlow = Pixel::from_rgba(lr, lg, lb, la);

            // Audio amplitude gain clamped at 1.12.
            let mut rapport = 1.0 + 2.0 * (accelvar - 1.0);
            rapport *= 1.2;
            if rapport > 1.12 {
                rapport = 1.12;
            }

            let (dist, dist2, rotangle) = self.pretty_move(grandom);

            let mut vals = [0.0f32; DEFINITION_X];
            for grid in self.grids.iter_mut() {
                for v in vals.iter_mut() {
                    // Replicate C ShiftRight macro double-evaluation side effect:
                    // #define ShiftRight(_x,_s) ((_x<0) ? -(-_x>>_s) : (_x>>_s))
                    // _x is data[0][goom_irand(goomInfo->gRandom,511)]
                    let idx_cond = grandom.irand(511) as usize;
                    let idx_val = grandom.irand(511) as usize;
                    let x = pcm_data[idx_val] as i32;
                    let shifted = if pcm_data[idx_cond] < 0 {
                        -(-x >> 10)
                    } else {
                        x >> 10
                    };
                    *v = (shifted as f32) * rapport;
                }
                grid.update(rotangle, &vals, dist2);
            }

            self.cycle += 0.01;

            for (i, grid) in self.grids.iter().enumerate() {
                grid.draw(i, buf, back, colorlow, color, dist);
            }
        } else {
            // Hidden/faded state: clamp `lig` just above 1.01 and keep kinematics ticking.
            self.lig = 1.05;
            if self.ligs < 0.0 {
                self.ligs = -self.ligs;
            }
            self.pretty_move(grandom);
            self.cycle += 0.1;
            if self.cycle > 1000.0 {
                self.cycle = 0.0;
            }
        }
    }

    /// Backward-compatible single-buffer render wrapper for test harnesses
    /// (converts `f32` samples to `i16` and uses a fresh `GoomRandom::new(42)`).
    pub fn update_and_render(
        &mut self,
        fb: &mut FrameBuffer,
        samples: &[f32; AUDIO_SAMPLE_LEN],
        metrics: &SoundMetrics,
    ) {
        let mut dummy_back = FrameBuffer::new(fb.width(), fb.height());
        let mut pcm_i16 = [0i16; 512];
        for (i, &s) in samples.iter().take(512).enumerate() {
            pcm_i16[i] = (s * 32767.0).clamp(-32768.0, 32767.0) as i16;
        }
        let mut gr = GoomRandom::new(42);
        self.update_and_render_authentic(fb, &mut dummy_back, &pcm_i16, metrics.accel, true, &mut gr);
    }

    /// Backward-compatible double-buffer render wrapper for test harnesses
    /// (converts `f32` samples to `i16` and uses a fresh `GoomRandom::new(42)`).
    pub fn update_and_render_double_buffer(
        &mut self,
        dest: &mut FrameBuffer,
        feedback_src: &mut FrameBuffer,
        samples: &[f32; AUDIO_SAMPLE_LEN],
        metrics: &SoundMetrics,
    ) {
        let mut pcm_i16 = [0i16; 512];
        for (i, &s) in samples.iter().take(512).enumerate() {
            pcm_i16[i] = (s * 32767.0).clamp(-32768.0, 32767.0) as i16;
        }
        let mut gr = GoomRandom::new(42);
        self.update_and_render_authentic(dest, feedback_src, &pcm_i16, metrics.accel, true, &mut gr);
    }
}

impl Default for Tentacles3d {
    /// Returns a [`Tentacles3d`] instance initialized via [`Tentacles3d::new`].
    fn default() -> Self {
        Self::new()
    }
}
