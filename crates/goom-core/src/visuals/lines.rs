//! Dual-channel stereo waveform oscilloscope line renderer.
//!
//! This module is a faithful port of Goom 2k4's `lines.c`. It renders two
//! independent, smoothly morphing oscilloscope waveforms (`line1` for Left,
//! `line2` for Right) driven by 512-sample audio buffers (`AUDIO_SAMPLE_LEN`):
//!
//! - **Baseline Morphing (`SingleLine`)**: Each line stores `points` (current)
//!   and `points_target` (goal) across three geometric topologies: `Horizontal`,
//!   `Vertical`, and `Circle`. Every frame, vertices ease `1/40` of the way
//!   toward `points_target`, colors ease `1/64` via `(c1 * 63 + c2) >> 6`, and
//!   amplitude eases `1/100`.
//! - **Normal-Vector Audio Displacement**: Each vertex carries a normal `angle`
//!   (`PI/2` for horizontal, `0` for vertical, radial `2π*i/N` for circle).
//!   16-bit PCM samples (`[-32768, 32767]`) displace each vertex along `(cos(angle),
//!   sin(angle)) / 1000.0 * amplitude`.
//! - **Logarithmic Brightness Pulse (`lighten` / `lightencolor`)**: Line color
//!   intensity is modulated by `val * log10(power) / 2.0`, where `power`
//!   oscillates between `1.1` and `17.5`.

use crate::audio::sound_state::{SoundMetrics, AUDIO_SAMPLE_LEN};
use crate::draw::draw_line;
use crate::types::{FrameBuffer, GoomRandom, Pixel};
use std::f32::consts::PI;

/// Exact Goom 2k4 logarithmic lighten transfer function (from `lines.c:16-30`).
///
/// Scales an 8-bit channel `value` by `log10(power) / 2.0` and clamps to `[0, 255]`.
/// For `power` in `[1.1, 17.5]`, the multiplier ranges from `~0.02` to `~0.62`.
#[inline(always)]
pub fn lighten(value: u8, power: f32) -> u8 {
    let val = value as f32;
    let t = val * power.log10() / 2.0;
    if t > 0.0 {
        let v = t as i32;
        if v > 255 {
            255
        } else if v < 0 {
            0
        } else {
            v as u8
        }
    } else {
        0
    }
}

/// Applies logarithmic lightening to RGB components of a pixel (from `lines.c:32-40`),
/// preserving the original alpha channel.
#[inline(always)]
pub fn lightencolor(col: Pixel, power: f32) -> Pixel {
    let r = lighten(col.r(), power);
    let g = lighten(col.g(), power);
    let b = lighten(col.b(), power);
    Pixel::from_rgba(r, g, b, col.a())
}

/// Goom 2k4 7-color palette modes (from `lines.c:getcouleur`).
///
/// Indices `0..=5` form complementary pairs around `5 - mode` (e.g. `0` Red-Orange
/// pairs with `5` Deep Blue); any other value returns `GML_BLACK` (`(16, 16, 16)`).
pub fn get_c_color(mode: i32) -> Pixel {
    match mode {
        0 => Pixel::from_rgba(230, 120, 18, 255), // GML_RED
        1 => Pixel::from_rgba(252, 120, 18, 255), // GML_ORANGE_J
        2 => Pixel::from_rgba(236, 160, 40, 255), // GML_ORANGE_V
        3 => Pixel::from_rgba(220, 140, 40, 255), // GML_BLEUBLANC
        4 => Pixel::from_rgba(80, 200, 18, 255),  // GML_VERT
        5 => Pixel::from_rgba(80, 30, 250, 255),  // GML_BLEU
        _ => Pixel::from_rgba(16, 16, 16, 255),   // GML_BLACK
    }
}

/// Morphological baseline mode of the waveform oscilloscope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineMode {
    /// Horizontal scanline waveform with vertical audio displacement (`angle = PI / 2`).
    Horizontal = 0,
    /// Vertical column waveform with horizontal audio displacement (`angle = 0.0`).
    Vertical = 1,
    /// Closed circular ring waveform with radial audio displacement (`angle = 2π * i / N`).
    Circle = 2,
}

/// A single baseline vertex on an oscilloscope [`SingleLine`], storing its anchor
/// position and normal displacement angle.
#[derive(Debug, Clone, Copy)]
pub struct Vertex {
    /// Anchor X coordinate in screen pixels.
    pub x: f32,
    /// Anchor Y coordinate in screen pixels.
    pub y: f32,
    /// Normal displacement angle in radians (`cos(angle)` for X, `sin(angle)` for Y).
    pub angle: f32,
}

impl Default for Vertex {
    /// Returns a zero-initialized line vertex at `(0.0, 0.0)` with `0.0` angle.
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            angle: 0.0,
        }
    }
}

/// A single Goom oscilloscope line with smooth geometry, amplitude, and color interpolation.
#[derive(Debug, Clone)]
pub struct SingleLine {
    /// Current interpolated baseline vertices (`AUDIO_SAMPLE_LEN` points).
    points: [Vertex; AUDIO_SAMPLE_LEN],
    /// Target baseline vertices toward which `points` eases by `1/40` per frame.
    points_target: [Vertex; AUDIO_SAMPLE_LEN],
    /// Active geometric topology (`Horizontal`, `Vertical`, or `Circle`).
    mode: LineMode,
    /// Current interpolated RGBA color.
    color: Pixel,
    /// Target RGBA color toward which `color` eases by `1/64` per frame.
    color_target: Pixel,
    /// Current audio displacement scale multiplier.
    amplitude: f32,
    /// Target audio displacement scale multiplier toward which `amplitude` eases by `1/100` per frame.
    amplitude_target: f32,
    /// Current logarithmic brightness parameter (`1.1..=17.5`) passed to [`lightencolor`].
    power: f32,
    /// Per-frame step added to `power` (reverses sign at `1.1` and `17.5`).
    powinc: f32,
    /// Current target framebuffer width in pixels.
    screen_width: usize,
    /// Current target framebuffer height in pixels.
    screen_height: usize,
}

impl SingleLine {
    /// Creates a new [`SingleLine`] initialized to `mode` and `color` for `(width, height)`.
    pub fn new(width: usize, height: usize, mode: LineMode, color: Pixel) -> Self {
        let mut points = [Vertex::default(); AUDIO_SAMPLE_LEN];
        let mut points_target = [Vertex::default(); AUDIO_SAMPLE_LEN];
        Self::generate_geometry(width, height, mode, 0.0, &mut points);
        Self::generate_geometry(width, height, mode, 0.0, &mut points_target);

        Self {
            points,
            points_target,
            mode,
            color,
            color_target: color,
            amplitude: 1.0,
            amplitude_target: 1.0,
            power: 0.0,
            powinc: 0.01,
            screen_width: width,
            screen_height: height,
        }
    }

    /// Updates the stored screen dimensions and regenerates `points_target` for the current `mode`.
    pub fn resize(&mut self, width: usize, height: usize) {
        self.screen_width = width;
        self.screen_height = height;
        Self::generate_geometry(width, height, self.mode, 0.0, &mut self.points_target);
    }

    /// Sets a new target `mode`, geometry `param` (Y/X offset or circle radius; `0.0` uses defaults),
    /// `amplitude`, and `color`, regenerating `points_target` for smooth morphing.
    pub fn switch_to(&mut self, mode: LineMode, param: f32, amplitude: f32, color: Pixel) {
        self.mode = mode;
        self.amplitude_target = amplitude;
        self.color_target = color;
        Self::generate_geometry(
            self.screen_width,
            self.screen_height,
            mode,
            param,
            &mut self.points_target,
        );
    }

    /// Populates `target` with `AUDIO_SAMPLE_LEN` baseline vertices for `mode` within `(rx, ry)`.
    ///
    /// When `param > 0.0`, it overrides the Y baseline (`Horizontal`), X baseline (`Vertical`),
    /// or circle radius (`Circle`); otherwise centered defaults are used.
    fn generate_geometry(
        rx: usize,
        ry: usize,
        mode: LineMode,
        param: f32,
        target: &mut [Vertex; AUDIO_SAMPLE_LEN],
    ) {
        let w = rx as f32;
        let h = ry as f32;

        match mode {
            LineMode::Horizontal => {
                let y_base = if param > 0.0 { param } else { h * 0.5 };
                for (i, v) in target.iter_mut().enumerate() {
                    v.x = (i as f32 * w) / (AUDIO_SAMPLE_LEN - 1) as f32;
                    v.y = y_base;
                    v.angle = PI * 0.5;
                }
            }
            LineMode::Vertical => {
                let x_base = if param > 0.0 { param } else { w * 0.5 };
                for (i, v) in target.iter_mut().enumerate() {
                    v.x = x_base;
                    v.y = (i as f32 * h) / (AUDIO_SAMPLE_LEN - 1) as f32;
                    v.angle = 0.0;
                }
            }
            LineMode::Circle => {
                let cx = w * 0.5;
                let cy = h * 0.5;
                let radius = if param > 0.0 { param } else { (w.min(h) * 0.35).max(10.0) };
                for (i, v) in target.iter_mut().enumerate() {
                    let angle = 2.0 * PI * (i as f32) / (AUDIO_SAMPLE_LEN as f32);
                    v.x = cx + radius * angle.cos();
                    v.y = cy + radius * angle.sin();
                    v.angle = angle;
                }
            }
        }
    }

    /// Advances geometry (`1/40`), color (`1/64`), amplitude (`1/100`), and deterministic
    /// brightness pulse (`power` in `[1.1, 17.5]`, `powinc = ±0.05`) by one frame.
    pub fn update(&mut self) {
        // 1/40th smooth step towards target geometry (exact Goom 2k4 rate)
        for (cur, target) in self.points.iter_mut().zip(&self.points_target) {
            cur.x = (target.x + 39.0 * cur.x) / 40.0;
            cur.y = (target.y + 39.0 * cur.y) / 40.0;
            cur.angle = (target.angle + 39.0 * cur.angle) / 40.0;
        }

        // Color interpolation matching C lines.c: `(cc1 * 63 + cc2) >> 6`
        let b1 = self.color.to_bytes();
        let b2 = self.color_target.to_bytes();
        let r = ((b1[0] as u16 * 63 + b2[0] as u16) >> 6) as u8;
        let g = ((b1[1] as u16 * 63 + b2[1] as u16) >> 6) as u8;
        let b = ((b1[2] as u16 * 63 + b2[2] as u16) >> 6) as u8;
        let a = ((b1[3] as u16 * 63 + b2[3] as u16) >> 6) as u8;
        self.color = Pixel::from_rgba(r, g, b, a);

        self.amplitude = (self.amplitude * 99.0 + self.amplitude_target) / 100.0;

        self.power += self.powinc;
        if self.power < 1.1 {
            self.power = 1.1;
            self.powinc = 0.05;
        } else if self.power > 17.5 {
            self.power = 17.5;
            self.powinc = -0.05;
        }
    }

    /// Advances geometry, color, amplitude, and randomized brightness pulse (`powinc`
    /// sampled via `grandom` at bounce boundaries `1.1` and `17.5`) by one frame.
    pub fn update_with_rand(&mut self, grandom: &mut GoomRandom) {
        // 1/40th smooth step towards target geometry (exact Goom 2k4 rate)
        for (cur, target) in self.points.iter_mut().zip(&self.points_target) {
            cur.x = (target.x + 39.0 * cur.x) / 40.0;
            cur.y = (target.y + 39.0 * cur.y) / 40.0;
            cur.angle = (target.angle + 39.0 * cur.angle) / 40.0;
        }

        // Color interpolation matching C lines.c: `(cc1 * 63 + cc2) >> 6`
        let b1 = self.color.to_bytes();
        let b2 = self.color_target.to_bytes();
        let r = ((b1[0] as u16 * 63 + b2[0] as u16) >> 6) as u8;
        let g = ((b1[1] as u16 * 63 + b2[1] as u16) >> 6) as u8;
        let b = ((b1[2] as u16 * 63 + b2[2] as u16) >> 6) as u8;
        let a = ((b1[3] as u16 * 63 + b2[3] as u16) >> 6) as u8;
        self.color = Pixel::from_rgba(r, g, b, a);

        self.amplitude = (self.amplitude * 99.0 + self.amplitude_target) / 100.0;

        self.power += self.powinc;
        if self.power < 1.1 {
            self.power = 1.1;
            self.powinc = (grandom.irand(20) as f32 + 10.0) / 300.0;
        } else if self.power > 17.5 {
            self.power = 17.5;
            self.powinc = -((grandom.irand(20) as f32 + 10.0) / 300.0);
        }
    }

    /// Draws line from 16-bit PCM audio with exact Goom 2k4 C trigonometry and lightening,
    /// then calls [`SingleLine::update`].
    pub fn draw_pcm(&mut self, fb: &mut FrameBuffer, data: &[i16; AUDIO_SAMPLE_LEN]) {
        let active_color = lightencolor(self.color, self.power);
        let pt0 = &self.points[0];
        // Scale 16-bit PCM (`±32768`) by `1/1000` along the vertex normal (`±32.7` px at `amplitude = 1.0`).
        let cosa0 = pt0.angle.cos() / 1000.0;
        let sina0 = pt0.angle.sin() / 1000.0;
        let mut x1 = (pt0.x + cosa0 * self.amplitude * (data[0] as f32)) as i32;
        let mut y1 = (pt0.y + sina0 * self.amplitude * (data[0] as f32)) as i32;

        for i in 1..AUDIO_SAMPLE_LEN {
            let pt = &self.points[i];
            let cosa = pt.angle.cos() / 1000.0;
            let sina = pt.angle.sin() / 1000.0;
            let x2 = (pt.x + cosa * self.amplitude * (data[i] as f32)) as i32;
            let y2 = (pt.y + sina * self.amplitude * (data[i] as f32)) as i32;

            draw_line(fb, x1, y1, x2, y2, active_color);
            x1 = x2;
            y1 = y2;
        }

        // Close the loop between the last and first sample in Circle mode.
        if self.mode == LineMode::Circle {
            let first_x = (pt0.x + cosa0 * self.amplitude * (data[0] as f32)) as i32;
            let first_y = (pt0.y + sina0 * self.amplitude * (data[0] as f32)) as i32;
            draw_line(fb, x1, y1, first_x, first_y, active_color);
        }

        self.update();
    }

    /// Draws line from 16-bit PCM audio and advances state via [`SingleLine::update_with_rand`].
    pub fn draw_pcm_with_rand(
        &mut self,
        fb: &mut FrameBuffer,
        data: &[i16; AUDIO_SAMPLE_LEN],
        grandom: &mut GoomRandom,
    ) {
        let active_color = lightencolor(self.color, self.power);
        let pt0 = &self.points[0];
        let cosa0 = pt0.angle.cos() / 1000.0;
        let sina0 = pt0.angle.sin() / 1000.0;
        let mut x1 = (pt0.x + cosa0 * self.amplitude * (data[0] as f32)) as i32;
        let mut y1 = (pt0.y + sina0 * self.amplitude * (data[0] as f32)) as i32;

        for i in 1..AUDIO_SAMPLE_LEN {
            let pt = &self.points[i];
            let cosa = pt.angle.cos() / 1000.0;
            let sina = pt.angle.sin() / 1000.0;
            let x2 = (pt.x + cosa * self.amplitude * (data[i] as f32)) as i32;
            let y2 = (pt.y + sina * self.amplitude * (data[i] as f32)) as i32;

            draw_line(fb, x1, y1, x2, y2, active_color);
            x1 = x2;
            y1 = y2;
        }

        if self.mode == LineMode::Circle {
            let first_x = (pt0.x + cosa0 * self.amplitude * (data[0] as f32)) as i32;
            let first_y = (pt0.y + sina0 * self.amplitude * (data[0] as f32)) as i32;
            draw_line(fb, x1, y1, first_x, first_y, active_color);
        }

        self.update_with_rand(grandom);
    }

    /// Draws line from normalized float audio samples (`[-1.0, 1.0]`) by converting to 16-bit PCM.
    pub fn draw(&mut self, fb: &mut FrameBuffer, samples: &[f32; AUDIO_SAMPLE_LEN]) {
        let mut pcm = [0i16; AUDIO_SAMPLE_LEN];
        for i in 0..AUDIO_SAMPLE_LEN {
            pcm[i] = (samples[i] * 32767.0).clamp(-32768.0, 32767.0) as i16;
        }
        self.draw_pcm(fb, &pcm);
    }
}

/// Dual-Channel Stereo Oscilloscope System (faithful port of Goom 2k4's `lines.c`).
///
/// Powers two independent lines driven by Left and Right stereo audio channels.
pub struct GoomLines {
    /// Left-channel oscilloscope line.
    pub line1: SingleLine,
    /// Right-channel oscilloscope line.
    pub line2: SingleLine,
    /// Current framebuffer width in pixels.
    screen_width: usize,
    /// Current framebuffer height in pixels.
    screen_height: usize,
    /// Frame counter used for periodic random line-mode transitions.
    cycle: u32,
    /// Reserved duration parameter for line mode timing.
    _line_duration: u32,
    /// Reserved countdown timer for line mode switching.
    _line_mode_timer: i32,
    /// Internal 64-bit LCG state for [`GoomLines::rand_u32`].
    rng_state: u64,
}

impl GoomLines {
    /// Creates a new [`GoomLines`] stereo oscilloscope for `(width, height)` in `Horizontal` mode.
    pub fn new(width: usize, height: usize) -> Self {
        let color1 = get_c_color(0); // GML_RED (Left)
        let color2 = get_c_color(5); // GML_BLEU (Right)

        Self {
            line1: SingleLine::new(width, height, LineMode::Horizontal, color1),
            line2: SingleLine::new(width, height, LineMode::Horizontal, color2),
            screen_width: width,
            screen_height: height,
            cycle: 0,
            _line_duration: 120,
            _line_mode_timer: 120,
            rng_state: 0x9371984251,
        }
    }

    /// Resizes both stereo lines to `(width, height)`.
    pub fn resize(&mut self, width: usize, height: usize) {
        self.screen_width = width;
        self.screen_height = height;
        self.line1.resize(width, height);
        self.line2.resize(width, height);
    }

    /// Returns the active [`LineMode`] of the primary oscilloscope line (`line1`).
    pub fn mode(&self) -> LineMode {
        self.line1.mode
    }

    /// Manually switches both lines to `mode`, assigning `color` to `line1` and its
    /// RGB inverse (`255 - c`) to `line2`.
    pub fn switch_mode(&mut self, mode: LineMode, color: Pixel) {
        self.line1.switch_to(mode, 0.0, 1.0, color);
        let color2 = Pixel::from_rgba(255 - color.r(), 255 - color.g(), 255 - color.b(), 255);
        self.line2.switch_to(mode, 0.0, 1.0, color2);
    }

    /// Advances the internal 64-bit LCG and returns a pseudo-random `u32` in `0..max`.
    fn rand_u32(&mut self, max: u32) -> u32 {
        if max == 0 { return 0; }
        self.rng_state = self.rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.rng_state >> 32) as u32) % max
    }

    /// On beat drops or timer expiration, randomly picks new complementary line modes (`choose_a_goom_line`).
    ///
    /// When `is_goom` is true, both lines are centered (or nested concentric circles) with
    /// boosted amplitude (`1.5`–`1.8`); otherwise they are split to symmetric `1/7` and `6/7`
    /// screen offsets with `amplitude = 1.0`.
    pub fn choose_a_goom_line(&mut self, is_goom: bool) {
        let mode_id = self.rand_u32(3);
        let mode = match mode_id {
            0 => LineMode::Circle,
            1 => LineMode::Horizontal,
            _ => LineMode::Vertical,
        };

        let h = self.screen_height as f32;
        let w = self.screen_width as f32;

        let (param1, param2, amp) = match mode {
            LineMode::Circle => {
                if is_goom {
                    (h * 0.40, h * 0.25, 1.5)
                } else {
                    (h / 3.0, h / 3.0, 1.0)
                }
            }
            LineMode::Horizontal => {
                if is_goom {
                    (h * 0.5, h * 0.5, 1.8)
                } else {
                    (h / 7.0, 6.0 * h / 7.0, 1.0)
                }
            }
            LineMode::Vertical => {
                if is_goom {
                    (w * 0.5, w * 0.5, 1.5)
                } else {
                    (w / 7.0, 6.0 * w / 7.0, 1.0)
                }
            }
        };

        let color_idx = (self.rand_u32(6)) as i32;
        let c1 = get_c_color(color_idx);
        let c2 = get_c_color(5 - color_idx); // Exact Goom 2k4 complementary color

        self.line1.switch_to(mode, param1, amp, c1);
        self.line2.switch_to(mode, param2, amp, c2);
    }

    /// Renders stereo lines from 16-bit PCM: Left on `line1`, Right on `line2`,
    /// triggering [`GoomLines::choose_a_goom_line`] on beats or every 120-frame interval.
    pub fn update_and_render_stereo_pcm(
        &mut self,
        fb: &mut FrameBuffer,
        left: &[i16; AUDIO_SAMPLE_LEN],
        right: &[i16; AUDIO_SAMPLE_LEN],
        metrics: &SoundMetrics,
    ) {
        self.cycle = self.cycle.wrapping_add(1);

        if metrics.is_goom || (self.cycle % 120 == 0 && self.rand_u32(4) == 0) {
            self.choose_a_goom_line(metrics.is_goom);
        }

        self.line1.draw_pcm(fb, left);
        self.line2.draw_pcm(fb, right);
    }

    /// Renders stereo lines from 16-bit PCM driven by C Goom's authentic PRNG (`grandom`),
    /// synchronizing `line2.power` to `line1.power` before drawing.
    pub fn update_and_render_stereo_pcm_with_rand(
        &mut self,
        fb: &mut FrameBuffer,
        left: &[i16; AUDIO_SAMPLE_LEN],
        right: &[i16; AUDIO_SAMPLE_LEN],
        grandom: &mut GoomRandom,
    ) {
        self.line2.power = self.line1.power;
        self.line1.draw_pcm_with_rand(fb, left, grandom);
        self.line2.draw_pcm_with_rand(fb, right, grandom);
    }

    /// Renders stereo lines from float samples (`[-1.0, 1.0]`): Left channel on `line1`,
    /// Right channel on `line2`.
    pub fn update_and_render_stereo(
        &mut self,
        fb: &mut FrameBuffer,
        left: &[f32; AUDIO_SAMPLE_LEN],
        right: &[f32; AUDIO_SAMPLE_LEN],
        metrics: &SoundMetrics,
    ) {
        self.cycle = self.cycle.wrapping_add(1);

        if metrics.is_goom || (self.cycle % 120 == 0 && self.rand_u32(4) == 0) {
            self.choose_a_goom_line(metrics.is_goom);
        }

        self.line1.draw(fb, left);
        self.line2.draw(fb, right);
    }

    /// Fallback for mono compatibility; routes `samples` to both Left and Right lines.
    pub fn update_and_render(
        &mut self,
        fb: &mut FrameBuffer,
        samples: &[f32; AUDIO_SAMPLE_LEN],
        metrics: &SoundMetrics,
    ) {
        self.update_and_render_stereo(fb, samples, samples, metrics);
    }
}
