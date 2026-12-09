use crate::audio::sound_state::{SoundMetrics, AUDIO_SAMPLE_LEN};
use crate::draw::draw_line;
use crate::types::{FrameBuffer, GoomRandom, Pixel};
use std::f32::consts::PI;

/// Exact Goom 2k4 logarithmic lighten transfer function (from `lines.c:16-30`).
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

/// Applies logarithmic lightening to RGB components of a pixel (from `lines.c:32-40`).
#[inline(always)]
pub fn lightencolor(col: Pixel, power: f32) -> Pixel {
    let r = lighten(col.r(), power);
    let g = lighten(col.g(), power);
    let b = lighten(col.b(), power);
    Pixel::from_rgba(r, g, b, col.a())
}

/// Goom 2k4 7-color palette modes (from `lines.c:getcouleur`).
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
    Horizontal = 0,
    Vertical = 1,
    Circle = 2,
}

#[derive(Debug, Clone, Copy)]
pub struct Vertex {
    pub x: f32,
    pub y: f32,
    pub angle: f32,
}

impl Default for Vertex {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            angle: 0.0,
        }
    }
}

/// A single Goom oscilloscope line with smooth geometry and color interpolation.
#[derive(Debug, Clone)]
pub struct SingleLine {
    points: [Vertex; AUDIO_SAMPLE_LEN],
    points_target: [Vertex; AUDIO_SAMPLE_LEN],
    mode: LineMode,
    color: Pixel,
    color_target: Pixel,
    amplitude: f32,
    amplitude_target: f32,
    power: f32,
    powinc: f32,
    screen_width: usize,
    screen_height: usize,
}

impl SingleLine {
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

    pub fn resize(&mut self, width: usize, height: usize) {
        self.screen_width = width;
        self.screen_height = height;
        Self::generate_geometry(width, height, self.mode, 0.0, &mut self.points_target);
    }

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

    /// Draws line from 16-bit PCM audio with exact Goom 2k4 C trigonometry and lightening.
    pub fn draw_pcm(&mut self, fb: &mut FrameBuffer, data: &[i16; AUDIO_SAMPLE_LEN]) {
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

        self.update();
    }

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

    /// Draws line from float audio samples ([-1.0, 1.0]).
    pub fn draw(&mut self, fb: &mut FrameBuffer, samples: &[f32; AUDIO_SAMPLE_LEN]) {
        let mut pcm = [0i16; AUDIO_SAMPLE_LEN];
        for i in 0..AUDIO_SAMPLE_LEN {
            pcm[i] = (samples[i] * 32767.0).clamp(-32768.0, 32767.0) as i16;
        }
        self.draw_pcm(fb, &pcm);
    }
}

/// Dual-Channel Stereo Oscilloscope System (faithful port of Goom 2k4's `lines.c`).
/// Powers two independent lines driven by Left and Right stereo audio channels.
pub struct GoomLines {
    pub line1: SingleLine,
    pub line2: SingleLine,
    screen_width: usize,
    screen_height: usize,
    cycle: u32,
    _line_duration: u32,
    _line_mode_timer: i32,
    rng_state: u64,
}

impl GoomLines {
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

    pub fn resize(&mut self, width: usize, height: usize) {
        self.screen_width = width;
        self.screen_height = height;
        self.line1.resize(width, height);
        self.line2.resize(width, height);
    }

    pub fn mode(&self) -> LineMode {
        self.line1.mode
    }

    pub fn switch_mode(&mut self, mode: LineMode, color: Pixel) {
        self.line1.switch_to(mode, 0.0, 1.0, color);
        let color2 = Pixel::from_rgba(255 - color.r(), 255 - color.g(), 255 - color.b(), 255);
        self.line2.switch_to(mode, 0.0, 1.0, color2);
    }

    fn rand_u32(&mut self, max: u32) -> u32 {
        if max == 0 { return 0; }
        self.rng_state = self.rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.rng_state >> 32) as u32) % max
    }

    /// On beat drops or timer expiration, randomly picks new complementary line modes (`choose_a_goom_line`).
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

    /// Renders stereo lines from 16-bit PCM: Left on `line1`, Right on `line2`.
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

    /// Renders stereo lines from 16-bit PCM driven by C Goom's authentic PRNG.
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

    /// Renders stereo lines: Left channel on `line1`, Right channel on `line2`.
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

    /// Fallback for mono compatibility
    pub fn update_and_render(
        &mut self,
        fb: &mut FrameBuffer,
        samples: &[f32; AUDIO_SAMPLE_LEN],
        metrics: &SoundMetrics,
    ) {
        self.update_and_render_stereo(fb, samples, samples, metrics);
    }
}
