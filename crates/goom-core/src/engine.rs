//! Core Goom 2k4 visualization engine and double-buffered frame pipeline.
//!
//! # Frame Pipeline & Buffer Flow
//! [`GoomEngine`] maintains three [`FrameBuffer`]s:
//! - `buf_src`: Accumulates foreground/feedback layers from the previous frame (`p1` in C Goom).
//! - `buf_dst`: Receives the bilinearly zoomed & warped `buf_src` plus new lines/tentacles (`p2`).
//! - `buf_out`: Final display output produced by `ConvolveFx` reading `buf_src`.
//!
//! Each frame in `render_internal` executes 12 ordered stages:
//! 1. **IFS Fractal Lifecycle**: Updates `decay_ifs`/`recay_ifs`/`ifs_incr` and draws IFS points into `buf_src`.
//! 2. **Orbiting Harmonic Crosses (`pointFilter`)**: Draws 5 Lissajous-like colored crosses into `buf_src`.
//! 3. **Dynamic Zoom Mode Switching**: On beats or after `TIME_BTW_CHG` (300) frames, probabilistically
//!    selects a vector-field warp (`WAVE_MODE`, `CRYSTAL_BALL_MODE`, `AMULETTE_MODE`, etc.).
//! 4. **8-State Machine & Camera/Plane Transitions**: When `lockvar == 0` on a beat, selects a new
//!    [`GoomState`] from `0..510`, updates zoom speed `vitesse`, camera center `(middle_x, middle_y)`,
//!    plane skew `(h_plane_effect, v_plane_effect)`, and `noisify`.
//! 5. **Zoom Config Morphing**: Computes `switch_incr` and notifies `FeedbackFilter::update_zoom_config`.
//! 6. **4-Tap Bilinear Zoom (`c_zoom`)**: Zeros the 4 corner pixels of `buf_src` and warps `buf_src` -> `buf_dst`.
//! 7. **3D Perspective Tentacles**: Updates and renders double-buffered ribbons across `buf_dst` and `buf_src`.
//! 8. **Starfield & Fireworks**: Updates and renders particle bursts onto `buf_src`.
//! 9. **Stereo Oscilloscope Lines**: Updates line mode/colors and draws stereo waveforms onto `buf_dst`.
//! 10. **Convolve FX**: Applies beat-reactive flash/convolution from `buf_src` into `buf_out`.
//! 11. **Spectrum Overlay (optional)**: Draws 6-band frequency glow discs when `show_spectrum_bars` is set.
//! 12. **Buffer Swap**: Swaps `buf_src` and `buf_dst` and increments `cycle`.

use crate::audio::{AudioProcessor, SoundMetrics, SpectrumData, NUM_BANDS};
use crate::draw::draw_disc;
use crate::types::{FrameBuffer, GlibcRandom, GoomRandom, Pixel};
use crate::visuals::{
    feedback::{
        AMULETTE_MODE, CRYSTAL_BALL_MODE, HYPERCOS1_MODE, HYPERCOS2_MODE, NORMAL_MODE,
        SCRUNCH_MODE, SPEEDWAY_MODE, WATER_MODE, WAVE_MODE, YONLY_MODE, ZoomFilterConfig,
    },
    lines::{get_c_color, LineMode},
    FeedbackFilter, GoomLines, IfsFractal, SceneMode, SceneSequencer, Starfield,
    Tentacles3d, WaterDistortion, ConvolveFx,
};

/// Goom 2k4 visual state configuration (from `goom_plugin_info.h`).
///
/// Each of the 8 entries in [`GOOM_STATES`] enables a specific combination of visual layers
/// and owns a contiguous sub-range `[rangemin, rangemax]` within `[0, 510]` for weighted
/// random state selection.
#[derive(Debug, Clone, Copy)]
pub struct GoomState {
    /// Whether the IFS fractal flame layer is active in this state.
    pub draw_ifs: bool,
    /// Whether the orbiting harmonic crosses (`draw_point_filter`) are drawn.
    pub draw_points: bool,
    /// Whether the 3D perspective tentacles are visibly rendered (physics still updates every frame).
    pub draw_tentacle: bool,
    /// Whether the stereo oscilloscope lines are allowed to trigger/appear.
    pub draw_scope: bool,
    /// Scope distance parameter (preserved from C `goom_plugin_info.h`).
    pub far_scope: i32,
    /// Inclusive lower bound in `[0, 510]` for random state selection.
    pub rangemin: i32,
    /// Inclusive upper bound in `[0, 510]` for random state selection.
    pub rangemax: i32,
}

/// The 8 authentic Goom 2k4 internal states (from `plugin_info.c:125`).
///
/// Their `[rangemin, rangemax]` intervals partition `0..=510`, giving each state a
/// probability proportional to its interval width (e.g. state 0 has width 101/511).
pub const GOOM_STATES: [GoomState; 8] = [
    GoomState { draw_ifs: true,  draw_points: false, draw_tentacle: false, draw_scope: true,  far_scope: 4, rangemin: 0,   rangemax: 100 },
    GoomState { draw_ifs: true,  draw_points: false, draw_tentacle: false, draw_scope: false, far_scope: 1, rangemin: 101, rangemax: 140 },
    GoomState { draw_ifs: true,  draw_points: false, draw_tentacle: false, draw_scope: true,  far_scope: 2, rangemin: 141, rangemax: 200 },
    GoomState { draw_ifs: false, draw_points: true,  draw_tentacle: false, draw_scope: true,  far_scope: 2, rangemin: 201, rangemax: 260 },
    GoomState { draw_ifs: false, draw_points: true,  draw_tentacle: false, draw_scope: true,  far_scope: 0, rangemin: 261, rangemax: 330 },
    GoomState { draw_ifs: false, draw_points: true,  draw_tentacle: true,  draw_scope: true,  far_scope: 4, rangemin: 331, rangemax: 400 },
    GoomState { draw_ifs: false, draw_points: false, draw_tentacle: true,  draw_scope: false, far_scope: 5, rangemin: 401, rangemax: 450 },
    GoomState { draw_ifs: false, draw_points: false, draw_tentacle: true,  draw_scope: true,  far_scope: 1, rangemin: 451, rangemax: 510 },
];

/// Neutral zoom speed (`128`) where the zoom filter neither zooms in (`< 128`) nor out (`> 128`).
const STOP_SPEED: i32 = 128;
/// Maximum frames without a zoom config change before a mode switch is eligible even without a beat.
const TIME_BTW_CHG: i32 = 300;

/// Full Goom visualizer pipeline engine faithfully reproducing Goom 2k4's organic visual tapestry.
///
/// Features:
/// - 8-State Goom State Machine (`GoomState states[8]` spanning ranges `0..510`).
/// - 4-Tap Subpixel Fixed-Point Bilinear Grid Interpolation (`c_zoom`).
/// - Continuous Non-Linear Vector Field Morphing (`zoomVector`: Amulet, Crystal Ball, Waves, Speedway, Hypercos).
/// - Orbiting Harmonic Crosses (`pointFilter`) that spiral into psychedelic vortex rings.
/// - Double-Buffered 3D Perspective Ribbons (`Tentacles3d`) leaving glowing motion-blur trails.
/// - Dual-Channel Stereo Oscilloscope Lines (`GoomLines`) waving in complementary colors.
/// - Explosive Starfield & Fireworks (`Starfield`).
/// - Authentic Beat-reactive Flash Lighting (`convolve_fx`).
/// - Zero heap allocation during render loop.
pub struct GoomEngine {
    /// Audio input processor (PCM/float conversion, beat state machine, FFT spectrum).
    pub audio: AudioProcessor,
    /// Primary feedback source buffer (`p1` in C Goom); swapped with `buf_dst` at frame end.
    buf_src: FrameBuffer,
    /// Primary feedback destination buffer (`p2` in C Goom); receives zoomed `buf_src`.
    buf_dst: FrameBuffer,
    /// Final output framebuffer written by `ConvolveFx` and returned by render calls.
    buf_out: FrameBuffer,
    /// Bilinear zoom & non-linear vector-field feedback filter.
    pub feedback: FeedbackFilter,
    /// Dual-channel stereo oscilloscope line renderer.
    pub lines: GoomLines,
    /// Beat-reactive starfield and firework particle system.
    pub stars: Starfield,
    /// Double-buffered 3D perspective ribbon tentacles.
    pub tentacles: Tentacles3d,
    /// Iterated Function System (IFS) fractal flame renderer.
    pub ifs: IfsFractal,
    /// Post-process convolution & beat-flash lighting effect.
    pub convolve: ConvolveFx,
    /// Sinusoidal water ripple distortion effect.
    pub water: WaterDistortion,
    /// High-level scene preset sequencer.
    pub sequencer: SceneSequencer,
    /// Audio analysis metrics from the most recently rendered frame.
    pub last_metrics: SoundMetrics,
    /// FFT spectrum data from the most recently rendered frame.
    last_spectrum: SpectrumData,
    /// Enables the 6-band frequency glow dots overlay when `true`.
    pub show_spectrum_bars: bool,
    /// Current framebuffer width in pixels.
    width: usize,
    /// Current framebuffer height in pixels.
    height: usize,
    /// Monotonic frame counter incremented at the end of each rendered frame.
    pub cycle: u64,
    /// Deterministic 65,536-entry table PRNG matching C `goom_random`.
    pub grandom: GoomRandom,

    // Goom 2k4 internal state machine
    /// Index into [`GOOM_STATES`] (`0..8`); initialized to `6` matching C `curGState = &(states[6])`.
    pub cur_state_idx: usize,
    /// Last rolled state-selection value in `[0, 510]`.
    pub state_selection_rnd: i32,
    /// Cooldown counter preventing rapid consecutive state-machine re-rolls.
    pub state_selection_blocker: i32,
    /// Frame lock counter preventing zoom/state changes while > 0.
    pub lockvar: i32,
    /// Counter of Goom beats processed while unlocked (reset on calm music brake).
    pub goomvar: u32,
    /// Phase accumulator driving `draw_point_filter` Lissajous orbits.
    pub loopvar: u32,
    /// Bitmask/counter controlling temporary oscilloscope line blanking (`0xf000` flag).
    pub stop_lines: i32,
    /// Number of IFS fractal iterations/points per frame (`<= 0` disables IFS).
    pub ifs_incr: i32,
    /// Countdown timer fading out the IFS fractal when leaving an IFS-enabled state.
    pub decay_ifs: i32,
    /// Countdown timer ramping up the IFS fractal when entering an IFS-enabled state.
    pub recay_ifs: i32,
    /// Current zoom speed (`128` = stopped, `< 128` = zoom in, `> 128` = zoom out).
    pub vitesse: i32,
    /// Previous `vitesse` used to scale `switch_incr` morphing speed on config changes.
    pub previous_zoom_speed: i32,
    /// Frames elapsed since the last zoom configuration change.
    pub cycles_since_last_change: i32,
    /// Default duration parameter for oscilloscope line visibility (`80`).
    pub draw_lines_duration: i32,
    /// Active countdown/state for oscilloscope line rendering (`0` = hidden except on beats).
    pub line_mode: i32,
    /// Flash intensity factor (retained for engine state).
    pub flash_factor: f32,
    /// Active zoom vector-field mode constant (e.g. `NORMAL_MODE`, `WAVE_MODE`, `AMULETTE_MODE`).
    pub zoom_mode: u8,
    /// Persistent zoom morph step increment (`switchIncr` in C `PluginInfo`).
    pub switch_incr: i32,
    /// Persistent zoom morph multiplier (`switchMult` in C `PluginInfo`).
    pub switch_mult: f32,
    /// Libc-equivalent PRNG used for `goom_core.c:369` (`rand() % 5`) without desyncing `grandom`.
    libc_rng: GlibcRandom,
}

impl GoomEngine {
    /// Create a new `GoomEngine` initialized to the given resolution and sample rate (default seed `42`).
    pub fn new(width: usize, height: usize, sample_rate: f32) -> Self {
        Self::new_with_seed(width, height, sample_rate, 42)
    }

    /// Create a new `GoomEngine` with an explicit PRNG seed matching C `goom_random_init`.
    pub fn new_with_seed(width: usize, height: usize, sample_rate: f32, seed: i32) -> Self {
        let audio = AudioProcessor::new(sample_rate);
        let buf_src = FrameBuffer::new(width, height);
        let buf_dst = FrameBuffer::new(width, height);
        let buf_out = FrameBuffer::new(width, height);
        let feedback = FeedbackFilter::new_with_seed(width, height, seed as u32);
        let lines = GoomLines::new(width, height);
        let stars = Starfield::new(width, height);
        let tentacles = Tentacles3d::new();
        let ifs = IfsFractal::new();
        let water = WaterDistortion::new(width, height);
        let sequencer = SceneSequencer::new();

        let initial_metrics = SoundMetrics {
            volume: 0.0,
            rms: 0.0,
            accel: 0.0,
            speed: 0.0,
            is_goom: false,
            is_big_goom: false,
            goom_power: 0.0,
            time_since_last_goom: 0,
            time_since_last_big_goom: 0,
            goom_limit: 1.0,
        };

        let initial_spectrum = SpectrumData {
            raw_bins: Vec::new(),
            bands: [0.0; NUM_BANDS],
        };

        let grandom = GoomRandom::new(seed);

        Self {
            audio,
            buf_src,
            buf_dst,
            buf_out,
            feedback,
            lines,
            stars,
            tentacles,
            ifs,
            convolve: ConvolveFx::new(height),
            water,
            sequencer,
            last_metrics: initial_metrics,
            last_spectrum: initial_spectrum,
            show_spectrum_bars: false,
            width,
            height,
            cycle: 0,
            grandom,

            // Start in state 6 matching C Goom: `curGState = &(states[6])`
            cur_state_idx: 6,
            state_selection_rnd: 0,
            state_selection_blocker: 0,
            lockvar: 0,
            goomvar: 0,
            loopvar: 0,
            stop_lines: 0,
            ifs_incr: 1,
            decay_ifs: 0,
            recay_ifs: 0,
            vitesse: 127,
            previous_zoom_speed: STOP_SPEED,
            cycles_since_last_change: 0,
            draw_lines_duration: 80,
            line_mode: 80,
            flash_factor: 0.0,
            zoom_mode: NORMAL_MODE,
            switch_incr: 0x7f,
            switch_mult: 1.0,
            libc_rng: GlibcRandom::new(seed as u32),
        }
    }

    /// Resize framebuffer and all internal visual buffers to `width x height`.
    pub fn resize(&mut self, width: usize, height: usize) {
        if self.width == width && self.height == height {
            return;
        }
        self.width = width;
        self.height = height;
        self.buf_src.resize(width, height);
        self.buf_dst.resize(width, height);
        self.buf_out.resize(width, height);
        self.feedback.resize(width, height);
        self.lines.resize(width, height);
        self.stars.resize(width, height);
        self.water.resize(width, height);
        self.convolve.compute_tables(height);
    }

    /// Return the current render width in pixels.
    #[inline(always)]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Return the current render height in pixels.
    #[inline(always)]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Return the final output [`FrameBuffer`] (`buf_out`).
    #[inline(always)]
    pub fn framebuffer(&self) -> &FrameBuffer {
        &self.buf_out
    }

    /// Return the internal feedback source [`FrameBuffer`] (`buf_src`).
    #[inline(always)]
    pub fn buf_src(&self) -> &FrameBuffer {
        &self.buf_src
    }

    /// Return the internal feedback destination [`FrameBuffer`] (`buf_dst`).
    #[inline(always)]
    pub fn buf_dst(&self) -> &FrameBuffer {
        &self.buf_dst
    }

    /// Return the [`SoundMetrics`] from the most recent frame.
    #[inline(always)]
    pub fn metrics(&self) -> &SoundMetrics {
        &self.last_metrics
    }

    /// Return the [`SpectrumData`] from the most recent frame.
    #[inline(always)]
    pub fn spectrum(&self) -> &SpectrumData {
        &self.last_spectrum
    }

    /// Return the currently active [`GoomState`] from [`GOOM_STATES`].
    #[inline(always)]
    pub fn current_state(&self) -> &GoomState {
        &GOOM_STATES[self.cur_state_idx]
    }

    /// Return the current high-level [`SceneMode`] from the scene sequencer.
    #[inline(always)]
    pub fn current_scene(&self) -> SceneMode {
        self.sequencer.current_scene()
    }

    /// Switch the scene sequencer to `scene` and update the feedback zoom mode accordingly.
    #[inline(always)]
    pub fn set_scene(&mut self, scene: SceneMode) {
        self.sequencer.set_scene(scene);
        match scene {
            SceneMode::NeonHighway => self.feedback.switch_mode(NORMAL_MODE, 0.4),
            SceneMode::CyberTentacles => self.feedback.switch_mode(WAVE_MODE, 0.5),
            SceneMode::MysticIFS => self.feedback.switch_mode(AMULETTE_MODE, 0.6),
            SceneMode::Hyperspace => self.feedback.switch_mode(SPEEDWAY_MODE, 0.8),
        }
    }

    /// Enable or disable automatic scene cycling in the [`SceneSequencer`].
    #[inline(always)]
    pub fn set_auto_cycle(&mut self, enabled: bool) {
        self.sequencer.set_auto_cycle(enabled);
    }

    /// Generate a deterministic pseudo-random `u32` in `[0, max)` using `self.grandom`.
    #[inline(always)]
    pub fn rand_u32(&mut self, max: u32) -> u32 {
        if max == 0 {
            return 0;
        }
        let clamped = (max as u64).min(i32::MAX as u64) as i32;
        self.grandom.irand(clamped) as u32
    }

    /// Chooses a new oscilloscope line mode matching C `choose_a_goom_line` (`goom_core.c:778`).
    ///
    /// Returns `(param1, param2, couleur, mode, amplitude)` where:
    /// - `mode`: `0` = `GML_CIRCLE`, `1` = `GML_HLINE`, `2` = `GML_VLINE`.
    /// - `param1` / `param2`: Radius (circle) or Y/X offset (H/V line) for lines 1 and 2.
    /// - `couleur`: Palette index `0..6` passed to `get_c_color`.
    /// - `amplitude`: Waveform displacement multiplier.
    pub fn choose_a_goom_line_c(&mut self, far: bool) -> (f32, f32, i32, usize, f32) {
        let mode = self.grandom.irand(3) as usize;
        let mut amplitude = 1.0f32;
        let param1;
        let param2;
        let h = self.height as f32;
        let w = self.width as f32;

        match mode {
            0 => { // GML_CIRCLE
                if far {
                    param1 = 0.47;
                    param2 = 0.47;
                    amplitude = 0.8;
                } else if self.grandom.irand(3) == 0 {
                    param1 = 0.0;
                    param2 = 0.0;
                    amplitude = 3.0;
                } else if self.grandom.irand(2) != 0 {
                    param1 = 0.40 * h;
                    param2 = 0.22 * h;
                } else {
                    param1 = h * 0.35;
                    param2 = h * 0.35;
                }
            }
            1 => { // GML_HLINE
                let r = self.grandom.irand(4);
                if r != 0 || far {
                    param1 = h / 7.0;
                    param2 = 6.0 * h / 7.0;
                } else {
                    param1 = h / 2.0;
                    param2 = h / 2.0;
                    amplitude = 2.0;
                }
            }
            _ => { // GML_VLINE
                let r = self.grandom.irand(3);
                if r != 0 || far {
                    param1 = w / 7.0;
                    param2 = 6.0 * w / 7.0;
                } else {
                    param1 = w / 2.0;
                    param2 = w / 2.0;
                    amplitude = 1.5;
                }
            }
        }

        let couleur = self.grandom.irand(6);
        (param1, param2, couleur, mode, amplitude)
    }

    /// Feed normalized float audio (`[-1.0, 1.0]`) and render a single frame into `buf_out`.
    pub fn render_frame_f32(&mut self, samples: &[f32], channels: usize) -> &FrameBuffer {
        let (metrics, spectrum) = self.audio.process_f32(samples, channels);
        self.last_metrics = metrics;
        self.last_spectrum = spectrum;
        self.render_internal();
        &self.buf_out
    }

    /// Feed 16-bit PCM audio (CD / Kodi format) and render a single frame into `buf_out`.
    pub fn render_frame_i16(&mut self, samples: &[i16], channels: usize) -> &FrameBuffer {
        let (metrics, spectrum) = self.audio.process_i16(samples, channels);
        self.last_metrics = metrics;
        self.last_spectrum = spectrum;
        self.render_internal();
        &self.buf_out
    }

    /// Feed raw dual-channel 16-bit PCM (exact C Goom `gint16 data[2][512]`) and render a single frame.
    pub fn render_frame_c_pcm(&mut self, data: &[[i16; 512]; 2]) -> &FrameBuffer {
        let (metrics, spectrum) = self.audio.process_c_pcm(data);
        self.last_metrics = metrics;
        self.last_spectrum = spectrum;
        self.render_internal();
        &self.buf_out
    }

    /// Exact Goom 2k4 `pointFilter` (from `filters.c:753`):
    /// Draws a 5-pixel `+` cross star with colored arms (`c`) and a pure white center pixel.
    ///
    /// Position follows a Lissajous orbit centered at `(w/2, h/2)`:
    /// `x = w/2 + t1 * cos(cycle / t3)`, `y = h/2 + t2 * sin(cycle / t4)`.
    fn draw_point_filter(
        fb: &mut FrameBuffer,
        c: Pixel,
        w: usize,
        h: usize,
        t1: f32,
        t2: f32,
        t3: f32,
        t4: f32,
        cycle: u32,
    ) {
        let fcycle = cycle as f32;
        let x = (w as i32 / 2) + ((t1 * (fcycle / t3).cos()) as i32);
        let y = (h as i32 / 2) + ((t2 * (fcycle / t4).sin()) as i32);

        if x > 1 && y > 1 && x < (w as i32 - 2) && y < (h as i32 - 2) {
            let ux = x as usize;
            let uy = y as usize;
            let white = Pixel::WHITE;

            fb.set(ux + 1, uy, c);
            fb.set(ux, uy + 1, c);
            fb.set(ux + 1, uy + 1, white);
            fb.set(ux + 2, uy + 1, c);
            fb.set(ux + 1, uy + 2, c);
        }
    }

    /// Core Goom 2k4 rendering pipeline executing the exact state machine and dynamic layering.
    ///
    /// See the module-level documentation for the 12-stage buffer flow (`buf_src`, `buf_dst`, `buf_out`).
    fn render_internal(&mut self) {
        let w = self.width;
        let h = self.height;

        let sound_speed = self.last_metrics.speed;
        let sound_vol = self.last_metrics.volume;
        let is_goom_beat = self.last_metrics.time_since_last_goom == 0;

        // --- 1. IFS Lifecycle Management (from `goom_core.c:166-186`) ---
        // `decay_ifs` counts down when leaving an IFS state, ramping `ifs_incr` up before cutting off;
        // `recay_ifs` counts down when entering an IFS state, ramping `ifs_incr` down to 1.
        self.decay_ifs -= 1;
        if self.decay_ifs > 0 {
            self.ifs_incr += 2;
        }
        if self.decay_ifs == 0 {
            self.ifs_incr = 0;
        }

        if self.recay_ifs > 0 {
            self.ifs_incr -= 2;
            self.recay_ifs -= 1;
            if self.recay_ifs == 0 && self.ifs_incr <= 0 {
                self.ifs_incr = 1;
            }
        }

        if self.ifs_incr > 0 {
            self.ifs.apply(
                &mut self.buf_src,
                &self.buf_dst,
                self.ifs_incr,
                &mut self.grandom,
            );
        }

        // --- 2. Orbiting Harmonic Colored Points (`pointFilter`, from `goom_core.c:188-214`) ---
        // Draws 5 harmonic crosses (yellow, orange, violet, black, white) per point iteration
        // whose radii expand with `largfactor` (speed + volume).
        let cur_state = GOOM_STATES[self.cur_state_idx];
        if cur_state.draw_points {
            let largfactor = (sound_speed / 150.0 + sound_vol / 1.5).min(1.5);
            let pt_w = (w * 2 / 5) as f32;
            let pt_h = (h * 2 / 5) as f32;
            let max_points = ((sound_speed * 80.0 + 15.0) / 15.0) as i32;

            for i in 1..=max_points {
                self.loopvar = self.loopvar.wrapping_add((sound_speed * 50.0 + 1.0) as u32);
                let fi = i as f32;

                // YELLOW = { 0xff, 0xff, 0x33 }
                Self::draw_point_filter(
                    &mut self.buf_src,
                    Pixel::from_rgba(255, 255, 51, 0),
                    w, h,
                    (pt_w - 6.0) * largfactor + 5.0,
                    (pt_h - 6.0) * largfactor + 5.0,
                    fi * 152.0, 128.0,
                    self.loopvar.wrapping_add((i * 2032) as u32),
                );

                // ORANGE = { 0xff, 0xcc, 0x05 }
                Self::draw_point_filter(
                    &mut self.buf_src,
                    Pixel::from_rgba(255, 204, 5, 0),
                    w, h,
                    ((pt_w / 2.0) * largfactor) / fi + 10.0 * fi,
                    ((pt_h / 2.0) * largfactor) / fi + 10.0 * fi,
                    96.0, fi * 80.0,
                    self.loopvar / (i as u32),
                );

                // VIOLET = { 0x55, 0x05, 0xff }
                Self::draw_point_filter(
                    &mut self.buf_src,
                    Pixel::from_rgba(85, 5, 255, 0),
                    w, h,
                    ((pt_h / 3.0 + 5.0) * largfactor) / fi + 10.0 * fi,
                    ((pt_h / 3.0 + 5.0) * largfactor) / fi + 10.0 * fi,
                    fi + 122.0, 134.0,
                    self.loopvar / (i as u32),
                );

                // BLACK = { 0, 0, 0 }
                Self::draw_point_filter(
                    &mut self.buf_src,
                    Pixel::BLACK,
                    w, h,
                    (pt_h / 3.0) * largfactor + 20.0,
                    (pt_h / 3.0) * largfactor + 20.0,
                    58.0, fi * 66.0,
                    self.loopvar / (i as u32),
                );

                // WHITE = { 0xff, 0xff, 0xff }
                Self::draw_point_filter(
                    &mut self.buf_src,
                    Pixel::WHITE,
                    w, h,
                    (pt_h * largfactor + 10.0 * fi) / fi,
                    (pt_h * largfactor + 10.0 * fi) / fi,
                    66.0, 74.0,
                    self.loopvar.wrapping_add((i * 500) as u32),
                );
            }
        }

        // --- 3. Dynamic Mode & State Switching (from `goom_core.c:223-450`) ---
        if self.lockvar > 0 {
            self.lockvar -= 1;
        }

        let mut config_changed = false;

        if is_goom_beat || self.cycles_since_last_change > TIME_BTW_CHG {
            if self.rand_u32(16) == 0 {
                match self.rand_u32(34) {
                    0 | 10 => {
                        self.feedback.hypercos_effect = self.rand_u32(2) != 0;
                        self.zoom_mode = WAVE_MODE;
                        self.feedback.reverse = false;
                        self.feedback.wave_effect = self.rand_u32(3) == 0;
                    }
                    13 | 20 | 21 => {
                        self.zoom_mode = WAVE_MODE;
                        self.feedback.reverse = false;
                        self.feedback.wave_effect = self.rand_u32(3) == 0;
                        if self.rand_u32(2) != 0 {
                            self.vitesse = (self.vitesse + 127) >> 1;
                        }
                    }
                    1 | 11 => {
                        self.zoom_mode = CRYSTAL_BALL_MODE;
                        self.feedback.wave_effect = false;
                        self.feedback.hypercos_effect = false;
                    }
                    2 | 12 => {
                        self.zoom_mode = AMULETTE_MODE;
                        self.feedback.wave_effect = false;
                        self.feedback.hypercos_effect = false;
                    }
                    3 => {
                        self.zoom_mode = WATER_MODE;
                        self.feedback.wave_effect = false;
                        self.feedback.hypercos_effect = false;
                    }
                    4 | 14 => {
                        self.zoom_mode = SCRUNCH_MODE;
                        self.feedback.wave_effect = false;
                        self.feedback.hypercos_effect = false;
                    }
                    5 | 15 | 22 => {
                        self.zoom_mode = HYPERCOS1_MODE;
                        self.feedback.wave_effect = false;
                        self.feedback.hypercos_effect = self.rand_u32(3) == 0;
                    }
                    6 | 16 => {
                        self.zoom_mode = HYPERCOS2_MODE;
                        self.feedback.wave_effect = false;
                        self.feedback.hypercos_effect = false;
                    }
                    7 | 17 => {
                        self.zoom_mode = CRYSTAL_BALL_MODE;
                        self.feedback.wave_effect = self.rand_u32(4) == 0;
                        self.feedback.hypercos_effect = self.rand_u32(2) != 0;
                    }
                    8 | 18 | 19 => {
                        self.zoom_mode = SCRUNCH_MODE;
                        self.feedback.wave_effect = true;
                        self.feedback.hypercos_effect = true;
                    }
                    29 | 30 => {
                        self.zoom_mode = YONLY_MODE;
                    }
                    31..=33 => {
                        self.zoom_mode = SPEEDWAY_MODE;
                    }
                    _ => {
                        self.zoom_mode = NORMAL_MODE;
                        self.feedback.wave_effect = false;
                        self.feedback.hypercos_effect = false;
                    }
                }
            }
        }

        // --- 4. Goom State Machine Selection on Beats (`goom_core.c:325-513`) ---
        if self.lockvar == 0 {
            if is_goom_beat {
                self.goomvar = self.goomvar.wrapping_add(1);

            if self.state_selection_blocker == 0 && self.rand_u32(3) != 0 {
                self.state_selection_rnd = self.grandom.irand(510);
                self.state_selection_blocker = 3;
            } else if self.state_selection_blocker > 0 {
                self.state_selection_blocker -= 1;
            }

            for (i, state) in GOOM_STATES.iter().enumerate() {
                if self.state_selection_rnd >= state.rangemin && self.state_selection_rnd <= state.rangemax {
                    self.cur_state_idx = i;
                }
            }

            let new_state = GOOM_STATES[self.cur_state_idx];
            if new_state.draw_ifs && self.ifs_incr <= 0 {
                self.recay_ifs = 5;
                self.ifs_incr = 11;
            }
            if !new_state.draw_ifs && self.ifs_incr > 0 && self.decay_ifs <= 0 {
                self.decay_ifs = 100;
            }
            if !new_state.draw_scope {
                self.stop_lines = 0;
                self.line_mode = self.draw_lines_duration;
            }

            // Zoom speed formula: newvit = 129 - 3.5 * log10(speedvar * 60 + 1)
            self.lockvar = 50;
            let newvit = (STOP_SPEED as f32 + 1.0 - 3.5 * (sound_speed * 60.0 + 1.0).log10()) as i32;

            if self.feedback.reverse && (self.cycle % 13 == 0) && (self.libc_rng.random() % 5 == 0) {
                self.feedback.reverse = false;
                self.vitesse = STOP_SPEED - 2;
                self.lockvar = 75;
            }
            if self.rand_u32(10) == 0 {
                self.feedback.reverse = true;
                self.lockvar = 100;
            }
            if self.rand_u32(10) == 0 {
                self.vitesse = STOP_SPEED - 1;
            }
            if self.rand_u32(12) == 0 {
                self.vitesse = STOP_SPEED + 1;
            }

            // Camera center shifting
            match self.rand_u32(25) {
                0 | 3 | 6 => {
                    self.feedback.middle_y = h - 1;
                    self.feedback.middle_x = w / 2;
                }
                1 | 4 => {
                    self.feedback.middle_x = w - 1;
                }
                2 | 5 => {
                    self.feedback.middle_x = 1;
                }
                _ => {
                    self.feedback.middle_y = h / 2;
                    self.feedback.middle_x = w / 2;
                }
            }
            if self.zoom_mode == WATER_MODE || self.zoom_mode == YONLY_MODE || self.zoom_mode == AMULETTE_MODE {
                self.feedback.middle_x = w / 2;
                self.feedback.middle_y = h / 2;
            }

            // Plane skew effects
            let vtmp = self.rand_u32(15);
            match vtmp {
                0 => {
                    self.feedback.v_plane_effect = (self.rand_u32(3) as i32) - (self.rand_u32(3) as i32);
                    self.feedback.h_plane_effect = (self.rand_u32(3) as i32) - (self.rand_u32(3) as i32);
                }
                3 => {
                    self.feedback.v_plane_effect = 0;
                    self.feedback.h_plane_effect = (self.rand_u32(8) as i32) - (self.rand_u32(8) as i32);
                }
                4..=7 => {
                    self.feedback.v_plane_effect = (self.rand_u32(5) as i32) - (self.rand_u32(5) as i32);
                    self.feedback.h_plane_effect = -self.feedback.v_plane_effect;
                }
                8 => {
                    self.feedback.h_plane_effect = 5 + (self.rand_u32(8) as i32);
                    self.feedback.v_plane_effect = -self.feedback.h_plane_effect;
                }
                9 => {
                    self.feedback.v_plane_effect = 5 + (self.rand_u32(8) as i32);
                    self.feedback.h_plane_effect = -self.feedback.v_plane_effect;
                }
                13 => {
                    self.feedback.h_plane_effect = 0;
                    self.feedback.v_plane_effect = (self.rand_u32(10) as i32) - (self.rand_u32(10) as i32);
                }
                14 => {
                    self.feedback.h_plane_effect = (self.rand_u32(10) as i32) - (self.rand_u32(10) as i32);
                    self.feedback.v_plane_effect = (self.rand_u32(10) as i32) - (self.rand_u32(10) as i32);
                }
                _ => {
                    if vtmp < 10 {
                        self.feedback.v_plane_effect = 0;
                        self.feedback.h_plane_effect = 0;
                    }
                }
            }

                if self.rand_u32(5) != 0 {
                    self.feedback.noisify = false;
                } else {
                    let _noise = self.rand_u32(2) + 1;
                    self.feedback.noisify = true;
                    self.lockvar *= 2;
                }

                if self.zoom_mode == AMULETTE_MODE {
                    self.feedback.v_plane_effect = 0;
                    self.feedback.h_plane_effect = 0;
                    self.feedback.noisify = false;
                }

                if self.feedback.middle_x == 1 || self.feedback.middle_x == w - 1 {
                    self.feedback.v_plane_effect = 0;
                    if self.rand_u32(2) != 0 {
                        self.feedback.h_plane_effect = 0;
                    }
                }

                if newvit < self.vitesse {
                    if (newvit < STOP_SPEED - 7 && self.vitesse < STOP_SPEED - 6 && self.cycle % 3 == 0)
                        || self.rand_u32(40) == 0
                    {
                        self.vitesse = STOP_SPEED - (self.rand_u32(2) as i32) + (self.rand_u32(2) as i32);
                        self.feedback.reverse = !self.feedback.reverse;
                    } else {
                        self.vitesse = (newvit + self.vitesse * 7) / 8;
                    }
                    self.lockvar += 50;
                    config_changed = true;
                }

                if self.lockvar > 150 {
                    self.switch_incr = 0x7f;
                    self.switch_mult = 1.0;
                }
            }

            // Mega-lent mode (rare ultra-slow drift in C: goom_core.c:500)
            if self.rand_u32(700) == 0 {
                self.vitesse = STOP_SPEED - 1;
                self.goomvar = 1;
                self.lockvar += 50;
                self.switch_incr = 0x7f;
                self.switch_mult = 1.0;
                config_changed = true;
            }
        }

        // Calm music brake
        if sound_speed < 0.01 && self.vitesse < STOP_SPEED - 4 && self.cycle % 16 == 0 {
            self.vitesse += 3;
            self.goomvar = 0;
            config_changed = true;
        }

        // Regular speed decay
        if self.cycle % 73 == 0 && self.vitesse < STOP_SPEED - 5 {
            self.vitesse += 1;
            config_changed = true;
        }

        // --- 5. Apply Zoom Config Morphing (matches goom_core.c:560-590) ---
        if config_changed {
            self.cycles_since_last_change = 0;
            self.switch_incr = 0x7f;
            let dif = (self.vitesse - self.previous_zoom_speed).abs();
            if dif > 2 {
                self.switch_incr *= (dif + 2) / 2;
            }
            self.previous_zoom_speed = self.vitesse;
            self.switch_mult = 1.0;

            if is_goom_beat && self.audio.sound_state.total_gooms < 2 {
                self.switch_incr = 0;
                self.switch_mult = 29.0 / 30.0;
            }
        } else if self.cycles_since_last_change > TIME_BTW_CHG {
            config_changed = true;
            self.cycles_since_last_change = 0;
        } else {
            self.cycles_since_last_change += 1;
        }

        // --- 6. 4-Tap Bilinear Sub-pixel Zoom Transform (`c_zoom` / `zoomFilterFastRGB`) ---
        if self.cycle == 0 {
            // C filters.c:590 calls generateTheWaterFXHorizontalDirectionBuffer on first zoomFilterFastRGB:
            self.feedback.generate_water_fx_buffer(&mut self.grandom);
        }

        // Zero 4 corners of source buffer matching C c_zoom (filters.c:413):
        // `expix1[0].val=expix1[prevX-1].val=expix1[prevX*prevY-1].val=expix1[prevX*prevY-prevX].val=0;`
        let src_slice = self.buf_src.as_mut_slice();
        if src_slice.len() >= w * h && w > 0 && h > 0 {
            src_slice[0] = Pixel::BLACK;
            src_slice[w - 1] = Pixel::BLACK;
            src_slice[w * h - w] = Pixel::BLACK;
            src_slice[w * h - 1] = Pixel::BLACK;
        }
        let zf_cfg = if config_changed {
            Some(ZoomFilterConfig {
                mode: self.zoom_mode,
                vitesse: self.vitesse,
                reverse: self.feedback.reverse,
                middle_x: self.feedback.middle_x,
                middle_y: self.feedback.middle_y,
                h_plane: self.feedback.h_plane_effect,
                v_plane: self.feedback.v_plane_effect,
                noisify: self.feedback.noisify,
                wave_effect: self.feedback.wave_effect,
                hypercos_effect: self.feedback.hypercos_effect,
            })
        } else {
            None
        };
        self.feedback.step_zoom_filter(
            &self.buf_src,
            &mut self.buf_dst,
            zf_cfg,
            self.switch_incr,
            self.switch_mult,
        );

        // --- 7. Tentacles 3D Double-Buffered Trails (always updated matching C tentacles_fx.apply) ---
        let state = GOOM_STATES[self.cur_state_idx];
        let pcm_left = self.audio.pcm_left();
        self.tentacles.update_and_render_authentic(
            &mut self.buf_dst,
            &mut self.buf_src,
            pcm_left,
            self.last_metrics.accel,
            state.draw_tentacle,
            &mut self.grandom,
        );

        // --- 8. Explosive Starfield Particle FX ---
        self.stars.update_and_render_authentic(&mut self.buf_src, &self.last_metrics, &mut self.grandom);

        // --- 9. Dual-Channel Stereo Oscilloscope Lines (`lines.c:drawScope`) ---
        let cur_state = GOOM_STATES[self.cur_state_idx];
        if (self.stop_lines & 0xf000 != 0) || (!cur_state.draw_scope) {
            let (param1, param2, _couleur, mode, amp) = self.choose_a_goom_line_c(true);
            let line_mode = match mode {
                0 => LineMode::Circle,
                1 => LineMode::Horizontal,
                _ => LineMode::Vertical,
            };
            self.lines.line1.switch_to(line_mode, param1, amp, get_c_color(6));
            self.lines.line2.switch_to(line_mode, param2, amp, get_c_color(6));
            self.stop_lines &= 0x0fff;
        }

        if self.line_mode != self.draw_lines_duration {
            self.line_mode -= 1;
            if self.line_mode == -1 {
                self.line_mode = 0;
            }
        } else if self.cycle % 80 == 0 && self.rand_u32(5) == 0 && self.line_mode != 0 {
            self.line_mode -= 1;
        }

        if (self.cycle % 120 == 0)
            && (self.rand_u32(4) == 0)
            && (cur_state.draw_scope)
        {
            if self.line_mode == 0 {
                self.line_mode = self.draw_lines_duration;
            } else if self.line_mode == self.draw_lines_duration {
                let (param1, param2, coul1, mode, amp) =
                    self.choose_a_goom_line_c(self.stop_lines != 0);
                self.line_mode -= 1;
                let mut c1 = get_c_color(coul1);
                let mut c2 = get_c_color(5 - coul1);

                if self.stop_lines != 0 {
                    self.stop_lines -= 1;
                    if self.rand_u32(2) != 0 {
                        c1 = get_c_color(6);
                        c2 = get_c_color(6);
                    }
                }

                let line_mode = match mode {
                    0 => LineMode::Circle,
                    1 => LineMode::Horizontal,
                    _ => LineMode::Vertical,
                };
                self.lines.line1.switch_to(line_mode, param1, amp, c1);
                self.lines.line2.switch_to(line_mode, param2, amp, c2);
            }
        }

        if (self.line_mode != 0) || (self.last_metrics.time_since_last_goom < 5) {
            // Draw lines onto buf_dst (p2 in C)
            let pcm_left = *self.audio.pcm_left();
            let pcm_right = *self.audio.pcm_right();
            self.lines.update_and_render_stereo_pcm_with_rand(
                &mut self.buf_dst,
                &pcm_left,
                &pcm_right,
                &mut self.grandom,
            );

            if ((self.cycle % 121) == 9) && (self.rand_u32(3) == 1)
                && ((self.line_mode == 0) || (self.line_mode == self.draw_lines_duration))
            {
                let (param1, param2, coul1, mode, amp) =
                    self.choose_a_goom_line_c(self.stop_lines != 0);
                let mut c1 = get_c_color(coul1);
                let mut c2 = get_c_color(5 - coul1);

                if self.stop_lines != 0 {
                    self.stop_lines -= 1;
                    if self.rand_u32(2) != 0 {
                        c1 = get_c_color(6);
                        c2 = get_c_color(6);
                    }
                }
                let line_mode = match mode {
                    0 => LineMode::Circle,
                    1 => LineMode::Horizontal,
                    _ => LineMode::Vertical,
                };
                self.lines.line1.switch_to(line_mode, param1, amp, c1);
                self.lines.line2.switch_to(line_mode, param2, amp, c2);
            }
        }

        // --- 10. Authentic Convolve FX (matches C goom_core.c:739: convolve_fx.apply(return_val, outputBuf)) ---
        // `last_goom` decays linearly from 1.0 to 0.0 over 20 frames after a beat.
        let last_goom = 1.0 - (self.last_metrics.time_since_last_goom as f32 / 20.0);
        let goom_power = self.last_metrics.goom_power;
        let speedvar = sound_speed;
        self.convolve.apply(
            self.buf_src.as_slice(),
            self.buf_out.as_mut_slice(),
            w,
            h,
            self.cycle + 1,
            last_goom,
            goom_power,
            speedvar,
            &mut self.grandom,
        );

        // --- 11. Subtle Frequency Band Glow Overlay (optional) ---
        if self.show_spectrum_bars {
            self.render_spectrum_overlay();
        }

        // --- 12. Swap buffers for next frame (matches C goom_core.c:733) ---
        std::mem::swap(&mut self.buf_src, &mut self.buf_dst);
        self.cycle += 1;
    }

    /// Renders 6 musical frequency band glow discs at the bottom edge (`y = height - 14`)
    /// into `buf_dst` (which becomes `buf_src` for the next frame's feedback loop).
    fn render_spectrum_overlay(&mut self) {
        let bands = self.last_spectrum.bands;
        let num_bands = bands.len();
        let spacing = self.width as f32 / (num_bands + 1) as f32;
        let base_y = (self.height as i32) - 14;

        for (i, &mag) in bands.iter().enumerate() {
            let x = ((i + 1) as f32 * spacing) as i32;
            let radius = (mag * 22.0).clamp(0.0, 16.0) as i32;

            if radius > 0 {
                let color = match i {
                    0 => Pixel::from_rgba(255, 40, 80, 220),
                    1 => Pixel::from_rgba(255, 120, 20, 220),
                    2 => Pixel::from_rgba(255, 220, 40, 220),
                    3 => Pixel::from_rgba(40, 220, 100, 220),
                    4 => Pixel::from_rgba(40, 180, 255, 220),
                    _ => Pixel::from_rgba(180, 60, 255, 220),
                };
                draw_disc(&mut self.buf_out, x, base_y, radius, color);
            }
        }
    }
}
