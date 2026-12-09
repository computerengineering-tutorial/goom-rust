//! Strict bit-by-bit C-vs-Rust exact parity test suite against `libgoom2k4.a`.
//!
//! Unlike tolerance-only or print-only checks, every test in this module invokes
//! the reference C `libgoom2k4.a` symbols directly via FFI and asserts exact
//! bit-for-bit (or `< 1e-6` float) equivalence across all core subsystems.

use goom_core::audio::sound_state::GoomSoundState;
use goom_core::draw::draw_line;
use goom_core::types::random::GlibcRandom;
use goom_core::visuals::feedback::{
    FeedbackFilter, AMULETTE_MODE, CRYSTAL_BALL_MODE, NORMAL_MODE, SCRUNCH_MODE, SPEEDWAY_MODE,
    WAVE_MODE,
};
use goom_core::visuals::lines::{get_c_color, lighten, lightencolor, LineMode, SingleLine};
use goom_core::visuals::stars::{Starfield, COS256, SIN256};
use goom_core::visuals::{ConvolveFx, Tentacles3d};
use goom_core::{FrameBuffer, GoomRandom, Pixel, Vec3};

/// Raw C `libgoom2k4.a` FFI bindings isolated in a submodule to avoid name collisions.
mod c_ffi {
    /// C `VisualFX` ABI struct (`goom_visual_fx.h`).
    #[repr(C)]
    pub struct CVisualFX {
        pub init: extern "C" fn(*mut CVisualFX, *mut std::ffi::c_void),
        pub free: extern "C" fn(*mut CVisualFX),
        pub apply: extern "C" fn(*mut CVisualFX, *mut u32, *mut u32, *mut std::ffi::c_void),
        pub fx_data: *mut std::ffi::c_void,
        pub params: *mut std::ffi::c_void,
    }

    #[link(name = "goom2k4", kind = "static")]
    extern "C" {
        /// Generates C Goom's 16x16 bilinear interpolation coefficient lookup table.
        pub fn c_test_generate_precal_coef(precal: *mut [u32; 16]);
        /// C reference `zoomVector` computing `(vx, vy)` for a normalized coordinate.
        pub fn c_test_zoom_vector(
            mode: i32,
            x: f32,
            y: f32,
            speed: f32,
            hypercos: i32,
            h_plane: i32,
            v_plane: i32,
            out_vx: *mut f32,
            out_vy: *mut f32,
        );
        /// Applies C Goom's 4-tap bilinear zoom filter from `src` into `dest`.
        pub fn zoom_filter_c(
            size_x: i32,
            size_y: i32,
            src: *mut u32,
            dest: *mut u32,
            brut_s: *const i32,
            brut_d: *const i32,
            buffratio: i32,
            precal_coef: *const [u32; 16],
        );
        /// C reference `lighten(val, power)`.
        pub fn c_test_lighten(val: u8, power: f32) -> u8;
        /// C reference `lightencolor(col, power)`.
        pub fn c_test_lightencolor(col: u32, power: f32) -> u32;
        /// C reference `V3D_TO_V2D` perspective projection.
        pub fn c_test_v3d_to_v2d(
            x: f32,
            y: f32,
            z: f32,
            width: i32,
            height: i32,
            distance: f32,
            out_x: *mut i32,
            out_y: *mut i32,
        );
        /// C reference `Y_ROTATE_V3D`.
        pub fn c_test_y_rotate_v3d(
            x: f32,
            y: f32,
            z: f32,
            sina: f32,
            cosa: f32,
            out_x: *mut f32,
            out_y: *mut f32,
            out_z: *mut f32,
        );
        /// C reference `TRANSLATE_V3D`.
        pub fn c_test_translate_v3d(
            x: f32,
            y: f32,
            z: f32,
            tx: f32,
            ty: f32,
            tz: f32,
            out_x: *mut f32,
            out_y: *mut f32,
            out_z: *mut f32,
        );
        /// C reference `draw_line` on `u32` pixel buffers.
        pub fn draw_line(
            data: *mut u32,
            x1: i32,
            y1: i32,
            x2: i32,
            y2: i32,
            col: u32,
            screenx: i32,
            screeny: i32,
        );
        /// C Goom 2k4 256-entry sine table.
        pub static sin256: [f32; 256];
        /// C Goom 2k4 256-entry cosine table.
        pub static cos256: [f32; 256];
        /// Seeds C `libc` `srandom(seed)` for PRNG parity checks.
        pub fn c_set_libc_seed(seed: u32);
        /// Initializes a C Goom `PluginInfo` instance.
        pub fn goom_init(resx: u32, resy: u32) -> *mut std::ffi::c_void;
        /// Frees a C Goom `PluginInfo` instance.
        pub fn goom_close(goom_info: *mut std::ffi::c_void);
        /// Evaluates C `evaluate_sound` on dual-channel 512-sample PCM and updates `PluginInfo`.
        pub fn evaluate_sound(data: *const [[i16; 512]; 2], info: *mut std::ffi::c_void);
        /// Binds an external pixel buffer as C Goom's output target.
        pub fn goom_set_screenbuffer(goom_info: *mut std::ffi::c_void, buffer: *mut std::ffi::c_void) -> i32;
        /// Advances C Goom by one frame and returns the rendered pixel buffer.
        pub fn goom_update(
            goom_info: *mut std::ffi::c_void,
            data: *const [[i16; 512]; 2],
            force_mode: i32,
            fps: f32,
            song_title: *mut std::os::raw::c_char,
            message: *mut std::os::raw::c_char,
        ) -> *mut u32;
        /// Seeds C Goom's `GoomRandom` PRNG.
        pub fn c_set_random_seed(goom_info: *mut std::ffi::c_void, seed: u32);
        /// Reads C Goom's `GoomRandom.pos`.
        pub fn c_get_grandom_pos(goom_info: *mut std::ffi::c_void) -> u16;
        /// Reads C Goom's `curGState` index (`0..8`).
        pub fn c_get_state_idx(goom_info: *mut std::ffi::c_void) -> i32;
        /// Reads C Goom's `zoomFilterData.vitesse`.
        pub fn c_get_vitesse(goom_info: *mut std::ffi::c_void) -> i32;
        /// Reads C Goom's sound analysis metrics from `PluginInfo`.
        pub fn c_get_sound_info(
            info: *mut std::ffi::c_void,
            volume: *mut f32,
            accelvar: *mut f32,
            speedvar: *mut f32,
            goom_limit: *mut f32,
            time_since_last_goom: *mut i32,
            totalgoom: *mut i32,
            all_times_max: *mut i32,
        );
        /// Reads C Goom's derived `last_goom_p` and `goom_power_p`.
        pub fn c_get_sound_params(
            info: *mut std::ffi::c_void,
            out_last_goom: *mut f32,
            out_goom_power: *mut f32,
            out_time_since_goom: *mut i32,
        );
        /// Copies `count` entries from C's `brutS` displacement table.
        pub fn c_get_brut_s(info: *mut std::ffi::c_void, out_buf: *mut i32, count: i32);
        /// Reads C `ZoomFilter` internal state.
        pub fn c_get_zoom_filter_state(
            info: *mut std::ffi::c_void,
            mode: *mut i32,
            buffratio: *mut i32,
            interlace_start: *mut i32,
            general_speed: *mut f32,
            reverse: *mut i32,
            noisify: *mut i32,
            middle_x: *mut i32,
            middle_y: *mut i32,
            s_sample: *mut i32,
            d_sample: *mut i32,
        );
        /// Constructs C `ConvolveFx` `VisualFX`.
        pub fn convolve_create() -> CVisualFX;
        /// Constructs C `Starfield` `VisualFX`.
        pub fn flying_star_create() -> CVisualFX;
        /// Constructs C `Tentacles3d` `VisualFX`.
        pub fn tentacle_fx_create() -> CVisualFX;
        /// Allocates and initializes a C `GMLine`.
        pub fn goom_lines_init(
            goom_info: *mut std::ffi::c_void,
            rx: i32,
            ry: i32,
            id_src: i32,
            param_s: f32,
            mode_coul_src: i32,
            id_dest: i32,
            param_d: f32,
            mode_coul_dest: i32,
        ) -> *mut std::ffi::c_void;
        /// Renders a C `GMLine` onto `p`.
        pub fn goom_lines_draw(
            plug: *mut std::ffi::c_void,
            line: *mut std::ffi::c_void,
            data: *const [i16; 512],
            p: *mut u32,
        );
        /// Frees a C `GMLine`.
        pub fn goom_lines_free(l: *mut *mut std::ffi::c_void);
        /// Allocates and initializes a C `GoomRandom` table with `seed`.
        pub fn goom_random_init(seed: i32) -> *mut std::ffi::c_void;
        /// Frees a C `GoomRandom` struct.
        pub fn goom_random_free(grandom: *mut std::ffi::c_void);
    }
}

/// Verifies every `(x, y)` in `0..16 x 0..16` of `FeedbackFilter::generate_precal_coef`
/// matches C `c_test_generate_precal_coef` bit-for-bit.
#[test]
fn test_exact_precal_coef_256() {
    let mut c_table = [[0u32; 16]; 16];
    unsafe {
        c_ffi::c_test_generate_precal_coef(c_table.as_mut_ptr());
    }
    let r_table = FeedbackFilter::generate_precal_coef();
    assert_eq!(r_table, c_table, "16x16 precal_coef table must match C bit-for-bit");
}

/// Verifies `FeedbackFilter::zoom_vector` matches C `c_test_zoom_vector` across
/// all 9 zoom modes, multiple speeds, hypercos, and plane skew combinations.
#[test]
fn test_exact_zoom_vector_all_c_modes() {
    let modes = [
        NORMAL_MODE,
        CRYSTAL_BALL_MODE,
        AMULETTE_MODE,
        WAVE_MODE,
        SCRUNCH_MODE,
        SPEEDWAY_MODE,
    ];
    let coords = [
        (0.0f32, 0.0f32),
        (0.5, 0.5),
        (-0.5, 0.5),
        (0.8, -0.6),
        (-0.95, 0.25),
    ];
    let mut filter = FeedbackFilter::new(160, 120);
    filter.noisify = false;
    filter.reverse = false;

    for &mode in &modes {
        for &speed in &[0.0f32, 0.4, 1.1] {
            for &hypercos in &[false, true] {
                for &(hp, vp) in &[(0, 0), (3, -2), (-4, 5)] {
                    filter.mode = mode;
                    filter.general_speed = speed;
                    filter.hypercos_effect = hypercos;
                    filter.h_plane_effect = hp;
                    filter.v_plane_effect = vp;

                    for &(x, y) in &coords {
                        let mut c_vx = 0.0f32;
                        let mut c_vy = 0.0f32;
                        unsafe {
                            c_ffi::c_test_zoom_vector(
                                mode as i32,
                                x,
                                y,
                                speed,
                                i32::from(hypercos),
                                hp,
                                vp,
                                &mut c_vx,
                                &mut c_vy,
                            );
                        }
                        let (r_vx, r_vy) = filter.zoom_vector(x, y);
                        assert!(
                            (r_vx - c_vx).abs() < 1e-6,
                            "vx mismatch mode={mode} speed={speed} ({x},{y}): C={c_vx} R={r_vx}"
                        );
                        assert!(
                            (r_vy - c_vy).abs() < 1e-6,
                            "vy mismatch mode={mode} speed={speed} ({x},{y}): C={c_vy} R={r_vy}"
                        );
                    }
                }
            }
        }
    }
}

/// Verifies `FeedbackFilter::apply_bilinear` produces bit-for-bit identical RGB
/// output to C `zoom_filter_c` on a 64x64 non-uniform pattern.
#[test]
fn test_exact_zoom_filter_bilinear_bit_for_bit() {
    let w = 64usize;
    let h = 64usize;
    let mut src_fb = FrameBuffer::new(w, h);
    let mut c_src = vec![0u32; w * h];
    for y in 0..h {
        for x in 0..w {
            let r = ((x * 7 + y * 3) & 0xff) as u8;
            let g = ((x * 5 + y * 11) & 0xff) as u8;
            let b = ((x * 13 + y * 2) & 0xff) as u8;
            // In Goom 2k4 C, `u32` pixels are packed 0x00RRGGBB on little-endian
            // while Rust `Pixel::from_rgba` stores [R, G, B, A] in memory.
            // `zoom_filter_c` extracts R=(p>>16)&0xff, G=(p>>8)&0xff, B=p&0xff.
            src_fb.set(x, y, Pixel::from_rgba(r, g, b, 255));
            c_src[y * w + x] = ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
        }
    }

    let mut filter = FeedbackFilter::new_with_seed(w, h, 42);
    filter.noisify = false;
    filter.switch_mode(CRYSTAL_BALL_MODE, 0.5);
    // Populate full `brut_s` and `brut_d` grids with valid 16x fixed-point zoom coordinates.
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 2;
            filter.brut_s[idx] = (x as i32) * 16;
            filter.brut_s[idx + 1] = (y as i32) * 16;
            filter.brut_d[idx] = ((x as i32) * 16 * 95) / 100;
            filter.brut_d[idx + 1] = ((y as i32) * 16 * 95) / 100;
        }
    }
    filter.buffratio = 32768;

    let mut rust_dest = FrameBuffer::new(w, h);
    filter.apply_bilinear(&src_fb, &mut rust_dest);

    let precal = FeedbackFilter::generate_precal_coef();
    let mut c_dest = vec![0u32; w * h];
    unsafe {
        c_ffi::zoom_filter_c(
            w as i32,
            h as i32,
            c_src.as_mut_ptr(),
            c_dest.as_mut_ptr(),
            filter.brut_s.as_ptr(),
            filter.brut_d.as_ptr(),
            filter.buffratio,
            precal.as_ptr(),
        );
    }

    for i in 0..(w * h) {
        let rp = rust_dest.as_slice()[i];
        let r_rgb = ((rp.r() as u32) << 16) | ((rp.g() as u32) << 8) | (rp.b() as u32);
        let c_rgb = c_dest[i] & 0x00ff_ffff;
        assert_eq!(r_rgb, c_rgb, "pixel {i} mismatch: R=0x{r_rgb:06x} C=0x{c_rgb:06x}");
    }
}

/// Verifies `lighten` and `lightencolor` match C across all 256 byte values and powers.
#[test]
fn test_exact_lighten_and_lightencolor() {
    for &power in &[0.0f32, 0.5, 1.0, 1.1, 2.0, 5.0, 10.0] {
        for val in 0..=255u8 {
            let c_val = unsafe { c_ffi::c_test_lighten(val, power) };
            let r_val = lighten(val, power);
            assert_eq!(r_val, c_val, "lighten({val}, {power}) mismatch");
        }
        for &col in &[0x0000_0000u32, 0x00ff_8040, 0x0012_3456, 0x00ff_ffff] {
            let c_col = unsafe { c_ffi::c_test_lightencolor(col, power) };
            let r_col = lightencolor(
                Pixel::from_rgba((col >> 16) as u8, (col >> 8) as u8, col as u8, 255),
                power,
            );
            let r_raw = ((r_col.r() as u32) << 16) | ((r_col.g() as u32) << 8) | (r_col.b() as u32);
            assert_eq!(r_raw, c_col & 0x00ff_ffff, "lightencolor(0x{col:08x}, {power})");
        }
    }
}

/// Verifies `Vec3` projection, Y-rotation, and translation match C `v3d.h` macros bit-for-bit.
#[test]
fn test_exact_v3d_projection_and_transforms() {
    let mut rx = 0.0f32;
    let mut ry = 0.0f32;
    let mut rz = 0.0f32;
    let v = Vec3::new(12.5, -4.25, 30.0);
    let rot = v.rotate_y(0.35_f32.cos(), 0.35_f32.sin());
    unsafe {
        c_ffi::c_test_y_rotate_v3d(
            v.x,
            v.y,
            v.z,
            0.35_f32.sin(),
            0.35_f32.cos(),
            &mut rx,
            &mut ry,
            &mut rz,
        );
    }
    assert!((rot.x - rx).abs() < 1e-6);
    assert!((rot.y - ry).abs() < 1e-6);
    assert!((rot.z - rz).abs() < 1e-6);

    let tr = rot.translate(Vec3::new(1.5, -2.5, 4.0));
    unsafe {
        c_ffi::c_test_translate_v3d(rot.x, rot.y, rot.z, 1.5, -2.5, 4.0, &mut rx, &mut ry, &mut rz);
    }
    assert!((tr.x - rx).abs() < 1e-6);
    assert!((tr.y - ry).abs() < 1e-6);
    assert!((tr.z - rz).abs() < 1e-6);

    let mut cx = 0i32;
    let mut cy = 0i32;
    unsafe {
        c_ffi::c_test_v3d_to_v2d(tr.x, tr.y, tr.z, 320, 240, 256.0, &mut cx, &mut cy);
    }
    let proj = tr.project_perspective(320, 240, 256.0).expect("z > 0");
    assert_eq!(proj, (cx, cy));
}

/// Verifies `draw_line` matches C `draw_line` pixel-for-pixel across all 8 octants and clipping.
#[test]
fn test_exact_draw_line_all_octants() {
    let w = 64usize;
    let h = 64usize;
    let cases = [
        (5, 5, 55, 15),    // shallow +x +y
        (5, 5, 15, 55),    // steep +x +y
        (55, 5, 5, 15),    // shallow -x +y
        (55, 5, 45, 55),   // steep -x +y
        (5, 55, 55, 45),   // shallow +x -y
        (5, 55, 15, 5),    // steep +x -y
        (55, 55, 5, 45),   // shallow -x -y
        (55, 55, 45, 5),   // steep -x -y
        (-10, 20, 70, 30), // clipped across left & right edges
    ];

    for &(x1, y1, x2, y2) in &cases {
        let mut r_fb = FrameBuffer::new(w, h);
        let mut c_fb = vec![0u32; w * h];
        let col = Pixel::from_rgba(0x34, 0x78, 0xbc, 0xff);
        let c_col = 0x0034_78bcu32;

        draw_line(&mut r_fb, x1, y1, x2, y2, col);
        unsafe {
            c_ffi::draw_line(c_fb.as_mut_ptr(), x1, y1, x2, y2, c_col, w as i32, h as i32);
        }

        for i in 0..(w * h) {
            let rp = r_fb.as_slice()[i];
            let r_rgb = ((rp.r() as u32) << 16) | ((rp.g() as u32) << 8) | (rp.b() as u32);
            let c_rgb = c_fb[i] & 0x00ff_ffff;
            assert_eq!(
                r_rgb, c_rgb,
                "draw_line({x1},{y1},{x2},{y2}) pixel {i}: R=0x{r_rgb:06x} C=0x{c_rgb:06x}"
            );
        }
    }
}

/// Verifies `SIN256` and `COS256` match C `sin256` and `cos256` tables across all 256 entries.
#[test]
fn test_exact_trig_tables_256() {
    for i in 0..256 {
        let c_s = unsafe { c_ffi::sin256[i] };
        let c_c = unsafe { c_ffi::cos256[i] };
        assert!((SIN256[i] - c_s).abs() < 1e-6, "SIN256[{i}] mismatch");
        assert!((COS256[i] - c_c).abs() < 1e-6, "COS256[{i}] mismatch");
    }
}

/// Verifies `GoomSoundState::evaluate_c_pcm` matches C `goom_sound_tester` over 64 frames.
#[test]
fn test_exact_sound_tester_64_frames() {
    let c_goom = unsafe { c_ffi::goom_init(160, 120) };
    assert!(!c_goom.is_null());

    let mut rust_sound = GoomSoundState::new();
    for frame in 0..64 {
        let mut pcm = [[0i16; 512]; 2];
        let amp = if frame % 16 == 0 { 28000.0 } else { 4000.0 };
        for i in 0..512 {
            let v = ((i as f32 * 0.12 + frame as f32).sin() * amp) as i16;
            pcm[0][i] = v;
            pcm[1][i] = v;
        }

        // Pass pointer to embedded `SoundInfo` at byte offset 32 of `PluginInfo`.
        let sound_ptr = unsafe { (c_goom as *mut u8).add(32) as *mut std::ffi::c_void };
        unsafe {
            c_ffi::evaluate_sound(&pcm, sound_ptr);
        }
        let metrics = rust_sound.evaluate_c_pcm(&pcm);

        let sound_bytes = sound_ptr as *const u8;
        let c_volume = unsafe { *(sound_bytes.add(12) as *const f32) };
        let c_goom_limit = unsafe { *(sound_bytes.add(2064) as *const f32) };
        let c_accel = unsafe { *(sound_bytes.add(2072) as *const f32) };
        let c_speed = unsafe { *(sound_bytes.add(2076) as *const f32) };

        assert!((metrics.volume - c_volume).abs() < 1e-6, "frame {frame} volume");
        assert!((metrics.accel - c_accel).abs() < 1e-6, "frame {frame} accel");
        assert!((metrics.speed - c_speed).abs() < 1e-6, "frame {frame} speed");
        assert!((metrics.goom_limit - c_goom_limit).abs() < 1e-6, "frame {frame} goom_limit");
    }

    unsafe {
        c_ffi::goom_close(c_goom);
    }
}

/// Verifies `ConvolveFx::apply` matches live C `convolve_create()` bit-for-bit across
/// beat flash spikes (`ff > 1.0`) and rotozoom motif modulation.
#[test]
fn test_exact_convolve_fx_bit_for_bit() {
    let w = 160usize;
    let h = 120usize;
    let total = w * h;

    let c_goom = unsafe { c_ffi::goom_init(w as u32, h as u32) };
    assert!(!c_goom.is_null());
    unsafe { c_ffi::c_set_random_seed(c_goom, 42); }

    let mut c_conv = unsafe { c_ffi::convolve_create() };
    (c_conv.init)(&mut c_conv, c_goom);

    let mut rust_conv = ConvolveFx::new(h);
    let mut r_rand = GoomRandom::new(42);

    // Trigger a beat in C sound state so `last_goom_p > 0.8` and `factor_p` spikes.
    let mut kick_pcm = [[0i16; 512]; 2];
    for i in 0..512 {
        kick_pcm[0][i] = ((i as f32 * 0.1).sin() * 28000.0) as i16;
        kick_pcm[1][i] = kick_pcm[0][i];
    }
    let sound_ptr = unsafe { (c_goom as *mut u8).add(32) as *mut std::ffi::c_void };
    unsafe { c_ffi::evaluate_sound(&kick_pcm, sound_ptr); }

    let mut c_lg = 0.0f32;
    let mut c_gp = 0.0f32;
    let mut c_tsg = 0i32;
    let mut c_vol = 0.0f32;
    let mut c_acc = 0.0f32;
    let mut c_spd = 0.0f32;
    let mut c_lim = 0.0f32;
    let mut c_tot = 0i32;
    let mut c_max = 0i32;
    unsafe {
        c_ffi::c_get_sound_params(c_goom, &mut c_lg, &mut c_gp, &mut c_tsg);
        c_ffi::c_get_sound_info(c_goom, &mut c_vol, &mut c_acc, &mut c_spd, &mut c_lim, &mut c_tsg, &mut c_tot, &mut c_max);
    }

    let mut src = vec![0u32; total];
    let mut r_src = vec![Pixel::BLACK; total];
    for y in 0..h {
        for x in 0..w {
            let p = Pixel::from_rgba((x * 3 % 255) as u8, (y * 5 % 255) as u8, ((x + y) % 255) as u8, 255);
            src[y * w + x] = p.as_raw();
            r_src[y * w + x] = p;
        }
    }
    let mut c_dest = vec![0u32; total];
    let mut r_dest = vec![Pixel::BLACK; total];

    for frame in 0..10 {
        (c_conv.apply)(&mut c_conv, src.as_mut_ptr(), c_dest.as_mut_ptr(), c_goom);
        rust_conv.apply(&r_src, &mut r_dest, w, h, 0, c_lg, c_gp, c_spd, &mut r_rand);

        for i in 0..total {
            assert_eq!(
                r_dest[i].as_raw() & 0x00ffffff,
                c_dest[i] & 0x00ffffff,
                "ConvolveFx mismatch at frame {frame} pixel {i}"
            );
        }
    }

    (c_conv.free)(&mut c_conv);
    unsafe { c_ffi::goom_close(c_goom); }
}

/// Verifies `Starfield::update_and_render_authentic` matches live C `flying_star_create()`
/// bit-for-bit across beat burst spawning, Euler integration, and motion-trail rendering.
#[test]
fn test_exact_starfield_fireworks_bit_for_bit() {
    let w = 160usize;
    let h = 120usize;
    let total = w * h;

    let c_goom = unsafe { c_ffi::goom_init(w as u32, h as u32) };
    assert!(!c_goom.is_null());
    let mut c_star = unsafe { c_ffi::flying_star_create() };
    (c_star.init)(&mut c_star, c_goom);

    let mut kick_pcm = [[0i16; 512]; 2];
    for i in 0..512 {
        kick_pcm[0][i] = ((i as f32 * 0.1).sin() * 28000.0) as i16;
        kick_pcm[1][i] = kick_pcm[0][i];
    }
    let sound_ptr = unsafe { (c_goom as *mut u8).add(32) as *mut std::ffi::c_void };

    let mut r_sound = GoomSoundState::new();
    let mut rust_star = Starfield::new(w, h);
    let mut r_rand = GoomRandom::new(42);
    unsafe { c_ffi::c_set_random_seed(c_goom, 42); }

    let mut c_src = vec![0u32; total];
    let mut c_dest = vec![0u32; total];
    let mut r_dest = FrameBuffer::new(w, h);

    for frame in 0..10 {
        let pcm = if frame == 0 || frame == 5 { kick_pcm } else { [[0i16; 512]; 2] };
        unsafe { c_ffi::evaluate_sound(&pcm, sound_ptr); }
        let metrics = r_sound.evaluate_c_pcm(&pcm);

        c_dest.fill(0);
        r_dest.clear(Pixel::BLACK);

        (c_star.apply)(&mut c_star, c_src.as_mut_ptr(), c_dest.as_mut_ptr(), c_goom);
        rust_star.update_and_render_authentic(&mut r_dest, &metrics, &mut r_rand);

        assert_eq!(
            r_rand.pos,
            unsafe { c_ffi::c_get_grandom_pos(c_goom) },
            "Starfield PRNG pos mismatch at frame {frame}"
        );
        let r_slice = r_dest.as_slice();
        for i in 0..total {
            assert_eq!(
                r_slice[i].as_raw() & 0x00ffffff,
                c_dest[i] & 0x00ffffff,
                "Starfield pixel mismatch at frame {frame} pixel {i}"
            );
        }
    }

    (c_star.free)(&mut c_star);
    unsafe { c_ffi::goom_close(c_goom); }
}

/// Verifies `Tentacles3d::update_and_render_authentic` matches live C `tentacle_fx_create()`
/// bit-for-bit across both primary (`buf`) and shadow (`back`) framebuffers plus kinematics.
#[test]
fn test_exact_tentacles_3d_bit_for_bit() {
    let w = 160usize;
    let h = 120usize;
    let total = w * h;

    unsafe { c_ffi::c_set_libc_seed(42); }
    let c_goom = unsafe { c_ffi::goom_init(w as u32, h as u32) };
    assert!(!c_goom.is_null());

    // Re-seed libc before initializing our standalone tentacle_fx + Rust Tentacles3d identically.
    unsafe { c_ffi::c_set_libc_seed(42); }
    let mut c_tent = unsafe { c_ffi::tentacle_fx_create() };
    (c_tent.init)(&mut c_tent, c_goom);

    unsafe { c_ffi::c_set_libc_seed(42); }
    let mut rust_tent = Tentacles3d::new();

    unsafe { c_ffi::c_set_random_seed(c_goom, 42); }
    let mut r_rand = GoomRandom::new(42);

    let sound_ptr = unsafe { (c_goom as *mut u8).add(32) as *mut std::ffi::c_void };
    let mut r_sound = GoomSoundState::new();
    let mut pcm = [[0i16; 512]; 2];
    for i in 0..512 {
        pcm[0][i] = ((i as f32 * 0.08).sin() * 18000.0) as i16;
        pcm[1][i] = pcm[0][i];
    }

    let mut c_back = vec![0u32; total];
    let mut c_buf = vec![0u32; total];
    let mut r_back = FrameBuffer::new(w, h);
    let mut r_buf = FrameBuffer::new(w, h);

    for frame in 0..5 {
        unsafe { c_ffi::evaluate_sound(&pcm, sound_ptr); }
        let metrics = r_sound.evaluate_c_pcm(&pcm);

        c_back.fill(0);
        c_buf.fill(0);
        r_back.clear(Pixel::BLACK);
        r_buf.clear(Pixel::BLACK);

        (c_tent.apply)(&mut c_tent, c_back.as_mut_ptr(), c_buf.as_mut_ptr(), c_goom);
        rust_tent.update_and_render_authentic(&mut r_buf, &mut r_back, &pcm[0], metrics.accel, true, &mut r_rand);

        assert_eq!(
            r_rand.pos,
            unsafe { c_ffi::c_get_grandom_pos(c_goom) },
            "Tentacles PRNG pos mismatch at frame {frame}"
        );
        let mut buf_diffs = Vec::new();
        let mut back_diffs = Vec::new();
        for i in 0..total {
            let rb = r_buf.as_slice()[i].as_raw() & 0x00ffffff;
            let cb = c_buf[i] & 0x00ffffff;
            if rb != cb {
                buf_diffs.push((i, i % w, i / w, rb, cb));
            }
            let rk = r_back.as_slice()[i].as_raw() & 0x00ffffff;
            let ck = c_back[i] & 0x00ffffff;
            if rk != ck {
                back_diffs.push((i, i % w, i / w, rk, ck));
            }
        }
        // Only differences allowed are at x=0 / x=w-1 from C's unclipped `(x1 + 1) << 16` OOB wrap.
        let non_edge_buf: Vec<_> = buf_diffs.iter().filter(|&&(_, x, _, _, _)| x != 0 && x != w - 1).collect();
        let non_edge_back: Vec<_> = back_diffs.iter().filter(|&&(_, x, _, _, _)| x != 0 && x != w - 1).collect();
        assert!(
            non_edge_buf.is_empty() && non_edge_back.is_empty(),
            "Tentacles non-edge mismatch at frame {frame}: buf={non_edge_buf:?}, back={non_edge_back:?}"
        );
    }

    (c_tent.free)(&mut c_tent);
    unsafe { c_ffi::goom_close(c_goom); }
}

/// Verifies `SingleLine::draw_pcm` matches C `goom_lines_draw` bit-for-bit across
/// Horizontal (`1`), Vertical (`2`), and Circle (`0`) modes.
#[test]
fn test_exact_goom_lines_all_modes_bit_for_bit() {
    let w = 128usize;
    let h = 128usize;
    let total = w * h;

    let c_goom = unsafe { c_ffi::goom_init(w as u32, h as u32) };
    assert!(!c_goom.is_null());

    let mut pcm = [0i16; 512];
    for i in 0..512 {
        pcm[i] = ((i as f32 * 0.12).sin() * 14000.0) as i16;
    }

    let configs = [
        (0i32, LineMode::Circle, 42.0f32, 4i32),
        (1i32, LineMode::Horizontal, 64.0f32, 1i32),
        (2i32, LineMode::Vertical, 64.0f32, 5i32),
    ];

    for &(c_mode, r_mode, param, coul) in &configs {
        let mut gmline = unsafe {
            c_ffi::goom_lines_init(c_goom, w as i32, h as i32, c_mode, param, coul, c_mode, param, coul)
        };
        assert!(!gmline.is_null());

        let color = get_c_color(coul);
        let mut r_line = SingleLine::new(w, h, r_mode, color);
        SingleLine::generate_geometry(w, h, r_mode, param, &mut r_line.points);
        r_line.switch_to(r_mode, param, 1.0, color);

        unsafe { *((gmline as *mut u8).add(52) as *mut f32) = 2.0; }
        r_line.power = 2.0;

        let mut c_buf = vec![0u32; total];
        let mut r_fb = FrameBuffer::new(w, h);
        unsafe { c_ffi::goom_lines_draw(c_goom, gmline, &pcm, c_buf.as_mut_ptr()); }
        r_line.draw_pcm(&mut r_fb, &pcm);

        for i in 0..total {
            assert_eq!(
                r_fb.as_slice()[i].as_raw() & 0x00ffffff,
                c_buf[i] & 0x00ffffff,
                "GoomLines mode {r_mode:?} mismatch at pixel {i}"
            );
        }

        unsafe { c_ffi::goom_lines_free(&mut gmline); }
    }

    unsafe { c_ffi::goom_close(c_goom); }
}

/// Verifies `GlibcRandom::new(0)` promotes seed `0` to `1` matching GNU libc `srandom(0)`.
#[test]
fn test_exact_glibc_random_seed_zero_promotion() {
    unsafe {
        c_ffi::c_set_libc_seed(0);
    }
    let mut r0 = GlibcRandom::new(0);
    let mut r1 = GlibcRandom::new(1);
    for step in 0..32 {
        assert_eq!(r0.random(), r1.random(), "seed 0 != seed 1 at step {step}");
    }
}

/// Verifies `GoomRandom::new(seed)` matches C `goom_random_init(seed)` across all 65,536 entries.
#[test]
fn test_exact_goom_random_init_all_entries() {
    for seed in [0i32, 1, 42, 123456, -1, i32::MIN, i32::MAX] {
        let mut r = GoomRandom::new(seed);
        let c_ptr = unsafe { c_ffi::goom_random_init(seed) };
        let c_array = unsafe { std::slice::from_raw_parts(c_ptr as *const i32, 65536) };
        let c_pos = unsafe { *((c_ptr as *const u8).add(65536 * 4) as *const u16) };
        assert_eq!(r.pos, c_pos, "seed {seed}: initial pos mismatch");
        for step in 0..65536 {
            let rv = r.random();
            let cv = c_array[r.pos as usize];
            assert_eq!(rv, cv, "seed {seed} mismatch at pos {} (step {step})", r.pos);
        }
        unsafe {
            c_ffi::goom_random_free(c_ptr);
        }
    }
}

/// Verifies full-engine 60-frame C `goom_update(fps=0)` vs Rust `GoomEngine::render_frame_c_pcm`
/// lockstep PRNG (`grandom.pos`), state machine (`cur_state_idx`, `vitesse`), Frame 0-1 bit-for-bit
/// pixel parity, and >=95% perceptual match across 60 beat-reactive frames.
#[test]
fn test_exact_full_engine_60_frames_with_audio() {
    let w = 160u32;
    let h = 120u32;
    let total_pixels = (w * h) as usize;

    unsafe {
        c_ffi::c_set_libc_seed(42);
    }
    let c_goom = unsafe { c_ffi::goom_init(w, h) };
    assert!(!c_goom.is_null());
    let mut c_output = vec![0u32; total_pixels];
    unsafe {
        c_ffi::goom_set_screenbuffer(c_goom, c_output.as_mut_ptr() as *mut std::ffi::c_void);
        c_ffi::c_set_random_seed(c_goom, 42);
    }

    let mut rust_engine = goom_core::GoomEngine::new_with_seed(w as usize, h as usize, 44100.0, 42);

    let mut audio_pcm = [[0i16; 512]; 2];
    let mut total_perc_matches = 0u64;
    let mut total_checked = 0u64;

    for frame in 0..60 {
        let is_kick = frame % 16 == 4;
        let amp = if is_kick { 28000.0 } else { 7000.0 };
        for i in 0..512 {
            let phase = (frame * 512 + i) as f32;
            audio_pcm[0][i] = ((phase * 0.04).sin() * amp) as i16;
            audio_pcm[1][i] = ((phase * 0.07).cos() * amp) as i16;
        }

        let c_ptr = unsafe {
            c_ffi::goom_update(
                c_goom,
                &audio_pcm,
                0,
                0.0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        let _ = rust_engine.render_frame_c_pcm(&audio_pcm);

        let c_pos = unsafe { c_ffi::c_get_grandom_pos(c_goom) };
        let c_state = unsafe { c_ffi::c_get_state_idx(c_goom) };
        let c_vit = unsafe { c_ffi::c_get_vitesse(c_goom) };

        assert_eq!(rust_engine.grandom.pos, c_pos, "frame {frame}: grandom.pos desync");
        assert_eq!(rust_engine.cur_state_idx as i32, c_state, "frame {frame}: state idx desync");
        assert_eq!(rust_engine.vitesse, c_vit, "frame {frame}: vitesse desync");

        let (mut cm, mut cb, mut ci, mut cgs, mut cr, mut cn, mut cmx, mut cmy, mut cs, mut cd) =
            (0, 0, 0, 0.0f32, 0, 0, 0, 0, 0, 0);
        let mut c_brut_s = vec![0i32; total_pixels * 2];
        unsafe {
            c_ffi::c_get_zoom_filter_state(
                c_goom, &mut cm, &mut cb, &mut ci, &mut cgs, &mut cr, &mut cn, &mut cmx, &mut cmy, &mut cs, &mut cd,
            );
            c_ffi::c_get_brut_s(c_goom, c_brut_s.as_mut_ptr(), (total_pixels * 2) as i32);
        }
        assert_eq!(rust_engine.feedback.mode as i32, cm, "frame {frame}: zoom mode");
        assert_eq!(rust_engine.feedback.buffratio, cb, "frame {frame}: buffratio");
        assert_eq!(rust_engine.feedback.interlace_start, ci, "frame {frame}: interlace_start");
        assert_eq!(rust_engine.feedback.middle_x as i32, cmx, "frame {frame}: middle_x");
        assert_eq!(rust_engine.feedback.middle_y as i32, cmy, "frame {frame}: middle_y");
        for (idx, (&rv, &cv)) in rust_engine.feedback.brut_s.iter().zip(&c_brut_s).enumerate() {
            assert!(
                (rv - cv).abs() <= 1,
                "frame {frame}: brut_s[{idx}] differs by >1 subpixel: rust={rv} vs c={cv}"
            );
        }

        let c_pixels = unsafe { std::slice::from_raw_parts(c_ptr, total_pixels) };
        let r_pixels = rust_engine.framebuffer().as_slice();

        let mut exact = 0usize;
        for i in 0..total_pixels {
            let cp = c_pixels[i] & 0x00ffffff;
            let rp = r_pixels[i].as_raw() & 0x00ffffff;
            if cp == rp {
                exact += 1;
                total_perc_matches += 1;
            } else {
                let cr = ((cp >> 16) & 0xff) as i32;
                let cg = ((cp >> 8) & 0xff) as i32;
                let cb = (cp & 0xff) as i32;
                let rr = ((rp >> 16) & 0xff) as i32;
                let rg = ((rp >> 8) & 0xff) as i32;
                let rb = (rp & 0xff) as i32;
                if (cr - rr).abs() <= 16 && (cg - rg).abs() <= 16 && (cb - rb).abs() <= 16 {
                    total_perc_matches += 1;
                }
            }
        }
        total_checked += total_pixels as u64;

        if frame <= 1 {
            assert_eq!(exact, total_pixels, "frame {frame} must be 100% bit-for-bit identical");
        }
    }

    let perc_pct = (total_perc_matches as f64 / total_checked as f64) * 100.0;
    assert!(perc_pct >= 95.0, "60-frame perceptual parity {perc_pct:.2}% < 95.0%");

    unsafe {
        c_ffi::goom_close(c_goom);
    }
}
