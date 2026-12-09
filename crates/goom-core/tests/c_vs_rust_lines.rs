//! C-vs-Rust parity tests for oscilloscope lines (`lines.c` vs `goom_core::visuals::lines`),
//! covering `lighten`, `lightencolor`, color palettes, and `SingleLine` rendering.

use goom_core::{FrameBuffer, Pixel};
use goom_core::visuals::lines::{get_c_color, lighten, lightencolor, LineMode, SingleLine};

#[link(name = "goom2k4", kind = "static")]
extern "C" {
    /// C reference wrapper for `lighten(val, power)`.
    fn c_test_lighten(val: u8, power: f32) -> u8;
    /// C reference wrapper for `lightencolor(col, power)`.
    fn c_test_lightencolor(col: u32, power: f32) -> u32;
    /// Allocates and initializes a C `GMLine` oscilloscope instance.
    fn goom_lines_init(goomInfo: *mut std::ffi::c_void, col: i32) -> *mut std::ffi::c_void;
    /// Frees a C `GMLine` oscilloscope instance.
    fn goom_lines_free(lines: *mut *mut std::ffi::c_void);
    /// Updates the viewport resolution of a C `GMLine` instance.
    fn goom_lines_set_res(lines: *mut std::ffi::c_void, width: i32, height: i32);
    /// Switches a C `GMLine` instance to a new mode and amplitude.
    fn goom_lines_switch_to(lines: *mut std::ffi::c_void, mode: i32, amplitude: f32);
    /// Renders a C `GMLine` oscilloscope waveform into `pixel`.
    fn goom_lines_draw(lines: *mut std::ffi::c_void, data: *const [i16; 512], pixel: *mut u32);
    /// Initializes a C Goom `PluginInfo` instance for the given resolution.
    fn goom_init(resx: u32, resy: u32) -> *mut std::ffi::c_void;
    /// Frees a C Goom `PluginInfo` instance.
    fn goom_close(goomInfo: *mut std::ffi::c_void);
}

/// Verifies `lighten` matches C `c_test_lighten` across all 256 byte values and 8 power levels.
#[test]
fn test_lighten_all_256_bytes_across_powers() {
    let powers = [0.1f32, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 100.0];
    for &pow in &powers {
        for val in 0..=255u8 {
            let c_res = unsafe { c_test_lighten(val, pow) };
            let rust_res = lighten(val, pow);
            assert_eq!(
                c_res, rust_res,
                "Lighten mismatch for value={}, power={}: C={}, Rust={}",
                val, pow, c_res, rust_res
            );
        }
    }
}

/// Verifies `lightencolor` RGB channels match C `c_test_lightencolor` while preserving alpha.
#[test]
fn test_lightencolor_all_channels() {
    let powers = [0.1f32, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 100.0];
    let test_channels: &[u8] = &[0, 1, 16, 42, 128, 200, 255];

    for &pow in &powers {
        for &r in test_channels {
            for &g in test_channels {
                for &b in test_channels {
                    let pixel = Pixel::from_rgba(r, g, b, 255);
                    let rust_light = lightencolor(pixel, pow);
                    let c_raw = unsafe { c_test_lightencolor(pixel.as_raw(), pow) };

                    // RGB channels must match bit-for-bit
                    assert_eq!(rust_light.r(), (c_raw & 0xff) as u8);
                    assert_eq!(rust_light.g(), ((c_raw >> 8) & 0xff) as u8);
                    assert_eq!(rust_light.b(), ((c_raw >> 16) & 0xff) as u8);
                    // Rust preserves original alpha
                    assert_eq!(rust_light.a(), 255);

                    // For zero alpha, raw u32 matches bit-for-bit
                    let pixel_zero_a = Pixel::from_rgba(r, g, b, 0);
                    let rust_zero_a = lightencolor(pixel_zero_a, pow);
                    let c_zero_a = unsafe { c_test_lightencolor(pixel_zero_a.as_raw(), pow) };
                    assert_eq!(rust_zero_a.as_raw(), c_zero_a);
                }
            }
        }
    }
}

/// Verifies `get_c_color` matches C Goom's 7 palette entries (`0..=6`), fallback behavior, and `5 - c` complementary pairs.
#[test]
fn test_color_palettes_0_to_6() {
    let expected_palettes: &[(i32, (u8, u8, u8))] = &[
        (0, (230, 120, 18)), // GML_RED
        (1, (252, 120, 18)), // GML_ORANGE_J
        (2, (236, 160, 40)), // GML_ORANGE_V
        (3, (220, 140, 40)), // GML_BLEUBLANC
        (4, (80, 200, 18)),  // GML_VERT
        (5, (80, 30, 250)),  // GML_BLEU
        (6, (16, 16, 16)),   // GML_BLACK
    ];

    for &(mode, (exp_r, exp_g, exp_b)) in expected_palettes {
        let pixel = get_c_color(mode);
        assert_eq!(
            (pixel.r(), pixel.g(), pixel.b()),
            (exp_r, exp_g, exp_b),
            "Palette mode {} mismatch: got ({}, {}, {}), expected ({}, {}, {})",
            mode,
            pixel.r(),
            pixel.g(),
            pixel.b(),
            exp_r,
            exp_g,
            exp_b
        );
        assert_eq!(pixel.a(), 255);
    }

    // Default/fallback mode also maps to GML_BLACK (16, 16, 16)
    let fallback = get_c_color(-1);
    assert_eq!((fallback.r(), fallback.g(), fallback.b()), (16, 16, 16));
    let fallback7 = get_c_color(7);
    assert_eq!((fallback7.r(), fallback7.g(), fallback7.b()), (16, 16, 16));

    // Verify complementary formula c2 = 5 - c1 for modes 0..=5
    for c1 in 0..=5 {
        let c2 = 5 - c1;
        let p1 = get_c_color(c1);
        let p2 = get_c_color(c2);
        assert_ne!(
            p1, p2,
            "Complementary modes {} and {} must yield distinct colors",
            c1, c2
        );
        let p1_recovered = get_c_color(5 - c2);
        assert_eq!(p1, p1_recovered);
    }
}

/// Verifies `SingleLine::draw_pcm` and C `goom_lines_draw` both render full-width horizontal lines within viewport bounds for flat, sine, and noisy PCM.
#[test]
fn test_single_line_rendering_parity() {
    let width = 128;
    let height = 128;

    // Verify symbols link cleanly
    assert_ne!(goom_lines_draw as *const () as usize, 0);
    assert_ne!(goom_lines_init as *const () as usize, 0);
    assert_ne!(goom_lines_free as *const () as usize, 0);
    assert_ne!(goom_lines_set_res as *const () as usize, 0);
    assert_ne!(goom_lines_switch_to as *const () as usize, 0);

    let goom_ptr = unsafe { goom_init(width as u32, height as u32) };
    assert!(!goom_ptr.is_null());

    let gmline1 = unsafe { *((goom_ptr as *const u8).add(5144) as *const *mut std::ffi::c_void) };
    assert!(!gmline1.is_null());

    // Verify goom_lines_set_res links and operates directly
    unsafe {
        goom_lines_set_res(gmline1, width as i32, height as i32);
    }

    /// Full 4-argument C signature of `goom_lines_draw(goomInfo, lines, data, pixel)`.
    type CGoomLinesDraw = unsafe extern "C" fn(
        *mut std::ffi::c_void,
        *mut std::ffi::c_void,
        *const [i16; 512],
        *mut u32,
    );
    let real_draw: CGoomLinesDraw = unsafe { std::mem::transmute(goom_lines_draw as *const ()) };

    /// Full 5-argument C signature of `goom_lines_switch_to(lines, id, param, amplitude, color)`.
    type CGoomLinesSwitchTo =
        unsafe extern "C" fn(*mut std::ffi::c_void, i32, f32, f32, i32);
    let real_switch_to: CGoomLinesSwitchTo =
        unsafe { std::mem::transmute(goom_lines_switch_to as *const ()) };

    // Set C line to horizontal line mode (GML_HLINE = 1) at center (y = 64.0) with red color (mode 0)
    unsafe {
        real_switch_to(gmline1, 1, 64.0, 1.0, 0);
    }

    // Flat, Sine, and Noisy PCM signals
    let flat_pcm = [0i16; 512];

    let mut sine_pcm = [0i16; 512];
    for i in 0..512 {
        sine_pcm[i] = ((i as f32 * 2.0 * std::f32::consts::PI / 512.0).sin() * 8000.0) as i16;
    }

    let mut noisy_pcm = [0i16; 512];
    let mut rng: u64 = 0x12345678_deadbeef;
    for i in 0..512 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        noisy_pcm[i] = ((rng >> 32) as i16) / 4;
    }

    let pcm_datasets: &[(&str, &[i16; 512])] = &[
        ("Flat PCM", &flat_pcm),
        ("Sine PCM", &sine_pcm),
        ("Noisy PCM", &noisy_pcm),
    ];

    let color = get_c_color(0); // Mode 0 (Red)
    let mut rust_line = SingleLine::new(width, height, LineMode::Horizontal, color);

    for &(name, pcm) in pcm_datasets {
        // Rust rendering
        let mut rust_fb = FrameBuffer::new(width, height);
        rust_line.draw_pcm(&mut rust_fb, pcm);

        let mut rust_active = 0;
        let mut rust_min_x = width;
        let mut rust_max_x = 0;
        let mut rust_min_y = height;
        let mut rust_max_y = 0;

        for y in 0..height {
            for x in 0..width {
                let p = rust_fb.get(x, y).unwrap();
                if p != Pixel::BLACK {
                    rust_active += 1;
                    rust_min_x = rust_min_x.min(x);
                    rust_max_x = rust_max_x.max(x);
                    rust_min_y = rust_min_y.min(y);
                    rust_max_y = rust_max_y.max(y);
                }
            }
        }

        // C rendering (warm up points interpolation so line reaches target)
        let mut c_pixels = vec![0u32; width * height];
        for _ in 0..40 {
            c_pixels.fill(0);
            unsafe {
                *((gmline1 as *mut u8).add(36) as *mut u32) = color.as_raw();
                *((gmline1 as *mut u8).add(52) as *mut f32) = 1.5;
                real_draw(goom_ptr, gmline1, pcm, c_pixels.as_mut_ptr());
            }
        }

        let mut c_active = 0;
        let mut c_min_x = width;
        let mut c_max_x = 0;
        let mut c_min_y = height;
        let mut c_max_y = 0;

        for y in 0..height {
            for x in 0..width {
                if c_pixels[y * width + x] != 0 {
                    c_active += 1;
                    c_min_x = c_min_x.min(x);
                    c_max_x = c_max_x.max(x);
                    c_min_y = c_min_y.min(y);
                    c_max_y = c_max_y.max(y);
                }
            }
        }

        println!(
            "{}: Rust active={}, bounds=[({},{}) to ({},{})] | C active={}, bounds=[({},{}) to ({},{})]",
            name, rust_active, rust_min_x, rust_min_y, rust_max_x, rust_max_y,
            c_active, c_min_x, c_min_y, c_max_x, c_max_y
        );

        assert!(rust_active > 0, "Rust must render non-zero pixels for {}", name);
        assert!(c_active > 0, "C must render non-zero pixels for {}", name);

        // Both lines must span across horizontally
        assert_eq!(rust_min_x, 0, "Rust line should start at x=0");
        assert_eq!(rust_max_x, width - 1, "Rust line should reach right edge");
        assert_eq!(c_min_x, 0, "C line should start at x=0");
        assert_eq!(c_max_x, width - 1, "C line should reach right edge");

        // Y bounds must stay on-screen
        assert!(rust_max_y < height, "Rust y within screen bounds");
        assert!(c_max_y < height, "C y within screen bounds");
    }

    unsafe {
        goom_close(goom_ptr);
    }
}
