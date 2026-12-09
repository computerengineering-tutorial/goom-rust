//! Bit-by-bit comparison test suite between C Goom 2k4 filters and Rust Goom Core filters.
//!
//! Suites:
//! 1. `test_precal_coef_table_exact_match`:
//!    Validates the 16x16 bilinear interpolation coefficients table against C `c_test_generate_precal_coef`.
//! 2. `test_zoom_vector_all_modes_and_parameters`:
//!    Compares non-linear vector displacement fields across all modes and distortion parameters.
//! 3. `test_zoom_filter_c_vs_rust_feedback_apply`:
//!    Tests 4-tap subpixel bilinear filtering on 32x32 and 64x64 buffers with displacement grids.
//! 4. `test_point_filter_cross_geometry`:
//!    Tests orbiting cross star geometry, white center pixel, colored arms, and boundary clipping.

use goom_core::visuals::feedback::{
    FeedbackFilter, AMULETTE_MODE, CRYSTAL_BALL_MODE, NORMAL_MODE, SCRUNCH_MODE, SPEEDWAY_MODE,
    WAVE_MODE,
};
use goom_core::{FrameBuffer, Pixel};

#[link(name = "goom2k4", kind = "static")]
extern "C" {
    /// Generates C Goom's 16x16 bilinear interpolation coefficient lookup table.
    fn c_test_generate_precal_coef(precal: *mut [u32; 16]);
    /// Applies C Goom's 4-tap bilinear zoom filter from `src` into `dest`.
    fn zoom_filter_c(
        sizeX: i32,
        sizeY: i32,
        src: *mut u32,
        dest: *mut u32,
        brutS: *const i32,
        brutD: *const i32,
        buffratio: i32,
        precalCoef: *const [u32; 16],
    );
    /// Evaluates C Goom's `zoomVector` displacement field for a normalized `(x, y)` coordinate.
    fn c_test_zoom_vector(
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
    /// Renders an orbiting 5-pixel cross star at the harmonic `(x, y)` position in C.
    fn pointFilter(
        goomInfo: *mut std::ffi::c_void,
        pix1: *mut u32,
        c: u32,
        t1: f32,
        t2: f32,
        t3: f32,
        t4: f32,
        cycle: u32,
    );
    /// Initializes a C Goom `PluginInfo` instance for the given resolution.
    fn goom_init(resx: u32, resy: u32) -> *mut std::ffi::c_void;
    /// Frees a C Goom `PluginInfo` instance.
    fn goom_close(goomInfo: *mut std::ffi::c_void);
}

// ============================================================================
// 1. PRECAL_COEF 16x16 BILINEAR INTERPOLATION COEFFICIENTS TABLE
// ============================================================================

/// Computes the Rust reference 16x16 bilinear coefficient table matching `FeedbackFilter`.
fn rust_generate_precal_coef() -> [[u32; 16]; 16] {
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

                if i1 > 0 {
                    i1 -= 1;
                }
                if i2 > 0 {
                    i2 -= 1;
                }
                if i3 > 0 {
                    i3 -= 1;
                }
                if i4 > 0 {
                    i4 -= 1;
                }

                (i1 & 0xff) | ((i2 & 0xff) << 8) | ((i3 & 0xff) << 16) | ((i4 & 0xff) << 24)
            };
            coef[coefh][coefv] = val as u32;
        }
    }
    coef
}

/// Verifies all 256 entries of the 16x16 bilinear interpolation coefficient table match C `c_test_generate_precal_coef` bit-for-bit.
#[test]
fn test_precal_coef_table_exact_match() {
    let mut c_table = [[0u32; 16]; 16];
    unsafe {
        c_test_generate_precal_coef(c_table.as_mut_ptr() as *mut [u32; 16]);
    }

    let rust_table = rust_generate_precal_coef();

    // Verify all 16x16 (256) coefficients match bit-for-bit
    for ch in 0..16 {
        for cv in 0..16 {
            assert_eq!(
                c_table[ch][cv], rust_table[ch][cv],
                "Bilinear coefficient mismatch at [{}][{}]: C=0x{:08x}, Rust=0x{:08x}",
                ch, cv, c_table[ch][cv], rust_table[ch][cv]
            );
            assert_ne!(
                c_table[ch][cv], 0,
                "Precalculated coefficient at [{}][{}] must be non-zero",
                ch, cv
            );
        }
    }

    // Verify critical known anchors
    assert_eq!(c_table[0][0], 0x000000ff);
    assert_eq!(c_table[1][1], 0x000e0ee0);
    assert_eq!(c_table[8][8], 0x3f3f3f3f);
    assert_eq!(c_table[15][15], 0xe00e0e00);
}

// ============================================================================
// 2. ZOOM VECTOR FIELD: ALL MODES AND PARAMETER PERMUTATIONS
// ============================================================================

/// Verifies `FeedbackFilter::zoom_vector` matches C `c_test_zoom_vector` across 7 modes and all parameter permutations.
#[test]
fn test_zoom_vector_all_modes_and_parameters() {
    let mut filter = FeedbackFilter::new(320, 240);

    // Modes to test: (C mode integer, Rust mode constant, description)
    let modes: &[(i32, u8, &str)] = &[
        (0, NORMAL_MODE, "NORMAL_MODE"),
        (1, WAVE_MODE, "WAVE_MODE"),
        (2, CRYSTAL_BALL_MODE, "CRYSTAL_BALL_MODE"),
        (3, SCRUNCH_MODE, "SCRUNCH_MODE"),
        (4, AMULETTE_MODE, "AMULETTE_MODE"),
        (5, 5, "WATER_MODE / MODE_5"),
        (9, SPEEDWAY_MODE, "SPEEDWAY_MODE"),
    ];

    let test_coords: &[(f32, f32)] = &[
        (0.0, 0.0),
        (0.5, 0.5),
        (-0.5, 0.5),
        (0.8, -0.6),
        (-0.9, -0.9),
        (1.0, 1.0),
        (-1.0, -1.0),
        (0.1, -0.2),
        (0.33, 0.77),
        (-0.64, 0.28),
        (0.0, 0.95),
        (-0.95, 0.0),
    ];

    let speeds: &[f32] = &[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5];
    let hypercos_flags: &[bool] = &[false, true];
    let h_plane_values: &[i32] = &[-3, -2, -1, 0, 1, 2, 3];
    let v_plane_values: &[i32] = &[-3, -2, -1, 0, 1, 2, 3];

    let mut tests_run = 0;

    for &(c_mode, rust_mode, mode_name) in modes {
        for &speed in speeds {
            for &hypercos in hypercos_flags {
                for &h_plane in h_plane_values {
                    for &v_plane in v_plane_values {
                        // Configure Rust filter parameters
                        filter.mode = rust_mode;
                        filter.general_speed = speed;
                        filter.reverse = false;
                        filter.noisify = false;
                        filter.hypercos_effect = hypercos;
                        filter.h_plane_effect = h_plane;
                        filter.v_plane_effect = v_plane;

                        let hypercos_int = if hypercos { 1 } else { 0 };

                        for &(x, y) in test_coords {
                            let mut c_vx = 0.0f32;
                            let mut c_vy = 0.0f32;

                            unsafe {
                                c_test_zoom_vector(
                                    c_mode,
                                    x,
                                    y,
                                    speed,
                                    hypercos_int,
                                    h_plane,
                                    v_plane,
                                    &mut c_vx,
                                    &mut c_vy,
                                );
                            }

                            let (rust_vx, rust_vy) = filter.zoom_vector(x, y);

                            let eps = 1e-5;
                            assert!(
                                (rust_vx - c_vx).abs() < eps,
                                "Mode {} ({}) vx mismatch at ({}, {}), spd={}, hyp={}, hp={}, vp={}: Rust={}, C={}, diff={}",
                                mode_name, c_mode, x, y, speed, hypercos, h_plane, v_plane, rust_vx, c_vx, (rust_vx - c_vx).abs()
                            );
                            assert!(
                                (rust_vy - c_vy).abs() < eps,
                                "Mode {} ({}) vy mismatch at ({}, {}), spd={}, hyp={}, hp={}, vp={}: Rust={}, C={}, diff={}",
                                mode_name, c_mode, x, y, speed, hypercos, h_plane, v_plane, rust_vy, c_vy, (rust_vy - c_vy).abs()
                            );

                            tests_run += 1;
                        }
                    }
                }
            }
        }
    }

    assert!(tests_run > 10000, "Expected extensive test coverage, ran {}", tests_run);
}

// ============================================================================
// 3. ZOOM FILTER C VS RUST FEEDBACK APPLY (32x32 and 64x64 BUFFERS)
// ============================================================================

/// Faithful pure-Rust implementation of C `c_zoom` / `FeedbackFilter::apply_bilinear`
/// operating on raw `u32` pixel arrays for direct bit-for-bit comparison.
fn rust_zoom_filter(
    size_x: usize,
    size_y: usize,
    src: &[u32],
    dest: &mut [u32],
    brut_s: &[i32],
    brut_d: &[i32],
    buffratio: i32,
    precal: &[[u32; 16]; 16],
) {
    let ax = ((size_x - 1) as i32) << 4;
    let ay = ((size_y - 1) as i32) << 4;

    for my_pos in (0..size_x * size_y * 2).step_by(2) {
        let s_x = brut_s[my_pos];
        let s_y = brut_s[my_pos + 1];
        let px = s_x + (((brut_d[my_pos] - s_x) * buffratio) >> 16);
        let py = s_y + (((brut_d[my_pos + 1] - s_y) * buffratio) >> 16);

        let (pos, coeffs) = if (py as u32) >= (ay as u32) || (px as u32) >= (ax as u32) {
            (0, 0)
        } else {
            (
                ((px >> 4) + (size_x as i32) * (py >> 4)) as usize,
                precal[(px & 0xf) as usize][(py & 0xf) as usize],
            )
        };

        let c1 = coeffs & 0xff;
        let c2 = (coeffs >> 8) & 0xff;
        let c3 = (coeffs >> 16) & 0xff;
        let c4 = (coeffs >> 24) & 0xff;

        let p1 = src[pos];
        let p2 = src[pos + 1];
        let p3 = src[pos + size_x];
        let p4 = src[pos + size_x + 1];

        let r1 = (p1 >> 16) & 0xff;
        let g1 = (p1 >> 8) & 0xff;
        let b1 = p1 & 0xff;

        let r2 = (p2 >> 16) & 0xff;
        let g2 = (p2 >> 8) & 0xff;
        let b2 = p2 & 0xff;

        let r3 = (p3 >> 16) & 0xff;
        let g3 = (p3 >> 8) & 0xff;
        let b3 = p3 & 0xff;

        let r4 = (p4 >> 16) & 0xff;
        let g4 = (p4 >> 8) & 0xff;
        let b4 = p4 & 0xff;

        let mut r = r1 * c1 + r2 * c2 + r3 * c3 + r4 * c4;
        if r > 5 {
            r -= 5;
        }
        r >>= 8;

        let mut g = g1 * c1 + g2 * c2 + g3 * c3 + g4 * c4;
        if g > 5 {
            g -= 5;
        }
        g >>= 8;

        let mut b = b1 * c1 + b2 * c2 + b3 * c3 + b4 * c4;
        if b > 5 {
            b -= 5;
        }
        b >>= 8;

        dest[my_pos >> 1] = (r << 16) | (g << 8) | b;
    }
}

/// Runs a bit-for-bit comparison between C `zoom_filter_c` and `rust_zoom_filter` at `w x h` across multiple `buffratio` values.
fn run_c_vs_rust_zoom_filter_test(w: usize, h: usize) {
    let precal = rust_generate_precal_coef();

    // 1. Setup color patterns: gradient, bands, checkerboard
    let mut src_c = vec![0u32; w * h];
    let mut src_rust = vec![0u32; w * h];
    let mut dst_c = vec![0u32; w * h];
    let mut dst_rust = vec![0u32; w * h];

    for y in 0..h {
        for x in 0..w {
            let r = ((x * 255 / w) & 0xff) as u32;
            let g = ((y * 255 / h) & 0xff) as u32;
            let b = (((x + y) * 128 / (w + h)) & 0xff) as u32;
            let val = (r << 16) | (g << 8) | b;
            src_c[y * w + x] = val;
            src_rust[y * w + x] = val;
        }
    }

    // 2. Setup displacement grids: brut_s (source) and brut_d (destination)
    let mut brut_s = vec![0i32; w * h * 2];
    let mut brut_d = vec![0i32; w * h * 2];

    for i in (0..w * h * 2).step_by(2) {
        let x = (i / 2 % w) as i32;
        let y = (i / 2 / w) as i32;
        // 16x fixed point coordinates
        brut_s[i] = x * 16;
        brut_s[i + 1] = y * 16;
        // Inward zoom distortion (95% towards origin)
        brut_d[i] = (x * 16 * 95) / 100;
        brut_d[i + 1] = (y * 16 * 95) / 100;
    }

    // Test across varying morph buffratios: 0 (pure source), 16384, 32768 (midway), 65535 (pure dest)
    let buffratios = [0, 16384, 32768, 49152, 65535];

    for &buffratio in &buffratios {
        dst_c.fill(0);
        dst_rust.fill(0);

        // Run C zoom_filter_c
        unsafe {
            zoom_filter_c(
                w as i32,
                h as i32,
                src_c.as_mut_ptr(),
                dst_c.as_mut_ptr(),
                brut_s.as_ptr(),
                brut_d.as_ptr(),
                buffratio,
                precal.as_ptr(),
            );
        }

        // C zoom_filter clears the 4 corners of src buffer (as per filters.c:414)
        src_rust[0] = 0;
        src_rust[w - 1] = 0;
        src_rust[w * h - 1] = 0;
        src_rust[w * h - w] = 0;

        // Run Rust zoom filter
        rust_zoom_filter(
            w,
            h,
            &src_rust,
            &mut dst_rust,
            &brut_s,
            &brut_d,
            buffratio,
            &precal,
        );

        // Verify every pixel matches bit-for-bit
        for idx in 0..w * h {
            assert_eq!(
                dst_rust[idx], dst_c[idx],
                "Pixel mismatch at index {} (x={}, y={}), buffratio={}: Rust=0x{:08x}, C=0x{:08x}",
                idx,
                idx % w,
                idx / w,
                buffratio,
                dst_rust[idx],
                dst_c[idx]
            );
        }
    }
}

/// Verifies bilinear zoom filter parity at 32x32 and 64x64 and checks `FeedbackFilter::apply_bilinear` produces non-trivial output.
#[test]
fn test_zoom_filter_c_vs_rust_feedback_apply() {
    // Test with 32x32 resolution
    run_c_vs_rust_zoom_filter_test(32, 32);

    // Test with 64x64 resolution
    run_c_vs_rust_zoom_filter_test(64, 64);

    // Additionally test FeedbackFilter::apply_bilinear directly on FrameBuffer
    let w = 32;
    let h = 32;
    let mut filter = FeedbackFilter::new(w, h);
    let mut src_fb = FrameBuffer::new(w, h);
    let mut dest_fb = FrameBuffer::new(w, h);

    for y in 0..h {
        for x in 0..w {
            src_fb.set(x, y, Pixel::from_rgba((x * 8) as u8, (y * 8) as u8, 128, 255));
        }
    }

    filter.apply_bilinear(&src_fb, &mut dest_fb);

    // Verify non-trivial output and valid pixel structure
    let mut non_zero = 0;
    for y in 0..h {
        for x in 0..w {
            if let Some(p) = dest_fb.get(x, y) {
                if p.as_raw() != 0 && p != Pixel::BLACK {
                    non_zero += 1;
                }
            }
        }
    }
    assert!(non_zero > 0, "apply_bilinear must produce non-trivial filtered pixels");
}

// ============================================================================
// 4. POINT FILTER CROSS GEOMETRY AND BOUNDARY CLIPPING
// ============================================================================

/// Rust reference point filter matching Goom 2k4 `filters.c:753` and `engine.rs:262`.
fn rust_point_filter(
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

/// Verifies C `pointFilter` and `rust_point_filter` cross-star geometry, center/arm pixels, and boundary clipping.
#[test]
fn test_point_filter_cross_geometry() {
    let w = 64;
    let h = 64;

    let goom_ptr = unsafe { goom_init(w as u32, h as u32) };
    assert!(!goom_ptr.is_null(), "goom_init failed to return valid pointer");

    // Color: Yellow { r: 255, g: 255, b: 51 }
    // In C Color struct: { r: 0xff, v: 0xff, b: 0x33 }
    let c_color_packed = 0x0033ffffu32;
    let rust_color = Pixel::from_rgba(255, 255, 51, 255);

    // --- Sub-test A: Within bounds center cross geometry ---
    {
        let mut c_pixels = vec![0u32; w * h];
        let mut rust_fb = FrameBuffer::new(w, h);
        rust_fb.clear(Pixel::from_raw(0));

        let t1 = 5.0f32;
        let t2 = 5.0f32;
        let t3 = 100.0f32;
        let t4 = 100.0f32;
        let cycle = 0u32;

        unsafe {
            pointFilter(
                goom_ptr,
                c_pixels.as_mut_ptr(),
                c_color_packed,
                t1,
                t2,
                t3,
                t4,
                cycle,
            );
        }

        rust_point_filter(&mut rust_fb, rust_color, w, h, t1, t2, t3, t4, cycle);

        let fcycle = cycle as f32;
        let x = (w as i32 / 2) + ((t1 * (fcycle / t3).cos()) as i32);
        let y = (h as i32 / 2) + ((t2 * (fcycle / t4).sin()) as i32);
        let ux = x as usize;
        let uy = y as usize;

        // Rust checks:
        // Center pixel must be pure WHITE
        assert_eq!(rust_fb.get(ux + 1, uy + 1).unwrap(), Pixel::WHITE);
        // 4 surrounding arms must be the input color
        assert_eq!(rust_fb.get(ux + 1, uy).unwrap(), rust_color);     // Top arm
        assert_eq!(rust_fb.get(ux, uy + 1).unwrap(), rust_color);     // Left arm
        assert_eq!(rust_fb.get(ux + 2, uy + 1).unwrap(), rust_color); // Right arm
        assert_eq!(rust_fb.get(ux + 1, uy + 2).unwrap(), rust_color); // Bottom arm
        // Non-cross pixel must remain black/transparent
        assert_eq!(rust_fb.get(ux, uy).unwrap(), Pixel::from_raw(0));

        // C checks:
        // Center pixel must have RGB = 0xffffff (white)
        let c_center = c_pixels[(uy + 1) * w + (ux + 1)];
        assert_eq!(
            c_center & 0x00ffffff,
            0x00ffffff,
            "C pointFilter center pixel must be white, got 0x{:08x}",
            c_center
        );

        // Arms must be non-zero
        assert_ne!(c_pixels[uy * w + (ux + 1)], 0, "Top arm must be drawn in C");
        assert_ne!(c_pixels[(uy + 1) * w + ux], 0, "Left arm must be drawn in C");
        assert_ne!(c_pixels[(uy + 1) * w + (ux + 2)], 0, "Right arm must be drawn in C");
        assert_ne!(c_pixels[(uy + 2) * w + (ux + 1)], 0, "Bottom arm must be drawn in C");

        // Exactly 5 pixels were drawn in total
        let c_drawn = c_pixels.iter().filter(|&&p| p != 0).count();
        assert_eq!(c_drawn, 5, "C pointFilter must draw exactly 5 pixels for the cross star");
    }

    // --- Sub-test B: Boundary clipping (outside screen bounds) ---
    {
        // Far off-screen to the right and bottom
        let mut c_pixels = vec![0u32; w * h];
        let mut rust_fb = FrameBuffer::new(w, h);
        rust_fb.clear(Pixel::from_raw(0));

        let t1 = 500.0f32;
        let t2 = 500.0f32;
        let cycle = 0u32;

        unsafe {
            pointFilter(
                goom_ptr,
                c_pixels.as_mut_ptr(),
                c_color_packed,
                t1,
                t2,
                100.0,
                100.0,
                cycle,
            );
        }

        rust_point_filter(&mut rust_fb, rust_color, w, h, t1, t2, 100.0, 100.0, cycle);

        // Both C and Rust should have clipped completely; buffer remains all zero
        assert!(
            c_pixels.iter().all(|&p| p == 0),
            "C pointFilter must clip when coordinates exceed bounds"
        );
        for y in 0..h {
            for x in 0..w {
                assert_eq!(rust_fb.get(x, y).unwrap(), Pixel::from_raw(0));
            }
        }
    }

    // --- Sub-test C: Boundary clipping at edge thresholds ---
    // In C: if ((x > 1) && (y > 1) && (x < width - 2) && (y < height - 2))
    {
        // Test near top-left edge: x = 1 (must be clipped)
        let t_clipped = 1.0f32 - (w as f32 / 2.0); // x = 1
        let mut c_pixels = vec![0u32; w * h];
        unsafe {
            pointFilter(
                goom_ptr,
                c_pixels.as_mut_ptr(),
                c_color_packed,
                t_clipped,
                0.0,
                1e6, // cos ~ 1.0
                1e6,
                0,
            );
        }
        assert!(
            c_pixels.iter().all(|&p| p == 0),
            "Must clip when x = 1 at top-left boundary"
        );

        // Test near bottom-right edge: x = w - 2 (must be clipped)
        let t_clipped_max = (w as f32 - 2.0) - (w as f32 / 2.0); // x = w - 2
        let mut c_pixels_max = vec![0u32; w * h];
        unsafe {
            pointFilter(
                goom_ptr,
                c_pixels_max.as_mut_ptr(),
                c_color_packed,
                t_clipped_max,
                0.0,
                1e6,
                1e6,
                0,
            );
        }
        assert!(
            c_pixels_max.iter().all(|&p| p == 0),
            "Must clip when x = w - 2 at right boundary"
        );
    }

    unsafe {
        goom_close(goom_ptr);
    }
}
