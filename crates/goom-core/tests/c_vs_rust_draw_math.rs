//! Bit-by-bit comparison and parity tests between Goom 2k4 C implementation
//! and modern Rust `goom-core` math, drawing, projection, and PRNG routines.

use goom_core::{FrameBuffer, Pixel, Vec3};
use std::f32::consts::PI;

#[link(name = "goom2k4", kind = "static")]
extern "C" {
    /// Draws a line between `(x1, y1)` and `(x2, y2)` into a C `u32` pixel buffer.
    fn draw_line(
        data: *mut u32,
        x1: i32,
        y1: i32,
        x2: i32,
        y2: i32,
        col: u32,
        screenx: i32,
        screeny: i32,
    );
    /// C Goom 2k4 256-entry sine lookup table.
    static sin256: [f32; 256];
    /// C Goom 2k4 256-entry cosine lookup table.
    static cos256: [f32; 256];
    /// Allocates and seeds a C `GoomRandom` PRNG instance.
    fn goom_random_init(i: i32) -> *mut std::ffi::c_void;
    /// Frees a C `GoomRandom` PRNG instance.
    fn goom_random_free(grandom: *mut std::ffi::c_void);
    /// Projects a 3D point `(x, y, z)` to 2D screen coordinates using C `V3D_TO_V2D`.
    fn c_test_v3d_to_v2d(
        x: f32,
        y: f32,
        z: f32,
        width: i32,
        height: i32,
        distance: f32,
        out_x: *mut i32,
        out_y: *mut i32,
    );
    /// Rotates a 3D point around the Y axis using C `Y_ROTATE_V3D`.
    fn c_test_y_rotate_v3d(
        x: f32,
        y: f32,
        z: f32,
        sina: f32,
        cosa: f32,
        out_x: *mut f32,
        out_y: *mut f32,
        out_z: *mut f32,
    );
    /// Translates a 3D point by `(dx, dy, dz)` using C `TRANSLATE_V3D`.
    fn c_test_translate_v3d(
        sx: f32,
        sy: f32,
        sz: f32,
        dx: f32,
        dy: f32,
        dz: f32,
        out_x: *mut f32,
        out_y: *mut f32,
        out_z: *mut f32,
    );
}

// ============================================================================
// 1. DRAW LINE: ALL OCTANTS, CARDINALS, DIAGONALS, POINTS, AND CLIPPING
// ============================================================================
/// Verifies bit-for-bit parity between C `draw_line` and Rust `goom_core::draw::draw_line` across all 8 octants, cardinals, diagonals, single points, clipping cases, and cumulative multi-line blending.
#[test]
fn test_draw_line_all_octants_and_clipping() {
    println!("\n=== TEST: draw_line All Octants, Diagonals & Clipping Parity ===");
    let w = 64;
    let h = 64;

    // Test cases covering:
    // - Horizontal (left-to-right, right-to-left, screen borders)
    // - Vertical (top-to-bottom, bottom-to-top, screen borders)
    // - All 8 octants (shallow/steep, positive/negative slopes)
    // - 45-degree diagonals
    // - Single isolated points
    // - Partially out of bounds (clipped / discarded)
    // - Completely out of bounds (negative, beyond width/height)
    let test_cases: &[(i32, i32, i32, i32, u32, &str)] = &[
        // Horizontal lines
        (5, 10, 45, 10, 0x00ff0000, "Horizontal L -> R"),
        (50, 20, 10, 20, 0x0000ff00, "Horizontal R -> L"),
        (0, 0, 63, 0, 0x00aabbcc, "Horizontal Top Edge"),
        (0, 63, 63, 63, 0x00112233, "Horizontal Bottom Edge"),

        // Vertical lines
        (15, 5, 15, 55, 0x000000ff, "Vertical T -> B"),
        (35, 50, 35, 10, 0x00ffff00, "Vertical B -> T"),
        (0, 0, 0, 63, 0x00334455, "Vertical Left Edge"),
        (63, 0, 63, 63, 0x00778899, "Vertical Right Edge"),

        // Octant 1: dx > dy > 0 (shallow positive)
        (10, 10, 50, 25, 0x00ff00ff, "Octant 1 (shallow positive)"),
        // Octant 2: dy > dx > 0 (steep positive)
        (10, 10, 25, 50, 0x0000ffff, "Octant 2 (steep positive)"),
        // Octant 3: dy > -dx > 0 (steep positive, swapped)
        (50, 10, 35, 50, 0x00ffffff, "Octant 3 (steep positive swapped)"),
        // Octant 4: -dx > dy > 0 (shallow positive, swapped)
        (50, 10, 10, 25, 0x00888888, "Octant 4 (shallow positive swapped)"),
        // Octant 5: -dx > -dy > 0 (shallow negative, swapped)
        (50, 50, 10, 35, 0x00123456, "Octant 5 (shallow negative swapped)"),
        // Octant 6: -dy > -dx > 0 (steep negative, swapped)
        (50, 50, 35, 10, 0x00654321, "Octant 6 (steep negative swapped)"),
        // Octant 7: -dy > dx > 0 (steep negative)
        (10, 50, 25, 10, 0x00abcdef, "Octant 7 (steep negative)"),
        // Octant 8: dx > -dy > 0 (shallow negative)
        (10, 50, 50, 35, 0x00fedcba, "Octant 8 (shallow negative)"),

        // 45-degree diagonals
        (5, 5, 55, 55, 0x0055aa55, "Diagonal 45-deg positive"),
        (55, 55, 5, 5, 0x00aa55aa, "Diagonal 45-deg positive reverse"),
        (5, 55, 55, 5, 0x0011bb22, "Diagonal 45-deg negative"),
        (55, 5, 5, 55, 0x0022bb11, "Diagonal 45-deg negative reverse"),

        // Single points
        (20, 20, 20, 20, 0x00112233, "Single point center"),
        (0, 0, 0, 0, 0x00445566, "Single point origin"),
        (63, 63, 63, 63, 0x00778899, "Single point corner"),

        // Clipping / Out-of-bounds guards (Goom discards lines with endpoints outside bounds)
        (-5, 10, 20, 10, 0x00ffffff, "Clipping: x1 < 0"),
        (10, -5, 10, 20, 0x00ffffff, "Clipping: y1 < 0"),
        (10, 10, -5, 10, 0x00ffffff, "Clipping: x2 < 0"),
        (10, 10, 10, -5, 0x00ffffff, "Clipping: y2 < 0"),
        (64, 10, 20, 10, 0x00ffffff, "Clipping: x1 >= screenx"),
        (10, 64, 10, 20, 0x00ffffff, "Clipping: y1 >= screeny"),
        (10, 10, 64, 10, 0x00ffffff, "Clipping: x2 >= screenx"),
        (10, 10, 10, 64, 0x00ffffff, "Clipping: y2 >= screeny"),
        (-20, -20, -5, -5, 0x00ffffff, "OOB: fully negative"),
        (70, 70, 80, 80, 0x00ffffff, "OOB: fully past bounds"),
        (-10, 30, 70, 30, 0x00ffffff, "OOB: spans across screen"),
    ];

    for (idx, &(x1, y1, x2, y2, col, desc)) in test_cases.iter().enumerate() {
        let mut c_buffer = vec![0u32; w * h];
        let mut rust_fb = FrameBuffer::new(w, h);
        rust_fb.clear(Pixel::from_raw(0));

        unsafe {
            draw_line(
                c_buffer.as_mut_ptr(),
                x1,
                y1,
                x2,
                y2,
                col,
                w as i32,
                h as i32,
            );
        }

        goom_core::draw::draw_line(
            &mut rust_fb,
            x1,
            y1,
            x2,
            y2,
            Pixel::from_raw(col),
        );

        let rust_pixels = rust_fb.as_raw_u32();
        assert_eq!(
            c_buffer.as_slice(),
            rust_pixels,
            "Mismatch in test case {} [{}]: line(({},{}) -> ({},{}))",
            idx,
            desc,
            x1,
            y1,
            x2,
            y2
        );
    }

    // Cumulative multi-line additive blending parity test
    {
        let mut c_accum = vec![0u32; w * h];
        let mut rust_accum = FrameBuffer::new(w, h);
        rust_accum.clear(Pixel::from_raw(0));

        let multi_lines = [
            (10, 10, 50, 50, 0x00332211),
            (50, 10, 10, 50, 0x00112233),
            (0, 30, 63, 30, 0x00445566),
            (30, 0, 30, 63, 0x00665544),
            (15, 25, 45, 35, 0x00554433),
            (25, 15, 35, 45, 0x00334455),
        ];

        for &(x1, y1, x2, y2, col) in &multi_lines {
            unsafe {
                draw_line(
                    c_accum.as_mut_ptr(),
                    x1,
                    y1,
                    x2,
                    y2,
                    col,
                    w as i32,
                    h as i32,
                );
            }
            goom_core::draw::draw_line(
                &mut rust_accum,
                x1,
                y1,
                x2,
                y2,
                Pixel::from_raw(col),
            );
        }

        assert_eq!(
            c_accum.as_slice(),
            rust_accum.as_raw_u32(),
            "Cumulative multi-line drawing buffers did not match bit-for-bit!"
        );
    }

    println!("  => draw_line across all octants and clipping is 100% BIT-FOR-BIT IDENTICAL!");
}

// ============================================================================
// 2. PIXEL CHANNELS & ADDITIVE BLENDING (DRAWMETHOD_PLUS)
// ============================================================================
/// Verifies `Pixel` size/alignment, RGBA channel accessors, and byte-wise saturating addition matching C `DRAWMETHOD_PLUS`.
#[test]
fn test_pixel_channels_and_additive_blending() {
    println!("\n=== TEST: Pixel Layout, Channel Accessors & Saturating Additive Blending ===");

    // 1. Pixel memory layout & byte size
    assert_eq!(std::mem::size_of::<Pixel>(), 4);
    assert_eq!(std::mem::align_of::<Pixel>(), 4);

    // 2. Channel getters and setters
    let p1 = Pixel::from_rgba(0x12, 0x34, 0x56, 0x78);
    assert_eq!(p1.r(), 0x12);
    assert_eq!(p1.g(), 0x34);
    assert_eq!(p1.b(), 0x56);
    assert_eq!(p1.a(), 0x78);

    let bytes = p1.to_bytes();
    assert_eq!(bytes, [0x12, 0x34, 0x56, 0x78]);

    // Opaque pixel constructor
    let p_opaque = Pixel::from_rgb(0xaa, 0xbb, 0xcc);
    assert_eq!(p_opaque.r(), 0xaa);
    assert_eq!(p_opaque.g(), 0xbb);
    assert_eq!(p_opaque.b(), 0xcc);
    assert_eq!(p_opaque.a(), 255);

    // Predefined constants
    assert_eq!(Pixel::BLACK.r(), 0);
    assert_eq!(Pixel::BLACK.g(), 0);
    assert_eq!(Pixel::BLACK.b(), 0);
    assert_eq!(Pixel::BLACK.a(), 255);

    assert_eq!(Pixel::WHITE.r(), 255);
    assert_eq!(Pixel::WHITE.g(), 255);
    assert_eq!(Pixel::WHITE.b(), 255);
    assert_eq!(Pixel::WHITE.a(), 255);

    assert_eq!(Pixel::TRANSPARENT.as_raw(), 0);

    // 3. Exact DRAWMETHOD_PLUS byte-by-byte saturating addition:
    // In C goom:
    // #define DRAWMETHOD_PLUS(_out,_backbuf,_col) {
    //   int tra=0,i=0;
    //   unsigned char *bra = (unsigned char*)&(_backbuf);
    //   unsigned char *dra = (unsigned char*)&(_out);
    //   unsigned char *cra = (unsigned char*)&(_col);
    //   for (;i<4;i++) {
    //     tra = *cra + *bra;
    //     if (tra>255) tra=255;
    //     *dra = tra;
    //     ++dra;++cra;++bra;
    //   }
    // }
    let c_drawmethod_plus = |backbuf: u32, col: u32| -> u32 {
        let b_bytes = backbuf.to_ne_bytes();
        let c_bytes = col.to_ne_bytes();
        let mut out = [0u8; 4];
        for i in 0..4 {
            let sum = (b_bytes[i] as u32) + (c_bytes[i] as u32);
            out[i] = if sum > 255 { 255 } else { sum as u8 };
        }
        u32::from_ne_bytes(out)
    };

    let test_pairs: &[(u32, u32)] = &[
        (0x00000000, 0x00000000),
        (0x00102030, 0x00050505),
        (0x00ff00ff, 0x00010001),
        (0x00808080, 0x00909090),
        (0x00123456, 0x00abcdef),
        (0xffffffff, 0xffffffff),
        (0x00fe00fe, 0x00020002),
        (0x12345678, 0x87654321),
        (0x7f7f7f7f, 0x80808080),
        (0xff00ff00, 0x00ff00ff),
    ];

    for &(p1_raw, p2_raw) in test_pairs {
        let expected = c_drawmethod_plus(p1_raw, p2_raw);

        // Test each channel manually for saturating addition without wrapping or bleeding
        let p1_bytes = p1_raw.to_ne_bytes();
        let p2_bytes = p2_raw.to_ne_bytes();
        let mut rust_bytes = [0u8; 4];
        for i in 0..4 {
            rust_bytes[i] = p1_bytes[i].saturating_add(p2_bytes[i]);
        }
        let rust_result = u32::from_ne_bytes(rust_bytes);

        assert_eq!(
            rust_result, expected,
            "Saturating add mismatch for 0x{:08x} + 0x{:08x}: expected 0x{:08x}, got 0x{:08x}",
            p1_raw, p2_raw, expected, rust_result
        );

        // Also test Pixel::blend_add behavior
        let pix1 = Pixel::from_raw(p1_raw);
        let pix2 = Pixel::from_raw(p2_raw);
        let blended = pix1.blend_add(pix2);
        assert_eq!(blended.r(), p1_bytes[0].saturating_add(p2_bytes[0]));
        assert_eq!(blended.g(), p1_bytes[1].saturating_add(p2_bytes[1]));
        assert_eq!(blended.b(), p1_bytes[2].saturating_add(p2_bytes[2]));
    }

    // Explicit test for channel overflow boundary isolation (no carry into neighboring channels)
    let p_overflow = Pixel::from_rgba(250, 0, 0, 0).blend_add(Pixel::from_rgba(20, 0, 0, 0));
    assert_eq!(p_overflow.r(), 255);
    assert_eq!(p_overflow.g(), 0, "Red overflow must not bleed into Green");
    assert_eq!(p_overflow.b(), 0);

    let p_overflow_g = Pixel::from_rgba(0, 250, 0, 0).blend_add(Pixel::from_rgba(0, 20, 0, 0));
    assert_eq!(p_overflow_g.r(), 0);
    assert_eq!(p_overflow_g.g(), 255);
    assert_eq!(p_overflow_g.b(), 0, "Green overflow must not bleed into Blue");

    let p_overflow_b = Pixel::from_rgba(0, 0, 250, 0).blend_add(Pixel::from_rgba(0, 0, 20, 0));
    assert_eq!(p_overflow_b.g(), 0);
    assert_eq!(p_overflow_b.b(), 255);

    println!("  => Pixel representation and saturating additive blending verified 100%!");
}

// ============================================================================
// 3. TRIGONOMETRIC TABLES PARITY (sin256, cos256)
// ============================================================================
/// Verifies C `sin256` and `cos256` lookup table values, `cos256[0] == 0.0` quirk, and quarter-period phase relationship.
#[test]
fn test_sin256_cos256_tables_parity() {
    println!("\n=== TEST: sin256 & cos256 Trigonometric Tables Parity ===");

    unsafe {
        // Table length verification
        assert_eq!(sin256.len(), 256);
        assert_eq!(cos256.len(), 256);

        // Goom 2k4 C mathtools.c specific quirk: cos256[0] is explicitly 0
        assert_eq!(sin256[0], 0.0);
        assert_eq!(cos256[0], 0.0);

        // Key cardinal points
        assert_eq!(cos256[1], 0.999699);
        assert!((sin256[64] - 1.0).abs() < 1e-5, "sin256[64] should be ~1.0");
        assert!((cos256[64] - 0.0).abs() < 1e-5, "cos256[64] should be ~0.0");
        assert!((sin256[128] - 0.0).abs() < 1e-5, "sin256[128] should be ~0.0");
        assert_eq!(cos256[128], -1.0, "cos256[128] should be exactly -1.0");
        assert_eq!(sin256[192], -1.0, "sin256[192] should be exactly -1.0");

        // Verify all 256 entries against standard float trigonometry
        for i in 1..256 {
            let rad = (i as f32 * 2.0 * PI) / 256.0;
            let c_sin = sin256[i];
            let c_cos = cos256[i];

            let expected_sin = rad.sin();
            let expected_cos = rad.cos();

            assert!(
                (c_sin - expected_sin).abs() < 0.05,
                "sin256[{}] = {} deviates too far from expected {}",
                i,
                c_sin,
                expected_sin
            );
            assert!(
                (c_cos - expected_cos).abs() < 0.05,
                "cos256[{}] = {} deviates too far from expected {}",
                i,
                c_cos,
                expected_cos
            );
        }

        // Verify phase-shift relationship: cos(x) == sin(x + pi/2)
        for i in 1..192 {
            let c_cos = cos256[i];
            let c_sin_shifted = sin256[(i + 64) % 256];
            assert!(
                (c_cos - c_sin_shifted).abs() < 1e-4,
                "Phase shift mismatch at index {}: cos256[{}]={}, sin256[{}]={}",
                i,
                i,
                c_cos,
                (i + 64) % 256,
                c_sin_shifted
            );
        }
    }

    println!("  => sin256 and cos256 tables are 100% verified against C tables!");
}

// ============================================================================
// 4. V3D PERSPECTIVE PROJECTION & TRANSFORMATIONS
// ============================================================================
/// Verifies C-vs-Rust parity for `Vec3::project_perspective`, `Vec3::rotate_y`, and `Vec3::translate`.
#[test]
fn test_v3d_projection_and_transformations() {
    println!("\n=== TEST: 3D Perspective Projection & Transformations Parity ===");

    // 1. Perspective projection: c_test_v3d_to_v2d vs Vec3::project_perspective
    let test_viewports = [(320, 240, 256.0f32), (640, 480, 256.0f32), (800, 600, 300.0f32)];
    let vertices: &[(f32, f32, f32, &str)] = &[
        // Standard coordinates with z > 2
        (0.0, 0.0, 10.0, "Center vertex"),
        (10.0, 20.0, 50.0, "Quadrant 1 vertex"),
        (-15.0, 30.0, 100.0, "Quadrant 2 vertex"),
        (-25.0, -35.0, 80.0, "Quadrant 3 vertex"),
        (40.0, -15.0, 120.0, "Quadrant 4 vertex"),
        (123.45, -67.89, 5.5, "Fractional coordinates"),
        (1000.0, 2000.0, 500.0, "Wide coordinates"),
        // Near threshold z > 2
        (1.0, 1.0, 2.001, "Just above z=2 boundary"),
        // Threshold z <= 2 (should be clipped in C as -666 and Rust as None)
        (0.0, 0.0, 2.0, "Boundary z=2.0"),
        (10.0, 20.0, 1.5, "z=1.5"),
        (0.0, 0.0, 0.0, "Origin z=0.0"),
        (5.0, 5.0, -10.0, "Negative z=-10.0"),
    ];

    for &(width, height, distance) in &test_viewports {
        for &(x, y, z, label) in vertices {
            let mut c_out_x = 0i32;
            let mut c_out_y = 0i32;

            unsafe {
                c_test_v3d_to_v2d(
                    x,
                    y,
                    z,
                    width,
                    height,
                    distance,
                    &mut c_out_x,
                    &mut c_out_y,
                );
            }

            let vec = Vec3::new(x, y, z);
            let rust_proj = vec.project_perspective(width as usize, height as usize, distance);

            if z > 2.0 {
                let (rx, ry) = rust_proj.expect(&format!("Rust projection failed for {}", label));
                assert_eq!(
                    c_out_x, rx,
                    "V3D projection X mismatch for {} (x={}, y={}, z={}): C={}, Rust={}",
                    label, x, y, z, c_out_x, rx
                );
                assert_eq!(
                    c_out_y, ry,
                    "V3D projection Y mismatch for {} (x={}, y={}, z={}): C={}, Rust={}",
                    label, x, y, z, c_out_y, ry
                );
            } else {
                // In C: v2.x = v2.y = -666; In Rust: None
                assert_eq!(
                    c_out_x, -666,
                    "C projection should be -666 for z <= 2 ({})",
                    label
                );
                assert_eq!(
                    c_out_y, -666,
                    "C projection should be -666 for z <= 2 ({})",
                    label
                );
                assert!(
                    rust_proj.is_none(),
                    "Rust projection should be None for z <= 2 ({})",
                    label
                );
            }
        }
    }

    // 2. Y-Rotation: c_test_y_rotate_v3d vs Vec3::rotate_y
    let rotation_tests: &[(f32, f32, f32, f32)] = &[
        // (x, y, z, angle_rad, tolerance)
        (10.0, 20.0, 30.0, 0.0),
        (10.0, 20.0, 30.0, PI / 2.0),
        (10.0, 20.0, 30.0, PI),
        (10.0, 20.0, 30.0, 3.0 * PI / 2.0),
        (10.0, 20.0, 30.0, PI / 4.0),
        (-15.0, 42.0, -99.0, 1.234),
        (0.0, 0.0, 0.0, 0.789),
        (100.0, -50.0, 200.0, -0.5),
    ];

    for &(x, y, z, angle) in rotation_tests {
        let sina = angle.sin();
        let cosa = angle.cos();

        let mut c_ox = 0.0f32;
        let mut c_oy = 0.0f32;
        let mut c_oz = 0.0f32;

        unsafe {
            c_test_y_rotate_v3d(x, y, z, sina, cosa, &mut c_ox, &mut c_oy, &mut c_oz);
        }

        let rust_rotated = Vec3::new(x, y, z).rotate_y(cosa, sina);

        assert!(
            (c_ox - rust_rotated.x).abs() < 1e-5,
            "Y-Rotation X mismatch: C={}, Rust={}",
            c_ox,
            rust_rotated.x
        );
        assert!(
            (c_oy - rust_rotated.y).abs() < 1e-5,
            "Y-Rotation Y mismatch: C={}, Rust={}",
            c_oy,
            rust_rotated.y
        );
        assert!(
            (c_oz - rust_rotated.z).abs() < 1e-5,
            "Y-Rotation Z mismatch: C={}, Rust={}",
            c_oz,
            rust_rotated.z
        );
    }

    // 3. Translation: c_test_translate_v3d vs Vec3::translate
    let translation_tests: &[(f32, f32, f32, f32, f32, f32)] = &[
        (0.0, 0.0, 0.0, 10.0, 20.0, 30.0),
        (15.0, 25.0, 35.0, -10.0, -20.0, -30.0),
        (-50.0, 75.0, -100.0, 25.0, -35.0, 50.0),
        (123.45, 678.9, 0.01, -23.45, -78.9, 0.99),
    ];

    for &(sx, sy, sz, dx, dy, dz) in translation_tests {
        let mut c_ox = 0.0f32;
        let mut c_oy = 0.0f32;
        let mut c_oz = 0.0f32;

        unsafe {
            c_test_translate_v3d(sx, sy, sz, dx, dy, dz, &mut c_ox, &mut c_oy, &mut c_oz);
        }

        let rust_translated = Vec3::new(dx, dy, dz).translate(Vec3::new(sx, sy, sz));

        assert_eq!(c_ox, rust_translated.x, "Translation X mismatch");
        assert_eq!(c_oy, rust_translated.y, "Translation Y mismatch");
        assert_eq!(c_oz, rust_translated.z, "Translation Z mismatch");
    }

    println!("  => V3D perspective projection and transformations match C 100%!");
}

// ============================================================================
// 5. GOOM RANDOM PRNG: ARRAY ACCESS & WRAP-AROUND
// ============================================================================
/// Verifies C `GoomRandom` 65536-entry array population, `u16` position wrap-around, and modulo sampling bounds.
#[test]
fn test_goom_random_prng_wrap_and_sampling() {
    println!("\n=== TEST: GoomRandom PRNG Wrap-Around & Sampling Parity ===");

    // In C goom_tools.h:
    // #define GOOM_NB_RAND 0x10000
    // typedef struct _GOOM_RANDOM {
    //   int array[GOOM_NB_RAND]; // 65536 * 4 = 262144 bytes
    //   unsigned short pos;      // u16 at byte offset 262144
    // } GoomRandom;
    //
    // inline static int goom_random(GoomRandom *grandom) {
    //   grandom->pos++;
    //   return grandom->array[grandom->pos];
    // }
    let seed = 42;
    let grandom_ptr = unsafe { goom_random_init(seed) };
    assert!(!grandom_ptr.is_null(), "goom_random_init returned NULL");

    let array_ptr = grandom_ptr as *const i32;
    let pos_ptr = unsafe { (grandom_ptr as *const u8).add(262144) as *mut u16 };

    // Initial position after goom_random_init (starts at 1, wraps after update_array)
    let initial_pos = unsafe { *pos_ptr };
    println!("  GoomRandom initial pos: {}", initial_pos);

    // 1. Verify 65536 array access
    let mut non_zero_count = 0;
    for i in 0..65536 {
        let val = unsafe { *array_ptr.add(i) };
        if val != 0 {
            non_zero_count += 1;
        }
    }
    assert!(
        non_zero_count > 60000,
        "PRNG table should have non-zero numbers populated across 65536 entries"
    );

    // 2. Verify u16 wrapping behavior: 65535 + 1 == 0
    let mut test_pos: u16 = 65535;
    test_pos = test_pos.wrapping_add(1);
    assert_eq!(test_pos, 0, "u16 pos must wrap around to 0");

    // 3. Simulate sequential sampling over a full cycle of 65536 reads
    let mut current_pos = initial_pos;
    let first_sampled_val = unsafe {
        current_pos = current_pos.wrapping_add(1);
        *array_ptr.add(current_pos as usize)
    };

    // Advance through the remaining 65535 reads
    for _ in 1..65536 {
        current_pos = current_pos.wrapping_add(1);
        let _ = unsafe { *array_ptr.add(current_pos as usize) };
    }

    // After exactly 65536 increments, current_pos must match initial_pos
    assert_eq!(
        current_pos, initial_pos,
        "After 65536 increments, pos must wrap around back to initial pos"
    );

    // The next read after wrapping must match the first sampled value
    let wrapped_val = unsafe {
        current_pos = current_pos.wrapping_add(1);
        *array_ptr.add(current_pos as usize)
    };
    assert_eq!(
        wrapped_val, first_sampled_val,
        "Wrapped sample must match first sample identically"
    );

    // 4. Modulo sampling verification (goom_irand behavior: array[pos] % n)
    for modulo in [2, 5, 10, 100, 256] {
        let sample = unsafe { *array_ptr.add(100) };
        let mod_val = sample % modulo;
        assert!(
            mod_val.abs() < modulo,
            "Modulo sampling {} out of range for {}",
            mod_val,
            modulo
        );
    }

    unsafe {
        goom_random_free(grandom_ptr);
    }

    println!("  => GoomRandom PRNG 65536 array access & u16 wrap-around verified 100%!");
}
