//! End-to-end integration and divergence analysis tests comparing C `goom_update` against Rust `GoomEngine`.

use goom_core::GoomEngine;

#[link(name = "goom2k4", kind = "static")]
extern "C" {
    /// Initializes a C Goom `PluginInfo` instance for the given resolution.
    fn goom_init(resx: u32, resy: u32) -> *mut std::ffi::c_void;
    /// Frees a C Goom `PluginInfo` instance.
    fn goom_close(goomInfo: *mut std::ffi::c_void);
    /// Advances the C Goom engine by one frame using 512 stereo `i16` samples and returns the rendered pixel buffer.
    fn goom_update(
        goomInfo: *mut std::ffi::c_void,
        data: *const [[i16; 512]; 2],
        forceMode: i32,
        fps: f32,
        songTitle: *mut std::os::raw::c_char,
        message: *mut std::os::raw::c_char,
    ) -> *mut u32;
    /// Binds an external pixel buffer as the C Goom screen output target.
    fn goom_set_screenbuffer(goomInfo: *mut std::ffi::c_void, buffer: *mut std::ffi::c_void) -> i32;
    /// Seeds the C Goom internal `GoomRandom` PRNG for deterministic comparison.
    fn c_set_random_seed(goomInfo: *mut std::ffi::c_void, seed: u32);
    /// Seeds the C standard library `srand` PRNG for deterministic comparison.
    fn c_set_libc_seed(seed: u32);
    /// Reads the current C tentacle color state (`col`, `color`, `colorlow`) from `PluginInfo`.
    fn c_get_tentacle_colors(
        goomInfo: *mut std::ffi::c_void,
        out_col: *mut u32,
        out_color: *mut u32,
        out_colorlow: *mut u32,
    );
    /// Reads C Goom's `GoomRandom.pos`.
    fn c_get_grandom_pos(goomInfo: *mut std::ffi::c_void) -> u16;
    /// Reads C Goom's `zoomFilterData.vitesse`.
    fn c_get_vitesse(goomInfo: *mut std::ffi::c_void) -> i32;
    /// Reads C Goom's update/state-machine fields.
    fn c_get_update_info(
        info: *mut std::ffi::c_void,
        lockvar: *mut i32,
        goomvar: *mut i32,
        stateSelectionRnd: *mut i32,
        stateSelectionBlocker: *mut i32,
        curStateIdx: *mut i32,
    );
}

// ============================================================================
// INTEGRATION TEST 1: C GOOM_UPDATE VS RUST GOOM_ENGINE INITIALIZATION & FIRST FRAME
// ============================================================================
/// Runs frame 0 of C `goom_update` and Rust `GoomEngine::render_frame_c_pcm` with identical seeds and reports pixel match and color delta statistics.
#[test]
fn test_integration_first_frame_pixel_by_pixel() {
    println!("\n=== INTEGRATION TEST 1: C vs Rust First Frame Pixel Comparison ===");

    let w = 320u32;
    let h = 240u32;

    unsafe { c_set_libc_seed(42); }
    let c_goom = unsafe { goom_init(w, h) };
    assert!(!c_goom.is_null(), "C goom_init failed");
    let mut c_output = vec![0u32; (w * h) as usize];
    unsafe {
        goom_set_screenbuffer(c_goom, c_output.as_mut_ptr() as *mut std::ffi::c_void);
        c_set_random_seed(c_goom, 42);
    }

    let mut rust_engine = GoomEngine::new(w as usize, h as usize, 44100.0);

    // Synthetic audio: gentle 440 Hz tone
    let mut audio_pcm = [[0i16; 512]; 2];
    for i in 0..512 {
        let sample = ((i as f32 * 0.05).sin() * 15000.0) as i16;
        audio_pcm[0][i] = sample;
        audio_pcm[1][i] = sample;
    }

    let c_pixel_ptr = unsafe {
        goom_update(
            c_goom,
            &audio_pcm,
            0,
            0.0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    assert!(!c_pixel_ptr.is_null(), "C goom_update returned null pixel pointer");

    let _ = rust_engine.render_frame_c_pcm(&audio_pcm);
    let rust_pixels = rust_engine.framebuffer().as_slice();

    let mut c_col = 0u32;
    let mut c_color = 0u32;
    let mut c_colorlow = 0u32;
    unsafe {
        c_get_tentacle_colors(c_goom, &mut c_col, &mut c_color, &mut c_colorlow);
    }
    println!("  C Tentacle colors: col=0x{:06x}, color=0x{:06x}, colorlow=0x{:06x}", c_col, c_color, c_colorlow);
    println!("  Rust Tentacle colors: col=0x{:06x}", rust_engine.tentacles.col);

    let total_pixels = (w * h) as usize;
    let c_pixels = unsafe { std::slice::from_raw_parts(c_pixel_ptr, total_pixels) };

    let mut c_nonzero = 0;
    let mut rust_nonzero = 0;
    let mut exact_matches = 0;
    let mut delta_r_sum: u64 = 0;
    let mut delta_g_sum: u64 = 0;
    let mut delta_b_sum: u64 = 0;

    let mut c_colors = std::collections::BTreeMap::new();
    let mut rust_colors = std::collections::BTreeMap::new();
    for i in 0..total_pixels {
        let cp = c_pixels[i] & 0x00ffffff;
        let rp = rust_pixels[i].as_raw() & 0x00ffffff;
        if cp != 0 {
            c_nonzero += 1;
            *c_colors.entry(cp).or_insert(0usize) += 1;
        }
        if rp != 0 {
            rust_nonzero += 1;
            *rust_colors.entry(rp).or_insert(0usize) += 1;
        }

        if cp == rp {
            exact_matches += 1;
        } else {
            let cr = ((cp >> 16) & 0xff) as i64;
            let cg = ((cp >> 8) & 0xff) as i64;
            let cb = (cp & 0xff) as i64;

            let rr = ((rp >> 16) & 0xff) as i64;
            let rg = ((rp >> 8) & 0xff) as i64;
            let rb = (rp & 0xff) as i64;

            delta_r_sum += (cr - rr).abs() as u64;
            delta_g_sum += (cg - rg).abs() as u64;
            delta_b_sum += (cb - rb).abs() as u64;
        }
    }
    let mut c_sorted: Vec<_> = c_colors.into_iter().collect();
    c_sorted.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
    let mut rust_sorted: Vec<_> = rust_colors.into_iter().collect();
    rust_sorted.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
    println!("  C Top 5 colors by count: {:?}", &c_sorted[..5.min(c_sorted.len())]);
    println!("  Rust Top 5 colors by count: {:?}", &rust_sorted[..5.min(rust_sorted.len())]);

    println!("  Frame 0 Results (Resolution {}x{}):", w, h);
    println!("    C non-zero pixels:    {}", c_nonzero);
    println!("    Rust non-zero pixels: {}", rust_nonzero);
    println!("    Exact matching pixels: {} / {} ({:.2}%)", exact_matches, total_pixels, (exact_matches as f64 / total_pixels as f64) * 100.0);
    println!("    Total color diff: R={}, G={}, B={}", delta_r_sum, delta_g_sum, delta_b_sum);

    assert_eq!(
        exact_matches, total_pixels,
        "Frame 0 must match C goom_update bit-for-bit when fps=0.0"
    );

    unsafe {
        goom_close(c_goom);
    }
}

// ============================================================================
// INTEGRATION TEST 2: MULTI-FRAME RENDERING DIVERGENCE ANALYSIS (30 FRAMES)
// ============================================================================
/// Streams 30 frames of varying synthetic audio through both C and Rust engines and reports per-frame pixel parity.
#[test]
fn test_integration_multiframe_divergence_analysis() {
    println!("\n=== INTEGRATION TEST 2: Multi-Frame Divergence Analysis over 30 Frames ===");

    let w = 160u32;
    let h = 120u32;
    let total_pixels = (w * h) as usize;

    unsafe { c_set_libc_seed(42); }
    let c_goom = unsafe { goom_init(w, h) };
    assert!(!c_goom.is_null());
    let mut c_output = vec![0u32; total_pixels];
    unsafe {
        goom_set_screenbuffer(c_goom, c_output.as_mut_ptr() as *mut std::ffi::c_void);
        c_set_random_seed(c_goom, 42);
    }

    let mut rust_engine = GoomEngine::new(w as usize, h as usize, 44100.0);

    let mut audio_pcm = [[0i16; 512]; 2];

    for frame in 0..30 {
        // Vary audio across frames to simulate real music
        for i in 0..512 {
            let freq = 0.02 + (frame as f32) * 0.005;
            let amp = if frame % 8 == 4 { 25000.0 } else { 8000.0 };
            audio_pcm[0][i] = ((i as f32 * freq).sin() * amp) as i16;
            audio_pcm[1][i] = ((i as f32 * freq * 1.5).cos() * amp) as i16;
        }

        let c_pixel_ptr = unsafe {
            goom_update(
                c_goom,
                &audio_pcm,
                0,
                0.0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };

        let _ = rust_engine.render_frame_c_pcm(&audio_pcm);
        let rust_pixels = rust_engine.framebuffer().as_slice();
        let c_pixels = unsafe { std::slice::from_raw_parts(c_pixel_ptr, total_pixels) };

        let mut matches = 0;
        let mut c_active = 0;
        let mut rust_active = 0;

        for i in 0..total_pixels {
            let cp = c_pixels[i] & 0x00ffffff;
            let rp = rust_pixels[i].as_raw() & 0x00ffffff;
            if cp != 0 { c_active += 1; }
            if rp != 0 { rust_active += 1; }
            if cp == rp {
                matches += 1;
            }
        }

        let match_pct = (matches as f64 / total_pixels as f64) * 100.0;
        if frame == 0 {
            assert!(match_pct >= 90.0, "Frame 0 match {match_pct:.2}% < 90%");
        }
        if frame % 5 == 0 || frame < 3 {
            println!(
                "  Frame {:2}: Match={:5.2}% (Matches: {:5}/{:5}) | C active: {:5} | Rust active: {:5}",
                frame, match_pct, matches, total_pixels, c_active, rust_active
            );
        }
    }

    unsafe {
        goom_close(c_goom);
    }
}

// ============================================================================
// INTEGRATION TEST 3: INTERNAL STATE MACHINE & CYCLE SYNCHRONIZATION
// ============================================================================
/// Runs 20 frames through both C and Rust engines and verifies `GoomEngine::cycle` increments accurately.
#[test]
fn test_integration_state_machine_cycle_sync() {
    println!("\n=== INTEGRATION TEST 3: State Machine & Cycle Sync ===");

    let w = 320u32;
    let h = 240u32;

    unsafe { c_set_libc_seed(42); }
    let c_goom = unsafe { goom_init(w, h) };
    let mut c_output = vec![0u32; (w * h) as usize];
    unsafe {
        goom_set_screenbuffer(c_goom, c_output.as_mut_ptr() as *mut std::ffi::c_void);
        c_set_random_seed(c_goom, 42);
    }
    let mut rust_engine = GoomEngine::new_with_seed(w as usize, h as usize, 44100.0, 42);

    let mut audio_pcm = [[0i16; 512]; 2];

    for cycle in 0..20 {
        let amp = if cycle % 5 == 2 { 25000.0 } else { 3000.0 };
        for i in 0..512 {
            audio_pcm[0][i] = (((i as f32) * 0.05).sin() * amp) as i16;
            audio_pcm[1][i] = (((i as f32) * 0.08).cos() * amp) as i16;
        }
        let _ = unsafe {
            goom_update(
                c_goom,
                &audio_pcm,
                0,
                0.0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        let _ = rust_engine.render_frame_c_pcm(&audio_pcm);

        let mut c_lock = 0i32;
        let mut c_goomvar = 0i32;
        let mut c_rnd = 0i32;
        let mut c_blk = 0i32;
        let mut c_state = 0i32;
        unsafe {
            c_get_update_info(c_goom, &mut c_lock, &mut c_goomvar, &mut c_rnd, &mut c_blk, &mut c_state);
        }
        let c_vit = unsafe { c_get_vitesse(c_goom) };
        let _ = unsafe { c_get_grandom_pos(c_goom) };

        assert_eq!(rust_engine.cycle, (cycle + 1) as u64);
        assert_eq!(rust_engine.cur_state_idx as i32, c_state, "cycle {cycle}: state idx mismatch");
        assert_eq!(rust_engine.vitesse, c_vit, "cycle {cycle}: vitesse mismatch");
        assert_eq!(rust_engine.lockvar, c_lock, "cycle {cycle}: lockvar mismatch");
        assert_eq!(rust_engine.goomvar as i32, c_goomvar, "cycle {cycle}: goomvar mismatch");
        assert_eq!(rust_engine.state_selection_rnd, c_rnd, "cycle {cycle}: state_selection_rnd mismatch");
        assert_eq!(rust_engine.state_selection_blocker, c_blk, "cycle {cycle}: state_selection_blocker mismatch");
    }

    println!("  => All 20 cycles verified: state machine, lockvar, goomvar, vitesse 100% locked with C!");

    unsafe {
        goom_close(c_goom);
    }
}
