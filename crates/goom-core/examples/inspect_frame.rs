//! Diagnostic frame-by-frame parity inspector comparing C `goom2k4` against Rust [`GoomEngine`].
//!
//! Decodes `song.m4a`, seeds both engines identically (`42`), and steps through
//! 600 frames while logging PRNG positions, scene states, tentacle/IFS/convolve
//! internals, and pixel-level differences to pinpoint any divergence.

use goom_core::GoomEngine;
use std::path::Path;

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// Decodes an audio file at `path` via `symphonia` into interleaved stereo `i16` PCM frames (`[L, R]`).
fn load_song_pcm(path: &Path) -> Result<Vec<[i16; 2]>, Box<dyn std::error::Error>> {
    let file = std::fs::File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe().format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())?;
    let mut format = probed.format;
    let track = format.default_track().ok_or("No default audio track")?;
    let track_id = track.id;
    let mut decoder = symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default())?;

    let mut pcm = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    while let Ok(packet) = format.next_packet() {
        if packet.track_id() != track_id { continue; }
        if let Ok(decoded) = decoder.decode(&packet) {
            let spec = *decoded.spec();
            let num_channels = spec.channels.count();
            if sample_buf.is_none() {
                sample_buf = Some(SampleBuffer::<f32>::new(decoded.capacity() as u64, spec));
            }
            if let Some(ref mut buf) = sample_buf {
                buf.copy_interleaved_ref(decoded);
                let samples = buf.samples();
                if num_channels == 1 {
                    for &s in samples {
                        let val = (s * 32767.0).clamp(-32768.0, 32767.0) as i16;
                        pcm.push([val, val]);
                    }
                } else {
                    for chunk in samples.chunks(num_channels) {
                        let l = (chunk[0] * 32767.0).clamp(-32768.0, 32767.0) as i16;
                        let r = (if chunk.len() > 1 { chunk[1] } else { chunk[0] } * 32767.0).clamp(-32768.0, 32767.0) as i16;
                        pcm.push([l, r]);
                    }
                }
            }
        }
    }
    Ok(pcm)
}


// FFI bindings to the reference C `libgoom2k4.a` library and its debug inspection helpers.
#[link(name = "goom2k4", kind = "static")]
extern "C" {
    /// Initializes a C `PluginInfo` instance at resolution `resx` x `resy`.
    fn goom_init(resx: u32, resy: u32) -> *mut std::ffi::c_void;
    /// Frees a C `PluginInfo` instance created by [`goom_init`].
    fn goom_close(goomInfo: *mut std::ffi::c_void);
    /// Sets the caller-owned output pixel buffer for `goomInfo`.
    fn goom_set_screenbuffer(goomInfo: *mut std::ffi::c_void, buffer: *mut std::ffi::c_void) -> i32;
    /// Renders one C Goom frame from a 512-sample stereo `i16` block and returns the active pixel buffer pointer.
    fn goom_update(
        goomInfo: *mut std::ffi::c_void,
        data: *const [[i16; 512]; 2],
        forceMode: i32,
        fps: f32,
        songTitle: *mut std::os::raw::c_char,
        message: *mut std::os::raw::c_char,
    ) -> *mut u32;
    /// Seeds the C Goom internal `grandom` table/state.
    fn c_set_random_seed(goomInfo: *mut std::ffi::c_void, seed: u32);
    /// Seeds `libc`'s `srand` for deterministic C initialization.
    fn c_set_libc_seed(seed: u32);
    /// Returns the current C `grandom` cursor position.
    fn c_get_grandom_pos(goomInfo: *mut std::ffi::c_void) -> u16;
    /// Returns the active C visual state index.
    fn c_get_state_idx(goomInfo: *mut std::ffi::c_void) -> i32;
    /// Returns the C zoom speed (`vitesse`) parameter.
    fn c_get_vitesse(goomInfo: *mut std::ffi::c_void) -> i32;
    /// Retrieves C internal pixel buffer pointers (`p1`, `p2`, `output`).
    fn c_get_buffers(goomInfo: *mut std::ffi::c_void, p1: *mut *mut u32, p2: *mut *mut u32, output: *mut *mut u32);
    /// Enables (`1`) or disables (`0`) C-side PRNG/debug trace logging.
    fn c_set_debug_trace(val: i32);
    /// Reads C tentacle grid dimensions and center coordinates for `grid_idx`.
    fn c_get_tentacle_grid_param(
        info: *mut std::ffi::c_void,
        grid_idx: i32,
        out_sizex: *mut i32,
        out_defx: *mut i32,
        out_sizez: *mut i32,
        out_defz: *mut i32,
        out_cx: *mut f32,
        out_cy: *mut f32,
        out_cz: *mut f32,
    );
    /// Reads C tentacle color state (`col`, `color`, `colorlow`).
    fn c_get_tentacle_colors(
        info: *mut std::ffi::c_void,
        out_col: *mut u32,
        out_color: *mut u32,
        out_colorlow: *mut u32,
    );
    /// Reads C tentacle animation/lock state fields.
    fn c_get_tentacle_state(
        info: *mut std::ffi::c_void,
        out_cycle: *mut f32,
        out_lig: *mut f32,
        out_distt: *mut f32,
        out_distt2: *mut f32,
        out_rot: *mut f32,
        out_happens: *mut i32,
        out_rotation: *mut i32,
        out_lock: *mut i32,
    );
    /// Reads a transformed and screen-projected tentacle grid vertex from C.
    fn c_get_tentacle_grid_vertex(
        info: *mut std::ffi::c_void,
        grid_idx: i32,
        vertex_idx: i32,
        out_x: *mut f32,
        out_y: *mut f32,
        out_z: *mut f32,
        out_sx: *mut f32,
        out_sy: *mut f32,
        out_sz: *mut f32,
    );
    /// Reads C zoom filter state and midpoint/sample parameters.
    fn c_get_zoom_filter_state(
        info: *mut std::ffi::c_void,
        mode: *mut i32,
        buffratio: *mut i32,
        interlace_start: *mut i32,
        general_speed: *mut f32,
        reverse: *mut i32,
        noisify: *mut i32,
        middleX: *mut i32,
        middleY: *mut i32,
        s_sample: *mut i32,
        d_sample: *mut i32,
    );
    /// Copies `count` entries from C's `brutS` zoom lookup table into `out_buf`.
    fn c_get_brut_s(info: *mut std::ffi::c_void, out_buf: *mut i32, count: i32);
    /// Reads C sound analysis metrics (`volume`, `accelvar`, `speedvar`, `goom_limit`, etc.).
    fn c_get_sound_info(
        info: *mut std::ffi::c_void,
        volume: *mut f32,
        accelvar: *mut f32,
        speedvar: *mut f32,
        goom_limit: *mut f32,
        timeSinceLastGoom: *mut i32,
        totalgoom: *mut i32,
        allTimesMax: *mut i32,
    );
    /// Reads C IFS fractal state (`ifs_incr`, `decay_ifs`, `recay_ifs`).
    fn c_get_ifs_state(
        info: *mut std::ffi::c_void,
        ifs_incr: *mut i32,
        decay_ifs: *mut i32,
        recay_ifs: *mut i32,
    );
    /// Reads C convolve filter parameters (`factor`, `factor_adj`, `light`, `theta`, `visibility`).
    fn c_get_convolve_info(
        info: *mut std::ffi::c_void,
        out_factor: *mut f32,
        out_factor_adj: *mut f32,
        out_light: *mut f32,
        out_theta: *mut i32,
        out_visibility: *mut f32,
    );
    /// Reads C derived sound parameters (`last_goom`, `goom_power`, `time_since_goom`).
    fn c_get_sound_params(
        info: *mut std::ffi::c_void,
        out_last_goom: *mut f32,
        out_goom_power: *mut f32,
        out_time_since_goom: *mut i32,
    );
    /// Reads C update/state-machine counters (`lockvar`, `goomvar`, `stateSelectionRnd`, etc.).
    fn c_get_update_info(
        info: *mut std::ffi::c_void,
        lockvar: *mut i32,
        goomvar: *mut i32,
        stateSelectionRnd: *mut i32,
        stateSelectionBlocker: *mut i32,
        curStateIdx: *mut i32,
    );
}

/// Runs a 600-frame side-by-side C vs. Rust inspection pass on `song.m4a` at 320x240.
fn main() {
    let w = 320u32;
    let h = 240u32;
    let total_pixels = (w * h) as usize;

    unsafe { c_set_libc_seed(42); }
    let c_goom = unsafe { goom_init(w, h) };
    let mut c_output = vec![0u32; total_pixels];
    unsafe {
        goom_set_screenbuffer(c_goom, c_output.as_mut_ptr() as *mut std::ffi::c_void);
        c_set_random_seed(c_goom, 42);
    }

    let mut p1_ptr: *mut u32 = std::ptr::null_mut();
    let mut p2_ptr: *mut u32 = std::ptr::null_mut();
    let mut out_ptr: *mut u32 = std::ptr::null_mut();
    unsafe { c_get_buffers(c_goom, &mut p1_ptr, &mut p2_ptr, &mut out_ptr); }

    let mut rust_engine = GoomEngine::new_with_seed(w as usize, h as usize, 44100.0, 42);

    println!("Initial state:");
    let c_pos0 = unsafe { c_get_grandom_pos(c_goom) };
    let r_pos0 = rust_engine.grandom.pos;
    let c_st0 = unsafe { c_get_state_idx(c_goom) };
    let r_st0 = rust_engine.cur_state_idx;
    println!("  C grandom pos: {}, Rust grandom pos: {}", c_pos0, r_pos0);
    println!("  C state idx: {}, Rust state idx: {}", c_st0, r_st0);

    println!("C Tentacle Grids:");
    for i in 0..6 {
        let (mut sx, mut dx, mut sz, mut dz) = (0i32, 0i32, 0i32, 0i32);
        let (mut cx, mut cy, mut cz) = (0.0f32, 0.0f32, 0.0f32);
        unsafe {
            c_get_tentacle_grid_param(c_goom, i, &mut sx, &mut dx, &mut sz, &mut dz, &mut cx, &mut cy, &mut cz);
        }
        println!("  Grid {}: sizex={}, defx={}, sizez={}, defz={}, center=({}, {}, {})", i, sx, dx, sz, dz, cx, cy, cz);
    }
    let (mut col, mut color, mut colorlow) = (0u32, 0u32, 0u32);
    unsafe { c_get_tentacle_colors(c_goom, &mut col, &mut color, &mut colorlow); }
    println!("C initial tentacle colors: col=0x{:x}, color=0x{:x}, colorlow=0x{:x}", col, color, colorlow);

    let song_path = std::env::var("GOOM_SONG_PATH").unwrap_or_else(|_| "demo_audio/song.m4a".to_string());
    let pcm_data = load_song_pcm(Path::new(&song_path)).expect("Failed to load song.m4a");
    println!("Loaded {} samples from song.m4a", pcm_data.len());

    for frame in 0..600 {
        let sample_offset = frame * 512;
        let mut audio_pcm = [[0i16; 512]; 2];
        for i in 0..512 {
            if sample_offset + i < pcm_data.len() {
                audio_pcm[0][i] = pcm_data[sample_offset + i][0];
                audio_pcm[1][i] = pcm_data[sample_offset + i][1];
            }
        }

        let c_pos_before = unsafe { c_get_grandom_pos(c_goom) };
        let r_pos_before = rust_engine.grandom.pos;

        let mut c_zf_mode = 0i32;
        let mut c_zf_buffratio = 0i32;
        let mut c_zf_istart = 0i32;
        let mut c_zf_gspeed = 0.0f32;
        let mut c_zf_rev = 0i32;
        let mut c_zf_noise = 0i32;
        let mut c_zf_mx = 0i32;
        let mut c_zf_my = 0i32;
        let mut c_zf_s = 0i32;
        let mut c_zf_d = 0i32;
        unsafe {
            c_get_zoom_filter_state(
                c_goom,
                &mut c_zf_mode,
                &mut c_zf_buffratio,
                &mut c_zf_istart,
                &mut c_zf_gspeed,
                &mut c_zf_rev,
                &mut c_zf_noise,
                &mut c_zf_mx,
                &mut c_zf_my,
                &mut c_zf_s,
                &mut c_zf_d,
            );
        }
        if frame >= 125 && frame <= 133 {
            let (mut c_fac, mut c_adj, mut c_light, mut c_th, mut c_vis) = (0.0f32, 0.0f32, 0.0f32, 0i32, 0.0f32);
            unsafe {
                c_get_convolve_info(c_goom, &mut c_fac, &mut c_adj, &mut c_light, &mut c_th, &mut c_vis);
            }
            let (mut c_vol, mut c_accel, mut c_speed, mut c_lim) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut c_t_goom, mut c_tot_goom, mut c_all_max) = (0i32, 0i32, 0i32);
            unsafe {
                c_get_sound_info(c_goom, &mut c_vol, &mut c_accel, &mut c_speed, &mut c_lim, &mut c_t_goom, &mut c_tot_goom, &mut c_all_max);
            }
            let c_last_goom = 1.0 - (c_t_goom as f32 / 20.0);
            let r_last_goom = 1.0 - (rust_engine.last_metrics.time_since_last_goom as f32 / 20.0);
            let r_fac = rust_engine.convolve.factor_p;
            println!("  [F{:02} DETAIL] C: fac={:.6}, t_goom={}, lg={:.4} | Rust: fac={:.6}, t_goom={}, lg={:.4}, pwr={:.6}",
                frame, c_fac, c_t_goom, c_last_goom,
                r_fac, rust_engine.last_metrics.time_since_last_goom, r_last_goom, rust_engine.last_metrics.goom_power);
        }

        if frame == 438 {
            println!("=== FRAME 438 C CALLS ===");
            unsafe { c_set_debug_trace(1); }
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

        if frame == 438 {
            unsafe { c_set_debug_trace(0); }
            println!("=== END FRAME 438 C CALLS ===");
            println!("=== FRAME 438 R CALLS ===");
            rust_engine.grandom.trace = true;
        }

        let _ = rust_engine.render_frame_c_pcm(&audio_pcm);

        if frame == 438 {
            rust_engine.grandom.trace = false;
            println!("=== END FRAME 438 R CALLS ===");
        }

        if frame == 140 || frame == 150 || frame == 160 || frame == 175 {
            let (mut c_fac, mut c_adj, mut c_light, mut c_th, mut c_vis) = (0.0f32, 0.0f32, 0.0f32, 0i32, 0.0f32);
            let (mut c_lg, mut c_gp, mut c_tsg) = (0.0f32, 0.0f32, 0i32);
            unsafe {
                c_get_convolve_info(c_goom, &mut c_fac, &mut c_adj, &mut c_light, &mut c_th, &mut c_vis);
                c_get_sound_params(c_goom, &mut c_lg, &mut c_gp, &mut c_tsg);
            }
            let r_fac = rust_engine.convolve.factor_p;
            let r_lg = 1.0 - (rust_engine.last_metrics.time_since_last_goom as f32 / 20.0);
            let c_p1 = unsafe { std::slice::from_raw_parts(p1_ptr, total_pixels) };
            let r_p1 = rust_engine.buf_src().as_slice();
            let p1_eq = (0..total_pixels).filter(|&i| (c_p1[i] & 0xffffff) == (r_p1[i].as_raw() & 0xffffff)).count();
            println!(
                "  [AFTER F{:03}] C: fac={:.4} th={} vis={:.4} | R: fac={:.4} th={} vis={:.4} | p1_eq={}/{}",
                frame, c_fac, c_th, c_vis, r_fac, rust_engine.convolve.theta, rust_engine.convolve.visibility, p1_eq, total_pixels
            );
            let _ = (c_adj, c_light, c_lg, c_gp, c_tsg, r_lg);
        }

        if frame == 64 {
            // rust_engine.grandom.trace = false;
            // println!("=== END FRAME 64 R CALLS ===");
        }

        let c_pos_after = unsafe { c_get_grandom_pos(c_goom) };
        let r_pos_after = rust_engine.grandom.pos;
        let c_st = unsafe { c_get_state_idx(c_goom) };
        let r_st = rust_engine.cur_state_idx;
        let c_vit = unsafe { c_get_vitesse(c_goom) };
        let r_vit = rust_engine.vitesse;

        let c_pixels = unsafe { std::slice::from_raw_parts(c_pixel_ptr, total_pixels) };
        let rust_pixels = rust_engine.framebuffer().as_slice();

        let mut exact_matches = 0;
        let mut perceptual_matches = 0;
        for i in 0..total_pixels {
            let cp = c_pixels[i] & 0x00ffffff;
            let rp = rust_pixels[i].as_raw() & 0x00ffffff;
            if cp == rp {
                exact_matches += 1;
                perceptual_matches += 1;
            } else {
                let cr = ((cp >> 16) & 0xff) as i32;
                let cg = ((cp >> 8) & 0xff) as i32;
                let cb = (cp & 0xff) as i32;
                let rr = ((rp >> 16) & 0xff) as i32;
                let rg = ((rp >> 8) & 0xff) as i32;
                let rb = (rp & 0xff) as i32;
                if (cr - rr).abs() <= 16 && (cg - rg).abs() <= 16 && (cb - rb).abs() <= 16 {
                    perceptual_matches += 1;
                }
            }
        }
        let exact_pct = (exact_matches as f64 / total_pixels as f64) * 100.0;
        let perc_pct = (perceptual_matches as f64 / total_pixels as f64) * 100.0;

        let prng_c_diff = c_pos_after.wrapping_sub(c_pos_before);
        let prng_r_diff = r_pos_after.wrapping_sub(r_pos_before);

        if frame == 64 || frame == 65 || frame == 70 || frame == 84 {
            let (mut c_incr, mut c_decay, mut c_recay) = (0i32, 0i32, 0i32);
            unsafe {
                c_get_ifs_state(c_goom, &mut c_incr, &mut c_decay, &mut c_recay);
            }
            println!("  [F{:02} IFS] C: incr={}, decay={}, recay={} | Rust: incr={}, decay={}, recay={}",
                frame, c_incr, c_decay, c_recay, rust_engine.ifs_incr, rust_engine.decay_ifs, rust_engine.recay_ifs);
        }

        if frame >= 50 && frame <= 65 {
            let (mut c_cyc, mut c_lig, mut c_dt, mut c_dt2, mut c_rot) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut c_hap, mut c_rota, mut c_lck) = (0i32, 0i32, 0i32);
            unsafe {
                c_get_tentacle_state(c_goom, &mut c_cyc, &mut c_lig, &mut c_dt, &mut c_dt2, &mut c_rot, &mut c_hap, &mut c_rota, &mut c_lck);
            }
            println!("  [F{:02} C-TENT] lig={:.4}, hap={}, rota={}, lck={}, cyc={:.4}",
                frame, c_lig, c_hap, c_rota, c_lck, c_cyc);
            println!("  [F{:02} R-TENT] lig={:.4}, hap={}, rota={}, lck={}, cyc={:.4}",
                frame, rust_engine.tentacles.lig, rust_engine.tentacles.happens, rust_engine.tentacles.rotation,
                rust_engine.tentacles.lock, rust_engine.tentacles.cycle);
        }

        if frame >= 75 && frame <= 84 {
            let c_p1 = unsafe { std::slice::from_raw_parts(p1_ptr, total_pixels) };
            let c_p2 = unsafe { std::slice::from_raw_parts(p2_ptr, total_pixels) };
            let r_p1 = rust_engine.buf_src().as_slice();
            let r_p2 = rust_engine.buf_dst().as_slice();
            println!("  [F{:02} P1] C p1=0x{:08x}, p2=0x{:08x} | R p1=0x{:08x}, p2=0x{:08x}",
                frame, c_p1[1], c_p2[1], r_p1[1].as_raw(), r_p2[1].as_raw());
        }

        if frame >= 130 && frame <= 175 && (frame % 5 == 0 || frame == 132 || frame == 133 || frame == 148 || frame == 149) {
            let (mut cm, mut cb, mut ci, mut cgs, mut cr, mut cn, mut cmx, mut cmy, mut cs, mut cd) =
                (0i32, 0i32, 0i32, 0.0f32, 0i32, 0i32, 0i32, 0i32, 0i32, 0i32);
            unsafe {
                c_get_zoom_filter_state(c_goom, &mut cm, &mut cb, &mut ci, &mut cgs, &mut cr, &mut cn, &mut cmx, &mut cmy, &mut cs, &mut cd);
            }
            println!(
                "  [F{:03} ZOOM] C: m={} br={} il={} spd={:.4} rev={} noi={} mid=({},{}) s={} d={} | R: m={} br={} il={} spd={:.4} rev={} noi={} mid=({},{}) s={} d={}",
                frame, cm, cb, ci, cgs, cr, cn, cmx, cmy, cs, cd,
                rust_engine.feedback.mode, rust_engine.feedback.buffratio, rust_engine.feedback.interlace_start,
                rust_engine.feedback.general_speed, rust_engine.feedback.reverse, rust_engine.feedback.noisify,
                rust_engine.feedback.middle_x, rust_engine.feedback.middle_y,
                rust_engine.feedback.brut_s[0], rust_engine.feedback.brut_d[0]
            );
        }

        if frame == 35 || frame == 84 || frame == 175 {
            let mut diff_count = 0;
            let mut max_diff = 0;
            let mut diff_1 = 0;
            let mut diff_2 = 0;
            let mut diff_gt16 = 0;
            for i in 0..total_pixels {
                let cp = c_pixels[i] & 0x00ffffff;
                let rp = rust_pixels[i].as_raw() & 0x00ffffff;
                if cp != rp {
                    diff_count += 1;
                    let cr = ((cp >> 16) & 0xff) as i32;
                    let cg = ((cp >> 8) & 0xff) as i32;
                    let cb = (cp & 0xff) as i32;
                    let rr = ((rp >> 16) & 0xff) as i32;
                    let rg = ((rp >> 8) & 0xff) as i32;
                    let rb = (rp & 0xff) as i32;
                    let d = (cr - rr).abs().max((cg - rg).abs()).max((cb - rb).abs());
                    if d > max_diff { max_diff = d; }
                    if d == 1 { diff_1 += 1; }
                    else if d == 2 { diff_2 += 1; }
                    if d > 16 { diff_gt16 += 1; }
                    if diff_count <= 5 {
                        let y = i / (w as usize);
                        let x = i % (w as usize);
                        println!("  [F{}] Diff at ({}, {}): C=0x{:06x} (R={}, G={}, B={}), Rust=0x{:06x} (R={}, G={}, B={}) -> diff={}",
                            frame, x, y, cp, cr, cg, cb, rp, rr, rg, rb, d);
                    }
                }
            }
            println!("  [F{} STATS] Total diffs: {} / {}, max_diff: {}, diff==1: {}, diff==2: {}, diff>16: {}",
                frame, diff_count, total_pixels, max_diff, diff_1, diff_2, diff_gt16);
        }

        if prng_c_diff != prng_r_diff || c_st != r_st as i32 || c_vit != r_vit {
            println!("  [DIVERGE F{:03}] PRNG C diff={}, R diff={} (C pos={}, R pos={}) | Exact: {:6.2}%, Perc: {:6.2}% | State C={}, R={} | Vit C={}, R={}",
                frame, prng_c_diff, prng_r_diff, c_pos_after, r_pos_after, exact_pct, perc_pct, c_st, r_st, c_vit, r_vit);
        } else if frame % 25 == 0 || frame < 5 {
            println!("Frame {:3}: PRNG C diff={:4}, R diff={:4} (C pos={:5}, R pos={:5}) | Exact: {:6.2}%, Perc: {:6.2}% | State C={}, R={} | Vit C={}, R={}",
                frame, prng_c_diff, prng_r_diff, c_pos_after, r_pos_after, exact_pct, perc_pct, c_st, r_st, c_vit, r_vit);
        }
    }

    unsafe { goom_close(c_goom); }
}
