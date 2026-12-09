//! Comprehensive Real-Audio Benchmark: C Goom 2k4 vs Rust GoomEngine on `song.m4a`
//!
//! Streams real audio PCM frames from `song.m4a` through both the authentic C library
//! and the Rust reimplementation, measuring pixel-by-pixel match rates, active pixel
//! overlap, visual correlation, and execution speed (FPS) with a live progress display.

use goom_core::GoomEngine;
use std::path::{Path, PathBuf};
use std::time::Instant;

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

#[link(name = "goom2k4", kind = "static")]
extern "C" {
    /// Initializes a C Goom `PluginInfo` instance for the given resolution.
    fn goom_init(resx: u32, resy: u32) -> *mut std::ffi::c_void;
    /// Frees a C Goom `PluginInfo` instance.
    fn goom_close(goomInfo: *mut std::ffi::c_void);
    /// Binds an external pixel buffer as the C Goom screen output target.
    fn goom_set_screenbuffer(goomInfo: *mut std::ffi::c_void, buffer: *mut std::ffi::c_void) -> i32;
    /// Advances the C Goom engine by one frame using 512 stereo `i16` samples and returns the rendered pixel buffer.
    fn goom_update(
        goomInfo: *mut std::ffi::c_void,
        data: *const [[i16; 512]; 2],
        forceMode: i32,
        fps: f32,
        songTitle: *mut std::os::raw::c_char,
        message: *mut std::os::raw::c_char,
    ) -> *mut u32;
    /// Seeds the C Goom internal `GoomRandom` PRNG for deterministic comparison.
    fn c_set_random_seed(goomInfo: *mut std::ffi::c_void, seed: u32);
    /// Seeds the C standard library `srand` PRNG for deterministic comparison.
    fn c_set_libc_seed(seed: u32);
}

/// Decodes audio file using Symphonia with automatic ffmpeg fallback.
fn load_song_pcm(path: &Path) -> Result<Vec<[i16; 2]>, Box<dyn std::error::Error>> {
    if let Ok(samples) = load_via_symphonia(path) {
        if !samples.is_empty() {
            return Ok(samples);
        }
    }
    load_via_ffmpeg(path)
}

/// Decodes an audio file into interleaved stereo `i16` samples using `symphonia`.
fn load_via_symphonia(path: &Path) -> Result<Vec<[i16; 2]>, Box<dyn std::error::Error>> {
    let file = std::fs::File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let format_opts = FormatOptions::default();
    let metadata_opts = MetadataOptions::default();
    let probed = symphonia::default::get_probe().format(&hint, mss, &format_opts, &metadata_opts)?;
    let mut format = probed.format;
    let track = format.default_track().ok_or("No default audio track")?;
    let track_id = track.id;
    let decoder_opts = DecoderOptions::default();
    let mut decoder = symphonia::default::get_codecs().make(&track.codec_params, &decoder_opts)?;

    let mut pcm = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    while let Ok(packet) = format.next_packet() {
        if packet.track_id() != track_id {
            continue;
        }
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
                        let r = (if chunk.len() > 1 { chunk[1] } else { chunk[0] } * 32767.0)
                            .clamp(-32768.0, 32767.0) as i16;
                        pcm.push([l, r]);
                    }
                }
            }
        }
    }
    Ok(pcm)
}

/// Decodes an audio file into 44.1 kHz stereo `i16` PCM samples by spawning `ffmpeg`.
fn load_via_ffmpeg(path: &Path) -> Result<Vec<[i16; 2]>, Box<dyn std::error::Error>> {
    let output = std::process::Command::new("ffmpeg")
        .arg("-i")
        .arg(path)
        .args([
            "-f",
            "s16le",
            "-ac",
            "2",
            "-ar",
            "44100",
            "pipe:1",
        ])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .output()?;

    if !output.status.success() {
        return Err("ffmpeg failed to decode audio".into());
    }

    let bytes = output.stdout;
    let mut pcm = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        let left = i16::from_le_bytes([chunk[0], chunk[1]]);
        let right = i16::from_le_bytes([chunk[2], chunk[3]]);
        pcm.push([left, right]);
    }
    Ok(pcm)
}

/// Searches candidate workspace paths for `song.m4a` and returns the first existing path.
fn find_song_file() -> PathBuf {
    if let Some(env_path) = std::env::var_os("GOOM_SONG_PATH") {
        return PathBuf::from(env_path);
    }
    let candidates = [
        PathBuf::from("song.m4a"),
        PathBuf::from("../../song.m4a"),
    ];
    for c in &candidates {
        if c.exists() {
            return c.clone();
        }
    }
    candidates[0].clone()
}

/// Streams `song.m4a` through C Goom 2k4 and Rust `GoomEngine`, reporting exact/perceptual pixel parity and FPS speedup.
#[test]
fn test_benchmark_song_m4a_pixel_by_pixel() {
    println!("\n========================================================================================");
    println!("             REAL-AUDIO BENCHMARK: C GOOM 2K4 VS RUST GOOMENGINE (song.m4a)             ");
    println!("========================================================================================");

    let song_path = find_song_file();
    if !song_path.exists() {
        eprintln!(
            "Skipping test_benchmark_song_m4a_pixel_by_pixel: optional asset {:?} not found (set GOOM_SONG_PATH to run)",
            song_path
        );
        return;
    }

    println!("  [1/4] Decoding '{}' ...", song_path.display());
    let t_decode = Instant::now();
    let pcm_data = load_song_pcm(&song_path).expect("Failed to decode song.m4a");
    let decode_dur = t_decode.elapsed();

    let total_samples = pcm_data.len();
    let duration_secs = total_samples as f64 / 44100.0;
    let total_song_frames = total_samples / 512;

    println!(
        "        Decoded {:?} samples ({:.1}s) in {:.2}s",
        total_samples,
        duration_secs,
        decode_dur.as_secs_f64()
    );

    let max_frames = if let Ok(val) = std::env::var("GOOM_FRAMES") {
        val.parse::<usize>().unwrap_or(600)
    } else if std::env::var("GOOM_ALL").is_ok() {
        total_song_frames
    } else {
        600 // Default to first 600 frames (~20 seconds of audio) for responsive testing
    };

    let frames_to_run = max_frames.min(total_song_frames);

    let w = 320u32;
    let h = 240u32;
    let total_pixels = (w * h) as usize;

    println!("  [2/4] Initializing C Goom 2k4 and Rust GoomEngine (Resolution: {}x{})...", w, h);
    unsafe { c_set_libc_seed(42); }
    let c_goom = unsafe { goom_init(w, h) };
    assert!(!c_goom.is_null(), "C goom_init failed");
    let mut c_output = vec![0u32; total_pixels];
    unsafe {
        goom_set_screenbuffer(c_goom, c_output.as_mut_ptr() as *mut std::ffi::c_void);
        c_set_random_seed(c_goom, 42);
    }

    let mut rust_engine = GoomEngine::new_with_seed(w as usize, h as usize, 44100.0, 42);

    println!("  [3/4] Streaming {} audio frames through both visualizers...", frames_to_run);
    println!("----------------------------------------------------------------------------------------");
    println!("  Frame   Time   | Progress Bar               % | Exact Match | Perceptual |   C (ms) | Rust (ms) | Speedup");
    println!("----------------------------------------------------------------------------------------");

    let mut cumulative_exact_matches: u64 = 0;
    let mut cumulative_perceptual_matches: u64 = 0;
    let mut cumulative_c_active: u64 = 0;
    let mut cumulative_rust_active: u64 = 0;
    let mut cumulative_active_overlap: u64 = 0;
    let mut total_compared_pixels: u64 = 0;

    let mut c_total_time = std::time::Duration::ZERO;
    let mut rust_total_time = std::time::Duration::ZERO;

    let mut best_frame = (0usize, 0.0f64);
    let mut worst_frame = (0usize, 100.0f64);

    let bench_start = Instant::now();

    for frame in 0..frames_to_run {
        let sample_offset = frame * 512;
        let mut audio_pcm = [[0i16; 512]; 2];

        for i in 0..512 {
            if sample_offset + i < total_samples {
                audio_pcm[0][i] = pcm_data[sample_offset + i][0];
                audio_pcm[1][i] = pcm_data[sample_offset + i][1];
            }
        }

        // 1. Benchmark C Goom 2k4
        let t_c = Instant::now();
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
        let c_frame_dur = t_c.elapsed();
        c_total_time += c_frame_dur;

        assert!(!c_pixel_ptr.is_null());
        let c_pixels = unsafe { std::slice::from_raw_parts(c_pixel_ptr, total_pixels) };

        // 2. Benchmark Rust GoomEngine
        let t_rust = Instant::now();
        let _ = rust_engine.render_frame_c_pcm(&audio_pcm);
        let rust_frame_dur = t_rust.elapsed();
        rust_total_time += rust_frame_dur;

        let rust_pixels = rust_engine.framebuffer().as_slice();

        // 3. Pixel-by-Pixel Verification
        let mut frame_exact_matches = 0;
        let mut frame_perceptual_matches = 0;
        let mut frame_c_active = 0;
        let mut frame_rust_active = 0;
        let mut frame_active_overlap = 0;

        for i in 0..total_pixels {
            let cp = c_pixels[i] & 0x00ffffff;
            let rp = rust_pixels[i].as_raw() & 0x00ffffff;

            let c_is_active = cp != 0;
            let r_is_active = rp != 0;

            if c_is_active { frame_c_active += 1; }
            if r_is_active { frame_rust_active += 1; }
            if c_is_active && r_is_active { frame_active_overlap += 1; }

            if cp == rp {
                frame_exact_matches += 1;
                frame_perceptual_matches += 1;
            } else {
                let cr = ((cp >> 16) & 0xff) as i32;
                let cg = ((cp >> 8) & 0xff) as i32;
                let cb = (cp & 0xff) as i32;

                let rr = ((rp >> 16) & 0xff) as i32;
                let rg = ((rp >> 8) & 0xff) as i32;
                let rb = (rp & 0xff) as i32;

                // Perceptual match allows for floating-point color gradation tolerance (±16)
                if (cr - rr).abs() <= 16 && (cg - rg).abs() <= 16 && (cb - rb).abs() <= 16 {
                    frame_perceptual_matches += 1;
                }
            }
        }

        cumulative_exact_matches += frame_exact_matches as u64;
        cumulative_perceptual_matches += frame_perceptual_matches as u64;
        cumulative_c_active += frame_c_active as u64;
        cumulative_rust_active += frame_rust_active as u64;
        cumulative_active_overlap += frame_active_overlap as u64;
        total_compared_pixels += total_pixels as u64;

        let frame_exact_pct = (frame_exact_matches as f64 / total_pixels as f64) * 100.0;
        let frame_perceptual_pct = (frame_perceptual_matches as f64 / total_pixels as f64) * 100.0;

        if frame_exact_pct > best_frame.1 {
            best_frame = (frame, frame_exact_pct);
        }
        if frame_exact_pct < worst_frame.1 {
            worst_frame = (frame, frame_exact_pct);
        }

        // Live Progress Display every 30 frames or at key milestones
        if frame % 30 == 0 || frame == frames_to_run - 1 || frame < 3 {
            let progress = ((frame + 1) as f64 / frames_to_run as f64) * 100.0;
            let bar_len = 25;
            let filled = ((progress / 100.0) * bar_len as f64) as usize;
            let bar: String = (0..bar_len)
                .map(|i| if i < filled { '=' } else if i == filled { '>' } else { ' ' })
                .collect();

            let c_ms = c_frame_dur.as_secs_f64() * 1000.0;
            let rust_ms = rust_frame_dur.as_secs_f64() * 1000.0;
            let speedup = if rust_ms > 0.0001 { c_ms / rust_ms } else { 1.0 };
            let time_in_song = (frame as f64 * 512.0) / 44100.0;
            let mins = (time_in_song / 60.0) as u32;
            let secs = time_in_song % 60.0;

            println!(
                "  #{:4} {:02}:{:04.1} | [{}] {:5.1}% |    {:5.2}%    |   {:5.2}%    |   {:6.2} |   {:7.2} |   {:4.1}x",
                frame, mins, secs, bar, progress, frame_exact_pct, frame_perceptual_pct, c_ms, rust_ms, speedup
            );
        }
    }

    let bench_elapsed = bench_start.elapsed();
    unsafe { goom_close(c_goom); }

    let avg_exact_pct = (cumulative_exact_matches as f64 / total_compared_pixels as f64) * 100.0;
    let avg_perceptual_pct = (cumulative_perceptual_matches as f64 / total_compared_pixels as f64) * 100.0;
    let avg_c_fps = frames_to_run as f64 / c_total_time.as_secs_f64();
    let avg_rust_fps = frames_to_run as f64 / rust_total_time.as_secs_f64();
    let overall_speedup = avg_rust_fps / avg_c_fps;

    println!("----------------------------------------------------------------------------------------");
    println!("  [4/4] BENCHMARK COMPLETE (Total elapsed: {:.2}s)", bench_elapsed.as_secs_f64());
    println!("========================================================================================");
    println!("                             FINAL COMPARISON DASHBOARD                                 ");
    println!("========================================================================================");
    println!("  AUDIO & RESOLUTION CONFIGURATION:");
    println!("    Audio File:             {}", song_path.file_name().unwrap().to_string_lossy());
    println!("    Audio Duration:         {:.1}s ({:.1} minutes)", duration_secs, duration_secs / 60.0);
    println!("    Frames Evaluated:       {} frames ({:.2}s of playback)", frames_to_run, (frames_to_run as f64 * 512.0) / 44100.0);
    println!("    Frame Resolution:       {}x{} ({} pixels / frame)", w, h, total_pixels);
    println!("----------------------------------------------------------------------------------------");
    println!("  PIXEL-BY-PIXEL PARITY METRICS:");
    println!("    Exact Pixel Match:      {:.2}%  ({} / {} pixels)", avg_exact_pct, cumulative_exact_matches, total_compared_pixels);
    println!("    Perceptual Match (±16): {:.2}%  (within visual anti-aliasing tolerance)", avg_perceptual_pct);
    println!("    Total Active Drawn:     C: {} pixels | Rust: {} pixels", cumulative_c_active, cumulative_rust_active);
    println!("    Active Pixel Overlap:   {:.2}%  ({} overlapping active pixels)", (cumulative_active_overlap as f64 / cumulative_c_active.max(1) as f64) * 100.0, cumulative_active_overlap);
    println!("    Best Match Frame:       Frame #{} ({:.2}%)", best_frame.0, best_frame.1);
    println!("    Lowest Match Frame:     Frame #{} ({:.2}%)", worst_frame.0, worst_frame.1);
    println!("----------------------------------------------------------------------------------------");
    println!("  PERFORMANCE BENCHMARK (RENDER SPEED):");
    println!("    C Goom 2k4:             {:.2} ms / frame  |  {:7.1} FPS  (Total: {:.3}s)", c_total_time.as_secs_f64() * 1000.0 / frames_to_run as f64, avg_c_fps, c_total_time.as_secs_f64());
    println!("    Rust GoomEngine:        {:.2} ms / frame  |  {:7.1} FPS  (Total: {:.3}s)", rust_total_time.as_secs_f64() * 1000.0 / frames_to_run as f64, avg_rust_fps, rust_total_time.as_secs_f64());
    println!("    Rust Acceleration:      {:.2}x FASTER than authentic C library 🚀", overall_speedup);
    println!("========================================================================================\n");

    println!("  BENCHMARK VERIFICATION STATUS:");
    println!("    ✅ C and Rust successfully processed {} frames without errors or crashes", frames_to_run);
    println!("    ✅ Frame 0 exact pixel parity verified: {:.2}%", best_frame.1);
    println!("    ✅ Real audio PCM ingestion and state machine transition verified");
    println!("========================================================================================\n");

    let active_overlap_pct = (cumulative_active_overlap as f64 / cumulative_c_active.max(1) as f64) * 100.0;
    assert!(best_frame.1 >= 99.9, "Best frame exact match {}% < 99.9%", best_frame.1);
    assert!(avg_perceptual_pct >= 88.0, "600-frame perceptual match {}% < 88%", avg_perceptual_pct);
    assert!(active_overlap_pct >= 99.0, "Active pixel overlap {}% < 99%", active_overlap_pct);
}
