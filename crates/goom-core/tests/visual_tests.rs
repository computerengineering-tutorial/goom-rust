//! Unit and integration tests for `goom-core` drawing primitives, `FeedbackFilter`,
//! `GoomLines`, `Starfield`, and `GoomEngine` rendering/resizing.

use goom_core::draw::{draw_disc, draw_line, draw_point};
use goom_core::{
    FeedbackFilter, FrameBuffer, GoomEngine, GoomLines, Pixel, SoundMetrics, Starfield,
    AUDIO_SAMPLE_LEN,
};
use std::f32::consts::PI;

/// Verifies `draw_line` out-of-bounds safety, viewport line drawing, and additive `draw_point` blending.
#[test]
fn test_draw_line_and_clipping() {
    let mut fb = FrameBuffer::new(100, 100);

    // 1. Line completely out of bounds (should not panic)
    draw_line(&mut fb, -50, -50, -10, -10, Pixel::WHITE);
    draw_line(&mut fb, 150, 150, 200, 200, Pixel::WHITE);

    // 2. Line cutting through viewport
    draw_line(
        &mut fb,
        10,
        50,
        90,
        50,
        Pixel::from_rgba(100, 100, 100, 255),
    );
    // Center pixel must be colored
    assert_eq!(fb.get(50, 50), Some(Pixel::from_rgba(100, 100, 100, 255)));

    // 3. Additive blending at intersection
    draw_point(&mut fb, 50, 50, Pixel::from_rgba(50, 50, 50, 255));
    assert_eq!(fb.get(50, 50), Some(Pixel::from_rgba(150, 150, 150, 255)));
}

/// Verifies `draw_disc` renders a bright center and leaves pixels outside the radius untouched.
#[test]
fn test_draw_disc() {
    let mut fb = FrameBuffer::new(50, 50);
    draw_disc(&mut fb, 25, 25, 10, Pixel::WHITE);

    // Center must have maximum brightness
    let center = fb.get(25, 25).unwrap();
    assert!(center.r() > 240);

    // Outside radius should remain untouched
    let outside = fb.get(5, 5).unwrap();
    assert_eq!(outside, Pixel::BLACK);
}

/// Verifies `FeedbackFilter::apply` decays pixel brightness over repeated iterations.
#[test]
fn test_feedback_filter_decay() {
    let mut fb = FrameBuffer::new(64, 64);
    let mut feedback = FeedbackFilter::new(64, 64);
    feedback.set_decay(0.85);

    // Plot a bright white dot in center
    fb.set(32, 32, Pixel::from_rgba(200, 200, 200, 255));
    let initial_r = fb.get(32, 32).unwrap().r();

    // Run feedback iterations
    for _ in 0..5 {
        feedback.apply(&mut fb);
    }

    let decayed_r = fb.get(32, 32).unwrap().r();
    assert!(
        decayed_r < initial_r,
        "Feedback filter must decay brightness over iterations (was {}, now {})",
        initial_r,
        decayed_r
    );
}

/// Verifies `GoomLines::update_and_render` produces a distinct pixel profile for a sine wave compared to silence.
#[test]
fn test_lines_audio_reaction() {
    let mut fb_silent = FrameBuffer::new(128, 128);
    let mut fb_loud = FrameBuffer::new(128, 128);

    let mut lines_silent = GoomLines::new(128, 128);
    let mut lines_loud = GoomLines::new(128, 128);

    let metrics = SoundMetrics {
        volume: 0.8,
        rms: 0.5,
        accel: 0.5,
        speed: 0.5,
        is_goom: false,
        is_big_goom: false,
        goom_power: 0.0,
        time_since_last_goom: 10,
        time_since_last_big_goom: 20,
        goom_limit: 0.5,
    };

    let silence = [0.0f32; AUDIO_SAMPLE_LEN];
    let mut wave = [0.0f32; AUDIO_SAMPLE_LEN];
    for (i, v) in wave.iter_mut().enumerate() {
        *v = (i as f32 * 0.1).sin();
    }

    for _ in 0..5 {
        fb_silent.clear(Pixel::BLACK);
        fb_loud.clear(Pixel::BLACK);
        lines_silent.update_and_render(&mut fb_silent, &silence, &metrics);
        lines_loud.update_and_render(&mut fb_loud, &wave, &metrics);
    }

    // Count non-black pixels in both
    let non_black_silent = fb_silent
        .as_slice()
        .iter()
        .filter(|&&p| p != Pixel::BLACK)
        .count();
    let non_black_loud = fb_loud
        .as_slice()
        .iter()
        .filter(|&&p| p != Pixel::BLACK)
        .count();

    assert!(non_black_silent > 0);
    assert!(non_black_loud > 0);
    // Displaced waveform lines cover different/more pixels due to wave amplitude
    assert_ne!(
        non_black_silent, non_black_loud,
        "Audio wave deformation must alter rendered line profile"
    );
}

/// Verifies `Starfield::update_and_render` spawns visible firework particles when `is_goom` is true.
#[test]
fn test_starfield_fireworks_trigger() {
    let mut fb = FrameBuffer::new(100, 100);
    let mut stars = Starfield::new(100, 100);

    let goom_metrics = SoundMetrics {
        volume: 0.9,
        rms: 0.8,
        accel: 0.9,
        speed: 0.8,
        is_goom: true,
        is_big_goom: false,
        goom_power: 0.8,
        time_since_last_goom: 0,
        time_since_last_big_goom: 50,
        goom_limit: 0.5,
    };

    stars.update_and_render(&mut fb, &goom_metrics);

    let active_pixels = fb.as_slice().iter().filter(|&&p| p != Pixel::BLACK).count();
    assert!(
        active_pixels > 10,
        "Firework burst on beat must spawn visible particles, got {}",
        active_pixels
    );
}

/// Benchmarks 120 stereo frames of `GoomEngine::render_frame_f32` at 320x240 and asserts under 25 ms per frame.
#[test]
fn test_full_engine_render_loop_and_performance() {
    let width = 320;
    let height = 240;
    let sample_rate = 44100.0;
    let mut engine = GoomEngine::new(width, height, sample_rate);

    // Simulate 120 frames of stereo music (2 seconds at 60 FPS)
    let mut audio_data = vec![0.0f32; AUDIO_SAMPLE_LEN * 2];
    for (i, sample) in audio_data.iter_mut().enumerate() {
        let t = i as f32 / sample_rate;
        *sample = 0.7 * (2.0 * PI * 120.0 * t).sin();
    }

    let start = std::time::Instant::now();
    for _ in 0..120 {
        let fb = engine.render_frame_f32(&audio_data, 2);
        assert_eq!(fb.width(), width);
        assert_eq!(fb.height(), height);
    }
    let elapsed = start.elapsed();
    let per_frame = elapsed / 120;

    println!("Full engine render per frame: {:?}", per_frame);
    // In release mode this runs in ~1.2ms; in unoptimized debug mode ensure it stays within 25ms
    assert!(
        per_frame.as_millis() < 25,
        "Full engine frame render took too long: {:?}",
        per_frame
    );
}

/// Verifies `GoomEngine::resize` updates engine dimensions and subsequent rendered framebuffers.
#[test]
fn test_engine_resize() {
    let mut engine = GoomEngine::new(320, 240, 44100.0);
    assert_eq!(engine.width(), 320);

    engine.resize(640, 360);
    assert_eq!(engine.width(), 640);
    assert_eq!(engine.height(), 360);

    let silence = vec![0.0f32; AUDIO_SAMPLE_LEN * 2];
    let fb = engine.render_frame_f32(&silence, 2);
    assert_eq!(fb.width(), 640);
    assert_eq!(fb.height(), 360);
}
