//! Integration tests for 3D projection, `Tentacles3d`, `IfsFractal`, `WaterDistortion`,
//! `SceneSequencer` transitions, and full-engine per-scene rendering performance.

use goom_core::{
    FrameBuffer, GoomEngine, IfsFractal, Pixel, SceneMode, SceneSequencer, SoundMetrics,
    Tentacles3d, Vec3, WaterDistortion, AUDIO_SAMPLE_LEN,
};
use std::f32::consts::PI;

/// Verifies `Vec3::project_perspective` screen-center mapping, off-axis quadrant projection, and near-plane rejection for `z <= 2.0`.
#[test]
fn test_3d_perspective_projection() {
    let width = 320;
    let height = 240;
    let distance = 256.0;

    // Center point (0, 0, 100) -> should project directly to screen center (160, 120)
    let v_center = Vec3::new(0.0, 0.0, 100.0);
    let proj_center = v_center.project_perspective(width, height, distance);
    assert_eq!(proj_center, Some((160, 120)));

    // Off-axis point (50, -50, 100)
    let v_off = Vec3::new(50.0, -50.0, 100.0);
    let proj_off = v_off.project_perspective(width, height, distance);
    assert!(proj_off.is_some());
    let (sx, sy) = proj_off.unwrap();
    assert!(sx > 160);
    assert!(sy > 120);

    // Behind or too close to camera (Z <= 2.0) -> must be rejected
    let v_behind = Vec3::new(10.0, 10.0, 1.0);
    assert_eq!(v_behind.project_perspective(width, height, distance), None);

    let v_negative = Vec3::new(10.0, 10.0, -50.0);
    assert_eq!(
        v_negative.project_perspective(width, height, distance),
        None
    );
}

/// Verifies `Tentacles3d::update_and_render` draws wireframe ribbon pixels onto the framebuffer.
#[test]
fn test_tentacles3d_rendering() {
    let mut fb = FrameBuffer::new(200, 200);
    let mut tentacles = Tentacles3d::new();

    let metrics = SoundMetrics {
        volume: 0.8,
        rms: 0.6,
        accel: 0.7,
        speed: 0.5,
        is_goom: false,
        is_big_goom: false,
        goom_power: 0.0,
        time_since_last_goom: 10,
        time_since_last_big_goom: 10,
        goom_limit: 0.5,
    };

    let mut samples = [0.0f32; AUDIO_SAMPLE_LEN];
    for (i, v) in samples.iter_mut().enumerate() {
        *v = (i as f32 * 0.05).sin();
    }

    tentacles.update_and_render(&mut fb, &samples, &metrics);

    let lit_pixels = fb.as_slice().iter().filter(|&&p| p != Pixel::BLACK).count();
    assert!(
        lit_pixels > 50,
        "Tentacle 3D mesh must draw wireframe ribbon lines, lit: {}",
        lit_pixels
    );
}

/// Verifies `IfsFractal::update_and_render` draws attractor flame pixels onto the framebuffer.
#[test]
fn test_ifs_fractal_flames_rendering() {
    let mut fb = FrameBuffer::new(200, 200);
    let mut ifs = IfsFractal::new();

    let metrics = SoundMetrics {
        volume: 0.9,
        rms: 0.7,
        accel: 0.8,
        speed: 0.6,
        is_goom: true,
        is_big_goom: false,
        goom_power: 0.7,
        time_since_last_goom: 0,
        time_since_last_big_goom: 20,
        goom_limit: 0.5,
    };

    let back = FrameBuffer::new(320, 240);
    let mut grandom = goom_core::GoomRandom::new(42);
    let _ = metrics;
    ifs.apply(&mut fb, &back, 1, &mut grandom);
    ifs.apply(&mut fb, &back, 1, &mut grandom);

    let lit_pixels = fb.as_slice().iter().filter(|&&p| p != Pixel::BLACK).count();
    assert!(
        lit_pixels > 100,
        "IFS must generate glowing flame attractor points, lit: {}",
        lit_pixels
    );
}

/// Verifies `WaterDistortion::apply` runs multiple frames without out-of-bounds panics.
#[test]
fn test_water_distortion_bounds() {
    let mut fb = FrameBuffer::new(100, 100);
    let mut water = WaterDistortion::new(100, 100);

    // Fill with pattern
    fb.set(50, 50, Pixel::WHITE);

    let metrics = SoundMetrics {
        volume: 0.8,
        rms: 0.5,
        accel: 0.5,
        speed: 0.8,
        is_goom: false,
        is_big_goom: false,
        goom_power: 0.0,
        time_since_last_goom: 10,
        time_since_last_big_goom: 20,
        goom_limit: 0.5,
    };

    // Apply distortion for multiple frames; verify no panic or bounds overflow
    for _ in 0..10 {
        water.apply(&mut fb, &metrics);
    }
}

/// Verifies `SceneSequencer` advances from `NeonHighway` to `CyberTentacles` after 750 frames and transitions to `MysticIFS` on a Big Goom event.
#[test]
fn test_scene_sequencer_transitions() {
    let mut sequencer = SceneSequencer::new();
    assert_eq!(sequencer.current_scene(), SceneMode::NeonHighway);

    let dummy_metrics = SoundMetrics {
        volume: 0.5,
        rms: 0.3,
        accel: 0.3,
        speed: 0.3,
        is_goom: false,
        is_big_goom: false,
        goom_power: 0.0,
        time_since_last_goom: 10,
        time_since_last_big_goom: 10,
        goom_limit: 0.5,
    };

    // Run 750 frames (exceeding standard scene duration of 720 frames)
    for _ in 0..750 {
        sequencer.update(&dummy_metrics);
    }
    // Must have advanced to CyberTentacles
    assert_eq!(sequencer.current_scene(), SceneMode::CyberTentacles);

    // Big Goom drop event must trigger immediate shift (after minimum threshold)
    let big_goom_metrics = SoundMetrics {
        volume: 1.0,
        rms: 0.9,
        accel: 1.0,
        speed: 0.9,
        is_goom: true,
        is_big_goom: true,
        goom_power: 1.0,
        time_since_last_goom: 0,
        time_since_last_big_goom: 0,
        goom_limit: 0.5,
    };

    for _ in 0..200 {
        sequencer.update(&dummy_metrics);
    }
    sequencer.update(&big_goom_metrics);
    assert_eq!(sequencer.current_scene(), SceneMode::MysticIFS);
}

/// Benchmarks 30 frames for each `SceneMode` at 320x240 and asserts each averages under 25 ms per frame.
#[test]
fn test_full_engine_all_scenes_performance() {
    let mut engine = GoomEngine::new(320, 240, 44100.0);
    let sample_rate = 44100.0;

    let scenes = [
        SceneMode::NeonHighway,
        SceneMode::CyberTentacles,
        SceneMode::MysticIFS,
        SceneMode::Hyperspace,
    ];

    let mut audio_data = vec![0.0f32; AUDIO_SAMPLE_LEN * 2];
    for (i, val) in audio_data.iter_mut().enumerate() {
        let t = i as f32 / sample_rate;
        *val = 0.8 * (2.0 * PI * 100.0 * t).sin();
    }

    // Force test each scene explicitly
    for &scene in &scenes {
        engine.set_auto_cycle(false);
        engine.set_scene(scene);
        assert_eq!(engine.current_scene(), scene);

        let start = std::time::Instant::now();
        for _ in 0..30 {
            let _ = engine.render_frame_f32(&audio_data, 2);
        }
        let per_frame = start.elapsed() / 30;
        println!("Scene {:?} per frame: {:?}", scene, per_frame);

        assert!(
            per_frame.as_millis() < 25,
            "Scene {:?} took too long: {:?}",
            scene,
            per_frame
        );
    }
}
