//! Unit tests for `goom-core` audio processing, beat detection, FFT, and framebuffer primitives.

use goom_core::{AudioProcessor, FrameBuffer, GoomSoundState, Pixel, AUDIO_SAMPLE_LEN};
use std::f32::consts::PI;

/// Verifies that a silent stereo `f32` buffer produces zeroed metrics and negligible FFT band energy.
#[test]
fn test_silence_audio() {
    let mut processor = AudioProcessor::new(44100.0);
    let silence = vec![0.0f32; AUDIO_SAMPLE_LEN * 2];

    let (metrics, spec) = processor.process_f32(&silence, 2);

    assert_eq!(metrics.volume, 0.0);
    assert_eq!(metrics.rms, 0.0);
    assert_eq!(metrics.accel, 0.0);
    assert_eq!(metrics.speed, 0.0);
    assert!(!metrics.is_goom);
    assert!(!metrics.is_big_goom);
    assert_eq!(metrics.goom_power, 0.0);

    for &mag in &spec.bands {
        assert!(mag < 1e-4, "Silence should produce negligible band energy");
    }
}

/// Verifies that out-of-range samples, `NaN`, and `±INFINITY` are sanitized so metrics remain finite and clamped.
#[test]
fn test_clipping_and_infinity_safety() {
    let mut processor = AudioProcessor::new(44100.0);
    let mut bad_samples = vec![2.5f32; AUDIO_SAMPLE_LEN];
    bad_samples[10] = -5.0;
    bad_samples[20] = f32::NAN;
    bad_samples[30] = f32::INFINITY;
    bad_samples[40] = f32::NEG_INFINITY;

    let (metrics, _spec) = processor.process_f32(&bad_samples, 1);

    assert!(metrics.volume.is_finite());
    assert!(metrics.volume <= 1.0);
    assert!(metrics.volume >= 0.0);
    assert!(metrics.rms.is_finite());
    assert!(metrics.accel.is_finite());
    assert!(metrics.speed.is_finite());
}

/// Verifies that both mono and stereo `i16` PCM inputs are accepted and yield expected positive volume.
#[test]
fn test_stereo_and_mono_inputs() {
    let mut processor = AudioProcessor::new(44100.0);

    // Mono i16
    let mono_i16 = vec![16384i16; AUDIO_SAMPLE_LEN];
    let (metrics_mono, _) = processor.process_i16(&mono_i16, 1);
    assert!(metrics_mono.volume > 0.4);

    // Stereo i16
    let mut stereo_i16 = Vec::with_capacity(AUDIO_SAMPLE_LEN * 2);
    for _ in 0..AUDIO_SAMPLE_LEN {
        stereo_i16.push(16384i16);
        stereo_i16.push(16384i16);
    }
    let (metrics_stereo, _) = processor.process_i16(&stereo_i16, 2);
    assert!(metrics_stereo.volume > 0.4);
}

/// Verifies that `GoomSoundState` detects a sudden 60 Hz kick transient after 64 quiet calibration frames.
#[test]
fn test_synthetic_kick_detection() {
    let mut sound = GoomSoundState::new();
    let sample_rate = 44100.0f32;

    // Simulate 64 frames of quiet baseline to let the 64-cycle Goom adaptive threshold calibrate
    let silence = vec![0.005f32; AUDIO_SAMPLE_LEN];
    for _ in 0..64 {
        sound.evaluate_samples(&silence);
    }

    // Now send a sudden loud kick drum (60 Hz sine wave burst, 0.95 amplitude)
    let mut kick = vec![0.0f32; AUDIO_SAMPLE_LEN];
    for (i, val) in kick.iter_mut().enumerate() {
        let t = i as f32 / sample_rate;
        *val = 0.95 * (2.0 * PI * 60.0 * t).sin();
    }

    let kick_metrics = sound.evaluate_samples(&kick);

    // The sudden jump from near-silence to 0.95 creates high acceleration
    assert!(
        kick_metrics.accel > 0.5,
        "Sudden kick must produce high acceleration, got {}",
        kick_metrics.accel
    );
    assert!(
        kick_metrics.is_goom,
        "Beat detector must trigger is_goom on loud transient onset"
    );
    assert_eq!(kick_metrics.time_since_last_goom, 0);
    assert!(kick_metrics.goom_power > 0.0);

    // Following silence frame should not trigger another Goom
    let post_silence = sound.evaluate_samples(&silence);
    assert!(!post_silence.is_goom);
    assert!(post_silence.time_since_last_goom > 0);
}

/// Verifies that `goom_limit` adapts downward over 64 consecutive silent cycles when no beats occur.
#[test]
fn test_dynamic_threshold_adaptation_64_cycles() {
    let mut sound = GoomSoundState::new();
    let initial_limit = sound.goom_limit;

    // 64 cycles of complete silence
    let silence = vec![0.0f32; AUDIO_SAMPLE_LEN];
    for _ in 0..64 {
        sound.evaluate_samples(&silence);
    }

    // Since speedvar < 0.01 and totalgooms == 0, threshold adapts down to become more sensitive
    assert!(
        sound.goom_limit < initial_limit,
        "Goom limit should adapt downwards during prolonged silence (was {}, now {})",
        initial_limit,
        sound.goom_limit
    );
}

/// Verifies that FFT spectrum analysis peaks near bin 5 and concentrates energy in the Low-Mid band for a 440 Hz sine wave.
#[cfg(feature = "fft")]
#[test]
fn test_fft_sine_wave_frequency() {
    let mut processor = AudioProcessor::new(44100.0);
    let sample_rate = 44100.0;
    let target_freq = 440.0; // A4 tone

    // Generate pure 440 Hz sine wave
    let mut samples = vec![0.0f32; AUDIO_SAMPLE_LEN];
    for (i, val) in samples.iter_mut().enumerate() {
        let t = i as f32 / sample_rate;
        *val = (2.0 * PI * target_freq * t).sin();
    }

    let (_, spec) = processor.process_f32(&samples, 1);

    // 44100 / 512 = 86.13 Hz per bin.
    // 440 Hz should fall around bin 5 (5 * 86.13 = 430.6 Hz).
    let mut max_bin = 0;
    let mut max_mag = 0.0;
    for (i, &mag) in spec.raw_bins.iter().enumerate() {
        if mag > max_mag {
            max_mag = mag;
            max_bin = i;
        }
    }

    assert!(
        (max_bin as i32 - 5).abs() <= 1,
        "Peak frequency bin for 440 Hz should be near bin 5, got bin {}",
        max_bin
    );

    // 440 Hz belongs to the "Low-Mid" band (250-500 Hz, index 2)
    assert!(
        spec.bands[2] > spec.bands[0],
        "Low-Mid band (440Hz) must have more energy than Sub-Bass (index 0)"
    );
    assert!(
        spec.bands[2] > spec.bands[5],
        "Low-Mid band (440Hz) must have more energy than Treble (index 5)"
    );
}

/// Verifies `Pixel` scaling, saturating additive blending, linear interpolation, and `FrameBuffer` read/write/export operations.
#[test]
fn test_framebuffer_and_pixel() {
    let p1 = Pixel::from_rgba(100, 50, 20, 255);
    let p2 = Pixel::from_rgba(50, 100, 80, 255);

    // Scale
    let scaled = p1.scale_rgb(2.0);
    assert_eq!(scaled.r(), 200);
    assert_eq!(scaled.g(), 100);
    assert_eq!(scaled.b(), 40);

    // Additive blend with saturation
    let blended = p1.blend_add(p2);
    assert_eq!(blended.r(), 150);
    assert_eq!(blended.g(), 150);
    assert_eq!(blended.b(), 100);

    // Lerp
    let lerped = p1.lerp(p2, 0.5);
    assert_eq!(lerped.r(), 75);
    assert_eq!(lerped.g(), 75);
    assert_eq!(lerped.b(), 50);

    // FrameBuffer
    let mut fb = FrameBuffer::new(64, 64);
    assert_eq!(fb.len(), 4096);
    fb.set(10, 10, p1);
    assert_eq!(fb.get(10, 10), Some(p1));
    assert_eq!(fb.get(100, 100), None);

    // Byte slice export
    let bytes = fb.as_raw_bytes();
    assert_eq!(bytes.len(), 4096 * 4);

    // Raw u32 slice export
    let u32s = fb.as_raw_u32();
    assert_eq!(u32s.len(), 4096);
    assert_eq!(u32s[10 * 64 + 10], p1.as_raw());
}

/// Benchmarks 1,000 audio frames and asserts per-frame analysis completes in under 200 microseconds.
#[test]
fn test_zero_allocation_performance() {
    let mut processor = AudioProcessor::new(44100.0);
    let samples = vec![0.5f32; AUDIO_SAMPLE_LEN];

    let start = std::time::Instant::now();
    for _ in 0..1000 {
        let _ = processor.process_f32(&samples, 1);
    }
    let elapsed = start.elapsed();
    let per_frame = elapsed / 1000;

    println!("Average time per frame: {:?}", per_frame);
    // At 60 FPS, budget per frame is 16,666 microseconds (16.6 ms).
    // Our audio engine should easily execute in under 100 microseconds (0.1 ms).
    assert!(
        per_frame.as_micros() < 200,
        "Audio frame analysis must take < 200 microseconds, took {:?}",
        per_frame
    );
}
