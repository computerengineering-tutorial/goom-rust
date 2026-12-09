//! Bit-by-bit C vs Rust audio analysis parity tests for Goom.
//!
//! Validates `GoomSoundState` and `SoundMetrics` against Goom 2k4 C `sound_tester.c:evaluate_sound`.

use goom_core::{GoomSoundState, SoundMetrics};

#[link(name = "goom2k4", kind = "static")]
extern "C" {
    /// Initializes a C Goom `PluginInfo` instance for the given resolution.
    fn goom_init(resx: u32, resy: u32) -> *mut std::ffi::c_void;
    /// Evaluates one 512-sample stereo `i16` PCM frame and updates the C `SoundInfo` struct.
    fn evaluate_sound(data: *const [[i16; 512]; 2], info: *mut std::ffi::c_void);
    /// Frees a C Goom `PluginInfo` instance allocated by `goom_init`.
    fn goom_close(goomInfo: *mut std::ffi::c_void);
}

/// Helper struct to inspect C `SoundInfo` at offset 32 of `PluginInfo`.
/// Offsets inside `SoundInfo`:
/// - `timeSinceLastGoom`: offset 0 (i32)
/// - `goomPower`: offset 4 (f32)
/// - `timeSinceLastBigGoom`: offset 8 (i32)
/// - `volume`: offset 12 (f32)
/// - `samples[2][512]`: offset 16 (i16 array, length 2048 bytes)
/// - `goom_limit`: offset 2064 (f32)
/// - `bigGoomLimit`: offset 2068 (f32)
/// - `accelvar`: offset 2072 (f32)
/// - `speedvar`: offset 2076 (f32)
/// - `allTimesMax`: offset 2080 (i32)
/// - `totalgoom`: offset 2084 (i32)
/// - `prov_max`: offset 2088 (f32)
/// - `cycle`: offset 2092 (i32)
#[derive(Debug, Clone, Copy)]
pub struct CSoundState {
    /// Frames elapsed since the last detected Goom beat (`0` on beat frame).
    pub time_since_last_goom: i32,
    /// Instantaneous beat power computed when a Goom event triggers.
    pub goom_power: f32,
    /// Frames elapsed since the last detected Big Goom event.
    pub time_since_last_big_goom: i32,
    /// Normalized audio volume level.
    pub volume: f32,
    /// Adaptive threshold for triggering a standard Goom beat.
    pub goom_limit: f32,
    /// Adaptive threshold for triggering a Big Goom event.
    pub big_goom_limit: f32,
    /// Smoothed volume acceleration metric.
    pub accelvar: f32,
    /// Smoothed speed/energy metric.
    pub speedvar: f32,
    /// Historical maximum raw sample amplitude observed.
    pub all_times_max: i32,
    /// Count of Goom events within the current 64-cycle window.
    pub totalgoom: i32,
    /// Provisional maximum used during adaptive threshold updates.
    pub prov_max: f32,
    /// Current evaluation cycle counter.
    pub cycle: i32,
}

impl CSoundState {
    /// Reads all tracked fields from a raw pointer to C `SoundInfo`.
    ///
    /// # Safety
    /// `sound_ptr` must point to a valid, initialized C `SoundInfo` struct.
    pub unsafe fn read_from_ptr(sound_ptr: *const std::ffi::c_void) -> Self {
        let p = sound_ptr as *const u8;
        Self {
            time_since_last_goom: *(p.add(0) as *const i32),
            goom_power: *(p.add(4) as *const f32),
            time_since_last_big_goom: *(p.add(8) as *const i32),
            volume: *(p.add(12) as *const f32),
            goom_limit: *(p.add(2064) as *const f32),
            big_goom_limit: *(p.add(2068) as *const f32),
            accelvar: *(p.add(2072) as *const f32),
            speedvar: *(p.add(2076) as *const f32),
            all_times_max: *(p.add(2080) as *const i32),
            totalgoom: *(p.add(2084) as *const i32),
            prov_max: *(p.add(2088) as *const f32),
            cycle: *(p.add(2092) as *const i32),
        }
    }
}

/// RAII wrapper for the C Goom instance.
struct CGoomInstance {
    /// Opaque pointer to the C `PluginInfo` instance.
    goom_ptr: *mut std::ffi::c_void,
}

impl CGoomInstance {
    /// Allocates and initializes a new C Goom instance at `(resx, resy)`.
    fn new(resx: u32, resy: u32) -> Self {
        let goom_ptr = unsafe { goom_init(resx, resy) };
        assert!(!goom_ptr.is_null(), "goom_init returned NULL");
        Self { goom_ptr }
    }

    /// Returns a pointer to the embedded `SoundInfo` struct at byte offset 32 of `PluginInfo`.
    fn sound_ptr(&self) -> *mut std::ffi::c_void {
        unsafe { (self.goom_ptr as *mut u8).add(32) as *mut std::ffi::c_void }
    }

    /// Runs C `evaluate_sound` on `data` and snapshots the resulting `CSoundState`.
    fn evaluate(&self, data: &[[i16; 512]; 2]) -> CSoundState {
        let s_ptr = self.sound_ptr();
        unsafe {
            evaluate_sound(data, s_ptr);
            CSoundState::read_from_ptr(s_ptr)
        }
    }
}

impl Drop for CGoomInstance {
    /// Frees the underlying C `PluginInfo` instance if the pointer is non-null.
    fn drop(&mut self) {
        if !self.goom_ptr.is_null() {
            unsafe {
                goom_close(self.goom_ptr);
            }
        }
    }
}

/// Floating-point comparison tolerance for C-vs-Rust parity checks.
const EPSILON: f32 = 1e-6;

/// Asserts field-by-field parity between Rust `GoomSoundState`/`SoundMetrics` and C `CSoundState` for a given cycle.
fn assert_parity(
    cycle: usize,
    rust_sound: &GoomSoundState,
    rust_metrics: &SoundMetrics,
    c_sound: &CSoundState,
) {
    assert_eq!(
        rust_metrics.time_since_last_goom as i32,
        c_sound.time_since_last_goom,
        "Cycle {}: timeSinceLastGoom mismatch (Rust={}, C={})",
        cycle,
        rust_metrics.time_since_last_goom,
        c_sound.time_since_last_goom
    );
    assert_eq!(
        rust_metrics.time_since_last_big_goom as i32,
        c_sound.time_since_last_big_goom,
        "Cycle {}: timeSinceLastBigGoom mismatch (Rust={}, C={})",
        cycle,
        rust_metrics.time_since_last_big_goom,
        c_sound.time_since_last_big_goom
    );
    assert!(
        (rust_metrics.volume - c_sound.volume).abs() < EPSILON,
        "Cycle {}: volume mismatch (Rust={}, C={})",
        cycle,
        rust_metrics.volume,
        c_sound.volume
    );
    assert!(
        (rust_sound.goom_limit - c_sound.goom_limit).abs() < EPSILON,
        "Cycle {}: goom_limit mismatch (Rust={}, C={})",
        cycle,
        rust_sound.goom_limit,
        c_sound.goom_limit
    );
    assert!(
        (rust_sound.big_goom_limit - c_sound.big_goom_limit).abs() < EPSILON,
        "Cycle {}: bigGoomLimit mismatch (Rust={}, C={})",
        cycle,
        rust_sound.big_goom_limit,
        c_sound.big_goom_limit
    );
    assert!(
        (rust_sound.accelvar - c_sound.accelvar).abs() < EPSILON,
        "Cycle {}: accelvar mismatch (Rust={}, C={})",
        cycle,
        rust_sound.accelvar,
        c_sound.accelvar
    );
    assert!(
        (rust_sound.speedvar - c_sound.speedvar).abs() < EPSILON,
        "Cycle {}: speedvar mismatch (Rust={}, C={})",
        cycle,
        rust_sound.speedvar,
        c_sound.speedvar
    );
    assert_eq!(
        rust_sound.all_times_max as i32,
        c_sound.all_times_max,
        "Cycle {}: allTimesMax mismatch (Rust={}, C={})",
        cycle,
        rust_sound.all_times_max,
        c_sound.all_times_max
    );
    assert_eq!(
        rust_sound.total_gooms as i32,
        c_sound.totalgoom,
        "Cycle {}: totalgoom mismatch (Rust={}, C={})",
        cycle,
        rust_sound.total_gooms,
        c_sound.totalgoom
    );
    assert_eq!(
        rust_sound.cycle as i32,
        c_sound.cycle,
        "Cycle {}: cycle mismatch (Rust={}, C={})",
        cycle,
        rust_sound.cycle,
        c_sound.cycle
    );
}

// ============================================================================
// 1. Pure Silence Stream (100 Cycles)
// ============================================================================
/// Verifies bit-by-bit parity between C and Rust over 100 consecutive silent PCM frames.
#[test]
fn test_sound_tester_silence_stream() {
    let c_goom = CGoomInstance::new(640, 480);
    let mut rust_sound = GoomSoundState::new();

    let silence = [[0i16; 512]; 2];

    for cycle in 0..100 {
        let c_sound = c_goom.evaluate(&silence);
        let rust_metrics = rust_sound.evaluate_c_pcm(&silence);

        assert_parity(cycle, &rust_sound, &rust_metrics, &c_sound);

        // Explicit silence invariants across all cycles
        assert_eq!(rust_metrics.volume, 0.0);
        assert_eq!(rust_metrics.accel, 0.0);
        assert_eq!(rust_metrics.speed, 0.0);
        assert_eq!(
            rust_metrics.is_goom,
            c_sound.time_since_last_goom == 0,
            "Cycle {}: is_goom must match C detection state",
            cycle
        );
    }
}

// ============================================================================
// 2. Sinusoidal Waveforms (128 Cycles with Cycle 64 Reset Verification)
// ============================================================================
/// Verifies C-vs-Rust parity across 128 varying sinusoidal frames, including 64-cycle `total_gooms` resets.
#[test]
fn test_sound_tester_sinusoidal_waveforms() {
    let c_goom = CGoomInstance::new(640, 480);
    let mut rust_sound = GoomSoundState::new();

    for cycle in 0..128 {
        let mut audio = [[0i16; 512]; 2];
        let phase = cycle as f32 * 0.05;
        let freq = 0.1 + (cycle as f32 * 0.002);

        for i in 0..512 {
            let s_left = ((i as f32 * freq + phase).sin() * 20000.0) as i16;
            let s_right = ((i as f32 * freq + phase).cos() * 20000.0) as i16;
            audio[0][i] = s_left;
            audio[1][i] = s_right;
        }

        let c_sound = c_goom.evaluate(&audio);
        let rust_metrics = rust_sound.evaluate_c_pcm(&audio);

        assert_parity(cycle, &rust_sound, &rust_metrics, &c_sound);

        // Verification specifically on reset boundaries (cycle 64 and cycle 128)
        if (cycle + 1) % 64 == 0 {
            // After evaluation of 64th cycle (index 63) or 128th cycle (index 127):
            assert_eq!(
                rust_sound.total_gooms, 0,
                "total_gooms should be reset to 0 at cycle 64 boundary"
            );
            assert_eq!(
                c_sound.totalgoom, 0,
                "C totalgoom should be reset to 0 at cycle 64 boundary"
            );
            assert!(
                (rust_sound.big_goom_limit - c_sound.big_goom_limit).abs() < EPSILON,
                "bigGoomLimit mismatch at cycle reset"
            );
        }
    }
}

// ============================================================================
// 3. Beat Kick Transients (Kick Impulses Every 16 Frames)
// ============================================================================
/// Verifies identical beat detection (`is_goom`, `time_since_last_goom`, `goom_power`) on periodic kick impulses.
#[test]
fn test_sound_tester_beat_kick_transients() {
    let c_goom = CGoomInstance::new(640, 480);
    let mut rust_sound = GoomSoundState::new();

    // Stream 128 frames, with sharp kick impulses every 16 frames
    for cycle in 0..128 {
        let mut audio = [[0i16; 512]; 2];

        if cycle % 16 == 0 {
            // Sharp kick impulse: amplitude 28000 on first 64 samples
            for i in 0..64 {
                audio[0][i] = 28000;
                audio[1][i] = 28000;
            }
        } else {
            // Low background audio so amplitude differential is clear
            for i in 0..512 {
                let s = ((i as f32 * 0.05).sin() * 500.0) as i16;
                audio[0][i] = s;
                audio[1][i] = s;
            }
        }

        let c_sound = c_goom.evaluate(&audio);
        let rust_metrics = rust_sound.evaluate_c_pcm(&audio);

        assert_parity(cycle, &rust_sound, &rust_metrics, &c_sound);

        // Verify beat detection parity:
        // When a Goom is detected in C, timeSinceLastGoom is 0.
        // In Rust, rust_metrics.is_goom is true and time_since_last_goom is 0.
        let c_is_goom = c_sound.time_since_last_goom == 0;
        assert_eq!(
            rust_metrics.is_goom, c_is_goom,
            "Cycle {}: is_goom mismatch (Rust={}, C={})",
            cycle, rust_metrics.is_goom, c_is_goom
        );

        if rust_metrics.is_goom {
            assert_eq!(rust_metrics.time_since_last_goom, 0);
            assert!(
                (rust_metrics.goom_power - c_sound.goom_power).abs() < EPSILON,
                "Cycle {}: goom_power mismatch",
                cycle
            );
        }
    }
}

// ============================================================================
// 4. Extreme Saturation & Overflow Protection (+32767 and -32768)
// ============================================================================
/// Verifies parity and finite clamping invariants under full-scale `+32767` / `-32768` square and clipping waveforms.
#[test]
fn test_sound_tester_extreme_saturation() {
    let c_goom = CGoomInstance::new(640, 480);
    let mut rust_sound = GoomSoundState::new();

    // Test a variety of extreme saturation inputs
    for cycle in 0..100 {
        let mut audio = [[0i16; 512]; 2];

        match cycle % 4 {
            0 => {
                // Square wave between maximum positive and negative bounds
                for i in 0..512 {
                    let val = if (i / 32) % 2 == 0 { 32767i16 } else { -32768i16 };
                    audio[0][i] = val;
                    audio[1][i] = val;
                }
            }
            1 => {
                // Maximum positive clipping
                for i in 0..512 {
                    audio[0][i] = 32767;
                    audio[1][i] = 32767;
                }
            }
            2 => {
                // Maximum negative clipping (signed 16-bit boundary)
                for i in 0..512 {
                    audio[0][i] = -32768;
                    audio[1][i] = -32768;
                }
            }
            _ => {
                // Alternating max extremes every sample
                for i in 0..512 {
                    let val = if i % 2 == 0 { 32767i16 } else { -32768i16 };
                    audio[0][i] = val;
                    audio[1][i] = val;
                }
            }
        }

        let c_sound = c_goom.evaluate(&audio);
        let rust_metrics = rust_sound.evaluate_c_pcm(&audio);

        assert_parity(cycle, &rust_sound, &rust_metrics, &c_sound);

        // Validate overflow protection and volume clamp invariants
        assert!(rust_metrics.volume >= 0.0 && rust_metrics.volume <= 1.0);
        assert!(rust_sound.accelvar >= 0.0);
        assert!(rust_sound.speedvar >= 0.0 && rust_sound.speedvar <= 1.0);
        assert!(rust_metrics.volume.is_finite());
        assert!(rust_sound.accelvar.is_finite());
        assert!(rust_sound.speedvar.is_finite());
        assert!(rust_sound.goom_limit.is_finite());
    }
}

// ============================================================================
// 5. SoundMetrics Struct Conversions
// ============================================================================
/// Verifies every `SoundMetrics` field matches its corresponding C `SoundInfo` field across a ramping-amplitude stream.
#[test]
fn test_sound_metrics_struct_conversions() {
    let c_goom = CGoomInstance::new(640, 480);
    let mut rust_sound = GoomSoundState::new();

    // Stream test audio with mixed dynamic range to exercise all SoundMetrics fields
    for cycle in 0..80 {
        let mut audio = [[0i16; 512]; 2];
        let amp = (cycle as f32 * 400.0).min(32000.0);

        for i in 0..512 {
            let s0 = ((i as f32 * 0.1).sin() * amp) as i16;
            let s1 = ((i as f32 * 0.1).cos() * amp) as i16;
            audio[0][i] = s0;
            audio[1][i] = s1;
        }

        let c_sound = c_goom.evaluate(&audio);
        let rust_metrics = rust_sound.evaluate_c_pcm(&audio);

        // 1. volume: matches C sound.volume
        assert!(
            (rust_metrics.volume - c_sound.volume).abs() < EPSILON,
            "Cycle {}: SoundMetrics.volume ({}) != C volume ({})",
            cycle,
            rust_metrics.volume,
            c_sound.volume
        );

        // 2. accel: matches C sound.accelvar
        assert!(
            (rust_metrics.accel - c_sound.accelvar).abs() < EPSILON,
            "Cycle {}: SoundMetrics.accel ({}) != C accelvar ({})",
            cycle,
            rust_metrics.accel,
            c_sound.accelvar
        );

        // 3. speed: matches C sound.speedvar
        assert!(
            (rust_metrics.speed - c_sound.speedvar).abs() < EPSILON,
            "Cycle {}: SoundMetrics.speed ({}) != C speedvar ({})",
            cycle,
            rust_metrics.speed,
            c_sound.speedvar
        );

        // 4. time_since_last_goom: matches C sound.timeSinceLastGoom
        assert_eq!(
            rust_metrics.time_since_last_goom as i32,
            c_sound.time_since_last_goom,
            "Cycle {}: SoundMetrics.time_since_last_goom mismatch",
            cycle
        );

        // 5. time_since_last_big_goom: matches C sound.timeSinceLastBigGoom
        assert_eq!(
            rust_metrics.time_since_last_big_goom as i32,
            c_sound.time_since_last_big_goom,
            "Cycle {}: SoundMetrics.time_since_last_big_goom mismatch",
            cycle
        );

        // 6. is_goom: true iff time_since_last_goom == 0
        assert_eq!(
            rust_metrics.is_goom,
            c_sound.time_since_last_goom == 0,
            "Cycle {}: SoundMetrics.is_goom mismatch",
            cycle
        );

        // 7. is_big_goom: true iff time_since_last_big_goom == 0
        assert_eq!(
            rust_metrics.is_big_goom,
            c_sound.time_since_last_big_goom == 0,
            "Cycle {}: SoundMetrics.is_big_goom mismatch",
            cycle
        );

        // 8. goom_limit: matches C sound.goom_limit
        assert!(
            (rust_metrics.goom_limit - c_sound.goom_limit).abs() < EPSILON,
            "Cycle {}: SoundMetrics.goom_limit ({}) != C goom_limit ({})",
            cycle,
            rust_metrics.goom_limit,
            c_sound.goom_limit
        );

        // 9. goom_power: matches C sound.goomPower when is_goom is true
        if rust_metrics.is_goom {
            assert!(
                (rust_metrics.goom_power - c_sound.goom_power).abs() < EPSILON,
                "Cycle {}: SoundMetrics.goom_power ({}) != C goomPower ({})",
                cycle,
                rust_metrics.goom_power,
                c_sound.goom_power
            );
        }
    }
}
