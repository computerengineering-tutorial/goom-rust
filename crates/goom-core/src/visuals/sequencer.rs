//! Automated scene director and state machine for Goom visual presets.
//!
//! [`SceneSequencer`] cycles through the four high-level [`SceneMode`] presets
//! on either a fixed frame timer (`scene_duration_frames`, ~12 s at 60 FPS) or
//! on major musical drops (`SoundMetrics::is_big_goom`) once a minimum dwell
//! cooldown (`180` frames, ~3 s at 60 FPS) has elapsed.

use crate::audio::sound_state::SoundMetrics;

/// Available scene archetypes in Goom.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SceneMode {
    /// Iconic Waveform Lines + Radial Fireworks + Zoom Tunnel.
    NeonHighway,
    /// 3D Ribbon Tentacles + Water Ripple Waves + Particle Trails.
    CyberTentacles,
    /// Iterated Function System Fractal Flames + Circular Line + Soft Glow.
    MysticIFS,
    /// Starfield Hyperspace Warp + Pulsing Wave Lines + Fast Zoom.
    Hyperspace,
}

/// Automated scene director that choreographs Goom visual layers
/// over time and triggers dramatic shifts on major drops (`is_big_goom`).
pub struct SceneSequencer {
    /// Currently active visual scene preset.
    current_scene: SceneMode,
    /// When `true`, [`SceneSequencer::update`] advances the frame counter and
    /// transitions automatically; when `false`, the current scene is held.
    auto_cycle: bool,
    /// Number of frames spent in `current_scene` since the last transition.
    frames_in_scene: u32,
    /// Maximum number of frames before forcing a transition to the next scene.
    scene_duration_frames: u32,
}

impl SceneSequencer {
    /// Create a new [`SceneSequencer`] starting at [`SceneMode::NeonHighway`]
    /// with auto-cycling enabled and a 720-frame (~12 s at 60 FPS) scene duration.
    pub fn new() -> Self {
        Self {
            current_scene: SceneMode::NeonHighway,
            auto_cycle: true,
            frames_in_scene: 0,
            scene_duration_frames: 720, // ~12 seconds at 60 FPS
        }
    }

    /// Return the currently active [`SceneMode`].
    #[inline(always)]
    pub fn current_scene(&self) -> SceneMode {
        self.current_scene
    }

    /// Force an immediate switch to `scene` and reset the scene frame counter.
    #[inline(always)]
    pub fn set_scene(&mut self, scene: SceneMode) {
        self.current_scene = scene;
        self.frames_in_scene = 0;
    }

    /// Enable or disable automatic scene cycling in [`SceneSequencer::update`].
    #[inline(always)]
    pub fn set_auto_cycle(&mut self, enabled: bool) {
        self.auto_cycle = enabled;
    }

    /// Advance the director clock by one frame and return the active [`SceneMode`].
    ///
    /// Transitions to the next scene in the ring (`NeonHighway -> CyberTentacles ->
    /// MysticIFS -> Hyperspace -> NeonHighway`) when either:
    /// - `metrics.is_big_goom` is true after at least 181 frames in the current scene, or
    /// - `frames_in_scene` reaches `scene_duration_frames`.
    pub fn update(&mut self, metrics: &SoundMetrics) -> SceneMode {
        if !self.auto_cycle {
            return self.current_scene;
        }

        self.frames_in_scene += 1;

        // Trigger immediate scene change on major musical drops (after a 180-frame
        // minimum dwell cooldown) or when the scene timer expires.
        if (metrics.is_big_goom && self.frames_in_scene > 180)
            || self.frames_in_scene >= self.scene_duration_frames
        {
            self.advance_next_scene();
        }

        self.current_scene
    }

    /// Reset `frames_in_scene` and step `current_scene` to the next preset in
    /// the cyclic sequence.
    fn advance_next_scene(&mut self) {
        self.frames_in_scene = 0;
        self.current_scene = match self.current_scene {
            SceneMode::NeonHighway => SceneMode::CyberTentacles,
            SceneMode::CyberTentacles => SceneMode::MysticIFS,
            SceneMode::MysticIFS => SceneMode::Hyperspace,
            SceneMode::Hyperspace => SceneMode::NeonHighway,
        };
    }
}

impl Default for SceneSequencer {
    /// Returns a [`SceneSequencer`] initialized via [`SceneSequencer::new`].
    fn default() -> Self {
        Self::new()
    }
}
