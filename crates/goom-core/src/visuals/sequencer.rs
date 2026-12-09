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
    current_scene: SceneMode,
    auto_cycle: bool,
    frames_in_scene: u32,
    scene_duration_frames: u32,
}

impl SceneSequencer {
    pub fn new() -> Self {
        Self {
            current_scene: SceneMode::NeonHighway,
            auto_cycle: true,
            frames_in_scene: 0,
            scene_duration_frames: 720, // ~12 seconds at 60 FPS
        }
    }

    #[inline(always)]
    pub fn current_scene(&self) -> SceneMode {
        self.current_scene
    }

    #[inline(always)]
    pub fn set_scene(&mut self, scene: SceneMode) {
        self.current_scene = scene;
        self.frames_in_scene = 0;
    }

    #[inline(always)]
    pub fn set_auto_cycle(&mut self, enabled: bool) {
        self.auto_cycle = enabled;
    }

    /// Advance director clock and update active scene.
    pub fn update(&mut self, metrics: &SoundMetrics) -> SceneMode {
        if !self.auto_cycle {
            return self.current_scene;
        }

        self.frames_in_scene += 1;

        // Trigger immediate scene change on major musical drops or timer expiration
        if (metrics.is_big_goom && self.frames_in_scene > 180)
            || self.frames_in_scene >= self.scene_duration_frames
        {
            self.advance_next_scene();
        }

        self.current_scene
    }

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
    fn default() -> Self {
        Self::new()
    }
}
