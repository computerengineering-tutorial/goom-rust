//! # Goom Core
//!
//! A modernized, ultra-fast, zero-allocation audio analysis and visualization engine,
//! ported from the classic Goom 2k4 visualizer.
//!
//! Features the full suite of Goom effects:
//! - Waveform Oscilloscope Lines (`GoomLines`)
//! - 3D Perspective Tentacles (`Tentacles3d`)
//! - IFS Dancing Fractal Flames (`IfsFractal`)
//! - Flying Starfield & Fireworks (`Starfield`)
//! - Water Sinusoidal Ripple Distortion (`WaterDistortion`)
//! - Motion Blur Zoom Feedback (`FeedbackFilter`)
//! - Scene Director (`SceneSequencer`)
//!
//! Designed to run on **Desktop**, **Android**, and **WebAssembly (Web)** with minimal footprint.

pub mod audio;
pub mod draw;
pub mod engine;
pub mod types;
pub mod visuals;

pub use audio::{
    AudioProcessor, GoomSoundState, SoundMetrics, SpectrumAnalyzer, SpectrumData, AUDIO_SAMPLE_LEN,
    NUM_AUDIO_CHANNELS, NUM_BANDS,
};
pub use engine::GoomEngine;
pub use types::{FrameBuffer, GoomRandom, Pixel};
pub use visuals::{
    FeedbackFilter, GoomLines, IfsFractal, LineMode, SceneMode, SceneSequencer, StarMode,
    StarParticle, Starfield, Tentacles3d, Vec3, WaterDistortion,
};
