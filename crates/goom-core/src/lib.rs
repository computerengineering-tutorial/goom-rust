//! # Goom Core
//!
//! A modernized, ultra-fast, zero-allocation audio analysis and visualization engine,
//! ported from the classic Goom 2k4 visualizer.
//!
//! ## Architecture Overview
//!
//! The crate is organized into four core layers:
//! - [`audio`]: Real-time PCM/float audio ingestion, Goom 2k4 beat/momentum state machine
//!   ([`GoomSoundState`]), and optional Hann-windowed FFT spectrum analysis ([`SpectrumAnalyzer`]).
//! - [`types`]: Core data primitives — 32-bit RGBA [`Pixel`], linear 2D [`FrameBuffer`], and
//!   deterministic PRNGs ([`GoomRandom`], [`types::GlibcRandom`]) matching Goom 2k4's C tables.
//! - [`draw`]: Low-level additive-blended rasterization primitives (points, 16.16 fixed-point DDA
//!   lines, and radial-falloff discs).
//! - [`visuals`]: Individual visual effects (`GoomLines`, `Tentacles3d`, `IfsFractal`,
//!   `Starfield`, `WaterDistortion`, `FeedbackFilter`, `ConvolveFx`, `SceneSequencer`).
//! - [`engine`]: [`GoomEngine`], which orchestrates the double-buffered feedback pipeline and
//!   8-state Goom state machine each frame.
//!
//! Designed to run on **Desktop**, **Android**, and **WebAssembly (Web)** with minimal footprint.

/// Audio ingestion, beat/momentum detection, and FFT spectrum analysis.
pub mod audio;
/// Low-level additive-blended 2D rasterization primitives (points, lines, discs).
pub mod draw;
/// Main [`GoomEngine`] pipeline, 8-state machine, and frame orchestration.
pub mod engine;
/// Core framebuffer, pixel, and deterministic PRNG primitives.
pub mod types;
/// Visual effect modules (lines, 3D tentacles, IFS fractal, starfield, feedback, convolve).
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
