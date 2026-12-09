//! Visual effect subsystems for the Goom 2k4 rendering pipeline.
//!
//! This module organizes the independent visualizers, feedback filters,
//! 3D geometry primitives, and scene orchestration logic that compose each frame
//! in response to analyzed audio metrics.

/// Rotozoom convolution and bright-flash lighting post-processing effect.
pub mod convolve;
/// Dynamic vector-displacement grid and 4-tap bilinear subpixel zoom feedback filter.
pub mod feedback;
/// Iterated Function System (IFS) flame fractal generator and renderer.
pub mod ifs;
/// Dual-channel stereo waveform oscilloscope line renderer.
pub mod lines;
/// Precomputed 128x128 spatial attenuation/brightness motifs for [`convolve`].
pub mod motifs;
/// High-level scene state machine and beat-synchronized effect scheduler.
pub mod sequencer;
/// 3D particle starfield and fireworks visualizers.
pub mod stars;
/// 3D sinusoidal tentacle/ribbon renderer.
pub mod tentacle3d;
/// Lightweight 3D vector math and perspective projection helpers.
pub mod v3d;
/// Vertical water-ripple scanline distortion filter.
pub mod water;

pub use convolve::ConvolveFx;

pub use feedback::FeedbackFilter;
pub use ifs::IfsFractal;
pub use lines::{GoomLines, LineMode};
pub use sequencer::{SceneMode, SceneSequencer};
pub use stars::{StarMode, StarParticle, Starfield};
pub use tentacle3d::Tentacles3d;
pub use v3d::Vec3;
pub use water::WaterDistortion;
