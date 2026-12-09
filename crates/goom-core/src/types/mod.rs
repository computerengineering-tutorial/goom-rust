//! Core data types for Goom's software rendering and deterministic randomness.
//!
//! - [`framebuffer`]: 2D linear RGBA [`FrameBuffer`] with bounds-checked and unchecked accessors.
//! - [`pixel`]: `#[repr(transparent)]` 32-bit RGBA [`Pixel`] with saturating additive and linear
//!   blending.
//! - [`random`]: Goom 2k4's 65,536-entry table PRNG ([`GoomRandom`]) and GNU libc `TYPE_3`
//!   lagged-Fibonacci emulator ([`GlibcRandom`]).

/// 2D software framebuffer storing linear RGBA pixels.
pub mod framebuffer;
/// 32-bit RGBA pixel representation and blending operations.
pub mod pixel;
/// Deterministic PRNGs matching Goom 2k4 (`goom_random`) and GNU libc (`random()`).
pub mod random;

pub use framebuffer::FrameBuffer;
pub use pixel::Pixel;
pub use random::{GlibcRandom, GoomRandom};
