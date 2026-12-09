//! 32-bit RGBA pixel primitive and color blending operations.
//!
//! # Memory Layout & Endianness
//!
//! [`Pixel`] is `#[repr(transparent)]` around a `u32` whose **in-memory byte order** is always
//! `[R, G, B, A]` regardless of host CPU endianness:
//! - On **little-endian** architectures (x86_64, ARM64, wasm32), byte 0 is the least-significant
//!   byte, so `u32` is packed as `0xAABBGGRR` (`(a << 24) | (b << 16) | (g << 8) | r`).
//! - On **big-endian** architectures, byte 0 is the most-significant byte, so `u32` is packed as
//!   `0xRRGGBBAA` (`(r << 24) | (g << 16) | (b << 8) | a`).
//!
//! Because of this, `self.0.to_ne_bytes()` always yields `[r, g, b, a]`, and a `&[Pixel]` slice
//! can be reinterpreted directly as `&[u8]` for GPU texture uploads (`glTexSubImage2D`, `wgpu`,
//! HTML5 Canvas `ImageData`).

/// 32-bit RGBA pixel representation.
///
/// Byte order in memory is `[R, G, B, A]`, matching modern WebGL, WebGPU,
/// Android Surface, and Canvas ImageData layouts.
///
/// The inner `u32` stores the native-endian packed value (e.g. `0xAABBGGRR` on little-endian).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(transparent)]
pub struct Pixel(
    /// Native-endian packed 32-bit RGBA value whose memory bytes are `[R, G, B, A]`.
    pub u32,
);

impl Pixel {
    /// Solid opaque black (`R=0, G=0, B=0, A=255`).
    pub const BLACK: Pixel = Pixel::from_rgba(0, 0, 0, 255);
    /// Solid opaque white (`R=255, G=255, B=255, A=255`).
    pub const WHITE: Pixel = Pixel::from_rgba(255, 255, 255, 255);
    /// Fully transparent black (`0x00000000`).
    pub const TRANSPARENT: Pixel = Pixel(0);

    /// Construct a pixel from individual R, G, B, A components (0–255).
    ///
    /// Packs channels according to `target_endian` so that the resulting `u32` has
    /// `[r, g, b, a]` as its sequential bytes in memory.
    #[inline(always)]
    pub const fn from_rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        #[cfg(target_endian = "little")]
        {
            Pixel(((a as u32) << 24) | ((b as u32) << 16) | ((g as u32) << 8) | (r as u32))
        }
        #[cfg(target_endian = "big")]
        {
            Pixel(((r as u32) << 24) | ((g as u32) << 16) | ((b as u32) << 8) | (a as u32))
        }
    }

    /// Construct an opaque pixel from R, G, B components (Alpha is set to 255).
    #[inline(always)]
    pub const fn from_rgb(r: u8, g: u8, b: u8) -> Self {
        Self::from_rgba(r, g, b, 255)
    }

    /// Construct a pixel from a raw native-endian `u32` (memory layout `[R, G, B, A]`).
    #[inline(always)]
    pub const fn from_raw(raw: u32) -> Self {
        Pixel(raw)
    }

    /// Return the underlying raw native-endian `u32` value.
    #[inline(always)]
    pub const fn as_raw(self) -> u32 {
        self.0
    }

    /// Unpack into `[r, g, b, a]` bytes using native-endian byte extraction.
    #[inline(always)]
    pub fn to_bytes(self) -> [u8; 4] {
        self.0.to_ne_bytes()
    }

    /// Extract the red channel (`0..=255`).
    #[inline(always)]
    pub fn r(self) -> u8 {
        self.to_bytes()[0]
    }

    /// Extract the green channel (`0..=255`).
    #[inline(always)]
    pub fn g(self) -> u8 {
        self.to_bytes()[1]
    }

    /// Extract the blue channel (`0..=255`).
    #[inline(always)]
    pub fn b(self) -> u8 {
        self.to_bytes()[2]
    }

    /// Extract the alpha channel (`0..=255`).
    #[inline(always)]
    pub fn a(self) -> u8 {
        self.to_bytes()[3]
    }

    /// Multiplies RGB color channels by a scalar `factor`, clamped to `[0, 255]`,
    /// preserving the original alpha channel unchanged.
    #[inline]
    pub fn scale_rgb(self, factor: f32) -> Self {
        let bytes = self.to_bytes();
        let r = ((bytes[0] as f32 * factor).clamp(0.0, 255.0)) as u8;
        let g = ((bytes[1] as f32 * factor).clamp(0.0, 255.0)) as u8;
        let b = ((bytes[2] as f32 * factor).clamp(0.0, 255.0)) as u8;
        Self::from_rgba(r, g, b, bytes[3])
    }

    /// Saturating additive blend (`clamp(self + other, 0, 255)`) across all 4 RGBA channels.
    ///
    /// Used extensively by Goom's glow-based primitives (lines, stars, discs) so overlapping
    /// light sources accumulate brightness without wrapping around 255.
    #[inline]
    pub fn blend_add(self, other: Pixel) -> Self {
        let b1 = self.to_bytes();
        let b2 = other.to_bytes();
        Self::from_rgba(
            b1[0].saturating_add(b2[0]),
            b1[1].saturating_add(b2[1]),
            b1[2].saturating_add(b2[2]),
            b1[3].saturating_add(b2[3]),
        )
    }

    /// Linear interpolation blend: `self * (1 - t) + other * t` where `t` is clamped to `0.0..=1.0`.
    ///
    /// Interpolates all four channels (R, G, B, A) independently and truncates to `u8`.
    #[inline]
    pub fn lerp(self, other: Pixel, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        let inv_t = 1.0 - t;
        let b1 = self.to_bytes();
        let b2 = other.to_bytes();

        let r = (b1[0] as f32 * inv_t + b2[0] as f32 * t) as u8;
        let g = (b1[1] as f32 * inv_t + b2[1] as f32 * t) as u8;
        let b = (b1[2] as f32 * inv_t + b2[2] as f32 * t) as u8;
        let a = (b1[3] as f32 * inv_t + b2[3] as f32 * t) as u8;
        Self::from_rgba(r, g, b, a)
    }
}
