/// 32-bit RGBA pixel representation.
/// Byte order in memory is `[R, G, B, A]`, matching modern WebGL, WebGPU,
/// Android Surface, and Canvas ImageData layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(transparent)]
pub struct Pixel(pub u32);

impl Pixel {
    pub const BLACK: Pixel = Pixel::from_rgba(0, 0, 0, 255);
    pub const WHITE: Pixel = Pixel::from_rgba(255, 255, 255, 255);
    pub const TRANSPARENT: Pixel = Pixel(0);

    /// Construct a pixel from individual R, G, B, A components (0-255).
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

    /// Construct an opaque pixel from R, G, B components (Alpha is 255).
    #[inline(always)]
    pub const fn from_rgb(r: u8, g: u8, b: u8) -> Self {
        Self::from_rgba(r, g, b, 255)
    }

    /// Construct a pixel from raw `u32`.
    #[inline(always)]
    pub const fn from_raw(raw: u32) -> Self {
        Pixel(raw)
    }

    /// Return raw `u32` value.
    #[inline(always)]
    pub const fn as_raw(self) -> u32 {
        self.0
    }

    /// Unpack into `[r, g, b, a]` bytes.
    #[inline(always)]
    pub fn to_bytes(self) -> [u8; 4] {
        self.0.to_ne_bytes()
    }

    #[inline(always)]
    pub fn r(self) -> u8 {
        self.to_bytes()[0]
    }

    #[inline(always)]
    pub fn g(self) -> u8 {
        self.to_bytes()[1]
    }

    #[inline(always)]
    pub fn b(self) -> u8 {
        self.to_bytes()[2]
    }

    #[inline(always)]
    pub fn a(self) -> u8 {
        self.to_bytes()[3]
    }

    /// Multiplies RGB color channels by a scalar factor `[0.0, ...]`, clamped at 255.
    #[inline]
    pub fn scale_rgb(self, factor: f32) -> Self {
        let bytes = self.to_bytes();
        let r = ((bytes[0] as f32 * factor).clamp(0.0, 255.0)) as u8;
        let g = ((bytes[1] as f32 * factor).clamp(0.0, 255.0)) as u8;
        let b = ((bytes[2] as f32 * factor).clamp(0.0, 255.0)) as u8;
        Self::from_rgba(r, g, b, bytes[3])
    }

    /// Saturating additive blend with another pixel.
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

    /// Linear interpolation blend: `self * (1 - t) + other * t` where `t` is `0.0..=1.0`.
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
