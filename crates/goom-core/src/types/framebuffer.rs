//! Row-major 2D software framebuffer for Goom's CPU rendering pipeline.
//!
//! Pixels are stored contiguously in top-to-bottom, left-to-right row-major order:
//! `index = y * width + x`, where `(0, 0)` is the top-left corner and `(width - 1, height - 1)`
//! is the bottom-right corner. Because [`Pixel`] is `#[repr(transparent)]` over `u32`,
//! the backing `Vec<Pixel>` can be exposed zero-copy as `&[u8]` or `&[u32]`.

use super::pixel::Pixel;

/// 2D software framebuffer storing linear RGBA pixels in row-major order.
///
/// Pre-allocated at initialization or [`FrameBuffer::resize`] to guarantee zero heap
/// allocation during per-frame render updates.
#[derive(Debug, Clone)]
pub struct FrameBuffer {
    /// Width of the framebuffer in pixels.
    width: usize,
    /// Height of the framebuffer in pixels.
    height: usize,
    /// Contiguous row-major pixel storage of length `width * height`.
    pixels: Vec<Pixel>,
}

impl FrameBuffer {
    /// Create a new `FrameBuffer` of `width x height` filled with [`Pixel::BLACK`].
    pub fn new(width: usize, height: usize) -> Self {
        let size = width
            .checked_mul(height)
            .expect("FrameBuffer dimensions overflow usize");
        Self {
            width,
            height,
            pixels: vec![Pixel::BLACK; size],
        }
    }

    /// Return the framebuffer width in pixels.
    #[inline(always)]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Return the framebuffer height in pixels.
    #[inline(always)]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Return the total number of pixels (`width * height`).
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.pixels.len()
    }

    /// Return `true` if the framebuffer contains zero pixels (`width == 0 || height == 0`).
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.pixels.is_empty()
    }

    /// Resize the buffer if dimensions change, filling any newly grown pixels with [`Pixel::BLACK`].
    ///
    /// No-ops if `(width, height)` matches the current dimensions; otherwise reuses the
    /// existing `Vec` capacity when shrinking or fitting within prior capacity.
    pub fn resize(&mut self, width: usize, height: usize) {
        if self.width == width && self.height == height {
            return;
        }
        let size = width
            .checked_mul(height)
            .expect("FrameBuffer dimensions overflow usize");
        self.width = width;
        self.height = height;
        self.pixels.resize(size, Pixel::BLACK);
    }

    /// Fill the entire framebuffer with a single color.
    #[inline]
    pub fn clear(&mut self, color: Pixel) {
        self.pixels.fill(color);
    }

    /// Get pixel at `(x, y)` with bounds checking; returns `None` if out of bounds.
    #[inline]
    pub fn get(&self, x: usize, y: usize) -> Option<Pixel> {
        if x < self.width && y < self.height {
            Some(self.pixels[y * self.width + x])
        } else {
            None
        }
    }

    /// Set pixel at `(x, y)` with bounds checking; silently ignores out-of-bounds coordinates.
    #[inline]
    pub fn set(&mut self, x: usize, y: usize, pixel: Pixel) {
        if x < self.width && y < self.height {
            self.pixels[y * self.width + x] = pixel;
        }
    }

    /// Fast unchecked pixel read at `(x, y)`.
    ///
    /// # Safety
    /// Caller must guarantee `x < width` and `y < height` so that `y * width + x < self.pixels.len()`.
    #[inline(always)]
    pub unsafe fn get_unchecked(&self, x: usize, y: usize) -> Pixel {
        *self.pixels.get_unchecked(y * self.width + x)
    }

    /// Fast unchecked pixel write at `(x, y)`.
    ///
    /// # Safety
    /// Caller must guarantee `x < width` and `y < height` so that `y * width + x < self.pixels.len()`.
    #[inline(always)]
    pub unsafe fn set_unchecked(&mut self, x: usize, y: usize, pixel: Pixel) {
        *self.pixels.get_unchecked_mut(y * self.width + x) = pixel;
    }

    /// Return an immutable slice of all pixels in row-major order.
    #[inline(always)]
    pub fn as_slice(&self) -> &[Pixel] {
        &self.pixels
    }

    /// Return a mutable slice of all pixels in row-major order.
    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [Pixel] {
        &mut self.pixels
    }

    /// Exposes raw byte slice `[u8]` (`[R, G, B, A, ...]`) suitable for texture uploads
    /// (e.g. `glTexSubImage2D`, `wgpu::Queue::write_texture`, or Canvas `putImageData`).
    #[inline(always)]
    pub fn as_raw_bytes(&self) -> &[u8] {
        let ptr = self.pixels.as_ptr() as *const u8;
        let len = self.pixels.len() * std::mem::size_of::<Pixel>();
        // SAFETY: Pixel is repr(transparent) around u32, and all bit patterns of u8 are valid.
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }

    /// Exposes raw `&[u32]` slice of packed native-endian RGBA pixels.
    #[inline(always)]
    pub fn as_raw_u32(&self) -> &[u32] {
        let ptr = self.pixels.as_ptr() as *const u32;
        let len = self.pixels.len();
        // SAFETY: Pixel is repr(transparent) around u32.
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }

    /// Exposes mutable raw `&mut [u32]` slice of packed native-endian RGBA pixels.
    #[inline(always)]
    pub fn as_raw_u32_mut(&mut self) -> &mut [u32] {
        let ptr = self.pixels.as_mut_ptr() as *mut u32;
        let len = self.pixels.len();
        // SAFETY: Pixel is repr(transparent) around u32.
        unsafe { std::slice::from_raw_parts_mut(ptr, len) }
    }
}
