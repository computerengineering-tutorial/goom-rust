use super::pixel::Pixel;

/// 2D software framebuffer storing linear RGBA pixels.
/// Pre-allocated to guarantee zero heap allocation during render updates.
#[derive(Debug, Clone)]
pub struct FrameBuffer {
    width: usize,
    height: usize,
    pixels: Vec<Pixel>,
}

impl FrameBuffer {
    /// Create a new FrameBuffer filled with black pixels.
    pub fn new(width: usize, height: usize) -> Self {
        let size = width * height;
        Self {
            width,
            height,
            pixels: vec![Pixel::BLACK; size],
        }
    }

    #[inline(always)]
    pub fn width(&self) -> usize {
        self.width
    }

    #[inline(always)]
    pub fn height(&self) -> usize {
        self.height
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.pixels.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.pixels.is_empty()
    }

    /// Resize the buffer if dimensions change. Reuses capacity if possible.
    pub fn resize(&mut self, width: usize, height: usize) {
        if self.width == width && self.height == height {
            return;
        }
        self.width = width;
        self.height = height;
        self.pixels.resize(width * height, Pixel::BLACK);
    }

    /// Fill the entire framebuffer with a single color.
    #[inline]
    pub fn clear(&mut self, color: Pixel) {
        self.pixels.fill(color);
    }

    /// Get pixel at (x, y) with bounds checking.
    #[inline]
    pub fn get(&self, x: usize, y: usize) -> Option<Pixel> {
        if x < self.width && y < self.height {
            Some(self.pixels[y * self.width + x])
        } else {
            None
        }
    }

    /// Set pixel at (x, y) with bounds checking.
    #[inline]
    pub fn set(&mut self, x: usize, y: usize, pixel: Pixel) {
        if x < self.width && y < self.height {
            self.pixels[y * self.width + x] = pixel;
        }
    }

    /// Fast unchecked pixel get.
    ///
    /// # Safety
    /// Caller must guarantee `x < width` and `y < height`.
    #[inline(always)]
    pub unsafe fn get_unchecked(&self, x: usize, y: usize) -> Pixel {
        *self.pixels.get_unchecked(y * self.width + x)
    }

    /// Fast unchecked pixel set.
    ///
    /// # Safety
    /// Caller must guarantee `x < width` and `y < height`.
    #[inline(always)]
    pub unsafe fn set_unchecked(&mut self, x: usize, y: usize, pixel: Pixel) {
        *self.pixels.get_unchecked_mut(y * self.width + x) = pixel;
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[Pixel] {
        &self.pixels
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [Pixel] {
        &mut self.pixels
    }

    /// Exposes raw byte slice `[u8]` suitable for texture uploads
    /// (e.g. `glTexSubImage2D`, `wgpu::Queue::write_texture`, or Canvas `putImageData`).
    #[inline(always)]
    pub fn as_raw_bytes(&self) -> &[u8] {
        let ptr = self.pixels.as_ptr() as *const u8;
        let len = self.pixels.len() * std::mem::size_of::<Pixel>();
        // SAFETY: Pixel is repr(transparent) around u32, and all bit patterns of u8 are valid.
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }

    /// Exposes raw `&[u32]` slice.
    #[inline(always)]
    pub fn as_raw_u32(&self) -> &[u32] {
        let ptr = self.pixels.as_ptr() as *const u32;
        let len = self.pixels.len();
        // SAFETY: Pixel is repr(transparent) around u32.
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }

    /// Exposes mutable raw `&mut [u32]` slice.
    #[inline(always)]
    pub fn as_raw_u32_mut(&mut self) -> &mut [u32] {
        let ptr = self.pixels.as_mut_ptr() as *mut u32;
        let len = self.pixels.len();
        unsafe { std::slice::from_raw_parts_mut(ptr, len) }
    }
}
