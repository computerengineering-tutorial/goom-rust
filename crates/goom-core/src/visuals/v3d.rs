//! Minimal 3D vector math and perspective projection (port of `v3d.h` / `v3d.c`).
//!
//! Provides [`Vec3`] with Y-axis rotation, translation, and pinhole perspective
//! projection into 2D framebuffer coordinates where `+Y` is world-up and screen
//! coordinates have `+Y` pointing downward centered at `(width / 2, height / 2)`.

/// 3D Vector for perspective projection and mesh transformations.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Vec3 {
    /// Horizontal coordinate in 3D space (positive to the right).
    pub x: f32,
    /// Vertical coordinate in 3D space (positive upward; negated on screen projection).
    pub y: f32,
    /// Depth coordinate in 3D space (positive forward into the screen).
    pub z: f32,
}

impl Vec3 {
    /// Construct a new 3D vector `(x, y, z)`.
    #[inline(always)]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Rotate around the Y-axis using precomputed `cosa = cos(a)` and `sina = sin(a)`.
    ///
    /// Applies the 2D XZ-plane rotation:
    /// - `x' = x * cosa - z * sina`
    /// - `y' = y`
    /// - `z' = x * sina + z * cosa`
    #[inline(always)]
    pub fn rotate_y(self, cosa: f32, sina: f32) -> Self {
        Self {
            x: self.x * cosa - self.z * sina,
            y: self.y,
            z: self.x * sina + self.z * cosa,
        }
    }

    /// Translate this vector by `offset` (`self + offset`).
    #[inline(always)]
    pub fn translate(self, offset: Vec3) -> Self {
        Self {
            x: self.x + offset.x,
            y: self.y + offset.y,
            z: self.z + offset.z,
        }
    }

    /// Project a 3D vertex to 2D screen coordinates using pinhole perspective projection.
    ///
    /// Default focal distance in Goom 2k4: `D = 256.0`.
    ///
    /// # Projection Math & Clipping
    /// - Vertices with `z <= 2.0` are clipped (returns `None`) to avoid division by
    ///   zero, behind-camera inversion, or extreme magnification near the camera plane.
    /// - Otherwise, `xp = (distance * x / z) as i32` and `yp = (distance * y / z) as i32`.
    /// - Screen origin is centered at `(width / 2, height / 2)` with Y-axis flipped
    ///   (`sy = -yp + height / 2`) so `+Y` in 3D maps upward on screen.
    #[inline(always)]
    pub fn project_perspective(
        self,
        width: usize,
        height: usize,
        distance: f32,
    ) -> Option<(i32, i32)> {
        if self.z > 2.0 {
            // Perspective divide scaled by focal distance, truncated to integer pixels.
            let xp = (distance * self.x / self.z) as i32;
            let yp = (distance * self.y / self.z) as i32;
            // Shift origin to screen center and invert Y for top-down framebuffer rows.
            let sx = xp + (width as i32 >> 1);
            let sy = -yp + (height as i32 >> 1);
            Some((sx, sy))
        } else {
            None
        }
    }
}
