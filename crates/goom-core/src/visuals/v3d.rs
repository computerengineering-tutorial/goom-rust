/// 3D Vector for perspective projection and mesh transformations.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    #[inline(always)]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Rotate around Y-axis with precomputed cos and sin.
    #[inline(always)]
    pub fn rotate_y(self, cosa: f32, sina: f32) -> Self {
        Self {
            x: self.x * cosa - self.z * sina,
            y: self.y,
            z: self.x * sina + self.z * cosa,
        }
    }

    /// Translate by another vector.
    #[inline(always)]
    pub fn translate(self, offset: Vec3) -> Self {
        Self {
            x: self.x + offset.x,
            y: self.y + offset.y,
            z: self.z + offset.z,
        }
    }

    /// Project 3D vertex to 2D screen coordinates using perspective projection.
    /// Default focal distance in Goom 2k4: `D = 256.0`.
    #[inline(always)]
    pub fn project_perspective(
        self,
        width: usize,
        height: usize,
        distance: f32,
    ) -> Option<(i32, i32)> {
        if self.z > 2.0 {
            let xp = (distance * self.x / self.z) as i32;
            let yp = (distance * self.y / self.z) as i32;
            let sx = xp + (width as i32 >> 1);
            let sy = -yp + (height as i32 >> 1);
            Some((sx, sy))
        } else {
            None
        }
    }
}
