//! Authentic Goom 2k4 Flying Stars / Fireworks FX (`flying_stars_fx.c`).
//! Bit-for-bit PRNG and particle physics parity.

use crate::audio::sound_state::SoundMetrics;
use crate::draw::draw_line;
use crate::types::{FrameBuffer, GoomRandom, Pixel};

pub const NCOL: usize = 15;
pub const MAX_STARS: usize = 512;

pub const FIREWORKS_FX: i32 = 0;
pub const RAIN_FX: i32 = 1;
pub const FOUNTAIN_FX: i32 = 2;
pub const LAST_FX: i32 = 3;

pub type StarParticle = Star;
pub type StarMode = i32;

pub const COLVAL: [u32; NCOL] = [
    0x1416181a,
    0x1419181a,
    0x141f181a,
    0x1426181a,
    0x142a181a,
    0x142f181a,
    0x1436181a,
    0x142f1819,
    0x14261615,
    0x13201411,
    0x111a100a,
    0x0c180508,
    0x08100304,
    0x00050101,
    0x00000000,
];

#[rustfmt::skip]
pub const SIN256: [f32; 256] = [
    0.0, 0.0245412, 0.0490677, 0.0735646, 0.0980171, 0.122411, 0.14673, 0.170962,
    0.19509, 0.219101, 0.24298, 0.266713, 0.290285, 0.313682, 0.33689, 0.359895,
    0.382683, 0.405241, 0.427555, 0.449611, 0.471397, 0.492898, 0.514103, 0.534998,
    0.55557, 0.575808, 0.595699, 0.615232, 0.634393, 0.653173, 0.671559, 0.689541,
    0.707107, 0.724247, 0.740951, 0.757209, 0.77301, 0.788346, 0.803208, 0.817585,
    0.83147, 0.844854, 0.857729, 0.870087, 0.881921, 0.893224, 0.903989, 0.91421,
    0.92388, 0.932993, 0.941544, 0.949528, 0.95694, 0.963776, 0.970031, 0.975702,
    0.980785, 0.985278, 0.989177, 0.99248, 0.995185, 0.99729, 0.998795, 0.999699,
    1.0, 0.999699, 0.998795, 0.99729, 0.995185, 0.99248, 0.989177, 0.985278,
    0.980785, 0.975702, 0.970031, 0.963776, 0.95694, 0.949528, 0.941544, 0.932993,
    0.92388, 0.91421, 0.903989, 0.893224, 0.881921, 0.870087, 0.857729, 0.844854,
    0.83147, 0.817585, 0.803208, 0.788346, 0.77301, 0.757209, 0.740951, 0.724247,
    0.707107, 0.689541, 0.671559, 0.653173, 0.634393, 0.615232, 0.595699, 0.575808,
    0.55557, 0.534998, 0.514103, 0.492898, 0.471397, 0.449611, 0.427555, 0.405241,
    0.382683, 0.359895, 0.33689, 0.313682, 0.290285, 0.266713, 0.24298, 0.219101,
    0.19509, 0.170962, 0.14673, 0.122411, 0.0980171, 0.0735646, 0.0490677, 0.0245412,
    1.22465e-16, -0.0245412, -0.0490677, -0.0735646, -0.0980171, -0.122411, -0.14673, -0.170962,
    -0.19509, -0.219101, -0.24298, -0.266713, -0.290285, -0.313682, -0.33689, -0.359895,
    -0.382683, -0.405241, -0.427555, -0.449611, -0.471397, -0.492898, -0.514103, -0.534998,
    -0.55557, -0.575808, -0.595699, -0.615232, -0.634393, -0.653173, -0.671559, -0.689541,
    -0.707107, -0.724247, -0.740951, -0.757209, -0.77301, -0.788346, -0.803208, -0.817585,
    -0.83147, -0.844854, -0.857729, -0.870087, -0.881921, -0.893224, -0.903989, -0.91421,
    -0.92388, -0.932993, -0.941544, -0.949528, -0.95694, -0.963776, -0.970031, -0.975702,
    -0.980785, -0.985278, -0.989177, -0.99248, -0.995185, -0.99729, -0.998795, -0.999699,
    -1.0, -0.999699, -0.998795, -0.99729, -0.995185, -0.99248, -0.989177, -0.985278,
    -0.980785, -0.975702, -0.970031, -0.963776, -0.95694, -0.949528, -0.941544, -0.932993,
    -0.92388, -0.91421, -0.903989, -0.893224, -0.881921, -0.870087, -0.857729, -0.844854,
    -0.83147, -0.817585, -0.803208, -0.788346, -0.77301, -0.757209, -0.740951, -0.724247,
    -0.707107, -0.689541, -0.671559, -0.653173, -0.634393, -0.615232, -0.595699, -0.575808,
    -0.55557, -0.534998, -0.514103, -0.492898, -0.471397, -0.449611, -0.427555, -0.405241,
    -0.382683, -0.359895, -0.33689, -0.313682, -0.290285, -0.266713, -0.24298, -0.219101,
    -0.19509, -0.170962, -0.14673, -0.122411, -0.0980171, -0.0735646, -0.0490677, -0.0245412,
];

#[rustfmt::skip]
pub const COS256: [f32; 256] = [
    0.0, 0.999699, 0.998795, 0.99729, 0.995185, 0.99248, 0.989177, 0.985278,
    0.980785, 0.975702, 0.970031, 0.963776, 0.95694, 0.949528, 0.941544, 0.932993,
    0.92388, 0.91421, 0.903989, 0.893224, 0.881921, 0.870087, 0.857729, 0.844854,
    0.83147, 0.817585, 0.803208, 0.788346, 0.77301, 0.757209, 0.740951, 0.724247,
    0.707107, 0.689541, 0.671559, 0.653173, 0.634393, 0.615232, 0.595699, 0.575808,
    0.55557, 0.534998, 0.514103, 0.492898, 0.471397, 0.449611, 0.427555, 0.405241,
    0.382683, 0.359895, 0.33689, 0.313682, 0.290285, 0.266713, 0.24298, 0.219101,
    0.19509, 0.170962, 0.14673, 0.122411, 0.0980171, 0.0735646, 0.0490677, 0.0245412,
    6.12323e-17, -0.0245412, -0.0490677, -0.0735646, -0.0980171, -0.122411, -0.14673, -0.170962,
    -0.19509, -0.219101, -0.24298, -0.266713, -0.290285, -0.313682, -0.33689, -0.359895,
    -0.382683, -0.405241, -0.427555, -0.449611, -0.471397, -0.492898, -0.514103, -0.534998,
    -0.55557, -0.575808, -0.595699, -0.615232, -0.634393, -0.653173, -0.671559, -0.689541,
    -0.707107, -0.724247, -0.740951, -0.757209, -0.77301, -0.788346, -0.803208, -0.817585,
    -0.83147, -0.844854, -0.857729, -0.870087, -0.881921, -0.893224, -0.903989, -0.91421,
    -0.92388, -0.932993, -0.941544, -0.949528, -0.95694, -0.963776, -0.970031, -0.975702,
    -0.980785, -0.985278, -0.989177, -0.99248, -0.995185, -0.99729, -0.998795, -0.999699,
    -1.0, -0.999699, -0.998795, -0.99729, -0.995185, -0.99248, -0.989177, -0.985278,
    -0.980785, -0.975702, -0.970031, -0.963776, -0.95694, -0.949528, -0.941544, -0.932993,
    -0.92388, -0.91421, -0.903989, -0.893224, -0.881921, -0.870087, -0.857729, -0.844854,
    -0.83147, -0.817585, -0.803208, -0.788346, -0.77301, -0.757209, -0.740951, -0.724247,
    -0.707107, -0.689541, -0.671559, -0.653173, -0.634393, -0.615232, -0.595699, -0.575808,
    -0.55557, -0.534998, -0.514103, -0.492898, -0.471397, -0.449611, -0.427555, -0.405241,
    -0.382683, -0.359895, -0.33689, -0.313682, -0.290285, -0.266713, -0.24298, -0.219101,
    -0.19509, -0.170962, -0.14673, -0.122411, -0.0980171, -0.0735646, -0.0490677, -0.0245412,
    -1.83697e-16, 0.0245412, 0.0490677, 0.0735646, 0.0980171, 0.122411, 0.14673, 0.170962,
    0.19509, 0.219101, 0.24298, 0.266713, 0.290285, 0.313682, 0.33689, 0.359895,
    0.382683, 0.405241, 0.427555, 0.449611, 0.471397, 0.492898, 0.514103, 0.534998,
    0.55557, 0.575808, 0.595699, 0.615232, 0.634393, 0.653173, 0.671559, 0.689541,
    0.707107, 0.724247, 0.740951, 0.757209, 0.77301, 0.788346, 0.803208, 0.817585,
    0.83147, 0.844854, 0.857729, 0.870087, 0.881921, 0.893224, 0.903989, 0.91421,
    0.92388, 0.932993, 0.941544, 0.949528, 0.95694, 0.963776, 0.970031, 0.975702,
    0.980785, 0.985278, 0.989177, 0.99248, 0.995185, 0.99729, 0.998795, 0.999699,
];

#[derive(Debug, Clone, Copy, Default)]
pub struct Star {
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub ax: f32,
    pub ay: f32,
    pub age: f32,
    pub vage: f32,
}

pub struct Starfield {
    pub fx_mode: i32,
    pub nb_stars: usize,
    pub max_stars: usize,
    pub stars: [Star; MAX_STARS],
    pub min_age: f32,
    pub max_age: f32,
    pub width: usize,
    pub height: usize,
}

impl Starfield {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            fx_mode: FIREWORKS_FX,
            nb_stars: 0,
            max_stars: 512,
            stars: [Star::default(); MAX_STARS],
            min_age: 1.0 - 99.0 / 100.0,
            max_age: 1.0 - 80.0 / 100.0,
            width,
            height,
        }
    }

    pub fn resize(&mut self, width: usize, height: usize) {
        self.width = width;
        self.height = height;
    }

    fn add_a_bomb(
        &mut self,
        mx: i32,
        my: i32,
        radius: f32,
        vage: f32,
        gravity: f32,
        grandom: &mut GoomRandom,
    ) {
        if self.nb_stars >= self.max_stars {
            return;
        }
        let i = self.nb_stars;
        self.nb_stars += 1;

        let mut ro = radius * (grandom.irand(100) as f32) / 100.0;
        ro *= (grandom.irand(100) as f32) / 100.0 + 1.0;
        let theta = grandom.irand(256) as usize;

        self.stars[i].x = mx as f32;
        self.stars[i].y = my as f32;
        self.stars[i].vx = ro * COS256[theta];
        self.stars[i].vy = -0.2 + ro * SIN256[theta];
        self.stars[i].ax = 0.0;
        self.stars[i].ay = gravity;
        self.stars[i].age = 0.0;
        self.stars[i].vage = if vage < self.min_age {
            self.min_age
        } else {
            vage
        };
    }

    fn fs_sound_event_occured(
        &mut self,
        goom_power: f32,
        time_since_last_big_goom: i32,
        grandom: &mut GoomRandom,
    ) {
        let mut max = (((1.0 + goom_power) * (grandom.irand(150) as f32)) as i32) + 100;
        let mut radius = (1.0 + goom_power) * ((grandom.irand(150) + 50) as f32) / 300.0;
        let mx: i32;
        let my: i32;
        let vage: f32;
        let gravity: f32;

        match self.fx_mode {
            FIREWORKS_FX => {
                let h_half = (self.height as i32) / 2;
                let min_dist_sq = h_half * h_half;
                let mut lx: i32;
                let mut ly: i32;
                loop {
                    lx = grandom.irand(self.width as i32);
                    ly = grandom.irand(self.height as i32);
                    let dx = lx - (self.width as i32) / 2;
                    let dy = ly - (self.height as i32) / 2;
                    if dx * dx + dy * dy >= min_dist_sq {
                        break;
                    }
                }
                mx = lx;
                my = ly;
                vage = self.max_age * (1.0 - goom_power);
                gravity = 0.02;
            }
            RAIN_FX => {
                let mut lx = grandom.irand(self.width as i32);
                if lx > (self.width as i32) / 2 {
                    lx = self.width as i32;
                } else {
                    lx = 0;
                }
                mx = lx;
                my = -(self.height as i32 / 3) - grandom.irand(self.width as i32 / 3);
                radius *= 1.5;
                vage = 0.002;
                gravity = 0.02;
            }
            FOUNTAIN_FX => {
                my = self.height as i32 + 2;
                vage = 0.001;
                radius += 1.0;
                mx = (self.width as i32) / 2;
                gravity = 0.04;
            }
            _ => return,
        }

        radius *= self.height as f32 / 200.0;
        max = ((max as f32) * (self.height as f32 / 200.0)) as i32;

        if time_since_last_big_goom < 1 {
            radius *= 1.5;
            max *= 2;
        }

        for _ in 0..max {
            self.add_a_bomb(mx, my, radius, vage, gravity, grandom);
        }
    }

    /// Faithful port of `flying_stars_fx.c:fs_apply`.
    pub fn update_and_render_authentic(
        &mut self,
        dest: &mut FrameBuffer,
        metrics: &SoundMetrics,
        grandom: &mut GoomRandom,
    ) {
        if metrics.time_since_last_goom < 1 {
            self.fs_sound_event_occured(
                metrics.goom_power,
                metrics.time_since_last_big_goom as i32,
                grandom,
            );
            if grandom.irand(20) == 1 {
                self.fx_mode = grandom.irand(LAST_FX * 3);
            }
        }

        // Update particles
        for i in 0..self.nb_stars {
            self.stars[i].x += self.stars[i].vx;
            self.stars[i].y += self.stars[i].vy;
            self.stars[i].vx += self.stars[i].ax;
            self.stars[i].vy += self.stars[i].ay;
            self.stars[i].age += self.stars[i].vage;

            if self.stars[i].age >= NCOL as f32 {
                continue;
            }

            let col = COLVAL[self.stars[i].age as usize];
            let pixel = Pixel::from_raw(col);

            draw_line(
                dest,
                self.stars[i].x as i32,
                self.stars[i].y as i32,
                (self.stars[i].x - self.stars[i].vx * 6.0) as i32,
                (self.stars[i].y - self.stars[i].vy * 6.0) as i32,
                pixel,
            );
            draw_line(
                dest,
                self.stars[i].x as i32,
                self.stars[i].y as i32,
                (self.stars[i].x - self.stars[i].vx * 2.0) as i32,
                (self.stars[i].y - self.stars[i].vy * 2.0) as i32,
                pixel,
            );
        }

        // Remove dead particles
        let mut i = 0;
        while i < self.nb_stars {
            let s = &self.stars[i];
            if s.x > (self.width as f32 + 64.0)
                || (s.vy >= 0.0 && s.y - 16.0 * s.vy > self.height as f32)
                || s.x < -64.0
                || s.age >= NCOL as f32
            {
                self.stars[i] = self.stars[self.nb_stars - 1];
                self.nb_stars -= 1;
            } else {
                i += 1;
            }
        }
    }

    /// Backward-compatible wrapper for test harnesses.
    pub fn update_and_render(&mut self, dest: &mut FrameBuffer, metrics: &SoundMetrics) {
        let mut grandom = GoomRandom::new(42);
        self.update_and_render_authentic(dest, metrics, &mut grandom);
    }
}
