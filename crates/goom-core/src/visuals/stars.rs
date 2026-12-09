//! Authentic Goom 2k4 Flying Stars / Fireworks FX (`flying_stars_fx.c`).
//! Bit-for-bit PRNG and particle physics parity.
//!
//! # Particle System Overview
//! - Up to [`MAX_STARS`] (512) particles are stored in a flat fixed-size pool
//!   with O(1) swap-remove upon death or screen exit.
//! - On beat events (`metrics.time_since_last_goom < 1`), [`Starfield::fs_sound_event_occured`]
//!   spawns a burst of particles according to the active `fx_mode`:
//!   - [`FIREWORKS_FX`] (0): radial burst outside the central circle of radius `height / 2`.
//!   - [`RAIN_FX`] (1): diagonal shower originating from top-left or top-right offscreen.
//!   - [`FOUNTAIN_FX`] (2): upward fountain erupting from bottom-center `(width / 2, height + 2)`.
//! - Each frame, particles integrate position and velocity via explicit Euler steps
//!   (`x += vx; y += vy; vx += ax; vy += ay; age += vage`) and render as two
//!   overlaid motion-blur streaks (`6 * v` tail and `2 * v` core) colored by
//!   indexing [`COLVAL`] with `age as usize`.

use crate::audio::sound_state::SoundMetrics;
use crate::draw::draw_line;
use crate::types::{FrameBuffer, GoomRandom, Pixel};

/// Number of discrete color/luminance steps in a star's lifetime (`COLVAL` length).
pub const NCOL: usize = 15;
/// Maximum number of simultaneously active star particles in [`Starfield::stars`].
pub const MAX_STARS: usize = 512;

/// Effect mode: radial firework bursts spawned outside the central screen circle.
pub const FIREWORKS_FX: i32 = 0;
/// Effect mode: diagonal rain/meteor shower spawned above the left or right edge.
pub const RAIN_FX: i32 = 1;
/// Effect mode: upward fountain erupting from bottom-center with stronger gravity.
pub const FOUNTAIN_FX: i32 = 2;
/// Sentinel count of defined star effect modes (`0..LAST_FX`).
pub const LAST_FX: i32 = 3;

/// Backward-compatible type alias for [`Star`].
pub type StarParticle = Star;
/// Integer effect mode identifier (`FIREWORKS_FX`, `RAIN_FX`, or `FOUNTAIN_FX`).
pub type StarMode = i32;

/// 15-step packed ARGB/BGRA color ramp indexed by `star.age as usize`, fading
/// from bright cool-white/cyan (`0x1436181a`) down to black (`0x00000000`).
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

/// 256-entry sine lookup table (`sin(2 * pi * i / 256)`) for fast radial
/// velocity computation in [`Starfield::add_a_bomb`].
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

/// 256-entry cosine lookup table (`cos(2 * pi * i / 256)`), preserving the
/// authentic C quirk where `COS256[0] == 0.0` instead of `1.0`.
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

/// Single particle in the [`Starfield`] simulation.
#[derive(Debug, Clone, Copy, Default)]
pub struct Star {
    /// Horizontal screen-space position (pixels).
    pub x: f32,
    /// Vertical screen-space position (pixels, `+Y` downward).
    pub y: f32,
    /// Horizontal velocity (pixels/frame).
    pub vx: f32,
    /// Vertical velocity (pixels/frame).
    pub vy: f32,
    /// Horizontal acceleration (pixels/frame^2).
    pub ax: f32,
    /// Vertical acceleration / gravity (pixels/frame^2).
    pub ay: f32,
    /// Current age in `[0.0, NCOL as f32)`, used to index [`COLVAL`].
    pub age: f32,
    /// Age increment per frame (controls fade-out rate).
    pub vage: f32,
}

/// Particle pool and physics/rendering state for Goom's Flying Stars / Fireworks FX.
pub struct Starfield {
    /// Active spawn pattern (`FIREWORKS_FX`, `RAIN_FX`, `FOUNTAIN_FX`, or silent when `>= LAST_FX`).
    pub fx_mode: i32,
    /// Number of currently live particles in `stars[0..nb_stars]`.
    pub nb_stars: usize,
    /// Runtime cap on active particles (initialized to `512`).
    pub max_stars: usize,
    /// Fixed-capacity particle storage; live entries are packed at the front.
    pub stars: [Star; MAX_STARS],
    /// Minimum per-frame aging rate (`0.01`), clamping slow-fading particles.
    pub min_age: f32,
    /// Base maximum aging rate (`0.20`) used by [`FIREWORKS_FX`] before `goom_power` scaling.
    pub max_age: f32,
    /// Viewport width in pixels, used for spawn placement and culling.
    pub width: usize,
    /// Viewport height in pixels, used for spawn placement, scaling, and culling.
    pub height: usize,
}

impl Starfield {
    /// Create a new empty [`Starfield`] for a viewport of `width x height` pixels.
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

    /// Update the viewport dimensions used for spawn geometry and offscreen culling.
    pub fn resize(&mut self, width: usize, height: usize) {
        self.width = width;
        self.height = height;
    }

    /// Spawn a single star particle at `(mx, my)` with randomized polar velocity.
    ///
    /// Speed `ro` is sampled as `radius * u1 * (1 + u2)` where `u1, u2 in [0, 1)`,
    /// concentrating particles near the core while still producing fast outer sparks.
    /// Angle `theta` indexes [`COS256`]/[`SIN256`], and `vy` receives a `-0.2`
    /// upward bias before gravity `ay = gravity` pulls it down.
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

        // Product of two uniform variates biases speeds toward smaller radii with a long tail.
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

    /// Spawn a burst of particles in response to a Goom beat event.
    ///
    /// Burst count `max` and initial speed `radius` scale with `goom_power` and
    /// `height / 200.0` (normalized to a 200 px reference height), and are further
    /// boosted (`radius * 1.5`, `max * 2`) when `time_since_last_big_goom < 1`.
    fn fs_sound_event_occured(
        &mut self,
        goom_power: f32,
        time_since_last_big_goom: i32,
        grandom: &mut GoomRandom,
    ) {
        let mut max = (((1.0 + goom_power) * (grandom.irand(150) as f32)) as i32) + 100;
        if self.width == 0 || self.height == 0 {
            return;
        }

        let mut radius = (1.0 + goom_power) * ((grandom.irand(150) + 50) as f32) / 300.0;
        let mx: i32;
        let my: i32;
        let vage: f32;
        let gravity: f32;

        match self.fx_mode {
            FIREWORKS_FX => {
                // Rejection-sample a burst center outside the central circle of radius `height / 2`
                // so fireworks frame the center rather than obscuring it (bounded to avoid spinning
                // on degenerate dimensions).
                let h_half = (self.height as i32) / 2;
                let min_dist_sq = h_half * h_half;
                let mut lx: i32 = 0;
                let mut ly: i32 = 0;
                for _ in 0..64 {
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
                // Snap horizontal origin to either left (`0`) or right (`width`) edge above screen.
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
                // Launch upward from just below bottom-center with doubled gravity.
                my = self.height as i32 + 2;
                vage = 0.001;
                radius += 1.0;
                mx = (self.width as i32) / 2;
                gravity = 0.04;
            }
            _ => return,
        }

        // Normalize burst speed and particle count relative to a 200 px reference height.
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
    ///
    /// # Frame Pipeline
    /// 1. **Beat spawning**: if `metrics.time_since_last_goom < 1`, trigger
    ///    [`Self::fs_sound_event_occured`] and with 1-in-20 probability switch
    ///    `fx_mode` via `grandom.irand(LAST_FX * 3)`.
    /// 2. **Euler integration & rendering**: advance position, velocity, and age;
    ///    draw a `6 * v` motion-blur trail and a `2 * v` core segment in `COLVAL[age]`.
    /// 3. **Swap-remove culling**: remove particles that exit horizontally (`±64` px
    ///    margin), fall past the bottom (`y - 16 * vy > height` while `vy >= 0`),
    ///    or exceed `NCOL` in age.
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

        // Update particles and draw two-pass motion-blur streaks.
        for i in 0..self.nb_stars {
            self.stars[i].x += self.stars[i].vx;
            self.stars[i].y += self.stars[i].vy;
            self.stars[i].vx += self.stars[i].ax;
            self.stars[i].vy += self.stars[i].ay;
            self.stars[i].age += self.stars[i].vage;

            if self.stars[i].age >= NCOL as f32 {
                continue;
            }

            let [r, g, b, a] = COLVAL[self.stars[i].age as usize].to_le_bytes();
            let pixel = Pixel::from_rgba(r, g, b, a);

            // Long tail (6 frames back) + short bright core (2 frames back).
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

        // Remove dead or offscreen particles in O(1) via swap-remove.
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

    /// Backward-compatible wrapper for test harnesses (uses a fixed seed `42` per call).
    pub fn update_and_render(&mut self, dest: &mut FrameBuffer, metrics: &SoundMetrics) {
        let mut grandom = GoomRandom::new(42);
        self.update_and_render_authentic(dest, metrics, &mut grandom);
    }
}
