use crate::types::{FrameBuffer, GoomRandom, Pixel};
use std::f32::consts::PI;

const FIX: i32 = 12;
const UNIT: i32 = 1 << FIX;
const MAX_SIMI: usize = 6;

const MAX_DEPTH_2: i32 = 10;
const MAX_DEPTH_3: i32 = 6;
const MAX_DEPTH_4: i32 = 4;
const MAX_DEPTH_5: i32 = 2;

const MOD_MER: i32 = 0;
const MOD_FEU: i32 = 1;
const MOD_MERVER: i32 = 2;

const BLEU: usize = 2;
const VERT: usize = 1;
const ROUGE: usize = 0;
const ALPHA: usize = 3;

#[inline(always)]
fn dbl_to_f_pt(x: f32) -> i32 {
    ((UNIT as f32) * x) as i32
}

#[derive(Debug, Clone, Copy, Default)]
struct Similitude {
    c_x: f32,
    c_y: f32,
    r: f32,
    r2: f32,
    a: f32,
    a2: f32,

    cx: i32,
    cy: i32,
    ct: i32,
    st: i32,
    ct2: i32,
    st2: i32,
    r_fix: i32,
    r2_fix: i32,
}

#[derive(Debug, Clone, Copy, Default)]
struct IFSPoint {
    x: i32,
    y: i32,
}

struct Fractal {
    depth: i32,
    nb_simi: usize,
    count: i32,
    speed: i32,
    width: i32,
    height: i32,
    cur_pt: usize,
    max_pt: usize,
    col: i32,
    buffer1: Vec<IFSPoint>,
    buffer2: Vec<IFSPoint>,
    components: [Similitude; 5 * MAX_SIMI],
    r_mean: f32,
    dr_mean: f32,
    dr2_mean: f32,
    lx: i32,
    ly: i32,
}

/// Authentic port of Goom 2k4's `ifs.c` (Iterated Function System Flame Fractal).
pub struct IfsFractal {
    fractal: Option<Fractal>,
    initialized: bool,
    couleur: u32,
    v: [i32; 4],
    col: [i32; 4],
    mode: i32,
    just_changed: i32,
    cycle: i32,
}

impl IfsFractal {
    pub fn new() -> Self {
        Self {
            fractal: None,
            initialized: false,
            couleur: 0xc0c0c0c0,
            v: [2, 4, 3, 2],
            col: [2, 4, 3, 2],
            mode: MOD_MERVER,
            just_changed: 0,
            cycle: 0,
        }
    }

    #[inline(always)]
    fn lrand(grandom: &mut GoomRandom) -> i64 {
        (grandom.random() & 0x7fffffff) as i64
    }

    #[inline(always)]
    fn nrand(grandom: &mut GoomRandom, n: i32) -> i32 {
        (Self::lrand(grandom) % (n as i64)) as i32
    }

    fn gauss_rand(grandom: &mut GoomRandom, c: f32, a: f32, s: f32) -> f32 {
        let maxrand = 2147483648.0f64 / 127.0f64;
        let mut y = (Self::lrand(grandom) as f64) / maxrand;
        y = a as f64 * (1.0 - (-y * y * s as f64).exp()) / (1.0 - (-s as f64).exp());
        if Self::nrand(grandom, 2) != 0 {
            (c as f64 + y) as f32
        } else {
            (c as f64 - y) as f32
        }
    }

    fn half_gauss_rand(grandom: &mut GoomRandom, c: f32, a: f32, s: f32) -> f32 {
        let maxrand = 2147483648.0f64 / 127.0f64;
        let mut y = (Self::lrand(grandom) as f64) / maxrand;
        y = a as f64 * (1.0 - (-y * y * s as f64).exp()) / (1.0 - (-s as f64).exp());
        (c as f64 + y) as f32
    }

    fn random_simis(
        grandom: &mut GoomRandom,
        r_mean: f32,
        dr_mean: f32,
        dr2_mean: f32,
        components: &mut [Similitude],
    ) {
        for cur in components.iter_mut() {
            cur.c_x = Self::gauss_rand(grandom, 0.0, 0.8, 4.0);
            cur.c_y = Self::gauss_rand(grandom, 0.0, 0.8, 4.0);
            cur.r = Self::gauss_rand(grandom, r_mean, dr_mean, 3.0);
            cur.r2 = Self::half_gauss_rand(grandom, 0.0, dr2_mean, 2.0);
            cur.a = Self::gauss_rand(grandom, 0.0, 360.0, 4.0) * (PI / 180.0);
            cur.a2 = Self::gauss_rand(grandom, 0.0, 360.0, 4.0) * (PI / 180.0);
        }
    }

    pub fn init(&mut self, width: usize, height: usize, grandom: &mut GoomRandom) {
        let nb_simi = (Self::nrand(grandom, 4) + 2) as usize;
        let (depth, r_mean, dr_mean, dr2_mean) = match nb_simi {
            3 => (MAX_DEPTH_3, 0.6f32, 0.4f32, 0.3f32),
            4 => (MAX_DEPTH_4, 0.5f32, 0.4f32, 0.3f32),
            5 => (MAX_DEPTH_5, 0.5f32, 0.4f32, 0.3f32),
            _ => (MAX_DEPTH_2, 0.7f32, 0.3f32, 0.4f32),
        };

        let mut max_pt = nb_simi - 1;
        for _ in 0..=(depth + 2) {
            max_pt *= nb_simi;
        }

        let mut components = [Similitude::default(); 5 * MAX_SIMI];
        Self::random_simis(grandom, r_mean, dr_mean, dr2_mean, &mut components[..5 * MAX_SIMI]);

        self.fractal = Some(Fractal {
            depth,
            nb_simi,
            count: 0,
            speed: 6,
            width: width as i32,
            height: height as i32,
            cur_pt: 0,
            max_pt,
            col: 0,
            buffer1: vec![IFSPoint::default(); max_pt],
            buffer2: vec![IFSPoint::default(); max_pt],
            components,
            r_mean,
            dr_mean,
            dr2_mean,
            lx: (width as i32 - 1) / 2,
            ly: (height as i32 - 1) / 2,
        });
        self.initialized = true;
    }

    #[inline(always)]
    fn transform(simi: &Similitude, mut xo: i32, mut yo: i32) -> (i32, i32) {
        xo -= simi.cx;
        xo = (xo * simi.r_fix) >> FIX;
        yo -= simi.cy;
        yo = (yo * simi.r_fix) >> FIX;

        let mut xx = xo - simi.cx;
        xx = (xx * simi.r2_fix) >> FIX;
        let mut yy = -yo - simi.cy;
        yy = (yy * simi.r2_fix) >> FIX;

        let x = ((xo * simi.ct - yo * simi.st + xx * simi.ct2 - yy * simi.st2) >> FIX) + simi.cx;
        let y = ((xo * simi.st + yo * simi.ct + xx * simi.st2 + yy * simi.ct2) >> FIX) + simi.cy;
        (x, y)
    }

    fn trace_recursive(
        f: &mut Fractal,
        xo: i32,
        yo: i32,
    ) {
        let nb_simi = f.nb_simi;
        for i in 0..nb_simi {
            let (x, y) = Self::transform(&f.components[i], xo, yo);

            if f.cur_pt < f.buffer2.len() {
                let px = f.lx + ((x * f.lx) >> (FIX + 1));
                let py = f.ly - ((y * f.ly) >> (FIX + 1));
                f.buffer2[f.cur_pt] = IFSPoint { x: px, y: py };
                f.cur_pt += 1;
            }

            if f.depth > 0 && (((x - xo) >> 4) != 0) && (((y - yo) >> 4) != 0) {
                f.depth -= 1;
                Self::trace_recursive(f, x, y);
                f.depth += 1;
            }
        }
    }

    fn draw_fractal(f: &mut Fractal) {
        let nb_simi = f.nb_simi;
        for i in 0..nb_simi {
            let cur = &mut f.components[i];
            cur.cx = dbl_to_f_pt(cur.c_x);
            cur.cy = dbl_to_f_pt(cur.c_y);
            cur.ct = dbl_to_f_pt(cur.a.cos());
            cur.st = dbl_to_f_pt(cur.a.sin());
            cur.ct2 = dbl_to_f_pt(cur.a2.cos());
            cur.st2 = dbl_to_f_pt(cur.a2.sin());
            cur.r_fix = dbl_to_f_pt(cur.r);
            cur.r2_fix = dbl_to_f_pt(cur.r2);
        }

        f.cur_pt = 0;
        for i in 0..nb_simi {
            let xo = f.components[i].cx;
            let yo = f.components[i].cy;
            for j in 0..nb_simi {
                if i == j {
                    continue;
                }
                let (x, y) = Self::transform(&f.components[j], xo, yo);
                Self::trace_recursive(f, x, y);
            }
        }

        std::mem::swap(&mut f.buffer1, &mut f.buffer2);
    }

    fn draw_ifs(&mut self, grandom: &mut GoomRandom) -> usize {
        let f = match self.fractal.as_mut() {
            Some(f) => f,
            None => return 0,
        };

        let u = (f.count as f32) * (f.speed as f32) / 1000.0;
        let uu = u * u;
        let v = 1.0 - u;
        let vv = v * v;
        let u0 = vv * v;
        let u1 = 3.0 * vv * u;
        let u2 = 3.0 * v * uu;
        let u3 = u * uu;

        let nb_simi = f.nb_simi;
        for i in 0..nb_simi {
            let s1 = f.components[nb_simi + i];
            let s2 = f.components[2 * nb_simi + i];
            let s3 = f.components[3 * nb_simi + i];
            let s4 = f.components[4 * nb_simi + i];

            let s = &mut f.components[i];
            s.c_x = u0 * s1.c_x + u1 * s2.c_x + u2 * s3.c_x + u3 * s4.c_x;
            s.c_y = u0 * s1.c_y + u1 * s2.c_y + u2 * s3.c_y + u3 * s4.c_y;
            s.r = u0 * s1.r + u1 * s2.r + u2 * s3.r + u3 * s4.r;
            s.r2 = u0 * s1.r2 + u1 * s2.r2 + u2 * s3.r2 + u3 * s4.r2;
            s.a = u0 * s1.a + u1 * s2.a + u2 * s3.a + u3 * s4.a;
            s.a2 = u0 * s1.a2 + u1 * s2.a2 + u2 * s3.a2 + u3 * s4.a2;
        }

        Self::draw_fractal(f);

        if f.count >= 1000 / f.speed {
            for i in 0..nb_simi {
                let s3 = f.components[3 * nb_simi + i];
                let s4 = f.components[4 * nb_simi + i];
                let s2 = &mut f.components[2 * nb_simi + i];
                s2.c_x = 2.0 * s4.c_x - s3.c_x;
                s2.c_y = 2.0 * s4.c_y - s3.c_y;
                s2.r = 2.0 * s4.r - s3.r;
                s2.r2 = 2.0 * s4.r2 - s3.r2;
                s2.a = 2.0 * s4.a - s3.a;
                s2.a2 = 2.0 * s4.a2 - s3.a2;

                f.components[nb_simi + i] = s4;
            }

            let r_mean = f.r_mean;
            let dr_mean = f.dr_mean;
            let dr2_mean = f.dr2_mean;
            Self::random_simis(
                grandom,
                r_mean,
                dr_mean,
                dr2_mean,
                &mut f.components[3 * nb_simi..4 * nb_simi],
            );
            Self::random_simis(
                grandom,
                r_mean,
                dr_mean,
                dr2_mean,
                &mut f.components[4 * nb_simi..5 * nb_simi],
            );

            f.count = 0;
        } else {
            f.count += 1;
        }

        f.col += 1;
        f.cur_pt
    }

    pub fn apply(
        &mut self,
        dest: &mut FrameBuffer,
        back: &FrameBuffer,
        increment: i32,
        grandom: &mut GoomRandom,
    ) {
        let w = dest.width();
        let h = dest.height();

        if !self.initialized {
            self.init(w, h, grandom);
        }

        let mut couleursl = self.couleur;

        self.cycle += 1;
        if self.cycle >= 80 {
            self.cycle = 0;
        }

        let cycle10 = if self.cycle < 40 {
            self.cycle / 10
        } else {
            7 - self.cycle / 10
        };

        let mut bytes = couleursl.to_ne_bytes();
        for b in bytes.iter_mut() {
            *b >>= cycle10;
        }
        couleursl = u32::from_ne_bytes(bytes);

        let nbpt = self.draw_ifs(grandom);

        let f = match self.fractal.as_ref() {
            Some(f) => f,
            None => return,
        };

        if nbpt > 1 && increment > 0 {
            let cra = couleursl.to_ne_bytes();
            let dest_slice = dest.as_mut_slice();
            let back_slice = back.as_slice();

            let end = nbpt - 1;
            let mut i = 0usize;
            while i < end {
                let pt = f.buffer2[i];
                let x = (pt.x & 0x7fffffff) as usize;
                let y = (pt.y & 0x7fffffff) as usize;

                if x < w && y < h {
                    let pos = x + y * w;
                    let bra = back_slice[pos].to_bytes();
                    let tra0 = (cra[0] as u32 + bra[0] as u32).min(255) as u8;
                    let tra1 = (cra[1] as u32 + bra[1] as u32).min(255) as u8;
                    let tra2 = (cra[2] as u32 + bra[2] as u32).min(255) as u8;
                    let tra3 = (cra[3] as u32 + bra[3] as u32).min(255) as u8;
                    dest_slice[pos] = Pixel::from_rgba(tra0, tra1, tra2, tra3);
                }
                i += increment as usize;
            }
        }

        self.just_changed -= 1;

        self.col[ALPHA] = ((self.couleur >> (ALPHA * 8)) & 0xff) as i32;
        self.col[BLEU] = ((self.couleur >> (BLEU * 8)) & 0xff) as i32;
        self.col[VERT] = ((self.couleur >> (VERT * 8)) & 0xff) as i32;
        self.col[ROUGE] = ((self.couleur >> (ROUGE * 8)) & 0xff) as i32;

        if self.mode == MOD_MER {
            self.col[BLEU] += self.v[BLEU];
            if self.col[BLEU] > 255 {
                self.col[BLEU] = 255;
                self.v[BLEU] = -((grandom.random() % 4) as i32) - 1;
            }
            if self.col[BLEU] < 32 {
                self.col[BLEU] = 32;
                self.v[BLEU] = ((grandom.random() % 4) as i32) + 1;
            }

            self.col[VERT] += self.v[VERT];
            if self.col[VERT] > 200 {
                self.col[VERT] = 200;
                self.v[VERT] = -((grandom.random() % 3) as i32) - 2;
            }
            if self.col[VERT] > self.col[BLEU] {
                self.col[VERT] = self.col[BLEU];
                self.v[VERT] = self.v[BLEU];
            }
            if self.col[VERT] < 32 {
                self.col[VERT] = 32;
                self.v[VERT] = ((grandom.random() % 3) as i32) + 2;
            }

            self.col[ROUGE] += self.v[ROUGE];
            if self.col[ROUGE] > 64 {
                self.col[ROUGE] = 64;
                self.v[ROUGE] = -((grandom.random() % 4) as i32) - 1;
            }
            if self.col[ROUGE] < 0 {
                self.col[ROUGE] = 0;
                self.v[ROUGE] = ((grandom.random() % 4) as i32) + 1;
            }

            self.col[ALPHA] += self.v[ALPHA];
            if self.col[ALPHA] > 0 {
                self.col[ALPHA] = 0;
                self.v[ALPHA] = -((grandom.random() % 4) as i32) - 1;
            }
            if self.col[ALPHA] < 0 {
                self.col[ALPHA] = 0;
                self.v[ALPHA] = ((grandom.random() % 4) as i32) + 1;
            }

            if self.col[VERT] > 32
                && self.col[ROUGE] < self.col[VERT] + 40
                && self.col[VERT] < self.col[ROUGE] + 20
                && self.col[BLEU] < 64
                && (grandom.random() % 20 == 0)
                && self.just_changed < 0
            {
                self.mode = if grandom.random() % 3 != 0 {
                    MOD_FEU
                } else {
                    MOD_MERVER
                };
                self.just_changed = 250;
            }
        } else if self.mode == MOD_MERVER {
            self.col[BLEU] += self.v[BLEU];
            if self.col[BLEU] > 128 {
                self.col[BLEU] = 128;
                self.v[BLEU] = -((grandom.random() % 4) as i32) - 1;
            }
            if self.col[BLEU] < 16 {
                self.col[BLEU] = 16;
                self.v[BLEU] = ((grandom.random() % 4) as i32) + 1;
            }

            self.col[VERT] += self.v[VERT];
            if self.col[VERT] > 200 {
                self.col[VERT] = 200;
                self.v[VERT] = -((grandom.random() % 3) as i32) - 2;
            }
            if self.col[VERT] > self.col[ALPHA] {
                self.col[VERT] = self.col[ALPHA];
                self.v[VERT] = self.v[ALPHA];
            }
            if self.col[VERT] < 32 {
                self.col[VERT] = 32;
                self.v[VERT] = ((grandom.random() % 3) as i32) + 2;
            }

            self.col[ROUGE] += self.v[ROUGE];
            if self.col[ROUGE] > 128 {
                self.col[ROUGE] = 128;
                self.v[ROUGE] = -((grandom.random() % 4) as i32) - 1;
            }
            if self.col[ROUGE] < 0 {
                self.col[ROUGE] = 0;
                self.v[ROUGE] = ((grandom.random() % 4) as i32) + 1;
            }

            self.col[ALPHA] += self.v[ALPHA];
            if self.col[ALPHA] > 255 {
                self.col[ALPHA] = 255;
                self.v[ALPHA] = -((grandom.random() % 4) as i32) - 1;
            }
            if self.col[ALPHA] < 0 {
                self.col[ALPHA] = 0;
                self.v[ALPHA] = ((grandom.random() % 4) as i32) + 1;
            }

            if self.col[VERT] > 32
                && self.col[ROUGE] < self.col[VERT] + 40
                && self.col[VERT] < self.col[ROUGE] + 20
                && self.col[BLEU] < 64
                && (grandom.random() % 20 == 0)
                && self.just_changed < 0
            {
                self.mode = if grandom.random() % 3 != 0 {
                    MOD_FEU
                } else {
                    MOD_MER
                };
                self.just_changed = 250;
            }
        } else if self.mode == MOD_FEU {
            self.col[BLEU] += self.v[BLEU];
            if self.col[BLEU] > 64 {
                self.col[BLEU] = 64;
                self.v[BLEU] = -((grandom.random() % 4) as i32) - 1;
            }
            if self.col[BLEU] < 0 {
                self.col[BLEU] = 0;
                self.v[BLEU] = ((grandom.random() % 4) as i32) + 1;
            }

            self.col[VERT] += self.v[VERT];
            if self.col[VERT] > 200 {
                self.col[VERT] = 200;
                self.v[VERT] = -((grandom.random() % 3) as i32) - 2;
            }
            if self.col[VERT] > self.col[ROUGE] + 20 {
                self.col[VERT] = self.col[ROUGE] + 20;
                self.v[VERT] = -((grandom.random() % 3) as i32) - 2;
                self.v[ROUGE] = ((grandom.random() % 4) as i32) + 1;
                self.v[BLEU] = ((grandom.random() % 4) as i32) + 1;
            }
            if self.col[VERT] < 0 {
                self.col[VERT] = 0;
                self.v[VERT] = ((grandom.random() % 3) as i32) + 2;
            }

            self.col[ROUGE] += self.v[ROUGE];
            if self.col[ROUGE] > 255 {
                self.col[ROUGE] = 255;
                self.v[ROUGE] = -((grandom.random() % 4) as i32) - 1;
            }
            if self.col[ROUGE] > self.col[VERT] + 40 {
                self.col[ROUGE] = self.col[VERT] + 40;
                self.v[ROUGE] = -((grandom.random() % 4) as i32) - 1;
            }
            if self.col[ROUGE] < 0 {
                self.col[ROUGE] = 0;
                self.v[ROUGE] = ((grandom.random() % 4) as i32) + 1;
            }

            self.col[ALPHA] += self.v[ALPHA];
            if self.col[ALPHA] > 0 {
                self.col[ALPHA] = 0;
                self.v[ALPHA] = -((grandom.random() % 4) as i32) - 1;
            }
            if self.col[ALPHA] < 0 {
                self.col[ALPHA] = 0;
                self.v[ALPHA] = ((grandom.random() % 4) as i32) + 1;
            }

            if self.col[ROUGE] < 64
                && self.col[VERT] > 32
                && self.col[VERT] < self.col[BLEU]
                && self.col[BLEU] > 32
                && (grandom.random() % 20 == 0)
                && self.just_changed < 0
            {
                self.mode = if grandom.random() % 2 != 0 {
                    MOD_MER
                } else {
                    MOD_MERVER
                };
                self.just_changed = 250;
            }
        }

        self.couleur = ((self.col[ALPHA] as u32) << (ALPHA * 8))
            | ((self.col[BLEU] as u32) << (BLEU * 8))
            | ((self.col[VERT] as u32) << (VERT * 8))
            | ((self.col[ROUGE] as u32) << (ROUGE * 8));
    }
}
