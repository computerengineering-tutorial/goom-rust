use crate::types::{FrameBuffer, Pixel};

/// Draws a single point with additive blending.
#[inline(always)]
pub fn draw_point(fb: &mut FrameBuffer, x: i32, y: i32, color: Pixel) {
    if x >= 0 && (x as usize) < fb.width() && y >= 0 && (y as usize) < fb.height() {
        let ux = x as usize;
        let uy = y as usize;
        let existing = unsafe { fb.get_unchecked(ux, uy) };
        let blended = existing.blend_add(color);
        unsafe { fb.set_unchecked(ux, uy, blended) };
    }
}

/// Draws a line faithfully matching Goom 2k4 C `draw_line` from `drawmethods.c`
/// with exact fixed-point (16:16) DDA and saturating additive blend.
pub fn draw_line(fb: &mut FrameBuffer, mut x1: i32, mut y1: i32, mut x2: i32, mut y2: i32, color: Pixel) {
    let screenx = fb.width() as i32;
    let screeny = fb.height() as i32;

    if y1 < 0 || y2 < 0 || x1 < 0 || x2 < 0 || y1 >= screeny || y2 >= screeny || x1 >= screenx || x2 >= screenx {
        return;
    }

    let mut dx = x2 - x1;
    let mut dy = y2 - y1;
    if x1 > x2 {
        std::mem::swap(&mut x1, &mut x2);
        std::mem::swap(&mut y1, &mut y2);
        dx = x2 - x1;
        dy = y2 - y1;
    }

    let pixels = fb.as_mut_slice();

    // Vertical line
    if dx == 0 {
        if y1 < y2 {
            let mut idx = (screenx * y1 + x1) as usize;
            for _ in y1..=y2 {
                pixels[idx] = pixels[idx].blend_add(color);
                idx += screenx as usize;
            }
        } else {
            let mut idx = (screenx * y2 + x1) as usize;
            for _ in y2..=y1 {
                pixels[idx] = pixels[idx].blend_add(color);
                idx += screenx as usize;
            }
        }
        return;
    }

    // Horizontal line
    if dy == 0 {
        if x1 < x2 {
            let mut idx = (screenx * y1 + x1) as usize;
            for _ in x1..=x2 {
                pixels[idx] = pixels[idx].blend_add(color);
                idx += 1;
            }
        } else {
            let mut idx = (screenx * y1 + x2) as usize;
            for _ in x2..=x1 {
                pixels[idx] = pixels[idx].blend_add(color);
                idx += 1;
            }
        }
        return;
    }

    if y2 > y1 {
        // Steep
        if dy > dx {
            let step_dx = (dx << 16) / dy;
            let mut x = x1 << 16;
            for y in y1..=y2 {
                let xx = x >> 16;
                let idx = (screenx * y + xx) as usize;
                pixels[idx] = pixels[idx].blend_add(color);
                x += step_dx;
            }
        } else {
            // Shallow
            let step_dy = (dy << 16) / dx;
            let mut y = y1 << 16;
            for x in x1..=x2 {
                let yy = y >> 16;
                let idx = (screenx * yy + x) as usize;
                pixels[idx] = pixels[idx].blend_add(color);
                y += step_dy;
            }
        }
    } else {
        // Steep
        if -dy > dx {
            let step_dx = (dx << 16) / -dy;
            let mut x = (x1 + 1) << 16;
            let mut y = y1;
            while y >= y2 {
                let xx = x >> 16;
                let idx = (screenx * y + xx) as usize;
                pixels[idx] = pixels[idx].blend_add(color);
                x += step_dx;
                y -= 1;
            }
        } else {
            // Shallow
            let step_dy = (dy << 16) / dx;
            let mut y = y1 << 16;
            for x in x1..=x2 {
                let yy = y >> 16;
                let idx = (screenx * yy + x) as usize;
                pixels[idx] = pixels[idx].blend_add(color);
                y += step_dy;
            }
        }
    }
}

/// Draws a filled disc with additive blending.
pub fn draw_disc(fb: &mut FrameBuffer, cx: i32, cy: i32, radius: i32, color: Pixel) {
    if radius <= 0 {
        draw_point(fb, cx, cy, color);
        return;
    }

    let r_sq = radius * radius;
    let min_y = (cy - radius).max(0);
    let max_y = (cy + radius).min(fb.height() as i32 - 1);

    for y in min_y..=max_y {
        let dy = y - cy;
        let dx_max = ((r_sq - dy * dy) as f32).sqrt() as i32;
        let min_x = (cx - dx_max).max(0);
        let max_x = (cx + dx_max).min(fb.width() as i32 - 1);

        for x in min_x..=max_x {
            // Radial falloff: Center is bright, edges taper smoothly
            let dist_sq = (x - cx) * (x - cx) + dy * dy;
            let factor = 1.0 - (dist_sq as f32 / r_sq as f32).clamp(0.0, 1.0);
            let falloff_color = color.scale_rgb(factor);
            draw_point(fb, x, y, falloff_color);
        }
    }
}

