//! Low-level 2D additive-blended rasterization primitives for [`FrameBuffer`].
//!
//! All primitives in this module use saturating additive blending ([`Pixel::blend_add`])
//! so overlapping lines, particles, and glow discs accumulate luminosity smoothly without
//! integer wrap-around.

use crate::types::{FrameBuffer, Pixel};

/// Draws a single point at `(x, y)` with saturating additive blending.
///
/// Silently ignores out-of-bounds coordinates (`x < 0`, `y < 0`, `x >= width`, `y >= height`).
#[inline(always)]
pub fn draw_point(fb: &mut FrameBuffer, x: i32, y: i32, color: Pixel) {
    if x >= 0 && (x as usize) < fb.width() && y >= 0 && (y as usize) < fb.height() {
        let ux = x as usize;
        let uy = y as usize;
        // SAFETY: `ux < fb.width()` and `uy < fb.height()` were just verified above.
        let existing = unsafe { fb.get_unchecked(ux, uy) };
        let blended = existing.blend_add(color);
        unsafe { fb.set_unchecked(ux, uy, blended) };
    }
}

/// Draws a line faithfully matching Goom 2k4 C `draw_line` from `drawmethods.c`
/// with exact fixed-point (16:16) DDA and saturating additive blend.
///
/// # Algorithm
/// 1. **Bounds guard**: Rejects the entire segment if either endpoint lies outside
///    `[0, width) x [0, height)` (no viewport clipping, matching C `drawmethods.c`).
/// 2. **Left-to-right normalization**: Swaps `(x1, y1)` and `(x2, y2)` if `x1 > x2` so `dx >= 0`.
/// 3. **Axis-aligned fast paths**: Handles vertical (`dx == 0`) and horizontal (`dy == 0`) lines
///    by stepping directly along the row-major pixel slice.
/// 4. **16.16 Fixed-Point DDA**: Splits into 4 octants (`y2 > y1` vs `y2 <= y1`, steep vs shallow)
///    and steps along the major axis while accumulating the minor-axis coordinate in `16.16`
///    fixed-point (`step = (minor << 16) / major`, integer coordinate `coord >> 16`).
pub fn draw_line(fb: &mut FrameBuffer, mut x1: i32, mut y1: i32, mut x2: i32, mut y2: i32, color: Pixel) {
    let screenx = fb.width() as i32;
    let screeny = fb.height() as i32;

    if y1 < 0 || y2 < 0 || x1 < 0 || x2 < 0 || y1 >= screeny || y2 >= screeny || x1 >= screenx || x2 >= screenx {
        return;
    }

    let mut dx = x2 - x1;
    let mut dy = y2 - y1;
    // Normalize so x1 <= x2 (dx >= 0), reducing 8 octants to 4.
    if x1 > x2 {
        std::mem::swap(&mut x1, &mut x2);
        std::mem::swap(&mut y1, &mut y2);
        dx = x2 - x1;
        dy = y2 - y1;
    }

    let pixels = fb.as_mut_slice();

    // Vertical line (dx == 0): stride by `screenx` per row.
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

    // Horizontal line (dy == 0): stride by 1 per column.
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
        // Steep downward (+y): step y by 1, advance x in 16.16 fixed-point.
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
            // Shallow downward (+y): step x by 1, advance y in 16.16 fixed-point.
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
        // Steep upward (-y): step y by -1, advance x in 16.16 fixed-point.
        if -dy > dx {
            let step_dx = (dx << 16) / -dy;
            // Matches C `drawmethods.c` `(x1 + 1) << 16` initialization; clamp `xx` to prevent OOB at right edge.
            let mut x = (x1 + 1) << 16;
            let mut y = y1;
            while y >= y2 {
                let xx = (x >> 16).min(screenx - 1);
                let idx = (screenx * y + xx) as usize;
                pixels[idx] = pixels[idx].blend_add(color);
                x += step_dx;
                y -= 1;
            }
        } else {
            // Shallow upward (-y): step x by 1, advance y in 16.16 fixed-point (negative step_dy).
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

/// Draws a filled glow disc centered at `(cx, cy)` with radius `radius` and additive blending.
///
/// Pixels within the circle `dx^2 + dy^2 <= radius^2` are shaded with a quadratic radial
/// falloff `1.0 - (dist_sq / r_sq)` applied to the RGB channels via [`Pixel::scale_rgb`],
/// producing a bright center that tapers smoothly to black at the perimeter.
/// If `radius <= 0`, falls back to [`draw_point`].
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
        // Exact horizontal span of the circle at scanline `y`: |dx| <= sqrt(r^2 - dy^2).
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

