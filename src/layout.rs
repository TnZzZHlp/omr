use crate::geometry::{Homography, Point};
use crate::gray::Gray;
use crate::template::{BlockKind, Cell, Page};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub(crate) fn cell_contrast<'a>(
    cells: impl IntoIterator<Item = &'a Cell>,
    scan: &Gray,
    transform: &Homography,
) -> f64 {
    let mut score = 0.0;
    let mut count = 0;
    let sw = scan.width() as f64;
    let sh = scan.height() as f64;
    let m = transform.coefficients();
    let is_affine = transform.is_affine();
    let inv_w = if is_affine {
        let w = if m[8].abs() < 1e-12 { 1e-12 } else { m[8] };
        1.0 / w
    } else {
        1.0
    };
    let (a, b, c, d, e, f) = (
        m[0] * inv_w,
        m[1] * inv_w,
        m[2] * inv_w,
        m[3] * inv_w,
        m[4] * inv_w,
        m[5] * inv_w,
    );

    for cell in cells {
        let rect = cell.rect;
        let rw = rect.width();
        let rh = rect.height();
        if rw <= 0.0 || rh <= 0.0 {
            continue;
        }
        let step_x = rw / 12.0;
        let step_y = rh / 8.0;
        let x_start = rect.x0 + 0.5 * step_x;
        let y_start = rect.y0 + 0.5 * step_y;
        let y_top = rect.y0 - 0.35 * rh;
        let y_bot = rect.y0 + 1.35 * rh;

        // Check once whether all 4 corners of the cell+gap region lie strictly
        // inside the safe bilinear interior [1..sw-2, 1..sh-2].
        let c0 = transform.apply(Point::new(rect.x0, y_top));
        let c1 = transform.apply(Point::new(rect.x1, y_top));
        let c2 = transform.apply(Point::new(rect.x0, y_bot));
        let c3 = transform.apply(Point::new(rect.x1, y_bot));
        let safe_max_x = sw - 1.6;
        let safe_max_y = sh - 1.6;
        let all_safe = c0.x >= 0.6
            && c0.y >= 0.6
            && c0.x <= safe_max_x
            && c0.y <= safe_max_y
            && c1.x >= 0.6
            && c1.y >= 0.6
            && c1.x <= safe_max_x
            && c1.y <= safe_max_y
            && c2.x >= 0.6
            && c2.y >= 0.6
            && c2.x <= safe_max_x
            && c2.y <= safe_max_y
            && c3.x >= 0.6
            && c3.y >= 0.6
            && c3.x <= safe_max_x
            && c3.y <= safe_max_y;

        let mut in_px_sum = 0.0f64;
        let mut gap_px_sum = 0.0f64;
        let mut visible = true;

        if all_safe && is_affine {
            let dpx_x = (a * step_x) as f32;
            let dpy_x = (d * step_x) as f32;
            let dpx_y = (b * step_y) as f32;
            let dpy_y = (e * step_y) as f32;

            let mut gx_t = (a * x_start + b * y_top + c) as f32;
            let mut gy_t = (d * x_start + e * y_top + f) as f32;
            let mut gx_b = (a * x_start + b * y_bot + c) as f32;
            let mut gy_b = (d * x_start + e * y_bot + f) as f32;
            let mut gap_f32 = 0.0f32;
            for _ in 0..12 {
                gap_f32 += scan.sample_in_bounds_f32_xy(gx_t, gy_t)
                    + scan.sample_in_bounds_f32_xy(gx_b, gy_b);
                gx_t += dpx_x;
                gy_t += dpy_x;
                gx_b += dpx_x;
                gy_b += dpy_x;
            }
            gap_px_sum = f64::from(gap_f32);

            let mut row_x = (a * x_start + b * y_start + c) as f32;
            let mut row_y = (d * x_start + e * y_start + f) as f32;
            let mut in_f32 = 0.0f32;
            for _ in 0..8 {
                let mut px = row_x;
                let mut py = row_y;
                for _ in 0..12 {
                    in_f32 += scan.sample_in_bounds_f32_xy(px, py);
                    px += dpx_x;
                    py += dpy_x;
                }
                row_x += dpx_y;
                row_y += dpy_y;
            }
            in_px_sum = f64::from(in_f32);
        } else if all_safe {
            // Linear row-endpoint interpolation: a cell is ~30 px wide, so a
            // projective warp with |g * rw| < 1e-2 is linear to < 0.001 px,
            // removing all 120 divisions per cell.
            let x_end = x_start + 11.0 * step_x;
            let inv11 = 1.0f32 / 11.0;
            let p_t0 = transform.apply(Point::new(x_start, y_top));
            let p_t1 = transform.apply(Point::new(x_end, y_top));
            let p_b0 = transform.apply(Point::new(x_start, y_bot));
            let p_b1 = transform.apply(Point::new(x_end, y_bot));
            let (mut gx_t, mut gy_t) = (p_t0.x as f32, p_t0.y as f32);
            let (dtx, dty) = (((p_t1.x - p_t0.x) as f32) * inv11, ((p_t1.y - p_t0.y) as f32) * inv11);
            let (mut gx_b, mut gy_b) = (p_b0.x as f32, p_b0.y as f32);
            let (dbx, dby) = (((p_b1.x - p_b0.x) as f32) * inv11, ((p_b1.y - p_b0.y) as f32) * inv11);
            let mut gap_f32 = 0.0f32;
            for _ in 0..12 {
                gap_f32 += scan.sample_in_bounds_f32_xy(gx_t, gy_t)
                    + scan.sample_in_bounds_f32_xy(gx_b, gy_b);
                gx_t += dtx;
                gy_t += dty;
                gx_b += dbx;
                gy_b += dby;
            }
            gap_px_sum = f64::from(gap_f32);

            let y_end = y_start + 7.0 * step_y;
            let inv7 = 1.0f32 / 7.0;
            let tl = transform.apply(Point::new(x_start, y_start));
            let tr = transform.apply(Point::new(x_end, y_start));
            let bl = transform.apply(Point::new(x_start, y_end));
            let br = transform.apply(Point::new(x_end, y_end));
            let (mut lx, mut ly) = (tl.x as f32, tl.y as f32);
            let (dlx, dly) = (((bl.x - tl.x) as f32) * inv7, ((bl.y - tl.y) as f32) * inv7);
            let (mut rx, mut ry) = (tr.x as f32, tr.y as f32);
            let (drx, dry) = (((br.x - tr.x) as f32) * inv7, ((br.y - tr.y) as f32) * inv7);
            let mut in_f32 = 0.0f32;
            for _ in 0..8 {
                let dpx = (rx - lx) * inv11;
                let dpy = (ry - ly) * inv11;
                let mut px = lx;
                let mut py = ly;
                for _ in 0..12 {
                    in_f32 += scan.sample_in_bounds_f32_xy(px, py);
                    px += dpx;
                    py += dpy;
                }
                lx += dlx;
                ly += dly;
                rx += drx;
                ry += dry;
            }
            in_px_sum = f64::from(in_f32);
        } else if is_affine {
            let dpx_x = a * step_x;
            let dpy_x = d * step_x;
            let dpx_y = b * step_y;
            let dpy_y = e * step_y;

            let mut gx_t = a * x_start + b * y_top + c;
            let mut gy_t = d * x_start + e * y_top + f;
            let mut gx_b = a * x_start + b * y_bot + c;
            let mut gy_b = d * x_start + e * y_bot + f;
            for _ in 0..12 {
                gap_px_sum += scan.sample(Point::new(gx_t, gy_t))
                    + scan.sample(Point::new(gx_b, gy_b));
                gx_t += dpx_x;
                gy_t += dpy_x;
                gx_b += dpx_x;
                gy_b += dpy_x;
            }

            let mut row_x = a * x_start + b * y_start + c;
            let mut row_y = d * x_start + e * y_start + f;
            for _ in 0..8 {
                let mut px = row_x;
                let mut py = row_y;
                for _ in 0..12 {
                    if px < 0.0 || py < 0.0 || px >= sw || py >= sh {
                        visible = false;
                    }
                    in_px_sum += scan.sample(Point::new(px, py));
                    px += dpx_x;
                    py += dpy_x;
                }
                row_x += dpx_y;
                row_y += dpy_y;
            }
        } else {
            let (g, h, i) = (m[6], m[7], m[8]);
            let (dnx_x, dny_x, dnw_x) = (m[0] * step_x, m[3] * step_x, g * step_x);
            let mut nx_t = m[0] * x_start + m[1] * y_top + m[2];
            let mut ny_t = m[3] * x_start + m[4] * y_top + m[5];
            let mut nw_t = g * x_start + h * y_top + i;
            let mut nx_b = m[0] * x_start + m[1] * y_bot + m[2];
            let mut ny_b = m[3] * x_start + m[4] * y_bot + m[5];
            let mut nw_b = g * x_start + h * y_bot + i;
            for _ in 0..12 {
                let wt = if nw_t.abs() < 1e-12 { 1e-12 } else { nw_t };
                let wb = if nw_b.abs() < 1e-12 { 1e-12 } else { nw_b };
                gap_px_sum += scan.sample(Point::new(nx_t / wt, ny_t / wt))
                    + scan.sample(Point::new(nx_b / wb, ny_b / wb));
                nx_t += dnx_x;
                ny_t += dny_x;
                nw_t += dnw_x;
                nx_b += dnx_x;
                ny_b += dny_x;
                nw_b += dnw_x;
            }

            let (dnx_y, dny_y, dnw_y) = (m[1] * step_y, m[4] * step_y, h * step_y);
            let mut row_nx = m[0] * x_start + m[1] * y_start + m[2];
            let mut row_ny = m[3] * x_start + m[4] * y_start + m[5];
            let mut row_nw = g * x_start + h * y_start + i;
            for _ in 0..8 {
                let mut nx = row_nx;
                let mut ny = row_ny;
                let mut nw = row_nw;
                for _ in 0..12 {
                    let w = if nw.abs() < 1e-12 { 1e-12 } else { nw };
                    let px = nx / w;
                    let py = ny / w;
                    if px < 0.0 || py < 0.0 || px >= sw || py >= sh {
                        visible = false;
                    }
                    in_px_sum += scan.sample(Point::new(px, py));
                    nx += dnx_x;
                    ny += dny_x;
                    nw += dnw_x;
                }
                row_nx += dnx_y;
                row_ny += dny_y;
                row_nw += dnw_y;
            }
        }

        if visible {
            // inside = 96*255 - in_px_sum, outside = 96*255 - 4*gap_px_sum
            score += (4.0 * gap_px_sum - in_px_sum) / 96.0;
        }
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        score / count as f64
    }
}

/// Fast sparse orientation probe (~15 µs): samples a subset of cells on a 4x6 grid
/// to quickly confirm an unambiguously upright page without touching every cell.
pub(crate) fn fast_layout_probe(page: &Page, scan: &Gray, transform: &Homography) -> f64 {
    let sw = scan.width() as f64;
    let sh = scan.height() as f64;
    let mut score = 0.0;
    let mut count = 0usize;
    let total_cells: usize = page.blocks.iter().map(|b| b.cells.len()).sum();
    let stride = (total_cells / 24).max(1);
    for cell in page
        .blocks
        .iter()
        .flat_map(|b| &b.cells)
        .step_by(stride)
        .take(24)
    {
        let rect = cell.rect;
        let rw = rect.width();
        let rh = rect.height();
        if rw <= 0.0 || rh <= 0.0 {
            continue;
        }
        let mut in_px = 0.0;
        let mut gap_px = 0.0;
        let mut visible = true;
        let y_top = rect.y0 - 0.35 * rh;
        let y_bot = rect.y0 + 1.35 * rh;
        for x in 0..6 {
            let tx = rect.x0 + (x as f64 + 0.5) * (rw / 6.0);
            gap_px += scan.sample(transform.apply(Point::new(tx, y_top)))
                + scan.sample(transform.apply(Point::new(tx, y_bot)));
        }
        for y in 0..4 {
            let ty = rect.y0 + (y as f64 + 0.5) * (rh / 4.0);
            for x in 0..6 {
                let tx = rect.x0 + (x as f64 + 0.5) * (rw / 6.0);
                let p = transform.apply(Point::new(tx, ty));
                if p.x < 0.0 || p.y < 0.0 || p.x >= sw || p.y >= sh {
                    visible = false;
                }
                in_px += scan.sample(p);
            }
        }
        if visible {
            score += (2.0 * gap_px - in_px) / 24.0;
        }
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        score / count as f64
    }
}

pub(crate) fn response_transform(page: &Page, scan: &Gray, corners: &Homography) -> Homography {
    const MAX_SHIFT: i32 = 12;
    const MIN_CONTRAST_GAIN: f64 = 16.0;
    const MAX_DISAGREEMENT: i32 = 3;

    let cells_of = |kind| {
        page.blocks
            .iter()
            .filter(move |block| block.kind == kind)
            .flat_map(|block| &block.cells)
    };
    let digits: Vec<_> = cells_of(BlockKind::CandidateNumber).collect();
    let choices: Vec<_> = cells_of(BlockKind::Question).collect();
    if digits.len() < 10 || choices.len() < 8 {
        return *corners;
    }

    let best_shift = |cells: &[&Cell]| {
        let original = cell_contrast(cells.iter().copied(), scan, corners);
        let mut best = (original, 0);
        // Coarse sweep at step 4 (7 points instead of 25), evaluated in parallel
        // across cores, then refine +-3 around any coarse point that could beat
        // original + MIN_CONTRAST_GAIN.
        let coarse_dys = [-12i32, -8, -4, 4, 8, 12];
        #[cfg(feature = "parallel")]
        let coarse_iter = coarse_dys.par_iter();
        #[cfg(not(feature = "parallel"))]
        let coarse_iter = coarse_dys.iter();
        let coarse_non_zero: Vec<(f64, i32)> = coarse_iter
            .map(|&dy| {
                let transform = shift_rows(corners, f64::from(dy));
                (cell_contrast(cells.iter().copied(), scan, &transform), dy)
            })
            .collect();
        let mut coarse_scores = [(0.0f64, 0i32); 7];
        coarse_scores[0] = (original, 0);
        for (i, &(score, dy)) in coarse_non_zero.iter().enumerate() {
            coarse_scores[i + 1] = (score, dy);
            if score > best.0 || (score == best.0 && dy < best.1) {
                best = (score, dy);
            }
        }
        let refine_floor = (original + MIN_CONTRAST_GAIN * 0.25).max(best.0 - 10.0);
        let mut evaluated = [false; 25];
        for &(s, cdy) in &coarse_scores {
            evaluated[(cdy + MAX_SHIFT) as usize] = true;
            if s < refine_floor {
                continue;
            }
            for off in [-3, -2, -1, 1, 2, 3] {
                let ndy = cdy + off;
                if !(-MAX_SHIFT..=MAX_SHIFT).contains(&ndy) || ndy == 0 {
                    continue;
                }
                let slot = (ndy + MAX_SHIFT) as usize;
                if evaluated[slot] {
                    continue;
                }
                evaluated[slot] = true;
                let transform = shift_rows(corners, f64::from(ndy));
                let score = cell_contrast(cells.iter().copied(), scan, &transform);
                if score > best.0 {
                    best = (score, ndy);
                }
            }
        }
        (best.0 > 0.0 && best.0 - original >= MIN_CONTRAST_GAIN).then_some(best.1)
    };
    let Some(digit_shift) = best_shift(&digits) else {
        return *corners;
    };
    let Some(choice_shift) = best_shift(&choices) else {
        return *corners;
    };
    if digit_shift.signum() != choice_shift.signum()
        || (digit_shift - choice_shift).abs() > MAX_DISAGREEMENT
    {
        return *corners;
    }
    shift_rows(corners, f64::from(digit_shift + choice_shift) / 2.0)
}

fn shift_rows(transform: &Homography, dy: f64) -> Homography {
    let [a, b, c, d, e, f, g, h, i] = transform.coefficients();
    Homography::from_coefficients([a, b, c + b * dy, d, e, f + e * dy, g, h, i + h * dy])
}
