//! Measurement and classification of filled cells.
//!
//! Two strategies are needed because the template declares two shapes of block.
//!
//! * Grouped cells (questions) are compared against a column baseline: the
//!   printed bracket and option letter appear in every row of the column, a
//!   pencil mark does not, so subtracting the clean-row median leaves only the
//!   pencil. Blocks whose first-row cells sit within a few pixels of each
//!   other form one group even when the template declares them separately;
//!   a column whose rows are mostly marked has no clean reference and falls
//!   back to the absolute measure.
//! * Solo cells (page number, absence bracket, candidate digits) have no
//!   siblings, so the interior of the cell is measured directly. Those boxes
//!   are enclosed and an empty one keeps a bright interior, which separates
//!   cleanly.

use crate::geometry::{Homography, Point, Rect};
use crate::gray::Gray;
use crate::template::{Block, BlockKind};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::Serialize;

/// Size every cell is resampled to before comparison.
pub const PATCH_W: usize = 28;
pub const PATCH_H: usize = 14;

/// Maximum gray-level drop from the lightest cell in a group for a row to
/// still vote for the clean baseline.
const BASELINE_MEAN_MARGIN: f64 = 50.0;

#[derive(Clone, Debug, Serialize)]
pub struct CellMeasure {
    /// Fraction of the cell darker than its column baseline by the ink margin.
    pub residual: f64,
    /// `residual` after erosion, so thin printed strokes do not survive.
    pub solid: f64,
    /// Mean level of the cell, kept for diagnostics.
    pub mean_level: f64,
    /// Average darkening relative to the column baseline (or white paper for
    /// solo cells), in gray levels (0..255); higher means darker ink.
    pub darkness: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct MeasureOptions {
    /// Gray levels below the reference that count as pencil ink.
    pub ink_margin: f64,
    /// Erosion kernel size applied to the residual mask.
    pub erode: usize,
    /// Fraction of each side ignored when measuring a single cell directly.
    pub solo_inset: f64,
}

impl Default for MeasureOptions {
    fn default() -> Self {
        Self {
            ink_margin: 32.0,
            erode: 2,
            solo_inset: 0.30,
        }
    }
}

/// Why a decision needs a human look.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewReason {
    /// Ink is present but weaker than a confident mark.
    Faint,
    /// More than one cell carries enough ink to be a mark.
    Multiple,
    /// Ink sits near the decision boundary, so a blank cannot be confirmed.
    NearBlank,
}

/// The outcome of [`decide`] for one question.
#[derive(Clone, Debug, Serialize)]
pub struct Decision {
    /// Index into the measured cell list, `None` when the group is blank.
    pub best: Option<usize>,
    /// Other cells that also carry ink, strongest first.
    pub alternates: Vec<usize>,
    pub confidence: f64,
    pub needs_review: bool,
    pub reason: Option<ReviewReason>,
}

/// Decision thresholds. The defaults are calibrated on the test corpus: real
/// marks measure 0.4-0.8 after baseline subtraction or 0.15-0.7 solo, printed
/// letters 0.2 or less, baseline speckle under 0.1.
#[derive(Clone, Copy, Debug)]
pub struct DecideOptions {
    /// Score above which a cell counts as marked at all.
    pub min_score: f64,
    /// A rival counts only when it reaches this fraction of the best score, so
    /// that the light halo around a pencil mark is not reported as a second one.
    pub rival_ratio: f64,
    /// Score expected from a normal mark; winners below it stay unconfirmed.
    pub confident_score: f64,
    /// Relative separation `(best - second) / best` for a clean single mark.
    pub min_separation: f64,
}

impl Default for DecideOptions {
    fn default() -> Self {
        Self {
            min_score: 0.008,
            rival_ratio: 0.45,
            confident_score: 0.040,
            min_separation: 0.25,
        }
    }
}

/// A cell resampled on a fixed lattice, in 0..255 ink levels.
///
/// Cells are only comparable on a common grid: template heights differ by a
/// pixel between rows, and the baseline machinery needs matching positions.
/// The lattice is `PATCH_W` x `PATCH_H` for multi-row groups; solo cells keep
/// their native size.
#[derive(Clone, Debug)]
pub struct Patch {
    /// Resampled gray levels, row-major, 0 = black.
    values: Vec<f32>,
    mean: f64,
    pub width: usize,
    pub height: usize,
}

impl Patch {
    fn from_values(values: Vec<f32>, width: usize, height: usize) -> Self {
        let mean = if values.is_empty() {
            255.0
        } else {
            values.iter().map(|&v| f64::from(v)).sum::<f64>() / values.len() as f64
        };
        Self {
            values,
            mean,
            width,
            height,
        }
    }

    /// Mean gray level; 255 for an empty patch.
    #[inline]
    pub fn mean(&self) -> f64 {
        self.mean
    }
}

/// Samples `rect` on the standard `PATCH_W` x `PATCH_H` lattice in template
/// space.
pub fn sample_patch(scan: &Gray, transform: &Homography, rect: Rect) -> Patch {
    sample_patch_sized(scan, transform, rect, PATCH_W, PATCH_H)
}

/// Samples a rectangle on an explicit lattice.
///
/// Cells of one column differ by a pixel in height in the template, so they are
/// resampled on a shared lattice and compared at matching positions.
/// Samples a rectangle on an explicit lattice in template space.
pub fn sample_patch_sized(
    scan: &Gray,
    transform: &Homography,
    rect: Rect,
    width: usize,
    height: usize,
) -> Patch {
    // A scan finer than the template needs a small average, otherwise a single
    // bilinear lookup can land on the wrong side of a thin printed stroke.
    let radius = ((rect.width() / width as f64) * 0.5 - 0.35).clamp(0.0, 1.5);
    let (width, height) = (width.max(1), height.max(1));
    let mut values = Vec::with_capacity(width * height);
    let step_x = rect.width() / width as f64;
    let step_y = rect.height() / height as f64;
    let x_start = rect.x0 + 0.5 * step_x;
    let y_start = rect.y0 + 0.5 * step_y;

    let mut offsets_f32 = [(0.0f32, 0.0f32); 49];
    let mut offsets_f64 = [(0.0f64, 0.0f64); 49];
    let mut offset_len = 0usize;
    if radius > 0.35 {
        let step = radius.max(0.5);
        let r2 = radius * radius + 1e-9;
        let steps = 3isize;
        for iy in -steps..=steps {
            let dy = iy as f64 * step / steps as f64;
            for ix in -steps..=steps {
                let dx = ix as f64 * step / steps as f64;
                if dx * dx + dy * dy <= r2 {
                    offsets_f32[offset_len] = (dx as f32, dy as f32);
                    offsets_f64[offset_len] = (dx, dy);
                    offset_len += 1;
                }
            }
        }
    }
    let inv_offsets = if offset_len > 0 {
        1.0f32 / offset_len as f32
    } else {
        1.0f32
    };

    // Check if the 4 corners (+ disc radius) lie strictly inside the safe
    // bilinear interior so the inner loop needs zero bounds checks.
    let margin = radius + 1.0;
    let c0 = transform.apply(Point::new(rect.x0, rect.y0));
    let c1 = transform.apply(Point::new(rect.x1, rect.y0));
    let c2 = transform.apply(Point::new(rect.x0, rect.y1));
    let c3 = transform.apply(Point::new(rect.x1, rect.y1));
    let safe_min = margin + 0.6;
    let safe_max_x = scan.width() as f64 - margin - 1.6;
    let safe_max_y = scan.height() as f64 - margin - 1.6;
    let all_safe = c0.x >= safe_min
        && c0.y >= safe_min
        && c0.x <= safe_max_x
        && c0.y <= safe_max_y
        && c1.x >= safe_min
        && c1.y >= safe_min
        && c1.x <= safe_max_x
        && c1.y <= safe_max_y
        && c2.x >= safe_min
        && c2.y >= safe_min
        && c2.x <= safe_max_x
        && c2.y <= safe_max_y
        && c3.x >= safe_min
        && c3.y >= safe_min
        && c3.x <= safe_max_x
        && c3.y <= safe_max_y;

    let m = transform.coefficients();
    if transform.is_affine() {
        let w = if m[8].abs() < 1e-12 { 1e-12 } else { m[8] };
        let inv_w = 1.0 / w;
        let (a, b, c, d, e, f) = (
            m[0] * inv_w,
            m[1] * inv_w,
            m[2] * inv_w,
            m[3] * inv_w,
            m[4] * inv_w,
            m[5] * inv_w,
        );
        let (dpx_x, dpy_x) = (a * step_x, d * step_x);
        let (dpx_y, dpy_y) = (b * step_y, e * step_y);
        let mut row_x = a * x_start + b * y_start + c;
        let mut row_y = d * x_start + e * y_start + f;
        if offset_len == 0 {
            if all_safe {
                for _ in 0..height {
                    let mut px = row_x;
                    let mut py = row_y;
                    for _ in 0..width {
                        values.push(scan.sample_in_bounds_f32(px, py));
                        px += dpx_x;
                        py += dpy_x;
                    }
                    row_x += dpx_y;
                    row_y += dpy_y;
                }
            } else {
                for _ in 0..height {
                    let mut px = row_x;
                    let mut py = row_y;
                    for _ in 0..width {
                        values.push(scan.sample(Point::new(px, py)) as f32);
                        px += dpx_x;
                        py += dpy_x;
                    }
                    row_x += dpx_y;
                    row_y += dpy_y;
                }
            }
        } else if all_safe {
            let offs = &offsets_f32[..offset_len];
            for _ in 0..height {
                let mut px = row_x;
                let mut py = row_y;
                for _ in 0..width {
                    let pxf = px as f32;
                    let pyf = py as f32;
                    let mut sum = 0.0f32;
                    for &(dx, dy) in offs {
                        sum += scan.sample_in_bounds_f32_xy(pxf + dx, pyf + dy);
                    }
                    values.push(sum * inv_offsets);
                    px += dpx_x;
                    py += dpy_x;
                }
                row_x += dpx_y;
                row_y += dpy_y;
            }
        } else {
            let offs = &offsets_f64[..offset_len];
            for _ in 0..height {
                let mut px = row_x;
                let mut py = row_y;
                for _ in 0..width {
                    let mut sum = 0.0f32;
                    for &(dx, dy) in offs {
                        sum += scan.sample(Point::new(px + dx, py + dy)) as f32;
                    }
                    values.push(sum * inv_offsets);
                    px += dpx_x;
                    py += dpy_x;
                }
                row_x += dpx_y;
                row_y += dpy_y;
            }
        }
    } else {
        let (dnx_x, dny_x, dnw_x) = (m[0] * step_x, m[3] * step_x, m[6] * step_x);
        let (dnx_y, dny_y, dnw_y) = (m[1] * step_y, m[4] * step_y, m[7] * step_y);
        let mut row_nx = m[0] * x_start + m[1] * y_start + m[2];
        let mut row_ny = m[3] * x_start + m[4] * y_start + m[5];
        let mut row_nw = m[6] * x_start + m[7] * y_start + m[8];
        let span_x = (width.saturating_sub(1)) as f64;
        let inv_span = if width > 1 { 1.0 / span_x } else { 0.0 };
        let nearly_linear = (dnw_x * span_x).abs() < 1e-6;
        if offset_len == 0 {
            if all_safe && nearly_linear {
                for _ in 0..height {
                    let p0x = row_nx / row_nw;
                    let p0y = row_ny / row_nw;
                    let end_nw = row_nw + dnw_x * span_x;
                    let p1x = (row_nx + dnx_x * span_x) / end_nw;
                    let p1y = (row_ny + dny_x * span_x) / end_nw;
                    let dpx = (p1x - p0x) * inv_span;
                    let dpy = (p1y - p0y) * inv_span;
                    let mut px = p0x;
                    let mut py = p0y;
                    for _ in 0..width {
                        values.push(scan.sample_in_bounds_f32(px, py));
                        px += dpx;
                        py += dpy;
                    }
                    row_nx += dnx_y;
                    row_ny += dny_y;
                    row_nw += dnw_y;
                }
            } else if all_safe {
                for _ in 0..height {
                    let mut nx = row_nx;
                    let mut ny = row_ny;
                    let mut nw = row_nw;
                    for _ in 0..width {
                        let inv_w = 1.0 / nw;
                        values.push(scan.sample_in_bounds_f32(nx * inv_w, ny * inv_w));
                        nx += dnx_x;
                        ny += dny_x;
                        nw += dnw_x;
                    }
                    row_nx += dnx_y;
                    row_ny += dny_y;
                    row_nw += dnw_y;
                }
            } else {
                for _ in 0..height {
                    let mut nx = row_nx;
                    let mut ny = row_ny;
                    let mut nw = row_nw;
                    for _ in 0..width {
                        let w = if nw.abs() < 1e-12 { 1e-12 } else { nw };
                        values.push(scan.sample(Point::new(nx / w, ny / w)) as f32);
                        nx += dnx_x;
                        ny += dny_x;
                        nw += dnw_x;
                    }
                    row_nx += dnx_y;
                    row_ny += dny_y;
                    row_nw += dnw_y;
                }
            }
        } else if all_safe && nearly_linear {
            let offs = &offsets_f32[..offset_len];
            for _ in 0..height {
                let p0x = row_nx / row_nw;
                let p0y = row_ny / row_nw;
                let end_nw = row_nw + dnw_x * span_x;
                let p1x = (row_nx + dnx_x * span_x) / end_nw;
                let p1y = (row_ny + dny_x * span_x) / end_nw;
                let dpx = (p1x - p0x) * inv_span;
                let dpy = (p1y - p0y) * inv_span;
                let mut px = p0x;
                let mut py = p0y;
                for _ in 0..width {
                    let pxf = px as f32;
                    let pyf = py as f32;
                    let mut sum = 0.0f32;
                    for &(dx, dy) in offs {
                        sum += scan.sample_in_bounds_f32_xy(pxf + dx, pyf + dy);
                    }
                    values.push(sum * inv_offsets);
                    px += dpx;
                    py += dpy;
                }
                row_nx += dnx_y;
                row_ny += dny_y;
                row_nw += dnw_y;
            }
        } else if all_safe {
            let offs = &offsets_f32[..offset_len];
            for _ in 0..height {
                let mut nx = row_nx;
                let mut ny = row_ny;
                let mut nw = row_nw;
                for _ in 0..width {
                    let inv_w = 1.0 / nw;
                    let pxf = (nx * inv_w) as f32;
                    let pyf = (ny * inv_w) as f32;
                    let mut sum = 0.0f32;
                    for &(dx, dy) in offs {
                        sum += scan.sample_in_bounds_f32_xy(pxf + dx, pyf + dy);
                    }
                    values.push(sum * inv_offsets);
                    nx += dnx_x;
                    ny += dny_x;
                    nw += dnw_x;
                }
                row_nx += dnx_y;
                row_ny += dny_y;
                row_nw += dnw_y;
            }
        } else {
            let offs = &offsets_f64[..offset_len];
            for _ in 0..height {
                let mut nx = row_nx;
                let mut ny = row_ny;
                let mut nw = row_nw;
                for _ in 0..width {
                    let w = if nw.abs() < 1e-12 { 1e-12 } else { nw };
                    let px = nx / w;
                    let py = ny / w;
                    let mut sum = 0.0f32;
                    for &(dx, dy) in offs {
                        sum += scan.sample(Point::new(px + dx, py + dy)) as f32;
                    }
                    values.push(sum * inv_offsets);
                    nx += dnx_x;
                    ny += dny_x;
                    nw += dnw_x;
                }
                row_nx += dnx_y;
                row_ny += dny_y;
                row_nw += dnw_y;
            }
        }
    }
    Patch::from_values(values, width, height)
}

#[inline(always)]
fn cmp_swap(a: &mut u32, b: &mut u32) {
    let lo = (*a).min(*b);
    let hi = (*a).max(*b);
    *a = lo;
    *b = hi;
}

/// Exact upper median (`len / 2`) for small `u32` arrays using branchless
/// compare-exchange networks (compiles to `min`/`max` cmov / AVX2 `vpminud`).
#[inline(always)]
fn small_upper_median(buf: &mut [u32]) -> u32 {
    match buf.len() {
        1 => buf[0],
        2 => buf[0].max(buf[1]),
        3 => {
            let (mut a, mut b, mut c) = (buf[0], buf[1], buf[2]);
            cmp_swap(&mut a, &mut b);
            cmp_swap(&mut b, &mut c);
            cmp_swap(&mut a, &mut b);
            b
        }
        4 => {
            let (mut a, mut b, mut c, mut d) = (buf[0], buf[1], buf[2], buf[3]);
            cmp_swap(&mut a, &mut b);
            cmp_swap(&mut c, &mut d);
            cmp_swap(&mut a, &mut c);
            cmp_swap(&mut b, &mut d);
            cmp_swap(&mut b, &mut c);
            c
        }
        5 => {
            let (mut a, mut b, mut c, mut d, mut e) = (buf[0], buf[1], buf[2], buf[3], buf[4]);
            cmp_swap(&mut a, &mut b);
            cmp_swap(&mut c, &mut d);
            cmp_swap(&mut a, &mut c);
            cmp_swap(&mut b, &mut d);
            cmp_swap(&mut b, &mut e);
            cmp_swap(&mut b, &mut c);
            cmp_swap(&mut c, &mut e);
            cmp_swap(&mut c, &mut d);
            c
        }
        len => {
            if len <= 12 {
                for i in 1..len {
                    let key = buf[i];
                    let mut j = i;
                    while j > 0 && buf[j - 1] > key {
                        buf[j] = buf[j - 1];
                        j -= 1;
                    }
                    buf[j] = key;
                }
                buf[len / 2]
            } else {
                let mid = len / 2;
                let (_, nth, _) = buf.select_nth_unstable(mid);
                *nth
            }
        }
    }
}

/// Per-pixel median of several patches, i.e. the printed appearance with
/// marks and noise voted away. Requires at least two patches of equal size.
pub fn median_patch(patches: &[Patch]) -> Patch {
    let refs: Vec<&Patch> = patches.iter().collect();
    median_patch_refs(&refs)
}

fn median_patch_refs(patches: &[&Patch]) -> Patch {
    let size = patches
        .first()
        .map_or(PATCH_W * PATCH_H, |p| p.values.len());
    let mut values = Vec::with_capacity(size);
    let n = patches.len();
    let uniform_len = patches.iter().all(|p| p.values.len() == size);
    if uniform_len && n > 0 && n <= 64 {
        let mut stack_col = [0u32; 64];
        for index in 0..size {
            for (k, patch) in patches.iter().enumerate() {
                stack_col[k] = patch.values[index].to_bits();
            }
            values.push(f32::from_bits(small_upper_median(&mut stack_col[..n])));
        }
    } else if n <= 64 {
        let mut stack_col = [0u32; 64];
        for index in 0..size {
            let mut len = 0usize;
            for patch in patches {
                if let Some(&value) = patch.values.get(index) {
                    stack_col[len] = value.to_bits();
                    len += 1;
                }
            }
            if len == 0 {
                values.push(255.0);
            } else {
                values.push(f32::from_bits(small_upper_median(&mut stack_col[..len])));
            }
        }
    } else {
        let mut column: Vec<u32> = Vec::with_capacity(n);
        for index in 0..size {
            column.clear();
            for patch in patches {
                if let Some(&value) = patch.values.get(index) {
                    column.push(value.to_bits());
                }
            }
            if column.is_empty() {
                values.push(255.0);
            } else {
                let mid = column.len() / 2;
                let (_, nth, _) = column.select_nth_unstable(mid);
                values.push(f32::from_bits(*nth));
            }
        }
    }
    Patch::from_values(
        values,
        patches.first().map_or(PATCH_W, |p| p.width),
        patches.first().map_or(PATCH_H, |p| p.height),
    )
}

/// Baseline for one column of a multi-row block: the median of the clean
/// rows, which is the printed appearance of that column.
pub fn column_baseline(patches: &[&Patch]) -> Option<Patch> {
    let lightest = patches.iter().map(|p| p.mean()).fold(f64::MIN, f64::max);
    column_baseline_with_clean_count(patches, lightest).0
}

fn column_baseline_with_clean_count(patches: &[&Patch], lightest: f64) -> (Option<Patch>, usize) {
    if patches.len() < 3 {
        return (None, 0);
    }
    let fractions: Vec<f64> = patches.iter().map(|p| deep_ink_fraction(p)).collect();
    let cleanest = patches
        .iter()
        .zip(&fractions)
        .filter(|(patch, _)| patch.mean() >= lightest - BASELINE_MEAN_MARGIN)
        .map(|(_, &fraction)| fraction)
        .fold(f64::MAX, f64::min);
    let clean: Vec<&Patch> = patches
        .iter()
        .zip(&fractions)
        .filter(|(patch, fraction)| {
            **fraction - cleanest < 0.25 && patch.mean() >= lightest - BASELINE_MEAN_MARGIN
        })
        .map(|(patch, _)| *patch)
        .collect();
    let clean_count = clean.len();
    let usable: &[&Patch] = if clean_count >= 1 { &clean } else { patches };
    (Some(median_patch_refs(usable)), clean_count)
}

/// Counts surviving pixels after binary erosion on row bitmasks (`width <= 64`).
fn count_eroded_bits(rows: &[u64], width: usize, size: usize) -> usize {
    if size <= 1 {
        return rows.iter().map(|r| r.count_ones() as usize).sum();
    }
    let height = rows.len();
    if width <= size || height <= size {
        return 0;
    }
    let half = size / 2;
    let valid_x_mask = if width - half >= 64 {
        u64::MAX
    } else {
        (1u64 << (width - half)) - 1
    } & !((1u64 << half) - 1);

    // Horizontal erosion: bit `x` survives iff bits `[x - half .. x - half + size)` are all 1.
    // Equivalent to shifting `row` left by `half - dx` (or right by `dx - half`) for `dx in 0..size`.
    let mut h_eroded = [0u64; 128];
    let h_buf: &mut [u64] = if height <= 128 {
        &mut h_eroded[..height]
    } else {
        // Fallback rarely hit
        return 0;
    };
    for (y, &r) in rows.iter().enumerate() {
        let mut acc = valid_x_mask;
        for dx in 0..size {
            let shifted = if dx <= half {
                r << (half - dx)
            } else {
                r >> (dx - half)
            };
            acc &= shifted;
        }
        h_buf[y] = acc;
    }
    let mut count = 0usize;
    for y in half..height - half {
        let mut acc = h_buf[y - half];
        for dy in 1..size {
            acc &= h_buf[y + dy - half];
        }
        count += acc.count_ones() as usize;
    }
    count
}

/// Measures one cell against its column baseline: a pixel counts as ink when
/// it is darker than the baseline by the ink margin. The eroded fraction is
/// the score that decides the reading.
fn measure_against(patch: &Patch, baseline: &Patch, options: MeasureOptions) -> CellMeasure {
    let base = measure_against_shifted(patch, baseline, options, 0, 0);
    // A 1 px phase jitter between a row and its column baseline can expose the
    // strokes of a printed bracket as a 2 px residual band that survives
    // erosion. For weak readings in the borderline band, check +/-1 lattice
    // step so a shifted printed bracket is not mistaken for ink; a real pencil
    // mark covers the cell interior and stays dark under a 1-step shift.
    if base.solid >= 0.08 && base.solid < 0.25 {
        let mut best = base;
        for dy in -1..=1 {
            for dx in -1..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let candidate = measure_against_shifted(patch, baseline, options, dx, dy);
                if candidate.solid < best.solid {
                    best = candidate;
                }
            }
        }
        return best;
    }
    base
}

fn measure_against_shifted(
    patch: &Patch,
    baseline: &Patch,
    options: MeasureOptions,
    dx: isize,
    dy: isize,
) -> CellMeasure {
    let len = patch.values.len();
    let total = len.max(1) as f64;
    let width = PATCH_W;
    let height = len / width.max(1);
    let erode_size = options.erode.max(1);
    let darkness = (baseline.mean() - patch.mean()).max(0.0);
    if width <= 64 && height <= 128 && width * height == len {
        let mut rows = [0u64; 128];
        let mut residual_cnt = 0usize;
        let margin = options.ink_margin as f32;
        for (y, row_slot) in rows.iter_mut().enumerate().take(height) {
            let by = (y as isize + dy).clamp(0, height as isize - 1) as usize;
            let p_row = &patch.values[y * width..(y + 1) * width];
            let b_row = &baseline.values[by * width..(by + 1) * width];
            let mut bits = 0u64;
            for (x, &pv) in p_row.iter().enumerate() {
                let bx = (x as isize + dx).clamp(0, width as isize - 1) as usize;
                if b_row[bx] - pv > margin {
                    bits |= 1u64 << x;
                }
            }
            residual_cnt += bits.count_ones() as usize;
            *row_slot = bits;
        }
        let solid_cnt = count_eroded_bits(&rows[..height], width, erode_size);
        return CellMeasure {
            residual: residual_cnt as f64 / total,
            solid: solid_cnt as f64 / total,
            mean_level: patch.mean(),
            darkness,
        };
    }
    let margin = options.ink_margin as f32;
    let mut mask = vec![false; len];
    for y in 0..height {
        let by = (y as isize + dy).clamp(0, height as isize - 1) as usize;
        for x in 0..width {
            let bx = (x as isize + dx).clamp(0, width as isize - 1) as usize;
            mask[y * width + x] =
                baseline.values[by * width + bx] - patch.values[y * width + x] > margin;
        }
    }
    let solid = erode(&mask, width, height, erode_size);
    CellMeasure {
        residual: mask.iter().filter(|v| **v).count() as f64 / total,
        solid: solid.iter().filter(|v| **v).count() as f64 / total,
        mean_level: patch.mean(),
        darkness,
    }
}

/// Measures a single cell on its own.
fn measure_solo(patch: &Patch, options: MeasureOptions) -> CellMeasure {
    let paper = patch.values.iter().copied().fold(0.0f32, f32::max);
    measure_patch_with_paper(patch, paper, options)
}

/// Measures a single cell against an explicit paper reference level.
fn measure_patch_with_paper(patch: &Patch, paper: f32, options: MeasureOptions) -> CellMeasure {
    let cutoff = paper - options.ink_margin as f32;
    let len = patch.values.len();
    let total = len.max(1) as f64;
    let erode_size = options.erode.max(1);
    let darkness = (255.0 - patch.mean()).max(0.0);
    if patch.width <= 64 && patch.height <= 128 && patch.width * patch.height == len {
        let mut rows = [0u64; 128];
        let mut residual_cnt = 0usize;
        for (y, row_slot) in rows.iter_mut().enumerate().take(patch.height) {
            let row_start = y * patch.width;
            let p_row = &patch.values[row_start..row_start + patch.width];
            let mut bits = 0u64;
            for (x, &pv) in p_row.iter().enumerate() {
                if pv < cutoff {
                    bits |= 1u64 << x;
                }
            }
            residual_cnt += bits.count_ones() as usize;
            *row_slot = bits;
        }
        let solid_cnt = count_eroded_bits(&rows[..patch.height], patch.width, erode_size);
        return CellMeasure {
            residual: residual_cnt as f64 / total,
            solid: solid_cnt as f64 / total,
            mean_level: patch.mean(),
            darkness,
        };
    }
    let mask: Vec<bool> = patch.values.iter().map(|v| *v < cutoff).collect();
    let solid = erode(&mask, patch.width, patch.height, erode_size);
    CellMeasure {
        residual: mask.iter().filter(|v| **v).count() as f64 / total,
        solid: solid.iter().filter(|v| **v).count() as f64 / total,
        mean_level: patch.mean(),
        darkness,
    }
}

/// Crops `patch` inward by `inset` fraction on every side while keeping at
/// least `min_dim` pixels along each axis.
fn inset_patch(patch: &Patch, inset: f64, min_dim: usize) -> Patch {
    let clamped = inset.clamp(0.0, 0.45);
    let max_dx = patch.width.saturating_sub(min_dim) / 2;
    let max_dy = patch.height.saturating_sub(min_dim) / 2;
    let dx = ((patch.width as f64 * clamped).round().max(0.0) as usize).min(max_dx);
    let dy = ((patch.height as f64 * clamped).round().max(0.0) as usize).min(max_dy);
    if dx == 0 && dy == 0 {
        return patch.clone();
    }
    let width = patch.width - 2 * dx;
    let height = patch.height - 2 * dy;
    let mut values = Vec::with_capacity(width * height);
    for y in dy..patch.height - dy {
        let row = &patch.values[y * patch.width..(y + 1) * patch.width];
        values.extend_from_slice(&row[dx..patch.width - dx]);
    }
    Patch::from_values(values, width, height)
}

/// Measures a group of sibling blocks against per-position baselines.
///
/// Siblings are read as a stack: cell `i` of one block is the same printed
/// shape as cell `i` of the others. For question rows that is option A of
/// every row; for the digit columns of a candidate number grid it is the glyph
/// for 0 of every column, so the same machinery removes both the printed
/// letter and the printed digit.
///
/// Every block is resampled on the shared lattice, each position gets a
/// baseline from the clean (unmarked) siblings, and each cell is measured as
/// "how much darker than the baseline" — which removes the printed letter,
/// bracket and digit exactly. Rows are returned in the order of `siblings`.
pub fn measure_group(
    scan: &Gray,
    transform: &Homography,
    siblings: &[&Block],
    options: MeasureOptions,
) -> Vec<Vec<CellMeasure>> {
    let lattice_h = PATCH_H.max(
        siblings
            .iter()
            .flat_map(|b| b.cells.iter())
            .map(|c| c.rect.height().round() as usize)
            .max()
            .unwrap_or(PATCH_H),
    );
    let total_cells: usize = siblings.iter().map(|b| b.cells.len()).sum();
    let sample_row = |block: &&Block| -> Vec<Patch> {
        block
            .cells
            .iter()
            .map(|cell| sample_patch_sized(scan, transform, cell.rect, PATCH_W, lattice_h))
            .collect()
    };
    #[cfg(feature = "parallel")]
    let patches: Vec<Vec<Patch>> = if total_cells >= 24 && siblings.len() >= 4 {
        siblings.par_iter().map(sample_row).collect()
    } else {
        siblings.iter().map(sample_row).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let patches: Vec<Vec<Patch>> = {
        let _ = total_cells;
        siblings.iter().map(sample_row).collect()
    };

    let positions = siblings
        .iter()
        .map(|b| b.cells.len())
        .max()
        .unwrap_or(0);
    let lightest = patches
        .iter()
        .flatten()
        .map(Patch::mean)
        .fold(f64::MIN, f64::max);
    let mut baselines: Vec<Option<Patch>> = Vec::with_capacity(positions);
    let mut clean_counts: Vec<usize> = Vec::with_capacity(positions);
    let mut stacked: Vec<&Patch> = Vec::with_capacity(patches.len());
    for column in 0..positions {
        stacked.clear();
        for row in &patches {
            if let Some(p) = row.get(column) {
                stacked.push(p);
            }
        }
        let (base, clean_cnt) = column_baseline_with_clean_count(&stacked, lightest);
        baselines.push(base);
        clean_counts.push(clean_cnt);
    }

    patches
        .iter()
        .zip(siblings)
        .map(|(row, block)| {
            let mut paper = None;
            row.iter()
                .zip(baselines.iter().zip(&clean_counts))
                .map(|(patch, (baseline, &clean))| match baseline {
                    Some(base) if clean > 0 => measure_against(patch, base, options),
                    _ if block.kind == BlockKind::Multiple => {
                        let level = paper
                            .get_or_insert_with(|| block_paper(scan, transform, block, row));
                        measure_patch_with_paper(patch, *level, options)
                    }
                    _ => measure_solo(patch, options),
                })
                .collect()
        })
        .collect()
}

/// Fraction of a patch that is deeply darkened relative to its own brightest
/// pixels: near zero for printed strokes, large for a pencil mark.
fn deep_ink_fraction(patch: &Patch) -> f64 {
    let paper = patch.values.iter().copied().fold(0.0f32, f32::max);
    let total = patch.values.len().max(1) as f64;
    patch
        .values
        .iter()
        .filter(|v| paper - **v > 60.0)
        .count() as f64
        / total
}

/// Samples a rectangle at its native template resolution.
///
/// A single cell is small, so resampling it onto a fixed lattice loses a whole
/// row or column of pixels and can shift the printed bracket across the cell
/// boundary. Sampling one point per template unit keeps the box aligned.
/// Samples a rectangle at its native template resolution, one sample per
/// pixel of the cell. A filled box has crisp edges, and bilinear blending
/// would soften exactly the boundary that separates a marked cell from its
/// printed bracket, so no resampling happens here.
pub fn sample_native(scan: &Gray, transform: &Homography, rect: Rect) -> Patch {
    let width = rect.width().round().max(2.0) as usize;
    let height = rect.height().round().max(2.0) as usize;
    let mut values = Vec::with_capacity(width * height);
    for y in 0..height {
        let ty = rect.y0 + (y as f64 + 0.5) * rect.height() / height as f64;
        for x in 0..width {
            let tx = rect.x0 + (x as f64 + 0.5) * rect.width() / width as f64;
            let p = transform.apply(Point::new(tx, ty));
            // One sample per pixel of the cell: a filled box has crisp edges and
            // bilinear blending would soften exactly the boundary that separates
            // a marked cell from its printed bracket.
            values.push(f32::from(
                scan.get(p.x.round().max(0.0) as usize, p.y.round().max(0.0) as usize),
            ));
        }
    }
    Patch::from_values(values, width, height)
}

fn block_paper(scan: &Gray, transform: &Homography, block: &Block, patches: &[Patch]) -> f32 {
    let paper = patches
        .iter()
        .flat_map(|patch| patch.values.iter().copied())
        .fold(0.0f32, f32::max);
    if block.kind != BlockKind::Multiple || paper >= 128.0 || block.cells.is_empty() {
        return paper;
    }
    let mut probes = Vec::with_capacity(block.cells.len() * 2);
    for cell in &block.cells {
        let rect = cell.rect;
        let gap = rect.height() * 0.5;
        for y in [rect.y0 - gap, rect.y1 + gap] {
            let point = transform.apply(Point::new(rect.center().x, y));
            probes.push(scan.sample(point) as f32);
        }
    }
    let lower_median = (probes.len() - 1) / 2;
    paper.max(*probes.select_nth_unstable_by(lower_median, f32::total_cmp).1)
}

/// Measures every cell of a block on its own.
pub fn measure_solo_block(
    scan: &Gray,
    transform: &Homography,
    block: &Block,
    options: MeasureOptions,
) -> Vec<CellMeasure> {
    if block.kind == BlockKind::Multiple {
        return measure_solo_interior_block(
            scan,
            transform,
            block,
            MeasureOptions {
                solo_inset: 0.0,
                ..options
            },
        );
    }
    block
        .cells
        .iter()
        .map(|cell| measure_solo(&sample_native(scan, transform, cell.rect), options))
        .collect()
}

/// Measures the inset interior of every cell in a solo block against a shared
/// block-level paper reference.
///
/// Printed hollow boxes (such as page-number indicators) can carry borders
/// thick enough to survive erosion on the full cell. Trimming `solo_inset`
/// from each side removes the borders, while taking the paper level from the
/// full patches keeps a solidly filled box from using its own dark interior as
/// paper white.
pub fn measure_solo_interior_block(
    scan: &Gray,
    transform: &Homography,
    block: &Block,
    options: MeasureOptions,
) -> Vec<CellMeasure> {
    let patches: Vec<Patch> = block
        .cells
        .iter()
        .map(|cell| sample_native(scan, transform, cell.rect))
        .collect();
    let paper = block_paper(scan, transform, block, &patches);
    let min_dim = options.erode.max(1).saturating_add(1);
    patches
        .iter()
        .map(|patch| {
            if options.solo_inset <= 0.0 {
                return measure_patch_with_paper(patch, paper, options);
            }
            let interior = inset_patch(patch, options.solo_inset, min_dim);
            measure_patch_with_paper(&interior, paper, options)
        })
        .collect()
}

/// Ranking score of a measured cell.
///
/// Only the eroded coverage counts. The uneroded residual also includes the
/// printed bracket, which is present in every option, so weighting it in pulls
/// the scores of blank and marked cells towards each other and can make a light
/// mark lose to a dark letter.
fn score(cell: &CellMeasure) -> f64 {
    cell.solid
}

/// Chooses the strongest cell and reports how clear that choice is.
///
/// The thresholds interlock: `min_score` is the absolute floor for any mark,
/// `confident_score` the level above which a read is trusted (baseline
/// subtraction leaves a few percent of speckle, real marks measure ten times
/// that), `rival_ratio` decides which runners-up count as also-marked, and
/// `min_separation` guards against near-ties that cannot be ranked.
pub fn decide(cells: &[CellMeasure], options: DecideOptions) -> Decision {
    if cells.is_empty() {
        return Decision {
            best: None,
            alternates: Vec::new(),
            confidence: 0.0,
            needs_review: true,
            reason: Some(ReviewReason::NearBlank),
        };
    }

    let mut order: Vec<usize> = (0..cells.len()).collect();
    order.sort_by(|a, b| {
        score(&cells[*b])
            .partial_cmp(&score(&cells[*a]))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let best = score(&cells[order[0]]);
    let second = order.get(1).map_or(0.0, |i| score(&cells[*i]));

    if best < options.min_score {
        let near = best > options.min_score * 0.5;
        return Decision {
            best: None,
            alternates: Vec::new(),
            confidence: (1.0 - best / options.min_score).clamp(0.0, 1.0),
            needs_review: near,
            reason: near.then_some(ReviewReason::NearBlank),
        };
    }
    // Below the confident mark level the reading is not a mark: baseline
    // subtraction leaves a few percent of residual on thick printed letters,
    // and reading the densest letter of a blank row would be wrong. Anything
    // under `confident_score` is blank unless ink is also present in rivals.
    if best < options.confident_score {
        return Decision {
            best: None,
            alternates: Vec::new(),
            confidence: best / options.confident_score,
            needs_review: true,
            reason: Some(ReviewReason::Faint),
        };
    }

    // Baseline subtraction leaves a few percent of speckle on bracket edges;
    // a real pencil mark measures ten times that. A winner this weak is the
    // paper speaking, not a mark: report nothing and let review decide.
    if best < options.confident_score * 2.5 {
        return Decision {
            best: None,
            alternates: Vec::new(),
            confidence: (best / (options.confident_score * 2.5)).clamp(0.0, 1.0),
            needs_review: true,
            reason: Some(ReviewReason::Faint),
        };
    }

    let rival_floor = (best * options.rival_ratio).max(options.min_score);
    let alternates: Vec<usize> = order
        .iter()
        .skip(1)
        .copied()
        .filter(|i| score(&cells[*i]) >= rival_floor)
        .collect();

    let separation = if best > 0.0 {
        ((best - second) / best).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let strength = (best / options.confident_score).clamp(0.0, 1.0);

    let reason = if !alternates.is_empty() || best - second < 1e-6 {
        // Two cells with the same score cannot be told apart; report both as
        // present rather than silently keeping the first.
        Some(ReviewReason::Multiple)
    } else if separation < options.min_separation {
        // The top cells are too close to rank. Two causes: a double mark
        // (rivals already reported) or printed letters of nearly equal
        // density, which is what a blank row of a thick-printed template
        // looks like after measurement. A pencil mark pushes its cell far
        // above the printed-letter level, so an unconvincing winner this
        // close to `confident_score` is paper, not pencil.
        if best < options.confident_score * 6.0 {
            return Decision {
                best: None,
                alternates: Vec::new(),
                confidence: strength,
                needs_review: true,
                reason: Some(ReviewReason::NearBlank),
            };
        }
        Some(ReviewReason::Faint)
    } else {
        None
    };

    // A read with no clear separation is either a double mark (rivals above
    // report both) or the printed paper: letters differ in ink density by
    // exactly this much on thick-printed templates. A pencil mark adds solid
    // coverage that pushes the winner far above `confident_score`, so a
    // low-separation winner near that level is the paper speaking, not a
    // pencil. Report no selection and let review catch it.
    let unconvincing = separation < options.min_separation
        && best < options.confident_score * 6.0;
    Decision {
        best: if unconvincing { None } else { Some(order[0]) },
        alternates,
        confidence: (0.55 * separation + 0.45 * strength).clamp(0.0, 1.0),
        needs_review: reason.is_some(),
        reason,
    }
}

/// Decides a single-choice question (`BlockKind::Question`).
///
/// Behaves identically to [`decide`] for blank, faint, and single-mark rows.
/// When multiple cells are genuinely marked (`ReviewReason::Multiple` with a
/// non-`None` winner), ranks the marked candidates by ink darkness so the
/// darkest mark becomes `best` while keeping `alternates` (darkest first) and
/// `needs_review = true` for human review.
pub fn decide_single_choice(cells: &[CellMeasure], options: DecideOptions) -> Decision {
    let mut decision = decide(cells, options);
    if decision.reason == Some(ReviewReason::Multiple) {
        if let Some(best_idx) = decision.best {
            if !decision.alternates.is_empty() {
                let mut marked = Vec::with_capacity(1 + decision.alternates.len());
                marked.push(best_idx);
                marked.extend_from_slice(&decision.alternates);
                marked.sort_by(|&a, &b| {
                    cells[b]
                        .darkness
                        .total_cmp(&cells[a].darkness)
                        .then_with(|| cells[a].mean_level.total_cmp(&cells[b].mean_level))
                        .then_with(|| cells[b].solid.total_cmp(&cells[a].solid))
                        .then_with(|| a.cmp(&b))
                });
                decision.best = Some(marked[0]);
                decision.alternates = marked[1..].to_vec();
            }
        }
    }
    decision
}

/// Binary erosion with a square structuring element of `size` px applied
/// from every side. Thin printed strokes do not survive it; a pencil mark
/// does. Erosion runs on the eroded map only (no iterative passes).
pub fn erode(mask: &[bool], width: usize, height: usize, size: usize) -> Vec<bool> {
    if size <= 1 {
        return mask.to_vec();
    }
    let half = size / 2;
    if width <= size || height <= size {
        return vec![false; mask.len()];
    }
    let mut out = vec![false; mask.len()];
    for y in half..height - half {
        for x in half..width - half {
            let mut keep = true;
            'kernel: for dy in 0..size {
                for dx in 0..size {
                    if !mask[(y + dy - half) * width + (x + dx - half)] {
                        keep = false;
                        break 'kernel;
                    }
                }
            }
            out[y * width + x] = keep;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solid_black_patch_cannot_set_the_clean_ink_threshold() {
        let printed = Patch::from_values(vec![0.0, 255.0, 255.0], 3, 1);
        let filled = Patch::from_values(vec![0.0; 3], 3, 1);
        let (_, clean) = column_baseline_with_clean_count(&[&printed, &printed, &filled], 170.0);
        assert_eq!(clean, 2);
        let (_, clean) = column_baseline_with_clean_count(&[&filled; 3], 170.0);
        assert_eq!(clean, 0);
    }

    fn cell(solid: f64, mean_level: f64, darkness: f64) -> CellMeasure {
        CellMeasure {
            residual: solid,
            solid,
            mean_level,
            darkness,
        }
    }

    #[test]
    fn single_choice_multiple_picks_darkest_over_wider_faint_mark() {
        let cells = vec![
            cell(0.72, 165.0, 45.0),  // A: wider faint smudge
            cell(0.55, 60.0, 150.0),  // B: darker mark
            cell(0.01, 210.0, 1.0),   // C: blank
            cell(0.01, 210.0, 1.0),   // D: blank
        ];
        let options = DecideOptions::default();

        // Base `decide` still ranks by `solid` (keeps PNO/KSH unchanged).
        let base = decide(&cells, options);
        assert_eq!(base.best, Some(0));
        assert_eq!(base.alternates, vec![1]);
        assert_eq!(base.reason, Some(ReviewReason::Multiple));
        assert!(base.needs_review);

        // Single-choice picks the darkest marked cell (B) and keeps A in alternates.
        let single = decide_single_choice(&cells, options);
        assert_eq!(single.best, Some(1));
        assert_eq!(single.alternates, vec![0]);
        assert_eq!(single.reason, Some(ReviewReason::Multiple));
        assert!(single.needs_review);
    }

    #[test]
    fn single_choice_three_way_multiple_orders_darkest_first() {
        let cells = vec![
            cell(0.70, 160.0, 50.0),  // A: lightest of the three
            cell(0.50, 50.0, 160.0),  // B: darkest
            cell(0.60, 100.0, 110.0), // C: middle
            cell(0.00, 210.0, 0.0),   // D: blank
        ];
        let single = decide_single_choice(&cells, DecideOptions::default());
        assert_eq!(single.best, Some(1));
        assert_eq!(single.alternates, vec![2, 0]);
        assert_eq!(single.reason, Some(ReviewReason::Multiple));
        assert!(single.needs_review);
    }

    #[test]
    fn single_choice_unconvincing_blank_row_stays_none() {
        let cells = vec![
            cell(0.16, 195.0, 15.0),
            cell(0.15, 190.0, 20.0),
            cell(0.14, 196.0, 14.0),
            cell(0.14, 194.0, 16.0),
        ];
        let single = decide_single_choice(&cells, DecideOptions::default());
        assert_eq!(single.best, None);
        assert_eq!(single.reason, Some(ReviewReason::Multiple));
        assert!(single.needs_review);
    }
}
