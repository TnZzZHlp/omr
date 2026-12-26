use crate::rectify::{
    detect_solid_marks, detect_solid_marks_precise, estimate_paper_level, match_rectangle,
    match_triple,
};
use crate::{Gray, Point};
use serde::{Deserialize, Serialize};

const MIN_MARK_FILL_RATIO: f64 = 0.85;
const MAX_INNER_HOLE_PIXELS: usize = 28;
const MAX_INNER_WHITE_RATIO: f64 = 0.12;
const MAX_LOCAL_FADED_RATIO: f64 = 0.18;
const LOCAL_FADED_DELTA: u8 = 95;
const MIN_RELATIVE_AREA_RATIO: f64 = 0.80;
const MIN_RELATIVE_DIM_RATIO: f64 = 0.78;
const MIN_ABS_MARK_DIM: usize = 10;
const MIN_ABS_MARK_AREA: usize = 120;
const MIN_CONTRAST_BELOW_PAPER: f64 = 65.0;
const MAX_LUMA_DELTA_FROM_DARKEST: f64 = 65.0;

/// Position in the scan, before rotation correction.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CornerSlot {
    /// Top left.
    TopLeft,
    /// Top right.
    TopRight,
    /// Bottom left.
    BottomLeft,
    /// Bottom right.
    BottomRight,
}

/// Outcome of matching registration marks.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CornerCheckStatus {
    /// Four marks form an accepted rectangle.
    Ok,
    /// Three marks determine a fourth corner.
    SingleCornerMissing,
    /// No reliable rectangle or triple was found.
    MultiCornerMissing,
}

/// A registration mark and its position in the layout.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CornerPoint {
    /// Position in the layout.
    pub slot: CornerSlot,
    /// Center in scan pixels.
    pub point: Point,
}

/// Geometric constraints for corner matching.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CornerCheckOptions {
    /// Expected pixel spans in either orientation. Both must be finite and positive.
    pub expected_span: Option<(f64, f64)>,
    /// Relative span tolerance. Negative or non-finite values default to 0.08.
    pub span_tolerance: f64,
    /// Minimum fraction of each image dimension without calibration, clamped to [0, 1]. Non-finite values default to 0.45.
    pub min_span_ratio: f64,
}

impl Default for CornerCheckOptions {
    fn default() -> Self {
        Self {
            expected_span: None,
            span_tolerance: 0.08,
            min_span_ratio: 0.45,
        }
    }
}

/// Corner matches and inferred geometry for one scan.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CornerCheckResult {
    /// Classification of the scan.
    pub status: CornerCheckStatus,
    /// Matched marks in row-major order, excluding inferred points.
    pub detected: Vec<CornerPoint>,
    /// One slot for `SingleCornerMissing`; empty for `Ok` and `MultiCornerMissing`.
    pub missing_corners: Vec<CornerSlot>,
    /// One predicted mark for `SingleCornerMissing`; empty for `Ok` and `MultiCornerMissing`.
    pub expected_missing: Vec<CornerPoint>,
    /// Mean horizontal span in pixels, if matched.
    pub span_w: Option<f64>,
    /// Mean vertical span in pixels, if matched.
    pub span_h: Option<f64>,
    /// Number of solid marks before geometric filtering.
    pub candidates_count: usize,
}

fn layout(points: [Point; 4], inferred: bool) -> ([(Point, bool); 4], f64, f64) {
    let mut quad = points.map(|p| (p, false));
    quad[3].1 = inferred;
    quad.sort_by(|a, b| a.0.y.total_cmp(&b.0.y));
    for row in quad.chunks_exact_mut(2) {
        if row[0].0.x > row[1].0.x {
            row.swap(0, 1);
        }
    }
    let [tl, tr, bl, br] = quad.map(|(p, _)| p);
    (
        quad,
        (tl.distance(tr) + bl.distance(br)) * 0.5,
        (tl.distance(bl) + tr.distance(br)) * 0.5,
    )
}

#[derive(Clone, Copy, Debug)]
struct MarkQuality {
    fill_ratio: f64,
    dark_area: usize,
    bbox_w: usize,
    bbox_h: usize,
    max_inner_hole: usize,
    inner_white_ratio: f64,
    local_faded_ratio: f64,
    inner_p75_luma: f64,
    mean_dark_luma: f64,
    touches_image_edge: bool,
    touches_window_edge: bool,
    has_split_crack: bool,
}

/// Solid marks and scan dimensions retained for repeated geometric checks.
pub struct CornerCandidates {
    points: Vec<Point>,
    qualities: Vec<MarkQuality>,
    paper_level: u8,
    width: f64,
    height: f64,
}

fn quantile(hist: &[usize; 256], mut rank: usize) -> u8 {
    for (i, &count) in hist.iter().enumerate() {
        if rank < count {
            return i as u8;
        }
        rank -= count;
    }
    255
}

const WINDOW: usize = 129;
#[derive(Default)]
struct CornerScratch {
    white: Vec<bool>,
    stack: Vec<usize>,
}

fn longest_run_covering(
    len: usize,
    center: usize,
    is_dark: impl Fn(usize) -> bool,
) -> (usize, usize, usize) {
    // Bridge isolated 1px scanner dust specks while still stopping on >= 2px white gaps.
    let mut best_len = 0usize;
    let mut best_l = 0usize;
    let mut best_r = 0usize;
    let mut i = center.saturating_sub(4);
    let end_limit = (center + 5).min(len);
    while i < end_limit {
        if !is_dark(i) {
            i += 1;
            continue;
        }
        let mut start = i;
        while start > 0 {
            if is_dark(start - 1) {
                start -= 1;
            } else if start >= 2 && is_dark(start - 2) {
                start -= 2;
            } else {
                break;
            }
        }
        while i < len {
            if is_dark(i) {
                i += 1;
            } else if i + 1 < len && is_dark(i + 1) {
                i += 2;
            } else {
                break;
            }
        }
        let end = i - 1;
        let run_len = end - start + 1;
        let covers_center = start <= center.saturating_add(4) && end.saturating_add(4) >= center;
        if covers_center && run_len > best_len {
            best_len = run_len;
            best_l = start;
            best_r = end;
        }
    }
    (best_len, best_l, best_r)
}

fn inner_white_stats(
    scratch: &mut CornerScratch,
    scan: &Gray,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    solid_level: u8,
) -> (usize, f64, f64, f64) {
    if w <= 2 || h <= 2 {
        return (0, 0.0, 0.0, 255.0);
    }
    // Check interior excluding the 1px anti-aliased perimeter ring.
    let iw = w - 2;
    let ih = h - 2;
    let inner_total = iw * ih;
    let mut hist = [0usize; 256];
    let white = &mut scratch.white;
    white.resize(w * h, false);
    white.fill(false);
    let mut total_white = 0;
    for sy in 1..h - 1 {
        let offset = (y0 + sy) * scan.width() + x0;
        let row = &scan.pixels()[offset + 1..offset + w - 1];
        for (slot, &px) in white[sy * w + 1..sy * w + w - 1].iter_mut().zip(row) {
            if px < solid_level {
                hist[usize::from(px)] += 1;
            } else {
                *slot = true;
                total_white += 1;
            }
        }
    }
    let mut max_comp = 0;
    if total_white > 0 {
        let stack = &mut scratch.stack;
        for seed in w + 1..(h - 1) * w {
            if !white[seed] {
                continue;
            }
            white[seed] = false;
            stack.push(seed);
            let mut size = 0;
            while let Some(i) = stack.pop() {
                size += 1;
                for j in [
                    i - w - 1,
                    i - w,
                    i - w + 1,
                    i - 1,
                    i + 1,
                    i + w - 1,
                    i + w,
                    i + w + 1,
                ] {
                    if white[j] {
                        white[j] = false;
                        stack.push(j);
                    }
                }
            }
            max_comp = max_comp.max(size);
        }
    }
    let dark = inner_total - total_white;
    let (local_faded_ratio, inner_p75_luma) = if dark == 0 {
        (1.0, 255.0)
    } else {
        let threshold = quantile(&hist, dark / 10).saturating_add(LOCAL_FADED_DELTA);
        let faded: usize = hist[usize::from(threshold)..].iter().sum();
        (
            faded as f64 / dark as f64,
            f64::from(quantile(&hist, dark * 3 / 4)),
        )
    };

    (
        max_comp,
        (total_white as f64) / (inner_total.max(1) as f64),
        local_faded_ratio,
        inner_p75_luma,
    )
}

fn empty_quality() -> MarkQuality {
    MarkQuality {
        fill_ratio: 0.0,
        dark_area: 0,
        bbox_w: 0,
        bbox_h: 0,
        max_inner_hole: usize::MAX,
        inner_white_ratio: 1.0,
        local_faded_ratio: 1.0,
        inner_p75_luma: 255.0,
        mean_dark_luma: 255.0,
        touches_image_edge: true,
        touches_window_edge: true,
        has_split_crack: true,
    }
}

fn measure_mark_quality(
    scratch: &mut CornerScratch,
    scan: &Gray,
    center: Point,
    paper_level: u8,
) -> MarkQuality {
    let w = scan.width();
    let h = scan.height();
    if w == 0 || h == 0 || !center.x.is_finite() || !center.y.is_finite() {
        return empty_quality();
    }
    let radius = ((w.min(h) as f64) * 0.025)
        .round()
        .clamp(28.0, (WINDOW / 2) as f64) as usize;
    let cx = center.x.round().clamp(0.0, (w - 1) as f64) as usize;
    let cy = center.y.round().clamp(0.0, (h - 1) as f64) as usize;
    let x0 = cx.saturating_sub(radius);
    let y0 = cy.saturating_sub(radius);
    let x1 = cx.saturating_add(radius).min(w - 1);
    let y1 = cy.saturating_add(radius).min(h - 1);
    let win_w = x1 - x0 + 1;
    let win_h = y1 - y0 + 1;
    let mid_x = cx - x0;
    let mid_y = cy - y0;

    // Adaptive solid-ink threshold based on local darkest pixels so lightly-exposed
    // scanners (where intact marks have luma ~90-130) are not falsely rejected.
    let mut hist = [0usize; 256];
    let sx0 = cx.saturating_sub(12);
    let sx1 = cx.saturating_add(12).min(w - 1);
    let sy0 = cy.saturating_sub(12);
    let sy1 = cy.saturating_add(12).min(h - 1);
    for y in sy0..=sy1 {
        for &px in &scan.pixels()[y * w + sx0..=y * w + sx1] {
            hist[usize::from(px)] += 1;
        }
    }
    let darkest_core = f64::from(quantile(&hist, (sx1 - sx0 + 1) * (sy1 - sy0 + 1) / 8));
    let paper_f = f64::from(paper_level);
    let solid_level = (paper_f * 0.72 + darkest_core * 0.28)
        .clamp((paper_f - 80.0).max(1.0), (paper_f - 40.0).max(1.0)) as u8;

    // Measure longest dark horizontal run per row and longest dark vertical run per column
    // near the mark center so adjacent text/lines are stripped out cleanly while small
    // internal scanner pinholes (<= 5px) are bridged.
    let mut row_runs = [0usize; WINDOW];
    let mut col_runs = [0usize; WINDOW];
    let pixels = &scan.pixels()[y0 * w..(y1 + 1) * w];
    for (row, slot) in pixels.chunks_exact(w).zip(&mut row_runs) {
        let line = &row[x0..=x1];
        *slot = longest_run_covering(win_w, mid_x, |lx| line[lx] < solid_level).0;
    }
    for (lx, slot) in col_runs[..win_w].iter_mut().enumerate() {
        *slot = longest_run_covering(win_h, mid_y, |ly| pixels[ly * w + x0 + lx] < solid_level).0;
    }

    let band_y0 = mid_y.saturating_sub(10);
    let band_y1 = (mid_y + 10).min(win_h - 1);
    let band_x0 = mid_x.saturating_sub(10);
    let band_x1 = (mid_x + 10).min(win_w - 1);
    let median_valid = |slice: &[usize]| -> usize {
        let mut valid = [0usize; 21];
        let mut n = 0;
        for &v in slice {
            if v >= MIN_ABS_MARK_DIM {
                valid[n] = v;
                n += 1;
            }
        }
        let valid = &mut valid[..n];
        if valid.is_empty() {
            return 0;
        }
        valid.sort_unstable();
        valid[valid.len() / 2]
    };
    let peak_r = median_valid(&row_runs[band_y0..=band_y1]);
    let peak_c = median_valid(&col_runs[band_x0..=band_x1]);
    if peak_r < MIN_ABS_MARK_DIM || peak_c < MIN_ABS_MARK_DIM {
        return empty_quality();
    }

    let row_thresh = ((peak_r as f64) * 0.55).ceil().max(4.0) as usize;
    let col_thresh = ((peak_c as f64) * 0.55).ceil().max(4.0) as usize;

    // Anchor expansion at the valid row/col closest to the mark center.
    let seed_y = (band_y0..=band_y1)
        .filter(|&ly| row_runs[ly] >= row_thresh)
        .min_by_key(|&ly| ly.abs_diff(mid_y))
        .unwrap_or(mid_y);
    let seed_x = (band_x0..=band_x1)
        .filter(|&lx| col_runs[lx] >= col_thresh)
        .min_by_key(|&lx| lx.abs_diff(mid_x))
        .unwrap_or(mid_x);

    let mut ry0 = seed_y;
    while ry0 > 0 && row_runs[ry0 - 1] >= row_thresh {
        ry0 -= 1;
    }
    let mut ry1 = seed_y;
    while ry1 + 1 < win_h && row_runs[ry1 + 1] >= row_thresh {
        ry1 += 1;
    }
    let mut cx0 = seed_x;
    while cx0 > 0 && col_runs[cx0 - 1] >= col_thresh {
        cx0 -= 1;
    }
    let mut cx1 = seed_x;
    while cx1 + 1 < win_w && col_runs[cx1 + 1] >= col_thresh {
        cx1 += 1;
    }

    let bbox_w = cx1 - cx0 + 1;
    let bbox_h = ry1 - ry0 + 1;
    let mut dark_area = 0usize;
    let mut luma_sum = 0u64;
    let mut has_split_crack = false;
    let mut counts = [0usize; WINDOW];
    for ly in ry0..=ry1 {
        let mut row_dark = 0;
        for (&px, count) in pixels[ly * w + x0 + cx0..=ly * w + x0 + cx1]
            .iter()
            .zip(&mut counts)
        {
            if px < solid_level {
                row_dark += 1;
                *count += 1;
                luma_sum += u64::from(px);
            }
        }
        dark_area += row_dark;
        if ly > ry0 + 1 && ly + 1 < ry1 && row_dark * 2 < bbox_w {
            has_split_crack = true;
        }
    }
    if bbox_w > 4 && counts[2..bbox_w - 2].iter().any(|&n| n * 2 < bbox_h) {
        has_split_crack = true;
    }

    let fill_ratio = (dark_area as f64) / ((bbox_w * bbox_h).max(1) as f64);
    let (max_inner_hole, inner_white_ratio, local_faded_ratio, inner_p75_luma) = inner_white_stats(
        scratch,
        scan,
        x0 + cx0,
        y0 + ry0,
        bbox_w,
        bbox_h,
        solid_level,
    );

    let mean_dark_luma = if dark_area > 0 {
        (luma_sum as f64) / (dark_area as f64)
    } else {
        255.0
    };
    let touches_image_edge =
        x0 + cx0 == 0 || x0 + cx1 == w - 1 || y0 + ry0 == 0 || y0 + ry1 == h - 1;
    let touches_window_edge = (cx0 == 0 && x0 > 0)
        || (cx1 + 1 == win_w && x1 + 1 < w)
        || (ry0 == 0 && y0 > 0)
        || (ry1 + 1 == win_h && y1 + 1 < h);

    MarkQuality {
        fill_ratio,
        dark_area,
        bbox_w,
        bbox_h,
        max_inner_hole,
        inner_white_ratio,
        local_faded_ratio,
        inner_p75_luma,
        mean_dark_luma,
        touches_image_edge,
        touches_window_edge,
        has_split_crack,
    }
}

/// Evaluates full mark integrity directly on a fixed `(box_w x box_h)` box at `(bx0, by0)`.
/// Used in Stage 2 precise rescue where the reference mark dimensions are known from intact
/// sibling corners, avoiding both 1D pinhole chopping and 2D bleed into adjacent handwriting.
fn measure_fixed_box_quality(
    scratch: &mut CornerScratch,
    scan: &Gray,
    bx0: usize,
    by0: usize,
    box_w: usize,
    box_h: usize,
    paper_level: u8,
) -> MarkQuality {
    let w = scan.width();
    let h = scan.height();
    if box_w < MIN_ABS_MARK_DIM
        || box_h < MIN_ABS_MARK_DIM
        || box_w > WINDOW
        || box_h > WINDOW
        || bx0 + box_w > w
        || by0 + box_h > h
    {
        return empty_quality();
    }

    let mut hist = [0usize; 256];
    for y in by0..by0 + box_h {
        for &px in &scan.pixels()[y * w + bx0..y * w + bx0 + box_w] {
            hist[usize::from(px)] += 1;
        }
    }
    let darkest_core = f64::from(quantile(&hist, (box_w * box_h) / 8));
    let paper_f = f64::from(paper_level);
    let solid_level = (paper_f * 0.72 + darkest_core * 0.28)
        .clamp((paper_f - 80.0).max(1.0), (paper_f - 40.0).max(1.0)) as u8;

    let mut dark_area = 0usize;
    let mut luma_sum = 0u64;
    let mut has_split_crack = false;
    let mut counts = [0usize; WINDOW];
    for ly in 0..box_h {
        let mut row_dark = 0usize;
        for (&px, count) in scan.pixels()[(by0 + ly) * w + bx0..(by0 + ly) * w + bx0 + box_w]
            .iter()
            .zip(&mut counts[..box_w])
        {
            if px < solid_level {
                row_dark += 1;
                *count += 1;
                luma_sum += u64::from(px);
            }
        }
        dark_area += row_dark;
        if ly > 1 && ly + 2 < box_h && row_dark * 2 < box_w {
            has_split_crack = true;
        }
    }
    if box_w > 4 && counts[2..box_w - 2].iter().any(|&n| n * 2 < box_h) {
        has_split_crack = true;
    }

    let fill_ratio = (dark_area as f64) / ((box_w * box_h).max(1) as f64);
    let (max_inner_hole, inner_white_ratio, local_faded_ratio, inner_p75_luma) =
        inner_white_stats(scratch, scan, bx0, by0, box_w, box_h, solid_level);
    let mean_dark_luma = if dark_area > 0 {
        (luma_sum as f64) / (dark_area as f64)
    } else {
        255.0
    };
    let touches_image_edge = bx0 == 0 || bx0 + box_w == w || by0 == 0 || by0 + box_h == h;

    // Verify the fixed box is an isolated mark rather than a slice of a giant
    // black folded corner or scanner border by checking a 4px ring outside it.
    let pad = 5usize;
    let ox0 = bx0.saturating_sub(pad);
    let oy0 = by0.saturating_sub(pad);
    let ox1 = (bx0 + box_w + pad).min(w);
    let oy1 = (by0 + box_h + pad).min(h);
    let mut ring_total = 0usize;
    let mut ring_dark = 0usize;
    for y in oy0..oy1 {
        let in_y = y >= by0.saturating_sub(1) && y < (by0 + box_h + 1).min(h);
        let row = &scan.pixels()[y * w..y * w + ox1];
        for (x, &px) in row.iter().enumerate().skip(ox0) {
            if in_y && x >= bx0.saturating_sub(1) && x < (bx0 + box_w + 1).min(w) {
                continue;
            }
            ring_total += 1;
            if px < solid_level {
                ring_dark += 1;
            }
        }
    }
    let touches_window_edge = ring_total > 0 && ring_dark * 100 > ring_total * 55;

    MarkQuality {
        fill_ratio,
        dark_area,
        bbox_w: box_w,
        bbox_h: box_h,
        max_inner_hole,
        inner_white_ratio,
        local_faded_ratio,
        inner_p75_luma,
        mean_dark_luma,
        touches_image_edge,
        touches_window_edge,
        has_split_crack,
    }
}

/// Local 2D integral-image template search around a predicted or suspect corner.
/// Finds the `(ref_w x ref_h)` box with highest dark pixel count within `+-search px`
/// of `pred`, returning `(top_left_x, top_left_y, center)` if fill >= 0.65.
fn locate_mark_near_prediction(
    scan: &Gray,
    pred: Point,
    ref_w: usize,
    ref_h: usize,
    paper_level: u8,
    search: usize,
) -> Option<(usize, usize, Point)> {
    let w = scan.width();
    let h = scan.height();
    if ref_w < MIN_ABS_MARK_DIM
        || ref_h < MIN_ABS_MARK_DIM
        || w < ref_w
        || h < ref_h
        || !pred.x.is_finite()
        || !pred.y.is_finite()
    {
        return None;
    }
    let cx = pred.x.round().clamp(0.0, (w - 1) as f64) as usize;
    let cy = pred.y.round().clamp(0.0, (h - 1) as f64) as usize;
    let half_w = ref_w / 2;
    let half_h = ref_h / 2;
    let x0 = cx.saturating_sub(search + half_w);
    let y0 = cy.saturating_sub(search + half_h);
    let x1 = cx.saturating_add(search + ref_w - half_w).min(w);
    let y1 = cy.saturating_add(search + ref_h - half_h).min(h);
    let sw = x1.saturating_sub(x0);
    let sh = y1.saturating_sub(y0);
    if sw < ref_w || sh < ref_h {
        return None;
    }

    let ink_level = paper_level.saturating_sub(42).max(1);
    let stride = sw + 1;
    let mut ii = vec![0u32; stride * (sh + 1)];
    for sy in 0..sh {
        let src = &scan.pixels()[(y0 + sy) * w + x0..(y0 + sy) * w + x1];
        let (before, after) = ii.split_at_mut((sy + 1) * stride);
        let prev = &before[sy * stride + 1..];
        let cur = &mut after[1..stride];
        let mut row_sum = 0u32;
        for ((out, &above), &px) in cur.iter_mut().zip(prev).zip(src) {
            row_sum += u32::from(px < ink_level);
            *out = above + row_sum;
        }
    }

    let mut best_sum = 0u32;
    let mut best_bx = 0usize;
    let mut best_by = 0usize;
    for by in 0..=(sh - ref_h) {
        let top = &ii[by * stride..];
        let bot = &ii[(by + ref_h) * stride..];
        for bx in 0..=(sw - ref_w) {
            let s = (bot[bx + ref_w] + top[bx]) - (top[bx + ref_w] + bot[bx]);
            if s > best_sum {
                best_sum = s;
                best_bx = bx;
                best_by = by;
            }
        }
    }

    let area = (ref_w * ref_h) as u32;
    if best_sum * 100 < area * 65 {
        return None;
    }
    let abs_x0 = x0 + best_bx;
    let abs_y0 = y0 + best_by;
    Some((
        abs_x0,
        abs_y0,
        Point::new(
            abs_x0 as f64 + (ref_w as f64) * 0.5,
            abs_y0 as f64 + (ref_h as f64) * 0.5,
        ),
    ))
}

fn upsert_rescued_candidate(candidates: &mut CornerCandidates, best_pt: Point, q: MarkQuality) {
    if let Some(existing_idx) = candidates
        .points
        .iter()
        .position(|p| p.distance(best_pt) < 20.0)
    {
        if !passes_intrinsic_checks(candidates.qualities[existing_idx], candidates.paper_level)
            || q.dark_area > candidates.qualities[existing_idx].dark_area
        {
            candidates.points[existing_idx] = best_pt;
            candidates.qualities[existing_idx] = q;
        }
    } else {
        candidates.points.push(best_pt);
        candidates.qualities.push(q);
    }
}

fn try_rescue_single_corner(
    candidates: &mut CornerCandidates,
    res: &CornerCheckResult,
    scan: &Gray,
    scratch: &mut CornerScratch,
) {
    let Some(expected) = res.expected_missing.first() else {
        return;
    };
    let ref_q = res
        .detected
        .iter()
        .filter_map(|mark| quality_for_point(candidates, mark.point))
        .max_by_key(|q| q.dark_area);
    let Some(ref_q) = ref_q else {
        return;
    };
    let (ref_w, ref_h) = (ref_q.bbox_w, ref_q.bbox_h);
    let Some((bx0, by0, best_pt)) = locate_mark_near_prediction(
        scan,
        expected.point,
        ref_w,
        ref_h,
        candidates.paper_level,
        32,
    ) else {
        return;
    };
    let q = measure_fixed_box_quality(
        scratch,
        scan,
        bx0,
        by0,
        ref_w,
        ref_h,
        candidates.paper_level,
    );
    if !passes_intrinsic_checks(q, candidates.paper_level) {
        return;
    }
    upsert_rescued_candidate(candidates, best_pt, q);
}

/// When a 4-corner rectangle was matched geometrically but 1+ corners failed Stage 1's
/// integrity checks (including 1D pinhole-chopped marks that passed intrinsic checks
/// individually but failed relative area/width/height), re-evaluate those suspect
/// corners using the largest intact sibling corner's exact `(ref_w x ref_h)` box.
fn try_rescue_quad_corners(
    candidates: &mut CornerCandidates,
    scan: &Gray,
    scratch: &mut CornerScratch,
) -> bool {
    let (w, h) = (candidates.width, candidates.height);
    let min_span = CornerCheckOptions::default().min_span_ratio;
    let accepts = |quad| {
        let (_, x, y) = layout(quad, false);
        x >= w * min_span && y >= h * min_span
    };
    let Some((_, quad)) = match_rectangle(&candidates.points, 0.0, 0.0, accepts) else {
        return false;
    };
    let ref_q = quad
        .iter()
        .filter_map(|&pt| quality_for_point(candidates, pt))
        .filter(|&q| passes_intrinsic_checks(q, candidates.paper_level))
        .max_by_key(|q| q.dark_area);
    let Some(ref_q) = ref_q else {
        return false;
    };
    let (ref_w, ref_h) = (ref_q.bbox_w, ref_q.bbox_h);
    let (ref_area, ref_wf, ref_hf) = (ref_q.dark_area as f64, ref_w as f64, ref_h as f64);

    let mut rescued_any = false;
    for &pt in &quad {
        let already_full_size = quality_for_point(candidates, pt).is_some_and(|q| {
            passes_intrinsic_checks(q, candidates.paper_level)
                && (q.dark_area as f64) >= ref_area * MIN_RELATIVE_AREA_RATIO
                && (q.bbox_w as f64) >= ref_wf * MIN_RELATIVE_DIM_RATIO
                && (q.bbox_h as f64) >= ref_hf * MIN_RELATIVE_DIM_RATIO
        });
        if already_full_size {
            continue;
        }
        if let Some((bx0, by0, best_pt)) =
            locate_mark_near_prediction(scan, pt, ref_w, ref_h, candidates.paper_level, 16)
        {
            let q = measure_fixed_box_quality(
                scratch,
                scan,
                bx0,
                by0,
                ref_w,
                ref_h,
                candidates.paper_level,
            );
            if passes_intrinsic_checks(q, candidates.paper_level) {
                upsert_rescued_candidate(candidates, best_pt, q);
                rescued_any = true;
            }
        }
    }
    rescued_any
}

/// Extracts registration mark candidates without retaining image pixels.
///
/// Uses a two-stage Fast -> Precise pipeline:
/// 1. Fast pass (`detect_solid_marks` + 1D run-length quality check): if all 4 corners
///    form an intact rectangle, returns immediately with zero extra cost.
/// 2. Precise rescue pass (only when the fast pass reports missing corners):
///    re-evaluates pinhole-chopped corners with sibling-guided 2D fixed-box matching,
///    and on `MultiCornerMissing` runs relaxed corner-band candidate search.
pub fn extract_corner_candidates(scan: &Gray) -> CornerCandidates {
    let paper_level = estimate_paper_level(scan);
    let points = detect_solid_marks(scan, paper_level);
    let mut scratch = CornerScratch::default();
    let qualities = points
        .iter()
        .map(|&p| measure_mark_quality(&mut scratch, scan, p, paper_level))
        .collect();
    let mut candidates = CornerCandidates {
        points,
        qualities,
        paper_level,
        width: scan.width() as f64,
        height: scan.height() as f64,
    };

    let fast = check_corner_candidates(&candidates, CornerCheckOptions::default());
    if fast.status == CornerCheckStatus::Ok {
        return candidates;
    }

    let mut current = fast;
    if current.status == CornerCheckStatus::MultiCornerMissing {
        if try_rescue_quad_corners(&mut candidates, scan, &mut scratch) {
            current = check_corner_candidates(&candidates, CornerCheckOptions::default());
            if current.status == CornerCheckStatus::Ok {
                return candidates;
            }
        }
        if current.status == CornerCheckStatus::MultiCornerMissing {
            let precise_points = detect_solid_marks_precise(scan, paper_level);
            let mut added = false;
            for pt in precise_points {
                if candidates.points.iter().all(|p| p.distance(pt) >= 12.0) {
                    let q = measure_mark_quality(&mut scratch, scan, pt, paper_level);
                    candidates.points.push(pt);
                    candidates.qualities.push(q);
                    added = true;
                }
            }
            if added {
                let _ = try_rescue_quad_corners(&mut candidates, scan, &mut scratch);
                current = check_corner_candidates(&candidates, CornerCheckOptions::default());
                if current.status == CornerCheckStatus::Ok {
                    return candidates;
                }
            }
        }
    }

    if current.status == CornerCheckStatus::SingleCornerMissing {
        try_rescue_single_corner(&mut candidates, &current, scan, &mut scratch);
    }

    candidates
}

impl CornerCheckOptions {
    fn normalized(mut self) -> Self {
        self.expected_span = self
            .expected_span
            .filter(|&(w, h)| w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0);
        if !self.span_tolerance.is_finite() || self.span_tolerance < 0.0 {
            self.span_tolerance = Self::default().span_tolerance;
        }
        self.min_span_ratio = if self.min_span_ratio.is_finite() {
            self.min_span_ratio.clamp(0.0, 1.0)
        } else {
            Self::default().min_span_ratio
        };
        self
    }
}

/// Detects and checks registration marks in a grayscale scan.
pub fn check_corners(scan: &Gray, options: CornerCheckOptions) -> CornerCheckResult {
    check_corner_candidates(&extract_corner_candidates(scan), options)
}

fn predict_missing_corner(points: &[(Point, bool); 4], missing_idx: usize) -> Point {
    let p = |i: usize| points[i].0;
    match missing_idx {
        0 => Point::new(p(1).x + p(2).x - p(3).x, p(1).y + p(2).y - p(3).y),
        1 => Point::new(p(0).x + p(3).x - p(2).x, p(0).y + p(3).y - p(2).y),
        2 => Point::new(p(0).x + p(3).x - p(1).x, p(0).y + p(3).y - p(1).y),
        _ => Point::new(p(1).x + p(2).x - p(0).x, p(1).y + p(2).y - p(0).y),
    }
}

fn quality_for_point(scan: &CornerCandidates, point: Point) -> Option<MarkQuality> {
    scan.points
        .iter()
        .position(|p| p.distance(point) < 1e-6)
        .and_then(|idx| scan.qualities.get(idx).copied())
}

fn passes_intrinsic_checks(q: MarkQuality, paper_level: u8) -> bool {
    let inner_area = q.bbox_w.saturating_sub(2) * q.bbox_h.saturating_sub(2);
    let max_allowed_hole = MAX_INNER_HOLE_PIXELS.max((inner_area * 6) / 100);
    q.bbox_w >= MIN_ABS_MARK_DIM
        && q.bbox_h >= MIN_ABS_MARK_DIM
        && q.dark_area >= MIN_ABS_MARK_AREA
        && q.fill_ratio >= MIN_MARK_FILL_RATIO
        && q.max_inner_hole <= max_allowed_hole
        && q.inner_white_ratio <= MAX_INNER_WHITE_RATIO
        && q.local_faded_ratio <= MAX_LOCAL_FADED_RATIO
        && !q.has_split_crack
        && !q.touches_image_edge
        && !q.touches_window_edge
        && (f64::from(paper_level) - q.mean_dark_luma) >= MIN_CONTRAST_BELOW_PAPER
}

fn apply_integrity_checks(
    scan: &CornerCandidates,
    points: &mut [(Point, bool); 4],
) -> (CornerCheckStatus, f64, f64) {
    let mut qualities = [None; 4];
    let mut valid_qualities = Vec::with_capacity(4);
    let mut darkest_luma = f64::INFINITY;
    let mut min_inner_p75_luma = f64::INFINITY;

    for (i, &(point, is_missing)) in points.iter().enumerate() {
        if is_missing {
            continue;
        }
        if let Some(q) = quality_for_point(scan, point) {
            qualities[i] = Some(q);
            if passes_intrinsic_checks(q, scan.paper_level) {
                valid_qualities.push(q);
                darkest_luma = darkest_luma.min(q.mean_dark_luma);
                min_inner_p75_luma = min_inner_p75_luma.min(q.inner_p75_luma);
            }
        }
    }

    // Use the largest intrinsically valid corner as the reference benchmark (so 2-3
    // simultaneously clipped marks cannot lower the bar and hide behind a median).
    let ref_mark = valid_qualities.iter().copied().max_by_key(|q| q.dark_area);
    let (ref_area, ref_w, ref_h) = ref_mark.map_or((0.0, 0.0, 0.0), |q| {
        (q.dark_area as f64, q.bbox_w as f64, q.bbox_h as f64)
    });

    let mut missing_indices = Vec::with_capacity(4);
    for (i, (_, is_missing)) in points.iter_mut().enumerate() {
        if *is_missing {
            missing_indices.push(i);
            continue;
        }
        let intact = ref_mark.is_some()
            && qualities[i].is_some_and(|q| {
                passes_intrinsic_checks(q, scan.paper_level)
                    && (q.dark_area as f64) >= ref_area * MIN_RELATIVE_AREA_RATIO
                    && (q.bbox_w as f64) >= ref_w * MIN_RELATIVE_DIM_RATIO
                    && (q.bbox_h as f64) >= ref_h * MIN_RELATIVE_DIM_RATIO
                    && (q.mean_dark_luma - darkest_luma) <= MAX_LUMA_DELTA_FROM_DARKEST
                    && (q.inner_p75_luma - min_inner_p75_luma) <= MAX_LUMA_DELTA_FROM_DARKEST
            });
        if !intact {
            *is_missing = true;
            missing_indices.push(i);
        }
    }

    if missing_indices.len() == 1 {
        let miss = missing_indices[0];
        points[miss].0 = predict_missing_corner(points, miss);
    }

    let [tl, tr, bl, br] = points.map(|(p, _)| p);
    let span_w = (tl.distance(tr) + bl.distance(br)) * 0.5;
    let span_h = (tl.distance(bl) + tr.distance(br)) * 0.5;
    let status = match missing_indices.len() {
        0 => CornerCheckStatus::Ok,
        1 => CornerCheckStatus::SingleCornerMissing,
        _ => CornerCheckStatus::MultiCornerMissing,
    };
    (status, span_w, span_h)
}

/// Checks cached candidates without decoding or scanning the image again.
pub fn check_corner_candidates(
    scan: &CornerCandidates,
    options: CornerCheckOptions,
) -> CornerCheckResult {
    let options = options.normalized();
    let candidates = &scan.points;
    let (w, h) = (scan.width, scan.height);
    let accepts = |quad| {
        let (_, x, y) = layout(quad, false);
        if let Some((a, b)) = options.expected_span {
            let near =
                |v: f64, expected: f64| (v - expected).abs() <= expected * options.span_tolerance;
            (near(x, a) && near(y, b)) || (near(x, b) && near(y, a))
        } else {
            x >= w * options.min_span_ratio && y >= h * options.min_span_ratio
        }
    };
    let mut result = CornerCheckResult {
        status: CornerCheckStatus::MultiCornerMissing,
        detected: Vec::new(),
        missing_corners: Vec::new(),
        expected_missing: Vec::new(),
        span_w: None,
        span_h: None,
        candidates_count: candidates.len(),
    };
    let best_4 = match_rectangle(candidates, 0.0, 0.0, accepts);
    let best_3 = if options.expected_span.is_none() || best_4.is_none() {
        let min_area = best_4.as_ref().map_or(0.0, |(area, _)| area * 1.25);
        match_triple(candidates, w, h, 0.0, min_area, accepts)
    } else {
        None
    };
    let (quad, inferred) = if let Some((_, q)) = best_3 {
        (q, true)
    } else if let Some((_, q)) = best_4 {
        (q, false)
    } else {
        return result;
    };
    let (mut points, _, _) = layout(quad, inferred);
    let (status, x, y) = apply_integrity_checks(scan, &mut points);
    result.status = status;
    if status == CornerCheckStatus::MultiCornerMissing {
        return result;
    }
    result.span_w = Some(x);
    result.span_h = Some(y);
    use CornerSlot::{BottomLeft, BottomRight, TopLeft, TopRight};
    for (slot, (point, is_missing)) in [TopLeft, TopRight, BottomLeft, BottomRight]
        .into_iter()
        .zip(points)
    {
        let mark = CornerPoint { slot, point };
        if is_missing {
            result.missing_corners.push(slot);
            result.expected_missing.push(mark);
        } else {
            result.detected.push(mark);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_constraints_fall_back_or_clamp() {
        for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, 0.0] {
            for span in [(v, 100.), (100., v)] {
                let options = CornerCheckOptions {
                    expected_span: Some(span),
                    span_tolerance: v,
                    min_span_ratio: v,
                }
                .normalized();
                assert_eq!(options.expected_span, None);
                assert_eq!(options.span_tolerance, if v == 0.0 { 0.0 } else { 0.08 });
                assert_eq!(
                    options.min_span_ratio,
                    if v.is_finite() { 0.0 } else { 0.45 }
                );
            }
        }
        assert_eq!(
            CornerCheckOptions {
                min_span_ratio: 1.5,
                ..Default::default()
            }
            .normalized()
            .min_span_ratio,
            1.0
        );
    }

    #[test]
    fn detects_corner_marks_close_to_image_edges() {
        let (w, h) = (1000usize, 1400usize);
        let mut pixels = vec![255u8; w * h];
        // Place the top-right mark only 10 px from the top edge (inside the old 28 px blind zone).
        for (x0, y0) in [(40usize, 26usize), (930, 10), (40, 1340), (930, 1340)] {
            for y in y0..y0 + 18 {
                for x in x0..x0 + 28 {
                    pixels[y * w + x] = 0;
                }
            }
        }
        let scan = Gray::new(w, h, pixels).unwrap();
        let result = check_corners(&scan, CornerCheckOptions::default());
        assert_eq!(result.status, CornerCheckStatus::Ok);
        assert_eq!(result.detected.len(), 4);
        assert!(result.missing_corners.is_empty());
    }

    #[test]
    fn flags_damaged_or_hollow_corner_mark_as_missing() {
        let make_sheet = |damage: &dyn Fn(&mut [u8], usize)| -> Gray {
            let (w, h) = (1000usize, 1400usize);
            let mut pixels = vec![255u8; w * h];
            for (x0, y0) in [(60usize, 60usize), (910, 60), (60, 1320), (910, 1320)] {
                for y in y0..y0 + 18 {
                    for x in x0..x0 + 28 {
                        pixels[y * w + x] = 0;
                    }
                }
            }
            damage(&mut pixels, w);
            Gray::new(w, h, pixels).unwrap()
        };

        // 1. 6x6 internal hole inside TL mark (still yields 4 coarse candidates)
        let inner_hole = make_sheet(&|px, w| {
            for y in 66..72 {
                for x in 71..77 {
                    px[y * w + x] = 255;
                }
            }
        });
        let r = check_corners(&inner_hole, CornerCheckOptions::default());
        assert_eq!(r.candidates_count, 4);
        assert_eq!(r.status, CornerCheckStatus::SingleCornerMissing);
        assert_eq!(r.missing_corners, vec![CornerSlot::TopLeft]);

        // 2. 2px vertical crack splitting TL mark
        let cracked = make_sheet(&|px, w| {
            for y in 60..78 {
                px[y * w + 73] = 255;
                px[y * w + 74] = 255;
            }
        });
        let r = check_corners(&cracked, CornerCheckOptions::default());
        assert_eq!(r.status, CornerCheckStatus::SingleCornerMissing);
        assert_eq!(r.missing_corners, vec![CornerSlot::TopLeft]);

        // 3. Edge clip of 7 columns on TL mark + expected_missing re-predicted geometrically
        let clipped = make_sheet(&|px, w| {
            for y in 60..78 {
                for x in 81..88 {
                    px[y * w + x] = 255;
                }
            }
        });
        let r = check_corners(&clipped, CornerCheckOptions::default());
        assert_eq!(r.status, CornerCheckStatus::SingleCornerMissing);
        assert_eq!(r.missing_corners, vec![CornerSlot::TopLeft]);
        assert!((r.expected_missing[0].point.x - 74.0).abs() < 2.0);

        // 4. Faint/gray TL mark (faded to 150 while others are pure black)
        let faded = make_sheet(&|px, w| {
            for y in 60..78 {
                for x in 60..88 {
                    px[y * w + x] = 150;
                }
            }
        });
        let r = check_corners(&faded, CornerCheckOptions::default());
        assert_eq!(r.status, CornerCheckStatus::SingleCornerMissing);
        assert_eq!(r.missing_corners, vec![CornerSlot::TopLeft]);

        // 5. Three clipped marks + one intact mark must escalate to MultiCornerMissing
        let three_clipped = make_sheet(&|px, w| {
            for (x0, y0) in [(60usize, 60usize), (910, 60), (60, 1320)] {
                for y in y0..y0 + 18 {
                    for x in x0 + 21..x0 + 28 {
                        px[y * w + x] = 255;
                    }
                }
            }
        });
        let r = check_corners(&three_clipped, CornerCheckOptions::default());
        assert_eq!(r.status, CornerCheckStatus::MultiCornerMissing);

        // 6. Mark touching scan image boundary (y=0) must be flagged as clipped
        let edge_touch = {
            let (w, h) = (1000usize, 1400usize);
            let mut pixels = vec![255u8; w * h];
            for (x0, y0) in [(60usize, 0usize), (910, 2), (60, 1320), (910, 1320)] {
                for y in y0..y0 + 18 {
                    for x in x0..x0 + 28 {
                        pixels[y * w + x] = 0;
                    }
                }
            }
            Gray::new(w, h, pixels).unwrap()
        };
        let r = check_corners(&edge_touch, CornerCheckOptions::default());
        assert_eq!(r.status, CornerCheckStatus::SingleCornerMissing);
        assert_eq!(r.missing_corners, vec![CornerSlot::TopLeft]);

        // 7. Local 10x10 faded gray patch (luma=150) inside pure-black TL mark
        let local_faded = make_sheet(&|px, w| {
            for y in 64..74 {
                for x in 69..79 {
                    px[y * w + x] = 150;
                }
            }
        });
        let r = check_corners(&local_faded, CornerCheckOptions::default());
        assert_eq!(r.status, CornerCheckStatus::SingleCornerMissing);
        assert_eq!(r.missing_corners, vec![CornerSlot::TopLeft]);

        // 8. Isolated 1px scanner dust speck and uniform lightly-exposed scan (luma=110) must stay Ok
        let dust_and_light = make_sheet(&|px, w| {
            for p in px.iter_mut() {
                if *p == 0 {
                    *p = 110;
                }
            }
            px[69 * w + 85] = 240;
            for (x0, y0) in [(60usize, 60usize), (910, 60)] {
                for x in (x0 + 6..x0 + 18).step_by(2) {
                    px[y0 * w + x] = 255;
                }
            }
        });
        let r = check_corners(&dust_and_light, CornerCheckOptions::default());
        assert_eq!(r.status, CornerCheckStatus::Ok);

        // 9. Small 3x4 white scanner pinhole inside intact 28x18 marks (both single and dual
        // corners) must be rescued by Stage 2 fixed-box verification and stay Ok.
        let pinhole_dual = make_sheet(&|px, w| {
            for (x0, y0) in [(60usize, 60usize), (910, 1320)] {
                for y in y0 + 7..y0 + 10 {
                    for x in x0 + 12..x0 + 16 {
                        px[y * w + x] = 255;
                    }
                }
            }
        });
        let r = check_corners(&pinhole_dual, CornerCheckOptions::default());
        assert_eq!(r.status, CornerCheckStatus::Ok);
        assert_eq!(r.detected.len(), 4);
    }
}
