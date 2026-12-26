use crate::rectify::{detect_solid_marks, match_rectangle, match_triple};
use crate::{Gray, Point};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const MIN_MARK_FILL_RATIO: f64 = 0.92;
const MAX_INNER_HOLE_PIXELS: usize = 2;
const MAX_INNER_WHITE_RATIO: f64 = 0.02;
const MAX_LOCAL_FADED_RATIO: f64 = 0.08;
const LOCAL_FADED_DELTA: u8 = 55;
const MIN_RELATIVE_AREA_RATIO: f64 = 0.90;
const MIN_RELATIVE_DIM_RATIO: f64 = 0.88;
const MIN_ABS_MARK_DIM: usize = 10;
const MIN_ABS_MARK_AREA: usize = 120;
const MIN_CONTRAST_BELOW_PAPER: f64 = 110.0;
const MAX_LUMA_DELTA_FROM_DARKEST: f64 = 45.0;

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
    has_edge_notch: bool,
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

fn estimate_paper_level(scan: &Gray) -> u8 {
    let pixels = scan.pixels();
    let mut hist = [0usize; 256];
    let mut sample_count = 0usize;
    let mut idx = 0usize;
    while idx < pixels.len() {
        hist[usize::from(pixels[idx])] += 1;
        idx += 13;
        sample_count += 1;
    }
    let target_rank = sample_count * 9 / 10;
    let mut acc = 0usize;
    for (val, &count) in hist.iter().enumerate() {
        acc += count;
        if acc > target_rank {
            return (val as u8).max(1);
        }
    }
    200
}

fn longest_run_covering(
    len: usize,
    center: usize,
    is_dark: impl Fn(usize) -> bool,
) -> (usize, usize, usize) {
    let mut best_len = 0usize;
    let mut best_l = 0usize;
    let mut best_r = 0usize;
    let mut i = 0usize;
    while i < len {
        if !is_dark(i) {
            i += 1;
            continue;
        }
        let start = i;
        while i < len && is_dark(i) {
            i += 1;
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
    let mut visited = vec![false; inner_total];
    let mut queue = VecDeque::new();
    let mut max_comp = 0usize;
    let mut total_white = 0usize;
    let mut dark_lumas = Vec::with_capacity(inner_total);

    for sy in 0..ih {
        for sx in 0..iw {
            let px = scan.get(x0 + 1 + sx, y0 + 1 + sy);
            if px < solid_level {
                dark_lumas.push(px);
                continue;
            }
            total_white += 1;
            let sidx = sy * iw + sx;
            if visited[sidx] {
                continue;
            }
            visited[sidx] = true;
            queue.push_back((sx, sy));
            let mut size = 0usize;
            while let Some((lx, ly)) = queue.pop_front() {
                size += 1;
                let nx0 = lx.saturating_sub(1);
                let nx1 = (lx + 1).min(iw - 1);
                let ny0 = ly.saturating_sub(1);
                let ny1 = (ly + 1).min(ih - 1);
                for ny in ny0..=ny1 {
                    for nx in nx0..=nx1 {
                        let nidx = ny * iw + nx;
                        if !visited[nidx] && scan.get(x0 + 1 + nx, y0 + 1 + ny) >= solid_level {
                            visited[nidx] = true;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }
            max_comp = max_comp.max(size);
        }
    }

    let (local_faded_ratio, inner_p75_luma) = if dark_lumas.is_empty() {
        (1.0, 255.0)
    } else {
        dark_lumas.sort_unstable();
        let ref_dark = dark_lumas[dark_lumas.len() / 10];
        let p75 = f64::from(dark_lumas[(dark_lumas.len() * 3) / 4]);
        let faded_thresh = ref_dark.saturating_add(LOCAL_FADED_DELTA);
        let faded = dark_lumas.iter().filter(|&&v| v >= faded_thresh).count();
        ((faded as f64) / (dark_lumas.len() as f64), p75)
    };

    (
        max_comp,
        (total_white as f64) / (inner_total.max(1) as f64),
        local_faded_ratio,
        inner_p75_luma,
    )
}

fn has_perimeter_white_notch(
    scan: &Gray,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    paper_white_thresh: u8,
) -> bool {
    let max_run = |len: usize, is_white: &dyn Fn(usize) -> bool| -> usize {
        let mut best = 0usize;
        let mut cur = 0usize;
        for i in 0..len {
            if is_white(i) {
                cur += 1;
                best = best.max(cur);
            } else {
                cur = 0;
            }
        }
        best
    };
    let max_w_notch = (w / 4).max(4);
    let max_h_notch = (h / 4).max(4);
    let top = max_run(w, &|lx| scan.get(x0 + lx, y0) >= paper_white_thresh);
    let bottom = max_run(w, &|lx| scan.get(x0 + lx, y0 + h - 1) >= paper_white_thresh);
    let left = max_run(h, &|ly| scan.get(x0, y0 + ly) >= paper_white_thresh);
    let right = max_run(h, &|ly| scan.get(x0 + w - 1, y0 + ly) >= paper_white_thresh);
    top > max_w_notch || bottom > max_w_notch || left > max_h_notch || right > max_h_notch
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
        has_edge_notch: true,
        mean_dark_luma: 255.0,
        touches_image_edge: true,
        touches_window_edge: true,
        has_split_crack: true,
    }
}

fn measure_mark_quality(scan: &Gray, center: Point, paper_level: u8, solid_level: u8) -> MarkQuality {
    let w = scan.width();
    let h = scan.height();
    if w == 0 || h == 0 || !center.x.is_finite() || !center.y.is_finite() {
        return empty_quality();
    }
    let radius = ((w.min(h) as f64) * 0.025).round().clamp(28.0, 64.0) as usize;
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

    // Measure longest dark horizontal run per row and longest dark vertical run per column
    // near the mark center so adjacent text/lines are stripped out cleanly.
    let mut row_runs = vec![0usize; win_h];
    let mut col_runs = vec![0usize; win_w];
    for (ly, slot) in row_runs.iter_mut().enumerate() {
        let (run, _, _) = longest_run_covering(win_w, mid_x, |lx| {
            scan.get(x0 + lx, y0 + ly) < solid_level
        });
        *slot = run;
    }
    for (lx, slot) in col_runs.iter_mut().enumerate() {
        let (run, _, _) = longest_run_covering(win_h, mid_y, |ly| {
            scan.get(x0 + lx, y0 + ly) < solid_level
        });
        *slot = run;
    }

    let band_y0 = mid_y.saturating_sub(10);
    let band_y1 = (mid_y + 10).min(win_h - 1);
    let band_x0 = mid_x.saturating_sub(10);
    let band_x1 = (mid_x + 10).min(win_w - 1);
    let median_valid = |slice: &[usize]| -> usize {
        let mut valid: Vec<usize> = slice
            .iter()
            .copied()
            .filter(|&v| v >= MIN_ABS_MARK_DIM)
            .collect();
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
    for ly in ry0..=ry1 {
        let mut row_dark = 0usize;
        for lx in cx0..=cx1 {
            let px = scan.get(x0 + lx, y0 + ly);
            if px < solid_level {
                dark_area += 1;
                row_dark += 1;
                luma_sum += u64::from(px);
            }
        }
        if ly > ry0 + 1 && ly + 1 < ry1 && row_dark * 100 < bbox_w * 70 {
            has_split_crack = true;
        }
    }
    for lx in cx0..=cx1 {
        if lx <= cx0 + 1 || lx + 1 >= cx1 {
            continue;
        }
        let mut col_dark = 0usize;
        for ly in ry0..=ry1 {
            if scan.get(x0 + lx, y0 + ly) < solid_level {
                col_dark += 1;
            }
        }
        if col_dark * 100 < bbox_h * 70 {
            has_split_crack = true;
        }
    }

    // Also check immediately outside each side (1..=3 px gap) for an aligned solid dark
    // sliver separated by a thin 1-2 px crack that caused bbox expansion to stop early.
    // Using contiguous run length avoids mistaking nearby printed text lines for a sliver.
    let aligned_col_run = |lx: usize| -> usize {
        let mut best = 0usize;
        let mut cur = 0usize;
        for ly in ry0..=ry1 {
            if scan.get(x0 + lx, y0 + ly) < solid_level {
                cur += 1;
                best = best.max(cur);
            } else {
                cur = 0;
            }
        }
        best
    };
    let aligned_row_run = |ly: usize| -> usize {
        let mut best = 0usize;
        let mut cur = 0usize;
        for lx in cx0..=cx1 {
            if scan.get(x0 + lx, y0 + ly) < solid_level {
                cur += 1;
                best = best.max(cur);
            } else {
                cur = 0;
            }
        }
        best
    };
    // Check immediately outside each stopped boundary (1..=3 px) for an aligned solid dark
    // sliver separated by a crack or off-center hole that halted expansion (no gap between
    // expansion threshold and sliver trigger).
    let min_col_sliver = (bbox_h * 70).div_ceil(100);
    let min_row_sliver = (bbox_w * 70).div_ceil(100);
    if cx0 >= 2
        && aligned_col_run(cx0 - 1) * 100 < bbox_h * 55
        && (2..=3).any(|d| cx0 >= d && aligned_col_run(cx0 - d) >= min_col_sliver)
    {
        has_split_crack = true;
    }
    if cx1 + 2 < win_w
        && aligned_col_run(cx1 + 1) * 100 < bbox_h * 55
        && (2..=3).any(|d| cx1 + d < win_w && aligned_col_run(cx1 + d) >= min_col_sliver)
    {
        has_split_crack = true;
    }
    if ry0 >= 2
        && aligned_row_run(ry0 - 1) * 100 < bbox_w * 55
        && (2..=3).any(|d| ry0 >= d && aligned_row_run(ry0 - d) >= min_row_sliver)
    {
        has_split_crack = true;
    }
    if ry1 + 2 < win_h
        && aligned_row_run(ry1 + 1) * 100 < bbox_w * 55
        && (2..=3).any(|d| ry1 + d < win_h && aligned_row_run(ry1 + d) >= min_row_sliver)
    {
        has_split_crack = true;
    }

    let fill_ratio = (dark_area as f64) / ((bbox_w * bbox_h).max(1) as f64);
    let (max_inner_hole, inner_white_ratio, local_faded_ratio, inner_p75_luma) =
        inner_white_stats(scan, x0 + cx0, y0 + ry0, bbox_w, bbox_h, solid_level);
    let paper_white_thresh = paper_level.saturating_sub(35);
    let mut has_edge_notch =
        has_perimeter_white_notch(scan, x0 + cx0, y0 + ry0, bbox_w, bbox_h, paper_white_thresh);

    // Also inspect the 1px row/col immediately outside each stopped boundary: if it has
    // a wide paper-white notch flanked on both sides by contiguous dark stubs (>= 3 px),
    // a centered edge notch halted expansion and must still be flagged regardless of how
    // wide the notch is.
    let line_has_split_notch = |len: usize,
                                is_dark: &dyn Fn(usize) -> bool,
                                is_white: &dyn Fn(usize) -> bool|
     -> bool {
        let min_notch = (len / 4).max(4);
        let mut i = 0usize;
        while i < len {
            if !is_white(i) {
                i += 1;
                continue;
            }
            let start = i;
            while i < len && is_white(i) {
                i += 1;
            }
            let end = i;
            if end - start > min_notch {
                let left_dark = (0..start)
                    .rev()
                    .take_while(|&idx| is_dark(idx))
                    .count();
                let right_dark = (end..len)
                    .take_while(|&idx| is_dark(idx))
                    .count();
                let anchored_both_ends =
                    left_dark >= 3 && right_dark >= 3 && start == left_dark && end + right_dark == len;
                if anchored_both_ends {
                    return true;
                }
            }
        }
        false
    };
    if !has_edge_notch && ry0 > 0 {
        has_edge_notch = line_has_split_notch(
            bbox_w,
            &|lx| scan.get(x0 + cx0 + lx, y0 + ry0 - 1) < solid_level,
            &|lx| scan.get(x0 + cx0 + lx, y0 + ry0 - 1) >= paper_white_thresh,
        );
    }
    if !has_edge_notch && ry1 + 1 < win_h {
        has_edge_notch = line_has_split_notch(
            bbox_w,
            &|lx| scan.get(x0 + cx0 + lx, y0 + ry1 + 1) < solid_level,
            &|lx| scan.get(x0 + cx0 + lx, y0 + ry1 + 1) >= paper_white_thresh,
        );
    }
    if !has_edge_notch && cx0 > 0 {
        has_edge_notch = line_has_split_notch(
            bbox_h,
            &|ly| scan.get(x0 + cx0 - 1, y0 + ry0 + ly) < solid_level,
            &|ly| scan.get(x0 + cx0 - 1, y0 + ry0 + ly) >= paper_white_thresh,
        );
    }
    if !has_edge_notch && cx1 + 1 < win_w {
        has_edge_notch = line_has_split_notch(
            bbox_h,
            &|ly| scan.get(x0 + cx1 + 1, y0 + ry0 + ly) < solid_level,
            &|ly| scan.get(x0 + cx1 + 1, y0 + ry0 + ly) >= paper_white_thresh,
        );
    }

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
        has_edge_notch,
        mean_dark_luma,
        touches_image_edge,
        touches_window_edge,
        has_split_crack,
    }
}

/// Extracts registration mark candidates without retaining image pixels.
pub fn extract_corner_candidates(scan: &Gray) -> CornerCandidates {
    let points = detect_solid_marks(scan);
    let paper_level = estimate_paper_level(scan);
    let solid_level = (f64::from(paper_level) - 85.0).max(1.0) as u8;
    let qualities = points
        .iter()
        .map(|&p| measure_mark_quality(scan, p, paper_level, solid_level))
        .collect();
    CornerCandidates {
        points,
        qualities,
        paper_level,
        width: scan.width() as f64,
        height: scan.height() as f64,
    }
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
    q.bbox_w >= MIN_ABS_MARK_DIM
        && q.bbox_h >= MIN_ABS_MARK_DIM
        && q.dark_area >= MIN_ABS_MARK_AREA
        && q.fill_ratio >= MIN_MARK_FILL_RATIO
        && q.max_inner_hole <= MAX_INNER_HOLE_PIXELS
        && q.inner_white_ratio <= MAX_INNER_WHITE_RATIO
        && q.local_faded_ratio <= MAX_LOCAL_FADED_RATIO
        && !q.has_edge_notch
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

        // 1. Small 3x3 internal hole inside TL mark (still yields 4 coarse candidates)
        let small_hole = make_sheet(&|px, w| {
            for y in 67..70 {
                for x in 72..75 {
                    px[y * w + x] = 255;
                }
            }
        });
        let r = check_corners(&small_hole, CornerCheckOptions::default());
        assert_eq!(r.candidates_count, 4);
        assert_eq!(r.status, CornerCheckStatus::SingleCornerMissing);
        assert_eq!(r.missing_corners, vec![CornerSlot::TopLeft]);

        // 2. 1px vertical crack splitting TL mark
        let cracked = make_sheet(&|px, w| {
            for y in 60..78 {
                px[y * w + 74] = 255;
            }
        });
        let r = check_corners(&cracked, CornerCheckOptions::default());
        assert_eq!(r.status, CornerCheckStatus::SingleCornerMissing);
        assert_eq!(r.missing_corners, vec![CornerSlot::TopLeft]);

        // 3. Edge clip of 5 columns on TL mark + expected_missing re-predicted geometrically
        let clipped = make_sheet(&|px, w| {
            for y in 60..78 {
                for x in 83..88 {
                    px[y * w + x] = 255;
                }
            }
        });
        let r = check_corners(&clipped, CornerCheckOptions::default());
        assert_eq!(r.status, CornerCheckStatus::SingleCornerMissing);
        assert_eq!(r.missing_corners, vec![CornerSlot::TopLeft]);
        assert!((r.expected_missing[0].point.x - 74.0).abs() < 2.0);

        // 4. Faint/gray TL mark (still < solid_level = 170, but faded to 150)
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
                    for x in x0 + 23..x0 + 28 {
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
        // 7. 2x2 internal hole
        let hole_2x2 = make_sheet(&|px, w| {
            for y in 66..68 {
                for x in 70..72 {
                    px[y * w + x] = 255;
                }
            }
        });
        let r = check_corners(&hole_2x2, CornerCheckOptions::default());
        assert_eq!(r.status, CornerCheckStatus::SingleCornerMissing);
        assert_eq!(r.missing_corners, vec![CornerSlot::TopLeft]);

        // 8. Off-center 1px crack 3 cols from right edge of TL mark
        let edge_crack = make_sheet(&|px, w| {
            for y in 60..78 {
                px[y * w + 85] = 255;
            }
        });
        let r = check_corners(&edge_crack, CornerCheckOptions::default());
        assert_eq!(r.status, CornerCheckStatus::SingleCornerMissing);
        assert_eq!(r.missing_corners, vec![CornerSlot::TopLeft]);

        // 9. Perimeter 10x1 white notch along top edge of TL mark
        let edge_notch = make_sheet(&|px, w| {
            for x in 78..88 {
                px[60 * w + x] = 255;
            }
        });
        let r = check_corners(&edge_notch, CornerCheckOptions::default());
        assert_eq!(r.status, CornerCheckStatus::SingleCornerMissing);
        assert_eq!(r.missing_corners, vec![CornerSlot::TopLeft]);

        // 10. Local 10x10 faded gray patch (luma=150) inside pure-black TL mark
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

        // 11. Centered 10x1 white notch along top edge of TL mark (shrinks top row)
        let centered_notch = make_sheet(&|px, w| {
            for x in 69..79 {
                px[60 * w + x] = 255;
            }
        });
        let r = check_corners(&centered_notch, CornerCheckOptions::default());
        assert_eq!(r.status, CornerCheckStatus::SingleCornerMissing);
        assert_eq!(r.missing_corners, vec![CornerSlot::TopLeft]);

        // 12. Partial non-through crack (10px) at penultimate col of TL mark
        let partial_crack = make_sheet(&|px, w| {
            for y in 60..70 {
                px[y * w + 86] = 255;
            }
        });
        let r = check_corners(&partial_crack, CornerCheckOptions::default());
        assert_eq!(r.status, CornerCheckStatus::SingleCornerMissing);
        assert_eq!(r.missing_corners, vec![CornerSlot::TopLeft]);

        // 13. Large 20x16 interior patch faded to luma=60 (contaminates 25th percentile)
        let large_faded = make_sheet(&|px, w| {
            for y in 61..77 {
                for x in 64..84 {
                    px[y * w + x] = 60;
                }
            }
        });
        let r = check_corners(&large_faded, CornerCheckOptions::default());
        assert_eq!(r.status, CornerCheckStatus::SingleCornerMissing);
        assert_eq!(r.missing_corners, vec![CornerSlot::TopLeft]);
    }
}
