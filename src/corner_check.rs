use crate::rectify::{detect_solid_marks, match_rectangle, match_triple};
use crate::{Gray, Point};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const MIN_MARK_FILL_RATIO: f64 = 0.85;
const MIN_RELATIVE_AREA_RATIO: f64 = 0.82;
const MIN_RELATIVE_DIM_RATIO: f64 = 0.80;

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
}

/// Solid marks and scan dimensions retained for repeated geometric checks.
pub struct CornerCandidates {
    points: Vec<Point>,
    qualities: Vec<MarkQuality>,
    width: f64,
    height: f64,
}

fn estimate_paper_level(scan: &Gray) -> u8 {
    let pixels = scan.pixels();
    let mut hist = [0u32; 256];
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
        acc += count as usize;
        if acc > target_rank {
            return (val as u8).max(1);
        }
    }
    200
}

fn measure_mark_quality(scan: &Gray, center: Point, solid_level: u8) -> MarkQuality {
    let radius = 28isize;
    let w = scan.width() as isize;
    let h = scan.height() as isize;
    if w == 0 || h == 0 {
        return MarkQuality {
            fill_ratio: 0.0,
            dark_area: 0,
            bbox_w: 0,
            bbox_h: 0,
        };
    }
    let cx = center.x.round() as isize;
    let cy = center.y.round() as isize;
    let x0 = (cx - radius).max(0) as usize;
    let y0 = (cy - radius).max(0) as usize;
    let x1 = (cx + radius).min(w - 1) as usize;
    let y1 = (cy + radius).min(h - 1) as usize;
    let win_w = x1 - x0 + 1;
    let win_h = y1 - y0 + 1;

    // Pick the dark pixel closest to `center` (within 8 px) as the BFS seed.
    let mut seed: Option<(usize, usize)> = None;
    let mut best_dist = usize::MAX;
    let target_x = cx.clamp(0, w - 1) as usize;
    let target_y = cy.clamp(0, h - 1) as usize;
    for y in y0..=y1 {
        let dy = y.abs_diff(target_y);
        if dy > 8 {
            continue;
        }
        for x in x0..=x1 {
            let dx = x.abs_diff(target_x);
            if dx > 8 {
                continue;
            }
            if scan.get(x, y) < solid_level {
                let d2 = dx * dx + dy * dy;
                if d2 < best_dist {
                    best_dist = d2;
                    seed = Some((x - x0, y - y0));
                }
            }
        }
    }
    let Some((sx, sy)) = seed else {
        return MarkQuality {
            fill_ratio: 0.0,
            dark_area: 0,
            bbox_w: 0,
            bbox_h: 0,
        };
    };

    let mut visited = vec![false; win_w * win_h];
    let mut queue = VecDeque::new();
    visited[sy * win_w + sx] = true;
    queue.push_back((sx, sy));

    let mut min_x = sx;
    let mut max_x = sx;
    let mut min_y = sy;
    let mut max_y = sy;
    let mut dark_area = 0usize;

    while let Some((lx, ly)) = queue.pop_front() {
        dark_area += 1;
        min_x = min_x.min(lx);
        max_x = max_x.max(lx);
        min_y = min_y.min(ly);
        max_y = max_y.max(ly);

        let nx0 = lx.saturating_sub(1);
        let nx1 = (lx + 1).min(win_w - 1);
        let ny0 = ly.saturating_sub(1);
        let ny1 = (ly + 1).min(win_h - 1);
        for ny in ny0..=ny1 {
            for nx in nx0..=nx1 {
                let idx = ny * win_w + nx;
                if !visited[idx] && scan.get(x0 + nx, y0 + ny) < solid_level {
                    visited[idx] = true;
                    queue.push_back((nx, ny));
                }
            }
        }
    }

    let bbox_w = max_x - min_x + 1;
    let bbox_h = max_y - min_y + 1;
    // Count all dark pixels inside the mark's bounding box (including disconnected dark fragments
    // inside the same box, though fill_ratio still catches holes and missing chunks).
    let mut box_dark = 0usize;
    for ly in min_y..=max_y {
        for lx in min_x..=max_x {
            if scan.get(x0 + lx, y0 + ly) < solid_level {
                box_dark += 1;
            }
        }
    }
    let bbox_area = (bbox_w * bbox_h).max(1);
    let fill_ratio = (box_dark as f64) / (bbox_area as f64);

    MarkQuality {
        fill_ratio,
        dark_area: dark_area.max(box_dark),
        bbox_w,
        bbox_h,
    }
}

/// Extracts registration mark candidates without retaining image pixels.
pub fn extract_corner_candidates(scan: &Gray) -> CornerCandidates {
    let points = detect_solid_marks(scan);
    let paper = estimate_paper_level(scan);
    let solid_level = (f64::from(paper) - 85.0).max(1.0) as u8;
    let qualities = points
        .iter()
        .map(|&p| measure_mark_quality(scan, p, solid_level))
        .collect();
    CornerCandidates {
        points,
        qualities,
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

fn reference_metric(values: &mut [usize]) -> usize {
    if values.is_empty() {
        return 0;
    }
    values.sort_unstable();
    // Use the second-largest value when >= 3 corners are present so one damaged
    // or clipped mark cannot drag down the reference benchmark.
    if values.len() >= 3 {
        values[values.len() - 2]
    } else {
        values[values.len() - 1]
    }
}

fn quality_for_point(scan: &CornerCandidates, point: Point) -> Option<MarkQuality> {
    scan.points
        .iter()
        .position(|p| p.distance(point) < 1e-6)
        .and_then(|idx| scan.qualities.get(idx).copied())
}

fn apply_integrity_checks(
    scan: &CornerCandidates,
    points: &mut [(Point, bool); 4],
) -> CornerCheckStatus {
    let mut areas = Vec::with_capacity(4);
    let mut widths = Vec::with_capacity(4);
    let mut heights = Vec::with_capacity(4);
    let mut qualities = [None; 4];

    for (i, &(point, is_missing)) in points.iter().enumerate() {
        if is_missing {
            continue;
        }
        if let Some(q) = quality_for_point(scan, point) {
            qualities[i] = Some(q);
            areas.push(q.dark_area);
            widths.push(q.bbox_w);
            heights.push(q.bbox_h);
        }
    }

    let ref_area = reference_metric(&mut areas) as f64;
    let ref_w = reference_metric(&mut widths) as f64;
    let ref_h = reference_metric(&mut heights) as f64;

    let mut missing_count = 0usize;
    for (i, (_, is_missing)) in points.iter_mut().enumerate() {
        if *is_missing {
            missing_count += 1;
            continue;
        }
        let intact = qualities[i].is_some_and(|q| {
            q.fill_ratio >= MIN_MARK_FILL_RATIO
                && (q.dark_area as f64) >= ref_area * MIN_RELATIVE_AREA_RATIO
                && (q.bbox_w as f64) >= ref_w * MIN_RELATIVE_DIM_RATIO
                && (q.bbox_h as f64) >= ref_h * MIN_RELATIVE_DIM_RATIO
        });
        if !intact {
            *is_missing = true;
            missing_count += 1;
        }
    }

    match missing_count {
        0 => CornerCheckStatus::Ok,
        1 => CornerCheckStatus::SingleCornerMissing,
        _ => CornerCheckStatus::MultiCornerMissing,
    }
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
    let (mut points, x, y) = layout(quad, inferred);
    let status = apply_integrity_checks(scan, &mut points);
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
}
