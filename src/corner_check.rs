use crate::rectify::{detect_solid_marks, match_rectangle, match_triple};
use crate::{Gray, Point};
use serde::{Deserialize, Serialize};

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

/// Solid marks and scan dimensions retained for repeated geometric checks.
pub struct CornerCandidates {
    points: Vec<Point>,
    width: f64,
    height: f64,
}

/// Extracts registration mark candidates without retaining image pixels.
pub fn extract_corner_candidates(scan: &Gray) -> CornerCandidates {
    CornerCandidates {
        points: detect_solid_marks(scan),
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
        result.status = CornerCheckStatus::SingleCornerMissing;
        (q, true)
    } else if let Some((_, q)) = best_4 {
        result.status = CornerCheckStatus::Ok;
        (q, false)
    } else {
        return result;
    };
    let (points, x, y) = layout(quad, inferred);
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
