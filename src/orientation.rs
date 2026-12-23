use crate::geometry::{Homography, Point};
use crate::gray::Gray;
use crate::layout::cell_contrast;
use crate::registration::Registration;
use crate::template::{BlockKind, Page};

/// Orthogonal clockwise rotation applied to a scan before upright registration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QuarterTurn {
    Deg0,
    Deg90,
    Deg180,
    #[allow(dead_code)]
    Deg270,
}

impl QuarterTurn {
    #[cfg(test)]
    pub(crate) fn rotate_scan(self, scan: &Gray) -> Gray {
        match self {
            Self::Deg0 => scan.clone(),
            Self::Deg90 => scan.rotate_90(),
            Self::Deg180 => scan.rotate_180(),
            Self::Deg270 => scan.rotate_270(),
        }
    }
}

pub(crate) fn layout_score(page: &Page, scan: &Gray, transform: &Homography) -> f64 {
    let cells = page.blocks.iter().flat_map(|block| &block.cells);
    let layout = cell_contrast(cells, scan, transform);
    let page_boxes = page
        .blocks
        .iter()
        .find(|block| block.kind == BlockKind::PageNumber && block.cells.len() > 1);
    layout + page_boxes.map_or(0.0, |block| cell_contrast(&block.cells, scan, transform))
}

/// Maps a registration computed on `turn.rotate_scan(scan)` back into the
/// original `scan` coordinate space.
pub(crate) fn restore_coordinates(
    registration: &mut Registration,
    scan: &Gray,
    turn: QuarterTurn,
) {
    if turn == QuarterTurn::Deg0 {
        return;
    }
    let width = scan.width() as f64;
    let height = scan.height() as f64;
    let m = registration.transform.coefficients();
    registration.transform = match turn {
        QuarterTurn::Deg0 => registration.transform,
        QuarterTurn::Deg90 => Homography::from_coefficients([
            m[3],
            m[4],
            m[5],
            height * m[6] - m[0],
            height * m[7] - m[1],
            height * m[8] - m[2],
            m[6],
            m[7],
            m[8],
        ]),
        QuarterTurn::Deg180 => Homography::from_coefficients([
            width * m[6] - m[0],
            width * m[7] - m[1],
            width * m[8] - m[2],
            height * m[6] - m[3],
            height * m[7] - m[4],
            height * m[8] - m[5],
            m[6],
            m[7],
            m[8],
        ]),
        QuarterTurn::Deg270 => Homography::from_coefficients([
            width * m[6] - m[3],
            width * m[7] - m[4],
            width * m[8] - m[5],
            m[0],
            m[1],
            m[2],
            m[6],
            m[7],
            m[8],
        ]),
    };
    for point in &mut registration.image_points {
        let (x, y) = (point.x, point.y);
        match turn {
            QuarterTurn::Deg0 => {}
            QuarterTurn::Deg90 => {
                point.x = y;
                point.y = height - x;
            }
            QuarterTurn::Deg180 => {
                point.x = width - x;
                point.y = height - y;
            }
            QuarterTurn::Deg270 => {
                point.x = width - y;
                point.y = x;
            }
        }
    }
    let origin = registration.transform.apply(Point::new(0.0, 0.0));
    let unit_x = registration.transform.apply(Point::new(1.0, 0.0));
    registration.rotation_deg = (unit_x.y - origin.y)
        .atan2(unit_x.x - origin.x)
        .to_degrees();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quarter_turn_roundtrip_coordinates() {
        let scan = Gray::new(100, 60, vec![255; 100 * 60]).expect("raster");
        let tpl = Point::new(12.5, 23.25);

        for turn in [
            QuarterTurn::Deg0,
            QuarterTurn::Deg90,
            QuarterTurn::Deg180,
            QuarterTurn::Deg270,
        ] {
            let rotated = turn.rotate_scan(&scan);
            let rot_pt = Point::new(15.0, 20.0);
            let mut reg = Registration {
                transform: Homography::scale_translate(
                    1.0,
                    1.0,
                    rot_pt.x - tpl.x,
                    rot_pt.y - tpl.y,
                ),
                mode: crate::registration::AlignmentMode::CornerRegistered,
                template_points: vec![tpl],
                image_points: vec![rot_pt],
                residuals: vec![0.0],
                max_residual: 0.0,
                rotation_deg: 0.0,
                scale_x: 1.0,
                scale_y: 1.0,
            };
            restore_coordinates(&mut reg, &scan, turn);
            let mapped = reg.transform.apply(tpl);
            assert!(
                mapped.distance(reg.image_points[0]) < 1e-9,
                "turn {turn:?}: transform {mapped:?} != point {:?}",
                reg.image_points[0]
            );
            // Verify pixel correspondence on a single dark pixel at (px, py) in scan.
            let px = 37usize;
            let py = 19usize;
            let mut pixels = vec![255u8; 100 * 60];
            pixels[py * 100 + px] = 0;
            let marked = Gray::new(100, 60, pixels).expect("marked");
            let rot_marked = turn.rotate_scan(&marked);
            let mut found = None;
            for ry in 0..rot_marked.height() {
                for rx in 0..rot_marked.width() {
                    if rot_marked.get(rx, ry) == 0 {
                        found = Some(Point::new(rx as f64 + 0.5, ry as f64 + 0.5));
                    }
                }
            }
            let rot_center = found.expect("dark pixel in rotated scan");
            let mut reg2 = Registration {
                transform: Homography::scale_translate(
                    1.0,
                    1.0,
                    rot_center.x - tpl.x,
                    rot_center.y - tpl.y,
                ),
                mode: crate::registration::AlignmentMode::CornerRegistered,
                template_points: vec![tpl],
                image_points: vec![rot_center],
                residuals: vec![0.0],
                max_residual: 0.0,
                rotation_deg: 0.0,
                scale_x: 1.0,
                scale_y: 1.0,
            };
            restore_coordinates(&mut reg2, &marked, turn);
            let orig_center = reg2.transform.apply(tpl);
            let expected = Point::new(px as f64 + 0.5, py as f64 + 0.5);
            assert!(
                orig_center.distance(expected) < 1e-9,
                "turn {turn:?}: expected {expected:?}, got {orig_center:?} (rot size {}x{})",
                rotated.width(),
                rotated.height()
            );
        }
    }
}
