use crate::geometry::Homography;
use crate::gray::Gray;
use crate::layout::cell_contrast;
use crate::registration::Registration;
use crate::template::{BlockKind, Page};

pub(crate) fn layout_score(page: &Page, scan: &Gray, transform: &Homography) -> f64 {
    let cells = page.blocks.iter().flat_map(|block| &block.cells);
    let layout = cell_contrast(cells, scan, transform);
    let page_boxes = page
        .blocks
        .iter()
        .find(|block| block.kind == BlockKind::PageNumber && block.cells.len() > 1);
    layout + page_boxes.map_or(0.0, |block| cell_contrast(&block.cells, scan, transform))
}

pub(crate) fn restore_coordinates(registration: &mut Registration, scan: &Gray) {
    let width = scan.width() as f64;
    let height = scan.height() as f64;
    let m = registration.transform.coefficients();
    registration.transform = Homography::from_coefficients([
        width * m[6] - m[0],
        width * m[7] - m[1],
        width * m[8] - m[2],
        height * m[6] - m[3],
        height * m[7] - m[4],
        height * m[8] - m[5],
        m[6],
        m[7],
        m[8],
    ]);
    for point in &mut registration.image_points {
        point.x = width - point.x;
        point.y = height - point.y;
    }
    registration.rotation_deg = (registration.rotation_deg + 360.0).rem_euclid(360.0) - 180.0;
}
