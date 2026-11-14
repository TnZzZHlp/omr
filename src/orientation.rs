use crate::geometry::{Homography, Point};
use crate::gray::Gray;
use crate::registration::Registration;
use crate::template::Page;

pub(crate) fn layout_score(page: &Page, scan: &Gray, transform: &Homography) -> f64 {
    let mut score = 0.0;
    let mut count = 0;
    for cell in page.blocks.iter().flat_map(|block| &block.cells) {
        let rect = cell.rect;
        if rect.width() <= 0.0 || rect.height() <= 0.0 {
            continue;
        }
        let mut inside = 0.0;
        let mut outside = 0.0;
        let mut visible = true;
        for y in 0..8 {
            for x in 0..12 {
                let fx = (x as f64 + 0.5) / 12.0;
                let fy = (y as f64 + 0.5) / 8.0;
                let p = transform.apply(Point::new(
                    rect.x0 + fx * rect.width(),
                    rect.y0 + fy * rect.height(),
                ));
                if p.x < 0.0
                    || p.y < 0.0
                    || p.x >= scan.width() as f64
                    || p.y >= scan.height() as f64
                {
                    visible = false;
                }
                inside += 255.0 - scan.sample(p);
                let gap = transform.apply(Point::new(
                    rect.x0 + fx * rect.width(),
                    rect.y0 + (if y < 4 { -0.35 } else { 1.35 }) * rect.height(),
                ));
                outside += 255.0 - scan.sample(gap);
            }
        }
        if visible {
            score += (inside - outside) / 96.0;
        }
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        score / count as f64
    }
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
