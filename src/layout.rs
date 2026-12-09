use crate::geometry::{Homography, Point};
use crate::gray::Gray;
use crate::template::{BlockKind, Cell, Page};

pub(crate) fn cell_contrast<'a>(
    cells: impl IntoIterator<Item = &'a Cell>,
    scan: &Gray,
    transform: &Homography,
) -> f64 {
    let mut score = 0.0;
    let mut count = 0;
    for cell in cells {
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
        for dy in -MAX_SHIFT..=MAX_SHIFT {
            if dy != 0 {
                let transform = shift_rows(corners, f64::from(dy));
                let score = cell_contrast(cells.iter().copied(), scan, &transform);
                if score > best.0 {
                    best = (score, dy);
                }
            }
        }
        (best.0 > 0.0 && best.0 - original >= MIN_CONTRAST_GAIN).then_some(best.1)
    };
    let (Some(digit_shift), Some(choice_shift)) = (best_shift(&digits), best_shift(&choices))
    else {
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
