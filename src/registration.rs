//! Registration of a scan against the template coordinate space.
//!
//! Each template page declares four corner marks. The template was generated
//! from a scan of the same sheet, so a corner mark always sits at approximately
//! the position the template records; registration therefore searches for the
//! darkest solid mark near each expected position instead of grouping every
//! dark blob on the page. That keeps working when a mark touches handwriting
//! or a printed rule, which merge it into a larger component.
//!
//! Two paths exist, tried in order by [`register`]:
//!
//! * **Corner marks** (`register_by_marks`). Pass 1 locates each mark with
//!   escalating darkness sweeps from a few first guesses (the template in place
//!   and at two neighbouring scales), falling back to stamp correlation for
//!   shapes darkness cannot rank (triangles, rings). Pass 2 fits the marks,
//!   re-locates each one from the predicted position and fits again.
//!
//!   Three marks are enough. A folded, torn or cropped corner hides its mark,
//!   and the remaining three still determine the sheet's rotation, scale and
//!   offset through an affine fit. The fit is iterated so a detection that
//!   landed on handwriting is dropped rather than averaged in, and the result
//!   must also agree with a similarity fit, which is the only fit whose four
//!   parameters leave four marks over-determined. The fitted transform is
//!   applied in full: the translation a scan asks for is the paper's offset on
//!   the platen, and rotating about the template origin instead of about the
//!   page would displace the far corner by the page width times the sine of the
//!   rotation.
//! * **Content alignment** (`register_by_content`). When the marks are
//!   missing or cropped off, the printed brackets and letters of the answer
//!   blocks align the scan by translation: a scored comparison of "ink inside
//!   the declared cells vs ink between them" over all blocks, searched by
//!   coarse-to-fine grid. Confidence on such a page is scaled by 0.7 by the
//!   recognizer because rotation and scale are uncompensated.

use crate::error::{Error, Result};
use crate::geometry::{Homography, Point, Rect};
use crate::gray::Gray;
use crate::template::{Block, BlockKind, Gray2, Page};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::cell::{Cell, RefCell};

thread_local! {
    static CONTENT_INTEGRAL_SCRATCH: Cell<Vec<u32>> = const { Cell::new(Vec::new()) };
    static DARKNESS_COL_SCRATCH: RefCell<Vec<u16>> = const { RefCell::new(Vec::new()) };
}

/// How the scan was aligned to the template.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AlignmentMode {
    /// Corner marks (all four, or three when a corner is obscured) were found
    /// and fitted.
    CornerRegistered,
    /// No (or too few) corner marks; the readings were aligned on the printed
    /// content of the answer blocks themselves.
    ContentAligned,
}

impl AlignmentMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CornerRegistered => "corner_registered",
            Self::ContentAligned => "content_aligned",
        }
    }
}

/// Registration outcome for one page.
#[derive(Clone, Debug)]
pub struct Registration {
    pub transform: Homography,
    /// How this alignment was produced.
    pub mode: AlignmentMode,
    /// Template corner positions used for the fit.
    pub template_points: Vec<Point>,
    /// Corresponding positions measured in the scan.
    pub image_points: Vec<Point>,
    /// Per-corner reprojection error in pixels.
    pub residuals: Vec<f64>,
    /// Slowest corner error, the main quality indicator.
    pub max_residual: f64,
    /// Rotation of the fitted x axis in degrees.
    pub rotation_deg: f64,
    /// Scale along the x axis, relative to the template.
    pub scale_x: f64,
    /// Scale along the y axis, relative to the template.
    pub scale_y: f64,
}

impl Registration {
    /// `tolerance` is in scan pixels; the template's pixel size is only nominal.
    pub fn is_usable(&self, tolerance: f64) -> bool {
        self.max_residual <= tolerance
    }

    /// True when the marks were found but do not describe a page of this
    /// template: the corner errors are far beyond what a scan or a photograph
    /// produces, or the sheet is at the wrong scale.
    ///
    /// This is what tells "the wrong side of the sheet was scanned" apart from a
    /// slightly skew page, and it is the reason a reading of such a scan must be
    /// discarded rather than reported.
    pub fn is_implausible(&self, mark_size: f64) -> bool {
        // A corner mark is a fixed size on paper, so the fit that matches it best
        // has an error of at most about one mark.
        let allowed = (mark_size * 1.5).max(12.0);
        self.max_residual > allowed
            || !(0.5..=2.0).contains(&(self.scale_x / self.scale_y))
            || self.scale_x < 0.6
            || self.scale_x > 1.8
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DetectOptions {
    /// Mean darkness a corner window must reach during the darkness sweep (and
    /// the upper bound for its surrounding paper border), on a 0..255 scale. A
    /// filled mark is near 200, blank paper near 0. Stamp correlation (used for
    /// non-square shapes such as rings or triangles) is governed separately by
    /// `min_patch_score`.
    pub min_mark_darkness: f64,
    /// Correlation a template stamp must reach to be accepted, 0..1.
    pub min_patch_score: f64,
    /// Search radius around the expected position, as a multiple of the mark
    /// size.
    pub search_radius: f64,
    /// Fraction of the mark size used as the sampled window.
    pub window_ratio: f64,
}

pub(crate) const DEFAULT_MIN_MARK_DARKNESS: f64 = 90.0;

impl Default for DetectOptions {
    fn default() -> Self {
        Self {
            min_mark_darkness: DEFAULT_MIN_MARK_DARKNESS,
            min_patch_score: 0.55,
            search_radius: 3.0,
            window_ratio: 0.8,
        }
    }
}

/// Relaxes the default mark darkness floor for JSON templates whose `dwds`
/// boxes are padded search windows around rectangular marks, while preserving
/// any explicit caller override of `min_mark_darkness`.
pub(crate) fn resolve_detect_options(
    template: &crate::template::Template,
    mut options: DetectOptions,
    use_template_density: bool,
) -> DetectOptions {
    if use_template_density
        && template.mark_minrate.is_some()
        && (options.min_mark_darkness - DEFAULT_MIN_MARK_DARKNESS).abs() < f64::EPSILON
    {
        options.min_mark_darkness = 40.0;
    }
    options
}

/// Aligns the scan on the printed content of the answer blocks (the fallback
/// when the corner marks cannot be found).
///
/// Every block with cells (question rows, page numbers) contributes a score:
/// mean ink inside the declared cells minus mean ink in the gaps between them,
/// on a binarized, box-blurred copy of the scan addressed through an integral
/// image. The true offset lines cells up with ink and gaps with paper, so it
/// is the maximum of the score over the translation. Scoring all blocks
/// together breaks the row-pitch alias of single question rows; a rightward
/// extension of each block area penalizes one-cell x aliases; blocks are
/// skipped near the page edge only while most of the layout stays visible; and
/// a final score threshold rejects a scan of a different template outright.
fn register_by_content(page: &Page, scan: &Gray, _options: DetectOptions) -> Result<Registration> {
    if prefers_quarter_turn(page, scan) {
        return Err(Error::Registration(
            "content alignment skipped for transposed scan aspect ratio".into(),
        ));
    }
    let blocks: Vec<&Block> = page
        .blocks
        .iter()
        .filter(|b| !b.cells.is_empty() && b.kind != BlockKind::Absent)
        .collect();
    if blocks.is_empty() {
        return Err(Error::Registration(
            "the page declares neither corner marks nor answer blocks".into(),
        ));
    }

    // Content alignment: score = mean ink inside the declared cells minus mean
    // ink in the gaps between them, over every block with cells (question rows,
    // page numbers, barcodes). Blank paper scores 0; the true offset lines
    // cells up with ink and gaps with paper. Scoring all blocks together breaks
    // the row-pitch alias of single question rows, and box-blurring the ink map
    // keeps the score smooth in dx and dy so a coarse grid search lands in the
    // right basin before a fine pass refines it. An integral image over the
    // blurred map makes each grid point cost one lookup per cell instead of a
    // pass over the pixels.
    let (w, h) = (scan.width(), scan.height());
    let pixels = scan.pixels();
    // 4-way unrolled histogram to break store-forwarding latency on repeated
    // paper-white bytes.
    let mut h0 = [0u32; 256];
    let mut h1 = [0u32; 256];
    let mut h2 = [0u32; 256];
    let mut h3 = [0u32; 256];
    let mut sample_count = 0usize;
    let mut idx = 0usize;
    let len = pixels.len();
    while idx + 21 < len {
        h0[usize::from(pixels[idx])] += 1;
        h1[usize::from(pixels[idx + 7])] += 1;
        h2[usize::from(pixels[idx + 14])] += 1;
        h3[usize::from(pixels[idx + 21])] += 1;
        idx += 28;
        sample_count += 4;
    }
    while idx < len {
        h0[usize::from(pixels[idx])] += 1;
        idx += 7;
        sample_count += 1;
    }
    let target_rank = sample_count * 9 / 10;
    let mut acc_rank = 0usize;
    let mut paper_u8 = 1u8;
    for val in 0..256 {
        acc_rank += (h0[val] + h1[val] + h2[val] + h3[val]) as usize;
        if acc_rank > target_rank {
            paper_u8 = (val as u8).max(1);
            break;
        }
    }
    let ink_level = (f64::from(paper_u8) - 45.0).max(1.0) as u8;

    // Two-stage content alignment:
    // 1. Build a 2x-downsampled binarized+blurred integral image (4x fewer pixels,
    //    L3-resident) for the wide +/-600 coarse search at step 8.
    // 2. Build the exact 1x 9x5 blurred integral ONLY over the tight ROI around
    //    the top coarse candidates for the exact 17x17 fine search.
    let mut layout: Vec<(Rect, Vec<Rect>)> = blocks
        .iter()
        .map(|b| {
            let origin = Point::new(b.area.x0, b.area.y0);
            let cells = b
                .cells
                .iter()
                .map(|c| c.rect.translate(Point::new(-origin.x, -origin.y)))
                .collect();
            (b.area, cells)
        })
        .collect();
    for i in 0..layout.len() {
        let (area, cells) = &layout[i];
        if cells.is_empty() {
            continue;
        }
        let pitch = (area.width() / cells.len() as f64).max(1.0);
        let mut ext = pitch;
        for (other, _) in layout.iter().skip(i + 1) {
            let overlaps_y = other.y0 < area.y1 && area.y0 < other.y1;
            if overlaps_y && other.x0 > area.x1 {
                ext = ext.min(other.x0 - area.x1);
            }
        }
        ext = ext.min(scan.width() as f64 - area.x1).max(0.0);
        layout[i].0 = Rect::new(area.x0, area.y0, area.x1 + ext, area.y1);
    }

    struct ScoreBlock {
        area: [i32; 4],
        cells: Vec<[i32; 4]>,
        area_area: f64,
        cell_area: f64,
    }
    let score_blocks: Vec<ScoreBlock> = layout
        .iter()
        .map(|(area, cells)| ScoreBlock {
            area: [
                area.x0 as i32,
                area.y0 as i32,
                area.x1 as i32,
                area.y1 as i32,
            ],
            cells: cells
                .iter()
                .map(|c| [c.x0 as i32, c.y0 as i32, c.x1 as i32, c.y1 as i32])
                .collect(),
            area_area: area.width() * area.height(),
            cell_area: cells.iter().map(|c| c.width() * c.height()).sum(),
        })
        .collect();
    let total_cell_area: f64 = score_blocks.iter().map(|b| b.cell_area).sum();
    let min_visible = 0.6 * total_cell_area;

    let span = 600i32;
    let coarse = 8i32;

    let mut scratch = CONTENT_INTEGRAL_SCRATCH.with(Cell::take);
    let result = (|| {
        // --- Stage 1: 2x-downsampled integral (5x3 blur == 10x6 at 1x) ---
        let w2 = w / 2;
        let h2 = h / 2;
        let stride2 = w2 + 1;
        let needed2 = stride2 * (h2 + 1);
        if scratch.len() < needed2 {
            scratch.resize(needed2, 0);
        } else {
            scratch[..stride2].fill(0);
        }
        let int2 = &mut scratch[..needed2];

        const BAND2: usize = 32;
        #[cfg(feature = "parallel")]
        let band2_iter = int2[stride2..].par_chunks_mut(stride2 * BAND2);
        #[cfg(not(feature = "parallel"))]
        let band2_iter = int2[stride2..].chunks_mut(stride2 * BAND2);
        band2_iter
            .enumerate()
            .for_each(|(band, band_rows)| {
                let y0 = band * BAND2;
                let mut v_acc = vec![0u8; w2];
                let lo = y0.saturating_sub(2);
                let hi = (y0 + 2).min(h2 - 1);
                for yy in lo..=hi {
                    let r0 = &pixels[(yy * 2) * w..(yy * 2) * w + w2 * 2];
                    for (slot, pair) in v_acc.iter_mut().zip(r0.chunks_exact(2)) {
                        *slot += u8::from(pair[0] < ink_level) + u8::from(pair[1] < ink_level);
                    }
                }
                for (local, out_row) in band_rows.chunks_mut(stride2).enumerate() {
                    let y = y0 + local;
                    out_row[0] = 0;
                    // Horizontal 3-tap sliding sum + prefix sum.
                    let mut row_sum = 0u32;
                    if w2 >= 3 {
                        let mut h_acc =
                            u32::from(v_acc[0]) + u32::from(v_acc[0]) + u32::from(v_acc[1]);
                        row_sum += h_acc;
                        out_row[1] = row_sum;
                        for x in 1..w2 - 1 {
                            h_acc = u32::from(v_acc[x - 1])
                                + u32::from(v_acc[x])
                                + u32::from(v_acc[x + 1]);
                            row_sum += h_acc;
                            out_row[x + 1] = row_sum;
                        }
                        h_acc = u32::from(v_acc[w2 - 2])
                            + u32::from(v_acc[w2 - 1])
                            + u32::from(v_acc[w2 - 1]);
                        row_sum += h_acc;
                        out_row[w2] = row_sum;
                    } else {
                        for x in 0..w2 {
                            row_sum += u32::from(v_acc[x]) * 3;
                            out_row[x + 1] = row_sum;
                        }
                    }

                    let add = y + 3;
                    if add < h2 && y >= 2 {
                        let a0 = &pixels[(add * 2) * w..(add * 2) * w + w2 * 2];
                        let s0 = &pixels[((y - 2) * 2) * w..((y - 2) * 2) * w + w2 * 2];
                        for ((slot, ap), sp) in v_acc
                            .iter_mut()
                            .zip(a0.chunks_exact(2))
                            .zip(s0.chunks_exact(2))
                        {
                            let add_v = u8::from(ap[0] < ink_level) + u8::from(ap[1] < ink_level);
                            let sub_v = u8::from(sp[0] < ink_level) + u8::from(sp[1] < ink_level);
                            *slot = *slot + add_v - sub_v;
                        }
                    } else {
                        if add < h2 {
                            let a0 = &pixels[(add * 2) * w..(add * 2) * w + w2 * 2];
                            for (slot, ap) in v_acc.iter_mut().zip(a0.chunks_exact(2)) {
                                *slot +=
                                    u8::from(ap[0] < ink_level) + u8::from(ap[1] < ink_level);
                            }
                        }
                        if y >= 2 {
                            let s0 = &pixels[((y - 2) * 2) * w..((y - 2) * 2) * w + w2 * 2];
                            for (slot, sp) in v_acc.iter_mut().zip(s0.chunks_exact(2)) {
                                *slot -=
                                    u8::from(sp[0] < ink_level) + u8::from(sp[1] < ink_level);
                            }
                        }
                    }
                }
            });

        for y in 1..h2 {
            let (prev_row, cur_row) = int2[y * stride2..].split_at_mut(stride2);
            for (dst, &src) in cur_row[..stride2].iter_mut().zip(&prev_row[..stride2]) {
                *dst += src;
            }
        }

        let rows: Vec<i32> = (-span..=span).step_by(coarse as usize).collect();
        let w2_i32 = w2 as i32;
        let h2_i32 = h2 as i32;
        #[cfg(feature = "parallel")]
        let rows_iter = rows.par_iter();
        #[cfg(not(feature = "parallel"))]
        let rows_iter = rows.iter();
        let mut top_coarse: Vec<(f64, i32, i32)> = rows_iter
            .filter_map(|&dy| {
                let dy2 = dy >> 1;
                struct RowBlock2 {
                    ax0: i32,
                    ax1: i32,
                    area_ya: usize,
                    area_yb: usize,
                    area_area: f64,
                    cell_area: f64,
                    cells_start: usize,
                    cells_end: usize,
                }
                struct RowCell2 {
                    cx0: i32,
                    cx1: i32,
                    ya: usize,
                    yb: usize,
                }
                let mut rblocks: Vec<RowBlock2> = Vec::with_capacity(score_blocks.len());
                let mut rcells: Vec<RowCell2> = Vec::new();
                let mut y_vis = 0.0f64;
                for b in &score_blocks {
                    let ay = (b.area[1] >> 1) + dy2;
                    let ay1 = (b.area[3] >> 1) + dy2;
                    if ay >= 0 && ay1 <= h2_i32 {
                        let cells_start = rcells.len();
                        for c in &b.cells {
                            let cya = ((b.area[1] + c[1]) >> 1) + dy2;
                            let cyb = ((b.area[1] + c[3]) >> 1) + dy2;
                            rcells.push(RowCell2 {
                                cx0: (b.area[0] + c[0]) >> 1,
                                cx1: (b.area[0] + c[2]) >> 1,
                                ya: cya.clamp(0, h2_i32) as usize * stride2,
                                yb: cyb.clamp(0, h2_i32) as usize * stride2,
                            });
                        }
                        let cells_end = rcells.len();
                        rblocks.push(RowBlock2 {
                            ax0: b.area[0] >> 1,
                            ax1: b.area[2] >> 1,
                            area_ya: ay as usize * stride2,
                            area_yb: ay1 as usize * stride2,
                            area_area: b.area_area,
                            cell_area: b.cell_area,
                            cells_start,
                            cells_end,
                        });
                        y_vis += b.cell_area;
                    }
                }
                if y_vis < min_visible {
                    return None;
                }
                let mut all_in_x0 = i32::MIN;
                let mut all_in_x1 = i32::MAX;
                let mut full_cell_area = 0.0f64;
                let mut full_gap_area = 0.0f64;
                for rb in &rblocks {
                    all_in_x0 = all_in_x0.max(-rb.ax0);
                    all_in_x1 = all_in_x1.min(w2_i32 - rb.ax1);
                    full_cell_area += rb.cell_area;
                    full_gap_area += rb.area_area - rb.cell_area;
                }
                let full_ok = full_cell_area >= 400.0 && full_gap_area >= 400.0;
                let inv_full_cell = if full_ok { 1.0 / full_cell_area } else { 0.0 };
                let inv_full_gap = if full_ok { 1.0 / full_gap_area } else { 0.0 };

                let mut best: Option<(f64, i32, i32)> = None;
                for dx in (-span..=span).step_by(coarse as usize) {
                    let dx2 = dx >> 1;
                    if full_ok && dx2 >= all_in_x0 && dx2 <= all_in_x1 {
                        let mut cell_sum = 0u32;
                        let mut area_sum = 0u32;
                        for rb in &rblocks {
                            let xa = (rb.ax0 + dx2) as usize;
                            let xb = (rb.ax1 + dx2) as usize;
                            area_sum += int2[rb.area_yb + xb] + int2[rb.area_ya + xa]
                                - int2[rb.area_ya + xb]
                                - int2[rb.area_yb + xa];
                        }
                        for rc in &rcells {
                            let cxa = (rc.cx0 + dx2) as usize;
                            let cxb = (rc.cx1 + dx2) as usize;
                            cell_sum += int2[rc.yb + cxb] + int2[rc.ya + cxa]
                                - int2[rc.ya + cxb]
                                - int2[rc.yb + cxa];
                        }
                        let gap_sum = area_sum.saturating_sub(cell_sum);
                        let s =
                            f64::from(cell_sum) * inv_full_cell - f64::from(gap_sum) * inv_full_gap;
                        if best.as_ref().map_or(true, |b| s > b.0) {
                            best = Some((s, dx, dy));
                        }
                        continue;
                    }
                    let (mut cell_sum, mut cell_area, mut gap_sum, mut gap_area, mut visible) =
                        (0u32, 0.0f64, 0u32, 0.0f64, 0.0f64);
                    for rb in &rblocks {
                        let ax = rb.ax0 + dx2;
                        let ax1 = rb.ax1 + dx2;
                        if ax < 0 || ax1 > w2_i32 {
                            continue;
                        }
                        visible += rb.cell_area;
                        let xa = ax as usize;
                        let xb = ax1 as usize;
                        let area_sum = int2[rb.area_yb + xb] + int2[rb.area_ya + xa]
                            - int2[rb.area_ya + xb]
                            - int2[rb.area_yb + xa];
                        let mut cells = 0u32;
                        for rc in &rcells[rb.cells_start..rb.cells_end] {
                            let cxa = (rc.cx0 + dx2).clamp(0, w2_i32) as usize;
                            let cxb = (rc.cx1 + dx2).clamp(0, w2_i32) as usize;
                            cells += int2[rc.yb + cxb] + int2[rc.ya + cxa]
                                - int2[rc.ya + cxb]
                                - int2[rc.yb + cxa];
                        }
                        cell_sum += cells;
                        gap_sum += area_sum.saturating_sub(cells);
                        cell_area += rb.cell_area;
                        gap_area += rb.area_area - rb.cell_area;
                    }
                    if cell_area >= 400.0 && gap_area >= 400.0 && visible >= min_visible {
                        let s = f64::from(cell_sum) / cell_area - f64::from(gap_sum) / gap_area;
                        if best.as_ref().map_or(true, |b| s > b.0) {
                            best = Some((s, dx, dy));
                        }
                    }
                }
                best
            })
            .collect();

        if top_coarse.is_empty() {
            return Err(Error::Registration(
                "no printed content found to align on".into(),
            ));
        }
        top_coarse.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| (a.2, a.1).cmp(&(b.2, b.1))));
        top_coarse.truncate(3);

        // --- Stage 2: Exact 1x 9x5 blur + integral over tight ROI around top coarse hit ---
        let mut bx0 = i32::MAX;
        let mut by0 = i32::MAX;
        let mut bx1 = i32::MIN;
        let mut by1 = i32::MIN;
        for b in &score_blocks {
            bx0 = bx0.min(b.area[0]);
            by0 = by0.min(b.area[1]);
            bx1 = bx1.max(b.area[2]);
            by1 = by1.max(b.area[3]);
        }

        let eval_fine_around = |scratch: &mut Vec<u32>, cx: i32, cy: i32| -> Option<(f64, i32, i32)> {
            let rx0 = (bx0 + cx - coarse).max(0) as usize;
            let ry0 = (by0 + cy - coarse).max(0) as usize;
            let rx1 = (bx1 + cx + coarse).min(w as i32) as usize;
            let ry1 = (by1 + cy + coarse).min(h as i32) as usize;
            let rw = rx1.saturating_sub(rx0);
            let rh = ry1.saturating_sub(ry0);
            if rw == 0 || rh == 0 {
                return None;
            }
            let rstride = rw + 1;
            let rneeded = rstride * (rh + 1);
            if scratch.len() < rneeded {
                scratch.resize(rneeded, 0);
            } else {
                scratch[..rstride].fill(0);
            }
            let rint = &mut scratch[..rneeded];

            let vx0 = rx0.saturating_sub(3);
            let vx1 = (rx1 + 2).min(w);
            let vw = vx1 - vx0;

            const RBAND: usize = 64;
            #[cfg(feature = "parallel")]
            let rband_iter = rint[rstride..].par_chunks_mut(rstride * RBAND);
            #[cfg(not(feature = "parallel"))]
            let rband_iter = rint[rstride..].chunks_mut(rstride * RBAND);
            rband_iter
                .enumerate()
                .for_each(|(band, band_rows)| {
                    let y_start = ry0 + band * RBAND;
                    let mut v_acc = vec![0u8; vw];
                    let lo = y_start.saturating_sub(4);
                    let hi = (y_start + 4).min(h - 1);
                    for yy in lo..=hi {
                        let src_row = &pixels[yy * w + vx0..yy * w + vx1];
                        for (slot, &px) in v_acc.iter_mut().zip(src_row) {
                            *slot += u8::from(px < ink_level);
                        }
                    }
                    // Safe interior range of lx where [gx - 2 ..= gx + 2] lies inside [vx0 .. vx1).
                    let interior_lo = (vx0 + 2).saturating_sub(rx0).min(rw);
                    let interior_hi = vx1.saturating_sub(2).saturating_sub(rx0).min(rw);
                    for (local, out_row) in band_rows.chunks_mut(rstride).enumerate() {
                        let y = y_start + local;
                        out_row[0] = 0;
                        let mut row_sum = 0u32;
                        for lx in 0..interior_lo {
                            let gx = rx0 + lx;
                            let mut h_acc = 0u32;
                            for dx in -2isize..=2 {
                                let sx = (gx as isize + dx).clamp(0, w as isize - 1) as usize;
                                h_acc += u32::from(v_acc[sx - vx0]);
                            }
                            row_sum += h_acc;
                            out_row[lx + 1] = row_sum;
                        }
                        if interior_hi > interior_lo {
                            let base = rx0 + interior_lo - vx0;
                            let mut h_acc = u32::from(v_acc[base - 2])
                                + u32::from(v_acc[base - 1])
                                + u32::from(v_acc[base])
                                + u32::from(v_acc[base + 1])
                                + u32::from(v_acc[base + 2]);
                            row_sum += h_acc;
                            out_row[interior_lo + 1] = row_sum;
                            for lx in (interior_lo + 1)..interior_hi {
                                let p = rx0 + lx - vx0;
                                h_acc = h_acc + u32::from(v_acc[p + 2]) - u32::from(v_acc[p - 3]);
                                row_sum += h_acc;
                                out_row[lx + 1] = row_sum;
                            }
                        }
                        for lx in interior_hi.max(interior_lo)..rw {
                            let gx = rx0 + lx;
                            let mut h_acc = 0u32;
                            for dx in -2isize..=2 {
                                let sx = (gx as isize + dx).clamp(0, w as isize - 1) as usize;
                                h_acc += u32::from(v_acc[sx - vx0]);
                            }
                            row_sum += h_acc;
                            out_row[lx + 1] = row_sum;
                        }
                        let add = y + 5;
                        if add < h && y >= 4 {
                            let row_add = &pixels[add * w + vx0..add * w + vx1];
                            let row_sub = &pixels[(y - 4) * w + vx0..(y - 4) * w + vx1];
                            for ((slot, &a), &s) in v_acc.iter_mut().zip(row_add).zip(row_sub) {
                                *slot = *slot + u8::from(a < ink_level) - u8::from(s < ink_level);
                            }
                        } else {
                            if add < h {
                                let row_add = &pixels[add * w + vx0..add * w + vx1];
                                for (slot, &px) in v_acc.iter_mut().zip(row_add) {
                                    *slot += u8::from(px < ink_level);
                                }
                            }
                            if y >= 4 {
                                let row_sub = &pixels[(y - 4) * w + vx0..(y - 4) * w + vx1];
                                for (slot, &px) in v_acc.iter_mut().zip(row_sub) {
                                    *slot -= u8::from(px < ink_level);
                                }
                            }
                        }
                    }
                });

            for y in 1..rh {
                let (prev_row, cur_row) = rint[y * rstride..].split_at_mut(rstride);
                for (dst, &src) in cur_row[..rstride].iter_mut().zip(&prev_row[..rstride]) {
                    *dst += src;
                }
            }

            let rect_sum_roi = |x0: i32, y0: i32, x1: i32, y1: i32| -> u32 {
                let xa = (x0 as usize) - rx0;
                let ya = (y0 as usize) - ry0;
                let xb = (x1 as usize) - rx0;
                let yb = (y1 as usize) - ry0;
                rint[yb * rstride + xb] + rint[ya * rstride + xa]
                    - rint[ya * rstride + xb]
                    - rint[yb * rstride + xa]
            };

            let mut best: Option<(f64, i32, i32)> = None;
            for dy in (cy - coarse)..=(cy + coarse) {
                for dx in (cx - coarse)..=(cx + coarse) {
                    let (mut cell_sum, mut cell_area, mut gap_sum, mut gap_area, mut visible) =
                        (0u64, 0.0f64, 0u64, 0.0f64, 0.0f64);
                    for block in &score_blocks {
                        let (ax, ay) = (block.area[0] + dx, block.area[1] + dy);
                        let (ax1, ay1) = (block.area[2] + dx, block.area[3] + dy);
                        if ax < 0 || ay < 0 || ax1 > w as i32 || ay1 > h as i32 {
                            continue;
                        }
                        visible += block.cell_area;
                        let area_sum = u64::from(rect_sum_roi(ax, ay, ax1, ay1));
                        let mut cells = 0u64;
                        for cell in &block.cells {
                            cells += u64::from(rect_sum_roi(
                                ax + cell[0],
                                ay + cell[1],
                                ax + cell[2],
                                ay + cell[3],
                            ));
                        }
                        cell_sum += cells;
                        gap_sum += area_sum - cells;
                        cell_area += block.cell_area;
                        gap_area += block.area_area - block.cell_area;
                    }
                    if cell_area >= 400.0 && gap_area >= 400.0 && visible >= min_visible {
                        let s = 2.0 * (cell_sum as f64 / cell_area - gap_sum as f64 / gap_area) / 45.0;
                        if best.map_or(true, |b| s > b.0) {
                            best = Some((s, dx, dy));
                        }
                    }
                }
            }
            best
        };

        let mut best: Option<(f64, i32, i32)> = None;
        for &(_, cx, cy) in &top_coarse {
            if let Some(cand) = eval_fine_around(&mut scratch, cx, cy) {
                if best.map_or(true, |b| cand.0 > b.0) {
                    best = Some(cand);
                }
                // Once the top coarse peak produces a strong match, skip secondary peaks.
                if cand.0 >= 0.25 {
                    break;
                }
            }
        }
        let Some((score, ox, oy)) = best else {
            return Err(Error::Registration(
                "no printed content found to align on".into(),
            ));
        };
        if score < 0.15 {
            return Err(Error::Registration(
                "the printed content does not match this template".into(),
            ));
        }
        let (offset_x, offset_y) = (ox as f64, oy as f64);

        Ok(Registration {
            transform: Homography::scale_translate(1.0, 1.0, offset_x, offset_y),
            mode: AlignmentMode::ContentAligned,
            template_points: Vec::new(),
            image_points: Vec::new(),
            residuals: Vec::new(),
            max_residual: offset_x.hypot(offset_y),
            rotation_deg: 0.0,
            scale_x: 1.0,
            scale_y: 1.0,
        })
    })();
    CONTENT_INTEGRAL_SCRATCH.with(|cell| {
        let prev = cell.take();
        cell.set(if scratch.capacity() >= prev.capacity() {
            scratch
        } else {
            prev
        });
    });
    result
}

/// Fits the scan to the template page: corner marks first, printed content as
/// the fallback. The error of whichever path was tried first is reported when
/// both refuse, so a wrong-page scan still says "no corner mark near …".
///
/// The two paths also meet in the middle: when the marks cannot be found from
/// the template's own positions (a sheet shifted inside the frame moves every
/// mark out of its declared window), the content alignment already knows where
/// the printed grid landed, and that offset is enough to find the marks and fit
/// them properly. The geometric fit is used only when it agrees with the offset,
/// so a scan whose corners are genuinely torn off keeps the plain content
/// reading.
pub fn register(page: &Page, scan: &Gray, options: DetectOptions) -> Result<Registration> {
    register_inner(page, scan, options, true)
}

fn register_inner(
    page: &Page,
    scan: &Gray,
    options: DetectOptions,
    enforce_extra_marks: bool,
) -> Result<Registration> {
    if prefers_quarter_turn(page, scan) {
        match register_rotated_pair_inner(page, scan, options, enforce_extra_marks) {
            Ok(reg) => Ok(reg),
            Err(rot_err) => {
                register_pair_inner(page, scan, options, enforce_extra_marks).map_err(|_| rot_err)
            }
        }
    } else {
        match register_pair_inner(page, scan, options, enforce_extra_marks) {
            Ok(reg) => Ok(reg),
            Err(err) => {
                register_rotated_pair_inner(page, scan, options, enforce_extra_marks)
                    .map_err(|_| err)
            }
        }
    }
}

/// True when the template and scan clearly have transposed aspect ratios
/// (landscape vs portrait), meaning a 90° or 270° rotation should be tried
/// before 0°/180°.
fn prefers_quarter_turn(page: &Page, scan: &Gray) -> bool {
    let Some(extent) = page.extent() else {
        return false;
    };
    let (tw, th) = (extent.width(), extent.height());
    let (sw, sh) = (scan.width() as f64, scan.height() as f64);
    if tw <= 0.0 || th <= 0.0 || sw <= 0.0 || sh <= 0.0 {
        return false;
    }
    let template_landscape = tw > th * 1.15;
    let template_portrait = th > tw * 1.15;
    let scan_landscape = sw > sh * 1.15;
    let scan_portrait = sh > sw * 1.15;
    (template_landscape && scan_portrait) || (template_portrait && scan_landscape)
}

/// Tries 90° clockwise and 270° clockwise (via 180° of the 90°-rotated raster)
/// and restores the winning transform back into `scan` coordinates.
fn register_rotated_pair_inner(
    page: &Page,
    scan: &Gray,
    options: DetectOptions,
    enforce_extra_marks: bool,
) -> Result<Registration> {
    let rotated = scan.rotate_90();
    let mut registration = register_pair_inner(page, &rotated, options, enforce_extra_marks)?;
    crate::orientation::restore_coordinates(
        &mut registration,
        scan,
        crate::orientation::QuarterTurn::Deg90,
    );
    Ok(registration)
}

/// Registers `scan` against `page` as a candidate sibling page for wrong-page
/// rejection, reusing the four-orientation strategy while bypassing the
/// extra-mark missing count gate so a front scan with obscured mid marks can
/// still be recognized by its layout and printed `PNO`.
pub(crate) fn register_candidate(
    page: &Page,
    scan: &Gray,
    options: DetectOptions,
    check_back_flip: bool,
) -> Result<Registration> {
    let attempt = |enforce| {
        if check_back_flip {
            register_inner(page, scan, options, enforce)
        } else {
            register_upright_inner(page, scan, options, enforce)
        }
    };
    attempt(true).or_else(|error| {
        if page.marks.len() >= 5 {
            attempt(false)
        } else {
            Err(error)
        }
    })
}

fn register_pair_inner(
    page: &Page,
    scan: &Gray,
    options: DetectOptions,
    enforce_extra_marks: bool,
) -> Result<Registration> {
    let upright = register_upright_inner(page, scan, options, enforce_extra_marks);
    let mut cached_normal_score: Option<f64> = None;
    if let Ok(ref normal) = upright {
        // When a page declares no cells at all (e.g. an empty reverse side),
        // both orientation layout scores are identically 0.0, so inverted
        // registration can never beat normal + 2.0.
        if !page.blocks.iter().any(|b| !b.cells.is_empty()) {
            return upright;
        }
        let w = scan.width() as f64;
        let h = scan.height() as f64;
        let m = normal.transform.coefficients();
        let flipped = Homography::from_coefficients([
            w * m[6] - m[0],
            w * m[7] - m[1],
            w * m[8] - m[2],
            h * m[6] - m[3],
            h * m[7] - m[4],
            h * m[8] - m[5],
            m[6],
            m[7],
            m[8],
        ]);
        // Fast sparse orientation probe first (~15 µs): if clearly upright,
        // skip both full layout_score and the 180-degree copy/re-registration.
        let fast_normal = crate::layout::fast_layout_probe(page, scan, &normal.transform);
        if fast_normal > 12.0 {
            let fast_flipped = crate::layout::fast_layout_probe(page, scan, &flipped);
            if fast_normal > fast_flipped + 8.0 {
                return upright;
            }
        }
        let normal_score = crate::orientation::layout_score(page, scan, &normal.transform);
        cached_normal_score = Some(normal_score);
        if normal_score > 10.0 {
            let flipped_score = crate::orientation::layout_score(page, scan, &flipped);
            if normal_score > flipped_score + 5.0 {
                return upright;
            }
        }
    }
    let rotated = scan.rotate_180();
    let inverted = register_upright_inner(page, &rotated, options, enforce_extra_marks);
    match (upright, inverted) {
        (Ok(normal), Ok(mut upside_down)) => {
            let normal_score = cached_normal_score
                .unwrap_or_else(|| crate::orientation::layout_score(page, scan, &normal.transform));
            let inverted_score =
                crate::orientation::layout_score(page, &rotated, &upside_down.transform);
            if inverted_score > normal_score + 2.0 {
                crate::orientation::restore_coordinates(
                    &mut upside_down,
                    scan,
                    crate::orientation::QuarterTurn::Deg180,
                );
                Ok(upside_down)
            } else {
                Ok(normal)
            }
        }
        (Err(_), Ok(mut upside_down)) => {
            crate::orientation::restore_coordinates(
                &mut upside_down,
                scan,
                crate::orientation::QuarterTurn::Deg180,
            );
            Ok(upside_down)
        }
        (normal, Err(_)) => normal,
    }
}

pub(crate) fn register_upright(
    page: &Page,
    scan: &Gray,
    options: DetectOptions,
) -> Result<Registration> {
    register_upright_inner(page, scan, options, true)
}

/// A page with extra structural fiducial marks (beyond the 4 outer corners)
/// should not accept a corner-registered match missing 2+ marks (e.g. a
/// 4-corner reverse side matching a 6-mark front template). Single
/// folded-corner sheets only miss 1 mark and remain accepted.
fn has_enough_marks(page: &Page, registration: &Registration, enforce_extra_marks: bool) -> bool {
    !(enforce_extra_marks
        && registration.mode == AlignmentMode::CornerRegistered
        && page.marks.len() >= 5
        && registration.image_points.len() + 2 <= page.marks.len())
}

fn register_upright_inner(
    page: &Page,
    scan: &Gray,
    options: DetectOptions,
    enforce_extra_marks: bool,
) -> Result<Registration> {
    let registration = match register_by_marks(page, scan, options, enforce_extra_marks) {
        Ok(registration) => Ok(registration),
        Err(mark_error) => {
            if let Some(registration) =
                register_by_global_marks(page, scan, options, enforce_extra_marks, &[0.55])
            {
                Ok(registration)
            } else {
                let content_fallback = register_by_content(page, scan, options).ok().map(|shifted| {
                    register_by_marks_from(page, scan, &shifted, options).unwrap_or(shifted)
                });
                match content_fallback {
                    Some(reg)
                        if reg.mode == AlignmentMode::CornerRegistered
                            && has_enough_marks(page, &reg, enforce_extra_marks) =>
                    {
                        Ok(reg)
                    }
                    other => {
                        if let Some(registration) = register_by_global_marks(
                            page,
                            scan,
                            options,
                            enforce_extra_marks,
                            &[0.40],
                        ) {
                            Ok(registration)
                        } else {
                            other.ok_or(mark_error)
                        }
                    }
                }
            }
        }
    }?;
    if enforce_extra_marks
        && registration.mode == AlignmentMode::ContentAligned
        && page.marks.len() >= 6
        && has_answer_cells(page)
        && has_partial_marks(page, scan, &registration.transform, options)
    {
        return Err(Error::Registration(
            "partial registration marks cannot be replaced by content alignment".into(),
        ));
    }
    if !has_enough_marks(page, &registration, enforce_extra_marks) {
        return Err(Error::Registration(format!(
            "matched only {} of {} declared registration marks",
            registration.image_points.len(),
            page.marks.len()
        )));
    }
    // A strongly rescaled corner-mark match (e.g. a larger reverse side whose
    // four corners share the same aspect ratio as the front), a partial-mark
    // match, or a content-only fallback must also be backed by the page's
    // declared answer layout when the page has one.
    let missing_marks = registration.mode == AlignmentMode::CornerRegistered
        && registration.image_points.len() < page.marks.len();
    if has_answer_cells(page)
        && (registration.mode == AlignmentMode::ContentAligned
            || missing_marks
            || (registration.scale_x - 1.0).abs() > 0.15
            || (registration.scale_y - 1.0).abs() > 0.15)
        && crate::orientation::layout_score(page, scan, &registration.transform) <= 2.0
    {
        return Err(Error::Registration(
            "registered marks do not match this page's answer layout".into(),
        ));
    }
    Ok(registration)
}

fn has_partial_marks(
    page: &Page,
    scan: &Gray,
    transform: &Homography,
    options: DetectOptions,
) -> bool {
    let mut search = DarknessSearch::new();
    let count = page
        .marks
        .iter()
        .filter_map(|mark| Corner::of(mark, page))
        .filter(|corner| {
            let p = transform.apply(corner.point);
            let size = corner.size;
            let bounds = Rect::new(p.x, p.y, p.x, p.y).expand(size * 0.65);
            darkness_mark_in_bounds(scan, bounds, size, options, &mut search)
                .is_some_and(|hit| solid_core(scan, hit, size, options.min_mark_darkness))
        })
        .count();
    count >= 3 && count + 2 <= page.marks.len()
}

pub(crate) fn has_answer_cells(page: &Page) -> bool {
    page.blocks.iter().any(|b| !b.cells.is_empty())
}

/// Global corner-mark fallback for scans where the printed sheet is strongly
/// scaled or shifted inside the scan frame (e.g. wide asymmetric scanner
/// margins) so local search near the template's nominal positions cannot reach
/// the marks.
///
/// Finds isolated solid dark blobs on a 2x-downsampled binary integral image,
/// hypotheses similarity transforms from template diagonal corner pairs, and
/// feeds the best consensus into the standard refinement & validation pipeline.
fn register_by_global_marks(
    page: &Page,
    scan: &Gray,
    options: DetectOptions,
    enforce_extra_marks: bool,
    probe_ratios: &[f64],
) -> Option<Registration> {
    let corners: Vec<Corner> = page
        .marks
        .iter()
        .filter_map(|mark| Corner::of(mark, page))
        .collect();
    if corners.len() < 3 {
        return None;
    }

    let mut sizes: Vec<f64> = corners.iter().map(|c| c.size).collect();
    sizes.sort_by(f64::total_cmp);
    let mark_size = sizes[sizes.len() / 2].max(8.0);

    let (w, h) = (scan.width(), scan.height());
    let w2 = w / 2;
    let h2 = h / 2;
    if w2 < 16 || h2 < 16 {
        return None;
    }

    // Estimate paper brightness (90th percentile) to derive an ink threshold.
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
    let mut paper = 200u8;
    for (val, &count) in hist.iter().enumerate() {
        acc += count as usize;
        if acc > target_rank {
            paper = (val as u8).max(1);
            break;
        }
    }
    let ink_level = (f64::from(paper) - 55.0).max(1.0) as u8;

    // 2x-downsampled binary ink integral image (0..=4 per 2x2 block).
    let stride2 = w2 + 1;
    let mut int2 = vec![0u32; stride2 * (h2 + 1)];
    for y2 in 0..h2 {
        let r0 = &pixels[(y2 * 2) * w..(y2 * 2) * w + w2 * 2];
        let r1 = &pixels[(y2 * 2 + 1) * w..(y2 * 2 + 1) * w + w2 * 2];
        let row_off = (y2 + 1) * stride2;
        let prev_off = y2 * stride2;
        let mut row_sum = 0u32;
        for x2 in 0..w2 {
            let x = x2 * 2;
            let dark = u32::from(r0[x] < ink_level)
                + u32::from(r0[x + 1] < ink_level)
                + u32::from(r1[x] < ink_level)
                + u32::from(r1[x + 1] < ink_level);
            row_sum += dark;
            int2[row_off + x2 + 1] = int2[prev_off + x2 + 1] + row_sum;
        }
    }

    // Pick up to two widest-separated template corner pairs (the two diagonals
    // of a 4-corner sheet) so a folded corner still leaves one intact pair.
    let mut pairs: Vec<(usize, usize, f64)> = Vec::new();
    for i in 0..corners.len() {
        for j in (i + 1)..corners.len() {
            pairs.push((i, j, corners[i].point.distance(corners[j].point)));
        }
    }
    pairs.sort_by(|a, b| b.2.total_cmp(&a.2));
    let mut anchor_pairs: Vec<(usize, usize)> = Vec::new();
    for (i, j, _) in pairs {
        if anchor_pairs.is_empty()
            || anchor_pairs
                .iter()
                .all(|&(a, b)| a != i && a != j && b != i && b != j)
        {
            anchor_pairs.push((i, j));
            if anchor_pairs.len() == 2 {
                break;
            }
        }
    }

    for &probe_ratio in probe_ratios {
        if let Some(reg) = register_by_global_marks_probe(
            page,
            scan,
            options,
            enforce_extra_marks,
            &corners,
            &anchor_pairs,
            mark_size,
            probe_ratio,
            &int2,
            w2,
            h2,
            stride2,
        ) {
            return Some(reg);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn register_by_global_marks_probe(
    page: &Page,
    scan: &Gray,
    options: DetectOptions,
    enforce_extra_marks: bool,
    corners: &[Corner<'_>],
    anchor_pairs: &[(usize, usize)],
    mark_size: f64,
    probe_ratio: f64,
    int2: &[u32],
    w2: usize,
    h2: usize,
    stride2: usize,
) -> Option<Registration> {
    let rect_sum = |x0: usize, y0: usize, x1: usize, y1: usize| -> u32 {
        int2[y1 * stride2 + x1] + int2[y0 * stride2 + x0]
            - int2[y0 * stride2 + x1]
            - int2[y1 * stride2 + x0]
    };

    // Inner probe box sized to `probe_ratio` of nominal mark size at 2x scale
    // so scaled marks still fill it completely; outer ring rejects large dark
    // scanner borders and dense text blocks.
    let probe = ((mark_size * probe_ratio) / 2.0).round().clamp(4.0, 20.0) as usize;
    let outer_pad = (probe * 2).max(6);
    if w2 <= probe + outer_pad * 2 || h2 <= probe + outer_pad * 2 {
        return None;
    }
    let inner_max = (probe * probe * 4) as u32;
    let inner_min = (inner_max * 75) / 100;

    let mut raw_hits: Vec<(f64, f64, u32)> = Vec::new();
    let step = (probe / 2).max(2);
    let mut y = outer_pad;
    while y + probe + outer_pad <= h2 {
        let mut x = outer_pad;
        while x + probe + outer_pad <= w2 {
            let inner = rect_sum(x, y, x + probe, y + probe);
            if inner >= inner_min {
                let ox0 = x - outer_pad;
                let oy0 = y - outer_pad;
                let ox1 = x + probe + outer_pad;
                let oy1 = y + probe + outer_pad;
                let outer = rect_sum(ox0, oy0, ox1, oy1);
                let ring_pixels = ((ox1 - ox0) * (oy1 - oy0) - probe * probe) * 4;
                let ring_dark = outer.saturating_sub(inner);
                if (ring_dark as usize) * 100 <= ring_pixels * 42 {
                    let cx = (x as f64 + probe as f64 * 0.5) * 2.0;
                    let cy = (y as f64 + probe as f64 * 0.5) * 2.0;
                    raw_hits.push((cx, cy, inner));
                }
            }
            x += step;
        }
        y += step;
    }
    if raw_hits.len() < 3 {
        return None;
    }

    // Cluster nearby hits into isolated mark centroids.
    let cluster_r = (mark_size * 1.8).max(32.0);
    let mut clusters: Vec<(f64, f64, f64)> = Vec::new(); // (sum_x, sum_y, weight)
    for (cx, cy, score) in raw_hits {
        let w = f64::from(score);
        if let Some(c) = clusters.iter_mut().find(|c| {
            let mx = c.0 / c.2;
            let my = c.1 / c.2;
            (mx - cx).abs() < cluster_r && (my - cy).abs() < cluster_r
        }) {
            c.0 += cx * w;
            c.1 += cy * w;
            c.2 += w;
        } else {
            clusters.push((cx * w, cy * w, w));
        }
    }
    clusters.sort_by(|a, b| b.2.total_cmp(&a.2));
    clusters.truncate(40);
    let candidates: Vec<Point> = clusters
        .into_iter()
        .map(|(sx, sy, sw)| Point::new(sx / sw, sy / sw))
        .collect();
    if candidates.len() < 3 {
        return None;
    }

    let max_rot_rad = 15.0f64.to_radians();
    let mut best_guesses: Vec<(usize, f64, Homography)> = Vec::new();
    for &(ai, bi) in anchor_pairs {
        let ta = corners[ai].point;
        let tb = corners[bi].point;
        let d_tpl = ta.distance(tb);
        if d_tpl < 10.0 {
            continue;
        }
        let tpl_angle = (tb.y - ta.y).atan2(tb.x - ta.x);
        for (ci, &pa) in candidates.iter().enumerate() {
            for (cj, &pb) in candidates.iter().enumerate() {
                if ci == cj {
                    continue;
                }
                let d_img = pa.distance(pb);
                let scale = d_img / d_tpl;
                if !(0.65..=1.55).contains(&scale) {
                    continue;
                }
                let img_angle = (pb.y - pa.y).atan2(pb.x - pa.x);
                let mut d_ang = (img_angle - tpl_angle).abs();
                if d_ang > std::f64::consts::PI {
                    d_ang = std::f64::consts::TAU - d_ang;
                }
                if d_ang > max_rot_rad {
                    continue;
                }
                let Ok(guess) = Homography::fit_similarity(&[ta, tb], &[pa, pb]) else {
                    continue;
                };
                let tol = (mark_size * scale * 1.6).max(28.0);
                let mut matched = 0usize;
                let mut err_sum = 0.0f64;
                for corner in corners {
                    let pred = guess.apply(corner.point);
                    if let Some(d) = candidates
                        .iter()
                        .map(|c| c.distance(pred))
                        .reduce(f64::min)
                        .filter(|&d| d <= tol)
                    {
                        matched += 1;
                        err_sum += d;
                    }
                }
                if matched >= 3 {
                    best_guesses.push((matched, err_sum / matched as f64, guess));
                }
            }
        }
    }
    if best_guesses.is_empty() {
        return None;
    }
    best_guesses.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.total_cmp(&b.1)));

    // Try up to 4 distinct top guesses through the full mark refinement &
    // plausibility pipeline.
    let mut clipped = None;
    let mut tried_origins: Vec<Point> = Vec::new();
    for (_, _, guess) in best_guesses {
        if tried_origins.len() >= 4 {
            break;
        }
        let origin = guess.apply(Point::new(0.0, 0.0));
        if tried_origins.iter().any(|o| o.distance(origin) < 20.0) {
            continue;
        }
        tried_origins.push(origin);
        let mut found = locate_all(scan, corners, &guess, options);
        if found.iter().filter(|p| p.is_some()).count() < 3 {
            continue;
        }
        if !on_ink(scan, corners, &found, &guess, options) {
            continue;
        }
        if clipped.is_none() {
            clipped = clipped_mark_fit(page, scan, corners, &found, &guess, options);
        }
        let Ok(coherent) = fit_consistent(corners, &mut found) else {
            continue;
        };
        let mut refined = refine_from(scan, corners, &coherent, &found, options);
        let Ok(best) = fit_consistent(corners, &mut refined) else {
            continue;
        };
        if let Ok(reg) = finish_from(corners, best) {
            if has_enough_marks(page, &reg, enforce_extra_marks) {
                return Some(reg);
            }
        }
    }
    clipped
}

fn clipped_mark_fit(
    page: &Page,
    scan: &Gray,
    corners: &[Corner],
    found: &[Option<Point>],
    guess: &Homography,
    options: DetectOptions,
) -> Option<Registration> {
    if corners.len() < 6 || !has_answer_cells(page) {
        return None;
    }
    let scale = coarse_scale(guess);
    for (skip, corner) in corners.iter().enumerate() {
        let radius = corner.size * scale;
        let near_edge = |p: Point, margin: f64| {
            p.x.min(p.y)
                .min(scan.width() as f64 - p.x)
                .min(scan.height() as f64 - p.y)
                < margin
        };
        if !near_edge(guess.apply(corner.point), radius * 2.0) {
            continue;
        }
        let (src, dst): (Vec<_>, Vec<_>) = corners
            .iter()
            .zip(found)
            .enumerate()
            .filter_map(|(i, (c, hit))| {
                let p = (*hit)?;
                let size = c.size * scale;
                (i != skip
                    && p.distance(guess.apply(c.point)) <= size * 2.0
                    && mark_ink(scan, p, size) >= options.min_mark_darkness)
                    .then_some((c.point, p))
            })
            .unzip();
        if src.len() + 1 != corners.len() {
            continue;
        }
        let Ok(transform) = Homography::fit(&src, &dst) else {
            continue;
        };
        let predicted = transform.apply(corner.point);
        if !near_edge(predicted, radius * 0.5)
            || predicted.distance(guess.apply(corner.point)) > radius * 2.0
        {
            continue;
        }
        let Ok(reg) = finish(transform, src, dst) else {
            continue;
        };
        if !reg.is_implausible(radius)
            && reg.max_residual < radius * 0.2
            && crate::orientation::layout_score(page, scan, &transform) > 10.0
        {
            return Some(reg);
        }
    }
    None
}

/// Retries the corner marks from a content-aligned registration.
///
/// The marks are searched around where the printed content says they are
/// instead of where the template alone says, which is what a sheet shifted
/// inside the frame needs. `None` means the marks could not be located that way
/// either, and the caller keeps the content reading.
fn register_by_marks_from(
    page: &Page,
    scan: &Gray,
    approximate: &Registration,
    options: DetectOptions,
) -> Option<Registration> {
    let corners: Vec<Corner> = page
        .marks
        .iter()
        .filter_map(|mark| Corner::of(mark, page))
        .collect();
    if corners.len() < 3 {
        return None;
    }
    let found = locate_all(scan, &corners, &approximate.transform, options);
    if found.iter().filter(|point| point.is_some()).count() < 3 {
        return None;
    }
    if !on_ink(scan, &corners, &found, &approximate.transform, options) {
        return None;
    }
    // A content offset is a pure translation, so it is only a starting point:
    // the marks are re-located from the fit before the fit is accepted.
    let mut refined = found;
    for _ in 0..2 {
        let probe = fit_consistent(&corners, &mut refined).ok()?;
        refined = refine_from(scan, &corners, &probe, &refined, options);
    }
    let best = fit_consistent(&corners, &mut refined).ok()?;
    // A fit that disagrees with the content offset by more than a couple of
    // marks has latched onto blobs the printed grid does not explain.
    let origin = Point::new(0.0, 0.0);
    let drift = best
        .transform
        .apply(origin)
        .distance(approximate.transform.apply(origin));
    let mark = corners.iter().map(|c| c.size).fold(0.0f64, f64::max);
    if drift > (mark * best.scale * 2.0).max(40.0) {
        return None;
    }
    finish_from(&corners, best).ok()
}

/// One corner mark, in template space, with everything the searches need.
struct Corner<'a> {
    /// Template point the detection is compared against.
    point: Point,
    /// Mark size in template units.
    size: f64,
    patch: Option<&'a Gray2>,
    /// Declared search window for a window-style mark, in template space.
    window: Option<Rect>,
}

impl<'a> Corner<'a> {
    fn of(mark: &'a crate::template::Mark, page: &Page) -> Option<Self> {
        let found = mark.found?;
        Some(Self {
            point: mark_point(mark, found),
            size: mark_size(mark, page),
            patch: mark.patch.as_ref(),
            window: mark.window.then_some(found),
        })
    }

    /// The window as it falls on the scan. A window-style mark's box is declared
    /// in template space, and a rotated or shifted scan moves it, so the box is
    /// carried through the current guess instead of being used as it stands.
    fn window_at(&self, transform: &Homography) -> Option<Rect> {
        self.window.map(|rect| transformed_box(transform, rect))
    }

    /// Radius of the first search. A window-style mark may sit anywhere in its
    /// strip, so the recorded position is not a starting point the search may
    /// tighten around; the sweep has to cover the whole strip.
    fn initial_radius(&self) -> f64 {
        match self.window {
            Some(window) => (window.width().max(window.height()) / self.size.max(1.0)).max(3.0),
            None => 3.0,
        }
    }
}

/// The smallest axis-aligned box holding `rect` after `transform`.
fn transformed_box(transform: &Homography, rect: Rect) -> Rect {
    bounding_box(rect.as_points().into_iter().map(|p| transform.apply(p)))
}

/// Searches every mark from `guess`, in corner order.
///
/// A mark that is not found comes back as `None`: a folded or cropped corner
/// has no ink where the layout says one belongs, which is exactly the case the
/// three-mark fit exists for.
fn locate_all(
    scan: &Gray,
    corners: &[Corner],
    guess: &Homography,
    options: DetectOptions,
) -> Vec<Option<Point>> {
    let scale = coarse_scale(guess);
    #[cfg(feature = "parallel")]
    let corners_iter = corners.par_iter();
    #[cfg(not(feature = "parallel"))]
    let corners_iter = corners.iter();
    corners_iter
        .map(|corner| {
            let mut search = DarknessSearch::new();
            locate_one(scan, corner, guess, scale, options, &mut search)
        })
        .collect()
}

/// Locates one mark by escalating the search radius.
fn locate_one(
    scan: &Gray,
    corner: &Corner,
    guess: &Homography,
    scale: f64,
    options: DetectOptions,
    search: &mut DarknessSearch,
) -> Option<Point> {
    let expected = guess.apply(corner.point);
    let size = corner.size * scale;
    let window = corner.window_at(guess);
    let mut last_span: Option<isize> = None;
    let first = corner.initial_radius();
    // When `window` is None, `locate_mark` rejects any darkness hit further than
    // `tolerance = (size * 1.5).max(20.0)` from `expected`. Since `first >= 3.0`,
    // the first sweep already covers `3 * size > tolerance`; escalating to 6/12/24
    // only adds points outside tolerance, so only the stamp correlation needs to
    // escalate.
    let mut darkness_done = false;
    for radius in [first, first.max(6.0), first.max(12.0), 24.0] {
        let attempt = DetectOptions {
            search_radius: radius,
            ..options
        };
        let span = stamp_span(size, &attempt);
        let attempt_patch = if last_span == Some(span) {
            None
        } else {
            corner.patch
        };
        last_span = Some(span);
        let skip_darkness = window.is_none() && darkness_done;
        darkness_done = true;
        if skip_darkness {
            if let Some(patch) = attempt_patch {
                if let Some(hit) = locate_by_patch(scan, expected, size, patch, attempt) {
                    let tolerance = (size.max(4.0) * 1.5).max(20.0);
                    if hit.distance(expected) <= tolerance * 2.0
                        && has_paper_border(scan, hit, size.max(4.0), attempt.min_mark_darkness)
                    {
                        return Some(hit);
                    }
                }
            }
            continue;
        }
        if let Some(point) =
            locate_mark(scan, expected, size, attempt_patch, window, attempt, search)
        {
            return Some(point);
        }
    }
    None
}

/// A fit over the located marks, with what the rest of the path needs to know.
struct Coherent {
    transform: Homography,
    /// Scale of the fit, in scan pixels per template unit.
    scale: f64,
    template_points: Vec<Point>,
    image_points: Vec<Point>,
    misfit: f64,
}

fn fit_three(
    src: &[Point],
    dst: &[Point],
    missing: Option<Point>,
    similarity: &Homography,
) -> Result<Homography> {
    let affine = Homography::fit_affine(src, dst)?;
    let Some(point) = missing else {
        return Ok(affine);
    };
    let extrapolated = affine.apply(point);
    let constrained = similarity.apply(point);
    let estimate = Point::new(
        (extrapolated.x + constrained.x) / 2.0,
        (extrapolated.y + constrained.y) / 2.0,
    );
    Homography::fit(
        &[src[0], src[1], src[2], point],
        &[dst[0], dst[1], dst[2], estimate],
    )
}

/// Fits the located marks, dropping detections the fit cannot explain.
///
/// A mark picked up from handwriting or a crease can be dark enough to win its
/// own search while sitting far from the layout the other marks describe. The
/// fit is therefore iterated: the worst offender is dropped while it sits
/// further from the prediction than a mark's own size, so the transform follows
/// the marks that agree instead of splitting the difference. Three agreeing
/// marks are enough for an affine fit, which is what is left when a fold hides
/// a corner.
fn fit_consistent(corners: &[Corner], points: &mut [Option<Point>]) -> Result<Coherent> {
    fit_marks(corners, points, false)
}

fn fit_marks(
    corners: &[Corner],
    points: &mut [Option<Point>],
    extended: bool,
) -> Result<Coherent> {
    let tolerance = if extended { 0.5 } else { 0.3 };
    loop {
        let (src, dst): (Vec<_>, Vec<_>) = corners
            .iter()
            .zip(points.iter())
            .filter_map(|(corner, hit)| hit.map(|p| (corner.point, p)))
            .unzip();
        if src.len() < 3 {
            return Err(Error::Registration(
                "fewer than three corner marks were found".into(),
            ));
        }
        let similarity = Homography::fit_similarity(&src, &dst)?;
        let (index, misfit) = corners
            .iter()
            .zip(points.iter())
            .enumerate()
            .filter_map(|(i, (corner, hit))| {
                Some((i, similarity.apply(corner.point).distance((*hit)?)))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .expect("at least three marks were found");
        let transform = if src.len() == 3 {
            let missing = points
                .iter()
                .position(Option::is_none)
                .filter(|_| corners.len() == 4)
                .map(|i| corners[i].point);
            fit_three(&src, &dst, missing, &similarity)?
        } else {
            let corner = &corners[index];
            let width = corner.window.map_or(corner.size, Rect::width);
            let size = width.max(corner.size) * coarse_scale(&similarity);
            if misfit > (tolerance * size).max(8.0) {
                points[index] = None;
                continue;
            }
            let projective = Homography::fit(&src, &dst)?;
            let unsupported = extended && corners.iter().zip(points.iter()).any(|(corner, hit)| {
                hit.is_none()
                    && projective.apply(corner.point).distance(similarity.apply(corner.point))
                        > corner.size * coarse_scale(&similarity) * 0.5
            });
            if unsupported {
                similarity
            } else {
                projective
            }
        };
        return Ok(Coherent {
            transform,
            scale: coarse_scale(&transform),
            template_points: src,
            image_points: dst,
            misfit,
        });
    }
}

/// Fits the template's mark box onto the scan at the template's own nominal size,
/// scaled by `scale`.
///
/// The template and the scan are declared at the same pixel size, so the marks
/// land where the template says unless the printer or the scanner scaled the
/// sheet; the guess only has to absorb that, and centring the box on the frame
/// covers a sheet that sits on a larger platen.
fn fit_box_to_scan(box_: Rect, scale: f64, scan: &Gray) -> Homography {
    let tx = (scan.width() as f64 - box_.width() * scale) / 2.0;
    let ty = (scan.height() as f64 - box_.height() * scale) / 2.0;
    Homography::scale_translate(scale, scale, tx - box_.x0 * scale, ty - box_.y0 * scale)
}

/// True when the located marks sit on ink rather than on paper.
fn on_ink(
    scan: &Gray,
    corners: &[Corner],
    found: &[Option<Point>],
    guess: &Homography,
    options: DetectOptions,
) -> bool {
    let scale = coarse_scale(guess);
    found
        .iter()
        .zip(corners)
        .filter(|(point, corner)| {
            point.is_some_and(|p| {
                mark_ink(scan, p, (corner.size * scale).max(4.0)) >= options.min_mark_darkness * 1.5
            })
        })
        .count()
        >= 3
}

/// Mean darkness of the `size` square around `point`, on a 0..255 scale.
fn mark_ink(scan: &Gray, point: Point, size: f64) -> f64 {
    let half = (size * 0.4).round().max(1.0) as isize;
    mean_darkness(scan, point.x as isize, point.y as isize, half)
}

fn has_paper_border(scan: &Gray, point: Point, size: f64, min_darkness: f64) -> bool {
    // When `min_darkness` is relaxed below `DEFAULT_MIN_MARK_DARKNESS` for
    // padded JSON mark windows, reusing that low floor as the neighbor ceiling
    // would reject crisp marks sitting near thin printed lines or text. Scale
    // the paper ceiling with the mark's own darkness (capped at the default
    // floor) so strong marks tolerate nearby light print while faint uniform
    // gray shadows remain rejected.
    let center = mark_ink(scan, point, size);
    let border_limit = min_darkness.max((center * 0.4).min(DEFAULT_MIN_MARK_DARKNESS));
    let sides = [
        Point::new(point.x - size, point.y),
        Point::new(point.x + size, point.y),
        Point::new(point.x, point.y - size),
        Point::new(point.x, point.y + size),
    ];
    sides
        .iter()
        .filter(|&&side| mark_ink(scan, side, size) < border_limit)
        .count()
        >= 3
}

/// Registers using the corner marks.
///
/// Pass 1 locates each mark independently from two first guesses — the template
/// in place, or its mark box spread over the whole scan. Pass 2 fits the marks,
/// re-locates each one from the predicted position and fits again; the fitted
/// transform is what the caller applies.
///
/// Three marks are enough. A folded or torn corner hides its mark, and a fit
/// from the remaining three still recovers the rotation, scale and offset of the
/// sheet. The same rescue covers a detection that landed on handwriting: a mark
/// that no three-mark layout explains is dropped from the fit. A mark that was
/// missing in pass 1 is searched once more from the three-mark prediction, and
/// only a hit close to that prediction re-enters, so a hidden mark cannot drag
/// the transform.
fn register_by_marks(
    page: &Page,
    scan: &Gray,
    options: DetectOptions,
    enforce_extra_marks: bool,
) -> Result<Registration> {
    let corners: Vec<Corner> = page
        .marks
        .iter()
        .filter_map(|mark| Corner::of(mark, page))
        .collect();
    if corners.len() < 3 {
        return Err(Error::Registration(format!(
            "page {} declares {} usable corner marks, three are required",
            page.index + 1,
            corners.len()
        )));
    }

    // First guess: the template's own positions, which is where a sheet printed
    // and scanned at the template's size puts its marks. When that does not find
    // three marks the sheet is at a different scale — a printer at 97%, a scanner
    // at 103% — and the declared search boxes sit beside their marks by the width
    // of a corner. The mark box is then guessed at two neighbouring scales, which
    // the darkness sweep pulls the rest of the way.
    // The template's own positions are accepted as they stand: a pale or
    // oddly-shaped mark at the printed position is still the page's own mark. Only
    // a stretched guess has to prove itself, because the sweep there will report
    // the darkest window it can reach even where the page has no mark at all.
    let template_box = bounding_box(corners.iter().map(|c| c.point));
    let mut attempt = locate_all(scan, &corners, &Homography::identity(), options);
    let mut error = Some(no_marks_error(&corners, &attempt, &Homography::identity()));
    if attempt.iter().filter(|p| p.is_some()).count() < 3 {
        let mut scales = vec![0.97f64, 1.03];
        let est_w = template_box.x0 + template_box.x1;
        let est_h = template_box.y0 + template_box.y1;
        if est_w > 0.0 && est_h > 0.0 {
            let inferred =
                0.5 * (scan.width() as f64 / est_w + scan.height() as f64 / est_h);
            if (0.65..=1.6).contains(&inferred) && (inferred - 1.0).abs() > 0.05 {
                scales.push(inferred);
                scales.push(inferred * 0.97);
                scales.push(inferred * 1.03);
            }
        }
        for scale in scales {
            let guess = fit_box_to_scan(template_box, scale, scan);
            let found = locate_all(scan, &corners, &guess, options);
            if found.iter().filter(|p| p.is_some()).count() >= 3
                && on_ink(scan, &corners, &found, &guess, options)
            {
                attempt = found;
                error = None;
                break;
            }
            error = Some(no_marks_error(&corners, &found, &guess));
        }
    } else {
        error = None;
    }
    if let Some(error) = error {
        return Err(error);
    }

    // Second pass: from the prediction of the marks that agree, every mark gets
    // one more chance at a tight search radius.
    let coherent = fit_consistent(&corners, &mut attempt)?;
    let mut refined = refine_from(scan, &corners, &coherent, &attempt, options);
    let best = fit_consistent(&corners, &mut refined)?;
    let matched = best.image_points.len();
    let incomplete_back = corners.len() == 4 && matched == 3 && !has_answer_cells(page);
    let extended = matched == 3 && corners.len() >= 6 && has_answer_cells(page);
    if extended && enforce_extra_marks {
        if let Some(global) =
            register_by_global_marks(page, scan, options, enforce_extra_marks, &[0.55, 0.40])
        {
            return Ok(global);
        }
    }
    if incomplete_back || extended || (matched >= 4 && matched < corners.len()) {
        if let Ok(similarity) =
            Homography::fit_similarity(&best.template_points, &best.image_points)
        {
            let scale = coarse_scale(&similarity);
            let mut search = DarknessSearch::new();
            for (corner, point) in corners.iter().zip(&mut refined) {
                if point.is_some() || corner.patch.is_some() || corner.window.is_some() {
                    continue;
                }
                let predicted = similarity.apply(corner.point);
                let size = corner.size * scale;
                let radius = size * if extended { 0.65 } else { 0.4 };
                let bounds =
                    Rect::new(predicted.x, predicted.y, predicted.x, predicted.y).expand(radius);
                *point = darkness_mark_in_bounds(scan, bounds, size, options, &mut search).filter(
                    |&p| {
                        p.distance(predicted) <= radius
                            && (has_paper_border(scan, p, size, options.min_mark_darkness)
                                // Once consistent marks lock the similarity transform,
                                // use a tighter paper border to recover small marks crowded by
                                // nearby print such as headers or page-number boxes.
                                || (corners.len() > 4
                                    && has_paper_border(
                                        scan,
                                        p,
                                        size * 0.65,
                                        options.min_mark_darkness,
                                    )))
                            && solid_core(scan, p, size, options.min_mark_darkness)
                    },
                );
            }
            let required = corners.len() - usize::from(extended);
            if refined.iter().flatten().count() >= required {
                if let Ok(retry) = fit_marks(&corners, &mut refined, extended) {
                    if retry.image_points.len() >= required
                        && (!has_answer_cells(page)
                            || crate::orientation::layout_score(page, scan, &retry.transform) > 2.0)
                    {
                        if let Ok(registration) = finish_from(&corners, retry) {
                            return Ok(registration);
                        }
                    }
                }
            }
        }
    }
    let registration = finish_from(&corners, best)?;
    if !extended && !has_enough_marks(page, &registration, enforce_extra_marks) {
        if let Some(global) =
            register_by_global_marks(page, scan, options, enforce_extra_marks, &[0.55, 0.40])
        {
            return Ok(global);
        }
    }
    Ok(registration)
}

fn solid_core(scan: &Gray, point: Point, size: f64, minimum: f64) -> bool {
    let half = (size * 0.18).round().max(1.0) as isize;
    let mut ink = 0;
    for y in -half..=half {
        for x in -half..=half {
            let pixel = scan.get_signed(point.x.round() as isize + x, point.y.round() as isize + y);
            if f64::from(255 - pixel) >= minimum.max(DEFAULT_MIN_MARK_DARKNESS) {
                ink += 1;
            }
        }
    }
    ink * 5 >= 4 * (2 * half + 1).pow(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solid_core_accepts_solid_rectangle() {
        let mut pixels = vec![255; 41 * 41];
        for row in pixels.chunks_exact_mut(41).skip(10).take(21) {
            row[5..36].fill(0);
        }
        let scan = Gray::new(41, 41, pixels).unwrap();
        assert!(solid_core(&scan, Point::new(20.0, 20.0), 40.0, 40.0));
    }

    #[test]
    fn solid_core_rejects_crossing_strokes() {
        let mut pixels = vec![255; 41 * 41];
        for (i, pixel) in pixels.iter_mut().enumerate() {
            if (17..24).contains(&(i % 41)) || (17..24).contains(&(i / 41)) {
                *pixel = 0;
            }
        }
        let scan = Gray::new(41, 41, pixels).unwrap();
        let center = Point::new(20.0, 20.0);
        assert!(mark_ink(&scan, center, 40.0) > 40.0);
        assert!(!solid_core(&scan, center, 40.0, 40.0));
    }
}

fn darkness_step(size: f64) -> usize {
    (size / 3.0).round().max(2.0) as usize
}

fn refine_by_stamp(
    scan: &Gray,
    predicted: Point,
    size: f64,
    patch: &Gray2,
    options: DetectOptions,
) -> Option<Point> {
    let local = DetectOptions {
        search_radius: 1.0,
        ..options
    };
    let center = locate_by_patch(scan, predicted, size, patch, local)?;
    let shift = predicted.distance(center);
    let half_step = darkness_step(size) as f64 / 2.0;
    (shift > half_step
        && shift <= size / 2.0
        && has_paper_border(scan, center, size, options.min_mark_darkness))
    .then_some(center)
}

/// Second pass: re-locates every mark from the prediction of the marks that
/// agree, at a tight search radius. A mark that is still missing keeps its
/// first-pass result (`None`), so a torn corner stays dropped.
fn refine_from(
    scan: &Gray,
    corners: &[Corner],
    coherent: &Coherent,
    first: &[Option<Point>],
    options: DetectOptions,
) -> Vec<Option<Point>> {
    let three_marks = coherent.image_points.len() == 3;
    #[cfg(feature = "parallel")]
    let corners_iter = corners.par_iter();
    #[cfg(not(feature = "parallel"))]
    let corners_iter = corners.iter();
    corners_iter
        .enumerate()
        .map(|(index, corner)| {
            let mut search = DarknessSearch::new();
            let predicted = coherent.transform.apply(corner.point);
            let size = corner.size * coherent.scale;
            if three_marks && first[index].is_some() {
                if let Some(center) = corner
                    .patch
                    .and_then(|patch| refine_by_stamp(scan, predicted, size, patch, options))
                {
                    return Some(center);
                }
            }
            let allowed = (size * 1.5).max(20.0);
            let hit = locate_mark(
                scan,
                predicted,
                size,
                corner.patch,
                corner.window_at(&coherent.transform),
                options,
                &mut search,
            )
            .filter(|p| p.distance(predicted) <= allowed);
            hit.filter(|&p| {
                first[index].is_some()
                    || corners.len() < 5
                    || coherent.image_points.len() + 2 > corners.len()
                    || corner.patch.is_some()
                    || corner.window.is_some()
                    || solid_core(scan, p, size, options.min_mark_darkness)
            })
            .or(first[index])
        })
        .collect()
}

/// Builds the final `Registration` from a fitted set of corner marks, refusing a
/// fit that does not describe a page of this template.
fn finish_from(corners: &[Corner], best: Coherent) -> Result<Registration> {
    let mark = corners.iter().map(|c| c.size).fold(0.0f64, f64::max);
    let registration = finish(best.transform, best.template_points, best.image_points)?;
    if registration.is_implausible(mark * best.scale) {
        return Err(Error::Registration(format!(
            "the corner marks do not describe a page of this template: {} px error at scale {:.2}",
            registration.max_residual, registration.scale_x
        )));
    }
    // A projective fit passes through all four points by construction, so its
    // residual cannot tell a real mark from a fold's shadow. A similarity fit has
    // four parameters for those four points, and a shadow that the page's own
    // geometry does not predict shows up as a misfit here.
    let misfit = best.misfit;
    if misfit > (mark * best.scale * 0.5).max(10.0) {
        return Err(Error::Registration(format!(
            "the corner marks do not agree on one similarity: {misfit:.1} px off"
        )));
    }
    Ok(registration)
}

/// Reports the mark of a failed first guess that was expected to be findable.
fn no_marks_error(corners: &[Corner], found: &[Option<Point>], guess: &Homography) -> Error {
    match corners.iter().zip(found).find(|(_, hit)| hit.is_none()) {
        Some((corner, _)) => {
            let expected = guess.apply(corner.point);
            Error::Registration(format!(
                "no corner mark near ({:.0}, {:.0})",
                expected.x, expected.y
            ))
        }
        // Everything was located, but the marks do not hold enough ink to be the
        // page's own corners.
        None => Error::Registration("the corner marks are not on ink where they were found".into()),
    }
}

/// Assembles the final `Registration`, reporting the rotation, scales and
/// per-corner residuals of the fitted transform.
fn finish(
    transform: Homography,
    template_points: Vec<Point>,
    image_points: Vec<Point>,
) -> Result<Registration> {
    let mut residuals = Vec::with_capacity(template_points.len());
    for (src, dst) in template_points.iter().zip(&image_points) {
        residuals.push(transform.apply(*src).distance(*dst));
    }
    let max_residual = residuals.iter().copied().fold(0.0, f64::max);

    let origin = transform.apply(Point::new(0.0, 0.0));
    let unit_x = transform.apply(Point::new(1.0, 0.0));
    let unit_y = transform.apply(Point::new(0.0, 1.0));
    let dx = Point::new(unit_x.x - origin.x, unit_x.y - origin.y);
    let dy = Point::new(unit_y.x - origin.x, unit_y.y - origin.y);
    let scale_x = (dx.x * dx.x + dx.y * dx.y).sqrt();
    let scale_y = (dy.x * dy.x + dy.y * dy.y).sqrt();
    let rotation_deg = dx.y.atan2(dx.x).to_degrees();

    Ok(Registration {
        transform,
        mode: AlignmentMode::CornerRegistered,
        template_points,
        image_points,
        residuals,
        max_residual,
        rotation_deg,
        scale_x,
        scale_y,
    })
}

/// Mean scale of a fitted transform, used to size the next search window.
/// Geometric mean of the transform's axis scales, which the mark searches use
/// to size their windows in scan pixels.
fn coarse_scale(transform: &Homography) -> f64 {
    let origin = transform.apply(Point::new(0.0, 0.0));
    let unit_x = transform.apply(Point::new(1.0, 0.0));
    let unit_y = transform.apply(Point::new(0.0, 1.0));
    let dx = (unit_x.x - origin.x).hypot(unit_x.y - origin.y);
    let dy = (unit_y.x - origin.x).hypot(unit_y.y - origin.y);
    ((dx + dy) / 2.0).max(1e-6)
}

/// The template point a mark is registered against.
///
/// When the file states a bounding box, its centre is the mark. When it only
/// states a stamp, `x, y` is the stamp's top-left corner and the mark is the
/// stamp's ink centroid relative to that corner; the same offset is then applied
/// to the scan, which keeps the two coordinate systems consistent.
/// The template-space point a mark's detection must be compared against:
/// the box centre when the file states a box, otherwise the recorded origin
/// shifted by the stamp's ink centroid.
fn mark_point(mark: &crate::template::Mark, found: Rect) -> Point {
    if mark.box_declared {
        // A stated box is the mark itself; its centre is the point to register.
        return found.center();
    }
    let Some(patch) = &mark.patch else {
        // No stamp: the recorded position and the detected one carry the same
        // constant offset (the search origin to the ink), so registering the
        // recorded position against the detected centre keeps the fit consistent.
        return mark.origin;
    };
    // A stamp shifts the recorded point by the ink centroid inside it, and the
    // detection reports the stamp's top-left plus the same centroid.
    let mut sum = 0.0f64;
    let (mut cx, mut cy) = (0.0f64, 0.0f64);
    for y in 0..patch.height {
        for x in 0..patch.width {
            let weight = 255.0 - f64::from(patch.get(x, y));
            sum += weight;
            cx += x as f64 * weight;
            cy += y as f64 * weight;
        }
    }
    if sum > 0.0 {
        Point::new(mark.origin.x + cx / sum, mark.origin.y + cy / sum)
    } else {
        found.center()
    }
}

/// Test hook around the private `mark_size`.
pub fn mark_size_of(mark: &crate::template::Mark, page: &Page) -> f64 {
    mark_size(mark, page)
}

/// The size of a corner mark in template units, preferring the recorded box
/// and falling back to the stamp raster.
///
/// A window-style mark declares a strip that holds the corner mark together
/// with the page's own tick boxes, so the strip's width is not the mark's width;
/// only its height bounds the mark. The narrowest strip of the page is the one
/// cut to the mark, and the others are read at the same size.
fn mark_size(mark: &crate::template::Mark, page: &Page) -> f64 {
    if let Some(found) = mark.found {
        // A window-style mark declares a strip holding several shapes, so its
        // width is not the mark's: the narrowest strip of the page is the one cut
        // to the mark, and every strip of a template is cut to the same size.
        let narrowest = page
            .marks
            .iter()
            .filter(|other| other.window)
            .filter_map(|other| other.found)
            .map(|other| other.width().min(other.height()))
            .fold(f64::MAX, f64::min);
        let size = if mark.window {
            narrowest.min(found.height())
        } else {
            found.width().min(found.height())
        };
        if size > 1.0 {
            return size;
        }
    }
    if let Some(patch) = &mark.patch {
        return patch.width.min(patch.height) as f64;
    }
    24.0
}

/// Finds the darkest solid square near `expected`.
///
/// A corner mark is a filled block of ink, so the window whose neighbourhood is
/// darkest is the mark. Sampling on a coarse grid keeps the cost low; the best
/// window is then nudged by matching the centroid of its ink.
/// Searches for the template stamp around `expected` by normalised correlation.
///
/// The stamp is compared at a few integer scales, because the scan may not be at
/// the scale the template was cut at; the best matching offset wins.
/// Correlates the stamp over a window around the expected position, coarse
/// grid first (quarter steps, parallel over rows) and a fine pass around the
/// winner. The stamp's ink centroid converts the best top-left corner into
/// the mark point.
fn locate_by_patch(
    scan: &Gray,
    expected: Point,
    size: f64,
    patch: &Gray2,
    options: DetectOptions,
) -> Option<Point> {
    // Correlating a stamp over a large window is expensive, so the search stays
    // local and falls back to darkness when nothing matches well enough.
    let radius = (size * options.search_radius.max(1.0)).ceil() as isize;
    // The window is clamped to the image, not to the radius: a stamp at the page
    // corner extends beyond the search circle, and clipping it to the circle would
    // leave no candidate at all.
    let x0 = 0;
    let y0 = 0;
    let x1 = scan.width() as isize - 1;
    let y1 = scan.height() as isize - 1;

    // The template states where the stamp is, so the search is a fine grid around
    // that position, at the stamp's own scale only: scanning several scales over a
    // half-page window costs hundreds of milliseconds per corner and finds nothing
    // that the declared position does not.
    let (pw, ph) = (patch.width, patch.height);
    if pw >= (x1 - x0) as usize || ph >= (y1 - y0) as usize {
        return None;
    }
    let centre_x = expected.x as isize - pw as isize / 2;
    let centre_y = expected.y as isize - ph as isize / 2;
    // A fine grid over a huge window is the whole cost of a failed darkness
    // search; a mark sits within about half a stamp of where the template says.
    let span = (radius / 2).clamp(12, 40);
    // Coarse pass on a quarter grid, then a fine pass around the winner: a full
    // one-pixel grid over this window costs tens of millions of multiply-adds per
    // corner, and the response surface is smooth enough that two stages find it.
    let coarse = 6;
    let stats = StampStats::build(patch);
    let points = (-span..=span).step_by(coarse as usize).flat_map(|dy| {
        (-span..=span)
            .step_by(coarse as usize)
            .map(move |dx| (centre_x + dx, centre_y + dy))
    });
    // Coarse pass subsamples rows by 2 (2x faster) when stamp height >= 16;
    // fine pass uses every row for exact peak localization.
    let coarse_row_step = if ph >= 16 { 2 } else { 1 };
    let coarse_stats = if coarse_row_step == 2 {
        StampStats::build_strided(patch, 2)
    } else {
        stats
    };
    let best = correlation_grid_strided(scan, patch, &coarse_stats, points, coarse_row_step);
    let best = if let Some((_, bx, by)) = best {
        let fine = coarse.min(4);
        let points = (-fine..=fine).flat_map(|dy| (-fine..=fine).map(move |dx| (bx + dx, by + dy)));
        correlation_grid_strided(scan, patch, &stats, points, 1)
    } else {
        best
    };

    let (score, tx, ty) = best?;
    if score < options.min_patch_score {
        return None;
    }
    // The template point of a stamped mark is the stamp's top-left plus the ink
    // centroid, so the detected point is built the same way.
    let mut stamp_sum = 0.0f64;
    let (mut stamp_x, mut stamp_y) = (0.0f64, 0.0f64);
    for sy in 0..patch.height {
        for sx in 0..patch.width {
            let weight = 255.0 - f64::from(patch.get(sx, sy));
            stamp_sum += weight;
            stamp_x += sx as f64 * weight;
            stamp_y += sy as f64 * weight;
        }
    }
    let (offset_x, offset_y) = if stamp_sum > 0.0 {
        (stamp_x / stamp_sum, stamp_y / stamp_sum)
    } else {
        (patch.width as f64 / 2.0, patch.height as f64 / 2.0)
    };
    Some(Point::new(tx as f64 + offset_x, ty as f64 + offset_y))
}

/// Normalised correlation of the stamp against the scan at one offset.
///
/// The score is 1.0 for a perfect match and can go negative; it is invariant to
/// the overall brightness of the scan, which varies between scanners.
/// Test hook around the private `correlation`.
pub fn correlation_at_pub(scan: &Gray, x: isize, y: isize, patch: &Gray2) -> f64 {
    correlation(scan, x, y, patch)
}

/// The stamp's own sums: `sum_p`, `sum_pp` and the per-row pixel pointer
/// arithmetic never change across a correlation sweep, so they are computed
/// once instead of once per grid point.
/// The stamp's own sums (`sum_p`, `sum_pp`): fixed for a given stamp, so they
/// are computed once for a whole correlation sweep instead of once per point.
#[derive(Clone, Copy)]
struct StampStats {
    sum_p: f64,
    var_p: f64,
    inv_n: f64,
}

impl StampStats {
    /// Sums the stamp once; called at the start of a sweep.
    fn build(patch: &Gray2) -> Self {
        Self::build_strided(patch, 1)
    }

    fn build_strided(patch: &Gray2, row_step: usize) -> Self {
        let (mut sum_p, mut sum_pp) = (0u64, 0u64);
        let mut count = 0u64;
        let pw = patch.width;
        let mut py = 0;
        while py < patch.height {
            let row = &patch.pixels[py * pw..(py + 1) * pw];
            for &value in row {
                let v = u64::from(value);
                sum_p += v;
                sum_pp += v * v;
            }
            count += pw as u64;
            py += row_step;
        }
        let n = count as f64;
        let inv_n = 1.0 / n;
        let sum_p = sum_p as f64;
        let var_p = sum_pp as f64 - sum_p * sum_p * inv_n;
        Self {
            sum_p,
            var_p,
            inv_n,
        }
    }
}

/// Normalised correlation of `patch` at every point of the grid, sharing the
/// stamp sums and scanning rows in order (vectorisable, no clamping). Returns
/// the best point and score.
fn correlation_grid_strided(
    scan: &Gray,
    patch: &Gray2,
    stats: &StampStats,
    points: impl IntoIterator<Item = (isize, isize)>,
    row_step: usize,
) -> Option<(f64, isize, isize)> {
    let (pw, ph) = (patch.width, patch.height);
    let pixels = scan.pixels();
    let sw = scan.width() as isize;
    let sh = scan.height() as isize;
    let stamp = &patch.pixels;
    let mut best: Option<(f64, isize, isize)> = None;
    for (tx, ty) in points {
        if tx < 0 || ty < 0 || tx + pw as isize > sw || ty + ph as isize > sh {
            continue;
        }
        // i32 accumulators via i16 widening let LLVM emit AVX2 `vpmaddwd`
        // (16 pixels/cycle). Max value: 65025 * (pw*ph < 32000) < 2^31.
        let (mut sum_s, mut sum_ss, mut sum_ps) = (0i32, 0i32, 0i32);
        let mut py = 0;
        while py < ph {
            let stamp_row = py * pw;
            let scan_row = ((ty + py as isize) * sw) as usize + tx as usize;
            let s_slice = &stamp[stamp_row..stamp_row + pw];
            let p_slice = &pixels[scan_row..scan_row + pw];
            for (&st, &sc) in s_slice.iter().zip(p_slice) {
                let st = i32::from(i16::from(st));
                let sc = i32::from(i16::from(sc));
                sum_s += sc;
                sum_ss += sc * sc;
                sum_ps += st * sc;
            }
            py += row_step;
        }
        let (sum_s, sum_ss, sum_ps) = (f64::from(sum_s), f64::from(sum_ss), f64::from(sum_ps));
        let cov = sum_ps - stats.sum_p * sum_s * stats.inv_n;
        let var_s = sum_ss - sum_s * sum_s * stats.inv_n;
        let denom = (stats.var_p * var_s).sqrt();
        let score = if denom < 1e-6 { 0.0 } else { cov / denom };
        if best.as_ref().map_or(true, |b| score > b.0) {
            best = Some((score, tx, ty));
        }
    }
    best
}

/// Normalised correlation of the stamp against the scan at one offset.
///
/// The score is 1.0 for a perfect match and can go negative; it is invariant
/// to the overall brightness of the scan, which varies between scanners.
fn correlation(scan: &Gray, x: isize, y: isize, patch: &Gray2) -> f64 {
    let n = patch.width as u64 * patch.height as u64;
    if n < 4 {
        return 0.0;
    }
    // Integer accumulators: the stamp is fixed and small, so the products fit
    // easily in u64 and the loop vectorizes without float dependencies.
    let (mut sum_p, mut sum_s, mut sum_pp, mut sum_ss, mut sum_ps) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let patch_pixels = &patch.pixels;
    let pw = patch.width;
    let pixels = scan.pixels();
    let sw = scan.width() as isize;
    let sh = scan.height() as isize;
    if x >= 0 && y >= 0 && x + pw as isize <= sw && y + patch.height as isize <= sh {
        // Fast path: the caller's coarse grid keeps the stamp inside the scan,
        // so no per-pixel clamping is needed.
        for py in 0..patch.height {
            let stamp_row = py * pw;
            let scan_row = ((y + py as isize) * sw) as usize + x as usize;
            for px in 0..pw {
                let stamp = u64::from(patch_pixels[stamp_row + px]);
                let scan_value = u64::from(pixels[scan_row + px]);
                sum_p += stamp;
                sum_s += scan_value;
                sum_pp += stamp * stamp;
                sum_ss += scan_value * scan_value;
                sum_ps += stamp * scan_value;
            }
        }
    } else {
        // Partially outside: keep the clamped-edge sampling.
        for py in 0..patch.height {
            for px in 0..pw {
                let stamp = u64::from(patch_pixels[py * pw + px]);
                let scan_value = u64::from(scan.get_signed(x + px as isize, y + py as isize));
                sum_p += stamp;
                sum_s += scan_value;
                sum_pp += stamp * stamp;
                sum_ss += scan_value * scan_value;
                sum_ps += stamp * scan_value;
            }
        }
    }
    let (sum_p, sum_s, sum_pp, sum_ss, sum_ps, n) = (
        sum_p as f64,
        sum_s as f64,
        sum_pp as f64,
        sum_ss as f64,
        sum_ps as f64,
        n as f64,
    );
    let cov = sum_ps - sum_p * sum_s / n;
    let var_p = sum_pp - sum_p * sum_p / n;
    let var_s = sum_ss - sum_s * sum_s / n;
    let denom = (var_p * var_s).sqrt();
    if denom < 1e-6 {
        return 0.0;
    }
    cov / denom
}

/// Width of the square window the stamp search sweeps around the expected
/// position; must match `locate_by_patch` exactly.
/// Width of the square window the stamp search sweeps around the expected
/// position; must match `locate_by_patch` exactly, which is what lets the
/// escalation loop skip the correlation once the span stops growing.
fn stamp_span(size: f64, options: &DetectOptions) -> isize {
    let radius = (size * options.search_radius.max(1.0)).ceil() as isize;
    (radius / 2).clamp(12, 40)
}

/// Locates one mark: darkness sweep first (an order of magnitude cheaper),
/// stamp correlation only when the darkest window is not the mark, both
/// bounded by the plausibility tolerance.
fn locate_mark(
    scan: &Gray,
    expected: Point,
    size: f64,
    patch: Option<&Gray2>,
    window: Option<Rect>,
    options: DetectOptions,
    search: &mut DarknessSearch,
) -> Option<Point> {
    let size = size.max(4.0);

    // A template stamp turns the search into correlation: the mark may be a
    // triangle, a ring or any other shape, and only its own pixels know that.
    // Scoring darkness alone would rank any dark blob, which is why shapes other
    // than squares used to be missed.
    // The darkness search is an order of magnitude cheaper than correlation and
    // settles a square mark immediately; the stamp is only consulted when it does
    // not produce a plausible mark, which is what happens for the triangular and
    // ring-shaped ones.
    // A window-style mark (the JSON `lx=0` marks) may sit anywhere inside its
    // declared box, so the sweep is clipped to the box and a hit is accepted
    // when it lands inside — ink elsewhere (page headers, handwriting) loses
    // no matter how dark.
    let hit = match window {
        Some(bounds) => {
            let dark = darkness_mark_in_bounds(scan, bounds, size, options, search)?;
            (bounds.expand(2.0).contains(dark)).then_some(dark)
        }
        None => darkness_mark(scan, expected, size, options, search),
    };
    if let Some(dark) = hit {
        let tolerance = (size * 1.5).max(20.0);
        if dark.distance(expected) <= tolerance
            && has_paper_border(scan, dark, size, options.min_mark_darkness)
        {
            return Some(dark);
        }
        // The darkest window is a different blob of ink; keep going.
    }
    let patch = patch?;
    let hit = locate_by_patch(scan, expected, size, patch, options)?;
    // A stamp that matches best far from where the template says has matched
    // handwriting rather than the mark.
    let tolerance = (size * 1.5).max(20.0);
    if hit.distance(expected) > tolerance * 2.0
        || !has_paper_border(scan, hit, size, options.min_mark_darkness)
    {
        return None;
    }
    Some(hit)
}

/// The darkest square window near `expected`, without any shape knowledge.
/// The darkest square window near `expected`, without any shape knowledge.
/// Sweeps a grid at `size/3` steps over the search radius; beyond about one
/// scan worth of cumulative windows an integral image turns each window into
/// four lookups (built once and shared by the sweeps of all corners).
fn darkness_mark(
    scan: &Gray,
    expected: Point,
    size: f64,
    options: DetectOptions,
    search: &mut DarknessSearch,
) -> Option<Point> {
    let size = size.max(4.0);
    let radius = size * options.search_radius.max(1.0);
    let bounds = Rect::new(
        expected.x - radius,
        expected.y - radius,
        expected.x + radius,
        expected.y + radius,
    );
    darkness_mark_in_bounds(scan, bounds, size, options, search)
}

/// The darkest sampling window inside the box `(x0,y0)..(x1,y1)`, returning
/// `(darkness, x, y)` of the winner.
fn darkest_window(
    scan: &Gray,
    bounds: Rect,
    size: f64,
    options: DetectOptions,
    search: &mut DarknessSearch,
) -> Option<(f64, usize, usize)> {
    let x0 = bounds.x0.floor().max(0.0) as usize;
    let y0 = bounds.y0.floor().max(0.0) as usize;
    let x1 = (bounds.x1.ceil() as usize).min(scan.width().saturating_sub(1));
    let y1 = (bounds.y1.ceil() as usize).min(scan.height().saturating_sub(1));
    if x0 > x1 || y0 > y1 {
        return None;
    }
    let size = size.max(4.0);
    let window = (size * options.window_ratio.max(0.2) / 2.0)
        .round()
        .max(1.0) as isize;

    // A window that leaves the image would be padded with the clamped edge pixel,
    // and on a cropped scan that edge is often the dark page border, which would
    // win over the real mark. Centres are therefore kept fully inside.
    let margin = window as usize + 1;
    let step = darkness_step(size);
    let y_start = y0.max(margin);
    let y_end = y1.min(scan.height().saturating_sub(margin + 1));
    let x_start = x0.max(margin);
    let x_end = x1.min(scan.width().saturating_sub(margin + 1));
    if x_start > x_end || y_start > y_end {
        return None;
    }
    let win_side = (2 * window + 1) as usize;
    let roi_x0 = x_start - window as usize;
    let roi_y0 = y_start - window as usize;
    let roi_x1 = x_end + window as usize + 1;
    let roi_y1 = y_end + window as usize + 1;

    let area_u32 = (win_side * win_side) as u32;
    let max_sum = 255 * area_u32;
    let best: Option<(f64, usize, usize)> = search
        .search_sliding(
            scan,
            roi_x0,
            roi_y0,
            roi_x1,
            roi_y1,
            x_start,
            x_end,
            y_start,
            y_end,
            step,
            window as usize,
        )
        .map(|(min_bright, bx, by)| {
            let darkness = f64::from(max_sum - min_bright) / f64::from(area_u32);
            (darkness, bx, by)
        });

    let (darkness, cx, cy) = best?;
    Some((darkness, cx, cy))
}

/// The darkest window inside the declared box of a window-style mark.
fn darkness_mark_in_bounds(
    scan: &Gray,
    bounds: Rect,
    size: f64,
    options: DetectOptions,
    search: &mut DarknessSearch,
) -> Option<Point> {
    let (darkness, cx, cy) = darkest_window(scan, bounds, size, options, search)?;
    if darkness < options.min_mark_darkness {
        return None;
    }
    Some(refine_center(
        scan,
        cx as isize,
        cy as isize,
        (size * options.window_ratio.max(0.2) / 2.0)
            .round()
            .max(1.0) as isize,
        options,
    ))
}

/// Centroid of the ink inside the winning window, which lands on the middle of
/// the mark rather than on the grid point.
/// Centroid of the ink inside the winning window, which lands on the middle
/// of the mark rather than on the grid point.
fn refine_center(
    scan: &Gray,
    cx: isize,
    cy: isize,
    window: isize,
    options: DetectOptions,
) -> Point {
    let half = window.max(1);
    let (mut sum, mut count) = (0.0, 0.0);
    let (mut sx, mut sy) = (0.0, 0.0);
    for y in (cy - half)..=(cy + half) {
        for x in (cx - half)..=(cx + half) {
            let weight = 255.0 - f64::from(scan.get_signed(x, y));
            if weight < options.min_mark_darkness * 2.0 {
                continue;
            }
            sum += weight;
            sx += x as f64 * weight;
            sy += y as f64 * weight;
            count += 1.0;
        }
    }
    if sum > 0.0 && count > 0.0 {
        Point::new(sx / sum, sy / sum)
    } else {
        Point::new(cx as f64, cy as f64)
    }
}

/// Test hook: one corner search, so the harness can time it alone.
pub fn locate_mark_for_test(
    scan: &Gray,
    expected: Point,
    size: f64,
    patch: Option<&Gray2>,
    options: DetectOptions,
) -> Option<Point> {
    locate_mark(
        scan,
        expected,
        size,
        patch,
        None,
        options,
        &mut DarknessSearch::new(),
    )
}

/// Shared scratch state of the corner searches.
/// Uses an L1-resident 1D sliding vertical column-sum strip (`u16` per column)
/// to find the darkest square window with minimal memory traffic and zero
/// full-image allocations.
struct DarknessSearch;

impl DarknessSearch {
    fn new() -> Self {
        Self
    }

    #[allow(clippy::too_many_arguments)]
    fn search_sliding(
        &mut self,
        scan: &Gray,
        roi_x0: usize,
        _roi_y0: usize,
        roi_x1: usize,
        _roi_y1: usize,
        x_start: usize,
        x_end: usize,
        y_start: usize,
        y_end: usize,
        step: usize,
        half: usize,
    ) -> Option<(u32, usize, usize)> {
        let roi_w = roi_x1 - roi_x0;
        let win_side = 2 * half + 1;
        let pixels = scan.pixels();
        let sw = scan.width();

        DARKNESS_COL_SCRATCH.with(|cell| {
            let mut col_sum = cell.borrow_mut();
            col_sum.clear();
            col_sum.resize(roi_w, 0);

            // Initialize vertical column sums for y = y_start: rows [y_start - half ..= y_start + half].
            // win_side <= 255 so u16 cannot overflow (255 * 255 = 65025 <= 65535).
            let init_top = y_start - half;
            let init_bot = y_start + half;
            for ry in init_top..=init_bot {
                let row = &pixels[ry * sw + roi_x0..ry * sw + roi_x1];
                for (acc, &px) in col_sum.iter_mut().zip(row) {
                    *acc += u16::from(px);
                }
            }

            let mut min_bright = u32::MAX;
            let mut best_pos: Option<(usize, usize)> = None;
            let mut y = y_start;
            loop {
                // Scan horizontally at step intervals using the L1-cached u16 col_sum.
                let mut x = x_start;
                while x <= x_end {
                    let lx = x - half - roi_x0;
                    let mut sum = 0u32;
                    for &c in &col_sum[lx..lx + win_side] {
                        sum += u32::from(c);
                    }
                    if best_pos.is_none() || sum < min_bright {
                        min_bright = sum;
                        best_pos = Some((x, y));
                    }
                    x += step;
                }

                let next_y = y + step;
                if next_y > y_end {
                    break;
                }
                if step < win_side {
                    // Slide vertical window down by `step` rows.
                    let sub_start = y - half;
                    let add_start = y + half + 1;
                    for k in 0..step {
                        let sub_row = &pixels
                            [(sub_start + k) * sw + roi_x0..(sub_start + k) * sw + roi_x1];
                        let add_row = &pixels
                            [(add_start + k) * sw + roi_x0..(add_start + k) * sw + roi_x1];
                        for ((acc, &a), &s) in col_sum.iter_mut().zip(add_row).zip(sub_row) {
                            *acc = *acc + u16::from(a) - u16::from(s);
                        }
                    }
                } else {
                    col_sum.fill(0);
                    for ry in (next_y - half)..=(next_y + half) {
                        let row = &pixels[ry * sw + roi_x0..ry * sw + roi_x1];
                        for (acc, &px) in col_sum.iter_mut().zip(row) {
                            *acc += u16::from(px);
                        }
                    }
                }
                y = next_y;
            }
            best_pos.map(|(bx, by)| (min_bright, bx, by))
        })
    }
}

/// Mean ink of a square window.
fn mean_darkness(scan: &Gray, cx: isize, cy: isize, half: isize) -> f64 {
    let w = scan.width() as isize;
    let h = scan.height() as isize;
    let x0 = cx - half;
    let y0 = cy - half;
    let x1 = cx + half;
    let y1 = cy + half;
    let mut sum = 0u32;
    if x0 >= 0 && y0 >= 0 && x1 < w && y1 < h {
        let pixels = scan.pixels();
        let stride = scan.width();
        let ux0 = x0 as usize;
        let ux1 = x1 as usize;
        let uy0 = y0 as usize;
        let uy1 = y1 as usize;
        let side = (ux1 - ux0 + 1) as u32;
        for y in uy0..=uy1 {
            let row = &pixels[y * stride + ux0..=y * stride + ux1];
            let mut row_px = 0u32;
            for &p in row {
                row_px += u32::from(p);
            }
            sum += 255 * side - row_px;
        }
        let count = side * (uy1 - uy0 + 1) as u32;
        return f64::from(sum) / f64::from(count.max(1));
    }
    let mut count = 0u32;
    for y in y0..=y1 {
        for x in x0..=x1 {
            sum += 255 - u32::from(scan.get_signed(x, y));
            count += 1;
        }
    }
    f64::from(sum) / f64::from(count.max(1))
}

/// Axis aligned bounding box of the points.
fn bounding_box(points: impl Iterator<Item = Point>) -> Rect {
    let mut rect = Rect::new(f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for p in points {
        rect = Rect::new(
            rect.x0.min(p.x),
            rect.y0.min(p.y),
            rect.x1.max(p.x),
            rect.y1.max(p.y),
        );
    }
    rect
}
