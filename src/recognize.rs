//! End-to-end recognition: register the scan, then read every declared block.

use crate::barcode::{self, BarcodeMode, BarcodeResult};
use crate::error::{Error, Result};
use crate::fill::{self, CellMeasure, DecideOptions, MeasureOptions, ReviewReason};
use crate::geometry::{Homography, Rect};
use crate::gray::Gray;
use crate::registration::{self, AlignmentMode, DetectOptions, Registration};
use crate::template::{Block, BlockKind, Page, Template};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::Serialize;

/// Tuning knobs for a reading. The defaults work for every template in the
/// test corpus; the sub-structs expose the registration, measurement and
/// decision thresholds separately.
#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    pub registration: DetectOptions,
    pub measure: MeasureOptions,
    pub decide: DecideOptions,
}

#[derive(Clone, Copy, Debug)]
pub struct ScanControls {
    pub check_back_flip: bool,
    pub use_template_density: bool,
    pub barcode_mode: BarcodeMode,
}

impl Default for ScanControls {
    fn default() -> Self {
        Self {
            check_back_flip: true,
            use_template_density: true,
            barcode_mode: BarcodeMode::Auto,
        }
    }
}

#[cfg(feature = "parallel")]
pub struct RecognitionPool(rayon::ThreadPool);

#[cfg(feature = "parallel")]
impl RecognitionPool {
    pub fn new(threads: usize) -> std::result::Result<Self, rayon::ThreadPoolBuildError> {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map(Self)
    }

    pub fn install<T: Send>(&self, work: impl FnOnce() -> T + Send) -> T {
        self.0.install(work)
    }
}

/// One answered or blank question.
///
/// `selected` is `None` for a blank row or an unconvincing read; both cases
/// carry `needs_review`/`reason` so a human can look. `scores` holds the raw
/// per-label coverage for diagnostics and for the annotated output.
#[derive(Clone, Debug, Serialize)]
pub struct Selection {
    pub question: Option<u32>,
    pub name: String,
    /// Label of the strongest cell, `None` when nothing is marked.
    pub selected: Option<String>,
    /// Labels of other cells that also carry ink.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub also_marked: Vec<String>,
    /// Score per label, in declaration order.
    pub scores: Vec<(String, f64)>,
    pub confidence: f64,
    pub needs_review: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<ReviewReason>,
}

/// Reading of the page-number column (`PNO`), one box per candidate page.
#[derive(Clone, Debug, Serialize)]
pub struct PageNumber {
    pub selected: Option<String>,
    pub confidence: f64,
    pub needs_review: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<ReviewReason>,
}

/// Reading of a multiple-select question, any subset of options.
#[derive(Clone, Debug, Serialize)]
pub struct MultipleSelection {
    pub question: Option<u32>,
    pub name: String,
    /// Options marked, in declaration order. Empty when nothing is marked.
    pub selected: Vec<String>,
    /// Score per label, in declaration order.
    pub scores: Vec<(String, f64)>,
    /// True when at least one option is marked.
    pub answered: bool,
    pub needs_review: bool,
    /// How clearly the row stands above the printed lettering, 0..1.
    pub confidence: f64,
}

/// Reading of the candidate number grid, one digit per column.
#[derive(Clone, Debug, Serialize)]
pub struct CandidateNumber {
    /// Digits read from the columns, in template order.
    pub value: String,
    pub confidence: f64,
    pub needs_review: bool,
    /// Per-column readings, aligned with the digits in `value`.
    pub columns: Vec<Selection>,
}

/// Reading of the absence bracket (`QK`): set when filled in.
#[derive(Clone, Debug, Serialize)]
pub struct AbsentMark {
    pub marked: bool,
    pub confidence: f64,
    pub needs_review: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<ReviewReason>,
}

/// How well the scan aligned to the template, reported with every reading.
#[derive(Clone, Debug, Serialize)]
pub struct RegistrationInfo {
    /// How the scan was aligned to the template.
    pub mode: AlignmentMode,
    /// Largest corner reprojection error in scan pixels; the content offset in
    /// pixels for a content-aligned page.
    pub max_residual: f64,
    pub rotation_deg: f64,
    /// Scan pixels per template unit along each axis.
    pub scale_x: f64,
    pub scale_y: f64,
    /// Corner positions measured in the scan.
    pub corners: Vec<(f64, f64)>,
}

impl From<&Registration> for RegistrationInfo {
    fn from(value: &Registration) -> Self {
        Self {
            mode: value.mode,
            max_residual: value.max_residual,
            rotation_deg: value.rotation_deg,
            scale_x: value.scale_x,
            scale_y: value.scale_y,
            corners: value.image_points.iter().map(|p| (p.x, p.y)).collect(),
        }
    }
}

/// The complete reading of one scanned page.
#[derive(Clone, Debug, Serialize)]
pub struct Recognition {
    /// Template page index, zero based.
    pub page: usize,
    pub template_id: String,
    pub registration: RegistrationInfo,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub page_number: Option<PageNumber>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub absent: Option<AbsentMark>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub barcode: Option<BarcodeResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidate_number: Option<CandidateNumber>,
    pub selections: Vec<Selection>,
    /// Multiple-select questions, answered by any subset of options.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub multiple: Vec<MultipleSelection>,
    /// Readings that need a human look.
    pub review_count: usize,
    /// Mapping from template coordinates to scan coordinates, used to draw the
    /// readings back onto the scan.
    #[serde(skip)]
    pub transform: Homography,
    #[serde(skip)]
    pub response_transform: Homography,
}

/// Registers `scan` against template page `page_index` and reads it.
///
/// `crop` restricts the work to a sub-rectangle of the scan, which is what a
/// spread holding two pages needs; measurements are relative to the crop.
pub fn register_scan(
    template: &Template,
    page_index: usize,
    scan: &Gray,
    crop: Option<Rect>,
    options: Options,
) -> Result<Recognition> {
    register_scan_with(
        template,
        page_index,
        scan,
        crop,
        options,
        ScanControls::default(),
    )
}

pub fn register_scan_with(
    template: &Template,
    page_index: usize,
    scan: &Gray,
    crop: Option<Rect>,
    options: Options,
    controls: ScanControls,
) -> Result<Recognition> {
    let page = template
        .page(page_index)
        .ok_or_else(|| Error::Template(format!("template has no page {page_index}")))?;
    let cropped;
    let work: &Gray = match crop {
        Some(rect) => {
            cropped = scan.sub_image(rect);
            &cropped
        }
        None => scan,
    };
    let registration_options = registration::resolve_detect_options(
        template,
        options.registration,
        controls.use_template_density,
    );
    let registration = if controls.check_back_flip {
        registration::register(page, work, registration_options)?
    } else {
        registration::register_upright(page, work, registration_options)?
    };
    if registration.mode == AlignmentMode::CornerRegistered
        && registration.image_points.len() < page.marks.len()
    {
        if let Some(pno_block) = page
            .blocks
            .iter()
            .find(|b| b.kind == BlockKind::PageNumber)
        {
            let pno = read_page_number(work, &registration.transform, pno_block, options);
            let expected_page = (page.index + 1).to_string();
            let declares_expected = pno_block.cells.iter().any(|c| c.label == expected_page);
            let wrong_page = !pno.needs_review
                && declares_expected
                && pno.selected.as_deref() != Some(expected_page.as_str());
            if pno.selected.is_none() || wrong_page {
                return Err(Error::Registration(
                    "partial corner match does not match this page's printed page number".into(),
                ));
            }
        }
    }
    if !registration::has_answer_cells(page) {
        reject_wrong_empty_page(
            template,
            page,
            work,
            &registration,
            options,
            registration_options,
            controls.check_back_flip,
        )?;
    }
    let transform = &registration.transform;
    let response_transform = if registration.mode == AlignmentMode::CornerRegistered {
        crate::layout::response_transform(page, work, transform)
    } else {
        *transform
    };
    let mut recognition = read_page(
        page,
        work,
        transform,
        &response_transform,
        options,
        controls.barcode_mode,
    );
    recognition.registration = RegistrationInfo::from(&registration);
    recognition.registration.mode = registration.mode;
    recognition.template_id = template.id.clone();
    Ok(recognition)
}

/// Rejects a scan registered against a cell-free template page (e.g. a
/// subjective reverse side) when it strongly matches another page of the same
/// template that declares answer cells.
fn reject_wrong_empty_page(
    template: &Template,
    page: &Page,
    scan: &Gray,
    page_reg: &registration::Registration,
    options: Options,
    registration_options: DetectOptions,
    check_back_flip: bool,
) -> Result<()> {
    for other in &template.pages {
        if other.index == page.index || !registration::has_answer_cells(other) {
            continue;
        }
        let other_reg =
            registration::register_candidate(other, scan, registration_options, check_back_flip);
        if let Ok(other_reg) = other_reg {
            if crate::orientation::layout_score(other, scan, &other_reg.transform) <= 10.0 {
                continue;
            }
            let expected_other_page = (other.index + 1).to_string();
            let pno_block = other
                .blocks
                .iter()
                .find(|b| b.kind == BlockKind::PageNumber);
            let pno = pno_block
                .map(|block| read_page_number(scan, &other_reg.transform, block, options));
            let pno_matches = pno.as_ref().is_some_and(|reading| {
                !reading.needs_review
                    && reading.selected.as_deref() == Some(expected_other_page.as_str())
            });
            let pno_conflicts = pno.as_ref().is_some_and(|reading| {
                !reading.needs_review
                    && reading.selected.is_some()
                    && reading.selected.as_deref() != Some(expected_other_page.as_str())
            });
            let enough_marks = other_reg.mode == AlignmentMode::CornerRegistered
                && (other.marks.len() < 5 || other_reg.image_points.len() + 2 > other.marks.len());
            let more_marks = other_reg.image_points.len() > page_reg.image_points.len();
            let strong_mark_match = enough_marks && (more_marks || pno_matches);
            let clean_answer_match = if strong_mark_match || pno_conflicts {
                false
            } else {
                let response_transform = if other_reg.mode == AlignmentMode::CornerRegistered {
                    crate::layout::response_transform(other, scan, &other_reg.transform)
                } else {
                    other_reg.transform
                };
                let probe = read_page(
                    other,
                    scan,
                    &other_reg.transform,
                    &response_transform,
                    options,
                    BarcodeMode::default(),
                );
                let total = probe.selections.len();
                let clean = probe
                    .selections
                    .iter()
                    .filter(|s| s.selected.is_some() && !s.needs_review)
                    .count();
                let no_review = probe
                    .selections
                    .iter()
                    .filter(|s| !s.needs_review)
                    .count();
                let answered_front = total > 0 && clean >= 4 && clean * 4 >= total;
                let clean_pno_front = pno_matches && (total == 0 || no_review * 4 >= total * 3);
                answered_front || clean_pno_front
            };
            if strong_mark_match || clean_answer_match {
                return Err(Error::Registration(format!(
                    "scan matches template page {} rather than cell-free page {}",
                    other.index, page.index
                )));
            }
        }
    }
    Ok(())
}

/// Reads the page using an already fitted transform, skipping detection.
///
/// The companion of [`register_scan`]: the annotation pipeline and the
/// tests use it to re-measure with a known-good transform, and callers that
/// align sheets themselves (e.g. an external printer pipeline) can inject
/// their own transform.
pub fn read_with_transform(
    template: &Template,
    page_index: usize,
    scan: &Gray,
    transform: Homography,
    options: Options,
) -> Result<Recognition> {
    let page = template
        .page(page_index)
        .ok_or_else(|| Error::Template(format!("template has no page {page_index}")))?;
    let mut recognition = read_page(
        page,
        scan,
        &transform,
        &transform,
        options,
        BarcodeMode::Auto,
    );
    recognition.template_id = template.id.clone();
    Ok(recognition)
}

/// Reads with corner-mark evidence assumed.
fn read_page(
    page: &Page,
    scan: &Gray,
    transform: &Homography,
    response_transform: &Homography,
    options: Options,
    barcode_mode: BarcodeMode,
) -> Recognition {
    read_page_with_mode(
        page,
        scan,
        transform,
        response_transform,
        options,
        AlignmentMode::CornerRegistered,
        barcode_mode,
    )
}

/// Reads the page, scaling confidences by the alignment mode: content
/// alignment is weaker evidence than four corner marks (a slight rotation or
/// scale is uncompensated), so every confidence carries a 0.7 factor.
fn read_page_with_mode(
    page: &Page,
    scan: &Gray,
    transform: &Homography,
    response_transform: &Homography,
    options: Options,
    mode: AlignmentMode,
    barcode_mode: BarcodeMode,
) -> Recognition {
    // Content alignment is weaker evidence than four corner marks: the offset
    // comes from printed brackets, which are unambiguous, but a slight rotation or
    // scale is uncompensated. Reflect that in every confidence.
    let weight = match mode {
        AlignmentMode::CornerRegistered => 1.0,
        AlignmentMode::ContentAligned => 0.7,
    };
    // Question blocks that share a template column are measured against that
    // column's baseline: the median of the clean rows removes the printed
    // letter and bracket, which otherwise dominate thick-printed templates and
    // make a blank sheet read as letters being darker than each other. Blocks
    // without enough siblings keep the absolute measurement.
    let question_blocks: Vec<&Block> = page
        .blocks
        .iter()
        .filter(|b| b.kind == BlockKind::Question)
        .collect();
    let has_questions = !question_blocks.is_empty();
    let has_digits = page
        .blocks
        .iter()
        .any(|b| b.kind == BlockKind::CandidateNumber);
    let barcode_block = page
        .blocks
        .iter()
        .find(|b| b.kind == BlockKind::Barcode);
    let active_stages =
        usize::from(has_questions) + usize::from(has_digits) + usize::from(barcode_block.is_some());

    #[cfg(feature = "parallel")]
    let (measured, candidate_number, barcode) = if active_stages >= 2 {
        let (measured, (candidate_number, barcode)) = rayon::join(
            || {
                if has_questions {
                    measure_questions(scan, response_transform, &question_blocks, options)
                } else {
                    Vec::new()
                }
            },
            || {
                if has_digits && barcode_block.is_some() {
                    rayon::join(
                        || read_candidate_number(page, scan, response_transform, options),
                        || {
                            barcode_block.and_then(|block| {
                                barcode::decode_block_with_mode(
                                    scan,
                                    transform,
                                    block.area,
                                    barcode_mode,
                                )
                                .ok()
                            })
                        },
                    )
                } else {
                    let cand = if has_digits {
                        read_candidate_number(page, scan, response_transform, options)
                    } else {
                        None
                    };
                    let bar = barcode_block.and_then(|block| {
                        barcode::decode_block_with_mode(scan, transform, block.area, barcode_mode)
                            .ok()
                    });
                    (cand, bar)
                }
            },
        );
        (measured, candidate_number, barcode)
    } else {
        let measured = if has_questions {
            measure_questions(scan, response_transform, &question_blocks, options)
        } else {
            Vec::new()
        };
        let cand = if has_digits {
            read_candidate_number(page, scan, response_transform, options)
        } else {
            None
        };
        let bar = barcode_block.and_then(|block| {
            barcode::decode_block_with_mode(scan, transform, block.area, barcode_mode).ok()
        });
        (measured, cand, bar)
    };
    #[cfg(not(feature = "parallel"))]
    let (measured, candidate_number, barcode) = {
        let _ = active_stages;
        let measured = if has_questions {
            measure_questions(scan, response_transform, &question_blocks, options)
        } else {
            Vec::new()
        };
        let cand = if has_digits {
            read_candidate_number(page, scan, response_transform, options)
        } else {
            None
        };
        let bar = barcode_block.and_then(|block| {
            barcode::decode_block_with_mode(scan, transform, block.area, barcode_mode).ok()
        });
        (measured, cand, bar)
    };
    let mut selections = Vec::new();
    for (block, cells) in question_blocks.iter().zip(&measured) {
        let mut s = question_selection(block, cells, options.decide);
        s.confidence *= weight;
        selections.push(s);
    }
    selections.sort_by_key(|s| s.question.unwrap_or(u32::MAX));

    // Multiple-select rows use a column baseline when at least three rows share
    // a column: any unmarked cell is itself clean so its printed bracket is
    // subtracted out, while a column whose every row is marked falls back to
    // solo measurement. Smaller groups keep solo measurement.
    let multiple_blocks: Vec<&Block> = page
        .blocks
        .iter()
        .filter(|b| b.kind == BlockKind::Multiple)
        .collect();
    let (multiple_measured, multiple_grouped) = if multiple_blocks.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        measure_questions_with_grouping(scan, response_transform, &multiple_blocks, options)
    };
    let mut multiple: Vec<MultipleSelection> = multiple_blocks
        .iter()
        .zip(&multiple_measured)
        .zip(&multiple_grouped)
        .map(|((block, cells), &grouped)| {
            let margin = if grouped {
                MULTIPLE_GROUP_MARGIN
            } else {
                MULTIPLE_MARGIN
            };
            let lightest = cells.iter().map(|c| c.solid).fold(f64::MAX, f64::min);
            let all_dark = lightest >= 0.55 && cells.iter().all(|cell| cell.darkness >= 128.0);
            let baseline = if all_dark { 0.0 } else { lightest };
            let mut reading = read_multiple(block, cells, options.decide, margin, weight, baseline);
            let retry_margin = margin * 0.5;
            if grouped
                || reading.selected.len() >= 2
                || cells.iter().all(|c| c.solid < lightest + retry_margin)
            {
                return reading;
            }
            let inset = options.measure.solo_inset;
            let ink_margin = options.measure.ink_margin.max(100.0);
            let mut cores = fill::measure_solo_interior_block(
                scan,
                response_transform,
                block,
                MeasureOptions {
                    erode: options.measure.erode.max(3),
                    ink_margin,
                    solo_inset: if (inset - MeasureOptions::default().solo_inset).abs()
                        < f64::EPSILON
                    {
                        0.07
                    } else {
                        inset
                    },
                },
            );
            let blank = cores.iter().map(|c| c.solid).fold(f64::MAX, f64::min);
            let centers = fill::measure_solo_interior_block(
                scan,
                response_transform,
                block,
                MeasureOptions {
                    erode: 1,
                    ink_margin,
                    solo_inset: 0.4,
                },
            );
            for (core, center) in cores.iter_mut().zip(centers) {
                if center.solid <= 1.0 / 3.0 {
                    core.solid = blank;
                }
            }
            let retry = read_multiple(block, &cores, options.decide, retry_margin, weight, blank);
            if retry.selected.len() < 2 {
                return reading;
            }
            if reading
                .selected
                .iter()
                .any(|label| !retry.selected.contains(label))
            {
                reading.needs_review = true;
                return reading;
            }
            retry
        })
        .collect();
    multiple.sort_by_key(|m| m.question.unwrap_or(u32::MAX));

    let page_number = page
        .blocks
        .iter()
        .find(|b| b.kind == BlockKind::PageNumber)
        .map(|block| read_page_number(scan, transform, block, options));

    let absent = page
        .blocks
        .iter()
        .find(|b| b.kind == BlockKind::Absent)
        .map(|block| read_absent(scan, transform, block, options));

    let review_count = selections.iter().filter(|s| s.needs_review).count()
        + multiple.iter().filter(|m| m.needs_review).count()
        + usize::from(page_number.as_ref().is_some_and(|p| p.needs_review))
        + usize::from(absent.as_ref().is_some_and(|a| a.needs_review));

    Recognition {
        page: page.index,
        template_id: String::new(),
        registration: RegistrationInfo {
            mode,
            max_residual: 0.0,
            rotation_deg: 0.0,
            scale_x: 1.0,
            scale_y: 1.0,
            corners: Vec::new(),
        },
        page_number,
        absent,
        barcode,
        candidate_number,
        selections,
        multiple,
        review_count,
        transform: *transform,
        response_transform: *response_transform,
    }
}

/// Reads the candidate number.
///
/// The number is printed as one column of ten digit cells per digit, so each
/// column is decided on its own and the digits are joined in template order.
/// The columns are measured as one group because they share their glyph rows:
/// a printed 8 or 9 carries far more ink than a printed 1, and ranking those
/// solo would put a printed glyph above a real pencil mark.
fn read_candidate_number(
    page: &Page,
    scan: &Gray,
    transform: &Homography,
    options: Options,
) -> Option<CandidateNumber> {
    let mut blocks: Vec<&Block> = page
        .blocks
        .iter()
        .filter(|b| b.kind == BlockKind::CandidateNumber)
        .collect();
    if blocks.is_empty() {
        return None;
    }
    blocks.sort_by(|a, b| {
        a.area
            .x0
            .partial_cmp(&b.area.x0)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut value = String::new();
    let mut columns = Vec::with_capacity(blocks.len());
    let mut confidence = 1.0f64;
    // A digit grid declares one block per column, and those blocks share their
    // rows, so they are measured as a group when there are enough of them.
    let measured: Vec<Vec<fill::CellMeasure>> = if blocks.len() >= 3 {
        fill::measure_group(scan, transform, &blocks, options.measure)
    } else {
        blocks
            .iter()
            .map(|block| fill::measure_solo_block(scan, transform, block, options.measure))
            .collect()
    };
    for (block, cells) in blocks.iter().zip(&measured) {
        let reading = selection(block, cells, options.decide);
        value.push_str(reading.selected.as_deref().unwrap_or("-"));
        confidence = confidence.min(reading.confidence);
        columns.push(reading);
    }

    let needs_review = columns.iter().any(|c| c.needs_review);
    Some(CandidateNumber {
        value,
        confidence,
        needs_review,
        columns,
    })
}

const MULTIPLE_MARGIN: f64 = 0.20;

/// Lower margin when multiple-select rows are measured against a column
/// baseline, where printed brackets are subtracted out and blank cells sit near
/// zero rather than ~0.15.
const MULTIPLE_GROUP_MARGIN: f64 = 0.14;

fn read_multiple(
    block: &Block,
    cells: &[CellMeasure],
    options: DecideOptions,
    margin: f64,
    weight: f64,
    baseline: f64,
) -> MultipleSelection {
    let best = cells.iter().map(|c| c.solid).fold(0.0f64, f64::max);
    let floor = (baseline + margin).max(options.min_score);
    let marked = best >= floor;

    let selected: Vec<String> = block
        .cells
        .iter()
        .zip(cells)
        .filter(|(_, measure)| measure.solid >= floor)
        .map(|(cell, _)| cell.label.clone())
        .collect();

    MultipleSelection {
        question: block.question,
        name: block.name.clone(),
        scores: block
            .cells
            .iter()
            .zip(cells)
            .map(|(cell, measure)| (cell.label.clone(), measure.solid))
            .collect(),
        answered: !selected.is_empty(),
        needs_review: (!marked && best > options.min_score) || selected.is_empty(),
        confidence: if marked {
            ((best - baseline) / margin).clamp(0.0, 1.0) * weight
        } else {
            0.0
        },
        selected,
    }
}

/// Reads the page-number block (`PNO`).
///
/// Full-cell measurement works for standard boxes, but thick printed borders
/// on hollow page-number boxes can survive erosion and trigger a false
/// `Multiple` review. When that happens on a multi-cell block, re-measuring
/// the inset interiors against a shared block-level paper reference separates
/// solidly filled boxes from hollow ones while still flagging genuine
/// double-marked boxes.
fn read_page_number(
    scan: &Gray,
    transform: &Homography,
    block: &Block,
    options: Options,
) -> PageNumber {
    let cells = fill::measure_solo_block(scan, transform, block, options.measure);
    let mut decision = fill::decide(&cells, options.decide);
    if decision.reason == Some(fill::ReviewReason::Multiple)
        && block.cells.len() > 1
        && options.measure.solo_inset > 0.0
    {
        let interior = fill::measure_solo_interior_block(scan, transform, block, options.measure);
        let refined = fill::decide(&interior, options.decide);
        if !refined.needs_review {
            decision = refined;
        }
    }
    PageNumber {
        selected: decision.best.map(|i| block.cells[i].label.clone()),
        confidence: decision.confidence,
        needs_review: decision.needs_review,
        reason: decision.reason,
    }
}

/// Reads the absence bracket.
///
/// The bracket is printed on every sheet, so its ink is always present; only a
/// filled bracket darkens the whole cell. The test is therefore on the level of
/// the cell as a whole, not on the presence of any ink.
/// Reads the absence bracket: a printed shape with no siblings, so the cell
/// is judged by how dark its interior is.
fn read_absent(scan: &Gray, transform: &Homography, block: &Block, options: Options) -> AbsentMark {
    let cells = fill::measure_solo_block(scan, transform, block, options.measure);
    let level = cells.iter().map(|c| c.mean_level).fold(255.0f64, f64::min);
    // A filled box drops well below paper; the printed bracket alone does not.
    let marked = level < options.measure.ink_margin * 3.0;
    let confidence = ((options.measure.ink_margin * 3.0 - level).abs()
        / (options.measure.ink_margin * 3.0))
        .clamp(0.0, 1.0);
    AbsentMark {
        marked,
        confidence,
        needs_review: (level - options.measure.ink_margin * 3.0).abs() < 25.0,
        reason: None,
    }
}

/// Measures question blocks, subtracting a column baseline when several
/// blocks share the same template column (cells at nearly the same x).
///
/// The baseline is the median of the clean rows in that column: it captures
/// exactly the printed letter and bracket, which are identical on every row,
/// and leaves only the pencil mark. Thick-printed templates score ~0.2 solid
/// on a blank sheet without this subtraction, which makes an empty cell beat
/// `min_score` and reads letters instead of marks. Groups smaller than three
/// siblings cannot build a baseline and fall back to the absolute measure.
/// Measures question blocks: blocks sharing a template column are measured
/// against that column's baseline (the printed letter and bracket are
/// subtracted), the rest are measured absolutely.
fn measure_questions(
    scan: &Gray,
    transform: &Homography,
    blocks: &[&Block],
    options: Options,
) -> Vec<Vec<CellMeasure>> {
    let (mut rows, grouped) = measure_questions_with_grouping(scan, transform, blocks, options);
    for ((block, row), grouped) in blocks.iter().zip(&mut rows).zip(grouped) {
        if grouped {
            continue;
        }
        let printed_row = looks_like_printed_row(row, options.decide);
        let dense_print = !printed_row
            && row.len() >= 4
            && row.iter().all(|cell| cell.solid > options.decide.confident_score * 3.0)
            && fill::decide(row, options.decide).reason == Some(ReviewReason::Multiple);
        if !dense_print && !printed_row {
            continue;
        }
        let shortest = block
            .cells
            .iter()
            .map(|c| c.rect.width().min(c.rect.height()))
            .fold(f64::INFINITY, f64::min);
        let erode = if dense_print {
            (shortest / 4.0).round() as usize
        } else {
            (shortest / 3.0).ceil() as usize
        };
        if erode > options.measure.erode && erode <= options.measure.erode.saturating_mul(3) {
            let retry = fill::measure_solo_block(
                scan,
                transform,
                block,
                MeasureOptions {
                    erode,
                    ..options.measure
                },
            );
            if dense_print {
                let winner = fill::decide_single_choice(row, options.decide).best;
                let confirmed = fill::decide(&retry, options.decide);
                if winner.is_none() || confirmed.needs_review || confirmed.best != winner {
                    continue;
                }
                let lightest = retry.iter().map(|c| c.darkness).fold(f64::INFINITY, f64::min);
                let cores = fill::measure_solo_block(
                    scan,
                    transform,
                    block,
                    MeasureOptions {
                        erode: (erode + 1).min(options.measure.erode.saturating_mul(3)),
                        ..options.measure
                    },
                );
                if cores.iter().enumerate().all(|(i, cell)| {
                    Some(i) == winner
                        || (cell.solid < options.decide.min_score * 0.5
                            && cell.darkness <= lightest * 1.3)
                }) {
                    *row = retry;
                }
            } else if retry
                .iter()
                .all(|cell| cell.solid < options.decide.min_score * 0.5)
            {
                *row = retry;
            }
        }
    }
    rows
}

fn looks_like_printed_row(row: &[CellMeasure], options: DecideOptions) -> bool {
    if row.len() < 3
        || row
            .iter()
            .any(|c| c.residual >= 0.5 || c.solid >= options.confident_score * 6.0)
    {
        return false;
    }
    let decision = fill::decide(row, options);
    decision.reason == Some(ReviewReason::Multiple) && decision.alternates.len() + 1 == row.len()
}

fn measure_questions_with_grouping(
    scan: &Gray,
    transform: &Homography,
    blocks: &[&Block],
    options: Options,
) -> (Vec<Vec<CellMeasure>>, Vec<bool>) {
    // Group by column: blocks whose first-row cell edges all sit within
    // `TOLERANCE` px of the group's representative form one group. Template
    // generators jitter edges by a pixel between rows, so exact signatures
    // would split one printed column into fragments.
    const TOLERANCE: f64 = 3.0;

    let mut order: Vec<usize> = (0..blocks.len()).collect();
    order.sort_by_key(|&i| (blocks[i].cells.first().map_or(0.0, |c| c.rect.x0) * 10.0) as i64);

    let mut groups: Vec<Vec<usize>> = Vec::new();
    for index in order {
        let block = blocks[index];
        let edges: Vec<f64> = block.cells.iter().map(|c| c.rect.x0).collect();
        let fits = |group: &Vec<usize>| -> bool {
            let representative = blocks[group[0]];
            let rep: Vec<f64> = representative.cells.iter().map(|c| c.rect.x0).collect();
            rep.len() == edges.len()
                && rep
                    .iter()
                    .zip(&edges)
                    .all(|(a, b)| (a - b).abs() <= TOLERANCE)
        };
        match groups.iter_mut().rev().find(|group| fits(group)) {
            Some(group) => group.push(index),
            None => groups.push(vec![index]),
        }
    }

    let mut grouped = vec![false; blocks.len()];
    for members in &groups {
        if members.len() >= 3 {
            for &index in members {
                grouped[index] = true;
            }
        }
    }

    let mut measured = vec![Vec::new(); blocks.len()];
    if groups.len() > 1 {
        #[cfg(feature = "parallel")]
        let groups_iter = groups.par_iter();
        #[cfg(not(feature = "parallel"))]
        let groups_iter = groups.iter();
        let group_results: Vec<Vec<(usize, Vec<CellMeasure>)>> = groups_iter
            .map(|members| {
                let siblings: Vec<&Block> = members.iter().map(|&i| blocks[i]).collect();
                if siblings.len() >= 3 {
                    members
                        .iter()
                        .copied()
                        .zip(fill::measure_group(
                            scan,
                            transform,
                            &siblings,
                            options.measure,
                        ))
                        .collect()
                } else {
                    members
                        .iter()
                        .copied()
                        .zip(&siblings)
                        .map(|(index, block)| {
                            (
                                index,
                                fill::measure_solo_block(scan, transform, block, options.measure),
                            )
                        })
                        .collect()
                }
            })
            .collect();
        for res in group_results {
            for (index, cells) in res {
                measured[index] = cells;
            }
        }
    } else {
        for members in &groups {
            let siblings: Vec<&Block> = members.iter().map(|&i| blocks[i]).collect();
            if siblings.len() >= 3 {
                for (&index, cells) in members.iter().zip(fill::measure_group(
                    scan,
                    transform,
                    &siblings,
                    options.measure,
                )) {
                    measured[index] = cells;
                }
            } else {
                for (&index, block) in members.iter().zip(&siblings) {
                    measured[index] =
                        fill::measure_solo_block(scan, transform, block, options.measure);
                }
            }
        }
    }

    if blocks.len() >= 3 && groups.iter().all(|group| group.len() < 3) {
        let ambiguous: Vec<_> = measured
            .iter()
            .enumerate()
            .filter(|(_, cells)| {
                fill::decide(cells, options.decide).reason == Some(ReviewReason::Multiple)
            })
            .map(|(index, _)| index)
            .collect();
        let reference = &blocks[0].cells;
        let matching_glyphs = |block: &&Block| {
            block.cells.len() == reference.len()
                && block.cells.iter().zip(reference).all(|(a, b)| {
                    a.label == b.label
                        && (a.rect.width() - b.rect.width()).abs() <= TOLERANCE
                        && (a.rect.height() - b.rect.height()).abs() <= TOLERANCE
                })
        };
        if !ambiguous.is_empty() && blocks.iter().all(matching_glyphs) {
            let retry = fill::measure_group(
                scan,
                transform,
                blocks,
                MeasureOptions {
                    erode: options.measure.erode.saturating_add(2),
                    ..options.measure
                },
            );
            for index in ambiguous {
                let decision = fill::decide(&retry[index], options.decide);
                if !decision.needs_review
                    && retry[index].iter().enumerate().all(|(i, cell)| {
                        Some(i) == decision.best || cell.solid < options.decide.min_score
                    })
                {
                    measured[index].clone_from(&retry[index]);
                }
            }
        }
    }
    (measured, grouped)
}

/// Turns measured cells into a `Selection` for one single-choice question.
fn question_selection(block: &Block, cells: &[CellMeasure], options: DecideOptions) -> Selection {
    selection_from_decision(block, cells, fill::decide_single_choice(cells, options))
}

/// Turns measured cells into a `Selection` using the base area-ranked decision.
fn selection(block: &Block, cells: &[CellMeasure], options: DecideOptions) -> Selection {
    selection_from_decision(block, cells, fill::decide(cells, options))
}

fn selection_from_decision(
    block: &Block,
    cells: &[CellMeasure],
    decision: fill::Decision,
) -> Selection {
    Selection {
        question: block.question,
        name: block.name.clone(),
        selected: decision.best.map(|i| block.cells[i].label.clone()),
        also_marked: decision
            .alternates
            .iter()
            .filter_map(|i| block.cells.get(*i).map(|c| c.label.clone()))
            .collect(),
        scores: block
            .cells
            .iter()
            .zip(cells)
            .map(|(cell, measure)| (cell.label.clone(), measure.solid))
            .collect(),
        confidence: decision.confidence,
        needs_review: decision.needs_review,
        reason: decision.reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiple_blank_print_and_shading_are_not_all_selected() {
        let mut template = Template::open("tests/cases/23/23.json").expect("template");
        template.pages[0].blocks.retain(|b| b.question == Some(36));
        for (borders, filled_a, shift) in [
            ([0; 4], false, 0),
            ([3; 4], false, 0),
            ([3, 3, 2, 2], false, 0),
            ([3, 3, 2, 2], true, 0),
            ([3, 3, 1, 1], false, 0),
            ([3, 3, 1, 1], false, 1),
            ([3, 3, 1, 1], false, 270),
        ] {
            let mut pixels = vec![255; 270 * 960];
            for (left, border) in [126, 163, 201, 238].into_iter().zip(borders) {
                for y in 0..9 {
                    for x in 0..28 {
                        if border == 0 {
                            pixels[(945 + y) * 270 + left + x] = 220;
                        } else if (8..20).contains(&x)
                            && (!(8 + border..20 - border).contains(&x)
                                || !(border..9 - border).contains(&y))
                        {
                            pixels[(945 + y) * 270 + left + x + shift] = 0;
                        }
                    }
                }
            }
            if filled_a {
                for y in 945..954 {
                    pixels[y * 270 + 129..y * 270 + 151].fill(0);
                }
            }
            let scan = Gray::new(270, 960, pixels).expect("scan");
            let result = read_with_transform(
                &template,
                0,
                &scan,
                Homography::identity(),
                Options::default(),
            )
            .expect("reading");
            let expected: &[&str] = if filled_a { &["A"] } else { &[] };
            assert_eq!(
                result.multiple[0].selected, expected,
                "borders={borders:?}, shift={shift}"
            );
        }
    }

    #[test]
    fn multiple_ignores_a_bright_probe_outside_gray_paper() {
        let mut template = Template::open("tests/cases/23/23.json").expect("template");
        template.pages[0].blocks.retain(|b| b.question == Some(36));
        let mut pixels = vec![210; 270 * 970];
        for left in [126, 163] {
            for y in 944..955 {
                pixels[y * 270 + left..y * 270 + left + 14].fill(0);
            }
        }
        pixels[937 * 270 + 138..937 * 270 + 140].fill(255);
        let scan = Gray::new(270, 970, pixels).expect("scan");
        let result = read_with_transform(
            &template,
            0,
            &scan,
            Homography::identity(),
            Options::default(),
        )
        .expect("reading");
        assert_eq!(result.multiple[0].selected, ["A", "B"]);
    }

    #[test]
    fn multiple_retry_preserves_the_original_mark() {
        let mut template = Template::open("tests/cases/23/23.json").expect("template");
        template.pages[0].blocks.retain(|b| b.question == Some(36));
        let mut pixels = vec![255; 270 * 960];
        for (left, width, height, ink) in [(129, 22, 9, 175), (173, 8, 6, 0), (211, 8, 6, 0)] {
            for y in 945..945 + height {
                pixels[y * 270 + left..y * 270 + left + width].fill(ink);
            }
        }
        let scan = Gray::new(270, 960, pixels).expect("scan");
        let result = read_with_transform(
            &template,
            0,
            &scan,
            Homography::identity(),
            Options::default(),
        )
        .expect("reading");
        assert!(result.multiple[0].selected.iter().any(|label| label == "A"));
        assert!(result.multiple[0].needs_review);
    }

    #[test]
    fn partial_double_mark_is_not_uniform_print() {
        let mut row = vec![
            CellMeasure {
                residual: 0.3,
                solid: 0.18,
                mean_level: 190.0,
                darkness: 65.0,
            };
            4
        ];
        let options = DecideOptions::default();
        assert!(looks_like_printed_row(&row, options));
        for cell in &mut row[2..] {
            cell.solid = 0.03;
        }
        assert_eq!(fill::decide(&row, options).reason, Some(ReviewReason::Multiple));
        assert!(!looks_like_printed_row(&row, options));
    }
}
