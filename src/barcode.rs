//! Barcode decoding for the candidate-number region (`KSH`).
//!
//! Sheets carry QR, Code 128, or Code 39. Linear barcode decoding needs
//! the element widths in modules, recovered from the column ink profile of the
//! barcode band; QR grids are found and decoded directly from the sampled block.

use crate::error::{Error, Result};
use crate::geometry::{Homography, Point, Rect};
use crate::gray::Gray;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::cell::Cell;

thread_local! {
    static BARCODE_INK_SCRATCH: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
}

/// Symbol patterns of Code 128 in element widths, indexed by symbol value.
const PATTERNS: [&str; 107] = [
    "212222", "222122", "222221", "121223", "121322", "131222", "122213", "122312", "132212",
    "221213", "221312", "231212", "112232", "122132", "122231", "113222", "123122", "123221",
    "223211", "221132", "221231", "213212", "223112", "312131", "311222", "321122", "321221",
    "312212", "322112", "322211", "212123", "212321", "232121", "111323", "131123", "131321",
    "112313", "132113", "132311", "211313", "231113", "231311", "112133", "112331", "132131",
    "113123", "113321", "133121", "313121", "211331", "231131", "213113", "213311", "213131",
    "311123", "311321", "331121", "312113", "312311", "332111", "314111", "221411", "431111",
    "111224", "111422", "121124", "121421", "141122", "141221", "112214", "112412", "122114",
    "122411", "142112", "142211", "241211", "221114", "413111", "241112", "134111", "111242",
    "121142", "121241", "114212", "124112", "124211", "411212", "421112", "421211", "212141",
    "214121", "412121", "111143", "111341", "131141", "114113", "114311", "411113", "411311",
    "113141", "114131", "311141", "411131", "211412", "211214", "211232", "2331112",
];

const STOP: usize = 106;
mod code39;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BarcodeMode {
    #[default]
    Auto,
    QrOnly,
    LinearOnly,
    Disabled,
}

/// Enlargement applied to the sampled block before QR detection.
const QR_SCALE: u32 = 5;

#[derive(Clone, Debug, serde::Serialize)]
pub struct BarcodeResult {
    /// Decoded payload, empty when decoding failed.
    pub text: String,
    /// True when the symbol validated, including its checksum if required.
    pub check_ok: bool,
    /// Symbol values in order, including any guards and mandatory checksum.
    pub values: Vec<i32>,
    /// Largest deviation between an element and its module grid, in modules.
    pub width_error: f64,
    /// Why decoding failed, when it did.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl BarcodeResult {
    fn failed(error: impl Into<String>) -> Self {
        Self {
            text: String::new(),
            check_ok: false,
            values: Vec::new(),
            width_error: f64::INFINITY,
            error: Some(error.into()),
        }
    }
}

/// Decodes the barcode inside `area` of the template page.
///
/// The block also holds the human readable number and the candidate name, and a
/// scan may be scaled or slightly blurred, so no single band and threshold is
/// trustworthy on its own. Several hypotheses are decoded and the first result
/// whose check symbol validates is returned, which is how a real scanner avoids
/// guessing between equally plausible element widths.
pub fn decode_block(scan: &Gray, transform: &Homography, area: Rect) -> Result<BarcodeResult> {
    decode_block_with_mode(scan, transform, area, BarcodeMode::Auto)
}

pub fn decode_block_with_mode(
    scan: &Gray,
    transform: &Homography,
    area: Rect,
    mode: BarcodeMode,
) -> Result<BarcodeResult> {
    if mode == BarcodeMode::Disabled {
        return Err(Error::Decode("barcode recognition disabled".into()));
    }
    if area.width() < 8.0 || area.height() < 4.0 {
        return Err(Error::Decode("barcode area is too small".into()));
    }
    let rows = area.height().round().max(1.0) as usize;
    let cols = area.width().round().max(1.0) as usize;

    // The lattice steps are constant under an affine transform: the x taps of
    // the bilinear blend are one lattice shared by every row, each row only
    // picks two scan rows and a weight. That removes the per-sample transform
    // apply, floor and clamp and leaves plain indexed blends; only a genuinely
    // projective fit falls back to per-point sampling.
    let affine = transform.is_affine();
    let step_x = transform.m[0] / transform.m[8];
    // Structure of arrays: the blend loop loads three contiguous lanes and
    // vectorizes; a tuple-of-three interleaves padding between lanes.
    let col_taps: Option<(Vec<u32>, Vec<u32>, Vec<f64>)> = if affine {
        let (mut lefts, mut rights, mut weights) = (
            Vec::with_capacity(cols),
            Vec::with_capacity(cols),
            Vec::with_capacity(cols),
        );
        let mut px = transform.apply(Point::new(area.x0, area.y0)).x;
        for _ in 0..cols {
            let x0 = ((px - 0.5).floor() as isize).clamp(0, scan.width() as isize - 1);
            let fx = px - 0.5 - x0 as f64;
            let x1 = (x0 + 1).min(scan.width() as isize - 1);
            lefts.push(x0 as u32);
            rights.push(x1 as u32);
            weights.push(fx);
            px += step_x;
        }
        Some((lefts, rights, weights))
    } else {
        None
    };
    let col_taps = col_taps.as_ref();
    let c0 = transform.apply(Point::new(area.x0, area.y0));
    let c1 = transform.apply(Point::new(area.x1, area.y0));
    let c2 = transform.apply(Point::new(area.x0, area.y1));
    let c3 = transform.apply(Point::new(area.x1, area.y1));
    let safe_max_x = scan.width() as f64 - 1.6;
    let safe_max_y = scan.height() as f64 - 1.6;
    let all_safe = c0.x >= 0.6
        && c0.y >= 0.6
        && c0.x <= safe_max_x
        && c0.y <= safe_max_y
        && c1.x >= 0.6
        && c1.y >= 0.6
        && c1.x <= safe_max_x
        && c1.y <= safe_max_y
        && c2.x >= 0.6
        && c2.y >= 0.6
        && c2.x <= safe_max_x
        && c2.y <= safe_max_y
        && c3.x >= 0.6
        && c3.y >= 0.6
        && c3.x <= safe_max_x
        && c3.y <= safe_max_y;

    let mut ink_buf = BARCODE_INK_SCRATCH.with(Cell::take);
    let result = (|| {
        let needed = rows * cols;
        if ink_buf.len() < needed {
            ink_buf.resize(needed, 0.0);
        }
        let ink = &mut ink_buf[..needed];
        let pixels = scan.pixels();
        let stride = scan.width();
        let fill_row = |(y, line): (usize, &mut [f32])| {
            let ty = area.y0 + y as f64;
            match col_taps {
                Some((lefts, rights, weights)) => {
                    let sy = transform.apply(Point::new(area.x0, ty)).y - 0.5;
                    let row_y = sy.floor();
                    let fy = (sy - row_y) as f32;
                    let y0 = (row_y as isize).clamp(0, scan.height() as isize - 1) as usize;
                    let y1 = (row_y as isize + 1).clamp(0, scan.height() as isize - 1) as usize;
                    let (row_top, row_bottom) = (y0 * stride, y1 * stride);
                    let top_w = 1.0 - fy;
                    let scale = 1.0f32 / 255.0f32;
                    for (x, ((&xa, &xb), &fx_f64)) in lefts
                        .iter()
                        .zip(rights.iter())
                        .zip(weights.iter())
                        .enumerate()
                    {
                        let fx = fx_f64 as f32;
                        let w_l = 1.0 - fx;
                        let top = (f32::from(pixels[row_top + xa as usize]) * w_l
                            + f32::from(pixels[row_top + xb as usize]) * fx)
                            * top_w;
                        let bottom = (f32::from(pixels[row_bottom + xa as usize]) * w_l
                            + f32::from(pixels[row_bottom + xb as usize]) * fx)
                            * fy;
                        line[x] = 1.0 - (top + bottom) * scale;
                    }
                }
                None => {
                    let m = transform.coefficients();
                    let scale = 1.0f32 / 255.0f32;
                    let span_x = cols.saturating_sub(1) as f64;
                    if all_safe && (m[6] * span_x).abs() < 1e-4 {
                        let inv_span = if cols > 1 { 1.0 / span_x } else { 0.0 };
                        let p0 = transform.apply(Point::new(area.x0, ty));
                        let p1 = transform.apply(Point::new(area.x0 + span_x, ty));
                        let dpx = ((p1.x - p0.x) * inv_span) as f32;
                        let dpy = ((p1.y - p0.y) * inv_span) as f32;
                        let mut px = p0.x as f32;
                        let mut py = p0.y as f32;
                        for value in line.iter_mut() {
                            *value = (255.0 - scan.sample_in_bounds_f32_xy(px, py)) * scale;
                            px += dpx;
                            py += dpy;
                        }
                    } else if all_safe {
                        // 16-pixel piecewise-linear projective stepping: 16x fewer
                        // divisions with < 0.0005 px midpoint warp error.
                        let mut nx = m[0] * area.x0 + m[1] * ty + m[2];
                        let mut ny = m[3] * area.x0 + m[4] * ty + m[5];
                        let mut nw = m[6] * area.x0 + m[7] * ty + m[8];
                        let (dnx, dny, dnw) = (m[0], m[3], m[6]);
                        let mut p0x = (nx / nw) as f32;
                        let mut p0y = (ny / nw) as f32;
                        const SEG: usize = 16;
                        const INV_SEG: f32 = 1.0 / SEG as f32;
                        let mut chunks = line.chunks_exact_mut(SEG);
                        for chunk in &mut chunks {
                            nx += dnx * SEG as f64;
                            ny += dny * SEG as f64;
                            nw += dnw * SEG as f64;
                            let p1x = (nx / nw) as f32;
                            let p1y = (ny / nw) as f32;
                            let dpx = (p1x - p0x) * INV_SEG;
                            let dpy = (p1y - p0y) * INV_SEG;
                            let mut px = p0x;
                            let mut py = p0y;
                            for value in chunk.iter_mut() {
                                *value = (255.0 - scan.sample_in_bounds_f32_xy(px, py)) * scale;
                                px += dpx;
                                py += dpy;
                            }
                            p0x = p1x;
                            p0y = p1y;
                        }
                        for value in chunks.into_remainder().iter_mut() {
                            let inv_w = 1.0 / nw;
                            *value = (255.0
                                - scan.sample_in_bounds_f32_xy(
                                    (nx * inv_w) as f32,
                                    (ny * inv_w) as f32,
                                ))
                                * scale;
                            nx += dnx;
                            ny += dny;
                            nw += dnw;
                        }
                    } else {
                        let mut nx = m[0] * area.x0 + m[1] * ty + m[2];
                        let mut ny = m[3] * area.x0 + m[4] * ty + m[5];
                        let mut nw = m[6] * area.x0 + m[7] * ty + m[8];
                        let (dnx, dny, dnw) = (m[0], m[3], m[6]);
                        for value in line.iter_mut() {
                            let inv_w = if nw.abs() < 1e-12 { 1e12 } else { 1.0 / nw };
                            *value = ((255.0 - scan.sample(Point::new(nx * inv_w, ny * inv_w)))
                                / 255.0) as f32;
                            nx += dnx;
                            ny += dny;
                            nw += dnw;
                        }
                    }
                }
            }
        };
        #[cfg(feature = "parallel")]
        if rows * cols >= 24_000 {
            ink.par_chunks_mut(cols)
                .enumerate()
                .with_min_len(8)
                .for_each(fill_row);
        } else {
            ink.chunks_mut(cols).enumerate().for_each(fill_row);
        }
        #[cfg(not(feature = "parallel"))]
        ink.chunks_mut(cols).enumerate().for_each(fill_row);

        if mode == BarcodeMode::QrOnly {
            return decode_qr(ink, cols, rows)
                .ok_or_else(|| Error::Decode("no QR code found".into()));
        }

        let linear_result = decode_linear(ink, cols, rows);
        if let Ok(decoded) = linear_result {
            if decoded.check_ok || mode == BarcodeMode::LinearOnly {
                return Ok(decoded);
            }
            if let Some(qr) = decode_qr(ink, cols, rows) {
                return Ok(qr);
            }
            return Ok(decoded);
        }
        if mode != BarcodeMode::LinearOnly {
            if let Some(qr) = decode_qr(ink, cols, rows) {
                return Ok(qr);
            }
        }
        linear_result
    })();
    BARCODE_INK_SCRATCH.with(|cell| {
        let prev = cell.take();
        cell.set(if ink_buf.capacity() >= prev.capacity() {
            ink_buf
        } else {
            prev
        });
    });
    result
}

fn decode_linear(ink: &[f32], cols: usize, rows: usize) -> Result<BarcodeResult> {
    // A barcode row changes from ink to paper many times across the block; a row
    // of text changes a few times and a blank row not at all. Counting those
    // transitions therefore finds the symbol rows even when a line of text is
    // darker overall.
    let transitions: Vec<usize> = ink
        .chunks(cols)
        .map(|line| {
            line.windows(2)
                .filter(|pair| (pair[0] > 0.5) != (pair[1] > 0.5))
                .count()
        })
        .collect();
    let busiest = transitions.iter().copied().max().unwrap_or(0);
    if busiest < 10 {
        return Err(Error::Decode(
            "the barcode block contains no bar pattern".into(),
        ));
    }

    let mut thresholds: Vec<usize> = [0.8f64, 0.65, 0.5, 0.4, 0.3]
        .iter()
        .map(|f| (busiest as f64 * f) as usize)
        .collect();
    for absolute in [48usize, 32, 24, 16, 12, 10] {
        if absolute < busiest {
            thresholds.push(absolute);
        }
    }
    let mut bands: Vec<(usize, usize)> = Vec::new();
    for threshold in thresholds {
        let mut start_row: Option<usize> = None;
        for (y, count) in transitions.iter().enumerate() {
            if *count >= threshold {
                start_row.get_or_insert(y);
            } else if let Some(begin) = start_row.take() {
                if y - begin >= 6 {
                    bands.push((begin, y - 1));
                }
            }
        }
        if let Some(begin) = start_row {
            if rows - begin >= 6 {
                bands.push((begin, rows - 1));
            }
        }
    }
    bands.sort_by_key(|(a, b)| b - a);
    bands.dedup();
    if bands.is_empty() {
        return Err(Error::Decode("no barcode band found in the block".into()));
    }

    let mut best: Option<BarcodeResult> = None;
    let mut profile = vec![0.0f64; cols];
    for (top, bottom) in bands {
        profile.fill(0.0);
        for line in ink[top * cols..(bottom + 1) * cols].chunks(cols) {
            for (target, &value) in profile.iter_mut().zip(line) {
                *target += f64::from(value);
            }
        }
        let inv_rows = 1.0 / (bottom - top + 1) as f64;
        let mut tallest = 0.0f64;
        for value in &mut profile {
            *value *= inv_rows;
            if *value > tallest {
                tallest = *value;
            }
        }
        let edge_cut = tallest * 0.25;
        let Some(first) = profile.iter().position(|&v| v > edge_cut) else {
            continue;
        };
        let Some(last) = profile.iter().rposition(|&v| v > edge_cut) else {
            continue;
        };
        let window = &profile[first..=last];
        for level in [0.35, 0.5, 0.6] {
            for chunk in run_lengths(window, level) {
                let candidate = decode_elements(std::slice::from_ref(&chunk));
                if candidate.check_ok {
                    return Ok(candidate);
                }
                if let Some(code39) = code39::decode(&chunk) {
                    if best
                        .as_ref()
                        .map_or(true, |b| !b.check_ok || code39.width_error < b.width_error)
                    {
                        best = Some(code39);
                    }
                }
                if candidate.error.is_none()
                    && best
                        .as_ref()
                        .map_or(true, |b| !b.check_ok && candidate.width_error < b.width_error)
                {
                    best = Some(candidate);
                }
            }
        }
    }

    best.ok_or_else(|| Error::Decode("the barcode could not be decoded".into()))
}

/// Decodes a QR grid found anywhere in the sampled block.
///
/// The block is enlarged before detection: a sticker printed at roughly one
/// scan pixel per module leaves the grid too coarse for reliable error
/// correction, while the smoother copied grid can be sampled.
fn decode_qr(ink: &[f32], cols: usize, rows: usize) -> Option<BarcodeResult> {
    let pixels: Vec<u8> = ink
        .iter()
        .map(|value| (255.0 * (1.0 - f64::from(*value))).round().clamp(0.0, 255.0) as u8)
        .collect();
    let source = image::GrayImage::from_raw(cols as u32, rows as u32, pixels)?;
    let scaled = image::imageops::resize(
        &source,
        source.width() * QR_SCALE,
        source.height() * QR_SCALE,
        image::imageops::FilterType::Triangle,
    );
    let mut image = rqrr::PreparedImage::prepare_from_greyscale(
        scaled.width() as usize,
        scaled.height() as usize,
        |x, y| scaled.get_pixel(x as u32, y as u32)[0],
    );
    let grids = image.detect_grids();
    grids.iter().find_map(|grid| {
        grid.decode().ok().map(|(_, text)| BarcodeResult {
            text,
            check_ok: true,
            values: Vec::new(),
            width_error: 0.0,
            error: None,
        })
    })
}

/// Alternating bar and space widths, measured at the Otsu level of the profile.
///
/// The profile of a barcode is close to two-valued, so the level that best
/// separates ink from paper is a stable place to cut; a fraction of the peak
/// would instead follow the noise of a single bright column.
/// Measures the alternating bar and space widths of `profile` at the given
/// fraction of its peak, returning one candidate chunk per contiguous run.
/// Widths are in profile columns, normalised later against the module count.
fn run_lengths(profile: &[f64], level: f64) -> Vec<Vec<f64>> {
    let peak = profile.iter().copied().fold(0.0, f64::max);
    let floor = profile.iter().copied().fold(f64::MAX, f64::min);
    if peak - floor < 0.1 {
        return Vec::new();
    }
    let threshold = peak * level;

    let Some(first) = profile.iter().position(|v| *v > threshold) else {
        return Vec::new();
    };
    let Some(last) = profile.iter().rposition(|v| *v > threshold) else {
        return Vec::new();
    };
    let slice = &profile[first..=last];

    let mut runs: Vec<(bool, f64)> = Vec::new();
    let mut is_bar = slice[0] > threshold;
    let mut width = 0.0;
    for index in 0..slice.len() {
        let value = slice[index] > threshold;
        if value == is_bar {
            width += 1.0;
            continue;
        }
        let (a, b) = (slice[index - 1], slice[index]);
        let t = if (b - a).abs() < 1e-9 {
            0.5
        } else {
            ((threshold - a) / (b - a)).clamp(0.0, 1.0)
        };
        runs.push((is_bar, width - 1.0 + t));
        is_bar = value;
        width = 1.0 - t;
    }
    runs.push((is_bar, width));
    runs.retain(|(_, w)| *w > 0.05);

    // A gap much wider than one module separates the symbol from the number and
    // the name printed around it. The module width is unknown before decoding, so
    // it is estimated from the narrow elements of the profile; a gap also has to
    // stand out from the widest element, which is four modules.
    let mut narrow: Vec<f64> = runs.iter().map(|(_, w)| *w).collect();
    narrow.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let module = narrow
        .get(narrow.len() / 4)
        .copied()
        .unwrap_or(1.0)
        .max(1.0);
    let gap_limit = (module * 6.0).max(12.0);

    // The leading and trailing blank of the band belongs to the surrounding
    // paper, not to the symbol, so it is dropped as well.
    let mut chunks: Vec<Vec<f64>> = Vec::new();
    let mut current: Vec<f64> = Vec::new();
    for (bar, w) in runs {
        if !bar && w > gap_limit {
            if !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
            }
        } else {
            current.push(w);
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }

    // Trim the slivers that a noisy profile leaves at either end and the blank
    // elements that belong to the paper; neither is part of the symbol.
    for chunk in &mut chunks {
        while chunk.len() > 1 && (chunk[0] < module * 0.45 || chunk[0] > module * 3.0) {
            chunk.remove(0);
        }
        while chunk.len() > 1
            && chunk
                .last()
                .is_some_and(|w| *w < module * 0.45 || *w > module * 3.0)
        {
            chunk.pop();
        }
    }
    chunks.retain(|c| !c.is_empty());
    chunks
}

/// Picks the element run that fits a Code 128 grid and decodes it.
///
/// A symbol occupies six elements and eleven modules, the stop pattern seven
/// elements and thirteen modules, so an `n` symbol code has `6n + 7` elements
/// spanning `11n + 13` modules. Scan noise blurs the outer edges of the band, so
/// a few leading and trailing elements are dropped until the count matches, and
/// the best fit wins.
/// Decodes Code 128 element widths into values, trying the edge trims until
/// the element count matches a legal symbol layout.
fn decode_elements(chunks: &[Vec<f64>]) -> BarcodeResult {
    let mut best: Option<BarcodeResult> = None;
    for chunk in chunks {
        for drop_front in 0..=2usize {
            for drop_back in 0..=2usize {
                if chunk.len() < drop_front + drop_back + 13 {
                    continue;
                }
                let body = &chunk[drop_front..chunk.len() - drop_back];
                let Some(symbols) = body.len().checked_sub(7).map(|n| n / 6) else {
                    continue;
                };
                if symbols < 2 || body.len() != 6 * symbols + 7 {
                    continue;
                }
                let modules = 11 * symbols + 13;
                let total: f64 = body.iter().sum();
                let module = total / modules as f64;
                if module <= 0.0 {
                    continue;
                }
                let mut quantized: Vec<i32> =
                    body.iter().map(|w| (w / module).round() as i32).collect();
                // Rounding each element independently can leave the total one
                // module off (a 4-module bar at 4.51 of the estimated width
                // becomes 5). The symbol still has to span exactly `modules`, so
                // nudge the single element that sits closest to a boundary of
                // its width, which is the one rounding was least sure about.
                let delta = modules as i32 - quantized.iter().sum::<i32>();
                if delta != 0 && delta.abs() <= 2 {
                    for _ in 0..delta.abs() {
                        let step: i32 = if delta > 0 { 1 } else { -1 };
                        let mut pick: Option<(f64, usize)> = None;
                        for (index, (w, q)) in body.iter().zip(&quantized).enumerate() {
                            let next = q + step;
                            if !(1..=4).contains(&next) {
                                continue;
                            }
                            // Distance from the current quantisation boundary.
                            let fraction = (w / module) - f64::from(*q);
                            let slack = if step > 0 {
                                0.5 - fraction
                            } else {
                                fraction + 0.5
                            };
                            if slack < 0.0 {
                                continue;
                            }
                            if pick.map_or(true, |(best, _)| slack < best) {
                                pick = Some((slack, index));
                            }
                        }
                        let Some((_, index)) = pick else { break };
                        quantized[index] += step;
                    }
                }
                if quantized.iter().any(|q| !(1..=4).contains(q)) {
                    continue;
                }
                if quantized.iter().sum::<i32>() as usize != modules {
                    continue;
                }
                let error = body
                    .iter()
                    .zip(&quantized)
                    .map(|(w, q)| (w - module * f64::from(*q)).abs())
                    .fold(0.0f64, f64::max)
                    / module;
                let decoded = decode_symbols(&quantized, error);
                if best.as_ref().map_or(true, |current| {
                    (decoded.check_ok && !current.check_ok)
                        || (decoded.check_ok == current.check_ok
                            && decoded.width_error < current.width_error)
                }) {
                    best = Some(decoded);
                }
            }
        }
    }
    best.unwrap_or_else(|| BarcodeResult::failed("element widths do not fit a Code 128 grid"))
}

fn decode_symbols(quantized: &[i32], width_error: f64) -> BarcodeResult {
    let mut values = Vec::new();
    let mut index = 0;
    while index + 6 <= quantized.len() {
        // The stop pattern is one element longer than a regular symbol.
        let stop_start = quantized.len() - 7;
        if index == stop_start {
            let pattern: String = quantized[index..]
                .iter()
                .map(|v| char::from(b'0' + *v as u8))
                .collect();
            if pattern == PATTERNS[STOP] {
                values.push(STOP as i32);
            } else {
                return BarcodeResult {
                    text: String::new(),
                    check_ok: false,
                    values,
                    width_error,
                    error: Some(format!("unexpected stop pattern {pattern}")),
                };
            }
            break;
        }
        let pattern: String = quantized[index..index + 6]
            .iter()
            .map(|v| char::from(b'0' + *v as u8))
            .collect();
        let Some(value) = PATTERNS.iter().position(|p| *p == pattern) else {
            return BarcodeResult {
                text: String::new(),
                check_ok: false,
                values,
                width_error,
                error: Some(format!("unknown symbol pattern {pattern}")),
            };
        };
        values.push(value as i32);
        index += 6;
    }

    decode_values(values, width_error)
}

/// Validates a decoded value sequence: start symbol, check digit (modulo 103
/// over the data values), and stop pattern. `width_error` is the residual of
/// the width fit, kept so the caller can prefer the tightest of several
/// hypotheses.
fn decode_values(values: Vec<i32>, width_error: f64) -> BarcodeResult {
    let decoded = decode_payload(&values);
    let check_ok = decoded.is_ok();
    let (text, error) = match decoded {
        Ok(text) => (text, None),
        Err(msg) => (String::new(), Some(msg)),
    };
    BarcodeResult {
        text,
        check_ok,
        values,
        width_error,
        error,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CodeSet {
    A,
    B,
    C,
}

fn decode_payload(values: &[i32]) -> std::result::Result<String, String> {
    use CodeSet::{A, B, C};
    let [start, data @ .., check, 106] = values else {
        return Err("missing Code 128 start, check or stop".into());
    };
    let mut set = match start {
        103 => A,
        104 => B,
        105 => C,
        _ => return Err("invalid Code 128 start".into()),
    };
    if data.is_empty() || data.iter().any(|v| !(0..=102).contains(v)) {
        return Err("invalid Code 128 payload".into());
    }
    let sum = data
        .iter()
        .enumerate()
        .fold(*start % 103, |sum, (i, value)| {
            (sum + value * ((i + 1) % 103) as i32) % 103
        });
    if *check != sum {
        return Err(format!(
            "check symbol {check} does not match computed {sum}"
        ));
    }
    let mut text = String::new();
    let mut shift = false;
    let mut upper = false;
    let mut upper_shift = false;
    for (i, &value) in data.iter().enumerate() {
        let active = if shift {
            if set == A {
                B
            } else {
                A
            }
        } else {
            set
        };
        if shift && value > 95 {
            return Err("Code 128 SHIFT must precede a data character".into());
        }
        if active == C && value < 100 {
            text.push(char::from(b'0' + (value / 10) as u8));
            text.push(char::from(b'0' + (value % 10) as u8));
        } else if value <= 95 {
            let ascii = if active == A && value >= 64 {
                value - 64
            } else {
                value + 32
            };
            text.push(char::from(
                (ascii + if upper ^ upper_shift { 128 } else { 0 }) as u8,
            ));
            shift = false;
            upper_shift = false;
        } else {
            match (active, value) {
                (_, 102) => {
                    if i != 0 {
                        text.push('\u{1d}');
                    }
                }
                (A | B, 96 | 97) => {}
                (A | B, 98) => shift = true,
                (A | B, 99) => set = C,
                (A | C, 100) => set = B,
                (B | C, 101) => set = A,
                (B, 100) | (A, 101) => {
                    if upper_shift {
                        upper = !upper;
                        upper_shift = false;
                    } else {
                        upper_shift = true;
                    }
                }
                _ => return Err("invalid Code 128 control symbol".into()),
            }
        }
    }
    if shift || upper_shift || text.is_empty() {
        return Err("incomplete Code 128 payload".into());
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(start: i32, data: &[i32]) -> BarcodeResult {
        let check = (start
            + data
                .iter()
                .enumerate()
                .map(|(i, value)| (i as i32 + 1) * value)
                .sum::<i32>())
            % 103;
        let widths = [start]
            .into_iter()
            .chain(data.iter().copied())
            .chain([check, STOP as i32])
            .flat_map(|value| {
                PATTERNS[value as usize]
                    .bytes()
                    .map(|b| f64::from(b - b'0') * 2.5)
            })
            .collect();
        decode_elements(&[widths])
    }

    #[test]
    fn code_128_a_with_shift() {
        let result = decode(103, &[33, 65, 98, 65, 58]);
        assert!(result.check_ok);
        assert_eq!(result.text, "A\x01aZ");
    }

    #[test]
    fn code_128_b_switches_to_c_then_a() {
        let result = decode(104, &[65, 99, 12, 98, 101, 58, 100, 90]);
        assert!(result.check_ok);
        assert_eq!(result.text, "a1298Zz");
    }

    #[test]
    fn code_128_rejects_incorrect_check_symbol() {
        assert!(!decode_values(vec![104, 65, 0, 106], 0.0).check_ok);
    }
}
