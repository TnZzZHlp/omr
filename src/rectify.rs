//! Whole-page image rectification and cropping from a fitted template
//! registration.
//!
//! [`crate::registration::register`] produces a [`Homography`] mapping template
//! coordinates into the raw scan, including any 90°/180°/270° orientation,
//! skew, scale and perspective distortion. Backward-warping a target rectangle
//! in template space through that homography yields an upright, deskewed and
//! cleanly cropped image with excess scanner borders removed.

use crate::error::{Error, Result};
use crate::geometry::{Homography, Point, Rect};
use crate::gray::Gray;
use crate::recognize::Options;
use crate::registration::{self, Registration};
use crate::template::{Page, Template};
use image::{DynamicImage, GrayImage, RgbImage};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Default margin (in template pixels) kept outside the registration marks and
/// answer blocks when cropping with [`CropBounds::Marks`].
pub const DEFAULT_MARGIN: f64 = 40.0;

/// How the crop rectangle in template coordinates is chosen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CropBounds {
    /// Bounding box of all registration marks and answer blocks, expanded by
    /// `margin` template pixels on every side (clamped to `x >= 0, y >= 0`).
    /// Keeps the marks, headers and footers while trimming outer black scanner
    /// borders.
    Marks { margin: f64 },
    /// Full template canvas inferred symmetrically from the corner marks:
    /// `[0, 0] .. [x0 + x1, y0 + y1]`, unioned with any declared blocks.
    FullPage,
    /// Explicit rectangle in template coordinates.
    Rect(Rect),
}

impl Default for CropBounds {
    fn default() -> Self {
        Self::Marks {
            margin: DEFAULT_MARGIN,
        }
    }
}

/// Resolution scaling applied to the rectified output image.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum OutputScale {
    /// 1:1 template coordinate pixels (default). Produces identical output
    /// dimensions across every sheet of the same template.
    #[default]
    Template,
    /// Matches the average scan-to-template scale of the fitted registration,
    /// preserving the raw scan's native DPI.
    ScanNative,
    /// Explicit scale factor in output pixels per template pixel.
    Factor(f64),
}

/// Controls how a registered scan is rectified and cropped.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RectifyOptions {
    pub bounds: CropBounds,
    pub scale: OutputScale,
    /// Fill value (0..=255) for pixels whose inverse-mapped coordinates fall
    /// outside the source scan. Defaults to `255` (paper white).
    pub background: u8,
}

impl Default for RectifyOptions {
    fn default() -> Self {
        Self {
            bounds: CropBounds::default(),
            scale: OutputScale::default(),
            background: 255,
        }
    }
}

/// Computes the target crop rectangle in template coordinates for `page`.
pub fn target_rect(page: &Page, bounds: CropBounds) -> Result<Rect> {
    match bounds {
        CropBounds::Rect(rect) => {
            if !rect.x0.is_finite()
                || !rect.y0.is_finite()
                || !rect.x1.is_finite()
                || !rect.y1.is_finite()
                || rect.width() <= 0.0
                || rect.height() <= 0.0
            {
                return Err(Error::Image("invalid crop rectangle".into()));
            }
            Ok(rect)
        }
        CropBounds::Marks { margin } => {
            let content = page_content_union(page).ok_or_else(|| {
                Error::Template("template page declares no marks or blocks to crop".into())
            })?;
            let pad = if margin.is_finite() {
                margin.max(0.0)
            } else {
                0.0
            };
            let expanded = content.expand(pad);
            Ok(Rect::new(
                expanded.x0.max(0.0),
                expanded.y0.max(0.0),
                expanded.x1,
                expanded.y1,
            ))
        }
        CropBounds::FullPage => {
            let content = page_content_union(page).ok_or_else(|| {
                Error::Template("template page declares no marks or blocks to crop".into())
            })?;
            let marks = page.extent().unwrap_or(content);
            let x1 = (marks.x0 + marks.x1).max(content.x1);
            let y1 = (marks.y0 + marks.y1).max(content.y1);
            Ok(Rect::new(0.0, 0.0, x1, y1))
        }
    }
}

/// Resolves the output pixel scale factor for `registration`.
pub fn resolve_scale(scale: OutputScale, registration: &Registration) -> Result<f64> {
    let factor = match scale {
        OutputScale::Template => 1.0,
        OutputScale::ScanNative => 0.5 * (registration.scale_x + registration.scale_y),
        OutputScale::Factor(f) => f,
    };
    if !factor.is_finite() || factor <= 0.0 {
        return Err(Error::Image(format!("invalid output scale {factor}")));
    }
    Ok(factor)
}

/// Rectifies and crops a grayscale scan using an already fitted `transform`
/// (mapping template coordinates to scan coordinates).
pub fn rectify_gray(
    scan: &Gray,
    transform: &Homography,
    crop: Rect,
    scale: f64,
    background: u8,
) -> Result<Gray> {
    let (out_w, out_h) = output_dimensions(crop, scale)?;
    let sw = scan.width();
    let sh = scan.height();
    let sw_f = sw as f64;
    let sh_f = sh as f64;
    let inv_scale = 1.0 / scale;
    let m = transform.coefficients();
    let is_affine = transform.is_affine();

    let mut out = vec![background; out_w * out_h];
    #[cfg(feature = "parallel")]
    let out_rows = out.par_chunks_mut(out_w);
    #[cfg(not(feature = "parallel"))]
    let out_rows = out.chunks_mut(out_w);
    out_rows
        .enumerate()
        .for_each(|(oy, row)| {
            let ty = crop.y0 + (oy as f64 + 0.5) * inv_scale;
            let tx0 = crop.x0 + 0.5 * inv_scale;
            if is_affine {
                let inv_w = 1.0 / if m[8].abs() < 1e-12 { 1e-12 } else { m[8] };
                let a = m[0] * inv_w;
                let b = m[1] * inv_w;
                let c = m[2] * inv_w;
                let d = m[3] * inv_w;
                let e = m[4] * inv_w;
                let f = m[5] * inv_w;
                let mut sx = a * tx0 + b * ty + c;
                let mut sy = d * tx0 + e * ty + f;
                let dsx = a * inv_scale;
                let dsy = d * inv_scale;
                for px in row.iter_mut() {
                    *px = sample_gray_oob(scan, sx, sy, sw_f, sh_f, background);
                    sx += dsx;
                    sy += dsy;
                }
            } else {
                let mut u = m[0] * tx0 + m[1] * ty + m[2];
                let mut v = m[3] * tx0 + m[4] * ty + m[5];
                let mut w = m[6] * tx0 + m[7] * ty + m[8];
                let du = m[0] * inv_scale;
                let dv = m[3] * inv_scale;
                let dw = m[6] * inv_scale;
                for px in row.iter_mut() {
                    let denom = if w.abs() < 1e-12 { 1e-12 } else { w };
                    let sx = u / denom;
                    let sy = v / denom;
                    *px = sample_gray_oob(scan, sx, sy, sw_f, sh_f, background);
                    u += du;
                    v += dv;
                    w += dw;
                }
            }
        });

    Gray::new(out_w, out_h, out)
}

/// Rectifies and crops an RGB image using an already fitted `transform`
/// (mapping template coordinates to scan coordinates).
pub fn rectify_rgb(
    image: &RgbImage,
    transform: &Homography,
    crop: Rect,
    scale: f64,
    background: [u8; 3],
) -> Result<RgbImage> {
    let (out_w, out_h) = output_dimensions(crop, scale)?;
    let sw = image.width() as usize;
    let sh = image.height() as usize;
    let sw_f = sw as f64;
    let sh_f = sh as f64;
    let src = image.as_raw();
    let inv_scale = 1.0 / scale;
    let m = transform.coefficients();
    let is_affine = transform.is_affine();

    let row_bytes = out_w * 3;
    let mut out = vec![0u8; row_bytes * out_h];
    #[cfg(feature = "parallel")]
    let out_rows = out.par_chunks_mut(row_bytes);
    #[cfg(not(feature = "parallel"))]
    let out_rows = out.chunks_mut(row_bytes);
    out_rows
        .enumerate()
        .for_each(|(oy, row)| {
            let ty = crop.y0 + (oy as f64 + 0.5) * inv_scale;
            let tx0 = crop.x0 + 0.5 * inv_scale;
            if is_affine {
                let inv_w = 1.0 / if m[8].abs() < 1e-12 { 1e-12 } else { m[8] };
                let a = m[0] * inv_w;
                let b = m[1] * inv_w;
                let c = m[2] * inv_w;
                let d = m[3] * inv_w;
                let e = m[4] * inv_w;
                let f = m[5] * inv_w;
                let mut sx = a * tx0 + b * ty + c;
                let mut sy = d * tx0 + e * ty + f;
                let dsx = a * inv_scale;
                let dsy = d * inv_scale;
                for dst in row.chunks_exact_mut(3) {
                    let rgb = sample_rgb_oob(src, sw, sh, sx, sy, sw_f, sh_f, background);
                    dst.copy_from_slice(&rgb);
                    sx += dsx;
                    sy += dsy;
                }
            } else {
                let mut u = m[0] * tx0 + m[1] * ty + m[2];
                let mut v = m[3] * tx0 + m[4] * ty + m[5];
                let mut w = m[6] * tx0 + m[7] * ty + m[8];
                let du = m[0] * inv_scale;
                let dv = m[3] * inv_scale;
                let dw = m[6] * inv_scale;
                for dst in row.chunks_exact_mut(3) {
                    let denom = if w.abs() < 1e-12 { 1e-12 } else { w };
                    let sx = u / denom;
                    let sy = v / denom;
                    let rgb = sample_rgb_oob(src, sw, sh, sx, sy, sw_f, sh_f, background);
                    dst.copy_from_slice(&rgb);
                    u += du;
                    v += dv;
                    w += dw;
                }
            }
        });

    let out_w_u32 = u32::try_from(out_w).map_err(|_| Error::Image("output width overflow".into()))?;
    let out_h_u32 =
        u32::try_from(out_h).map_err(|_| Error::Image("output height overflow".into()))?;
    RgbImage::from_raw(out_w_u32, out_h_u32, out)
        .ok_or_else(|| Error::Image("failed to assemble rectified RGB image".into()))
}

/// Rectifies and crops `image` using an already fitted `registration`,
/// preserving grayscale (`ImageLuma8`) vs RGB output.
pub fn rectify_image(
    image: &DynamicImage,
    page: &Page,
    registration: &Registration,
    options: RectifyOptions,
) -> Result<DynamicImage> {
    rectify_image_with_transform(
        image,
        page,
        &registration.transform,
        registration.scale_x,
        registration.scale_y,
        options,
    )
}

/// Rectifies and crops `image` using a fitted `transform` and axis scales
/// (e.g. from [`crate::Recognition`]), preserving grayscale vs RGB output.
pub fn rectify_image_with_transform(
    image: &DynamicImage,
    page: &Page,
    transform: &Homography,
    scale_x: f64,
    scale_y: f64,
    options: RectifyOptions,
) -> Result<DynamicImage> {
    let crop = target_rect(page, options.bounds)?;
    let scale = match options.scale {
        OutputScale::Template => 1.0,
        OutputScale::ScanNative => 0.5 * (scale_x + scale_y),
        OutputScale::Factor(f) => f,
    };
    if !scale.is_finite() || scale <= 0.0 {
        return Err(Error::Image(format!("invalid output scale {scale}")));
    }
    match image {
        DynamicImage::ImageLuma8(luma) => {
            let gray = Gray::new(
                luma.width() as usize,
                luma.height() as usize,
                luma.as_raw().clone(),
            )?;
            let warped = rectify_gray(&gray, transform, crop, scale, options.background)?;
            let w = u32::try_from(warped.width())
                .map_err(|_| Error::Image("output width overflow".into()))?;
            let h = u32::try_from(warped.height())
                .map_err(|_| Error::Image("output height overflow".into()))?;
            let out = GrayImage::from_raw(w, h, warped.pixels().to_vec())
                .ok_or_else(|| Error::Image("failed to assemble rectified gray image".into()))?;
            Ok(DynamicImage::ImageLuma8(out))
        }
        other => {
            let rgb = other.to_rgb8();
            let bg = [options.background; 3];
            let warped = rectify_rgb(&rgb, transform, crop, scale, bg)?;
            Ok(DynamicImage::ImageRgb8(warped))
        }
    }
}

/// One-call grayscale rectification: registers `scan` against `page_index` of
/// `template`, then warps and crops it according to `rectify`.
pub fn rectify_scan(
    template: &Template,
    page_index: usize,
    scan: &Gray,
    options: Options,
    rectify: RectifyOptions,
) -> Result<(Gray, Registration)> {
    let page = template
        .page(page_index)
        .ok_or_else(|| Error::Template(format!("template has no page {page_index}")))?;
    let registration = register_for_rectify(template, page, scan, options)?;
    let crop = target_rect(page, rectify.bounds)?;
    let scale = resolve_scale(rectify.scale, &registration)?;
    let warped = rectify_gray(
        scan,
        &registration.transform,
        crop,
        scale,
        rectify.background,
    )?;
    Ok((warped, registration))
}

/// One-call color-preserving rectification: registers `image` against
/// `page_index` of `template`, then warps and crops the original image.
pub fn rectify_dynamic_image(
    template: &Template,
    page_index: usize,
    image: &DynamicImage,
    options: Options,
    rectify: RectifyOptions,
) -> Result<(DynamicImage, Registration)> {
    let page = template
        .page(page_index)
        .ok_or_else(|| Error::Template(format!("template has no page {page_index}")))?;
    let gray = Gray::from_dynamic(image.clone());
    let registration = register_for_rectify(template, page, &gray, options)?;
    let warped = rectify_image(image, page, &registration, rectify)?;
    Ok((warped, registration))
}

/// Target orientation for template-free auto-rectification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AutoOrientation {
    /// Rotate so the longer side of the corner rectangle is horizontal (default,
    /// matches A3/B4 double-column answer sheets).
    #[default]
    Landscape,
    /// Rotate so the longer side of the corner rectangle is vertical.
    Portrait,
    /// Keep the scan's current coarse orientation (only deskew fine tilt).
    Keep,
}

/// Options for template-free four-corner black-mark rectification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutoRectifyOptions {
    /// Margin in output pixels kept outside the four corner mark centres
    /// (default `45.0` px, preserving the marks, header and footer while
    /// trimming outer scanner borders).
    pub margin: f64,
    /// Desired coarse orientation of the cropped sheet.
    pub orientation: AutoOrientation,
    /// Fill value (0..=255) for out-of-bounds pixels (default `255` = white).
    pub background: u8,
}

impl Default for AutoRectifyOptions {
    fn default() -> Self {
        Self {
            margin: 45.0,
            orientation: AutoOrientation::Landscape,
            background: 255,
        }
    }
}

/// Result of template-free four-corner mark detection.
#[derive(Clone, Debug)]
pub struct AutoCorners {
    /// Detected outer corner mark centres in scan coordinates, ordered
    /// `[top_left, top_right, bottom_left, bottom_right]` in the chosen
    /// upright orientation.
    pub corners: [Point; 4],
    /// Distance between left and right corner marks in pixels.
    pub span_w: f64,
    /// Distance between top and bottom corner marks in pixels.
    pub span_h: f64,
}

/// Detects the four outer solid-black corner marks of an answer sheet without
/// needing a template.
pub fn detect_auto_corners(scan: &Gray, orientation: AutoOrientation) -> Result<AutoCorners> {
    let candidates = detect_solid_marks(scan, estimate_paper_level(scan));
    if candidates.len() < 4 {
        return Err(Error::Registration(format!(
            "found only {} solid corner mark candidates (need at least 4)",
            candidates.len()
        )));
    }
    let quad = find_largest_rectangle(&candidates, scan.width() as f64, scan.height() as f64)
        .ok_or_else(|| {
            Error::Registration("could not find four corner marks forming a rectangle".into())
        })?;
    let ordered = order_quad(quad, scan, orientation);
    let span_w = 0.5
        * (ordered[0].distance(ordered[1]) + ordered[2].distance(ordered[3]));
    let span_h = 0.5
        * (ordered[0].distance(ordered[2]) + ordered[1].distance(ordered[3]));
    Ok(AutoCorners {
        corners: ordered,
        span_w,
        span_h,
    })
}

/// Template-free rectification and cropping of a `DynamicImage` (preserving
/// grayscale vs RGB) using only the four outer solid-black corner marks.
pub fn rectify_auto_image(
    image: &DynamicImage,
    options: AutoRectifyOptions,
) -> Result<(DynamicImage, AutoCorners)> {
    let gray = Gray::from_dynamic(image.clone());
    let detected = detect_auto_corners(&gray, options.orientation)?;
    let margin = if options.margin.is_finite() {
        options.margin.max(0.0)
    } else {
        0.0
    };
    let dst = [
        Point::new(margin, margin),
        Point::new(margin + detected.span_w, margin),
        Point::new(margin, margin + detected.span_h),
        Point::new(margin + detected.span_w, margin + detected.span_h),
    ];
    let transform = Homography::fit(&dst, &detected.corners)?;
    let crop = Rect::new(
        0.0,
        0.0,
        detected.span_w + 2.0 * margin,
        detected.span_h + 2.0 * margin,
    );
    let out = match image {
        DynamicImage::ImageLuma8(_) => {
            let warped = rectify_gray(&gray, &transform, crop, 1.0, options.background)?;
            let w = u32::try_from(warped.width())
                .map_err(|_| Error::Image("output width overflow".into()))?;
            let h = u32::try_from(warped.height())
                .map_err(|_| Error::Image("output height overflow".into()))?;
            let buf = GrayImage::from_raw(w, h, warped.pixels().to_vec())
                .ok_or_else(|| Error::Image("failed to assemble rectified gray image".into()))?;
            DynamicImage::ImageLuma8(buf)
        }
        other => {
            let rgb = other.to_rgb8();
            let warped = rectify_rgb(&rgb, &transform, crop, 1.0, [options.background; 3])?;
            DynamicImage::ImageRgb8(warped)
        }
    };
    Ok((out, detected))
}

pub(crate) fn estimate_paper_level(scan: &Gray) -> u8 {
    let pixels = scan.pixels();
    let mut hist = [[0u32; 256]; 4];
    let mut groups = pixels.chunks_exact(52);
    for group in &mut groups {
        for (lane, sample) in hist.iter_mut().zip(group.chunks_exact(13)) {
            lane[usize::from(sample[0])] += 1;
        }
    }
    for &px in groups.remainder().iter().step_by(13) {
        hist[0][usize::from(px)] += 1;
    }
    let target_rank = pixels.len().div_ceil(13) * 9 / 10;
    let mut acc = 0usize;
    let mut paper = 200u8;
    for val in 0..256 {
        acc += hist.iter().map(|lane| lane[val] as usize).sum::<usize>();
        if acc > target_rank {
            paper = (val as u8).max(1);
            break;
        }
    }
    paper
}

/// Finds isolated solid dark marks (surrounded by paper white) across `scan`.
pub(crate) fn detect_solid_marks(scan: &Gray, paper: u8) -> Vec<Point> {
    detect_solid_marks_tuned(scan, paper, 55, 80, 32, 64, 4, 4)
}

/// Relaxed corner-mark candidate detector used only in Stage 2 precise rescue
/// when the fast pass fails to find an intact 4-corner rectangle.
pub(crate) fn detect_solid_marks_precise(scan: &Gray, paper: u8) -> Vec<Point> {
    detect_solid_marks_tuned(scan, paper, 38, 70, 48, 128, 12, 8)
}

#[allow(clippy::too_many_arguments)]
fn detect_solid_marks_tuned(
    scan: &Gray,
    paper: u8,
    ink_delta: u8,
    inner_pct: u16,
    ring_max_pct: usize,
    max_candidates: usize,
    quad_closest: usize,
    quad_strongest: usize,
) -> Vec<Point> {
    let (w, h) = (scan.width(), scan.height());
    let (w2, h2) = (w / 2, h / 2);
    if w2 < 32 || h2 < 32 {
        return Vec::new();
    }
    let pixels = scan.pixels();
    let ink_level = paper.saturating_sub(ink_delta).max(1);

    let stride2 = w2 + 1;
    let mut int2 = vec![0u16; stride2 * (h2 + 1)];
    for (y, rows) in pixels.chunks_exact(w * 2).enumerate() {
        let (top, bottom) = rows.split_at(w);
        let (before, after) = int2.split_at_mut((y + 1) * stride2);
        let prev = &before[y * stride2 + 1..];
        let row = &mut after[1..stride2];
        for ((out, a), b) in row.iter_mut().zip(top.chunks_exact(2)).zip(bottom.chunks_exact(2)) {
            *out = u16::from(a[0] < ink_level)
                + u16::from(a[1] < ink_level)
                + u16::from(b[0] < ink_level)
                + u16::from(b[1] < ink_level);
        }
        let mut sum = 0u16;
        for (out, &above) in row.iter_mut().zip(prev) {
            let dark = *out;
            sum = sum.wrapping_add(dark);
            *out = above.wrapping_add(sum);
        }
    }
    let rect_sum = |x0: usize, y0: usize, x1: usize, y1: usize| -> u16 {
        let top = &int2[y0 * stride2..];
        let bottom = &int2[y1 * stride2..];
        bottom[x1]
            .wrapping_sub(top[x1])
            .wrapping_sub(bottom[x0].wrapping_sub(top[x0]))
    };

    // 7x7 at 2x scale (= 14x14 px at 1x) catches solid marks from ~14 px up to
    // ~50 px, while the 14-unit (28 px) outer ring rejects scanner black borders
    // and large shaded blocks. Clamp the outer ring to the image bounds so valid
    // marks near the paper edge are not skipped.
    let probe = 7usize;
    let pad = 14usize;
    let inner_max = (probe * probe * 4) as u16;
    let inner_min = (inner_max * inner_pct) / 100;

    #[derive(Clone, Copy)]
    struct Cluster {
        sx: f64,
        sy: f64,
        weight: f64,
        count: usize,
        center: Point,
    }
    let mut clusters: Vec<Cluster> = Vec::new();
    let mut first_active = 0;
    let mut blocks = Vec::with_capacity(w2 / 4 + 1);
    for y in 0..=(h2 - probe) {
        let oy0 = y.saturating_sub(pad);
        let oy1 = (y + probe + pad).min(h2);
        let oh = oy1 - oy0;
        if y % 2 == 0 {
            blocks.clear();
            let bottom = (y + probe + 1).min(h2);
            for x in (0..=w2 - probe).step_by(4) {
                if rect_sum(x, y, (x + probe + 3).min(w2), bottom) >= inner_min {
                    blocks.push(x);
                }
            }
        }
        for &start in &blocks {
            for x in start..(start + 4).min(w2 - probe + 1) {
                let inner = rect_sum(x, y, x + probe, y + probe);
                if inner < inner_min {
                    continue;
                }
                let ox0 = x.saturating_sub(pad);
                let ox1 = (x + probe + pad).min(w2);
                let ring_max = ((ox1 - ox0) * oh - probe * probe) * 4;
                let outer = rect_sum(ox0, oy0, ox1, oy1);
                let ring_dark = outer.saturating_sub(inner) as usize;
                if ring_dark * 100 > ring_max * ring_max_pct {
                    continue;
                }
                let cx = (x as f64 + probe as f64 * 0.5) * 2.0;
                let cy = (y as f64 + probe as f64 * 0.5) * 2.0;
                let weight = f64::from(inner);
                while first_active < clusters.len() && cy - clusters[first_active].center.y >= 40.0 {
                    first_active += 1;
                }
                if let Some(c) = clusters[first_active..]
                    .iter_mut()
                    .find(|c| cy - c.center.y < 40.0 && (c.center.x - cx).abs() < 40.0)
                {
                    c.sx += cx * weight;
                    c.sy += cy * weight;
                    c.weight += weight;
                    c.count += 1;
                    c.center = Point::new(c.sx / c.weight, c.sy / c.weight);
                } else {
                    clusters.push(Cluster {
                        sx: cx * weight,
                        sy: cy * weight,
                        weight,
                        count: 1,
                        center: Point::new(cx, cy),
                    });
                }
            }
        }
    }
    clusters.retain(|c| c.count >= 2);
    let mut selected = Vec::with_capacity(max_candidates);
    let mut used = vec![false; clusters.len()];
    let wf = w as f64;
    let hf = h as f64;
    let corners = [(0.0, 0.0), (wf, 0.0), (0.0, hf), (wf, hf)];
    for (q_idx, &(corner_x, corner_y)) in corners.iter().enumerate() {
        let mut q_indices: Vec<usize> = clusters
            .iter()
            .enumerate()
            .filter(|&(_, c)| {
                let mx = c.center.x;
                let my = c.center.y;
                let right = mx >= wf * 0.5;
                let bottom = my >= hf * 0.5;
                let idx = usize::from(right) + usize::from(bottom) * 2;
                idx == q_idx
            })
            .map(|(i, _)| i)
            .collect();
        // Keep closest to the outer corner.
        q_indices.sort_by(|&a, &b| {
            let distance = |p: Point| (p.x - corner_x).powi(2) + (p.y - corner_y).powi(2);
            distance(clusters[a].center).total_cmp(&distance(clusters[b].center))
        });
        for &i in q_indices.iter().take(quad_closest) {
            if !used[i] {
                used[i] = true;
                selected.push(clusters[i]);
            }
        }
        // Keep strongest by weight in the quadrant.
        q_indices.sort_by(|&a, &b| clusters[b].weight.total_cmp(&clusters[a].weight));
        for &i in q_indices.iter().take(quad_strongest) {
            if !used[i] {
                used[i] = true;
                selected.push(clusters[i]);
            }
        }
    }
    let mut rest: Vec<usize> = (0..clusters.len()).filter(|&i| !used[i]).collect();
    rest.sort_by(|&a, &b| clusters[b].weight.total_cmp(&clusters[a].weight));
    for i in rest {
        if selected.len() >= max_candidates {
            break;
        }
        selected.push(clusters[i]);
    }

    // Refine each candidate centre at 1x resolution.
    selected
        .into_iter()
        .map(|c| refine_mark_centroid(scan, c.center, ink_level))
        .collect()
}

/// Refines a dark mark centre by computing the darkness-weighted centroid of
/// ink pixels inside a local window around `approx`.
fn refine_mark_centroid(scan: &Gray, approx: Point, ink_level: u8) -> Point {
    let r = 22isize;
    let cx = approx.x.round() as isize;
    let cy = approx.y.round() as isize;
    let x0 = (cx - r).max(0) as usize;
    let y0 = (cy - r).max(0) as usize;
    let x1 = (cx + r).min(scan.width().saturating_sub(1) as isize) as usize;
    let y1 = (cy + r).min(scan.height().saturating_sub(1) as isize) as usize;
    let (mut sum_w, mut sum_x, mut sum_y) = (0.0f64, 0.0f64, 0.0f64);
    for y in y0..=y1 {
        let offset = y * scan.width();
        for (dx, &px) in scan.pixels()[offset + x0..=offset + x1].iter().enumerate() {
            let x = x0 + dx;
            if px < ink_level {
                let w = f64::from(ink_level - px);
                sum_w += w;
                sum_x += (x as f64 + 0.5) * w;
                sum_y += (y as f64 + 0.5) * w;
            }
        }
    }
    if sum_w > 0.0 {
        Point::new(sum_x / sum_w, sum_y / sum_w)
    } else {
        approx
    }
}

/// Finds the largest-area 4-point near-rectangle among `candidates`.
fn find_largest_rectangle(candidates: &[Point], w: f64, h: f64) -> Option<[Point; 4]> {
    let min_side = 0.25 * w.min(h);
    let best = match_rectangle(candidates, 0.35 * w.hypot(h), min_side, |_| true);
    let min_area = best.as_ref().map_or(0.0, |b| b.0) * 1.35;
    match_triple(candidates, w, h, min_side, min_area, |_| true)
        .or(best)
        .map(|(_, q)| q)
}

pub(crate) fn match_rectangle(
    candidates: &[Point],
    min_diag: f64,
    min_side: f64,
    accept: impl Fn([Point; 4]) -> bool,
) -> Option<(f64, [Point; 4])> {
    let mut best: Option<(f64, [Point; 4])> = None;

    let mut sorted: Vec<_> = candidates.iter().copied().enumerate().collect();
    sorted.sort_unstable_by(|a, b| a.1.x.total_cmp(&b.1.x));
    let mut best_area = -1.0;
    for (i, &a) in candidates.iter().enumerate() {
        for j in (i + 1)..candidates.len() {
            let b = candidates[j];
            let diag_sq = (a.x - b.x).powi(2) + (a.y - b.y).powi(2);
            if diag_sq < min_diag * min_diag {
                continue;
            }
            let diag = diag_sq.sqrt();
            let mx = 0.5 * (a.x + b.x);
            let my = 0.5 * (a.y + b.y);
            let r = 0.5 * diag;
            let r_tol = (0.04 * r).max(20.0);
            let sym_tol = (0.04 * r).max(24.0);

            let high = r + r_tol;
            if diag * high + (r + high) * sym_tol + 1e-6 < best_area {
                continue;
            }
            let low_sq = (r - r_tol).max(0.0).powi(2);
            let high_sq = high * high;
            for (k, &c) in candidates.iter().enumerate() {
                let dc_sq = (c.x - mx).powi(2) + (c.y - my).powi(2);
                if dc_sq < low_sq || dc_sq > high_sq || k == i || k == j {
                    continue;
                }
                let target = Point::new(2.0 * mx - c.x, 2.0 * my - c.y);
                let start = sorted.partition_point(|(_, p)| p.x < target.x - sym_tol);
                let mut nearest = sym_tol * sym_tol;
                let mut l = usize::MAX;
                for &(idx, p) in &sorted[start..] {
                    if p.x > target.x + sym_tol {
                        break;
                    }
                    if idx == i || idx == j || idx == k {
                        continue;
                    }
                    let dist = (p.x - target.x).powi(2) + (p.y - target.y).powi(2);
                    if dist < nearest || (dist == nearest && idx < l) {
                        nearest = dist;
                        l = idx;
                    }
                }
                if l <= k || l == usize::MAX {
                    continue;
                }
                let d = candidates[l];
                if min_side > 0.0
                    && a.distance(c)
                        .min(c.distance(b))
                        .min(b.distance(d))
                        .min(d.distance(a))
                        < min_side
                {
                    continue;
                }
                let area = ((c.x - a.x) * (d.y - a.y) - (c.y - a.y) * (d.x - a.x)).abs();
                if area > best_area && accept([a, c, b, d]) {
                    best_area = area;
                    best = Some((area, [a, c, b, d]));
                }
            }
        }
    }

    best
}

pub(crate) fn match_triple(
    candidates: &[Point],
    w: f64,
    h: f64,
    min_side: f64,
    min_area: f64,
    accept: impl Fn([Point; 4]) -> bool,
) -> Option<(f64, [Point; 4])> {
    // Folded/torn corner fallback: if a 3-corner right-angle triple (a, b, c)
    // implies a 4th corner `d = a + c - b` inside the scan with a much larger
    // rectangle (> 1.35x the best 4-corner match, e.g. full sheet vs half-sheet),
    // reconstruct the missing corner.
    let mut best_3: Option<(f64, [Point; 4])> = None;
    if min_area > (w + 40.0) * (h + 40.0) {
        return None;
    }
    let mut edges = Vec::with_capacity(candidates.len());
    let mut threshold = min_area;
    for (b_idx, &b) in candidates.iter().enumerate() {
        edges.clear();
        for (idx, &p) in candidates.iter().enumerate() {
            let x = p.x - b.x;
            let y = p.y - b.y;
            let sq = x * x + y * y;
            if idx != b_idx && sq >= min_side * min_side {
                edges.push((p, x, y, sq));
            }
        }
        for (idx, &(a, abx, aby, ab_sq)) in edges.iter().enumerate() {
            for &(c, cbx, cby, cb_sq) in &edges[idx + 1..] {
                let dot = abx * cbx + aby * cby;
                if dot * dot > 0.026 * 0.026 * ab_sq * cb_sq {
                    continue;
                }
                let area = (abx * cby - aby * cbx).abs();
                if area <= threshold {
                    continue;
                }
                let d = Point::new(a.x + c.x - b.x, a.y + c.y - b.y);
                if d.x < -20.0 || d.y < -20.0 || d.x > w + 20.0 || d.y > h + 20.0 {
                    continue;
                }
                if accept([a, b, c, d]) {
                    threshold = area;
                    best_3 = Some((area, [a, b, c, d]));
                }
            }
        }
    }

    best_3
}

/// Orders the 4 corners `[TL, TR, BL, BR]` according to `orientation`, using
/// centre-edge fiducial marks and top/bottom content cues to resolve 180° flips.
fn order_quad(
    quad: [Point; 4],
    scan: &Gray,
    orientation: AutoOrientation,
) -> [Point; 4] {
    // Sort clockwise around centroid in image coordinates (y downwards).
    let cx = quad.iter().map(|p| p.x).sum::<f64>() * 0.25;
    let cy = quad.iter().map(|p| p.y).sum::<f64>() * 0.25;
    let center = Point::new(cx, cy);
    let mut ring = quad;
    ring.sort_by(|a, b| {
        let ang_a = (a.y - cy).atan2(a.x - cx);
        let ang_b = (b.y - cy).atan2(b.x - cx);
        ang_a.total_cmp(&ang_b)
    });

    // Two possible edge assignments: edge 0->1 is top, or edge 1->2 is top.
    let e01 = ring[0].distance(ring[1]);
    let e12 = ring[1].distance(ring[2]);
    let want_e01_top = match orientation {
        AutoOrientation::Landscape => e01 >= e12,
        AutoOrientation::Portrait => e01 <= e12,
        AutoOrientation::Keep => {
            // Keep whichever edge is more horizontal in the raw scan.
            (ring[1].x - ring[0].x).abs() >= (ring[2].x - ring[1].x).abs()
        }
    };

    // Build `[TL, TR, BL, BR]` for the chosen axis (clockwise ring: 0->1->2->3
    // has 0=TL, 1=TR, 2=BR, 3=BL when 0->1 is the top edge).
    let cand_a = if want_e01_top {
        [ring[0], ring[1], ring[3], ring[2]]
    } else {
        [ring[1], ring[2], ring[0], ring[3]]
    };
    if orientation == AutoOrientation::Keep {
        // Ensure top edge is above bottom edge in raw scan.
        let top_y = 0.5 * (cand_a[0].y + cand_a[1].y);
        let bot_y = 0.5 * (cand_a[2].y + cand_a[3].y);
        return if top_y <= bot_y {
            cand_a
        } else {
            [cand_a[3], cand_a[2], cand_a[1], cand_a[0]]
        };
    }

    // Resolve 180° flip: compare `cand_a` vs `cand_b` (180° rotated).
    let cand_b = [cand_a[3], cand_a[2], cand_a[1], cand_a[0]];
    let score_a = upright_evidence(&cand_a, center, scan);
    let score_b = upright_evidence(&cand_b, center, scan);
    if score_b > score_a {
        cand_b
    } else {
        cand_a
    }
}

/// Positive score when `quad = [TL, TR, BL, BR]` appears upright rather than
/// upside down:
/// 1. On sheets with top/bottom centre fiducial marks, the bottom-centre mark
///    is inset inward above the page footer while the top-centre mark sits on
///    the top edge line.
/// 2. Secondary cue: ink density in the top 15% (header/title/exam info) vs
///    bottom 15%.
fn upright_evidence(quad: &[Point; 4], center: Point, scan: &Gray) -> f64 {
    let top_in = edge_mid_inward_offset(quad[0], quad[1], center, scan);
    let bot_in = edge_mid_inward_offset(quad[2], quad[3], center, scan);
    if let (Some(t), Some(b)) = (top_in, bot_in) {
        if (b - t).abs() > 4.0 {
            return (b - t) * 10.0;
        }
    }
    // Secondary cue: sample mean darkness in top strip vs bottom strip inside
    // the sheet (exam headers & essay starts sit near the top).
    let top_dark = strip_darkness(scan, quad, 0.05, 0.22);
    let bot_dark = strip_darkness(scan, quad, 0.78, 0.95);
    top_dark - bot_dark
}

/// Locates a centre-edge fiducial mark directly in `scan` around the midpoint
/// of edge `a -> b` and returns its signed inward offset toward `center`.
fn edge_mid_inward_offset(a: Point, b: Point, center: Point, scan: &Gray) -> Option<f64> {
    let mid = Point::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y));
    let vx = b.x - a.x;
    let vy = b.y - a.y;
    let len = vx.hypot(vy).max(1e-6);
    let (tx, ty) = (vx / len, vy / len);
    let (mut nx, mut ny) = (-ty, tx);
    if (center.x - mid.x) * nx + (center.y - mid.y) * ny < 0.0 {
        nx = -nx;
        ny = -ny;
    }

    // Search a local grid around `mid` (+/-50 px tangential, -12..+45 px inward)
    // for the darkest 10x10 solid block.
    let mut best_score = f64::MAX;
    let mut best_pt: Option<Point> = None;
    let mut best_in = 0.0f64;
    let mut u = -50.0f64;
    while u <= 50.0 {
        let mut v = -12.0f64;
        while v <= 45.0 {
            let cx = mid.x + tx * u + nx * v;
            let cy = mid.y + ty * u + ny * v;
            // 5x5 sparse sample over a 12x12 patch.
            let mut sum = 0.0f64;
            for dy in [-5.0, -2.5, 0.0, 2.5, 5.0] {
                for dx in [-5.0, -2.5, 0.0, 2.5, 5.0] {
                    sum += scan.sample(Point::new(cx + dx, cy + dy));
                }
            }
            let mean = sum / 25.0;
            if mean < best_score {
                best_score = mean;
                best_pt = Some(Point::new(cx, cy));
                best_in = v;
            }
            v += 3.0;
        }
        u += 4.0;
    }
    // Require a genuinely dark solid mark (mean luma < 110).
    let pt = best_pt.filter(|_| best_score < 110.0)?;
    let refined = refine_mark_centroid(scan, pt, 140);
    let refined_in = (refined.x - mid.x) * nx + (refined.y - mid.y) * ny;
    if (refined_in - best_in).abs() < 15.0 {
        Some(refined_in)
    } else {
        Some(best_in)
    }
}

fn strip_darkness(scan: &Gray, quad: &[Point; 4], v0: f64, v1: f64) -> f64 {
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for iy in 0..8 {
        let v = v0 + (v1 - v0) * (iy as f64 + 0.5) / 8.0;
        let left = Point::new(
            quad[0].x + (quad[2].x - quad[0].x) * v,
            quad[0].y + (quad[2].y - quad[0].y) * v,
        );
        let right = Point::new(
            quad[1].x + (quad[3].x - quad[1].x) * v,
            quad[1].y + (quad[3].y - quad[1].y) * v,
        );
        for ix in 0..24 {
            let u = 0.05 + 0.90 * (ix as f64 + 0.5) / 24.0;
            let p = Point::new(
                left.x + (right.x - left.x) * u,
                left.y + (right.y - left.y) * u,
            );
            sum += 255.0 - scan.sample(p);
            count += 1;
        }
    }
    if count > 0 {
        sum / count as f64
    } else {
        0.0
    }
}

fn register_for_rectify(
    template: &Template,
    page: &Page,
    scan: &Gray,
    options: Options,
) -> Result<Registration> {
    let detect = registration::resolve_detect_options(template, options.registration, true);
    registration::register(page, scan, detect)
}

fn page_content_union(page: &Page) -> Option<Rect> {
    let marks = page.marks.iter().filter_map(|m| m.found);
    let blocks = page.blocks.iter().map(|b| b.area);
    marks.chain(blocks).reduce(Rect::union)
}

fn output_dimensions(crop: Rect, scale: f64) -> Result<(usize, usize)> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(Error::Image(format!("invalid output scale {scale}")));
    }
    let w = (crop.width() * scale).round();
    let h = (crop.height() * scale).round();
    if !w.is_finite() || !h.is_finite() || w < 1.0 || h < 1.0 {
        return Err(Error::Image("crop region is empty".into()));
    }
    Ok((w as usize, h as usize))
}

#[inline]
fn sample_gray_oob(
    scan: &Gray,
    sx: f64,
    sy: f64,
    sw_f: f64,
    sh_f: f64,
    background: u8,
) -> u8 {
    if sx < 0.0 || sy < 0.0 || sx >= sw_f || sy >= sh_f {
        return background;
    }
    if sx >= 0.5 && sy >= 0.5 && sx < sw_f - 1.5 && sy < sh_f - 1.5 {
        return scan.sample_in_bounds_f32(sx, sy).round().clamp(0.0, 255.0) as u8;
    }
    scan.sample(Point::new(sx, sy)).round().clamp(0.0, 255.0) as u8
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn sample_rgb_oob(
    src: &[u8],
    sw: usize,
    sh: usize,
    sx: f64,
    sy: f64,
    sw_f: f64,
    sh_f: f64,
    background: [u8; 3],
) -> [u8; 3] {
    if sx < 0.0 || sy < 0.0 || sx >= sw_f || sy >= sh_f {
        return background;
    }
    let x = (sx - 0.5).clamp(0.0, (sw.saturating_sub(1)) as f64);
    let y = (sy - 0.5).clamp(0.0, (sh.saturating_sub(1)) as f64);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(sw.saturating_sub(1));
    let y1 = (y0 + 1).min(sh.saturating_sub(1));
    let fx = (x - x0 as f64) as f32;
    let fy = (y - y0 as f64) as f32;

    let i00 = (y0 * sw + x0) * 3;
    let i10 = (y0 * sw + x1) * 3;
    let i01 = (y1 * sw + x0) * 3;
    let i11 = (y1 * sw + x1) * 3;

    let mut out = [0u8; 3];
    for c in 0..3 {
        let p00 = f32::from(src[i00 + c]);
        let p10 = f32::from(src[i10 + c]);
        let p01 = f32::from(src[i01 + c]);
        let p11 = f32::from(src[i11 + c]);
        let top = p00 + (p10 - p00) * fx;
        let bottom = p01 + (p11 - p01) * fx;
        out[c] = (top + (bottom - top) * fy).round().clamp(0.0, 255.0) as u8;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orientation::QuarterTurn;

    /// Adds a thick dark scanner border around `scan` to simulate raw flatbed/
    /// feeder scans with excess margins.
    fn add_dark_border(scan: &Gray, border: usize) -> Gray {
        let w = scan.width() + border * 2;
        let h = scan.height() + border * 2;
        let mut pixels = vec![20u8; w * h];
        for y in 0..scan.height() {
            let src = &scan.pixels()[y * scan.width()..(y + 1) * scan.width()];
            let dst_start = (y + border) * w + border;
            pixels[dst_start..dst_start + scan.width()].copy_from_slice(src);
        }
        Gray::new(w, h, pixels).expect("bordered raster")
    }

    #[test]
    fn register_and_rectify_all_four_orientations() {
        let template = Template::open("tests/cases/1/1.mb").expect("template");
        let base_scan = Gray::open("tests/cases/1/data/1/1.jpg").expect("scan");
        let bordered = add_dark_border(&base_scan, 80);

        for turn in [
            QuarterTurn::Deg0,
            QuarterTurn::Deg90,
            QuarterTurn::Deg180,
            QuarterTurn::Deg270,
        ] {
            let input = turn.rotate_scan(&bordered);
            let (rectified, reg) = rectify_scan(
                &template,
                0,
                &input,
                Options::default(),
                RectifyOptions::default(),
            )
            .unwrap_or_else(|e| panic!("turn {turn:?} failed: {e}"));

            assert!(
                reg.max_residual < 4.0,
                "turn {turn:?} residual too large: {}",
                reg.max_residual
            );

            // Top and bottom strips of the rectified image should be clean paper
            // (the 80 px dark border must be cropped off).
            let top_mean: f64 = rectified.pixels()[..rectified.width() * 5]
                .iter()
                .map(|&p| f64::from(p))
                .sum::<f64>()
                / (rectified.width() * 5) as f64;
            assert!(
                top_mean > 200.0,
                "turn {turn:?} top strip still dark: {top_mean:.1}"
            );

            // Verify the rectified image is upright by checking its aspect ratio
            // matches the landscape template.
            assert!(
                rectified.width() > rectified.height(),
                "turn {turn:?} output not landscape: {}x{}",
                rectified.width(),
                rectified.height()
            );

            // Re-registering the rectified image with FullPage bounds should yield
            // near-zero rotation and sub-pixel residual.
            let (full_rectified, _) = rectify_scan(
                &template,
                0,
                &input,
                Options::default(),
                RectifyOptions {
                    bounds: CropBounds::FullPage,
                    ..RectifyOptions::default()
                },
            )
            .unwrap_or_else(|e| panic!("turn {turn:?} full page failed: {e}"));
            let recheck = registration::register(
                &template.pages[0],
                &full_rectified,
                Options::default().registration,
            )
            .unwrap_or_else(|e| panic!("turn {turn:?} recheck failed: {e}"));
            assert!(
                recheck.rotation_deg.abs() < 0.3,
                "turn {turn:?} residual rotation {:.2} deg",
                recheck.rotation_deg
            );
            assert!(
                recheck.max_residual < 1.5,
                "turn {turn:?} recheck residual {:.2} px",
                recheck.max_residual
            );
        }
    }

    #[test]
    fn rectify_rgb_preserves_color_and_fills_white_oob() {
        let mut rgb = RgbImage::new(40, 30);
        for pixel in rgb.pixels_mut() {
            *pixel = image::Rgb([10, 120, 230]);
        }
        let h = Homography::identity();
        let out = rectify_rgb(
            &rgb,
            &h,
            Rect::new(-5.0, -5.0, 45.0, 35.0),
            1.0,
            [255, 255, 255],
        )
        .expect("rgb warp");
        assert_eq!(out.dimensions(), (50, 40));
        // Out-of-bounds corner is paper white.
        assert_eq!(*out.get_pixel(0, 0), image::Rgb([255, 255, 255]));
        // Interior preserves original color.
        assert_eq!(*out.get_pixel(25, 20), image::Rgb([10, 120, 230]));
    }
}
