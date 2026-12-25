//! `omr scan`: reads a single scanned answer sheet and writes an annotated
//! and/or rectified copy of the scan.

use crate::common::{save_in_place, CropModeArg};
use clap::Args as ClapArgs;
use omr::{
    annotate, draw, recognize, rectify, CropBounds, Gray, Options, OutputScale, Rect,
    RectifyOptions, Style, Template,
};
use std::path::{Path, PathBuf};

#[derive(ClapArgs)]
pub struct Args {
    /// Template file (.mb or .json).
    template: PathBuf,
    /// Input scan image (.jpg/.jpeg/.png).
    scan: PathBuf,
    /// Zero-based template page index.
    #[arg(short, long, default_value_t = 0)]
    page: usize,
    /// Annotated output image (defaults to `<scan>.annotated.png`).
    #[arg(short, long)]
    out: Option<PathBuf>,
    /// Save rectified & cropped image to `<path>`.
    #[arg(long, conflicts_with_all = ["in_place", "backup"])]
    rectify: Option<PathBuf>,
    /// Overwrite `<scan>` in place with the rectified & cropped image.
    #[arg(long, conflicts_with = "rectify")]
    in_place: bool,
    /// Replace `<scan>` in place and rename the original to `<scan>.bak`.
    #[arg(short, long, conflicts_with = "rectify")]
    backup: bool,
    /// Skip writing the annotated image (requires --rectify/--in-place/--backup).
    #[arg(long)]
    rectify_only: bool,
    /// Crop mode for rectified images: `marks` (default) or `page`.
    #[arg(long, value_enum, default_value_t = CropModeArg::Marks)]
    crop_mode: CropModeArg,
    /// Template-space margin in pixels for `--crop-mode marks`.
    #[arg(long, default_value_t = rectify::DEFAULT_MARGIN)]
    margin: f64,
    /// Keep the scan's native scale instead of 1:1 template scale.
    #[arg(long)]
    native_scale: bool,
    /// Pre-crop region `x0,y0,x1,y1` in scan pixels, for a spread of two pages.
    #[arg(long, value_parser = parse_crop_rect)]
    crop: Option<Rect>,
    /// Label and line scale.
    #[arg(long, default_value_t = 2)]
    scale: u32,
    /// Do not outline every candidate cell.
    #[arg(long)]
    no_cells: bool,
    /// Do not draw the fitted page corners.
    #[arg(long)]
    no_registration: bool,
    /// Print the readings as JSON on stdout.
    #[arg(long)]
    json: bool,
}

fn parse_crop_rect(raw: &str) -> Result<Rect, String> {
    let parts: Vec<f64> = raw
        .split(',')
        .filter_map(|p| p.trim().parse().ok())
        .collect();
    if parts.len() != 4 {
        return Err("--crop needs x0,y0,x1,y1".to_owned());
    }
    Ok(Rect::new(parts[0], parts[1], parts[2], parts[3]))
}

#[allow(clippy::cast_possible_truncation)]
pub fn run(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    let replace = args.in_place || args.backup;
    let rectify_only = if replace && args.out.is_none() {
        true
    } else {
        args.rectify_only
    };
    if rectify_only && !replace && args.rectify.is_none() {
        return Err("--rectify-only requires --rectify <path>, --in-place, or --backup".into());
    }

    let rectify_options = RectifyOptions {
        bounds: match args.crop_mode {
            CropModeArg::Marks => CropBounds::Marks {
                margin: args.margin,
            },
            CropModeArg::Page => CropBounds::FullPage,
        },
        scale: if args.native_scale {
            OutputScale::ScanNative
        } else {
            OutputScale::Template
        },
        background: 255,
    };
    let style = Style {
        scale: args.scale,
        show_all_cells: !args.no_cells,
        show_registration: !args.no_registration,
    };

    let template = Template::open(&args.template)?;
    let want_rectify = args.rectify.is_some() || replace;
    let (scan, source_image) = if want_rectify {
        let img = image::open(&args.scan)?;
        let gray = Gray::from_dynamic(img.clone());
        (gray, Some(img))
    } else {
        (Gray::open(&args.scan)?, None)
    };
    let recognition =
        recognize::register_scan(&template, args.page, &scan, args.crop, Options::default())?;

    if let Some(img) = &source_image {
        let page = template
            .page(args.page)
            .ok_or_else(|| format!("template has no page {}", args.page))?;
        let work_img = match args.crop {
            Some(rect) => {
                let (x0, y0, x1, y1) = rect.pixel_bounds();
                let w = x1.saturating_sub(x0).saturating_add(1) as u32;
                let h = y1.saturating_sub(y0).saturating_add(1) as u32;
                img.crop_imm(x0 as u32, y0 as u32, w, h)
            }
            None => img.clone(),
        };
        let rectified = rectify::rectify_image_with_transform(
            &work_img,
            page,
            &recognition.transform,
            recognition.registration.scale_x,
            recognition.registration.scale_y,
            rectify_options,
        )?;
        let rectify_path = args.rectify.as_deref().unwrap_or(args.scan.as_path());
        if replace {
            save_in_place(&rectified, rectify_path, args.backup)?;
        } else {
            if let Some(parent) = rectify_path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            rectified
                .save(rectify_path)
                .map_err(|e| format!("cannot write {}: {e}", rectify_path.display()))?;
        }
        eprintln!(
            "wrote rectified {} ({}x{})",
            rectify_path.display(),
            rectified.width(),
            rectified.height()
        );
    }

    if !rectify_only {
        let rgb = draw::to_rgb(scan.width(), scan.height(), scan.pixels());
        let annotated = annotate::annotate(&template, args.page, &recognition, &rgb, style);

        let out = args
            .out
            .unwrap_or_else(|| default_output(args.scan.as_path()));
        annotated
            .save(&out)
            .map_err(|e| format!("cannot write {}: {e}", out.display()))?;
        eprintln!("wrote {}", out.display());
    }

    eprintln!(
        "registered {:.2} px residual at {:.2} deg, {} of {} questions need review",
        recognition.registration.max_residual,
        recognition.registration.rotation_deg,
        recognition.review_count,
        recognition.selections.len()
    );
    for selection in &recognition.selections {
        eprintln!(
            "  Q{:>2} {} {:.2}{}",
            selection.question.unwrap_or(0),
            selection.selected.clone().unwrap_or_else(|| "-".to_owned()),
            selection.confidence,
            selection
                .reason
                .map(|r| format!(" ({r:?})"))
                .unwrap_or_default()
        );
    }
    if let Some(number) = &recognition.page_number {
        eprintln!(
            "  page number {}",
            number.selected.clone().unwrap_or_else(|| "?".to_owned())
        );
    }
    if let Some(absent) = &recognition.absent {
        eprintln!(
            "  absent mark {}",
            if absent.marked { "set" } else { "clear" }
        );
    }
    if let Some(barcode) = &recognition.barcode {
        eprintln!(
            "  barcode {} (check {})",
            barcode.text,
            if barcode.check_ok { "ok" } else { "failed" }
        );
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&recognition)?);
    }
    Ok(())
}

fn default_output(scan: &Path) -> PathBuf {
    let stem = scan
        .file_stem()
        .map_or_else(|| "scan".to_owned(), |s| s.to_string_lossy().into_owned());
    scan.with_file_name(format!("{stem}.annotated.png"))
}
