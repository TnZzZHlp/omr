//! Reads a scanned answer sheet and writes an annotated and/or rectified copy
//! of the scan.
//!
//! ```text
//! omr <template.mb|.json> <scan.jpg> [-p page] [-o out.png]
//!     [--rectify out.jpg | --in-place] [--rectify-only]
//!     [--crop-mode marks|page] [--margin px] [--native-scale]
//!     [--crop x0,y0,x1,y1] [--scale n] [--no-cells] [--no-registration] [--json]
//! ```

use omr::{
    annotate, draw, recognize, rectify, CropBounds, Gray, Options, OutputScale, Rect,
    RectifyOptions, Style, Template,
};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
usage: omr <template.mb|.json> <scan.jpg> [options]

options:
  -p, --page <n>            zero based template page index (default 0)
  -o, --out <path>          annotated output image, defaults to <scan>.annotated.png
      --rectify <path>      save rectified & cropped image to <path>
      --in-place            overwrite <scan> in place with the rectified & cropped image
  -b, --backup              replace <scan> in place and rename the original to <scan>.bak
      --rectify-only        skip writing the annotated image (requires --rectify/--in-place/--backup)
      --crop-mode <mode>    marks (default) or page
      --margin <px>         template-space margin for --crop-mode marks (default 40)
      --native-scale        keep the scan's native scale instead of 1:1 template scale
      --crop <rect>         x0,y0,x1,y1 in scan pixels, for a spread of two pages
      --scale <n>           label and line scale (default 2)
      --no-cells            do not outline every candidate cell
      --no-registration     do not draw the fitted page corners
      --json                print the readings as JSON on stdout
  -h, --help                show this message
";

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("omr: {error}");
            ExitCode::FAILURE
        }
    }
}

struct Args {
    template: PathBuf,
    scan: PathBuf,
    page: usize,
    out: Option<PathBuf>,
    rectify: Option<PathBuf>,
    in_place: bool,
    backup: bool,
    rectify_only: bool,
    rectify_options: RectifyOptions,
    crop: Option<Rect>,
    style: Style,
    json: bool,
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let Some(args) = parse_args()? else {
        print!("{USAGE}");
        return Ok(());
    };

    let template = Template::open(&args.template)?;
    let replace = args.in_place || args.backup;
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
            args.rectify_options,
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

    if !args.rectify_only {
        let rgb = draw::to_rgb(scan.width(), scan.height(), scan.pixels());
        let annotated = annotate::annotate(&template, args.page, &recognition, &rgb, args.style);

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

fn default_output(scan: &std::path::Path) -> PathBuf {
    let stem = scan
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "scan".to_owned());
    scan.with_file_name(format!("{stem}.annotated.png"))
}

fn backup_path(target: &std::path::Path) -> PathBuf {
    let mut name = target.as_os_str().to_os_string();
    name.push(".bak");
    PathBuf::from(name)
}

fn save_in_place(
    image: &image::DynamicImage,
    target: &std::path::Path,
    backup: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let stem = target
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "scan".to_owned());
    let ext = target
        .extension()
        .map(|e| e.to_string_lossy().into_owned())
        .unwrap_or_else(|| "png".to_owned());
    let tmp = target.with_file_name(format!(".{stem}.omr-tmp.{ext}"));
    if let Err(e) = image.save(&tmp) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("cannot write {}: {e}", tmp.display()).into());
    }
    if backup {
        let bak = backup_path(target);
        if let Err(e) = std::fs::rename(target, &bak) {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!(
                "cannot backup {} to {}: {e}",
                target.display(),
                bak.display()
            )
            .into());
        }
        if let Err(e) = std::fs::rename(&tmp, target) {
            let _ = std::fs::rename(&bak, target);
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("cannot replace {}: {e}", target.display()).into());
        }
    } else if let Err(e) = std::fs::rename(&tmp, target) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("cannot replace {}: {e}", target.display()).into());
    }
    Ok(())
}

fn parse_args() -> Result<Option<Args>, Box<dyn std::error::Error>> {
    let mut positional: Vec<String> = Vec::new();
    let mut page = 0usize;
    let mut out = None;
    let mut rectify_path = None;
    let mut in_place = false;
    let mut backup = false;
    let mut rectify_only = false;
    let mut crop_mode = "marks".to_owned();
    let mut margin = rectify::DEFAULT_MARGIN;
    let mut native_scale = false;
    let mut crop = None;
    let mut style = Style::default();
    let mut json = false;

    let mut args = std::env::args().skip(1);
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "-h" | "--help" => return Ok(None),
            "-p" | "--page" => {
                page = args
                    .next()
                    .ok_or("--page needs a number")?
                    .parse()
                    .map_err(|_| "--page needs a number")?;
            }
            "-o" | "--out" => out = args.next().map(PathBuf::from),
            "--rectify" => rectify_path = args.next().map(PathBuf::from),
            "--in-place" => in_place = true,
            "-b" | "--backup" => backup = true,
            "--rectify-only" => rectify_only = true,
            "--crop-mode" => {
                crop_mode = args.next().ok_or("--crop-mode needs marks or page")?;
            }
            "--margin" => {
                margin = args
                    .next()
                    .ok_or("--margin needs a number")?
                    .parse()
                    .map_err(|_| "--margin needs a number")?;
            }
            "--native-scale" => native_scale = true,
            "--crop" => {
                let raw = args.next().ok_or("--crop needs x0,y0,x1,y1")?;
                let parts: Vec<f64> = raw
                    .split(',')
                    .filter_map(|p| p.trim().parse().ok())
                    .collect();
                if parts.len() != 4 {
                    return Err("--crop needs x0,y0,x1,y1".into());
                }
                crop = Some(Rect::new(parts[0], parts[1], parts[2], parts[3]));
            }
            "--scale" => {
                style.scale = args
                    .next()
                    .ok_or("--scale needs a number")?
                    .parse()
                    .map_err(|_| "--scale needs a number")?;
            }
            "--no-cells" => style.show_all_cells = false,
            "--no-registration" => style.show_registration = false,
            "--json" => json = true,
            other if other.starts_with('-') => {
                return Err(format!("unknown option {other}").into());
            }
            other => positional.push(other.to_owned()),
        }
    }

    if positional.len() < 2 {
        return Err("expected a template and a scan".into());
    }
    let replace = in_place || backup;
    if replace && rectify_path.is_some() {
        return Err("--in-place/--backup and --rectify cannot be used together".into());
    }
    if replace && out.is_none() {
        rectify_only = true;
    }
    if rectify_only && !replace && rectify_path.is_none() {
        return Err("--rectify-only requires --rectify <path>, --in-place, or --backup".into());
    }
    let bounds = match crop_mode.as_str() {
        "marks" => CropBounds::Marks { margin },
        "page" => CropBounds::FullPage,
        other => return Err(format!("unknown --crop-mode {other} (expected marks or page)").into()),
    };
    let rectify_options = RectifyOptions {
        bounds,
        scale: if native_scale {
            OutputScale::ScanNative
        } else {
            OutputScale::Template
        },
        background: 255,
    };

    Ok(Some(Args {
        template: PathBuf::from(&positional[0]),
        scan: PathBuf::from(&positional[1]),
        page,
        out,
        rectify: rectify_path,
        in_place,
        backup,
        rectify_only,
        rectify_options,
        crop,
        style,
        json,
    }))
}
