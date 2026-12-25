//! `omr batch`: recognises (and optionally rectifies & crops) every scan in a
//! directory against one template, in parallel.

use crate::common::{
    collect, finish_progress, mirrored_path, render_progress, save_in_place, CropModeArg,
};
use clap::Args as ClapArgs;
use omr::{
    annotate, draw, recognize, rectify, AlignmentMode, CropBounds, Gray, Options, OutputScale,
    Recognition, RectifyOptions, Style, Template,
};
use rayon::prelude::*;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
enum PageSpec {
    Index(usize),
    Auto,
}

impl FromStr for PageSpec {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        s.parse::<usize>()
            .map(Self::Index)
            .map_err(|_| format!("invalid page `{s}` (expected a zero-based index or `auto`)"))
    }
}

#[derive(ClapArgs)]
pub struct Args {
    /// Template file (.mb or .json).
    template: PathBuf,
    /// Directory scanned recursively for .jpg/.jpeg/.png images.
    directory: PathBuf,
    /// Zero-based template page index, or `auto` to match against all pages.
    #[arg(short, long, default_value = "0")]
    page: PageSpec,
    /// Output directory for annotated images (mirrors the input layout).
    #[arg(short, long)]
    out: Option<PathBuf>,
    /// Output directory for rectified & cropped images (mirrors the input layout).
    #[arg(long, conflicts_with_all = ["in_place", "backup"])]
    rectify_out: Option<PathBuf>,
    /// Overwrite each source image in place with its rectified & cropped version.
    #[arg(long, conflicts_with = "rectify_out")]
    in_place: bool,
    /// Replace each source image in place and rename the original to `<file>.bak`.
    #[arg(short, long, conflicts_with = "rectify_out")]
    backup: bool,
    /// Only process images inside subdirectories with this name (e.g. `error`), matched case-insensitively.
    #[arg(long)]
    only_dir: Option<String>,
    /// Crop mode for rectified images: `marks` (default) or `page`.
    #[arg(long, value_enum, default_value_t = CropModeArg::Marks)]
    crop_mode: CropModeArg,
    /// Margin in template pixels around marks/blocks when `--crop-mode marks`.
    #[arg(long, default_value_t = rectify::DEFAULT_MARGIN)]
    margin: f64,
    /// Preserve the scan's native scale instead of 1:1 template scale.
    #[arg(long)]
    native_scale: bool,
    /// Worker threads (default: all cores).
    #[arg(short, long)]
    jobs: Option<usize>,
    /// Label and line scale.
    #[arg(long, default_value_t = 2)]
    scale: u32,
    /// Do not outline every candidate cell.
    #[arg(long)]
    no_cells: bool,
    /// Do not draw the fitted page corners.
    #[arg(long)]
    no_registration: bool,
    /// Print one JSON object per scan on stdout.
    #[arg(long)]
    json: bool,
    /// Stop scheduling new scans after the first failure.
    #[arg(long)]
    fail_fast: bool,
}

/// What one scan produced: a reading, or the reason it has none.
struct Outcome {
    scan: PathBuf,
    image: Option<PathBuf>,
    rectified: Option<PathBuf>,
    reading: Option<Recognition>,
    reason: Option<String>,
}

impl Outcome {
    const fn ok(&self) -> bool {
        self.reason.is_none()
    }
}

pub fn run(args: Args) -> Result<usize, Box<dyn std::error::Error>> {
    if !args.template.is_file() {
        return Err(format!("template not found: {}", args.template.display()).into());
    }
    if !args.directory.is_dir() {
        return Err(format!("not a directory: {}", args.directory.display()).into());
    }
    if let Some(jobs) = args.jobs {
        rayon::ThreadPoolBuilder::new()
            .num_threads(jobs)
            .build_global()
            .map_err(|e| e.to_string())?;
    }

    let template = Template::open(&args.template)?;
    let mut scans = Vec::new();
    collect(&args.directory, args.only_dir.as_deref(), false, &mut scans);
    scans.sort();
    if scans.is_empty() {
        return Err(format!("no images under {}", args.directory.display()).into());
    }

    let style = Style {
        scale: args.scale,
        show_all_cells: !args.no_cells,
        show_registration: !args.no_registration,
    };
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
    let stop = AtomicUsize::new(0);
    let total = scans.len();
    let done = AtomicUsize::new(0);
    let fail_count = AtomicUsize::new(0);
    let started = Instant::now();
    let progress_lock = Mutex::new(());
    render_progress(0, total, 0, started, &progress_lock);

    let outcomes: Vec<Outcome> = scans
        .par_iter()
        .map(|scan| {
            if stop.load(Ordering::Relaxed) == 1 {
                return Outcome {
                    scan: scan.clone(),
                    image: None,
                    rectified: None,
                    reading: None,
                    reason: None,
                };
            }
            let outcome = process(&args, &template, &style, rectify_options, scan);
            let cur_done = done.fetch_add(1, Ordering::Relaxed) + 1;
            let cur_fail = if outcome.ok() {
                fail_count.load(Ordering::Relaxed)
            } else {
                if args.fail_fast {
                    stop.store(1, Ordering::Relaxed);
                }
                fail_count.fetch_add(1, Ordering::Relaxed) + 1
            };
            render_progress(cur_done, total, cur_fail, started, &progress_lock);
            outcome
        })
        .collect();
    finish_progress(&progress_lock);

    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    for outcome in &outcomes {
        if args.json {
            writeln!(out, "{}", json_line(outcome))?;
        } else {
            writeln!(out, "{}", describe(outcome))?;
        }
    }

    let failed = outcomes.iter().filter(|o| !o.ok()).count();
    eprintln!(
        "{} scans: {} read, {} failed ({:.2}s)",
        scans.len(),
        scans.len() - failed,
        failed,
        started.elapsed().as_secs_f64()
    );
    Ok(failed)
}

fn process(
    args: &Args,
    template: &Template,
    style: &Style,
    rectify_options: RectifyOptions,
    scan: &Path,
) -> Outcome {
    let replace = args.in_place || args.backup;
    let want_rectify = args.rectify_out.is_some() || replace;
    let (image, source_dynamic) = if want_rectify {
        match image::open(scan) {
            Ok(dyn_img) => {
                let gray = Gray::from_dynamic(dyn_img.clone());
                (gray, Some(dyn_img))
            }
            Err(e) => {
                return Outcome {
                    scan: scan.to_path_buf(),
                    image: None,
                    rectified: None,
                    reading: None,
                    reason: Some(e.to_string()),
                };
            }
        }
    } else {
        match Gray::open(scan) {
            Ok(gray) => (gray, None),
            Err(e) => {
                return Outcome {
                    scan: scan.to_path_buf(),
                    image: None,
                    rectified: None,
                    reading: None,
                    reason: Some(e.to_string()),
                };
            }
        }
    };

    let recognition_result = match args.page {
        PageSpec::Index(index) => {
            recognize::register_scan(template, index, &image, None, Options::default())
        }
        PageSpec::Auto => recognize_best_page(template, &image),
    };

    match recognition_result {
        Ok(recognition) => {
            let page_index = recognition.page;
            let rectified_path = if let Some(dyn_img) = &source_dynamic {
                let Some(page) = template.page(page_index) else {
                    return Outcome {
                        scan: scan.to_path_buf(),
                        image: None,
                        rectified: None,
                        reading: None,
                        reason: Some(format!("template has no page {page_index}")),
                    };
                };
                let target_path = args.rectify_out.as_ref().map_or_else(
                    || scan.to_path_buf(),
                    |root| rectified_output_path(root, &args.directory, scan),
                );
                match rectify::rectify_image_with_transform(
                    dyn_img,
                    page,
                    &recognition.transform,
                    recognition.registration.scale_x,
                    recognition.registration.scale_y,
                    rectify_options,
                )
                .map_err(|e| e.to_string())
                .and_then(|warped| {
                    if replace {
                        save_in_place(&warped, &target_path, args.backup)
                    } else {
                        warped
                            .save(&target_path)
                            .map_err(|e| format!("cannot write {}: {e}", target_path.display()))
                    }
                }) {
                    Ok(()) => Some(target_path),
                    Err(reason) => {
                        return Outcome {
                            scan: scan.to_path_buf(),
                            image: None,
                            rectified: None,
                            reading: None,
                            reason: Some(reason),
                        };
                    }
                }
            } else {
                None
            };

            let image_path = if let Some(root) = &args.out {
                let path = output_path(root, &args.directory, scan);
                let rgb = draw::to_rgb(image.width(), image.height(), image.pixels());
                let annotated =
                    annotate::annotate(template, page_index, &recognition, &rgb, *style);
                match annotated.save(&path) {
                    Ok(()) => Some(path),
                    Err(e) => {
                        return Outcome {
                            scan: scan.to_path_buf(),
                            image: None,
                            rectified: rectified_path,
                            reading: None,
                            reason: Some(format!("cannot write {}: {e}", path.display())),
                        };
                    }
                }
            } else {
                None
            };
            Outcome {
                scan: scan.to_path_buf(),
                image: image_path,
                rectified: rectified_path,
                reading: Some(recognition),
                reason: None,
            }
        }
        Err(e) => Outcome {
            scan: scan.to_path_buf(),
            image: None,
            rectified: None,
            reading: None,
            reason: Some(e.to_string()),
        },
    }
}

/// Tries every page in `template` and picks the strongest registration,
/// preferring corner-registered matches with higher mark coverage and lower
/// residual.
#[allow(clippy::cast_precision_loss)]
fn recognize_best_page(template: &Template, image: &Gray) -> omr::Result<Recognition> {
    let mut best: Option<(u8, f64, usize, f64, Recognition)> = None;
    let mut last_err = None;
    for page in &template.pages {
        match recognize::register_scan(template, page.index, image, None, Options::default()) {
            Ok(rec) => {
                let mode_rank = u8::from(rec.registration.mode == AlignmentMode::CornerRegistered);
                let matched = rec.registration.corners.len();
                let total_marks = page.marks.len().max(1);
                let coverage = matched as f64 / total_marks as f64;
                let neg_res = -rec.registration.max_residual;
                let better = best.as_ref().map_or(true, |b| {
                    (mode_rank, coverage, matched, neg_res)
                        .partial_cmp(&(b.0, b.1, b.2, b.3))
                        == Some(std::cmp::Ordering::Greater)
                });
                if better {
                    best = Some((mode_rank, coverage, matched, neg_res, rec));
                }
            }
            Err(e) => last_err = Some(e),
        }
    }
    best.map(|(_, _, _, _, rec)| rec).ok_or_else(|| {
        last_err.unwrap_or_else(|| omr::Error::Registration("template has no pages".into()))
    })
}

/// `<out>/<relative path>.annotated.png`, mirroring the layout under the input
/// directory so nested corpora cannot collide.
fn output_path(root: &Path, base: &Path, scan: &Path) -> PathBuf {
    let stem = scan
        .file_stem()
        .map_or_else(|| "scan".to_owned(), |s| s.to_string_lossy().into_owned());
    let relative = scan.strip_prefix(base).unwrap_or_else(|_| Path::new(&stem));
    let target = root.join(relative);
    if let Some(parent) = target.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    target.with_file_name(format!("{stem}.annotated.png"))
}

/// `<rectify_out>/<relative path>`, preserving the original filename and format.
fn rectified_output_path(root: &Path, base: &Path, scan: &Path) -> PathBuf {
    let target = mirrored_path(root, base, scan);
    if let Some(parent) = target.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    target
}

fn describe(outcome: &Outcome) -> String {
    let path = outcome.scan.display();
    match (&outcome.reading, &outcome.reason) {
        (Some(reading), _) => {
            let answers: String = reading
                .selections
                .iter()
                .map(|s| s.selected.clone().unwrap_or_else(|| "?".to_owned()))
                .collect();
            let barcode = reading
                .barcode
                .as_ref()
                .map_or("-", |b| b.text.as_str());
            let output = outcome
                .rectified
                .as_ref()
                .or(outcome.image.as_ref())
                .map_or_else(|| "-".to_owned(), |p| p.display().to_string());
            format!(
                "{path}: {} {answers} barcode {barcode} review {} -> {output}",
                reading.registration.mode.as_str(),
                reading.review_count
            )
        }
        (None, Some(reason)) => format!("{path}: {reason}"),
        (None, None) => format!("{path}: skipped"),
    }
}

fn json_line(outcome: &Outcome) -> String {
    let scan = outcome.scan.display().to_string();
    match (&outcome.reading, &outcome.reason) {
        (Some(reading), _) => outcome.rectified.as_ref().map_or_else(
            || serde_json::json!({"scan": scan, "result": reading}).to_string(),
            |rectified| {
                serde_json::json!({
                    "scan": scan,
                    "rectified": rectified.display().to_string(),
                    "result": reading
                })
                .to_string()
            },
        ),
        (None, Some(reason)) => serde_json::json!({"scan": scan, "error": reason}).to_string(),
        (None, None) => serde_json::json!({"scan": scan, "error": "skipped"}).to_string(),
    }
}
