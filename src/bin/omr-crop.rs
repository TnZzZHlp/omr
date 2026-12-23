//! Template-free automatic four-corner black-mark rectification & cropping.
//!
//! Works on either a single image file or an entire directory recursively in
//! parallel, with no `.mb` or `.json` template required.
//!
//! ```text
//! omr-crop <file-or-directory> [--out <path> | --in-place | --backup]
//!     [--only-dir error] [--margin 45] [--orientation landscape|portrait|keep] [--jobs n]
//! ```

use clap::{Parser, ValueEnum};
use omr::{rectify_auto_image, AutoOrientation, AutoRectifyOptions};
use rayon::prelude::*;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum OrientationArg {
    Landscape,
    Portrait,
    Keep,
}

/// Automatically detect four corner black marks, deskew/rotate upright, and
/// crop excess margins without a template.
#[derive(Parser)]
#[command(name = "omr-crop", version, about)]
struct Args {
    /// Input image file or directory (scanned recursively for .jpg/.jpeg/.png).
    input: PathBuf,
    /// Output file (for single input) or output directory (for directory input).
    #[arg(short, long, conflicts_with_all = ["in_place", "backup"])]
    out: Option<PathBuf>,
    /// Overwrite source image(s) in place safely via a sibling temp file.
    #[arg(long, conflicts_with = "out")]
    in_place: bool,
    /// Replace source image(s) in place while renaming each original to `<file>.bak`.
    #[arg(short, long, conflicts_with = "out")]
    backup: bool,
    /// Only process images inside subdirectories with this name (e.g. `error`), matched case-insensitively.
    #[arg(long)]
    only_dir: Option<String>,
    /// Margin in pixels kept outside the four corner mark centres.
    #[arg(long, default_value_t = 45.0)]
    margin: f64,
    /// Target sheet orientation: `landscape` (default), `portrait`, or `keep`.
    #[arg(long, value_enum, default_value_t = OrientationArg::Landscape)]
    orientation: OrientationArg,
    /// Worker threads (default: all cores).
    #[arg(short, long)]
    jobs: Option<usize>,
}

fn main() -> ExitCode {
    let args = Args::parse();
    match run(args) {
        Ok(0) => ExitCode::SUCCESS,
        Ok(_) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("omr-crop: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: Args) -> Result<usize, Box<dyn std::error::Error>> {
    let replace = args.in_place || args.backup;
    if !replace && args.out.is_none() {
        return Err("specify --out <path>, --in-place, or --backup".into());
    }
    if let Some(jobs) = args.jobs {
        rayon::ThreadPoolBuilder::new()
            .num_threads(jobs)
            .build_global()
            .map_err(|e| e.to_string())?;
    }

    let options = AutoRectifyOptions {
        margin: args.margin,
        orientation: match args.orientation {
            OrientationArg::Landscape => AutoOrientation::Landscape,
            OrientationArg::Portrait => AutoOrientation::Portrait,
            OrientationArg::Keep => AutoOrientation::Keep,
        },
        background: 255,
    };

    if args.input.is_file() {
        let target = if replace {
            args.input.clone()
        } else {
            args.out.clone().expect("checked above")
        };
        match process_one(&args.input, &target, replace, args.backup, options) {
            Ok((w, h)) => {
                println!("{} -> {} ({w}x{h})", args.input.display(), target.display());
                Ok(0)
            }
            Err(e) => {
                eprintln!("{}: {e}", args.input.display());
                Ok(1)
            }
        }
    } else if args.input.is_dir() {
        let mut scans = Vec::new();
        collect(&args.input, args.only_dir.as_deref(), false, &mut scans);
        scans.sort();
        if scans.is_empty() {
            return Err(format!("no images under {}", args.input.display()).into());
        }

        let total = scans.len();
        let done = AtomicUsize::new(0);
        let fail_count = AtomicUsize::new(0);
        let started = Instant::now();
        let progress_lock = Mutex::new(());
        render_progress(0, total, 0, started, &progress_lock);

        type CropOutcome = (PathBuf, Result<(PathBuf, u32, u32), String>);
        let results: Vec<CropOutcome> = scans
            .par_iter()
            .map(|scan| {
                let target = if replace {
                    scan.clone()
                } else {
                    let root = args.out.as_deref().expect("checked above");
                    mirrored_path(root, &args.input, scan)
                };
                let res = process_one(scan, &target, replace, args.backup, options)
                    .map(|(w, h)| (target, w, h));
                let cur_done = done.fetch_add(1, Ordering::Relaxed) + 1;
                let cur_fail = if res.is_err() {
                    fail_count.fetch_add(1, Ordering::Relaxed) + 1
                } else {
                    fail_count.load(Ordering::Relaxed)
                };
                render_progress(cur_done, total, cur_fail, started, &progress_lock);
                (scan.clone(), res)
            })
            .collect();
        finish_progress(&progress_lock);

        let mut failed = 0usize;
        for (scan, res) in &results {
            match res {
                Ok((target, w, h)) => {
                    println!("{} -> {} ({w}x{h})", scan.display(), target.display());
                }
                Err(e) => {
                    failed += 1;
                    println!("{}: {e}", scan.display());
                }
            }
        }
        eprintln!(
            "{} images: {} cropped, {} failed ({:.2}s)",
            results.len(),
            results.len() - failed,
            failed,
            started.elapsed().as_secs_f64()
        );
        Ok(failed)
    } else {
        Err(format!("input not found: {}", args.input.display()).into())
    }
}

fn process_one(
    src: &Path,
    target: &Path,
    in_place: bool,
    backup: bool,
    options: AutoRectifyOptions,
) -> Result<(u32, u32), String> {
    let img = image::open(src).map_err(|e| format!("cannot open: {e}"))?;
    let (warped, _) = rectify_auto_image(&img, options).map_err(|e| e.to_string())?;
    let dims = (warped.width(), warped.height());
    if in_place {
        save_in_place(&warped, target, backup)?;
    } else {
        if let Some(parent) = target.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
            }
        }
        warped
            .save(target)
            .map_err(|e| format!("cannot write {}: {e}", target.display()))?;
    }
    Ok(dims)
}

fn mirrored_path(root: &Path, base: &Path, scan: &Path) -> PathBuf {
    let fallback = scan
        .file_name()
        .map(Path::new)
        .unwrap_or_else(|| Path::new("scan.png"));
    let relative = scan.strip_prefix(base).unwrap_or(fallback);
    root.join(relative)
}

fn backup_path(target: &Path) -> PathBuf {
    let mut name = target.as_os_str().to_os_string();
    name.push(".bak");
    PathBuf::from(name)
}

fn save_in_place(image: &image::DynamicImage, target: &Path, backup: bool) -> Result<(), String> {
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
        return Err(format!("cannot write {}: {e}", tmp.display()));
    }
    if backup {
        let bak = backup_path(target);
        if let Err(e) = std::fs::rename(target, &bak) {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("cannot backup {} to {}: {e}", target.display(), bak.display()));
        }
        if let Err(e) = std::fs::rename(&tmp, target) {
            let _ = std::fs::rename(&bak, target);
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("cannot replace {}: {e}", target.display()));
        }
    } else if let Err(e) = std::fs::rename(&tmp, target) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("cannot replace {}: {e}", target.display()));
    }
    Ok(())
}

fn collect(dir: &Path, only_dir: Option<&str>, inside_match: bool, out: &mut Vec<PathBuf>) {
    let matched = inside_match
        || only_dir.map_or(true, |target| {
            dir.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case(target))
        });
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect(&path, only_dir, matched, out);
        } else if matched && is_scan(&path) {
            out.push(path);
        }
    }
}

fn is_scan(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if name.starts_with('.') || name.ends_with(".annotated.png") {
        return false;
    }
    path.extension().is_some_and(|e| {
        matches!(
            e.to_ascii_lowercase().to_str(),
            Some("jpg") | Some("jpeg") | Some("png")
        )
    })
}

fn render_progress(
    done: usize,
    total: usize,
    failed: usize,
    started: Instant,
    lock: &Mutex<()>,
) {
    const WIDTH: usize = 24;
    let filled = (done * WIDTH).checked_div(total).unwrap_or(WIDTH);
    let pct = (done * 100).checked_div(total).unwrap_or(100);
    let elapsed = started.elapsed().as_secs_f64();
    let rate = if elapsed > 0.05 && done > 0 {
        done as f64 / elapsed
    } else {
        0.0
    };
    let eta = if rate > 0.0 && done < total {
        ((total - done) as f64 / rate).ceil() as u64
    } else {
        0
    };
    let ok = done.saturating_sub(failed);
    if let Ok(_guard) = lock.lock() {
        let mut err = std::io::stderr().lock();
        let _ = write!(
            err,
            "\r[{}{}] {done}/{total} ({pct:>3}%) ok {ok} fail {failed} | {rate:.1} img/s | ETA {eta}s   ",
            "#".repeat(filled),
            "-".repeat(WIDTH - filled),
        );
        let _ = err.flush();
    }
}

fn finish_progress(lock: &Mutex<()>) {
    if let Ok(_guard) = lock.lock() {
        let mut err = std::io::stderr().lock();
        let _ = writeln!(err);
        let _ = err.flush();
    }
}
