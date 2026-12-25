//! `omr crop`: template-free automatic four-corner black-mark rectification &
//! cropping.

use crate::common::{collect, finish_progress, mirrored_path, render_progress, save_in_place};
use clap::{Args as ClapArgs, ValueEnum};
use omr::{rectify_auto_image, AutoOrientation, AutoRectifyOptions};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum OrientationArg {
    Landscape,
    Portrait,
    Keep,
}

#[derive(ClapArgs)]
pub struct Args {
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

pub fn run(args: Args) -> Result<usize, Box<dyn std::error::Error>> {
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
