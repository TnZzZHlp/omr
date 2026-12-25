//! Shared helpers for the `omr` CLI subcommands.

use clap::ValueEnum;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum CropModeArg {
    Marks,
    Page,
}

pub fn mirrored_path(root: &Path, base: &Path, scan: &Path) -> PathBuf {
    let fallback = scan
        .file_name()
        .map_or_else(|| Path::new("scan.png"), Path::new);
    let relative = scan.strip_prefix(base).unwrap_or(fallback);
    root.join(relative)
}

pub fn backup_path(target: &Path) -> PathBuf {
    let mut name = target.as_os_str().to_os_string();
    name.push(".bak");
    PathBuf::from(name)
}

/// Saves `image` to a hidden sibling temp file keeping the original extension,
/// then atomically replaces `target` (optionally renaming the original to `.bak`).
pub fn save_in_place(
    image: &image::DynamicImage,
    target: &Path,
    backup: bool,
) -> Result<(), String> {
    let stem = target
        .file_stem()
        .map_or_else(|| "scan".to_owned(), |s| s.to_string_lossy().into_owned());
    let ext = target
        .extension()
        .map_or_else(|| "png".to_owned(), |e| e.to_string_lossy().into_owned());
    let tmp = target.with_file_name(format!(".{stem}.omr-tmp.{ext}"));
    if let Err(e) = image.save(&tmp) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("cannot write {}: {e}", tmp.display()));
    }
    if backup {
        let bak = backup_path(target);
        if let Err(e) = std::fs::rename(target, &bak) {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!(
                "cannot backup {} to {}: {e}",
                target.display(),
                bak.display()
            ));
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

pub fn collect(dir: &Path, only_dir: Option<&str>, inside_match: bool, out: &mut Vec<PathBuf>) {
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

pub fn is_scan(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if name.starts_with('.') || name.ends_with(".annotated.png") {
        return false;
    }
    path.extension().is_some_and(|e| {
        matches!(
            e.to_ascii_lowercase().to_str(),
            Some("jpg" | "jpeg" | "png")
        )
    })
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn render_progress(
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

pub fn finish_progress(lock: &Mutex<()>) {
    if let Ok(_guard) = lock.lock() {
        let mut err = std::io::stderr().lock();
        let _ = writeln!(err);
        let _ = err.flush();
    }
}
