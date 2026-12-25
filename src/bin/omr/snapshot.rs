//! `omr snapshot`: regenerates the stored snapshots and annotated scans under
//! `tests/cases/*/expected/`.

use clap::Args as ClapArgs;
use omr::{Gray, Options, Recognition, Template};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(ClapArgs)]
pub struct Args {
    /// Corpus root directory containing test case suites.
    #[arg(default_value = "tests/cases")]
    root: PathBuf,
    /// Write JSON snapshots only, without regenerating PNG previews.
    #[arg(long)]
    no_draw: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
struct Snapshot {
    page: usize,
    template_id: String,
    registration: RegistrationSnapshot,
    #[serde(skip_serializing_if = "Option::is_none")]
    page_number: Option<Choice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    candidate_number: Option<Candidate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    barcode: Option<Barcode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    absent: Option<bool>,
    selections: Vec<Choice>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    multiple: Vec<MultipleChoice>,
    review_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    registration_failed: Option<String>,
    overlay: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
struct RegistrationSnapshot {
    mode: String,
    max_residual: f64,
    rotation_deg: f64,
    scale_x: f64,
    scale_y: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
struct Choice {
    #[serde(skip_serializing_if = "Option::is_none")]
    question: Option<u32>,
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    selected: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    also_marked: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
    needs_review: bool,
    confidence: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
struct MultipleChoice {
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    question: Option<u32>,
    selected: Vec<String>,
    needs_review: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
struct Candidate {
    value: String,
    digits: Vec<String>,
    needs_review: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
struct Barcode {
    text: String,
    check_ok: bool,
}

fn bucket(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

fn build_snapshot(recognition: &Recognition, overlay: String) -> Snapshot {
    let registration = &recognition.registration;
    Snapshot {
        page: recognition.page,
        template_id: recognition.template_id.clone(),
        registration: RegistrationSnapshot {
            mode: format!("{:?}", registration.mode),
            max_residual: (registration.max_residual * 10.0).round() / 10.0,
            rotation_deg: (registration.rotation_deg * 100.0).round() / 100.0,
            scale_x: (registration.scale_x * 1000.0).round() / 1000.0,
            scale_y: (registration.scale_y * 1000.0).round() / 1000.0,
        },
        page_number: recognition.page_number.as_ref().map(|number| Choice {
            question: None,
            name: "PNO".to_owned(),
            selected: number.selected.clone(),
            also_marked: Vec::new(),
            reason: number.reason.map(|r| format!("{r:?}")),
            needs_review: number.needs_review,
            confidence: bucket(number.confidence),
        }),
        candidate_number: recognition
            .candidate_number
            .as_ref()
            .map(|candidate| Candidate {
                value: candidate.value.clone(),
                digits: candidate
                    .columns
                    .iter()
                    .map(|column| column.selected.clone().unwrap_or_else(|| ".".to_owned()))
                    .collect(),
                needs_review: candidate.needs_review,
            }),
        barcode: recognition.barcode.as_ref().map(|barcode| Barcode {
            text: barcode.text.clone(),
            check_ok: barcode.check_ok,
        }),
        absent: recognition.absent.as_ref().map(|absent| absent.marked),
        selections: recognition
            .selections
            .iter()
            .map(|selection| Choice {
                question: selection.question,
                name: selection.name.clone(),
                selected: selection.selected.clone(),
                also_marked: selection.also_marked.clone(),
                reason: selection.reason.map(|r| format!("{r:?}")),
                needs_review: selection.needs_review,
                confidence: bucket(selection.confidence),
            })
            .collect(),
        multiple: recognition
            .multiple
            .iter()
            .map(|reading| MultipleChoice {
                name: reading.name.clone(),
                question: reading.question,
                selected: reading.selected.clone(),
                needs_review: reading.needs_review,
            })
            .collect(),
        review_count: recognition.review_count,
        registration_failed: None,
        overlay,
    }
}

const fn failed_snapshot(page: usize, reason: String) -> Snapshot {
    Snapshot {
        page,
        template_id: String::new(),
        registration: RegistrationSnapshot {
            mode: String::new(),
            max_residual: -1.0,
            rotation_deg: 0.0,
            scale_x: 0.0,
            scale_y: 0.0,
        },
        page_number: None,
        candidate_number: None,
        barcode: None,
        absent: None,
        selections: Vec::new(),
        multiple: Vec::new(),
        review_count: 0,
        registration_failed: Some(reason),
        overlay: String::new(),
    }
}

fn make_failed_snapshot(page: usize, reason: String) -> Snapshot {
    let mut s = failed_snapshot(page, reason);
    s.registration.mode = "failed".to_owned();
    s.overlay = "none".to_owned();
    s
}

fn write_snapshot(path: &Path, data: &Snapshot) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut text = serde_json::to_string_pretty(data)?;
    text.push('\n');
    std::fs::write(path, text)?;
    Ok(())
}

pub fn run(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    let draw = !args.no_draw;
    let root = args.root;

    let mut suites: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(&root)?.filter_map(Result::ok) {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        if find_template(&path)?.is_some() {
            suites.push(path);
            continue;
        }
        for inner in std::fs::read_dir(&path)?.filter_map(Result::ok) {
            let inner = inner.path();
            if inner.is_dir() && find_template(&inner)?.is_some() {
                suites.push(inner);
            }
        }
    }
    suites.sort();

    let mut written = 0;
    for suite_root in suites {
        let Some(template_path) = find_template(&suite_root)? else {
            continue;
        };
        let template = Template::open(&template_path)?;
        let mut scans = Vec::new();
        collect_scans(&suite_root, &mut scans)?;
        scans.sort();

        for scan_path in scans {
            let Some(page) = page_of(&scan_path) else {
                eprintln!(
                    "skip {}: the file name does not name a page",
                    scan_path.display()
                );
                continue;
            };
            let scan = Gray::open(&scan_path)?;
            let recognition =
                match omr::register_scan(&template, page, &scan, None, Options::default()) {
                    Ok(recognition) => recognition,
                    Err(error) => {
                        let data = make_failed_snapshot(page, format!("{error}"));
                        write_snapshot(&expected_path(&scan_path), &data)?;
                        println!("{} -> failed: {error}", scan_path.display());
                        written += 1;
                        continue;
                    }
                };
            let rgb = omr::draw::to_rgb(scan.width(), scan.height(), scan.pixels());
            let annotated =
                omr::annotate::annotate(&template, page, &recognition, &rgb, omr::Style::default());
            let overlay = omr::annotate::overlay_digest(&annotated, &scan);
            let data = build_snapshot(&recognition, overlay);
            let out = expected_path(&scan_path);
            write_snapshot(&out, &data)?;

            if draw {
                let image_path = out.with_extension("png");
                omr::annotate::save_annotated(&annotated, &image_path)?;
                println!(
                    "{} -> {} + {}",
                    scan_path.display(),
                    out.display(),
                    image_path.display()
                );
            } else {
                println!("{} -> {}", scan_path.display(), out.display());
            }
            written += 1;
        }
    }

    eprintln!("wrote {written} snapshots");
    Ok(())
}

fn find_template(dir: &Path) -> Result<Option<PathBuf>, Box<dyn std::error::Error>> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir)?.filter_map(Result::ok) {
        let path = entry.path();
        if path
            .extension()
            .is_some_and(|e| e == "mb" || e == "json")
        {
            found.push(path);
        }
    }
    found.sort();
    Ok(found.into_iter().next())
}

fn is_corpus_scan(path: &Path) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    !name.contains(".annotated.")
        && path.extension().is_some_and(|e| {
            e.eq_ignore_ascii_case("jpg")
                || e.eq_ignore_ascii_case("jpeg")
                || e.eq_ignore_ascii_case("png")
        })
}

fn collect_scans(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), Box<dyn std::error::Error>> {
    for entry in std::fs::read_dir(dir)?.filter_map(Result::ok) {
        let path = entry.path();
        if path.is_dir() {
            if path.file_name().is_some_and(|n| n == "expected") {
                continue;
            }
            collect_scans(&path, out)?;
        } else if is_corpus_scan(&path) {
            out.push(path);
        }
    }
    Ok(())
}

fn page_of(path: &Path) -> Option<usize> {
    let stem = path.file_stem()?.to_string_lossy();
    stem.parse::<usize>().ok().map(|n| n.saturating_sub(1))
}

fn expected_path(scan: &Path) -> PathBuf {
    let suite = suite_of(scan);
    let relative = scan.strip_prefix(&suite).unwrap_or(scan);
    let mut parts: Vec<String> = relative
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    if let Some(last) = parts.pop() {
        let stem = Path::new(&last).file_stem().map_or_else(
            || last.clone(),
            |s| s.to_string_lossy().into_owned(),
        );
        parts.push(stem);
    }
    if parts.first().is_some_and(|p| p == "data") {
        parts.remove(0);
    }
    let mut path = suite.join("expected");
    for part in parts {
        path.push(part);
    }
    path.set_extension("json");
    path
}

fn suite_of(scan: &Path) -> PathBuf {
    let mut current = scan.parent();
    while let Some(dir) = current {
        let has_template = std::fs::read_dir(dir)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .any(|entry| {
                entry
                    .path()
                    .extension()
                    .is_some_and(|e| e == "mb" || e == "json")
            });
        if has_template {
            return dir.to_path_buf();
        }
        current = dir.parent();
    }
    scan.parent().unwrap_or(scan).to_path_buf()
}
