//! Regression tests over the stored snapshots.
//!
//! Every scan under `tests/` has a companion JSON file with the reading that was
//! produced when the snapshot was taken. The tests recompute the reading and
//! compare it field by field, so any change in registration, cell measurement or
//! decision surfaces as a diff instead of as a silently different answer.
//!
//! Regenerate the snapshots with:
//!
//! ```text
//! cargo run --release --bin omr -- snapshot
//! ```

mod common;

use common::{RegistrationSnapshot, Snapshot};
use omr::{Gray, Options, Point, Recognition, Template};
use std::path::{Path, PathBuf};

fn manifest() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn cases_root() -> PathBuf {
    manifest().join("tests").join("cases")
}

/// Page index from the scan file name: `1.jpg` is page 0.
fn page_of(path: &Path) -> usize {
    path.file_stem()
        .and_then(|stem| stem.to_string_lossy().parse::<usize>().ok())
        .map_or(0, |n| n.saturating_sub(1))
}

/// The single template of a suite.
fn template_of(suite: &Path) -> PathBuf {
    let mut found: Vec<PathBuf> = std::fs::read_dir(suite)
        .expect("suite reads")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension()
                .is_some_and(|e| e == "mb" || e == "json")
        })
        .collect();
    found.sort();
    found.into_iter().next().expect("suite has a template")
}

/// Snapshot path of a scan, mirroring the layout used by the generator.
fn expected_of(scan: &Path, suite: &Path) -> PathBuf {
    let relative = scan.strip_prefix(suite).expect("scan is inside its suite");
    let mut path = suite.join("expected");
    for component in relative.components() {
        let name = component.as_os_str().to_string_lossy().into_owned();
        if name == "data" {
            continue;
        }
        path.push(name);
    }
    path.set_extension("json");
    path
}

/// A reading, or the reason the sheet could not be read.
enum Read {
    Ok(Box<(Template, Gray, Recognition)>),
    Failed(String),
}

fn recognise(scan: &Path, template_path: &Path) -> Read {
    let template = Template::open(template_path).expect("template parses");
    let image = Gray::open(scan).expect("scan loads");
    match omr::register_scan(&template, page_of(scan), &image, None, Options::default()) {
        Ok(recognition) => Read::Ok(Box::new((template, image, recognition))),
        Err(error) => Read::Failed(format!("{error}")),
    }
}

/// Snapshot of a sheet that could not be registered, matching the generator.
fn failed(page: usize, reason: String) -> Snapshot {
    Snapshot {
        page,
        template_id: String::new(),
        registration: RegistrationSnapshot {
            mode: "failed".to_owned(),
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
        overlay: "none".to_owned(),
    }
}

/// Compares one scan against its stored snapshot.
fn check(scan: &Path, template_path: &Path, suite: &Path) {
    let expected_path = expected_of(scan, suite);
    let expected = Snapshot::load(&expected_path)
        .unwrap_or_else(|e| panic!("{}: {e}", expected_path.display()));
    let actual = match recognise(scan, template_path) {
        Read::Failed(reason) => failed(page_of(scan), reason),
        Read::Ok(parts) => {
            let (template, image, recognition) = *parts;
            let rgb = omr::draw::to_rgb(image.width(), image.height(), image.pixels());
            let annotated = omr::annotate::annotate(
                &template,
                page_of(scan),
                &recognition,
                &rgb,
                omr::Style::default(),
            );
            let overlay = omr::annotate::overlay_digest(&annotated, &image);
            Snapshot::from_parts(&recognition, overlay)
        }
    };

    assert_eq!(
        actual,
        expected,
        "\n{} no longer matches {}\nrun `cargo run --release --bin omr -- snapshot` after checking the difference\n",
        scan.display(),
        expected_path.display()
    );
}

/// Every suite on disk, with its template and its scans.
fn suites() -> Vec<(PathBuf, PathBuf, Vec<PathBuf>)> {
    let mut out = Vec::new();
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(cases_root())
        .expect("cases directory reads")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    dirs.sort();

    for suite in dirs {
        if !suite
            .read_dir()
            .expect("suite reads")
            .filter_map(Result::ok)
            .any(|entry| {
                entry
                    .path()
                    .extension()
                    .is_some_and(|e| e == "mb" || e == "json")
            })
        {
            continue;
        }
        let template = template_of(&suite);
        let mut scans = Vec::new();
        collect_scans(&suite, &mut scans);
        scans.sort();
        out.push((suite, template, scans));
    }
    out
}

/// True for a scan of the corpus. Annotations written next to a scan by the CLI
/// are outputs, not inputs, and must not become fixtures of their own.
fn is_scan(path: &Path) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    !name.contains(".annotated.")
        && path.extension().is_some_and(|e| {
            e.eq_ignore_ascii_case("jpg")
                || e.eq_ignore_ascii_case("jpeg")
                || e.eq_ignore_ascii_case("png")
        })
}

fn collect_scans(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir)
        .expect("directory reads")
        .filter_map(Result::ok)
    {
        let path = entry.path();
        if path.is_dir() {
            if path.file_name().is_some_and(|name| name == "expected") {
                continue;
            }
            collect_scans(&path, out);
        } else if is_scan(&path) {
            out.push(path);
        }
    }
}

#[test]
fn upside_down_scan_preserves_reading_and_maps_to_original_coordinates() {
    let suite = cases_root().join("1");
    let scan = suite.join("data/1/1.jpg");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let image = Gray::open(&scan).expect("scan loads");
    let upside_down = Gray::new(
        image.width(),
        image.height(),
        image.pixels().iter().rev().copied().collect(),
    )
    .expect("rotated scan builds");
    let upright = omr::register_scan(&template, 0, &image, None, Options::default())
        .expect("upright scan registers");
    let inverted = omr::register_scan(&template, 0, &upside_down, None, Options::default())
        .expect("upside-down scan registers");
    let expected = Snapshot::from_parts(&upright, String::new());
    let mut actual = Snapshot::from_parts(&inverted, String::new());
    actual.registration = expected.registration.clone();
    for (actual, expected) in actual.selections.iter_mut().chain(actual.page_number.iter_mut())
        .zip(expected.selections.iter().chain(expected.page_number.iter()))
    {
        assert!((actual.confidence - expected.confidence).abs() <= 0.02);
        actual.confidence = expected.confidence;
    }
    assert_eq!(actual, expected);

    let extent = template.pages[0].extent().expect("page has an extent");
    for point in [
        Point::new(extent.x0, extent.y0),
        Point::new(extent.x1, extent.y0),
        Point::new(extent.x0, extent.y1),
        Point::new(extent.x1, extent.y1),
        extent.center(),
    ] {
        let upright_point = upright.transform.apply(point);
        let expected_point = Point::new(
            image.width() as f64 - upright_point.x,
            image.height() as f64 - upright_point.y,
        );
        let actual_point = inverted.transform.apply(point);
        assert!(
            actual_point.distance(expected_point) < 1e-6,
            "{point:?} mapped to {actual_point:?}, expected {expected_point:?} in the original upside-down scan"
        );
    }
}

#[test]
fn obscured_corner_preserves_selections() {
    let suite = cases_root().join("3");
    let template = Template::open(template_of(&suite)).unwrap();
    let scan = Gray::open(suite.join("data/1/1.jpg")).unwrap();
    let mut pixels = scan.pixels().to_vec();
    for row in pixels.chunks_exact_mut(scan.width()).rev().take(200) {
        row[scan.width() - 200..].fill(0);
    }
    let obscured = Gray::new(scan.width(), scan.height(), pixels).unwrap();
    let actual = omr::register_scan(&template, 0, &obscured, None, Options::default()).unwrap();
    let expected = Snapshot::load(&suite.join("expected/1/1.json")).unwrap();
    assert_eq!(
        actual.registration.mode,
        omr::AlignmentMode::CornerRegistered
    );
    assert_eq!(actual.registration.corners.len(), 3);
    assert_eq!(actual.selections.len(), expected.selections.len());
    for (read, stored) in actual.selections.iter().zip(&expected.selections) {
        assert_eq!(read.selected, stored.selected, "{}", stored.name);
        assert_eq!(read.needs_review, stored.needs_review, "{}", stored.name);
    }
}

#[test]
fn every_scan_matches_its_snapshot() {
    let mut checked = 0;
    for (suite, template, scans) in suites() {
        assert!(!scans.is_empty(), "{} has no scans", suite.display());
        for scan in scans {
            check(&scan, &template, &suite);
            checked += 1;
        }
    }
    assert!(checked >= 30, "expected the full corpus, found {checked}");
}

/// A missing snapshot is a test failure, not a silent pass.
#[test]
fn every_scan_has_a_snapshot() {
    for (suite, _, scans) in suites() {
        for scan in scans {
            let path = expected_of(&scan, &suite);
            assert!(
                path.is_file(),
                "{} has no snapshot; run `cargo run --release --bin omr -- snapshot`",
                scan.display()
            );
        }
    }
}

/// Every scan also has a stored preview of its annotation, so a reviewer can look
/// at what the reader saw without regenerating anything.
#[test]
fn every_scan_has_a_preview() {
    for (suite, _, scans) in suites() {
        for scan in scans {
            let snapshot = expected_of(&scan, &suite);
            // A sheet that could not be registered has no annotation to preview.
            let stored = Snapshot::load(&snapshot).expect("snapshot reads");
            if stored.registration_failed.is_some() {
                continue;
            }
            let preview = snapshot.with_extension("png");
            assert!(
                preview.is_file(),
                "{} has no preview; run `cargo run --release --bin omr -- snapshot`",
                scan.display()
            );
        }
    }
}

/// The stored annotation must keep the scan's own resolution: a downscaled or
/// lossy copy cannot be compared against the sheet it came from.
#[test]
fn previews_keep_the_scan_resolution() {
    for (suite, template, scans) in suites() {
        for scan in scans {
            let stored = Snapshot::load(&expected_of(&scan, &suite)).expect("snapshot reads");
            if stored.registration_failed.is_some() {
                continue;
            }
            let source = image::open(&scan).expect("scan opens");
            let preview = image::open(expected_of(&scan, &suite).with_extension("png"))
                .expect("preview opens");
            assert_eq!(
                (preview.width(), preview.height()),
                (source.width(), source.height()),
                "{} is not stored at the scan resolution",
                scan.display()
            );
            let _ = &template;
        }
    }
}

#[test]
fn wrong_page_back_is_rejected_against_front_template() {
    let suite = cases_root().join("15");
    let template = Template::open(template_of(&suite)).expect("template parses");
    for sample in ["1", "2", "3"] {
        let back = Gray::open(suite.join(format!("data/{sample}/2.jpg"))).expect("scan loads");
        let result = omr::register_scan(&template, 0, &back, None, Options::default());
        assert!(
            result.is_err(),
            "case 15 sample {sample} back page should be rejected against page 0 template"
        );
    }
}

#[test]
fn blank_white_page_fails_registration() {
    let suite = cases_root().join("15");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let blank = Gray::new(1797, 1269, vec![255; 1797 * 1269]).expect("blank raster");
    assert!(omr::register_scan(&template, 0, &blank, None, Options::default()).is_err());
    assert!(omr::register_scan(&template, 1, &blank, None, Options::default()).is_err());
}

#[test]
fn strict_min_mark_darkness_is_not_silently_relaxed() {
    let suite = cases_root().join("15");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let scan = Gray::open(suite.join("data/1/1.jpg")).expect("scan loads");
    let mut options = Options::default();
    options.registration.min_mark_darkness = 180.0;
    // Public `register_scan` (with default ScanControls) must preserve explicit
    // caller overrides of `min_mark_darkness`.
    assert!(omr::register_scan(&template, 0, &scan, None, options).is_err());
    // Rectification path must likewise preserve explicit caller overrides.
    assert!(
        omr::rectify_scan(
            &template,
            0,
            &scan,
            options,
            omr::RectifyOptions::default(),
        )
        .is_err()
    );
}

#[test]
fn double_marked_page_number_still_triggers_multiple_review() {
    let suite = cases_root().join("16");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let scan = Gray::open(suite.join("data/1/1.jpg")).expect("scan loads");
    let baseline = omr::register_scan(&template, 0, &scan, None, Options::default())
        .expect("baseline registers");
    let baseline_pno = baseline.page_number.as_ref().expect("page has PNO");
    assert_eq!(baseline_pno.selected.as_deref(), Some("1"));
    assert!(!baseline_pno.needs_review);

    let pno_block = template.pages[0]
        .blocks
        .iter()
        .find(|b| b.kind == omr::BlockKind::PageNumber)
        .expect("template has PNO block");
    let second_cell = pno_block.cells[1].rect;
    let corners = [
        baseline.transform.apply(Point::new(second_cell.x0, second_cell.y0)),
        baseline.transform.apply(Point::new(second_cell.x1, second_cell.y0)),
        baseline.transform.apply(Point::new(second_cell.x0, second_cell.y1)),
        baseline.transform.apply(Point::new(second_cell.x1, second_cell.y1)),
    ];
    let min_x = corners.iter().map(|p| p.x).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
    let max_x = corners.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max).ceil().min((scan.width() - 1) as f64) as usize;
    let min_y = corners.iter().map(|p| p.y).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
    let max_y = corners.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max).ceil().min((scan.height() - 1) as f64) as usize;

    let mut pixels = scan.pixels().to_vec();
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            pixels[y * scan.width() + x] = 0;
        }
    }
    let double_marked = Gray::new(scan.width(), scan.height(), pixels).expect("modified raster");
    let actual = omr::register_scan(&template, 0, &double_marked, None, Options::default())
        .expect("double-marked scan registers");
    let pno = actual.page_number.as_ref().expect("page has PNO");
    assert!(pno.needs_review, "double-marked PNO must still require review");
    assert_eq!(pno.reason, Some(omr::fill::ReviewReason::Multiple));
    assert!(
        omr::register_scan(&template, 1, &double_marked, None, Options::default()).is_err(),
        "double-marked front scan must still be rejected against cell-free back page"
    );
}

#[test]
fn case_16_blank_white_page_fails_registration() {
    let suite = cases_root().join("16");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let blank = Gray::new(1160, 1602, vec![255; 1160 * 1602]).expect("blank raster");
    assert!(omr::register_scan(&template, 0, &blank, None, Options::default()).is_err());
    assert!(omr::register_scan(&template, 1, &blank, None, Options::default()).is_err());
}

#[test]
fn case_16_wrong_page_is_rejected_in_both_directions() {
    let suite = cases_root().join("16");
    let template = Template::open(template_of(&suite)).expect("template parses");
    for sample in ["1", "2", "3"] {
        let front = Gray::open(suite.join(format!("data/{sample}/1.jpg"))).expect("front loads");
        let back = Gray::open(suite.join(format!("data/{sample}/2.jpg"))).expect("back loads");
        assert!(
            omr::register_scan(&template, 0, &back, None, Options::default()).is_err(),
            "case 16 sample {sample} back scan should be rejected against page 0 template"
        );
        assert!(
            omr::register_scan(&template, 1, &front, None, Options::default()).is_err(),
            "case 16 sample {sample} front scan should be rejected against page 1 template"
        );
    }
    let front = Gray::open(suite.join("data/1/1.jpg")).expect("front loads");
    let rotated_90 = front.rotate_90();
    let rotated_270 = front.rotate_270();
    assert!(
        omr::register_scan(&template, 1, &rotated_90, None, Options::default()).is_err(),
        "90-degree rotated front scan should be rejected against page 1 template"
    );
    assert!(
        omr::register_scan(&template, 1, &rotated_270, None, Options::default()).is_err(),
        "270-degree rotated front scan should be rejected against page 1 template"
    );
}

#[test]
fn front_with_obscured_mid_marks_is_rejected_against_back_template() {
    let suite = cases_root().join("16");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let front = Gray::open(suite.join("data/1/1.jpg")).expect("front loads");
    let baseline = omr::register_scan(&template, 0, &front, None, Options::default())
        .expect("baseline front registers");

    // Erase both mid fiducial marks (indices 4 and 5 on page 0).
    let mut pixels = front.pixels().to_vec();
    for mark in &template.pages[0].marks[4..] {
        let rect = mark.found.expect("mid mark has bounding box");
        let corners = [
            baseline.transform.apply(Point::new(rect.x0, rect.y0)),
            baseline.transform.apply(Point::new(rect.x1, rect.y0)),
            baseline.transform.apply(Point::new(rect.x0, rect.y1)),
            baseline.transform.apply(Point::new(rect.x1, rect.y1)),
        ];
        let min_x = corners.iter().map(|p| p.x).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
        let max_x = corners.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max).ceil().min((front.width() - 1) as f64) as usize;
        let min_y = corners.iter().map(|p| p.y).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
        let max_y = corners.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max).ceil().min((front.height() - 1) as f64) as usize;
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                pixels[y * front.width() + x] = 255;
            }
        }
    }
    let obscured_front = Gray::new(front.width(), front.height(), pixels).expect("modified raster");
    assert!(
        omr::register_scan(&template, 1, &obscured_front, None, Options::default()).is_err(),
        "front scan with both mid marks obscured must still be rejected against back template"
    );

    // Also test a blank-answers front sheet (all 20 choice blocks erased to
    // paper white) with both mid marks obscured: confident printed PNO plus
    // clean non-noisy layout must still reject against the cell-free back page.
    let front3 = Gray::open(suite.join("data/3/1.jpg")).expect("front3 loads");
    let base3 = omr::register_scan(&template, 0, &front3, None, Options::default())
        .expect("baseline front3 registers");
    let mut pixels3 = front3.pixels().to_vec();
    let blank_rect = |pixels: &mut [u8], rect: omr::Rect| {
        let corners = [
            base3.transform.apply(Point::new(rect.x0, rect.y0)),
            base3.transform.apply(Point::new(rect.x1, rect.y0)),
            base3.transform.apply(Point::new(rect.x0, rect.y1)),
            base3.transform.apply(Point::new(rect.x1, rect.y1)),
        ];
        let min_x = corners.iter().map(|p| p.x).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
        let max_x = corners.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max).ceil().min((front3.width() - 1) as f64) as usize;
        let min_y = corners.iter().map(|p| p.y).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
        let max_y = corners.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max).ceil().min((front3.height() - 1) as f64) as usize;
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                pixels[y * front3.width() + x] = 255;
            }
        }
    };
    for mark in &template.pages[0].marks[4..] {
        blank_rect(&mut pixels3, mark.found.expect("mid mark has bounding box"));
    }
    for block in &template.pages[0].blocks {
        if block.kind == omr::BlockKind::Question {
            blank_rect(&mut pixels3, block.area);
        }
    }
    let blank_obscured_front =
        Gray::new(front3.width(), front3.height(), pixels3).expect("modified raster");
    assert!(
        omr::register_scan(&template, 1, &blank_obscured_front, None, Options::default()).is_err(),
        "unanswered front scan with both mid marks obscured must still be rejected against back template"
    );
}

#[test]
fn case_17_blank_white_page_fails_registration() {
    let suite = cases_root().join("17");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let blank = Gray::new(1144, 1591, vec![255; 1144 * 1591]).expect("blank raster");
    assert!(omr::register_scan(&template, 0, &blank, None, Options::default()).is_err());
    assert!(omr::register_scan(&template, 1, &blank, None, Options::default()).is_err());
}

#[test]
fn case_17_uniform_dark_page_fails_registration() {
    let suite = cases_root().join("17");
    let template = Template::open(template_of(&suite)).expect("template parses");
    // A uniform dark gray scan has high center ink everywhere, so
    // `has_paper_border` must reject it on both pages despite relaxed JSON
    // `min_mark_darkness`.
    let dark = Gray::new(1144, 1591, vec![60; 1144 * 1591]).expect("dark raster");
    assert!(omr::register_scan(&template, 0, &dark, None, Options::default()).is_err());
    assert!(omr::register_scan(&template, 1, &dark, None, Options::default()).is_err());
}

#[test]
fn case_17_wrong_page_is_rejected_in_both_directions() {
    let suite = cases_root().join("17");
    let template = Template::open(template_of(&suite)).expect("template parses");
    for sample in ["1", "2", "3", "4"] {
        let front = Gray::open(suite.join(format!("data/{sample}/1.jpg"))).expect("front loads");
        let back = Gray::open(suite.join(format!("data/{sample}/2.jpg"))).expect("back loads");
        assert!(
            omr::register_scan(&template, 0, &back, None, Options::default()).is_err(),
            "case 17 sample {sample} back scan should be rejected against page 0 template"
        );
        assert!(
            omr::register_scan(&template, 1, &front, None, Options::default()).is_err(),
            "case 17 sample {sample} front scan should be rejected against page 1 template"
        );
    }
    let front = Gray::open(suite.join("data/1/1.jpg")).expect("front loads");
    let rotated_90 = front.rotate_90();
    let rotated_270 = front.rotate_270();
    assert!(
        omr::register_scan(&template, 1, &rotated_90, None, Options::default()).is_err(),
        "90-degree rotated front scan should be rejected against page 1 template"
    );
    assert!(
        omr::register_scan(&template, 1, &rotated_270, None, Options::default()).is_err(),
        "270-degree rotated front scan should be rejected against page 1 template"
    );
}

#[test]
fn case_17_explicit_strict_min_mark_darkness_is_preserved() {
    let suite = cases_root().join("17");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let front = Gray::open(suite.join("data/1/1.jpg")).expect("front loads");
    let back = Gray::open(suite.join("data/1/2.jpg")).expect("back loads");
    let mut options = Options::default();
    options.registration.min_mark_darkness = 220.0;
    // On page 0 (dense 1:1 answer grid), corner registration must be rejected
    // (only content-aligned fallback may succeed, never corner_registered).
    if let Ok(rec) = omr::register_scan(&template, 0, &front, None, options) {
        assert_ne!(
            rec.registration.mode,
            omr::AlignmentMode::CornerRegistered,
            "strict min_mark_darkness=220 must not be silently relaxed for corner registration"
        );
    }
    if let Ok((_, reg)) = omr::rectify_scan(
        &template,
        0,
        &front,
        options,
        omr::RectifyOptions::default(),
    ) {
        assert_ne!(
            reg.mode,
            omr::AlignmentMode::CornerRegistered,
            "strict min_mark_darkness=220 must not be silently relaxed in rectify_scan"
        );
    }
    // On cell-free page 1 (no content-aligned fallback), both paths must fail.
    assert!(omr::register_scan(&template, 1, &back, None, options).is_err());
    assert!(
        omr::rectify_scan(
            &template,
            1,
            &back,
            options,
            omr::RectifyOptions::default(),
        )
        .is_err()
    );
}

#[test]
fn case_18_single_zx_ksh_splits_into_ten_digit_columns() {
    let suite = cases_root().join("18");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let ksh_blocks: Vec<&omr::Block> = template.pages[0]
        .blocks
        .iter()
        .filter(|b| b.kind == omr::BlockKind::CandidateNumber)
        .collect();
    assert_eq!(ksh_blocks.len(), 10, "10x10 single-zx KSH must split into 10 column blocks");
    for (idx, block) in ksh_blocks.iter().enumerate() {
        assert_eq!(block.name, format!("KSH.{}", idx + 1));
        let labels: Vec<&str> = block.cells.iter().map(|c| c.label.as_str()).collect();
        assert_eq!(labels, ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]);
    }
}

#[test]
fn case_18_blank_white_page_fails_registration() {
    let suite = cases_root().join("18");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let blank = Gray::new(1144, 1596, vec![255; 1144 * 1596]).expect("blank raster");
    assert!(omr::register_scan(&template, 0, &blank, None, Options::default()).is_err());
    assert!(omr::register_scan(&template, 1, &blank, None, Options::default()).is_err());
}

#[test]
fn case_18_uniform_dark_page_fails_registration() {
    let suite = cases_root().join("18");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let dark = Gray::new(1144, 1596, vec![60; 1144 * 1596]).expect("dark raster");
    assert!(omr::register_scan(&template, 0, &dark, None, Options::default()).is_err());
    assert!(omr::register_scan(&template, 1, &dark, None, Options::default()).is_err());
}

#[test]
fn case_18_wrong_page_is_rejected_in_both_directions() {
    let suite = cases_root().join("18");
    let template = Template::open(template_of(&suite)).expect("template parses");
    for sample in ["1", "2"] {
        let front = Gray::open(suite.join(format!("data/{sample}/1.jpg"))).expect("front loads");
        let back = Gray::open(suite.join(format!("data/{sample}/2.jpg"))).expect("back loads");
        assert!(
            omr::register_scan(&template, 0, &back, None, Options::default()).is_err(),
            "case 18 sample {sample} back scan should be rejected against page 0 template"
        );
        assert!(
            omr::register_scan(&template, 1, &front, None, Options::default()).is_err(),
            "case 18 sample {sample} front scan should be rejected against page 1 template"
        );
    }
    let front = Gray::open(suite.join("data/1/1.jpg")).expect("front loads");
    let rotated_90 = front.rotate_90();
    let rotated_270 = front.rotate_270();
    assert!(
        omr::register_scan(&template, 1, &rotated_90, None, Options::default()).is_err(),
        "90-degree rotated front scan should be rejected against page 1 template"
    );
    assert!(
        omr::register_scan(&template, 1, &rotated_270, None, Options::default()).is_err(),
        "270-degree rotated front scan should be rejected against page 1 template"
    );
}

#[test]
fn case_18_explicit_strict_min_mark_darkness_is_preserved() {
    let suite = cases_root().join("18");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let front = Gray::open(suite.join("data/2/1.jpg")).expect("front loads");
    let back = Gray::open(suite.join("data/2/2.jpg")).expect("back loads");
    let mut options = Options::default();
    options.registration.min_mark_darkness = 220.0;
    if let Ok(rec) = omr::register_scan(&template, 0, &front, None, options) {
        assert_ne!(
            rec.registration.mode,
            omr::AlignmentMode::CornerRegistered,
            "strict min_mark_darkness=220 must not be silently relaxed for corner registration"
        );
    }
    if let Ok((_, reg)) = omr::rectify_scan(
        &template,
        0,
        &front,
        options,
        omr::RectifyOptions::default(),
    ) {
        assert_ne!(
            reg.mode,
            omr::AlignmentMode::CornerRegistered,
            "strict min_mark_darkness=220 must not be silently relaxed in rectify_scan"
        );
    }
    assert!(omr::register_scan(&template, 1, &back, None, options).is_err());
    assert!(
        omr::rectify_scan(
            &template,
            1,
            &back,
            options,
            omr::RectifyOptions::default(),
        )
        .is_err()
    );
}

#[test]
fn case_19_recovers_all_marks_and_rejects_swapped_pages() {
    let suite = cases_root().join("19");
    let template = Template::open(template_of(&suite)).expect("template parses");
    for sample in ["1", "2", "3"] {
        for page in 0..2 {
            let scan = Gray::open(suite.join(format!("data/{sample}/{}.jpg", page + 1)))
                .expect("scan loads");
            let result = omr::register_scan(&template, page, &scan, None, Options::default())
                .expect("correct page registers");
            assert_eq!(
                result.registration.corners.len(),
                template.pages[page].marks.len(),
                "sample {sample}, page {page}"
            );
            assert!(
                omr::register_scan(&template, 1 - page, &scan, None, Options::default()).is_err(),
                "sample {sample}, page {page} matched the opposite side"
            );
        }
    }
}

#[test]
fn case_19_blank_page_is_rejected() {
    let suite = cases_root().join("19");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let blank = Gray::new(2288, 1582, vec![255; 2288 * 1582]).expect("blank raster");
    for page in 0..2 {
        assert!(omr::register_scan(&template, page, &blank, None, Options::default()).is_err());
    }
}

#[test]
fn case_19_uniform_dark_page_fails_registration() {
    let suite = cases_root().join("19");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let dark = Gray::new(2288, 1582, vec![0; 2288 * 1582]).expect("black raster");
    for page in 0..2 {
        assert!(omr::register_scan(&template, page, &dark, None, Options::default()).is_err());
    }
}

#[test]
fn case_19_back_registers_without_top_right_mark() {
    let suite = cases_root().join("19");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let back = Gray::open(suite.join("data/1/2.jpg")).expect("back loads");
    let mut pixels = back.pixels().to_vec();
    for row in pixels.chunks_exact_mut(back.width()).take(80) {
        row[2140..2210].fill(255);
    }
    let scan = Gray::new(back.width(), back.height(), pixels).expect("damaged back");
    let result = omr::register_scan(&template, 1, &scan, None, Options::default())
        .expect("three remaining marks register the back");
    assert_eq!(result.registration.mode, omr::AlignmentMode::CornerRegistered);
    assert_eq!(result.registration.corners.len(), 3);
}

#[test]
fn case_19_strict_darkness_blocks_mark_recovery() {
    let suite = cases_root().join("19");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let scan = Gray::open(suite.join("data/1/1.jpg")).expect("front loads");
    let mut options = Options::default();
    options.registration.min_mark_darkness = 220.0;
    let result = omr::register_scan(&template, 0, &scan, None, options)
        .expect("strict threshold still allows content alignment");
    assert_eq!(result.registration.mode, omr::AlignmentMode::ContentAligned);
    let (_, registration) =
        omr::rectify_scan(&template, 0, &scan, options, omr::RectifyOptions::default())
            .expect("rectification still works with content alignment");
    assert_eq!(registration.mode, omr::AlignmentMode::ContentAligned);
}

#[test]
fn case_20_rejects_swapped_pages() {
    let suite = cases_root().join("20");
    let template = Template::open(template_of(&suite)).expect("template parses");
    for sample in 1..=3 {
        for page in 0..2 {
            let scan = Gray::open(suite.join(format!("data/{sample}/{}.jpg", 2 - page)))
                .expect("scan loads");
            assert!(
                omr::register_scan(&template, page, &scan, None, Options::default()).is_err(),
                "sample {sample} matched wrong page {page}"
            );
        }
    }
}

#[test]
fn case_20_rejects_blank_page() {
    let suite = cases_root().join("20");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let blank = Gray::new(2288, 1678, vec![255; 2288 * 1678]).expect("blank raster");
    for page in 0..2 {
        assert!(omr::register_scan(&template, page, &blank, None, Options::default()).is_err());
    }
}

#[test]
fn case_20_uniform_dark_page_fails_registration() {
    let suite = cases_root().join("20");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let dark = Gray::new(2288, 1678, vec![0; 2288 * 1678]).expect("black raster");
    for page in 0..2 {
        assert!(omr::register_scan(&template, page, &dark, None, Options::default()).is_err());
    }
}

#[test]
fn case_20_clipped_mark_respects_strict_darkness() {
    let suite = cases_root().join("20");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let scan = Gray::open(suite.join("data/1/1.jpg")).expect("front loads");
    let mut options = Options::default();
    options.registration.min_mark_darkness = 220.0;
    if let Ok(result) = omr::register_scan(&template, 0, &scan, None, options) {
        assert_ne!(result.registration.mode, omr::AlignmentMode::CornerRegistered);
    }
    if let Ok((_, reg)) =
        omr::rectify_scan(&template, 0, &scan, options, omr::RectifyOptions::default())
    {
        assert_ne!(reg.mode, omr::AlignmentMode::CornerRegistered);
    }
}

#[test]
fn case_21_recovers_all_marks_and_rejects_swapped_pages() {
    let suite = cases_root().join("21");
    let template = Template::open(template_of(&suite)).expect("template parses");
    for sample in 1..=8 {
        for page in 0..2 {
            let scan = Gray::open(suite.join(format!("data/{sample}/{}.jpg", page + 1))).expect("scan loads");
            let result = omr::register_scan(&template, page, &scan, None, Options::default()).expect("scan registers");
            assert_eq!(
                result.registration.corners.len(),
                template.pages[page].marks.len()
            );
            if sample == 3 && page == 0 {
                let number = result.candidate_number.expect("candidate number detected");
                assert_eq!(number.value, "0164200101");
                assert!(!number.needs_review);
            }
            assert!(
                omr::register_scan(&template, 1 - page, &scan, None, Options::default()).is_err(),
                "sample {sample}, page {page} matched the opposite side"
            );
        }
    }
}

#[test]
fn case_21_rejects_blank_page() {
    let suite = cases_root().join("21");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let blank = Gray::new(2301, 1592, vec![255; 2301 * 1592]).expect("white raster");
    for page in 0..2 {
        assert!(omr::register_scan(&template, page, &blank, None, Options::default()).is_err());
    }
}

#[test]
fn case_21_uniform_dark_page_fails_registration() {
    let suite = cases_root().join("21");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let dark = Gray::new(2301, 1592, vec![0; 2301 * 1592]).expect("black raster");
    for page in 0..2 {
        assert!(omr::register_scan(&template, page, &dark, None, Options::default()).is_err());
    }
}

#[test]
fn case_21_recovery_preserves_strict_darkness() {
    let suite = cases_root().join("21");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let scan = Gray::open(suite.join("data/4/1.jpg")).expect("front loads");
    let mut options = Options::default();
    options.registration.min_mark_darkness = 220.0;
    if let Ok(result) = omr::register_scan(&template, 0, &scan, None, options) {
        assert_eq!(result.registration.mode, omr::AlignmentMode::ContentAligned);
    }
    if let Ok((_, registration)) =
        omr::rectify_scan(&template, 0, &scan, options, omr::RectifyOptions::default())
    {
        assert_eq!(registration.mode, omr::AlignmentMode::ContentAligned);
    }
}

#[test]
fn case_22_rejects_swapped_pages() {
    let suite = cases_root().join("22");
    let template = Template::open(template_of(&suite)).expect("template parses");
    for sample in 1..=9 {
        for page in 0..2 {
            let scan = Gray::open(suite.join(format!("data/{sample}/{}.jpg", page + 1)))
                .expect("scan loads");
            assert!(
                omr::register_scan(&template, 1 - page, &scan, None, Options::default()).is_err(),
                "sample {sample}, page {page} matched the opposite side"
            );
        }
    }
}

#[test]
fn case_22_rejects_uniform_pages() {
    let suite = cases_root().join("22");
    let template = Template::open(template_of(&suite)).expect("template parses");
    for level in [0, 255] {
        for (page, width) in [2301, 2304].into_iter().enumerate() {
            let scan = Gray::new(width, 1592, vec![level; width * 1592]).expect("uniform raster");
            assert!(omr::register_scan(&template, page, &scan, None, Options::default()).is_err());
        }
    }
}

#[test]
fn case_22_rejects_three_of_six_marks() {
    let suite = cases_root().join("22");
    let template = Template::open(template_of(&suite)).unwrap();
    let scan = Gray::open(suite.join("data/1/1.jpg")).unwrap();
    let baseline = omr::register_scan(&template, 0, &scan, None, Options::default()).unwrap();
    assert_eq!(baseline.registration.corners.len(), 6);
    let mut pixels = scan.pixels().to_vec();
    for &(x, y) in &baseline.registration.corners[3..] {
        for row in pixels
            .chunks_exact_mut(scan.width())
            .skip((y as usize).saturating_sub(40))
            .take(81)
        {
            row[x as usize - 40..=x as usize + 40].fill(255);
        }
    }
    let modified = Gray::new(scan.width(), scan.height(), pixels).unwrap();
    let result = omr::register_scan(&template, 0, &modified, None, Options::default());
    assert!(result.is_err(), "{:?}", result.unwrap().registration);
}

#[test]
fn case_22_dense_print_preserves_multiple_marks() {
    let suite = cases_root().join("22");
    let template = Template::open(template_of(&suite)).unwrap();
    let scan = Gray::open(suite.join("data/9/1.jpg")).unwrap();
    let baseline = omr::register_scan(&template, 0, &scan, None, Options::default()).unwrap();
    let original = baseline.selections.iter().find(|s| s.name == "2").unwrap();
    assert!(!original.needs_review);
    let question = template.pages[0]
        .blocks
        .iter()
        .find(|b| b.name == "2")
        .unwrap();
    let rect = question.cells.iter().find(|c| c.label == "A").unwrap().rect;
    let center = baseline.response_transform.apply(rect.center());
    let (x, y) = (center.x as usize, center.y as usize);
    let (w, h) = ((rect.width() * 0.35) as usize, (rect.height() * 0.35) as usize);
    let mut pixels = scan.pixels().to_vec();
    for row in pixels
        .chunks_exact_mut(scan.width())
        .skip(y - h)
        .take(2 * h + 1)
    {
        row[x - w..=x + w].fill(0);
    }
    let modified = Gray::new(scan.width(), scan.height(), pixels).unwrap();
    let result = omr::register_scan(&template, 0, &modified, None, Options::default()).unwrap();
    let selection = result.selections.iter().find(|s| s.name == "2").unwrap();
    assert!(selection.needs_review);
    assert_eq!(selection.reason, Some(omr::fill::ReviewReason::Multiple));
}

#[test]
fn case_22_three_mark_recovery_respects_strict_darkness() {
    let suite = cases_root().join("22");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let scan = Gray::open(suite.join("data/1/1.jpg")).expect("front loads");
    let result = omr::register_scan(&template, 0, &scan, None, Options::default())
        .expect("all six marks recovered");
    assert_eq!(result.registration.corners.len(), 6);
    let mut options = Options::default();
    options.registration.min_mark_darkness = 220.0;
    if let Ok(result) = omr::register_scan(&template, 0, &scan, None, options) {
        assert_eq!(result.registration.mode, omr::AlignmentMode::ContentAligned);
    }
    if let Ok((_, registration)) =
        omr::rectify_scan(&template, 0, &scan, options, omr::RectifyOptions::default())
    {
        assert_eq!(registration.mode, omr::AlignmentMode::ContentAligned);
    }
}

#[test]
fn single_choice_multiple_marks_returns_darkest_option() {
    let suite = cases_root().join("1");
    let template = Template::open(template_of(&suite)).expect("template parses");
    let scan = Gray::open(suite.join("data/1/1.jpg")).expect("scan loads");
    let baseline = omr::register_scan(&template, 0, &scan, None, Options::default())
        .expect("baseline registers");

    let q_block = template.pages[0]
        .blocks
        .iter()
        .find(|b| b.kind == omr::BlockKind::Question && b.cells.len() >= 2)
        .expect("template has a single-choice question block");

    let mut pixels = scan.pixels().to_vec();
    let paint_rect = |pixels: &mut [u8], rect: omr::Rect, inset: f64, gray: u8| {
        let dx = rect.width() * inset;
        let dy = rect.height() * inset;
        let r = omr::Rect::new(rect.x0 + dx, rect.y0 + dy, rect.x1 - dx, rect.y1 - dy);
        let corners = [
            baseline.response_transform.apply(Point::new(r.x0, r.y0)),
            baseline.response_transform.apply(Point::new(r.x1, r.y0)),
            baseline.response_transform.apply(Point::new(r.x0, r.y1)),
            baseline.response_transform.apply(Point::new(r.x1, r.y1)),
        ];
        let min_x = corners.iter().map(|p| p.x).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
        let max_x = corners.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max).ceil().min((scan.width() - 1) as f64) as usize;
        let min_y = corners.iter().map(|p| p.y).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
        let max_y = corners.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max).ceil().min((scan.height() - 1) as f64) as usize;
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                pixels[y * scan.width() + x] = gray;
            }
        }
    };

    // Clear all cells of this question to paper white first.
    for cell in &q_block.cells {
        paint_rect(&mut pixels, cell.rect, 0.0, 245);
    }
    // Cell 0: wide light smudge with thin paper border (high `solid`, low darkness).
    paint_rect(&mut pixels, q_block.cells[0].rect, 0.05, 150);
    // Cell 1: slightly narrower but jet-black mark (lower `solid`, higher darkness).
    paint_rect(&mut pixels, q_block.cells[1].rect, 0.12, 15);

    let modified = Gray::new(scan.width(), scan.height(), pixels).expect("modified raster");
    let actual = omr::register_scan(&template, 0, &modified, None, Options::default())
        .expect("modified scan registers");
    let sel = actual
        .selections
        .iter()
        .find(|s| s.name == q_block.name)
        .expect("selection present");

    let score0 = sel
        .scores
        .iter()
        .find(|(l, _)| l == &q_block.cells[0].label)
        .map(|(_, s)| *s)
        .expect("cell 0 score");
    let score1 = sel
        .scores
        .iter()
        .find(|(l, _)| l == &q_block.cells[1].label)
        .map(|(_, s)| *s)
        .expect("cell 1 score");
    assert!(
        score0 > score1,
        "expected faint full-box smudge ({score0}) to have larger solid area than narrower dark mark ({score1})"
    );
    assert_eq!(sel.selected.as_deref(), Some(q_block.cells[1].label.as_str()));
    assert_eq!(sel.also_marked, vec![q_block.cells[0].label.clone()]);
    assert!(sel.needs_review);
    assert_eq!(sel.reason, Some(omr::fill::ReviewReason::Multiple));
}
