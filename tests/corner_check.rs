use omr::{check_corners, CornerCheckOptions, CornerCheckStatus::*, CornerSlot, Gray, Point};

#[test]
fn real_scan_with_erased_marks() {
    verify_erased_marks("tests/cases/2/data/1/4.jpg", false);
}

#[test]
fn folded_scan_without_calibration() {
    let scan = Gray::open("tests/cases/10/data/folded/1.png").unwrap();
    assert_eq!(
        check_corners(&scan, Default::default()).status,
        SingleCornerMissing
    );
}

#[test]
fn erased_outer_corner_with_interior_marks() {
    let scan = Gray::open("tests/cases/1/data/1/2.jpg").unwrap();
    let mut pixels = scan.pixels().to_vec();
    let point = check_corners(&scan, Default::default()).detected[3].point;
    erase(&scan, &mut pixels, point);
    let erased = Gray::new(scan.width(), scan.height(), pixels).unwrap();
    assert_eq!(
        check_corners(&erased, Default::default()).status,
        SingleCornerMissing
    );
}

fn erase(scan: &Gray, pixels: &mut [u8], point: Point) {
    for y in point.y as usize - 35..point.y as usize + 35 {
        let offset = y * scan.width() + point.x as usize;
        pixels[offset - 35..offset + 35].fill(255);
    }
}

#[test]
fn calibrated_scan_with_interior_marks() {
    verify_erased_marks("tests/cases/1/data/1/2.jpg", true);
}

fn verify_erased_marks(path: &str, calibrate: bool) {
    let scan = Gray::open(path).unwrap();
    let mut options = CornerCheckOptions::default();
    let original = check_corners(&scan, options);
    assert_eq!(original.status, Ok);
    if calibrate {
        options.expected_span = original.span_w.zip(original.span_h);
    }
    let mut pixels = scan.pixels().to_vec();
    for i in [3, 0] {
        let point = original.detected[i].point;
        erase(&scan, &mut pixels, point);
        let erased = Gray::new(scan.width(), scan.height(), pixels.clone()).unwrap();
        let result = check_corners(&erased, options);
        if i == 3 {
            assert_eq!(result.status, SingleCornerMissing, "{result:?}");
            assert_eq!(result.missing_corners, [CornerSlot::BottomRight]);
            assert!(result.expected_missing[0].point.distance(point) < 10.);
        } else {
            assert_eq!(result.status, MultiCornerMissing, "{result:?}");
        }
    }
}

#[cfg(feature = "cli")]
#[test]
fn check_cli_reports_each_scan_and_read_errors() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_omr"))
        .args([
            "check",
            "tests/cases/1/data",
            "--only-dir",
            "1",
            "-j",
            "2",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(stdout.lines().count(), 2);
    for line in stdout.lines() {
        let result: omr::CornerCheckResult = serde_json::from_str(line).unwrap();
        assert_eq!(result.status, Ok);
    }
    let error = std::process::Command::new(env!("CARGO_BIN_EXE_omr"))
        .args(["check", "tests/cases/nonexistent.jpg", "--json"])
        .output()
        .unwrap();
    assert_eq!(error.status.code(), Some(1));
    let row: serde_json::Value = serde_json::from_slice(&error.stdout).unwrap();
    assert_eq!(row["status"], "error");
}

const MARKS: [(usize, usize); 4] = [(60, 60), (740, 60), (60, 540), (740, 540)];

fn sheet(erased: usize, fold: bool, interference: bool) -> Gray {
    let mut pixels = vec![255; 800 * 600];
    let mut paint = |x: usize, y: usize, value| {
        for row in y - 12..y + 12 {
            pixels[row * 800 + x - 12..row * 800 + x + 12].fill(value);
        }
    };
    for (x, y) in MARKS {
        paint(x, y, 0);
    }
    for &(x, y) in &MARKS[..erased] {
        paint(x, y, 255);
    }
    if interference {
        for y in [60, 540] {
            paint(145, y, 0);
        }
    }
    if fold {
        for y in 0..180 {
            pixels[y * 800..y * 800 + 180 - y].fill(0);
        }
    }
    Gray::new(800, 600, pixels).unwrap()
}

#[test]
fn complete_and_obscured_sheets() {
    let options = CornerCheckOptions::default();
    let complete = check_corners(&sheet(0, false, false), options);
    assert_eq!(complete.status, Ok);
    assert_eq!(complete.detected.len(), 4);
    for scan in [sheet(1, false, false), sheet(0, true, false)] {
        let r = check_corners(&scan, options);
        assert_eq!(r.status, SingleCornerMissing);
        assert_eq!(r.detected.len(), 3);
        assert_eq!(r.missing_corners, [CornerSlot::TopLeft]);
        assert_eq!(r.expected_missing, [complete.detected[0].clone()]);
        assert!(r.expected_missing[0].point.distance(Point::new(60., 60.)) < 0.01);
    }
    assert_eq!(
        check_corners(&sheet(2, false, false), options).status,
        MultiCornerMissing
    );
    for value in [0, 255] {
        let scan = Gray::new(800, 600, vec![value; 800 * 600]).unwrap();
        assert_eq!(check_corners(&scan, options).status, MultiCornerMissing);
    }
}

#[test]
fn expected_span_rejects_inner_rectangle_in_either_orientation() {
    let scan = sheet(1, false, true);
    assert_eq!(
        check_corners(&scan, CornerCheckOptions::default()).status,
        Ok
    );
    for span in [(680., 480.), (480., 680.)] {
        let r = check_corners(
            &scan,
            CornerCheckOptions {
                expected_span: Some(span),
                ..Default::default()
            },
        );
        assert_eq!(r.status, SingleCornerMissing);
        assert_eq!(r.missing_corners, [CornerSlot::TopLeft]);
    }
}
