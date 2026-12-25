use super::common::{collect, finish_progress, render_progress};
use omr::{
    check_corner_candidates, extract_corner_candidates, CornerCandidates, CornerCheckOptions,
    CornerCheckResult, CornerCheckStatus, Gray,
};
use rayon::prelude::*;
use serde_json::json;
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Mutex,
};
use std::time::Instant;

#[derive(clap::Args)]
pub struct Args {
    /// Scan file or directory to search recursively.
    input: PathBuf,
    /// Only include scans from directories with this name.
    #[arg(long, value_name = "name")]
    only_dir: Option<String>,
    /// Expected horizontal and vertical mark spans in pixels, in either orientation.
    #[arg(long,value_name="W,H",value_parser=parse_span)]
    expected_span: Option<(f64, f64)>,
    /// Allowed relative deviation from each expected span.
    #[arg(long,default_value_t=0.08,value_parser=ratio)]
    tolerance: f64,
    /// Minimum fraction of each image dimension spanned without calibration.
    #[arg(long,default_value_t=0.45,value_parser=ratio)]
    min_span_ratio: f64,
    /// Disable median span calibration for directories.
    #[arg(long)]
    no_auto_calibrate: bool,
    /// Number of parallel workers.
    #[arg(short, long)]
    jobs: Option<std::num::NonZeroUsize>,
    /// Print one JSON object per scan.
    #[arg(long)]
    json: bool,
}

fn ratio(s: &str) -> Result<f64, String> {
    s.parse::<f64>()
        .ok()
        .filter(|v| (0.0..=1.0).contains(v))
        .ok_or_else(|| "expected a ratio between 0 and 1".into())
}

fn parse_span(s: &str) -> Result<(f64, f64), String> {
    let (w, h) = s.split_once(',').ok_or("expected W,H")?;
    let parse = |v: &str| {
        v.trim()
            .parse::<f64>()
            .ok()
            .filter(|x| x.is_finite() && *x > 0.0)
            .ok_or("expected a positive pixel span")
    };
    Ok((parse(w)?, parse(h)?))
}

type Reading = omr::Result<CornerCheckResult>;

fn inspect(
    paths: &[PathBuf],
    options: CornerCheckOptions,
    progress: bool,
    cache: bool,
) -> (Vec<Reading>, Vec<Option<CornerCandidates>>) {
    let started = Instant::now();
    let lock = Mutex::new(());
    let done = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    let readings = paths
        .par_iter()
        .map(|path| {
            let mut cached = None;
            let reading = Gray::open(path).map(|scan| {
                let candidates = extract_corner_candidates(&scan);
                let result = check_corner_candidates(&candidates, options);
                if cache {
                    cached = Some(candidates);
                }
                result
            });
            if progress {
                if !is_ok(&reading) {
                    failed.fetch_add(1, Ordering::Relaxed);
                }
                render_progress(
                    done.fetch_add(1, Ordering::Relaxed) + 1,
                    paths.len(),
                    failed.load(Ordering::Relaxed),
                    started,
                    &lock,
                );
            }
            (reading, cached)
        })
        .unzip();
    if progress {
        finish_progress(&lock);
    }
    readings
}

fn is_ok(reading: &Reading) -> bool {
    reading
        .as_ref()
        .is_ok_and(|r| r.status == CornerCheckStatus::Ok)
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    (values[(values.len() - 1) / 2] + values[values.len() / 2]) * 0.5
}

fn calibrate(readings: &[Reading]) -> Option<(f64, f64)> {
    let (mut short, mut long): (Vec<_>, Vec<_>) = readings
        .iter()
        .filter(|r| is_ok(r))
        .filter_map(|r| {
            let r = r.as_ref().ok()?;
            let (w, h) = (r.span_w?, r.span_h?);
            Some((w.min(h), w.max(h)))
        })
        .unzip();
    if short.is_empty() {
        return None;
    }
    Some((median(&mut short), median(&mut long)))
}

pub fn run(args: Args) -> Result<std::process::ExitCode, Box<dyn std::error::Error>> {
    let started = Instant::now();
    let directory = args.input.is_dir();
    let mut paths = Vec::new();
    if directory {
        collect(&args.input, args.only_dir.as_deref(), false, &mut paths);
        paths.sort();
        if paths.is_empty() {
            return Err("no scans found".into());
        }
    } else {
        paths.push(args.input);
    }
    if let Some(n) = args.jobs {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n.get())
            .build_global()?;
    }
    let mut options = CornerCheckOptions {
        expected_span: args.expected_span,
        span_tolerance: args.tolerance,
        min_span_ratio: args.min_span_ratio,
    };
    let progress = directory && !args.json;
    let auto = directory && !args.no_auto_calibrate && options.expected_span.is_none();
    let (mut readings, cached) = inspect(&paths, options, progress, auto);
    if auto {
        if let Some(span) = calibrate(&readings) {
            options.expected_span = Some(span);
            readings
                .par_iter_mut()
                .zip(cached)
                .for_each(|(reading, candidates)| {
                    if let Some(candidates) = candidates {
                        *reading = Ok(check_corner_candidates(&candidates, options));
                    }
                });
        }
    }
    for (path, reading) in paths.iter().zip(&readings) {
        let path = path.display().to_string();
        if args.json {
            let mut row = match reading {
                Ok(r) => serde_json::to_value(r)?,
                Err(e) => json!({"status":"error","error":e.to_string()}),
            };
            row["path"] = json!(path);
            println!("{row}");
        } else {
            match reading {
                Ok(r) => {
                    let status = serde_json::to_value(r.status)?;
                    print!("{path}: {}", status.as_str().unwrap_or_default());
                    if let Some(mark) = r.expected_missing.first() {
                        let slot = serde_json::to_value(mark.slot)?;
                        print!(
                            " {} ({:.1}, {:.1})",
                            slot.as_str().unwrap_or_default(),
                            mark.point.x,
                            mark.point.y
                        );
                    }
                    println!();
                }
                Err(e) => eprintln!("{path}: {e}"),
            }
        }
    }
    let ok = readings.iter().filter(|r| is_ok(r)).count();
    if directory {
        let errors = readings.iter().filter(|r| r.is_err()).count();
        let total = readings.len();
        let missing = total - ok - errors;
        eprintln!(
            "{total} scans: {ok} ok, {missing} missing, {errors} errors ({:.2}s)",
            started.elapsed().as_secs_f64()
        );
    }
    Ok(if ok == readings.len() {
        std::process::ExitCode::SUCCESS
    } else {
        std::process::ExitCode::FAILURE
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibration_ignores_failed_scans_and_normalizes_rotation() {
        let reading = |w, h| {
            std::result::Result::Ok(CornerCheckResult {
                status: CornerCheckStatus::Ok,
                span_w: Some(w),
                span_h: Some(h),
                candidates_count: 4,
                detected: vec![],
                missing_corners: vec![],
                expected_missing: vec![],
            })
        };
        let readings = [
            reading(600., 900.),
            reading(902., 602.),
            reading(590., 450.),
            Err(omr::Error::Image("invalid".into())),
        ];
        assert_eq!(calibrate(&readings), Some((600., 900.)));
    }
}
