//! Unified command-line interface for OMR recognition, rectification,
//! snapshot management, and benchmarking.

mod batch;
mod bench;
mod check;
mod common;
mod crop;
mod scan;
mod snapshot;

use clap::{Parser, Subcommand};
use std::process::ExitCode;

#[derive(Parser)]
#[command(
    name = "omr",
    version,
    about = "OMR answer-sheet recognition, rectification, and tooling"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Recognise, annotate, and/or rectify a single scan against a template.
    Scan(scan::Args),
    /// Recognise and/or rectify every scan in a directory in parallel.
    Batch(batch::Args),
    /// Template-free automatic four-corner black-mark deskew and crop.
    Crop(crop::Args),
    #[command(about = "Check corner marks without a template on one scan or a directory")]
    Check(check::Args),
    /// Regenerate regression test snapshots and previews.
    Snapshot(snapshot::Args),
    /// Run the recognition timing benchmark on a test corpus.
    Bench(bench::Args),
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result: Result<ExitCode, Box<dyn std::error::Error>> = match cli.command {
        Command::Check(args) => check::run(args),
        Command::Scan(args) => scan::run(args).map(|()| ExitCode::SUCCESS),
        Command::Batch(args) => batch::run(args).map(|failed| {
            if failed == 0 {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }),
        Command::Crop(args) => crop::run(args).map(|failed| {
            if failed == 0 {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }),
        Command::Snapshot(args) => snapshot::run(args).map(|()| ExitCode::SUCCESS),
        Command::Bench(args) => bench::run(args).map(|()| ExitCode::SUCCESS),
    };

    match result {
        Ok(code) => code,
        Err(error) => {
            eprintln!("omr: {error}");
            ExitCode::FAILURE
        }
    }
}
