//! Reduces a basis with the exact reference LLL of [`latred::reference`], Cohen's integral LLL
//! with $`\delta = 99/100`$, and writes the result in fplll's text format.
//!
//! ```sh
//! cargo run --release -p latred --example reference_lll -- INPUT OUTPUT [INPUT OUTPUT ...]
//! ```
//!
//! `tools/crosscheck/crosscheck.py reference` compares its results with NTL's exact LLL, which
//! implements the same algorithm.

use std::fs::File;
use std::io::BufWriter;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || !args.len().is_multiple_of(2) {
        eprintln!("usage: reference_lll INPUT OUTPUT [INPUT OUTPUT ...]");
        return ExitCode::from(2);
    }
    for pair in args.chunks(2) {
        let result = latred::io::read_matrix_file(&pair[0])
            .and_then(|b| latred::reference::lll(&b, 99, 100))
            .map_err(|e| e.to_string())
            .and_then(|(basis, _)| {
                let file = File::create(&pair[1]).map_err(|e| e.to_string())?;
                latred::io::write_matrix(BufWriter::new(file), &basis).map_err(|e| e.to_string())
            });
        if let Err(e) = result {
            eprintln!("reference_lll: {}: {e}", pair[0]);
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}
