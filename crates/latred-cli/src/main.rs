//! The `latred` command.
//!
//! Subcommands:
//! - `stats`: quality measures and LLL conditions of a basis,
//! - `verify`: whether an output basis generates the same lattice as an input and how reduced it
//!   is,
//! - `gen`: test bases.
//!
//! Results are printed as one line of JSON. Bases are read and written in fplll's format.

use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};
use latred::stats::{Quality, quality};
use latred::verify::{
    LatticeCheck, LllConditions, LllReport, TransformSource, VerifyOptions, lll_report,
    lll_report_exact, verify,
};
use latred::{IntMatrix, generate, io};
use serde_json::{Value, json};

#[derive(Parser)]
#[command(name = "latred", version, about = "Lattice basis reduction tools")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(clap::Args, Clone, Copy)]
struct ConditionArgs {
    /// Lovász parameter δ.
    #[arg(long, default_value_t = 0.99)]
    delta: f64,
    /// Size-reduction bound η.
    #[arg(long, default_value_t = 0.51)]
    eta: f64,
    /// Relative slack on δ and η for rounding in the reduction.
    #[arg(long, default_value_t = 1e-9)]
    tolerance: f64,
    /// Check the LLL conditions exactly up to this rank, in double-double above.
    #[arg(long, default_value_t = 64)]
    exact_up_to: usize,
}

impl ConditionArgs {
    fn conditions(&self) -> LllConditions {
        LllConditions {
            delta: self.delta,
            eta: self.eta,
            tolerance: self.tolerance,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Require {
    /// Only the lattice check.
    Lattice,
    /// The lattice check and Lovász' condition.
    Weak,
    /// The lattice check and both LLL conditions.
    Lll,
}

#[derive(Subcommand)]
enum Command {
    /// Quality measures and LLL conditions of a basis.
    Stats {
        /// The basis file, or - for standard input.
        file: PathBuf,
        #[command(flatten)]
        cond: ConditionArgs,
        /// Also print the profile, lg ‖b_i*‖ for every i.
        #[arg(long)]
        profile: bool,
    },
    /// Check that an output basis generates the lattice of an input basis.
    Verify {
        /// The input basis.
        #[arg(long)]
        input: PathBuf,
        /// The output basis.
        #[arg(long)]
        output: PathBuf,
        /// The transformation U with output = U · input, if known. Without it, q-ary inputs are
        /// checked by reconstructing U.
        #[arg(long)]
        transform: Option<PathBuf>,
        #[command(flatten)]
        cond: ConditionArgs,
        /// Number of Freivalds trials.
        #[arg(long, default_value_t = 3)]
        trials: usize,
        /// Number of random primes for det U.
        #[arg(long, default_value_t = 4)]
        primes: usize,
        /// Seed of the randomized checks.
        #[arg(long, default_value_t = 0x6c61_7472_6564)]
        seed: u64,
        /// What must hold for exit status 0.
        #[arg(long, value_enum, default_value_t = Require::Lattice)]
        require: Require,
    },
    /// Generate a test basis.
    Gen {
        #[command(subcommand)]
        kind: GenKind,
    },
}

#[derive(Subcommand)]
enum GenKind {
    /// A q-ary basis in the layout of `latticegen q n k q q` (q-vectors last).
    Qary {
        /// The rank.
        n: usize,
        /// The number of q-vectors.
        k: usize,
        /// The modulus.
        q: i64,
        /// The seed.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Put the q-vectors first, as BLASter does after reading.
        #[arg(long)]
        reverse: bool,
    },
}

fn read_basis(path: &PathBuf) -> Result<IntMatrix, String> {
    if path.as_os_str() == "-" {
        let mut text = String::new();
        std::io::stdin()
            .read_to_string(&mut text)
            .map_err(|e| e.to_string())?;
        io::parse_matrix(&text).map_err(|e| format!("standard input: {e}"))
    } else {
        io::read_matrix_file(path).map_err(|e| format!("{}: {e}", path.display()))
    }
}

fn lll_json(r: &LllReport) -> Value {
    json!({
        "lll_reduced": r.lll_reduced(),
        "size_reduced": r.size_reduced,
        "weakly_reduced": r.weakly_reduced,
        "max_mu": r.max_mu,
        "min_lovasz": if r.min_lovasz.is_finite() { json!(r.min_lovasz) } else { Value::Null },
        "lovasz_index": r.lovasz_index,
        "exact": r.exact,
    })
}

fn quality_json(q: &Quality) -> Value {
    json!({
        "n": q.n,
        "log2_b1": q.log2_b1,
        "slope": q.slope,
        "rhf": q.rhf,
        "log_potential": q.log_potential,
        "log2_det": q.log2_det,
    })
}

fn run(cli: Cli) -> Result<(Value, bool), String> {
    match cli.command {
        Command::Stats {
            file,
            cond,
            profile,
        } => {
            let b = read_basis(&file)?;
            let q = quality(&b).map_err(|e| e.to_string())?;
            let r = if b.nrows() <= cond.exact_up_to {
                lll_report_exact(&b, &cond.conditions())
            } else {
                lll_report(&b, &cond.conditions())
            }
            .map_err(|e| e.to_string())?;
            let mut out = json!({ "rows": b.nrows(), "cols": b.ncols(), "quality": quality_json(&q), "lll": lll_json(&r) });
            if profile {
                out["profile"] = json!(latred::stats::profile(&b).map_err(|e| e.to_string())?);
            }
            Ok((out, true))
        }
        Command::Verify {
            input,
            output,
            transform,
            cond,
            trials,
            primes,
            seed,
            require,
        } => {
            let a = read_basis(&input)?;
            let b = read_basis(&output)?;
            let u = transform.as_ref().map(read_basis).transpose()?;
            let opts = VerifyOptions {
                conditions: cond.conditions(),
                trials,
                primes,
                seed,
                exact_up_to: cond.exact_up_to,
            };
            let v = verify(&a, &b, u.as_ref(), &opts).map_err(|e| e.to_string())?;
            let lattice = match &v.lattice {
                LatticeCheck::Verified { via, det_sign } => json!({
                    "verified": true,
                    "via": match via { TransformSource::Given => "transform", TransformSource::Qary => "qary" },
                    "det_u": det_sign,
                }),
                LatticeCheck::Failed(reason) => json!({ "verified": false, "reason": reason }),
                LatticeCheck::Unknown => {
                    json!({ "verified": Value::Null, "reason": "no transform given and the input is not q-ary" })
                }
            };
            let ok = v.lattice.is_verified()
                && match require {
                    Require::Lattice => true,
                    Require::Weak => v.lll.weakly_reduced,
                    Require::Lll => v.lll.lll_reduced(),
                };
            Ok((
                json!({ "lattice": lattice, "lll": lll_json(&v.lll), "quality": quality_json(&v.quality), "ok": ok }),
                ok,
            ))
        }
        Command::Gen {
            kind:
                GenKind::Qary {
                    n,
                    k,
                    q,
                    seed,
                    reverse,
                },
        } => {
            let mut b = generate::qary(n, k, q, seed).map_err(|e| e.to_string())?;
            if reverse {
                b.reverse_rows();
            }
            print!("{}", io::format_matrix(&b));
            Ok((Value::Null, true))
        }
    }
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok((Value::Null, _)) => ExitCode::SUCCESS,
        Ok((out, ok)) => {
            println!("{out}");
            if ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Err(e) => {
            eprintln!("latred: {e}");
            ExitCode::from(2)
        }
    }
}
