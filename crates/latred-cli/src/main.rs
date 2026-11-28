//! The `latred` command.
//!
//! Subcommands:
//! - `lll`: LLL reduction, with BLASter's segmented algorithm,
//! - `stats`: quality measures and LLL conditions of a basis,
//! - `verify`: whether an output basis generates the same lattice as an input and how reduced it
//!   is,
//! - `gen`: test bases.
//!
//! Results are printed as one line of JSON. Bases are read and written in fplll's format.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};
use latred::lll::{DeepTest, GlobalStep, Params, Reduction, reduce_with};
use latred::stats::{Quality, log_potential, quality, rhf, slope};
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
    /// Slack t for rounding in the reduction: δ is relaxed to δ(1 − t) and η to η + t.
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

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Global {
    /// Seysen's reduction.
    Seysen,
    /// Size reduction.
    Size,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Deep {
    /// Insert when δ‖b_i*‖² > ‖π_i(b_k)‖², as in the BLASter paper.
    Strict,
    /// Insert when ‖π_i(b_k)‖² ≤ δ‖b_i*‖², as in the BLASter code.
    NonStrict,
}

#[derive(clap::Args)]
struct LllArgs {
    /// The basis file, or - for standard input.
    #[arg(default_value = "-")]
    input: PathBuf,
    /// Write the reduced basis to this file instead of standard output.
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Also write the transformation U, with output = U · input.
    #[arg(long)]
    transform: Option<PathBuf>,
    /// Lovász parameter δ.
    #[arg(long, default_value_t = 0.99)]
    delta: f64,
    /// Segment size ℓ.
    #[arg(short = 'L', long, default_value_t = 64)]
    segment: usize,
    /// Depth of deep insertions in the segments, 0 for LLL.
    #[arg(short, long, default_value_t = 0)]
    depth: usize,
    /// Number of threads, 0 for one per core.
    #[arg(short = 'j', long, default_value_t = 0)]
    threads: usize,
    /// Threads of the QR decompositions and the global step's matrix products, 0 for all.
    #[arg(long, default_value_t = 1)]
    linalg_threads: usize,
    /// The global step of each iteration.
    #[arg(long, value_enum, default_value_t = Global::Seysen)]
    global: Global,
    /// The test for deep insertions.
    #[arg(long, value_enum, default_value_t = Deep::Strict)]
    deep_test: Deep,
    /// Skip the final size reduction: the output then satisfies Lovász' condition but may not be
    /// size-reduced.
    #[arg(long)]
    weak: bool,
    /// Keep the order of the input. By default a basis whose last row has a single nonzero entry,
    /// a q-ary basis with its q-vectors last, is reversed first, as BLASter does.
    #[arg(long)]
    no_reverse: bool,
    /// Write one CSV line per iteration: iteration, wall time, rhf, slope, potential.
    #[arg(long)]
    log: Option<PathBuf>,
    /// Print the number of iterations and where the time went, as JSON on standard error.
    #[arg(short, long)]
    verbose: bool,
    /// Print the profile lg ‖b_i*‖ of the output, its slope and its root Hermite factor, as JSON
    /// on standard error.
    #[arg(short, long)]
    profile: bool,
}

#[derive(Subcommand)]
enum Command {
    /// LLL-reduce a basis with BLASter's segmented algorithm.
    Lll(LllArgs),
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
        io::read_matrix(std::io::stdin().lock()).map_err(|e| format!("standard input: {e}"))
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

/// Writes `m` in fplll's format to `path`, or to standard output.
fn write_basis(path: Option<&PathBuf>, m: &IntMatrix) -> Result<(), String> {
    let res = match path {
        Some(p) => File::create(p).and_then(|f| {
            let mut w = BufWriter::new(f);
            io::write_matrix(&mut w, m)?;
            w.flush()
        }),
        None => {
            let mut w = BufWriter::new(std::io::stdout().lock());
            io::write_matrix(&mut w, m).and_then(|()| w.flush())
        }
    };
    res.map_err(|e| match path {
        Some(p) => format!("{}: {e}", p.display()),
        None => format!("standard output: {e}"),
    })
}

fn run_lll(a: LllArgs) -> Result<(), String> {
    let mut b = read_basis(&a.input)?;
    let n = b.nrows();
    let reverse = !a.no_reverse && n > 1 && b.row(n - 1).iter().filter(|&&x| x != 0).count() == 1;
    if reverse {
        b.reverse_rows();
    }
    let mut p = Params::default();
    p.delta = a.delta;
    p.segment = a.segment;
    p.depth = a.depth;
    p.threads = a.threads;
    p.linalg_threads = a.linalg_threads;
    p.global_step = match a.global {
        Global::Seysen => GlobalStep::Seysen,
        Global::Size => GlobalStep::SizeReduction,
    };
    p.deep_test = match a.deep_test {
        Deep::Strict => DeepTest::Strict,
        Deep::NonStrict => DeepTest::NonStrict,
    };
    p.size_reduce_output = !a.weak;
    p.transform = a.transform.is_some();
    let mut log = match &a.log {
        Some(path) => {
            let mut f =
                BufWriter::new(File::create(path).map_err(|e| format!("{}: {e}", path.display()))?);
            writeln!(f, "it,walltime,rhf,slope,potential,note").map_err(|e| e.to_string())?;
            Some(f)
        }
        None => None,
    };
    let note = if a.depth == 0 {
        "LLL".to_string()
    } else {
        format!("DeepLLL-{}", a.depth)
    };
    let mut log_error = None;
    let red: Reduction = reduce_with(&b, &p, |it| {
        if let Some(f) = log.as_mut() {
            let line = writeln!(
                f,
                "{:4},{:.6},{:8.6},{:9.6},{:9.3},{note}",
                it.index,
                it.elapsed.as_secs_f64(),
                rhf(it.profile),
                slope(it.profile),
                log_potential(it.profile)
            );
            if let Err(e) = line {
                log_error.get_or_insert(e.to_string());
            }
        }
    })
    .map_err(|e| e.to_string())?;
    if let Some(mut f) = log {
        f.flush().map_err(|e| e.to_string())?;
    }
    if let Some(e) = log_error {
        return Err(format!("log file: {e}"));
    }
    write_basis(a.output.as_ref(), &red.basis)?;
    if let Some(path) = &a.transform {
        // The reduction ran on the reversed basis P B, so U P is the transformation of B.
        let mut u = red.transform.clone();
        if reverse {
            for i in 0..n {
                u.row_mut(i).reverse();
            }
        }
        write_basis(Some(path), &u)?;
    }
    if a.profile {
        let profile = latred::stats::profile(&red.basis).map_err(|e| e.to_string())?;
        eprintln!(
            "{}",
            json!({ "profile": profile, "slope": slope(&profile), "rhf": rhf(&profile) })
        );
    }
    if a.verbose {
        let t = &red.timings;
        let s = |d: std::time::Duration| d.as_secs_f64();
        eprintln!(
            "{}",
            json!({
                "iterations": red.iterations,
                "threads": red.threads,
                "linalg_threads": a.linalg_threads,
                "reversed": reverse,
                "t_qr": s(t.qr),
                "t_lll": s(t.local + t.local_update),
                "t_local": s(t.local),
                "t_local_update": s(t.local_update),
                "t_seysen": s(t.global),
                "t_matmul": s(t.global_update),
                "t_finish": s(t.finish),
                "t_total": s(t.total),
            })
        );
    }
    Ok(())
}

fn run(cli: Cli) -> Result<(Value, bool), String> {
    match cli.command {
        Command::Lll(args) => {
            run_lll(args)?;
            Ok((Value::Null, true))
        }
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
