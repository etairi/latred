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
use latred::io::Basis;
use latred::lll::{
    DeepTest, GlobalStep, InputOrder, Lift, Params, Reduction, reduce_big_with, reduce_with,
};
use latred::stats::{Quality, log_potential, profile_big, quality, quality_big, rhf, slope};
use latred::verify::{
    LatticeCheck, LllConditions, LllReport, TransformSource, VerifyOptions, lll_report,
    lll_report_big, lll_report_exact, lll_report_exact_big, verify, verify_big,
};
use latred::{BigInt, BigMatrix, IntMatrix, generate, io};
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
    /// Segment size ℓ, or 0 to choose it from the dimension (64 below 512, 96 below 2048, 128 from
    /// there on, and again with 64 if that runs out of precision).
    #[arg(short = 'L', long, default_value_t = 0)]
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
    /// Keep the order of the input. By default a q-ary basis with its q-vectors last, as
    /// latticegen writes it, is reversed first, as BLASter does.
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
    /// Reduce by lifting from the start (see lll::reduce_big). By default, lifting runs when the
    /// reduction of the basis itself fails for lack of precision, and for bases with entries
    /// beyond 64 bits that are not q-ary.
    #[arg(long)]
    lift: bool,
    /// The bit length to which lifting scales the columns, at most 62, or 0 to choose it from
    /// the dimension.
    #[arg(long, default_value_t = 0)]
    lift_bits: u32,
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
        /// The modulus, of any size.
        q: BigInt,
        /// The seed.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Put the q-vectors first, as BLASter does after reading.
        #[arg(long)]
        reverse: bool,
    },
}

/// Reads a basis with entries of any size.
fn read_basis(path: &PathBuf) -> Result<Basis, String> {
    if path.as_os_str() == "-" {
        io::read_basis(std::io::stdin().lock()).map_err(|e| format!("standard input: {e}"))
    } else {
        io::read_basis_file(path).map_err(|e| format!("{}: {e}", path.display()))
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
        "error": if r.error.is_finite() { json!(r.error) } else { Value::Null },
        "certain": r.certain,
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

/// A basis that can be written in fplll's format.
trait Written {
    fn write_to<W: Write>(&self, w: W) -> std::io::Result<()>;
}

impl Written for IntMatrix {
    fn write_to<W: Write>(&self, w: W) -> std::io::Result<()> {
        io::write_matrix(w, self)
    }
}

impl Written for BigMatrix {
    fn write_to<W: Write>(&self, w: W) -> std::io::Result<()> {
        io::write_big_matrix(w, self)
    }
}

/// Writes `m` in fplll's format to `path`, or to standard output.
fn write_basis<M: Written>(path: Option<&PathBuf>, m: &M) -> Result<(), String> {
    let res = match path {
        Some(p) => File::create(p).and_then(|f| {
            let mut w = BufWriter::new(f);
            m.write_to(&mut w)?;
            w.flush()
        }),
        None => {
            let mut w = BufWriter::new(std::io::stdout().lock());
            m.write_to(&mut w).and_then(|()| w.flush())
        }
    };
    res.map_err(|e| match path {
        Some(p) => format!("{}: {e}", p.display()),
        None => format!("standard output: {e}"),
    })
}

fn run_lll(a: LllArgs) -> Result<(), String> {
    let b = read_basis(&a.input)?;
    let mut p = Params::default();
    p.lift_bits = a.lift_bits;
    if a.lift {
        p.lift = Lift::Always;
    }
    p.order = if a.no_reverse {
        InputOrder::AsGiven
    } else {
        InputOrder::Auto
    };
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
    let mut on_iteration = |it: &latred::lll::Iteration<'_>| {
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
    };
    // Bases that fit in 64 bits are reduced and written as such, unless the result does not fit:
    // then they are lifted from the start, which returns integers of any size.
    let red: Reduction<BigMatrix> = match b {
        Basis::Int(m) => match reduce_with(&m, &p, &mut on_iteration) {
            Ok(red) => {
                finish_lll(&a, &red, &red.basis, &red.transform, || {
                    latred::stats::profile(&red.basis)
                })?;
                return close_log(log, log_error);
            }
            Err(latred::Error::Overflow(_)) if p.lift != Lift::Never => {
                p.lift = Lift::Always;
                reduce_big_with(&BigMatrix::from(m), &p, &mut on_iteration)
                    .map_err(|e| e.to_string())?
            }
            Err(e) => return Err(e.to_string()),
        },
        Basis::Big(b) => reduce_big_with(&b, &p, &mut on_iteration).map_err(|e| e.to_string())?,
    };
    finish_lll(&a, &red, &red.basis, &red.transform, || {
        profile_big(&red.basis)
    })?;
    close_log(log, log_error)
}

/// Flushes the iteration log, or reports its first write error.
fn close_log(log: Option<BufWriter<File>>, error: Option<String>) -> Result<(), String> {
    if let Some(mut f) = log {
        f.flush().map_err(|e| e.to_string())?;
    }
    match error {
        Some(e) => Err(format!("log file: {e}")),
        None => Ok(()),
    }
}

/// Writes the output of `lll` and prints its profile and statistics.
fn finish_lll<M: Written, R>(
    a: &LllArgs,
    red: &Reduction<R>,
    basis: &M,
    transform: &M,
    profile: impl FnOnce() -> latred::Result<Vec<f64>>,
) -> Result<(), String> {
    write_basis(a.output.as_ref(), basis)?;
    if let Some(path) = &a.transform {
        write_basis(Some(path), transform)?;
    }
    if a.profile {
        let profile = profile().map_err(|e| e.to_string())?;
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
                "reversed": red.reversed,
                "segment": red.segment,
                "wide": red.wide,
                "lifts": red.lifts,
                "t_lift": s(t.lift),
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
            let c = cond.conditions();
            let exact = |n: usize| n <= cond.exact_up_to;
            let (rows, cols, q, r, p) = match read_basis(&file)? {
                Basis::Int(b) => (
                    b.nrows(),
                    b.ncols(),
                    quality(&b),
                    if exact(b.nrows()) {
                        lll_report_exact(&b, &c)
                    } else {
                        lll_report(&b, &c)
                    },
                    profile.then(|| latred::stats::profile(&b)),
                ),
                Basis::Big(b) => (
                    b.nrows(),
                    b.ncols(),
                    quality_big(&b),
                    if exact(b.nrows()) {
                        lll_report_exact_big(&b, &c)
                    } else {
                        lll_report_big(&b, &c)
                    },
                    profile.then(|| profile_big(&b)),
                ),
            };
            let (q, r) = (q.map_err(|e| e.to_string())?, r.map_err(|e| e.to_string())?);
            let mut out = json!({ "rows": rows, "cols": cols, "quality": quality_json(&q), "lll": lll_json(&r) });
            if let Some(p) = p {
                out["profile"] = json!(p.map_err(|e| e.to_string())?);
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
            let v = match (a, b, u) {
                (Basis::Int(a), Basis::Int(b), None) => verify(&a, &b, None, &opts),
                (Basis::Int(a), Basis::Int(b), Some(Basis::Int(u))) => {
                    verify(&a, &b, Some(&u), &opts)
                }
                (a, b, u) => verify_big(
                    &a.into_big(),
                    &b.into_big(),
                    u.map(Basis::into_big).as_ref(),
                    &opts,
                ),
            }
            .map_err(|e| e.to_string())?;
            let lattice = match &v.lattice {
                LatticeCheck::Verified { via, det_sign } => json!({
                    "verified": true,
                    "via": match via { TransformSource::Given => "transform", TransformSource::Qary => "qary" },
                    "det_u": det_sign,
                }),
                LatticeCheck::Failed(reason) => json!({ "verified": false, "reason": reason }),
                LatticeCheck::Unknown => json!({
                    "verified": Value::Null,
                    "reason": "no transform given, and the input is not q-ary or has entries beyond 64 bits",
                }),
            };
            let ok = v.lattice.is_verified()
                && match require {
                    Require::Lattice => true,
                    Require::Weak => v.lll.weakly_reduced && v.lll.certain,
                    Require::Lll => v.lll.lll_reduced() && v.lll.certain,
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
            if let Ok(q) = i64::try_from(&q) {
                let mut b = generate::qary(n, k, q, seed).map_err(|e| e.to_string())?;
                if reverse {
                    b.reverse_rows();
                }
                print!("{}", io::format_matrix(&b));
            } else {
                let mut b = generate::qary_big(n, k, &q, seed).map_err(|e| e.to_string())?;
                if reverse {
                    let rows: Vec<&[BigInt]> = (0..b.nrows()).rev().map(|i| b.row(i)).collect();
                    b = BigMatrix::from_rows(&rows).map_err(|e| e.to_string())?;
                }
                print!("{}", io::format_big_matrix(&b));
            }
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
