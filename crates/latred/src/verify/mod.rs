//! An independent verifier of reduction results.
//!
//! [`verify`] checks that an output basis generates the same lattice as the input and reports how
//! well it satisfies the LLL conditions:
//!
//! - With a transformation **U** (output = **U** · input), the product is checked exactly by
//!   Freivalds' randomized test in big-integer arithmetic ([`transform_matches`]), and **U** is
//!   checked to be unimodular through its determinant modulo random primes
//!   ([`unimodular_sign`]).
//! - Without one, for a q-ary input as `latticegen` writes it, **U** is reconstructed exactly
//!   from the q-ary structure ([`qary_transform`]), which also checks that every output vector
//!   lies in the lattice. This is how the outputs of other tools, which do not return **U**, are
//!   verified.
//! - The LLL conditions are checked exactly by fraction-free Gram–Schmidt in small dimensions
//!   ([`lll_report_exact`]) and in double-double arithmetic above ([`lll_report`]).
//!
//! The determinant and Freivalds checks are randomized: a wrong result passes with a
//! probability that is negligible for the default numbers of trials and primes.

mod freivalds;
mod lll;
mod modp;
mod qary;

pub use freivalds::transform_matches;
pub use lll::{LllConditions, LllReport, lll_report, lll_report_exact};
pub use modp::{det_mod, unimodular_sign};
pub use qary::{QaryStructure, detect_qary, qary_transform};

use crate::stats::{Quality, quality};
use crate::{Error, IntMatrix, Result};

/// Options of [`verify`].
#[derive(Clone, Debug)]
pub struct VerifyOptions {
    /// The LLL conditions to report against.
    pub conditions: LllConditions,
    /// The number of Freivalds trials.
    pub trials: usize,
    /// The number of random primes for the determinant of **U**.
    pub primes: usize,
    /// The seed of the randomized checks.
    pub seed: u64,
    /// Up to this rank the LLL conditions are checked exactly, above in double-double.
    pub exact_up_to: usize,
}

impl Default for VerifyOptions {
    fn default() -> Self {
        VerifyOptions {
            conditions: LllConditions::default(),
            trials: 3,
            primes: 4,
            seed: 0x6c61_7472_6564,
            exact_up_to: 64,
        }
    }
}

/// Where the transformation **U** of a verified result came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransformSource {
    /// It was given with the result.
    Given,
    /// It was reconstructed from the q-ary structure of the input.
    Qary,
}

/// Whether the output generates the same lattice as the input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LatticeCheck {
    /// Same lattice: output = **U** · input with det **U** = `det_sign` (±1).
    Verified {
        /// Where **U** came from.
        via: TransformSource,
        /// The determinant of **U**.
        det_sign: i8,
    },
    /// Not the same lattice, or the transformation is wrong.
    Failed(String),
    /// No transformation was given and the input has no structure to reconstruct one from.
    Unknown,
}

impl LatticeCheck {
    /// Whether the check passed.
    pub fn is_verified(&self) -> bool {
        matches!(self, LatticeCheck::Verified { .. })
    }
}

/// The result of [`verify`].
#[derive(Clone, Debug)]
pub struct Verification {
    /// The lattice check.
    pub lattice: LatticeCheck,
    /// The LLL conditions of the output.
    pub lll: LllReport,
    /// The quality measures of the output.
    pub quality: Quality,
}

/// Verifies that `output` is a basis of the lattice of `input` and reports its LLL conditions and
/// quality. `transform` is the **U** with output = **U** · input, when the reduction returned one.
pub fn verify(
    input: &IntMatrix,
    output: &IntMatrix,
    transform: Option<&IntMatrix>,
    opts: &VerifyOptions,
) -> Result<Verification> {
    let (n, d) = (input.nrows(), input.ncols());
    if output.nrows() != n || output.ncols() != d {
        return Err(Error::Shape(format!(
            "input is {n} x {d}, output is {} x {}",
            output.nrows(),
            output.ncols()
        )));
    }
    if n == 0 {
        return Err(Error::Shape("empty basis".into()));
    }
    let lattice = match transform {
        Some(u) => {
            if u.nrows() != n || u.ncols() != n {
                return Err(Error::Shape(format!(
                    "U is {} x {}, expected {n} x {n}",
                    u.nrows(),
                    u.ncols()
                )));
            }
            if !transform_matches(input, output, u, opts.trials, opts.seed)? {
                LatticeCheck::Failed("output is not U times input".into())
            } else {
                check_unimodular(u, TransformSource::Given, opts)
            }
        }
        None => match detect_qary(input) {
            Some(q) => match qary_transform(input, output, &q) {
                Ok(u) => check_unimodular(&u, TransformSource::Qary, opts),
                Err(reason) => LatticeCheck::Failed(reason),
            },
            None => LatticeCheck::Unknown,
        },
    };
    let lll = if n <= opts.exact_up_to {
        lll_report_exact(output, &opts.conditions)?
    } else {
        lll_report(output, &opts.conditions)?
    };
    Ok(Verification {
        lattice,
        lll,
        quality: quality(output)?,
    })
}

fn check_unimodular(u: &IntMatrix, via: TransformSource, opts: &VerifyOptions) -> LatticeCheck {
    match unimodular_sign(u, opts.primes, opts.seed) {
        Some(det_sign) => LatticeCheck::Verified { via, det_sign },
        None => LatticeCheck::Failed("U is not unimodular".into()),
    }
}
