//! An independent verifier of reduction results.
//!
//! [`verify`] checks that an output basis $`\mathbf{B}'`$ generates the same lattice as the input
//! basis $`\mathbf{B}`$, that is, $`\mathbf{B}' = \mathbf{U}\mathbf{B}`$ for an integer matrix
//! $`\mathbf{U}`$ with $`\det \mathbf{U} = \pm 1`$, and reports how well $`\mathbf{B}'`$ satisfies
//! the LLL conditions:
//!
//! - With a transformation $`\mathbf{U}`$ given, the product is checked by Freivalds' randomized
//!   test in exact big-integer arithmetic ([`transform_matches`]), and $`\mathbf{U}`$ is checked to
//!   be unimodular through its determinant modulo random primes ([`unimodular_sign`]).
//! - Without one, for a q-ary input as `latticegen` writes it, $`\mathbf{U}`$ is reconstructed
//!   exactly from the q-ary structure ([`qary_transform`]), which also checks that every output
//!   vector lies in the lattice. This is how the benchmark harness verifies the outputs of other
//!   tools.
//! - The LLL conditions are checked exactly by fraction-free Gram–Schmidt in small dimensions
//!   ([`lll_report_exact`]) and in double-double arithmetic above ([`lll_report`]).
//!
//! The determinant and Freivalds checks are randomized, with error probabilities given in the
//! documentation of [`transform_matches`] and [`unimodular_sign`]. They are deterministic for a
//! given seed, so these probabilities hold for results that do not depend on the seed: the checks
//! catch wrong results, not a basis crafted with knowledge of the seed.

mod freivalds;
mod lll;
pub(crate) mod modp;
mod qary;

pub use freivalds::{transform_matches, transform_matches_big};
pub use lll::{
    LllConditions, LllReport, lll_report, lll_report_big, lll_report_exact, lll_report_exact_big,
};
pub use modp::{det_mod, unimodular_sign, unimodular_sign_big};
pub use qary::{QaryStructure, detect_qary, qary_transform};

use crate::stats::{Quality, quality, quality_big};
use crate::{BigMatrix, Error, IntMatrix, Result};

/// Options of [`verify`].
#[derive(Clone, Debug)]
pub struct VerifyOptions {
    /// The LLL conditions to report against.
    pub conditions: LllConditions,
    /// The number of Freivalds trials.
    pub trials: usize,
    /// The number of random primes for the determinant of $`\mathbf{U}`$.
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

/// Where the transformation $`\mathbf{U}`$ of a verified result came from.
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
    /// Same lattice: $`\mathbf{B}' = \mathbf{U}\mathbf{B}`$ with $`\det \mathbf{U}`$ = `det_sign`,
    /// which is 1 or −1.
    Verified {
        /// Where $`\mathbf{U}`$ came from.
        via: TransformSource,
        /// The determinant of $`\mathbf{U}`$.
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
/// quality. `transform` is the matrix $`\mathbf{U}`$ with $`\mathbf{B}' = \mathbf{U}\mathbf{B}`$ for
/// the `input` $`\mathbf{B}`$ and the `output` $`\mathbf{B}'`$, when the reduction returned one.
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

/// [`verify`] for bases with entries of any size. Bases and a transformation that fit in 64 bits
/// are verified by [`verify`]. Otherwise the lattice check needs the transformation, and without
/// one it is [`LatticeCheck::Unknown`].
pub fn verify_big(
    input: &BigMatrix,
    output: &BigMatrix,
    transform: Option<&BigMatrix>,
    opts: &VerifyOptions,
) -> Result<Verification> {
    if let (Some(a), Some(b)) = (input.to_int_matrix(), output.to_int_matrix()) {
        match transform.map(BigMatrix::to_int_matrix) {
            None => return verify(&a, &b, None, opts),
            Some(Some(u)) => return verify(&a, &b, Some(&u), opts),
            Some(None) => {}
        }
    }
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
            if !transform_matches_big(input, output, u, opts.trials, opts.seed)? {
                LatticeCheck::Failed("output is not U times input".into())
            } else {
                match unimodular_sign_big(u, opts.primes, opts.seed) {
                    Some(det_sign) => LatticeCheck::Verified {
                        via: TransformSource::Given,
                        det_sign,
                    },
                    None => LatticeCheck::Failed("U is not unimodular".into()),
                }
            }
        }
        None => LatticeCheck::Unknown,
    };
    let lll = if n <= opts.exact_up_to {
        lll_report_exact_big(output, &opts.conditions)?
    } else {
        lll_report_big(output, &opts.conditions)?
    };
    Ok(Verification {
        lattice,
        lll,
        quality: quality_big(output)?,
    })
}

fn check_unimodular(u: &IntMatrix, via: TransformSource, opts: &VerifyOptions) -> LatticeCheck {
    match unimodular_sign(u, opts.primes, opts.seed) {
        Some(det_sign) => LatticeCheck::Verified { via, det_sign },
        None => LatticeCheck::Failed("U is not unimodular".into()),
    }
}
