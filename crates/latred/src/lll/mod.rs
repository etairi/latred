//! LLL reduction with the segmented algorithm of BLASter \[DPS25\].
//!
//! [`reduce`] returns a $`\delta`$-LLL-reduced basis of the lattice of its input, together with
//! the unimodular transformation $`\mathbf{U}`$ such that the output is $`\mathbf{U}\mathbf{B}`$,
//! or an error. Each iteration \[DPS25, Alg. 2\]
//!
//! 1. computes the R-factor of the basis with a QR decomposition in double precision,
//! 2. splits the basis into segments of $`\ell`$ consecutive vectors, starting at $`\ell/2`$ in odd
//!    iterations and at 0 in even ones, and LLL-reduces (or deep-LLL-reduces) the segments in
//!    parallel on their blocks of the R-factor \[DPS25, Algs. 3 and 4\],
//! 3. applies the segments' integer transformations to the basis and to the R-factor,
//! 4. reduces the R-factor globally with Seysen's reduction \[Sey93, KEF21\] or with size
//!    reduction \[DPS25, App. A\], and applies the transformation to the basis,
//! 5. and stops when Lovász' condition holds at every index.
//!
//! Step 3 differs from \[DPS25\] and BLASter, which compute the R-factor again with a second QR
//! decomposition. After the local step, the basis vectors can be long compared with their
//! Gram–Schmidt norms, and a QR decomposition in double precision then loses most of the accuracy
//! of the small ones: on q-ary bases of dimension 512 to 1024 with a 30-bit modulus, some came out
//! wrong by more than their own size. The R-factor $`\mathbf{R}\mathbf{V}^T`$ of the transformed
//! basis, block upper triangular with one block per segment, is instead brought back to triangular
//! form by a QR decomposition of each diagonal block, which is cheaper and keeps the accuracy of the
//! R-factor it starts from.
//!
//! A q-ary basis with its q-vectors last, as fplll's `latticegen` writes it, is reversed before
//! the reduction, as BLASter reverses it ([`InputOrder`]). Leading vectors that are multiples of
//! distinct coordinate vectors, such as the q-vectors of a reversed q-ary basis, stay out of the
//! QR decompositions and the global step for as long as the local steps leave them unchanged:
//! their Gram–Schmidt vectors are coordinate vectors, so the other vectors are reduced against
//! them coordinate by coordinate. The transformation of a square q-ary basis is computed once,
//! from the reduced basis, instead of in every iteration.
//!
//! Seysen's reduction leaves the basis $`\delta`$-weakly LLL-reduced, that is, Lovász' condition
//! holds, but not necessarily size-reduced. By default, a final size reduction then makes it
//! $`\delta`$-LLL-reduced. Size reduction does not change the superdiagonal of the R-factor that
//! Seysen's reduction produces \[DPS25, Remark 2\], so Lovász' condition still holds. The result is
//! checked again before it is returned.
//!
//! Every update of the basis and of $`\mathbf{U}`$ is exact. The reduction runs in 64-bit integers
//! with R-factors in double precision, which limits the bases it can reduce, as for BLASter
//! \[DPS25, Sec. 5.4\]. Integer overflow, non-finite values, rounding coefficients beyond
//! $`2^{53}`$ and lack of progress end it, and it is repeated with more: smaller segments, 128-bit
//! integers with double-double R-factors and 128-bit global transformations where those are
//! needed, and lifting (see [`reduce`]). An error is returned only when every attempt fails.
//!
//! The code follows BLASter at commit `a3ce954`, by Léo Ducas, Ludo Pulles and Marc Stevens, under
//! the MIT license.
//!
//! # Example
//!
//! ```
//! use latred::lll::{Params, reduce};
//! use latred::verify::{VerifyOptions, verify};
//!
//! // A q-ary basis of dimension 64, reduced with deep insertions of depth 4.
//! let b = latred::generate::qary(64, 32, 257, 1)?;
//! let mut params = Params::default();
//! params.depth = 4;
//! let red = reduce(&b, &params)?;
//! assert_eq!(red.transform.mul(&b)?, red.basis);
//! // The independent verifier confirms the lattice and the LLL conditions.
//! let v = verify(&b, &red.basis, Some(&red.transform), &VerifyOptions::default())?;
//! assert!(v.lattice.is_verified() && v.lll.lll_reduced());
//! # Ok::<(), latred::Error>(())
//! ```
//!
//! # References
//!
//! - \[DPS25\] L. Ducas, L. N. Pulles, M. Stevens. Towards a Modern LLL Implementation.
//!   ASIACRYPT 2025. <https://eprint.iacr.org/2025/774>
//! - \[KEF21\] P. Kirchner, T. Espitau, P.-A. Fouque. Towards Faster Polynomial-Time Lattice
//!   Reduction. CRYPTO 2021. <https://doi.org/10.1007/978-3-030-84245-1_26>
//! - \[Sey93\] M. Seysen. Simultaneous Reduction of a Lattice Basis and its Reciprocal Basis.
//!   Combinatorica 13(3), 1993. <https://doi.org/10.1007/BF01202355>

#[cfg(test)]
mod bench;
pub(crate) mod dense;
mod fixed;
mod global;
mod lift;
mod local;
mod propagate;
mod qary;
mod qr;
mod solve;

use std::time::{Duration, Instant};

use faer::{Mat, Par};
use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{Signed, ToPrimitive, Zero};
use rayon::prelude::*;

use crate::intmul::{Int, Shape};
use crate::rng::Rng;
use crate::stats::{log_potential, profile_from_diagonal};
use crate::verify::modp::{random_prime, rank_mod};
use crate::verify::{QaryStructure, detect_qary};
use crate::{BigMatrix, Error, IntMatrix, Result, intmul};
pub use lift::{reduce_big, reduce_big_with};
pub use local::DeepTest;
use local::{KernelError, Segment};

/// The segment size of \[DPS25\], and the one that [`Params::segment`] 0 falls back to.
const SMALL_SEGMENT: usize = 64;

/// The segment size that [`Params::segment`] 0 chooses for `n` vectors: 64 below 512, 96 below
/// 2048 and 128 from there on. On q-ary bases of dimension 512 to 2048 with a 30-bit modulus,
/// larger segments needed about half as many iterations, were 1.2 to 2.3 times faster for LLL and
/// about 1.5 times for deep-LLL, and reduced every basis tried; below 512 vectors they were
/// slower.
fn auto_segment(n: usize) -> usize {
    match n {
        0..512 => SMALL_SEGMENT,
        512..2048 => 96,
        _ => 128,
    }
}

/// The size-reduction bound that the final check accepts, $`\eta = 0.51`$ as in fplll.
const ETA: f64 = 0.51;

/// The largest relative rounding error, as [`qr::error_bound`] estimates it, of the R-factor
/// that the final check decides on before it is computed in double-double instead, $`2^{-20}`$.
const FINAL_TOLERANCE: f64 = 9.5367431640625e-7;

/// The ratio of the unit roundoffs of double-double and double precision, $`2^{-52}`$, by which
/// [`qr::error_bound`] scales for an R-factor computed in double-double.
const DD_RATIO: f64 = 2.220446049250313e-16;

/// The bound on the rounding errors of a double R-factor beyond which the careful attempt of a
/// 128-bit reduction computes it in double-double, $`2^{-10}`$, see [`Driver::careful`].
const CAREFUL_TOLERANCE: f64 = 0.0009765625;

/// The cap on the segments' transformations in 128-bit reductions, $`2^{30}`$, see
/// [`Segment::cap`]. A segment's transformation times the long vectors of the basis gives the
/// global step coefficients up to about the cap times the old ones. With $`2^{50}`$, q-ary bases
/// with 50-bit moduli at n = 128 needed coefficients beyond $`2^{62}`$; with $`2^{30}`$ they are
/// reduced in 66 iterations, and with $`2^{20}`$ in 117.
const WIDE_CAP: f64 = 1_073_741_824.0;
/// Consecutive iterations without a decrease of the potential, nor of the largest bit length of
/// the entries in 128-bit reductions, after which [`reduce`] fails.
const MAX_STALLED: usize = 4;
/// The primes that tell a dependent basis from one beyond double precision: rank deficient
/// modulo all of them, an independent basis has a maximal minor divisible by all of them.
const RANK_PRIMES: usize = 4;
const RANK_SEED: u64 = 0x7261_6e6b;

/// The global step of each iteration, difference D4 between \[DPS25\] and the BLASter code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum GlobalStep {
    /// Seysen's reduction \[Sey93, KEF21\], as in \[DPS25, Alg. 2\] and BLASter's command-line tool.
    #[default]
    Seysen,
    /// Size reduction with matrix operations \[DPS25, App. A\], the default of BLASter's
    /// `reduce()` function.
    SizeReduction,
}

/// The order in which [`reduce`] takes the basis vectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum InputOrder {
    /// Reverse a q-ary basis whose vectors $`q\,\mathbf{e}_j`$ come after all the others, the
    /// layout of fplll's `latticegen` and of [`generate::qary`](crate::generate::qary), as
    /// BLASter does ([`detect_qary`] tells the structure). In the given order, the Gram–Schmidt
    /// norms of such a basis rise from 1 to $`q`$, and the reduction needs more precision: at
    /// dimension 1024 with a 30-bit modulus, every basis tried failed in that order. Other bases
    /// keep their order.
    #[default]
    Auto,
    /// Keep the given order.
    AsGiven,
}

/// The parameters of [`reduce`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Params {
    /// The factor $`\delta \in (1/4, 1)`$ of Lovász' condition. Default 0.99.
    pub delta: f64,
    /// The segment size $`\ell \ge 2`$, or 0 (the default) to choose it from the number $`n`$
    /// of vectors: 64, as in \[DPS25\], for $`n < 512`$, 96 for $`n < 2048`$ and 128 from there
    /// on. Larger segments need fewer iterations and more precision: with the choice left to
    /// [`reduce`], a reduction with the larger segments that fails for lack of precision is
    /// repeated with 64.
    pub segment: usize,
    /// The depth of deep insertions in the segments, or 0 for LLL. \[DPS25\] uses 4.
    pub depth: usize,
    /// The number of threads, or 0 for the current rayon thread pool. Default 0.
    pub threads: usize,
    /// The number of threads of the dense linear algebra (QR decompositions, and the products
    /// and triangular solves of the global step), at most `threads`, or 0 for all of them.
    /// Default 1, as BLASter's benchmarks run their BLAS library: on a busy machine, more
    /// threads made the QR decompositions several times slower. The segments and the integer
    /// products always use all threads.
    pub linalg_threads: usize,
    /// The global step. Default [`GlobalStep::Seysen`].
    pub global_step: GlobalStep,
    /// The test for deep insertions. Default [`DeepTest::Strict`].
    pub deep_test: DeepTest,
    /// Whether to size-reduce the output, so that it is $`\delta`$-LLL-reduced and not only
    /// $`\delta`$-weakly LLL-reduced. Default `true`.
    pub size_reduce_output: bool,
    /// Whether to compute the transformation $`\mathbf{U}`$. Default `true`. Without it, the
    /// reduction skips all updates of $`\mathbf{U}`$, up to half of its integer products, and
    /// [`Reduction::transform`] is the empty $`0 \times 0`$ matrix.
    pub transform: bool,
    /// The largest number of iterations before [`reduce`] fails. Default 100,000.
    pub max_iterations: usize,
    /// The order of the input vectors. Default [`InputOrder::Auto`].
    pub order: InputOrder,
    /// When to reduce by lifting, see [`reduce_big`]. Default [`Lift::Auto`].
    pub lift: Lift,
    /// The bit length to which lifting scales the columns of the basis, at most 62, or 0 (the
    /// default) to choose it from the number of vectors, see [`reduce_big`].
    pub lift_bits: u32,
}

/// When [`reduce`] and [`reduce_big`] reduce by lifting, see [`reduce_big`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Lift {
    /// When the reduction of the basis itself fails for lack of precision or of 128-bit
    /// integers, and from the start for a basis with entries beyond 64 bits that is not q-ary.
    #[default]
    Auto,
    /// From the start.
    Always,
    /// Never: the errors of the reduction of the basis itself are returned, and a basis with
    /// entries beyond 64 bits that is not q-ary fails with [`Error::Overflow`].
    Never,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            delta: 0.99,
            segment: 0,
            depth: 0,
            threads: 0,
            linalg_threads: 1,
            global_step: GlobalStep::Seysen,
            deep_test: DeepTest::Strict,
            size_reduce_output: true,
            transform: true,
            max_iterations: 100_000,
            order: InputOrder::Auto,
            lift: Lift::Auto,
            lift_bits: 0,
        }
    }
}

/// Where the time of a reduction went.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Timings {
    /// The QR decompositions of the iterations.
    pub qr: Duration,
    /// The local reductions of the segments.
    pub local: Duration,
    /// The updates of the basis and of $`\mathbf{U}`$ with the segments' transformations.
    pub local_update: Duration,
    /// Seysen's reduction or size reduction of the global R-factor.
    pub global: Duration,
    /// The updates of the basis and of $`\mathbf{U}`$ with the global step's transformation.
    pub global_update: Duration,
    /// The final size reduction and its check, QR decompositions included.
    pub finish: Duration,
    /// The lifting steps of [`reduce_big`] outside their reductions: scaling the basis and
    /// applying their transformations.
    pub lift: Duration,
    /// The whole reduction.
    pub total: Duration,
}

impl Timings {
    /// Adds the times of `other` to these, except the total.
    fn add(&mut self, other: &Timings) {
        self.qr += other.qr;
        self.local += other.local;
        self.local_update += other.local_update;
        self.global += other.global;
        self.global_update += other.global_update;
        self.finish += other.finish;
        self.lift += other.lift;
    }
}

/// The state after an iteration, for [`reduce_with`].
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Iteration<'a> {
    /// The number of the iteration, from 1.
    pub index: usize,
    /// The time since the start of the reduction.
    pub elapsed: Duration,
    /// The profile $`(\lg \|\mathbf{b}_i^*\|)_i`$ after the iteration.
    pub profile: &'a [f64],
}

/// The result of [`reduce`], and with [`BigMatrix`] of [`reduce_big`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Reduction<M = IntMatrix> {
    /// The reduced basis $`\mathbf{U}\mathbf{B}`$, whose rows are the basis vectors.
    pub basis: M,
    /// The unimodular transformation $`\mathbf{U}`$, or the empty $`0 \times 0`$ matrix when
    /// [`Params::transform`] is `false`.
    pub transform: M,
    /// The number of iterations.
    pub iterations: usize,
    /// The number of threads that the reduction ran on.
    pub threads: usize,
    /// Whether the reduction reversed the input, see [`InputOrder::Auto`]. The transformation
    /// refers to the input as given either way.
    pub reversed: bool,
    /// The segment size that the reduction used, see [`Params::segment`].
    pub segment: usize,
    /// Whether the reduction ran with 128-bit integers because 64-bit ones overflowed. The input
    /// and the output of [`reduce`] fit in 64 bits either way.
    pub wide: bool,
    /// The number of lifting steps of [`reduce_big`], 0 for [`reduce`].
    pub lifts: usize,
    /// Where the time went.
    pub timings: Timings,
}

impl Reduction {
    /// The same result with [`BigMatrix`] entries.
    pub fn into_big(self) -> Reduction<BigMatrix> {
        Reduction {
            basis: BigMatrix::from(self.basis),
            transform: BigMatrix::from(self.transform),
            iterations: self.iterations,
            threads: self.threads,
            reversed: self.reversed,
            segment: self.segment,
            wide: self.wide,
            lifts: self.lifts,
            timings: self.timings,
        }
    }
}

/// LLL-reduces the basis whose rows are `b`, see the [module documentation](self).
///
/// Fails with [`Error::NotFullRank`] when the rows are linearly dependent, [`Error::Overflow`]
/// when an entry of the output does not fit in 64 bits or an integer of the reduction does not
/// fit in 128 bits, and [`Error::Precision`] when double precision does not suffice. A reduction
/// whose 64-bit integers overflow is repeated with 128-bit ones, see [`Reduction::wide`]. One
/// that fails with [`Error::Precision`] or [`Error::Overflow`] is repeated by lifting, as
/// [`reduce_big`] lifts, unless [`Params::lift`] is [`Lift::Never`], and the error of the first
/// attempt is returned if that fails too.
pub fn reduce(b: &IntMatrix, params: &Params) -> Result<Reduction> {
    reduce_with(b, params, |_| {})
}

/// [`reduce`], calling `on_iteration` after every iteration. When the reduction is repeated with
/// smaller segments (see [`Params::segment`]) or with 128-bit integers (see
/// [`Reduction::wide`]), the iterations of the earlier attempts are reported too, and the
/// numbering starts again at 1.
pub fn reduce_with<F>(b: &IntMatrix, params: &Params, mut on_iteration: F) -> Result<Reduction>
where
    F: FnMut(&Iteration<'_>) + Send,
{
    check_params(params)?;
    if b.nrows() > b.ncols() {
        return Err(Error::NotFullRank);
    }
    in_pool(params.threads, || {
        lift::reduce_int(b, params, &mut on_iteration)
    })
}

/// Runs `f` in a thread pool of `threads` threads, or in the current one for 0.
fn in_pool<T: Send>(threads: usize, f: impl FnOnce() -> Result<T> + Send) -> Result<T> {
    if threads == 0 {
        return f();
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| Error::Io(format!("cannot start {threads} threads: {e}")))?
        .install(f)
}

/// Whether [`InputOrder::Auto`] reverses the basis with the q-ary structure `s`: its q-vectors
/// are its last rows.
fn reverses(s: &QaryStructure) -> bool {
    let (n, k) = (s.identity.len() + s.qcols.len(), s.qcols.len());
    n > 1 && k < n && s.qcols.iter().all(|&(_, row)| row >= n - k)
}

/// [`reduce_with`] in the current thread pool: reverses the input if [`Params::order`] says so,
/// and computes the transformation of a square q-ary basis once at the end.
fn reduce_ordered(
    b: &IntMatrix,
    params: &Params,
    on_iteration: &mut dyn FnMut(&Iteration<'_>),
) -> Result<Reduction> {
    reduce_ordered_with(b, params, on_iteration, false)
}

/// [`reduce_ordered`], or with `fixed_only` only its last resort: one careful 128-bit attempt
/// with the fallbacks beyond double-double (see `Driver::with_fixed`), for bases on which every
/// other attempt, lifting included, failed.
fn reduce_ordered_with(
    b: &IntMatrix,
    params: &Params,
    on_iteration: &mut dyn FnMut(&Iteration<'_>),
    fixed_only: bool,
) -> Result<Reduction> {
    let qary = detect_qary(b);
    let reverse = params.order == InputOrder::Auto && qary.as_ref().is_some_and(reverses);
    let reversed;
    let input = if reverse {
        let mut r = b.clone();
        r.reverse_rows();
        reversed = r;
        &reversed
    } else {
        b
    };
    let qary = qary.filter(|_| params.transform);
    let mut inner = params.clone();
    inner.transform = params.transform && qary.is_none();
    let n = b.nrows();
    inner.segment = match params.segment {
        0 => auto_segment(n),
        l => l,
    };
    let start = Instant::now();
    let (mut wide, mut careful, mut attempts) = (fixed_only, fixed_only, 0);
    let mut red = loop {
        attempts += 1;
        if fixed_only {
            // Where its entries outgrow 128 bits, as those of q-ary bases of dimension 1024 with
            // 61- and 62-bit moduli did, again in 256-bit integers.
            let res = Driver::<i128>::new(input, &inner, true)
                .with_fixed()
                .run(on_iteration);
            break match res {
                Err(Error::Overflow(_)) => {
                    Driver::<crate::i256::I256>::new(input, &inner, true).run(on_iteration)?
                }
                res => res?,
            };
        }
        let res = if wide {
            Driver::<i128>::new(input, &inner, careful).run(on_iteration)
        } else {
            Driver::<i64>::new(input, &inner, false).run(on_iteration)
        };
        match res {
            // A 64-bit integer overflowed: again with 128-bit ones.
            Err(Error::Overflow(_)) if !wide => wide = true,
            // A 128-bit reduction ran out of precision, or the 64-bit transformation of its
            // global step overflowed: again with double-double R-factors wherever the double ones
            // may be inaccurate, see `Driver::careful`.
            Err(Error::Precision(_) | Error::Overflow(_)) if wide && !careful => careful = true,
            // The larger segments ran out of precision: again with the segments of [DPS25].
            Err(Error::Precision(_)) if params.segment == 0 && inner.segment != SMALL_SEGMENT => {
                inner.segment = SMALL_SEGMENT;
            }
            // A 64-bit reduction ran out of precision: again with 128-bit integers, whose global
            // steps take coefficients up to 2^62 instead of 2^53.
            Err(Error::Precision(_)) if !wide => wide = true,
            res => break res?,
        }
    };
    if attempts > 1 {
        // The total time includes the earlier attempts.
        red.timings.total = start.elapsed();
    }
    red.reversed = reverse;
    if let Some(s) = &qary {
        let t = Instant::now();
        red.transform = qary::transform(b, &red.basis, s)?;
        red.timings.finish += t.elapsed();
        red.timings.total += t.elapsed();
    } else if reverse && params.transform {
        // The reduction ran on the reversed basis P B, so U P is the transformation of B.
        let n = b.nrows();
        for i in 0..n {
            red.transform.row_mut(i).reverse();
        }
    }
    Ok(red)
}

/// Reduces the basis with the row-major n × d 128-bit `entries`, in 128-bit integers and with
/// the same attempts as [`reduce_ordered`] after an overflow, in the given order.
fn reduce_wide<I: Int>(
    entries: Vec<I>,
    n: usize,
    d: usize,
    params: &Params,
    on_iteration: &mut dyn FnMut(&Iteration<'_>),
) -> Result<Raw<I>> {
    reduce_wide_with(entries, n, d, params, on_iteration, false)
}

/// [`reduce_wide`], or with `fixed_only` only one careful attempt with the fallbacks beyond
/// double-double, as [`reduce_ordered_with`].
fn reduce_wide_with<I: Int>(
    entries: Vec<I>,
    n: usize,
    d: usize,
    params: &Params,
    on_iteration: &mut dyn FnMut(&Iteration<'_>),
    fixed_only: bool,
) -> Result<Raw<I>> {
    let mut inner = params.clone();
    inner.segment = match params.segment {
        0 => auto_segment(n),
        l => l,
    };
    let start = Instant::now();
    let (mut careful, mut attempts) = (false, 0);
    let mut raw = loop {
        attempts += 1;
        let driver =
            Driver::<I>::from_entries(entries.clone(), n, d, &inner, careful || fixed_only);
        if fixed_only {
            break match driver.with_fixed().run_raw(on_iteration) {
                Err(Error::Overflow(_)) if I::BITS <= 128 => {
                    wider_raw(&entries, n, d, &inner, on_iteration)?
                }
                res => res?,
            };
        }
        match driver.run_raw(on_iteration) {
            // As in `reduce_ordered`: out of precision, or the 64-bit transformation of a global
            // step overflowed, so again with double-double R-factors wherever the double ones may
            // be inaccurate.
            Err(Error::Precision(_) | Error::Overflow(_)) if !careful => careful = true,
            Err(Error::Precision(_)) if params.segment == 0 && inner.segment != SMALL_SEGMENT => {
                inner.segment = SMALL_SEGMENT;
            }
            res => break res?,
        }
    };
    if attempts > 1 {
        raw.timings.total = start.elapsed();
    }
    Ok(raw)
}

/// The reduction of the row-major n × d `entries` in 256-bit integers with the fixed-point
/// fallbacks, its output back in the integers `I`.
fn wider_raw<I: Int>(
    entries: &[I],
    n: usize,
    d: usize,
    params: &Params,
    on_iteration: &mut dyn FnMut(&Iteration<'_>),
) -> Result<Raw<I>> {
    use crate::i256::I256;
    let wide = entries
        .iter()
        .map(|&x| I256::from_big(&x.to_big()).expect("128-bit entries fit in 256 bits"))
        .collect();
    let raw = Driver::<I256>::from_entries(wide, n, d, params, true).run_raw(on_iteration)?;
    let narrow = |v: Vec<I256>, what: &str| -> Result<Vec<I>> {
        v.into_iter()
            .map(|x| I::from_big(&x.to_big()).ok_or_else(|| intmul::overflow(what)))
            .collect()
    };
    Ok(Raw {
        basis: narrow(raw.basis, "an entry of the reduced basis")?,
        transform: narrow(raw.transform, "an entry of the transformation")?,
        iterations: raw.iterations,
        segment: raw.segment,
        timings: raw.timings,
    })
}

fn check_params(p: &Params) -> Result<()> {
    let bad = |m: String| Err(Error::Shape(m));
    if !(p.delta > 0.25 && p.delta < 1.0) {
        return bad(format!("delta = {} is not in (1/4, 1)", p.delta));
    }
    if p.segment == 1 {
        return bad("segment size 1 is below 2".into());
    }
    if p.max_iterations == 0 {
        return bad("at most 0 iterations".into());
    }
    if p.lift_bits > 62 {
        return bad(format!("lift_bits = {} is above 62", p.lift_bits));
    }
    Ok(())
}

/// The state of one reduction, with the basis and $`\mathbf{U}`$ in the integers `I` (64 or 128
/// bits).
struct Driver<'p, I: Int> {
    p: &'p Params,
    n: usize,
    d: usize,
    /// Row-major n × d.
    basis: Vec<I>,
    /// Row-major n × n.
    transform: Vec<I>,
    scratch_basis: Vec<I>,
    scratch_transform: Vec<I>,
    /// The R-factor, column-major n × n.
    r: Mat<f64>,
    /// The global transformation, column-major n × n, upper unitriangular.
    w: Vec<i64>,
    /// The same in 128-bit integers, for the global steps of a 128-bit reduction whose
    /// coefficients exceed $`2^{62}`$ (see [`Driver::global_step_wide`]). Empty until one occurs.
    w_wide: Vec<i128>,
    /// The reduction ranges of the global step's order, and that order.
    block_ranges: (usize, global::Ranges),
    qr: qr::Qr,
    segments: Vec<Segment>,
    par: Par,
    timings: Timings,
    start: Instant,
    /// The first `head` vectors are $`c_i \mathbf{e}_i`$ in the coordinates of `basis` and have
    /// not changed since the start, see [`detect_head`].
    head: usize,
    /// The permutation of the coordinates that made them so: coordinate `perm[c]` of the input
    /// is coordinate `c` of `basis`. Empty when the head is empty.
    perm: Vec<usize>,
    /// Whether the next QR decomposition of a 128-bit reduction is in double-double, after an
    /// iteration without progress.
    precise: bool,
    /// Whether every QR decomposition of a 128-bit reduction whose rounding errors may exceed
    /// $`2^{-10}`$ (see [`qr::error_bound`]) is in double-double, in the attempt after one that
    /// ran out of precision. That bound is pessimistic: on q-ary bases of dimension 512 with
    /// 46-bit moduli it exceeded 1 in most iterations, and double precision succeeded there four
    /// times faster. Where it did not, as with 58-bit moduli, the vectors
    /// grew until the coefficients of the global step left their range.
    careful: bool,
    /// The precision in bits of the last R-factor: 53 in double, 106 in double-double, more in
    /// fixed point (see [`qr::r_factor_precise`]).
    precision: u32,
    /// The precision that the next fixed-point R-factor of a 256-bit reduction starts from.
    ladder_start: u32,
    /// Whether the reduction has the fallbacks beyond double-double (see `with_fixed`): always
    /// in 256-bit integers, and in the last attempt of a 128-bit reduction.
    fixed: bool,
    /// Whether the last global step ended with an exact size reduction and a fresh decomposition
    /// of the basis it left, so that the next local step needs none. Seysen's step leaves no such
    /// R-factor: it updates the one it ran on in double precision.
    fresh_after_global: bool,
}

/// Runs `f` and adds its time to `slot`.
fn timed<T>(slot: &mut Duration, f: impl FnOnce() -> T) -> T {
    let t = Instant::now();
    let out = f();
    *slot += t.elapsed();
    out
}

fn identity<T: Copy + Default>(n: usize, one: T) -> Vec<T> {
    let mut m = vec![T::default(); n * n];
    for i in 0..n {
        m[i * n + i] = one;
    }
    m
}

/// The output of a [`Driver`] in its own integers, see [`Driver::finish_raw`].
pub(super) struct Raw<I> {
    /// Row-major n × d.
    basis: Vec<I>,
    /// Row-major n × n, or empty without [`Params::transform`].
    transform: Vec<I>,
    iterations: usize,
    segment: usize,
    timings: Timings,
}

impl<'p, I: Int> Driver<'p, I> {
    /// With the fallbacks beyond double-double that 256-bit reductions always have: the
    /// precision ladder of fixed-point R-factors after a failed rank check, exact size
    /// reductions where Seysen's step fails, segments that stop at coefficients beyond
    /// $`2^{53}`$, and the fixed-point pass of the final check.
    fn with_fixed(mut self) -> Self {
        self.fixed = true;
        self
    }

    fn new(b: &IntMatrix, p: &'p Params, careful: bool) -> Self {
        let entries = b.as_slice().iter().map(|&x| I::from_i64(x)).collect();
        Self::from_entries(entries, b.nrows(), b.ncols(), p, careful)
    }

    /// The driver of the basis with the row-major n × d `entries`.
    fn from_entries(entries: Vec<I>, n: usize, d: usize, p: &'p Params, careful: bool) -> Self {
        let all = rayon::current_num_threads();
        let par = match p.linalg_threads {
            0 => Par::rayon(all),
            t => Par::rayon(t.min(all)),
        };
        Driver {
            p,
            n,
            d,
            basis: entries,
            transform: if p.transform {
                identity(n, I::from_i64(1))
            } else {
                Vec::new()
            },
            scratch_basis: vec![I::default(); n * d],
            scratch_transform: if p.transform {
                vec![I::default(); n * n]
            } else {
                Vec::new()
            },
            r: Mat::zeros(n, n),
            // n more entries, so that the view of the block from (h, h) on, w[h n + h..], has room
            // for its n - h columns of n entries each.
            w: {
                let mut w = identity(n, 1i64);
                w.resize(n * n + n, 0);
                w
            },
            w_wide: Vec::new(),
            block_ranges: (n, global::reduction_ranges(n)),
            qr: qr::Qr::new(n, d, par),
            segments: Vec::new(),
            par,
            timings: Timings::default(),
            start: Instant::now(),
            head: 0,
            perm: Vec::new(),
            precise: false,
            careful,
            precision: 53,
            ladder_start: 106,
            fixed: I::BITS > 128,
            fresh_after_global: false,
        }
        .with_head()
    }

    /// Finds the head (see [`detect_head`]) and permutes the coordinates of the basis so that its
    /// vectors are multiples of the first coordinate vectors.
    fn with_head(mut self) -> Self {
        let (head, perm) = detect_head(&self.basis, self.n, self.d);
        if head == 0 {
            return self;
        }
        let d = self.d;
        let mut row = vec![I::default(); d];
        for b in self.basis.chunks_mut(d) {
            for (c, &from) in perm.iter().enumerate() {
                row[c] = b[from];
            }
            b.copy_from_slice(&row);
        }
        self.head = head;
        self.perm = perm;
        self
    }

    fn run(self, on_iteration: &mut dyn FnMut(&Iteration<'_>)) -> Result<Reduction> {
        let (n, d, transform) = (self.n, self.d, self.p.transform);
        let wide = I::BITS > 64;
        let raw = self.run_raw(on_iteration)?;
        let narrow = |v: Vec<I>, what: &str| -> Result<Vec<i64>> {
            v.into_iter()
                .map(|x| {
                    x.try_to_i128()
                        .and_then(|v| i64::try_from(v).ok())
                        .ok_or_else(|| intmul::overflow(what))
                })
                .collect()
        };
        let basis = narrow(raw.basis, "an entry of the reduced basis")?;
        let transform = if transform {
            let u = narrow(raw.transform, "an entry of the transformation")?;
            IntMatrix::from_vec(n, n, u).expect("n x n entries")
        } else {
            IntMatrix::zeros(0, 0)
        };
        Ok(Reduction {
            basis: IntMatrix::from_vec(n, d, basis).expect("n x d entries"),
            transform,
            iterations: raw.iterations,
            threads: rayon::current_num_threads(),
            reversed: false,
            segment: raw.segment,
            wide,
            lifts: 0,
            timings: raw.timings,
        })
    }

    /// The reduction, with its output in the integers `I`.
    fn run_raw(mut self, on_iteration: &mut dyn FnMut(&Iteration<'_>)) -> Result<Raw<I>> {
        let n = self.n;
        if n >= 2 {
            self.qr_step()?;
            // At the precision of the R-factor with the fallbacks beyond double-double, in
            // double precision otherwise, as before them.
            let precision = if self.fixed { self.precision } else { 53 };
            match self.check_rank(precision) {
                // With those fallbacks, a basis that double precision cannot tell apart gets
                // R-factors from the precision ladder (see `qr_step`).
                Err(Error::Precision(_)) if self.fixed => {
                    self.precise = true;
                    self.r_factor_dd()?;
                    self.check_rank(self.precision)?;
                }
                res => res?,
            }
            let iterations = self.iterate(on_iteration)?;
            return Ok(self.finish_raw(iterations));
        }
        if n == 1 && self.basis.iter().all(|&x| x == I::default()) {
            return Err(Error::NotFullRank);
        }
        Ok(self.finish_raw(0))
    }

    /// Undoes the permutation of the coordinates and returns the result.
    fn finish_raw(mut self, iterations: usize) -> Raw<I> {
        if !self.perm.is_empty() {
            let d = self.d;
            let mut row = vec![I::default(); d];
            for b in self.basis.chunks_mut(d) {
                for (c, &to) in self.perm.iter().enumerate() {
                    row[to] = b[c];
                }
                b.copy_from_slice(&row);
            }
        }
        self.timings.total = self.start.elapsed();
        Raw {
            basis: self.basis,
            transform: self.transform,
            iterations,
            segment: self.p.segment,
            timings: self.timings,
        }
    }

    /// The bound on the rounding coefficients of the global step, see [`global::WIDE`].
    fn coefficient_bound() -> f64 {
        if I::BITS > 64 {
            global::WIDE
        } else {
            global::EXACT
        }
    }

    /// The cap on the entries of the segments' transformations, see [`Segment::cap`]: none for
    /// 64-bit integers, [`WIDE_CAP`] for 128-bit ones.
    fn transformation_cap() -> f64 {
        if I::BITS > 64 {
            WIDE_CAP
        } else {
            f64::INFINITY
        }
    }

    fn qr_step(&mut self) -> Result<()> {
        let Driver {
            qr,
            basis,
            r,
            timings,
            head,
            n,
            d,
            precise,
            careful,
            precision,
            ladder_start,
            fixed,
            ..
        } = self;
        timed(&mut timings.qr, || {
            qr.r_factor_skip(basis, *head, r)?;
            *precision = 53;
            // 128-bit reductions meet vectors far longer than their Gram-Schmidt norms, whose
            // decomposition in double precision can have few correct digits. After an iteration
            // without progress, and in the careful attempt wherever the error bound allows it,
            // their local steps decide on a double-double one.
            if I::BITS > 64
                && (*precise
                    || (*careful && qr::error_bound(basis, *n, *d, *head, r) > CAREFUL_TOLERANCE))
            {
                *precision = if *fixed {
                    let (used, next) =
                        qr::r_factor_precise(basis, *n, *d, *head, r, *ladder_start)?;
                    *ladder_start = next;
                    used
                } else {
                    qr::r_factor_dd(basis, *n, *d, *head, r)?;
                    106
                };
            }
            Ok(())
        })
    }

    /// The largest bit length of the entries of the basis, a measure of the progress of 128-bit
    /// reductions, whose iterations can shorten the vectors without changing the potential.
    fn entry_bits(&self) -> u32 {
        self.basis.iter().map(|x| x.bits()).max().unwrap_or(0)
    }

    /// Rejects bases with a Gram–Schmidt norm within rounding errors of zero, with the criterion
    /// of [`gso::r_factor`](crate::gso::r_factor). Such a basis is linearly dependent, or
    /// independent but beyond double precision: its rank modulo random primes tells which, as a
    /// full rank modulo one prime proves independence.
    ///
    /// The head is extracted exactly, and the decomposition factors only the coordinates after it,
    /// so the rounding errors of a row are measured against the norm of those coordinates. For a
    /// q-ary basis with its q-vectors first, that is the norm of a coordinate vector, whereas the
    /// whole row has norm about $`q\sqrt{n/6}`$.
    fn check_rank(&self, precision: u32) -> Result<()> {
        let eps = if precision <= 53 {
            f64::EPSILON
        } else {
            f64::from(2 - precision as i32).exp2()
        };
        let (n, d, h) = (self.n, self.d, self.head);
        let degenerate = (h..n).any(|i| {
            let row = &self.basis[i * d + h..(i + 1) * d];
            let norm = row
                .iter()
                .map(|&x| x.to_f64() * x.to_f64())
                .sum::<f64>()
                .sqrt();
            self.r[(i, i)] <= 16.0 * n as f64 * eps * norm
        });
        if !degenerate {
            return Ok(());
        }
        // The ranks modulo primes below 2^31, of the entries reduced modulo each.
        let mut rng = Rng::new(RANK_SEED);
        for _ in 0..RANK_PRIMES {
            let p = random_prime(&mut rng);
            let entries = self.basis.iter().map(|x| x.rem_u64(p) as i64).collect();
            let b = IntMatrix::from_vec(n, d, entries).expect("n x d entries");
            if rank_mod(&b, p) == n {
                return Err(Error::Precision(
                    "the basis vectors are linearly independent, but too close to dependent \
                     for double precision"
                        .into(),
                ));
            }
        }
        Err(Error::NotFullRank)
    }

    /// The iterations of \[DPS25, Alg. 2\], until the basis passes the final check. Returns their
    /// number.
    fn iterate(&mut self, on_iteration: &mut dyn FnMut(&Iteration<'_>)) -> Result<usize> {
        let n = self.n;
        let ell = self.p.segment.min(n);
        let (mut offset, mut fresh_r) = (0, true);
        let (mut potential, mut stalled, mut max_bits) = (f64::INFINITY, 0, u32::MAX);
        for index in 1..=self.p.max_iterations {
            if !fresh_r {
                self.qr_step()?;
            }
            self.fresh_after_global = false;
            offset = if offset == 0 { ell / 2 } else { 0 };
            let changed = self.local_step(offset, ell)?;
            if changed {
                self.update_r_after_local(offset, ell)?;
            }
            self.global_step()?;
            fresh_r = self.fixed && self.fresh_after_global;
            let profile = profile_from_diagonal((0..n).map(|i| self.r[(i, i)]));
            on_iteration(&Iteration {
                index,
                elapsed: self.start.elapsed(),
                profile: &profile,
            });
            if global::is_weakly_reduced(self.r.as_ref(), self.p.delta) {
                if !self.p.size_reduce_output {
                    return Ok(index);
                }
                if self.final_step()? {
                    return Ok(index);
                }
                // Rounding broke a condition. The basis is unchanged, and the next iteration
                // starts with a new QR decomposition.
            }
            let next = log_potential(&profile);
            // The potential decreases with every swap and deep insertion, by at least
            // lg(1/delta)/2 for a swap, and stays the same otherwise. In 128-bit reductions, an
            // iteration whose segments stopped at the cap can shorten the vectors instead.
            let bits = if I::BITS > 64 { self.entry_bits() } else { 0 };
            if !potential.is_finite()
                || next < potential - 1e-12 * potential.abs()
                || bits < max_bits
            {
                (potential, stalled, max_bits) = (next, 0, bits);
                self.precise = false;
            } else {
                stalled += 1;
                self.precise = I::BITS > 64;
                if stalled >= MAX_STALLED {
                    return Err(Error::Precision(format!(
                        "no progress in {MAX_STALLED} iterations, at iteration {index}"
                    )));
                }
            }
        }
        Err(Error::Precision(format!(
            "the basis is not reduced after {} iterations",
            self.p.max_iterations
        )))
    }

    /// Reduces the segments starting at `offset` in parallel and applies their transformations.
    /// Returns whether the basis changed.
    fn local_step(&mut self, offset: usize, ell: usize) -> Result<bool> {
        let (n, d) = (self.n, self.d);
        let count = (n - offset).div_ceil(ell);
        if self.segments.len() < count {
            self.segments.resize_with(count, Segment::default);
        }
        let Driver {
            r,
            segments,
            timings,
            p,
            fixed,
            ..
        } = self;
        let (segments, fixed) = (&mut segments[..count], *fixed);
        let r = &*r;
        #[cfg(test)]
        local::LOCAL_STEP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        timed(&mut timings.local, || {
            segments
                .par_iter_mut()
                .enumerate()
                .try_for_each(|(s, seg)| {
                    let a = offset + s * ell;
                    let w = ell.min(n - a);
                    seg.reset(w);
                    seg.cap = Self::transformation_cap();
                    seg.soft = fixed;
                    for c in 0..w {
                        seg.r[c * w..(c + 1) * w].copy_from_slice(&r.col_as_slice(a + c)[a..a + w]);
                    }
                    let res = if p.depth == 0 {
                        seg.lll(p.delta)
                    } else {
                        seg.deep_lll(p.delta, p.depth, p.deep_test)
                    };
                    res.map_err(|e| kernel_error(e, a, a + w))
                })
        })?;
        if !self.segments[..count].iter().any(|s| s.changed) {
            return Ok(false);
        }
        // A changed segment that reaches into the head ends it at its start.
        if let Some(s) = self.segments[..count].iter().position(|s| s.changed) {
            self.head = self.head.min(offset + s * ell);
        }
        let Driver {
            segments,
            basis,
            transform,
            timings,
            p,
            ..
        } = self;
        let segments = &mut segments[..count];
        // Replaces the rows of each changed segment by its transformation times them.
        let apply = |rows: &mut [I], seg: &Segment, cols: usize| -> Result<()> {
            if !seg.changed {
                return Ok(());
            }
            let w = seg.w;
            let mut out = vec![I::default(); w * cols];
            I::mul(&seg.v, rows, w, w, cols, &mut out, Shape::General)?;
            rows.copy_from_slice(&out);
            Ok(())
        };
        timed(&mut timings.local_update, || {
            basis[offset * d..]
                .par_chunks_mut(ell * d)
                .zip(segments.par_iter())
                .try_for_each(|(rows, seg)| apply(rows, seg, d))?;
            if p.transform {
                transform[offset * n..]
                    .par_chunks_mut(ell * n)
                    .zip(segments.par_iter())
                    .try_for_each(|(rows, seg)| apply(rows, seg, n))?;
            }
            Ok::<(), Error>(())
        })?;
        Ok(true)
    }

    /// Seysen's reduction or size reduction of the R-factor, applied to the basis.
    ///
    /// The head (see [`detect_head`]) needs no reduction of its own, its vectors being
    /// orthogonal: the global step reduces the trailing block of the R-factor, the vectors after
    /// the head among themselves, and then reduces them against the head, coordinate by
    /// coordinate (see [`reduce_head`](Self::reduce_head)). Neither changes the Gram–Schmidt
    /// vectors after the head, since those are orthogonal to the head's.
    ///
    /// In a 128-bit reduction the double R-factor can be too inaccurate for the global step, so
    /// that its coefficients leave their range: then once more on a double-double R-factor of the
    /// current basis, which the failed step left unchanged, and the next iteration starts with
    /// one too. Where the coefficients still leave the range of a 64-bit transformation, the step
    /// is Seysen's with a 128-bit one ([`global_step_wide`](Self::global_step_wide)).
    fn global_step(&mut self) -> Result<()> {
        match self.global_step_with(self.p.global_step) {
            // With the fallbacks beyond double-double, a step beyond the range of the R-factor in
            // doubles is a size reduction on the fixed-point one.
            Err(Error::Precision(_) | Error::Overflow(_)) if self.fixed => {
                self.precise_size_reduction()?;
                self.fresh_after_global = true;
                self.qr_step()
            }
            res => res,
        }
    }

    /// The global step with the reduction `kind`, which the final check sets to Seysen's, as
    /// described for [`global_step`](Self::global_step).
    fn global_step_with(&mut self, kind: GlobalStep) -> Result<()> {
        let first = match self.global_transformation(kind) {
            Ok(()) => return self.apply_global(false),
            Err(e @ (Error::Precision(_) | Error::Overflow(_))) if I::BITS > 64 => e,
            Err(e) => return Err(e),
        };
        self.r_factor_dd()?;
        self.precise = true;
        // With the fixed-point fallbacks, a copy of that R-factor instead of a second
        // decomposition of the same basis, since Seysen's reduction overwrites it.
        let saved = self.fixed.then(|| self.r.clone());
        match self.global_transformation(kind) {
            Ok(()) => self.apply_global(false),
            Err(again @ (Error::Precision(_) | Error::Overflow(_))) => {
                match saved {
                    Some(r) => self.r = r,
                    None => self.r_factor_dd()?,
                }
                // Where the 128-bit transformation fails too, the error is the one that the step
                // returned before it existed, which the attempts of the callers expect: an
                // overflow of the 64-bit transformation at once, and otherwise the error on the
                // double-double R-factor. Lifting, for one, takes an overflow as the need for
                // 128-bit integers and a lack of precision as that for steps at full scale.
                self.global_step_wide().map_err(|_| match first {
                    Error::Overflow(_) => first,
                    _ => again,
                })
            }
            Err(e) => Err(e),
        }
    }

    /// Computes the transformation of the global step `kind` into `w`, and the R-factor after
    /// it. Fails without changing the basis, though the R-factor may be partly updated.
    fn global_transformation(&mut self, kind: GlobalStep) -> Result<()> {
        let (n, h) = (self.n, self.head);
        if self.block_ranges.0 != n - h {
            self.block_ranges = (n - h, global::reduction_ranges(n - h));
        }
        let Driver {
            r,
            w,
            block_ranges,
            par,
            timings,
            ..
        } = self;
        let block = r.as_mut().submatrix_mut(h, h, n - h, n - h);
        // Entry (i, j) of the block's transformation is entry (h + i, h + j) of W.
        let wb = &mut w[h * n + h..];
        let bound = Self::coefficient_bound();
        timed(&mut timings.global, || match kind {
            GlobalStep::Seysen => global::seysen(block, wb, n, &block_ranges.1, *par, bound),
            GlobalStep::SizeReduction => {
                global::size_reduce(block, wb, n, &block_ranges.1, *par, bound)
            }
        })
    }

    /// Applies the transformation of the global step, from `w_wide` if `wide` and from `w`
    /// otherwise, to the basis and to $`\mathbf{U}`$, then reduces the vectors after the head
    /// against it.
    fn apply_global(&mut self, wide: bool) -> Result<()> {
        let (n, h) = (self.n, self.head);
        let t = Instant::now();
        let res = if wide {
            self.apply_w_wide(h, n)
        } else {
            self.apply_w(h, n)
        }
        .and_then(|()| self.reduce_head());
        self.timings.global_update += t.elapsed();
        res
    }

    /// A double-double R-factor of the current basis, see [`qr::r_factor_dd`].
    fn r_factor_dd(&mut self) -> Result<()> {
        let (n, d, h) = (self.n, self.d, self.head);
        let t = Instant::now();
        let res = if self.fixed {
            qr::r_factor_precise(&self.basis, n, d, h, &mut self.r, self.ladder_start).map(
                |(used, next)| {
                    self.precision = used;
                    self.ladder_start = next;
                },
            )
        } else {
            qr::r_factor_dd(&self.basis, n, d, h, &mut self.r).map(|()| self.precision = 106)
        };
        self.timings.qr += t.elapsed();
        res
    }

    /// Seysen's reduction with a 128-bit transformation, with coefficients up to
    /// [`global::WIDER`], for a global step of a 128-bit reduction whose coefficients exceed
    /// $`2^{62}`$ even on a double-double R-factor. On NTRU-like bases of dimension 512 with
    /// 62-bit moduli they reached up to $`2^{66.4}`$ in the runs traced: their reduction moves the
    /// short vectors of the lattice to the front, where the Gram–Schmidt norms are about 1, while
    /// later vectors still have entries of 62 bits and more. The transformation is applied exactly
    /// in 128-bit arithmetic ([`apply_rows_wide`]), which is slower than the 64-bit products, but
    /// such steps are rare.
    fn global_step_wide(&mut self) -> Result<()> {
        let (n, h) = (self.n, self.head);
        if self.w_wide.is_empty() {
            self.w_wide = identity(n, 1i128);
            self.w_wide.resize(n * n + n, 0);
        }
        if self.block_ranges.0 != n - h {
            self.block_ranges = (n - h, global::reduction_ranges(n - h));
        }
        let Driver {
            r,
            w_wide,
            block_ranges,
            par,
            timings,
            ..
        } = self;
        let block = r.as_mut().submatrix_mut(h, h, n - h, n - h);
        let wb = &mut w_wide[h * n + h..];
        timed(&mut timings.global, || {
            let bound = if I::BITS > 128 {
                global::WIDEST
            } else {
                global::WIDER
            };
            global::seysen(block, wb, n, &block_ranges.1, *par, bound)
        })?;
        self.apply_global(true)
    }

    /// Size reduction of the vectors after the head among themselves on the R-factor in fixed
    /// point (see [`qr::r_factor_fixed`]), at the precision of the last decomposition plus a
    /// margin and at least double-double, with the same row operations on the basis and on
    /// $`\mathbf{U}`$, all exact. The global step of 256-bit reductions where Seysen's
    /// reduction on the R-factor in doubles fails: its coefficients are only as accurate as
    /// those doubles, about $`2^{-53}`$ of themselves, whereas these are exact roundings. The
    /// caller recomputes the R-factor.
    fn precise_size_reduction(&mut self) -> Result<()> {
        let (n, d, h) = (self.n, self.d, self.head);
        let t = Instant::now();
        let precision = self.precision.max(106) + 20;
        let (mut rr, _) = qr::r_factor_fixed(&self.basis, n, d, h, precision);
        let m = n - h;
        for i in 1..m {
            for j in (0..i).rev() {
                let c = round_div(&rr[j * m + i], &rr[j * m + j]);
                if c.is_zero() {
                    continue;
                }
                for k in 0..=j {
                    let t = &c * &rr[k * m + j];
                    rr[k * m + i] -= t;
                }
                let ci = c
                    .to_i128()
                    .ok_or_else(|| I::overflow("a size-reduction coefficient"))?;
                sub_multiple(&mut self.basis, h + i, h + j, ci, d)?;
                if self.p.transform {
                    sub_multiple(&mut self.transform, h + i, h + j, ci, n)?;
                }
            }
        }
        self.timings.global_update += t.elapsed();
        Ok(())
    }

    /// Reduces the vectors after the head against it: their coordinate $`i`$ modulo $`c_i`$,
    /// centered, for every head vector $`c_i \mathbf{e}_i`$, with the same row operations on
    /// $`\mathbf{U}`$, whose rows of the head are those of the identity. Then rewrites the rows
    /// of the head in the R-factor, which hold the coordinates of the later vectors.
    fn reduce_head(&mut self) -> Result<()> {
        let (n, d, h) = (self.n, self.d, self.head);
        if h == 0 {
            return Ok(());
        }
        // The head's entries fit in 128 bits (see `detect_head`).
        let c: Vec<i128> = (0..h)
            .map(|i| {
                self.basis[i * d + i]
                    .try_to_i128()
                    .expect("a head entry of 128 bits")
            })
            .collect();
        // The quotient k with x - k c in [-|c|/2, |c|/2), without doubling x.
        let quot = |x: i128, ci: i128| -> i128 {
            let a = ci.abs();
            let (q, r) = (x.div_euclid(a), x.rem_euclid(a));
            let k = if 2 * r >= a { q + 1 } else { q };
            if ci < 0 { -k } else { k }
        };
        let reduce = |row: &mut [I], mut urow: Option<&mut [I]>| -> Result<()> {
            for i in 0..h {
                let Some(x) = row[i].try_to_i128() else {
                    // An entry beyond 128 bits, in a 256-bit reduction.
                    let (k, rem) = quot_big(&row[i].to_big(), c[i]);
                    row[i] = I::try_from_i128(rem).expect("a remainder modulo a 128-bit entry");
                    if let Some(u) = urow.as_deref_mut() {
                        u[i] = I::from_big(&k)
                            .and_then(|k| u[i].checked_sub(k))
                            .ok_or_else(|| I::overflow("an entry of the transformation"))?;
                    }
                    continue;
                };
                let k = quot(x, c[i]);
                if k == 0 {
                    continue;
                }
                // The remainder is at most |c|/2 in absolute value, so it fits.
                let rem = x - k * c[i];
                row[i] = I::try_from_i128(rem).expect("a remainder modulo a 64-bit entry");
                if let Some(u) = urow.as_deref_mut() {
                    u[i] = I::try_from_i128(k)
                        .and_then(|k| u[i].checked_sub(k))
                        .ok_or_else(|| I::overflow("an entry of the transformation"))?;
                }
            }
            Ok(())
        };
        let rest = &mut self.basis[h * d..];
        if self.p.transform {
            rest.par_chunks_mut(d)
                .zip(self.transform[h * n..].par_chunks_mut(n))
                .try_for_each(|(row, urow)| reduce(row, Some(urow)))?;
        } else {
            rest.par_chunks_mut(d)
                .try_for_each(|row| reduce(row, None))?;
        }
        for j in h..n {
            for (i, &ci) in c.iter().enumerate() {
                let x = self.basis[j * d + i].to_f64();
                self.r[(i, j)] = if ci < 0 { -x } else { x };
            }
        }
        Ok(())
    }

    /// [`apply_w`](Self::apply_w) for the 128-bit transformation `w_wide`, see
    /// [`apply_rows_wide`]. Leaves the basis and $`\mathbf{U}`$ unchanged when it fails.
    fn apply_w_wide(&mut self, lo: usize, m: usize) -> Result<()> {
        let (n, d) = (self.n, self.d);
        let w = &self.w_wide;
        let changed: Vec<usize> = (lo + 1..m)
            .filter(|&c| w[c * n + lo..c * n + c].iter().any(|&x| x != 0))
            .collect();
        if changed.is_empty() {
            return Ok(());
        }
        // The new rows of both, before either is written.
        let basis = apply_rows_wide(w, &changed, &self.basis, n, lo, d)?;
        let transform = if self.p.transform {
            Some(apply_rows_wide(w, &changed, &self.transform, n, lo, n)?)
        } else {
            None
        };
        for (q, &c) in changed.iter().enumerate() {
            self.basis[c * d..(c + 1) * d].copy_from_slice(&basis[q * d..(q + 1) * d]);
            if let Some(t) = &transform {
                self.transform[c * n..(c + 1) * n].copy_from_slice(&t[q * n..(q + 1) * n]);
            }
        }
        Ok(())
    }

    /// Replaces vectors `lo..m` of the basis and rows `lo..m` of $`\mathbf{U}`$ by
    /// $`\mathbf{W}^T`$ times them, for the block of $`\mathbf{W}`$ with rows and columns
    /// `lo..m`, unless it is the identity. Entries of $`\mathbf{W}`$ outside the block are not
    /// read.
    fn apply_w(&mut self, lo: usize, m: usize) -> Result<()> {
        let (n, d) = (self.n, self.d);
        // Row c of the row-convention transformation W^T is column c of W, contiguous in `w`,
        // and it changes vector c only if it has a nonzero entry in the block before the
        // diagonal.
        let w = &self.w;
        let changed: Vec<usize> = (lo + 1..m)
            .filter(|&c| w[c * n + lo..c * n + c].iter().any(|&x| x != 0))
            .collect();
        if changed.is_empty() {
            return Ok(());
        }
        apply_rows(
            w,
            &changed,
            &mut self.basis,
            &mut self.scratch_basis,
            n,
            lo..m,
            d,
        )?;
        if self.p.transform {
            apply_rows(
                w,
                &changed,
                &mut self.transform,
                &mut self.scratch_transform,
                n,
                lo..m,
                n,
            )?;
        }
        Ok(())
    }

    /// The R-factor after a local step that changed the basis: propagated through the segments'
    /// transformations (see [`propagate`]), or a new QR decomposition.
    fn update_r_after_local(&mut self, offset: usize, ell: usize) -> Result<()> {
        let count = (self.n - offset).div_ceil(ell);
        let t = Instant::now();
        let ok = propagate::propagate(self.r.as_mut(), &self.segments[..count], offset, ell);
        self.timings.qr += t.elapsed();
        if ok { Ok(()) } else { self.qr_step() }
    }

    /// Size-reduces the basis, which Seysen's reduction left weakly reduced, and returns whether
    /// it is then $`\delta`$-LLL-reduced. If not, the basis stays as it was, up to the Seysen step
    /// below.
    ///
    /// The conditions are checked on the size-reduced R-factor as the size reduction computes it
    /// from a fresh, accurate one, not on a new QR decomposition: size reduction makes the
    /// R-factor much worse conditioned than Seysen's reduction does \[DPS25, Sec. 2.2\], and a QR
    /// decomposition of the size-reduced basis in double precision can be too inaccurate to
    /// confirm the conditions (on one basis of dimension 512 its $`|\mu_{ij}|`$ were off by up to
    /// 1.7). The size reduction runs column by column ([`global::size_reduce_columns`]), so that
    /// its R-factor stays consistent with its transformation; the recursive one let them drift
    /// apart by 0.045 in some $`\mu_{ij}`$ on a basis of dimension 2048.
    ///
    /// The R-factor is computed in double precision, or in double-double when
    /// [`qr::error_bound`] estimates its errors above [`FINAL_TOLERANCE`]. Both conditions allow
    /// for that error, as the size reduction carries it ([`global::size_reduce_columns`]): the
    /// bound on the $`|\mu_{ij}|`$ must hold with it added, and a Lovász ratio closer to
    /// $`\delta`$ than its error could fall on either side, so the check is repeated in
    /// double-double, where a ratio that close is decided as computed. With size reduction as
    /// the global step, the basis is size-reduced here, where the estimate can be far too small,
    /// so a Seysen step comes first.
    fn final_step(&mut self) -> Result<bool> {
        let t = Instant::now();
        let res = (|| {
            let (n, d, h) = (self.n, self.d, self.head);
            if self.p.global_step == GlobalStep::SizeReduction {
                self.global_step_with(GlobalStep::Seysen)?;
            }
            // Passes 0, 1 and 2: double, double-double, and in 256-bit reductions fixed point at
            // the precision that brings the estimate within a quarter of the tolerance.
            for pass in 0..3 {
                let dd = pass > 0;
                // The R-factor and the estimate of its rounding errors.
                let r_err = if pass == 2 {
                    // The estimate scales with the unit roundoff: 2^-52 in `error_bound`.
                    let e64 = qr::error_bound(&self.basis, n, d, h, &self.r) / DD_RATIO;
                    let bits = 52.0 + (4.0 * e64 / FINAL_TOLERANCE).log2().ceil();
                    let precision = (bits.max(120.0) as u32).min(qr::MAX_PRECISION);
                    qr::r_factor_big(&self.basis, n, d, h, &mut self.r, precision)?;
                    let e = qr::error_bound(&self.basis, n, d, h, &self.r)
                        * f64::from(52 - precision as i32).exp2();
                    if e > FINAL_TOLERANCE {
                        return Err(Error::Precision(format!(
                            "the final check needs more than {precision} bits of precision: the \
                             R-factor may be off by {e:.1e} of a diagonal entry"
                        )));
                    }
                    e
                } else if dd {
                    qr::r_factor_dd(&self.basis, n, d, h, &mut self.r)?;
                    let e = qr::error_bound(&self.basis, n, d, h, &self.r) * DD_RATIO;
                    if e > FINAL_TOLERANCE {
                        if self.fixed {
                            continue;
                        }
                        return Err(Error::Precision(format!(
                            "the final check needs more than double-double precision: the \
                             R-factor may be off by {e:.1e} of a diagonal entry"
                        )));
                    }
                    e
                } else {
                    self.qr.r_factor_skip(&self.basis, h, &mut self.r)?;
                    let e = qr::error_bound(&self.basis, n, d, h, &self.r);
                    if e > FINAL_TOLERANCE {
                        continue;
                    }
                    e
                };
                // The trailing block, then the head as in the global step: the coordinates of
                // the vectors after the head, reduced modulo its entries, give |mu_ji| <= 1/2
                // against it.
                let err = global::size_reduce_columns(
                    self.r.as_mut().submatrix_mut(h, h, n - h, n - h),
                    &mut self.w[h * n + h..],
                    n,
                    Self::coefficient_bound(),
                    r_err,
                )?;
                let mu = global::max_mu(self.r.as_ref().submatrix(h, h, n - h, n - h));
                let margin = global::lovasz_margin(self.r.as_ref(), self.p.delta);
                // A Lovász ratio moves by up to about err + 4 r_err with these errors; twice that
                // is the band in which the check is repeated in double-double.
                let band = 2.0 * err + 8.0 * r_err;
                if mu - err > ETA || margin < -band {
                    return Ok(false);
                }
                if mu + err > ETA || margin < band {
                    if !dd {
                        continue;
                    }
                    // Double-double or fixed point: decided as computed.
                    if mu + err > ETA || margin < 0.0 {
                        return Ok(false);
                    }
                }
                self.apply_w(h, n)?;
                self.reduce_head()?;
                return Ok(true);
            }
            unreachable!("the last pass decides or fails")
        })();
        self.timings.finish += t.elapsed();
        res
    }
}

/// Replaces rows `rows` of `m` (n × cols) by those of $`\mathbf{W}^T`$ `m`, for the block of
/// the lower unitriangular $`\mathbf{W}^T`$ with rows and columns in `rows`. Row c of
/// $`\mathbf{W}^T`$ is column c of $`\mathbf{W}`$, `n` entries apart in `w`, and the rows of the
/// block other than `changed` are those of the identity.
///
/// The rows are split at `hi`, one past the last column with a nonzero entry before the diagonal
/// in any changed row: rows before `hi` take the triangular product, the changed rows from `hi` on
/// a general product with the columns before `hi` only, plus themselves, and the two products run
/// at the same time. After a global step, the vectors that the local steps have not reached yet
/// are reduced against the others but not among themselves, so their rows of $`\mathbf{W}^T`$ end
/// early. The split is made only when it saves at least a quarter of the triangular product. Few
/// changed rows before `hi` are multiplied on their own, many with the whole triangular product.
fn apply_rows<I: Int>(
    w: &[i64],
    changed: &[usize],
    m: &mut Vec<I>,
    scratch: &mut Vec<I>,
    n: usize,
    rows: std::ops::Range<usize>,
    cols: usize,
) -> Result<()> {
    let (lo, end) = (rows.start, rows.end);
    let last = |c: usize| {
        w[c * n + lo..c * n + c]
            .iter()
            .rposition(|&x| x != 0)
            .map_or(lo, |p| lo + p + 1)
    };
    let mut hi = changed.iter().map(|&c| last(c)).max().unwrap_or(lo);
    // The split saves the multiply-adds of the rows from hi on with the columns hi..row; it is
    // only worth a second product when that is a sizeable part of the triangular one.
    let saved: usize = changed.iter().filter(|&&c| c >= hi).map(|&c| c - hi).sum();
    let total = (end - lo) * (end - lo) / 2;
    if 4 * saved < total {
        hi = end;
    }
    let (head, tail): (Vec<usize>, Vec<usize>) = changed.iter().partition(|&&c| c < hi);
    let k = hi - lo;
    let whole = lo == 0 && hi == n && 2 * head.len() >= k;
    // Both products read rows lo..hi before either result is written back.
    let (rows_lo_hi, scratch_view): (&[I], &mut [I]) = (&m[lo * cols..hi * cols], scratch);
    let head_product = || -> Result<Option<Vec<I>>> {
        if head.is_empty() {
            return Ok(None);
        }
        if 2 * head.len() >= k {
            if whole {
                I::mul(
                    &w[..n * n],
                    rows_lo_hi,
                    n,
                    n,
                    cols,
                    scratch_view,
                    Shape::Lower,
                )?;
                return Ok(None);
            }
            let block: Vec<i64> = (lo..hi)
                .flat_map(|c| w[c * n + lo..c * n + hi].iter().copied())
                .collect();
            let out = &mut scratch_view[..k * cols];
            I::mul(&block, rows_lo_hi, k, k, cols, out, Shape::Lower)?;
            return Ok(None);
        }
        let wrows: Vec<i64> = head
            .iter()
            .flat_map(|&c| w[c * n + lo..c * n + hi].iter().copied())
            .collect();
        let mut out = vec![I::default(); head.len() * cols];
        I::mul(
            &wrows,
            rows_lo_hi,
            head.len(),
            k,
            cols,
            &mut out,
            Shape::General,
        )?;
        Ok(Some(out))
    };
    let tail_product = || -> Result<Vec<I>> {
        if tail.is_empty() {
            return Ok(Vec::new());
        }
        let wrows: Vec<i64> = tail
            .iter()
            .flat_map(|&c| w[c * n + lo..c * n + hi].iter().copied())
            .collect();
        let mut out = vec![I::default(); tail.len() * cols];
        I::mul(
            &wrows,
            rows_lo_hi,
            tail.len(),
            k,
            cols,
            &mut out,
            Shape::General,
        )?;
        Ok(out)
    };
    let (head_out, tail_out) = rayon::join(head_product, tail_product);
    let (head_out, tail_out) = (head_out?, tail_out?);
    // Rows lo..hi: from the triangular product in `scratch`, or row by row.
    match head_out {
        Some(out) => {
            for (q, &c) in head.iter().enumerate() {
                m[c * cols..(c + 1) * cols].copy_from_slice(&out[q * cols..(q + 1) * cols]);
            }
        }
        None if whole => std::mem::swap(m, scratch),
        None if !head.is_empty() => {
            m[lo * cols..hi * cols].copy_from_slice(&scratch[..k * cols]);
        }
        None => {}
    }
    // The rows from hi on add their product to themselves.
    for (q, &c) in tail.iter().enumerate() {
        for (x, &y) in m[c * cols..(c + 1) * cols]
            .iter_mut()
            .zip(&tail_out[q * cols..(q + 1) * cols])
        {
            *x = Int::checked_add(*x, y)
                .ok_or_else(|| I::overflow("an entry of an integer matrix product"))?;
        }
    }
    Ok(())
}

/// The rows `changed` of $`\mathbf{W}^T`$ `m` (n × cols), where `w` holds the 128-bit
/// $`\mathbf{W}`$ column by column, `n` entries apart, and its block from row and column `lo` on
/// is the one that applies: new row c is row c plus $`\sum_k W_{kc}`$ times row k, for k from
/// `lo` to c. Returned row after row, in the order of `changed`.
///
/// Each entry is summed modulo $`2^{128}`$, which is exact for any order of the terms, and also in
/// doubles, with a bound on the rounding errors of that sum. Where the bound proves the entry
/// below $`2^{126}`$ in absolute value, the sum modulo $`2^{128}`$ is the entry, even when partial
/// sums exceed 128 bits. Otherwise the product fails with [`Error::Overflow`].
fn apply_rows_wide<I: Int>(
    w: &[i128],
    changed: &[usize],
    m: &[I],
    n: usize,
    lo: usize,
    cols: usize,
) -> Result<Vec<I>> {
    const LIMIT: f64 = 85_070_591_730_234_615_865_843_651_857_942_052_864.0; // 2^126
    if I::BITS > 128 {
        return apply_rows_checked(w, changed, m, n, lo, cols);
    }
    let rows: Vec<Vec<I>> = changed
        .par_iter()
        .map(|&c| {
            let row = &m[c * cols..(c + 1) * cols];
            let mut exact: Vec<i128> = row
                .iter()
                .map(|x| x.try_to_i128().expect("128-bit entries"))
                .collect();
            let mut approx: Vec<f64> = row.iter().map(|x| x.to_f64()).collect();
            let mut size: Vec<f64> = approx.iter().map(|x| x.abs()).collect();
            let mut terms = 1usize;
            for k in lo..c {
                let x = w[c * n + k];
                if x == 0 {
                    continue;
                }
                terms += 1;
                let xf = x as f64;
                for (((e, a), s), y) in exact
                    .iter_mut()
                    .zip(&mut approx)
                    .zip(&mut size)
                    .zip(&m[k * cols..(k + 1) * cols])
                {
                    let yi = y.try_to_i128().expect("128-bit entries");
                    *e = e.wrapping_add(x.wrapping_mul(yi));
                    let p = xf * yi as f64;
                    *a += p;
                    *s += p.abs();
                }
            }
            // Each term carries the rounding of its two factors and of their product, and the
            // sum that of each addition: below 2 (terms + 3) eps times the sum of the absolute
            // values, with room to spare.
            let tolerance = 2.0 * (terms + 3) as f64 * f64::EPSILON;
            exact
                .iter()
                .zip(&approx)
                .zip(&size)
                .map(|((&e, &a), &s)| {
                    if a.abs() + tolerance * s + 1.0 < LIMIT {
                        I::try_from_i128(e)
                    } else {
                        None
                    }
                    .ok_or_else(|| I::overflow("an entry of an integer matrix product"))
                })
                .collect()
        })
        .collect::<Result<_>>()?;
    Ok(rows.concat())
}

/// Row `i` minus `c` times row `j` of the row-major matrix `m` with `cols` columns, checked.
fn sub_multiple<I: Int>(m: &mut [I], i: usize, j: usize, c: i128, cols: usize) -> Result<()> {
    for col in 0..cols {
        let y = m[j * cols + col];
        let x = m[i * cols + col];
        m[i * cols + col] = y
            .checked_mul_i128(c)
            .and_then(|t| x.checked_sub(t))
            .ok_or_else(|| I::overflow("an entry of a size-reduced vector"))?;
    }
    Ok(())
}

/// The nearest integer to `a / b` for `b` > 0, halves away from zero.
fn round_div(a: &BigInt, b: &BigInt) -> BigInt {
    let two_a: BigInt = a << 1u32;
    let q = (two_a.abs() + b).div_floor(&(b << 1u32));
    if a.sign() == num_bigint::Sign::Minus {
        -q
    } else {
        q
    }
}

/// [`apply_rows_wide`] with checked arithmetic in the integers `I`, for those wider than 128
/// bits, whose products with 128-bit coefficients stay far from overflow.
fn apply_rows_checked<I: Int>(
    w: &[i128],
    changed: &[usize],
    m: &[I],
    n: usize,
    lo: usize,
    cols: usize,
) -> Result<Vec<I>> {
    let rows: Vec<Vec<I>> = changed
        .par_iter()
        .map(|&c| {
            let mut row = m[c * cols..(c + 1) * cols].to_vec();
            for k in lo..c {
                let x = w[c * n + k];
                if x == 0 {
                    continue;
                }
                for (e, &y) in row.iter_mut().zip(&m[k * cols..(k + 1) * cols]) {
                    *e = y
                        .checked_mul_i128(x)
                        .and_then(|t| e.checked_add(t))
                        .ok_or_else(|| I::overflow("an entry of an integer matrix product"))?;
                }
            }
            Ok(row)
        })
        .collect::<Result<_>>()?;
    Ok(rows.concat())
}

/// The quotient $`k`$ with $`x - k c \in [-|c|/2, |c|/2)`$ and that remainder, for an `x` of
/// any size, as `quot` in [`Driver::reduce_head`] computes it for 128-bit ones.
fn quot_big(x: &BigInt, c: i128) -> (BigInt, i128) {
    let a = BigInt::from(c.unsigned_abs());
    let (q, r) = x.div_mod_floor(&a);
    let k = if BigInt::from(2u8) * &r >= a {
        q + 1
    } else {
        q
    };
    let k = if c < 0 { -k } else { k };
    let rem = x - &k * c;
    (k, rem.to_i128().expect("a remainder of at most |c|/2"))
}

/// The head of a basis (row-major n × d): the longest run of first rows that each have a single
/// nonzero entry, in distinct columns, and the permutation of the coordinates that puts those
/// columns first, in order, followed by the others. Their Gram–Schmidt vectors are coordinate
/// vectors, which the reduction exploits (see [`Driver::global_step`]). A q-ary basis with its
/// q-vectors first has its q-vectors as head. Returns `(0, [])` when the head would have fewer
/// than two vectors.
fn detect_head<I: Int>(basis: &[I], n: usize, d: usize) -> (usize, Vec<usize>) {
    let mut used = vec![false; d];
    let mut cols = Vec::new();
    for row in basis.chunks(d).take(n) {
        let mut nz = row.iter().enumerate().filter(|&(_, &x)| x != I::default());
        match (nz.next(), nz.next()) {
            // Its entry must fit in 128 bits, for the head's reduction (see `reduce_head`).
            (Some((j, x)), None) if !used[j] && x.try_to_i128().is_some() => {
                used[j] = true;
                cols.push(j);
            }
            _ => break,
        }
    }
    if cols.len() < 2 || cols.len() >= n {
        return (0, Vec::new());
    }
    let head = cols.len();
    cols.extend((0..d).filter(|&j| !used[j]));
    (head, cols)
}

fn kernel_error(e: KernelError, a: usize, b: usize) -> Error {
    match e {
        KernelError::NonFinite => {
            Error::Precision(format!("non-finite value in segment [{a}, {b})"))
        }
        KernelError::LargeCoefficient => Error::Precision(format!(
            "a rounding coefficient beyond 2^53 in segment [{a}, {b})"
        )),
        KernelError::Overflow => Error::Overflow(format!(
            "an entry of the transformation of segment [{a}, {b}) does not fit in 64 bits"
        )),
        KernelError::NoTermination => Error::Precision(format!(
            "the reduction of segment [{a}, {b}) did not terminate"
        )),
        KernelError::Capped => unreachable!("the kernels end the reduction at the cap"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rows of the product, from 128-bit integers checked at every step.
    fn rows_checked(w: &[i128], changed: &[usize], m: &[i128], n: usize, lo: usize) -> Vec<i128> {
        let cols = m.len() / n;
        let mut out = Vec::new();
        for &c in changed {
            for col in 0..cols {
                let mut v = m[c * cols + col];
                for k in lo..c {
                    v = v
                        .checked_add(w[c * n + k].checked_mul(m[k * cols + col]).unwrap())
                        .unwrap();
                }
                out.push(v);
            }
        }
        out
    }

    #[test]
    fn wide_rows_are_exact() {
        let (n, cols) = (6, 3);
        let mut w = identity(n, 1i128);
        // Column c of W holds the coefficients of new vector c.
        w[2 * n] = 1 << 80;
        w[2 * n + 1] = -(1 << 70) + 5;
        w[4 * n + 1] = 7;
        w[4 * n + 3] = -(1 << 90);
        w[5 * n + 2] = 3;
        let m: Vec<i128> = (0..n * cols)
            .map(|i| ((i as i128 * 7919) % 2003 - 1001) << (i % 3 * 10))
            .collect();
        let changed = [2, 4, 5];
        let got = apply_rows_wide(&w, &changed, &m, n, 0, cols).unwrap();
        assert_eq!(got, rows_checked(&w, &changed, &m, n, 0));
        // Partial sums of 2^135 that cancel: 2^95 b_0 - 2^95 b_1 with b_0 = b_1 + e_0.
        let mut m2 = vec![0i128; n * cols];
        m2[0] = (1 << 40) + 1;
        m2[cols] = 1 << 40;
        let mut w2 = identity(n, 1i128);
        w2[2 * n] = 1 << 95;
        w2[2 * n + 1] = -(1 << 95);
        let got = apply_rows_wide(&w2, &[2], &m2, n, 0, cols).unwrap();
        assert_eq!(got[0], 1 << 95);
        // An entry beyond 2^126 fails, and so does one that does not fit in 64 bits for a 64-bit
        // basis.
        let mut w3 = identity(n, 1i128);
        w3[2 * n] = 1 << 100;
        let mut m3 = vec![0i128; n * cols];
        m3[0] = 1 << 27;
        assert!(apply_rows_wide(&w3, &[2], &m3, n, 0, cols).is_err());
        let m4 = vec![1i64; n * cols];
        assert!(apply_rows_wide(&w3, &[2], &m4, n, 0, cols).is_err());
    }

    /// A 128-bit reduction whose global step needs a coefficient beyond 2^62 takes it with a
    /// 128-bit transformation: the later vectors are about 2^66 to 2^70 times b_0 plus short
    /// vectors orthogonal to it.
    #[test]
    fn reductions_in_256_bits_agree_with_128_bits() {
        // Where the precision ladder does not start, the 256-bit reduction makes the same
        // decisions as the 128-bit one, in exact integers either way.
        use crate::i256::I256;
        for (n, q, seed) in [(40, 1_000_000_007i64, 1), (64, (1i64 << 50) - 27, 2)] {
            // With the q-vectors first, as `reduce` puts them.
            let mut b = crate::generate::qary(n, n / 2, q, seed).unwrap();
            b.reverse_rows();
            let entries: Vec<i128> = b.as_slice().iter().map(|&x| i128::from(x)).collect();
            let p = Params {
                segment: auto_segment(n),
                ..Default::default()
            };
            let a = Driver::<i128>::from_entries(entries.clone(), n, n, &p, false)
                .run_raw(&mut |_| {})
                .unwrap();
            let wide: Vec<I256> = entries.iter().map(|&x| I256::from_i128(x)).collect();
            let c = Driver::<I256>::from_entries(wide, n, n, &p, false)
                .run_raw(&mut |_| {})
                .unwrap();
            let narrow =
                |v: &[I256]| -> Vec<i128> { v.iter().map(|x| x.try_to_i128().unwrap()).collect() };
            assert_eq!(a.iterations, c.iterations);
            assert_eq!(a.basis, narrow(&c.basis));
            assert_eq!(a.transform, narrow(&c.transform));
        }
    }

    #[test]
    fn wide_global_step() {
        let n = 4;
        let big = (1i128 << 70) + 3;
        #[rustfmt::skip]
        let entries: Vec<i128> = vec![
            1, 0, 0, 0,
            big, 1, 0, 0,
            -3 * big, 5, 1, 0,
            (1 << 66) + 5, 3, 2, 1,
        ];
        let p = Params {
            segment: 64,
            ..Default::default()
        };
        let mut drv = Driver::<i128>::from_entries(entries.clone(), n, n, &p, false);
        drv.qr_step().unwrap();
        drv.global_step().unwrap();
        assert!(
            !drv.w_wide.is_empty(),
            "the step took the 64-bit transformation"
        );
        let longest = drv.basis.iter().map(|x| x.unsigned_abs()).max().unwrap();
        assert!(longest < 1 << 20, "{:?}", drv.basis);
        // Determinant 1 as before (Bareiss' fraction-free elimination), so the transformation
        // was unimodular, and the lattice is the same, since W is integral.
        let mut a = drv.basis.clone();
        let (mut prev, mut sign) = (1i128, 1i128);
        for k in 0..n - 1 {
            if a[k * n + k] == 0 {
                let r = (k + 1..n).find(|&r| a[r * n + k] != 0).unwrap();
                for c in 0..n {
                    a.swap(k * n + c, r * n + c);
                }
                sign = -sign;
            }
            for i in k + 1..n {
                for j in k + 1..n {
                    a[i * n + j] =
                        (a[i * n + j] * a[k * n + k] - a[i * n + k] * a[k * n + j]) / prev;
                }
            }
            prev = a[k * n + k];
        }
        assert_eq!((sign * a[n * n - 1]).abs(), 1, "{:?}", drv.basis);
    }
}
