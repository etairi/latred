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
//! 3. applies the segments' integer transformations to the basis,
//! 4. computes the R-factor again and reduces it globally with Seysen's reduction
//!    \[Sey93, KEF21\] or with size reduction \[DPS25, App. A\],
//! 5. and stops when Lovász' condition holds at every index.
//!
//! Seysen's reduction leaves the basis $`\delta`$-weakly LLL-reduced, that is, Lovász' condition
//! holds, but not necessarily size-reduced. By default, a final size reduction then makes it
//! $`\delta`$-LLL-reduced. Size reduction does not change the superdiagonal of the R-factor that
//! Seysen's reduction produces \[DPS25, Remark 2\], so Lovász' condition still holds. The result is
//! checked again before it is returned.
//!
//! Every update of the basis and of $`\mathbf{U}`$ is exact: integer overflow, non-finite values,
//! rounding coefficients beyond $`2^{53}`$ and lack of progress return an error. The R-factor is
//! computed in double precision, which limits the bases that can be reduced, as for BLASter
//! \[DPS25, Sec. 5.4\].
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
mod global;
mod local;
mod qr;

use std::time::{Duration, Instant};

use faer::{Mat, Par};
use rayon::prelude::*;

use crate::intmul::Shape;
use crate::rng::Rng;
use crate::stats::{log_potential, profile_from_diagonal};
use crate::verify::modp::{random_prime, rank_mod};
use crate::{Error, IntMatrix, Result, intmul};
pub use local::DeepTest;
use local::{KernelError, Segment};

/// The size-reduction bound that the final check accepts, $`\eta = 0.51`$ as in fplll.
const ETA: f64 = 0.51;
/// Consecutive iterations without a decrease of the potential after which [`reduce`] fails.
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

/// The parameters of [`reduce`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Params {
    /// The factor $`\delta \in (1/4, 1)`$ of Lovász' condition. Default 0.99.
    pub delta: f64,
    /// The segment size $`\ell \ge 2`$. Default 64, as in \[DPS25\]. Larger segments need fewer
    /// iterations and more precision.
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
}

impl Default for Params {
    fn default() -> Self {
        Params {
            delta: 0.99,
            segment: 64,
            depth: 0,
            threads: 0,
            linalg_threads: 1,
            global_step: GlobalStep::Seysen,
            deep_test: DeepTest::Strict,
            size_reduce_output: true,
            transform: true,
            max_iterations: 100_000,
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
    /// The whole reduction.
    pub total: Duration,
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

/// The result of [`reduce`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Reduction {
    /// The reduced basis $`\mathbf{U}\mathbf{B}`$, whose rows are the basis vectors.
    pub basis: IntMatrix,
    /// The unimodular transformation $`\mathbf{U}`$, or the empty $`0 \times 0`$ matrix when
    /// [`Params::transform`] is `false`.
    pub transform: IntMatrix,
    /// The number of iterations.
    pub iterations: usize,
    /// The number of threads that the reduction ran on.
    pub threads: usize,
    /// Where the time went.
    pub timings: Timings,
}

/// LLL-reduces the basis whose rows are `b`, see the [module documentation](self).
///
/// Fails with [`Error::NotFullRank`] when the rows are linearly dependent, [`Error::Overflow`]
/// when an integer does not fit in 64 bits, and [`Error::Precision`] when double precision does
/// not suffice.
pub fn reduce(b: &IntMatrix, params: &Params) -> Result<Reduction> {
    reduce_with(b, params, |_| {})
}

/// [`reduce`], calling `on_iteration` after every iteration.
pub fn reduce_with<F>(b: &IntMatrix, params: &Params, mut on_iteration: F) -> Result<Reduction>
where
    F: FnMut(&Iteration<'_>) + Send,
{
    check_params(params)?;
    if b.nrows() > b.ncols() {
        return Err(Error::NotFullRank);
    }
    if params.threads == 0 {
        Driver::new(b, params).run(&mut on_iteration)
    } else {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(params.threads)
            .build()
            .map_err(|e| Error::Io(format!("cannot start {} threads: {e}", params.threads)))?;
        pool.install(|| Driver::new(b, params).run(&mut on_iteration))
    }
}

fn check_params(p: &Params) -> Result<()> {
    let bad = |m: String| Err(Error::Shape(m));
    if !(p.delta > 0.25 && p.delta < 1.0) {
        return bad(format!("delta = {} is not in (1/4, 1)", p.delta));
    }
    if p.segment < 2 {
        return bad(format!("segment size {} is below 2", p.segment));
    }
    if p.max_iterations == 0 {
        return bad("at most 0 iterations".into());
    }
    Ok(())
}

/// The state of one reduction.
struct Driver<'p> {
    p: &'p Params,
    n: usize,
    d: usize,
    /// Row-major n × d.
    basis: Vec<i64>,
    /// Row-major n × n.
    transform: Vec<i64>,
    scratch_basis: Vec<i64>,
    scratch_transform: Vec<i64>,
    /// The R-factor, column-major n × n.
    r: Mat<f64>,
    /// The global transformation, column-major n × n, upper unitriangular.
    w: Vec<i64>,
    ranges: global::Ranges,
    qr: qr::Qr,
    segments: Vec<Segment>,
    par: Par,
    timings: Timings,
    start: Instant,
}

/// Runs `f` and adds its time to `slot`.
fn timed<T>(slot: &mut Duration, f: impl FnOnce() -> T) -> T {
    let t = Instant::now();
    let out = f();
    *slot += t.elapsed();
    out
}

fn identity(n: usize) -> Vec<i64> {
    let mut m = vec![0; n * n];
    for i in 0..n {
        m[i * n + i] = 1;
    }
    m
}

impl<'p> Driver<'p> {
    fn new(b: &IntMatrix, p: &'p Params) -> Self {
        let (n, d) = (b.nrows(), b.ncols());
        let all = rayon::current_num_threads();
        let par = match p.linalg_threads {
            0 => Par::rayon(all),
            t => Par::rayon(t.min(all)),
        };
        Driver {
            p,
            n,
            d,
            basis: b.as_slice().to_vec(),
            transform: if p.transform { identity(n) } else { Vec::new() },
            scratch_basis: vec![0; n * d],
            scratch_transform: if p.transform {
                vec![0; n * n]
            } else {
                Vec::new()
            },
            r: Mat::zeros(n, n),
            w: identity(n),
            ranges: global::reduction_ranges(n),
            qr: qr::Qr::new(n, d, par),
            segments: Vec::new(),
            par,
            timings: Timings::default(),
            start: Instant::now(),
        }
    }

    fn run(mut self, on_iteration: &mut dyn FnMut(&Iteration<'_>)) -> Result<Reduction> {
        let n = self.n;
        if n >= 2 {
            self.qr_step()?;
            self.check_rank()?;
            let iterations = self.iterate(on_iteration)?;
            return Ok(self.finish(iterations));
        }
        if n == 1 && self.basis.iter().all(|&x| x == 0) {
            return Err(Error::NotFullRank);
        }
        Ok(self.finish(0))
    }

    fn finish(mut self, iterations: usize) -> Reduction {
        self.timings.total = self.start.elapsed();
        Reduction {
            basis: IntMatrix::from_vec(self.n, self.d, self.basis).expect("n x d entries"),
            transform: if self.p.transform {
                IntMatrix::from_vec(self.n, self.n, self.transform).expect("n x n entries")
            } else {
                IntMatrix::zeros(0, 0)
            },
            iterations,
            threads: rayon::current_num_threads(),
            timings: self.timings,
        }
    }

    fn qr_step(&mut self) -> Result<()> {
        let Driver {
            qr,
            basis,
            r,
            timings,
            ..
        } = self;
        timed(&mut timings.qr, || qr.r_factor(basis, r))
    }

    /// Rejects bases with a Gram–Schmidt norm within rounding errors of zero, with the criterion
    /// of [`gso::r_factor`](crate::gso::r_factor). Such a basis is linearly dependent, or
    /// independent but beyond double precision: its rank modulo random primes tells which, as a
    /// full rank modulo one prime proves independence.
    fn check_rank(&self) -> Result<()> {
        let (n, d) = (self.n, self.d);
        let degenerate = (0..n).any(|i| {
            let row = &self.basis[i * d..(i + 1) * d];
            let norm = row
                .iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum::<f64>()
                .sqrt();
            self.r[(i, i)] <= 16.0 * n as f64 * f64::EPSILON * norm
        });
        if !degenerate {
            return Ok(());
        }
        let b = IntMatrix::from_vec(n, d, self.basis.clone()).expect("n x d entries");
        let mut rng = Rng::new(RANK_SEED);
        for _ in 0..RANK_PRIMES {
            if rank_mod(&b, random_prime(&mut rng)) == n {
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
        let (mut potential, mut stalled) = (f64::INFINITY, 0);
        for index in 1..=self.p.max_iterations {
            if !fresh_r {
                self.qr_step()?;
            }
            offset = if offset == 0 { ell / 2 } else { 0 };
            if self.local_step(offset, ell)? {
                self.qr_step()?;
            }
            self.global_step()?;
            fresh_r = false;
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
            // lg(1/delta)/2 for a swap, and stays the same otherwise.
            if !potential.is_finite() || next < potential - 1e-12 * potential.abs() {
                (potential, stalled) = (next, 0);
            } else {
                stalled += 1;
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
            basis,
            transform,
            timings,
            p,
            ..
        } = self;
        let segments = &mut segments[..count];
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
        if !segments.iter().any(|s| s.changed) {
            return Ok(false);
        }
        // Replaces the rows of each changed segment by its transformation times them.
        let apply = |rows: &mut [i64], seg: &Segment, cols: usize| -> Result<()> {
            if !seg.changed {
                return Ok(());
            }
            let w = seg.w;
            let mut out = vec![0; w * cols];
            intmul::mul(&seg.v, rows, w, w, cols, &mut out)?;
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
    fn global_step(&mut self) -> Result<()> {
        let Driver {
            r,
            w,
            ranges,
            par,
            timings,
            p,
            ..
        } = self;
        timed(&mut timings.global, || match p.global_step {
            GlobalStep::Seysen => global::seysen(r, w, ranges, *par),
            GlobalStep::SizeReduction => global::size_reduce(r, w, ranges, *par),
        })?;
        let t = Instant::now();
        let res = self.apply_w();
        self.timings.global_update += t.elapsed();
        res
    }

    /// Replaces the basis and $`\mathbf{U}`$ by $`\mathbf{W}^T`$ times them, unless
    /// $`\mathbf{W}`$ is the identity.
    fn apply_w(&mut self) -> Result<()> {
        let (n, d) = (self.n, self.d);
        // Row c of the row-convention transformation W^T is column c of W, contiguous in `w`,
        // and it changes vector c only if it has a nonzero entry before the diagonal.
        let w = &self.w;
        let changed: Vec<usize> = (1..n)
            .filter(|&c| w[c * n..c * n + c].iter().any(|&x| x != 0))
            .collect();
        if changed.is_empty() {
            return Ok(());
        }
        apply_rows(w, &changed, &mut self.basis, &mut self.scratch_basis, n, d)?;
        if self.p.transform {
            apply_rows(
                w,
                &changed,
                &mut self.transform,
                &mut self.scratch_transform,
                n,
                n,
            )?;
        }
        Ok(())
    }

    /// Size-reduces the basis, which Seysen's reduction left weakly reduced, and returns whether
    /// it is then $`\delta`$-LLL-reduced.
    ///
    /// The conditions are checked on the size-reduced R-factor as the size reduction computes it
    /// from a fresh, accurate R-factor, not on a new QR decomposition: size reduction makes the
    /// R-factor much worse conditioned than Seysen's reduction does \[DPS25, Sec. 2.2\], so a QR
    /// decomposition of the size-reduced basis in double precision can be too inaccurate to
    /// confirm Lovász' condition where it holds by a small margin. If the check fails, the basis
    /// stays as it was.
    fn final_step(&mut self) -> Result<bool> {
        let t = Instant::now();
        let res = (|| {
            self.qr.r_factor(&self.basis, &mut self.r)?;
            global::size_reduce(&mut self.r, &mut self.w, &self.ranges, self.par)?;
            let ok = global::max_mu(self.r.as_ref()) <= ETA
                && global::is_weakly_reduced(self.r.as_ref(), self.p.delta);
            if ok {
                self.apply_w()?;
            }
            Ok(ok)
        })();
        self.timings.finish += t.elapsed();
        res
    }
}

/// Replaces the rows of `m` (n × cols) by those of $`\mathbf{W}^T`$ `m`, for the lower
/// unitriangular $`\mathbf{W}^T`$ stored row by row in `w`, whose rows other than `changed` are
/// those of the identity. Few changed rows are multiplied on their own, many with the whole
/// triangular product.
fn apply_rows(
    w: &[i64],
    changed: &[usize],
    m: &mut Vec<i64>,
    scratch: &mut Vec<i64>,
    n: usize,
    cols: usize,
) -> Result<()> {
    if 2 * changed.len() >= n {
        intmul::mul_shaped(w, m, n, n, cols, scratch, Shape::Lower)?;
        std::mem::swap(m, scratch);
        return Ok(());
    }
    let rows: Vec<i64> = changed
        .iter()
        .flat_map(|&c| w[c * n..(c + 1) * n].iter().copied())
        .collect();
    let mut out = vec![0i64; changed.len() * cols];
    intmul::mul(&rows, m, changed.len(), n, cols, &mut out)?;
    for (q, &c) in changed.iter().enumerate() {
        m[c * cols..(c + 1) * cols].copy_from_slice(&out[q * cols..(q + 1) * cols]);
    }
    Ok(())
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
    }
}
