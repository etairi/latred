//! The local kernels: LLL and deep-LLL on one segment \[DPS25, Algs. 3 and 4\].
//!
//! A segment is a $`w \times w`$ diagonal block of the R-factor. The kernels reduce it in place
//! and record the integer transformation, with size reduction column by column and Givens
//! rotations for the swaps, as BLASter's `core/lattice_reduction.cpp` does.
//!
//! Layouts: the R-factor is stored column by column, so `r[j * w + i]` is $`R_{ij}`$ and column
//! $`j`$, the coordinates of basis vector $`j`$, is contiguous. The transformation is stored
//! row by row in the row convention of [`IntMatrix`](crate::IntMatrix): row $`j`$ holds the
//! coefficients of the new vector $`j`$ in terms of the segment's old vectors.
//!
//! Three things make the kernels fast, none of which changes a result:
//!
//! - A size-reduction test skips the division when the coefficient is certainly 0.
//! - The transformation is kept in double precision while a bound on its entries stays below
//!   $`2^{52}`$, so every update is exact, and in checked 64-bit integers after that. It is
//!   updated once per size-reduced column with all the column's coefficients, in loops that
//!   the compiler vectorizes.
//! - On x86-64 the kernels are compiled a second time for AVX2 and chosen at run time.
//!
//! The kernels of latred 0.1.1 are kept in [`reference`] for the tests, which check that both
//! give the same results bit for bit.

#[cfg(test)]
pub(crate) mod reference;

/// How a deep insertion is decided, difference D3 between \[DPS25, Alg. 4\] and the BLASter code.
///
/// With $`x = \|\pi_i(\mathbf{b}_k)\|^2`$, the two tests differ only when
/// $`x = \delta R_{ii}^2`$ exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum DeepTest {
    /// Insert when $`\delta R_{ii}^2 > x`$, as in \[DPS25, Alg. 4\].
    #[default]
    Strict,
    /// Insert when $`x \le \delta R_{ii}^2`$, as in BLASter's code.
    NonStrict,
}

/// Why a kernel stopped without reducing its segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KernelError {
    /// A value is not finite.
    NonFinite,
    /// A rounding coefficient exceeds $`2^{53}`$, beyond which the floating-point update is not
    /// exact.
    LargeCoefficient,
    /// An entry of the transformation does not fit in 64 bits.
    Overflow,
    /// The step budget ran out, so the reduction was probably cycling on rounding errors.
    NoTermination,
    /// The next size reduction would take an entry of the transformation beyond the segment's
    /// cap. Not a failure: the kernel stops before it and keeps the transformation so far.
    Capped,
}

/// The largest rounding coefficient applied in floating point, $`2^{53}`$.
const MAX_COEFF: f64 = 9_007_199_254_740_992.0;

/// The transformation stays in double precision while the bound on the entries of an updated
/// row is at most $`2^{52}`$. The bound is a floating-point sum of $`m \le w`$ nonnegative
/// products, so its relative error is at most about $`(m + 1) 2^{-53}`$, far below the factor 2
/// of margin for any segment of fewer than $`2^{50}`$ vectors. The true entries, and every
/// partial sum and product of an update, then stay below $`2^{53}`$, where every integer is a
/// double and every operation on integers is exact.
const EXACT_BOUND: f64 = 4_503_599_627_370_496.0;

/// $`1 - 2^{-50}`$. When $`2|R_{ik}| < |R_{ii}| (1 - 2^{-50})`$ in floating point, the quotient
/// $`|R_{ik} / R_{ii}|`$ is below $`1/2 - 2^{-52}`$, so its rounded value is below 1/2 and the
/// size-reduction coefficient is 0: the test then needs no division and decides as the division
/// would.
const NEAR_HALF: f64 = 1.0 - 1.0 / 1_125_899_906_842_624.0;

/// The rows of the double-precision transformation are padded to a multiple of this many
/// entries, the width of the update loops.
const LANES: usize = 16;

/// $`2^{-50}`$ and $`2^{-60}`$, for the margin of [`coefficient`].
const MARGIN_REL: f64 = 1.0 / 1_125_899_906_842_624.0;
const MARGIN_ABS: f64 = 1.0 / 1_152_921_504_606_846_976.0;

/// Diagonal entries outside $`[2^{-1000}, 2^{1000}]`$ get no reciprocal, so that every
/// reciprocal is a normal number with a relative error of at most one rounding.
const RECIPROCAL_RANGE: (f64, f64) = (9.332636185032189e-302, 1.0715086071862673e301);

/// The rounded size-reduction coefficient $`-a/b`$, as `round(-a / b)` gives it, with the
/// checks of the reference kernel, from the reciprocal `inv` of `b`.
///
/// With $`\hat q = \mathrm{fl}(-a \cdot \mathrm{inv})`$ and $`\mathrm{inv}`$ a normal number
/// within one rounding of $`1/b`$, $`\hat q`$ and the reference quotient
/// $`\mathrm{fl}(-a/b)`$ differ by less than $`3.1 \cdot 2^{-53} |\hat q| < 2^{-50}|\hat q|`$.
/// When $`\hat q`$ is farther than that from every half-integer, both round to the same
/// integer. Otherwise, or when `inv` is not usable, the division decides.
#[inline(always)]
fn coefficient(a: f64, b: f64, inv: f64) -> Result<f64, KernelError> {
    let qh = -a * inv;
    let xh = qh.round();
    if (qh - xh).abs() < 0.5 - (qh.abs() * MARGIN_REL + MARGIN_ABS) {
        return Ok(xh);
    }
    let q = -a / b;
    if !q.is_finite() {
        return Err(KernelError::NonFinite);
    }
    let x = q.round();
    if x.abs() > MAX_COEFF {
        return Err(KernelError::LargeCoefficient);
    }
    Ok(x)
}

/// Whether the size-reduction coefficient of the entry `a` is certainly 0, by the comparison
/// with the threshold `t` of its row. Values that are not numbers are not skippable.
#[inline(always)]
fn skippable(a: f64, t: f64) -> bool {
    2.0 * a.abs() < t
}

/// The largest row `i < top` that a size-reduction test cannot skip. Loops over 8 rows at once
/// and sets of the rows left to test were both slower.
#[inline(always)]
fn next_candidate(col: &[f64], thr: &[f64], top: usize) -> Option<usize> {
    (0..top).rev().find(|&i| !skippable(col[i], thr[i]))
}

/// The inputs of the kernel calls while capturing is on (test builds), for the kernel
/// benchmarks.
#[cfg(test)]
pub(crate) static CAPTURE: std::sync::Mutex<Option<Vec<Captured>>> = std::sync::Mutex::new(None);

/// One captured kernel input: the local step's number, the order and the R-factor.
#[cfg(test)]
pub(crate) type Captured = (u64, usize, Vec<f64>);

/// The number of the current local step, for [`CAPTURE`].
#[cfg(test)]
pub(crate) static LOCAL_STEP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Work counters of the kernels (test builds).
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Counters {
    /// Iterations of the main loops.
    pub steps: u64,
    /// Size-reduction tests, one per pair i < k.
    pub tests: u64,
    /// Size-reduction tests that the comparison could not skip.
    pub candidates: u64,
    /// Nonzero rounding coefficients.
    pub nonzero: u64,
    /// Entries of the R-factor updated by size reduction.
    pub r_entries: u64,
    /// Swaps.
    pub swaps: u64,
    /// Columns rotated by the swaps.
    pub rotated: u64,
    /// Kernel calls that moved the transformation to 64-bit integers.
    pub widened: u64,
}

#[cfg(test)]
impl std::ops::AddAssign for Counters {
    fn add_assign(&mut self, o: Self) {
        self.steps += o.steps;
        self.tests += o.tests;
        self.candidates += o.candidates;
        self.nonzero += o.nonzero;
        self.r_entries += o.r_entries;
        self.swaps += o.swaps;
        self.rotated += o.rotated;
        self.widened += o.widened;
    }
}

/// One segment: its R-factor and its transformation.
#[derive(Clone, Debug, Default)]
pub(crate) struct Segment {
    /// The order $`w`$.
    pub w: usize,
    /// The R-factor, column by column.
    pub r: Vec<f64>,
    /// The transformation, row by row, after a kernel call that succeeded.
    pub v: Vec<i64>,
    /// Whether the last call changed the segment.
    pub changed: bool,
    /// The bound on the entries of the transformation at which the reduction of the segment
    /// stops early, at most $`2^{52}`$, or infinity. The 128-bit reduction caps the
    /// transformations, so that their products with the long vectors of the basis stay within
    /// reach of its global step; the next iteration continues the reduction.
    pub cap: f64,
    /// Whether a size-reduction coefficient beyond $`2^{53}`$ stops a capped reduction as the
    /// cap does, instead of failing: in 256-bit reductions, whose segments can span Gram–Schmidt
    /// norms that far apart, the exact size reduction of the next global step takes over.
    pub soft: bool,
    /// The column of the R-factor before a size reduction, restored when the cap stops it.
    saved: Vec<f64>,
    /// The transformation in double precision, rows of `stride` entries, until `wide`.
    vf: Vec<f64>,
    /// The largest absolute value in each row of `vf`.
    vmax: Vec<f64>,
    /// The row length of `vf`, `w` rounded up to a multiple of [`LANES`].
    stride: usize,
    /// Whether the transformation moved to 64-bit integers, in `v`.
    wide: bool,
    /// The nonzero coefficients of the size reduction of the current column.
    coef: Vec<(usize, f64)>,
    /// $`|R_{ii}| (1 - 2^{-50})`$, the thresholds of the size-reduction tests.
    thr: Vec<f64>,
    /// $`1 / R_{ii}`$, or not a number outside [`RECIPROCAL_RANGE`].
    inv: Vec<f64>,
    overflow: bool,
    #[cfg(test)]
    pub counters: Counters,
}

/// Whether the AVX2 kernels can run, detected once.
#[cfg(target_arch = "x86_64")]
fn avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

/// $`\mathbf{v}_k \gets \mathbf{v}_k + \sum_j x_j \mathbf{v}_j`$ over rows of `stride`
/// entries, a multiple of [`LANES`], returning the largest absolute value of the new row. Every
/// operation is exact when the caller's bound holds, so the order of the sums does not matter.
#[inline(always)]
fn axpys(v: &mut [f64], stride: usize, k: usize, coef: &[(usize, f64)]) -> f64 {
    let mut m = [0f64; LANES];
    for t in (0..stride).step_by(LANES) {
        let mut acc: [f64; LANES] = v[k * stride + t..][..LANES].try_into().unwrap();
        for &(j, x) in coef {
            let row: &[f64; LANES] = v[j * stride + t..][..LANES].try_into().unwrap();
            for (a, &b) in acc.iter_mut().zip(row) {
                *a += x * b;
            }
        }
        v[k * stride + t..][..LANES].copy_from_slice(&acc);
        for (m, a) in m.iter_mut().zip(acc) {
            let a = a.abs();
            *m = if a > *m { a } else { *m };
        }
    }
    m.into_iter().fold(0.0, |s, a| if a > s { a } else { s })
}

impl Segment {
    /// Prepares the segment for a block of order `w` and resets its transformation to the
    /// identity. The caller fills `r`.
    pub fn reset(&mut self, w: usize) {
        self.w = w;
        self.r.resize(w * w, 0.0);
        self.stride = w.next_multiple_of(LANES);
        self.vf.clear();
        self.vf.resize(w * self.stride, 0.0);
        for i in 0..w {
            self.vf[i * self.stride + i] = 1.0;
        }
        self.vmax.clear();
        self.vmax.resize(w, 1.0);
        self.v.clear();
        self.wide = false;
        self.coef.clear();
        self.changed = false;
        self.overflow = false;
        self.cap = f64::INFINITY;
        #[cfg(test)]
        {
            self.counters = Counters::default();
        }
    }

    /// Records the input of a kernel call while capturing is on.
    #[cfg(test)]
    fn capture(&self) {
        if let Some(c) = CAPTURE.lock().unwrap().as_mut() {
            let step = LOCAL_STEP.load(std::sync::atomic::Ordering::Relaxed);
            c.push((step, self.w, self.r.clone()));
        }
    }

    /// Computes the thresholds and reciprocals of the diagonal entry `i`.
    #[inline(always)]
    fn diagonal(&mut self, i: usize) {
        let b = self.r[i * self.w + i];
        self.thr[i] = b.abs() * NEAR_HALF;
        let (lo, hi) = RECIPROCAL_RANGE;
        self.inv[i] = if b.abs() >= lo && b.abs() <= hi {
            1.0 / b
        } else {
            f64::NAN
        };
    }

    /// Computes the thresholds and reciprocals of all diagonal entries.
    fn prepare(&mut self) {
        self.thr.resize(self.w, 0.0);
        self.inv.resize(self.w, 0.0);
        for i in 0..self.w {
            self.diagonal(i);
        }
    }

    /// Size-reduces $`\mathbf{b}_k`$ with respect to $`\mathbf{b}_{k-1}, \dots,
    /// \mathbf{b}_0`$, rounding half away from zero as `llround` does in BLASter, then updates
    /// the transformation once.
    #[inline(always)]
    fn size_reduce(&mut self, k: usize) -> Result<(), KernelError> {
        let w = self.w;
        #[cfg(test)]
        {
            self.counters.tests += k as u64;
        }
        self.coef.clear();
        let capped = self.cap.is_finite();
        if capped {
            self.saved.clear();
            self.saved.extend_from_slice(&self.r[k * w..=k * w + k]);
        }
        let (lo, hi) = self.r.split_at_mut(k * w);
        let col = &mut hi[..w];
        let mut top = k;
        while let Some(i) = next_candidate(col, &self.thr, top) {
            top = i;
            #[cfg(test)]
            {
                self.counters.candidates += 1;
            }
            let x = match coefficient(col[i], lo[i * w + i], self.inv[i]) {
                // Beyond the range of doubles in a soft segment: it stops here, as at the cap,
                // with the column restored.
                Err(KernelError::LargeCoefficient) if capped && self.soft => {
                    col[..=k].copy_from_slice(&self.saved[..=k]);
                    self.coef.clear();
                    return Err(KernelError::Capped);
                }
                res => res?,
            };
            if x == 0.0 {
                continue;
            }
            #[cfg(test)]
            {
                self.counters.nonzero += 1;
                self.counters.r_entries += i as u64 + 1;
            }
            for (c, &b) in col[..=i].iter_mut().zip(&lo[i * w..=i * w + i]) {
                *c += x * b;
            }
            self.coef.push((i, x));
        }
        if !self.coef.is_empty() {
            if capped {
                // The transformation stays in doubles below the cap, where `vmax` bounds its rows.
                let mut bound = self.vmax[k];
                for &(j, x) in &self.coef {
                    bound += x.abs() * self.vmax[j];
                }
                if bound > self.cap {
                    self.r[k * w..=k * w + k].copy_from_slice(&self.saved);
                    self.coef.clear();
                    return Err(KernelError::Capped);
                }
            }
            self.changed = true;
            self.update_transformation(k);
        }
        Ok(())
    }

    /// Adds the multiples in `coef` of earlier rows to row `k` of the transformation.
    #[inline(always)]
    fn update_transformation(&mut self, k: usize) {
        if !self.wide {
            let mut bound = self.vmax[k];
            for &(j, x) in &self.coef {
                bound += x.abs() * self.vmax[j];
            }
            if bound <= EXACT_BOUND {
                self.vmax[k] = axpys(&mut self.vf, self.stride, k, &self.coef);
                return;
            }
            self.widen();
        }
        let w = self.w;
        let (lo, hi) = self.v.split_at_mut(k * w);
        let mut of = false;
        for &(j, x) in &self.coef {
            let x = x as i64;
            for (a, &b) in hi[..w].iter_mut().zip(&lo[j * w..(j + 1) * w]) {
                let (p, o1) = b.overflowing_mul(x);
                let (s, o2) = a.overflowing_add(p);
                *a = s;
                of |= o1 | o2;
            }
        }
        self.overflow |= of;
    }

    /// Moves the transformation to 64-bit integers, exactly, since its entries are integers
    /// below $`2^{53}`$.
    #[cold]
    fn widen(&mut self) {
        let (w, s) = (self.w, self.stride);
        self.v.clear();
        for i in 0..w {
            self.v
                .extend(self.vf[i * s..i * s + w].iter().map(|&x| x as i64));
        }
        self.wide = true;
        #[cfg(test)]
        {
            self.counters.widened += 1;
        }
    }

    /// Swaps $`\mathbf{b}_k`$ and $`\mathbf{b}_{k+1}`$ and restores the triangular shape of the
    /// R-factor with a Givens rotation of rows $`k`$ and $`k+1`$.
    #[inline(always)]
    fn swap(&mut self, k: usize) -> Result<(), KernelError> {
        let w = self.w;
        #[cfg(test)]
        {
            self.counters.swaps += 1;
            self.counters.rotated += (w - k - 2) as u64;
        }
        let rkk = self.r[k * w + k];
        let c0 = self.r[(k + 1) * w + k];
        let s0 = self.r[(k + 1) * w + k + 1];
        let norm = (c0 * c0 + s0 * s0).sqrt();
        if !(norm.is_finite() && norm > 0.0) {
            return Err(KernelError::NonFinite);
        }
        let (c, s) = (c0 / norm, s0 / norm);
        self.r[(k + 1) * w + k] = c * rkk;
        self.r[(k + 1) * w + k + 1] = s * rkk;
        self.r[k * w + k] = norm;
        self.diagonal(k);
        self.diagonal(k + 1);
        for col in self.r[(k + 2) * w..].chunks_exact_mut(w) {
            let (a, b) = (col[k], col[k + 1]);
            col[k] = c * a + s * b;
            col[k + 1] = s * a - c * b;
        }
        let (lo, hi) = self.r.split_at_mut((k + 1) * w);
        lo[k * w..k * w + k].swap_with_slice(&mut hi[..k]);
        if self.wide {
            let (lo, hi) = self.v.split_at_mut((k + 1) * w);
            lo[k * w..(k + 1) * w].swap_with_slice(&mut hi[..w]);
        } else {
            let s = self.stride;
            let (lo, hi) = self.vf.split_at_mut((k + 1) * s);
            lo[k * s..(k + 1) * s].swap_with_slice(&mut hi[..s]);
            self.vmax.swap(k, k + 1);
        }
        self.changed = true;
        Ok(())
    }

    /// The step budget of one kernel call, far above what a terminating reduction needs.
    fn budget(&self) -> u64 {
        10_000 * (self.w as u64) * (self.w as u64) + 1_000_000
    }

    /// LLL-reduces the first `limit` vectors of the segment \[DPS25, Alg. 3\].
    #[inline(always)]
    fn lll_prefix(&mut self, delta: f64, limit: usize, steps: &mut u64) -> Result<(), KernelError> {
        let w = self.w;
        // Loop invariant: the vectors before k are LLL-reduced.
        let mut k = 1;
        while k < limit {
            *steps = steps.checked_sub(1).ok_or(KernelError::NoTermination)?;
            #[cfg(test)]
            {
                self.counters.steps += 1;
            }
            self.size_reduce(k)?;
            let a = self.r[(k - 1) * w + k - 1];
            let b = self.r[k * w + k - 1];
            let c = self.r[k * w + k];
            // Lovász' condition at k, Equation (1) of [DPS25].
            if delta * a * a <= b * b + c * c {
                k += 1;
            } else {
                self.swap(k - 1)?;
                k = (k - 1).max(1);
            }
        }
        Ok(())
    }

    /// LLL-reduces the segment.
    pub fn lll(&mut self, delta: f64) -> Result<(), KernelError> {
        #[cfg(test)]
        self.capture();
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            #[allow(unsafe_code)]
            // SAFETY: the processor supports AVX2.
            return unsafe { self.lll_avx2(delta) };
        }
        self.lll_portable(delta)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn lll_avx2(&mut self, delta: f64) -> Result<(), KernelError> {
        self.lll_portable(delta)
    }

    #[inline(always)]
    fn lll_portable(&mut self, delta: f64) -> Result<(), KernelError> {
        debug_assert!(self.cap == f64::INFINITY || self.cap <= EXACT_BOUND);
        self.prepare();
        let mut steps = self.budget();
        match self.lll_prefix(delta, self.w, &mut steps) {
            Err(KernelError::Capped) => {}
            res => res?,
        }
        self.finish()
    }

    /// Reduces the segment with deep insertions of depth `depth` \[DPS25, Alg. 4\], after LLL.
    pub fn deep_lll(
        &mut self,
        delta: f64,
        depth: usize,
        test: DeepTest,
    ) -> Result<(), KernelError> {
        #[cfg(test)]
        self.capture();
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            #[allow(unsafe_code)]
            // SAFETY: the processor supports AVX2.
            return unsafe { self.deep_lll_avx2(delta, depth, test) };
        }
        self.deep_lll_portable(delta, depth, test)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn deep_lll_avx2(
        &mut self,
        delta: f64,
        depth: usize,
        test: DeepTest,
    ) -> Result<(), KernelError> {
        self.deep_lll_portable(delta, depth, test)
    }

    #[inline(always)]
    fn deep_lll_portable(
        &mut self,
        delta: f64,
        depth: usize,
        test: DeepTest,
    ) -> Result<(), KernelError> {
        debug_assert!(self.cap == f64::INFINITY || self.cap <= EXACT_BOUND);
        self.prepare();
        let mut steps = self.budget();
        match self.deep_lll_body(delta, depth, test, &mut steps) {
            Err(KernelError::Capped) => {}
            res => res?,
        }
        self.finish()
    }

    /// The reductions of [`deep_lll`](Self::deep_lll), up to [`KernelError::Capped`].
    #[inline(always)]
    fn deep_lll_body(
        &mut self,
        delta: f64,
        depth: usize,
        test: DeepTest,
        steps: &mut u64,
    ) -> Result<(), KernelError> {
        let w = self.w;
        self.lll_prefix(delta, w, steps)?;
        // Loop invariant: the vectors before k are deep-LLL-reduced.
        let mut k = 1;
        while k < w {
            *steps = steps.checked_sub(1).ok_or(KernelError::NoTermination)?;
            #[cfg(test)]
            {
                self.counters.steps += 1;
            }
            self.size_reduce(k)?;
            // x = ||pi_i(b_k)||^2, starting with i = 0.
            let mut x: f64 = self.r[k * w..=k * w + k].iter().map(|v| v * v).sum();
            let mut position = None;
            for i in 0..k {
                let (rii, rik) = (self.r[i * w + i], self.r[k * w + i]);
                if i < depth || i + depth >= k {
                    let t = delta * rii * rii;
                    let insert = match test {
                        DeepTest::Strict => t > x,
                        DeepTest::NonStrict => x <= t,
                    };
                    if insert {
                        position = Some(i);
                        break;
                    }
                }
                x -= rik * rik;
            }
            match position {
                Some(i) => {
                    // Move b_k to position i: [b_i, ..., b_k] <- [b_k, b_i, ..., b_{k-1}].
                    while k > i {
                        k -= 1;
                        self.swap(k)?;
                    }
                    k = k.max(1);
                }
                None => k += 1,
            }
        }
        Ok(())
    }

    /// Checks for overflow and writes the transformation to `v`.
    fn finish(&mut self) -> Result<(), KernelError> {
        if self.overflow {
            return Err(KernelError::Overflow);
        }
        if !self.wide {
            let (w, s) = (self.w, self.stride);
            self.v.clear();
            for i in 0..w {
                self.v
                    .extend(self.vf[i * s..i * s + w].iter().map(|&x| x as i64));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::reference::Reference;
    use super::*;
    use crate::rng::Rng;

    /// The R-factor of a random basis of order `w`, column by column, with entries of `bits`
    /// bits and a few huge columns when `huge` is set.
    fn random_r(w: usize, bits: u32, seed: u64, huge: bool) -> Vec<f64> {
        let mut rng = Rng::new(seed);
        let b: Vec<i64> = (0..w * w)
            .map(|_| rng.range_i64(-(1 << bits), 1 << bits))
            .collect();
        let mut b = crate::IntMatrix::from_vec(w, w, b).unwrap();
        if huge {
            for j in 0..w / 8 {
                for x in b.row_mut(j * 8) {
                    *x <<= 20;
                }
            }
        }
        let rf = crate::gso::r_factor::<f64>(&b).unwrap();
        let mut r = vec![0.0; w * w];
        for j in 0..w {
            for i in 0..=j {
                r[j * w + i] = rf.get(i, j);
            }
        }
        r
    }

    fn same(seg: &Segment, reference: &Reference) {
        assert_eq!(seg.changed, reference.changed);
        assert_eq!(seg.v, reference.v);
        let bits = |r: &[f64]| r.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&seg.r), bits(&reference.r));
    }

    /// The kernels give the results of the reference kernels bit for bit, also when the
    /// transformation moves to 64-bit integers.
    #[test]
    fn kernels_match_the_reference() {
        let mut widened = 0;
        for (w, bits, huge) in [
            (2, 10, false),
            (7, 20, false),
            (16, 30, false),
            (33, 25, true),
            (48, 40, false),
            (64, 30, true),
            (80, 30, false),
            (100, 25, true),
        ] {
            for seed in 0..4 {
                let r = random_r(w, bits, seed, huge);
                for depth in [0, 4] {
                    let mut seg = Segment::default();
                    seg.reset(w);
                    seg.r.copy_from_slice(&r);
                    let mut reference = Reference::default();
                    reference.reset(w);
                    reference.r.copy_from_slice(&r);
                    let (a, b) = if depth == 0 {
                        (seg.lll(0.99), reference.lll(0.99))
                    } else {
                        (
                            seg.deep_lll(0.99, depth, DeepTest::Strict),
                            reference.deep_lll(0.99, depth, DeepTest::Strict),
                        )
                    };
                    assert_eq!(a, b, "w {w} seed {seed} depth {depth}");
                    if a.is_ok() {
                        same(&seg, &reference);
                    }
                    widened += seg.counters.widened;
                }
            }
        }
        assert_eq!(widened, 0);
        // Column 1 gets the coefficient -2^51 and column 2 the coefficients -3 and -2^51, whose
        // bound 2^53 + 1 moves the transformation to 64-bit integers, with the exact row
        // (2^52, -3, 1).
        let p51 = (1u64 << 51) as f64;
        let cases: [(usize, Vec<f64>); 2] = [
            (2, vec![1.0, 0.0, 1.5 * p51, 1.0]),
            (3, vec![1.0, 0.0, 0.0, p51, 1.0, 0.0, p51, 3.0, 1.0]),
        ];
        for (w, r) in cases {
            let mut seg = Segment::default();
            seg.reset(w);
            seg.r.copy_from_slice(&r);
            let mut reference = Reference::default();
            reference.reset(w);
            reference.r.copy_from_slice(&r);
            assert_eq!(seg.lll(0.99), reference.lll(0.99));
            same(&seg, &reference);
            widened += seg.counters.widened;
        }
        assert_eq!(widened, 1);
        let mut seg = Segment::default();
        seg.reset(3);
        seg.r
            .copy_from_slice(&[1.0, 0.0, 0.0, p51, 1.0, 0.0, p51, 3.0, 1.0]);
        seg.lll(0.99).unwrap();
        assert_eq!(&seg.v[6..], &[1 << 52, -3, 1]);
    }

    /// Every entry of a double-precision update below the bound is exact, and the bound stops
    /// before the first entry that is not.
    #[test]
    fn updates_are_exact_below_the_bound() {
        let stride = LANES;
        let mut v = vec![0.0; 2 * stride];
        v[0] = (1u64 << 26) as f64 + 1.0;
        v[1] = -((1u64 << 26) as f64) - 3.0;
        v[stride] = 5.0;
        let x = (1u64 << 26) as f64 - 1.0;
        let m = axpys(&mut v, stride, 1, &[(0, x)]);
        let exact0 = 5i128 + ((1i128 << 26) - 1) * ((1i128 << 26) + 1);
        let exact1 = ((1i128 << 26) - 1) * (-(1i128 << 26) - 3);
        assert_eq!(v[stride] as i128, exact0);
        assert_eq!(v[stride + 1] as i128, exact1);
        assert_eq!(m as i128, exact0.abs().max(exact1.abs()));
        // The bound keeps a factor 2 of margin for sums of up to 2^20 terms.
        const { assert!(EXACT_BOUND * (1.0 + 1_048_576.0 * f64::EPSILON) < MAX_COEFF) };
    }

    /// The test without division decides as the division does, around one half.
    #[test]
    fn the_division_free_test_agrees_with_the_division() {
        let mut rng = Rng::new(9);
        for _ in 0..100_000 {
            let b = (rng.range_i64(1, 1 << 40) as f64) * 2f64.powi(rng.range_i64(-30, 30) as i32);
            // a/b within a few ulps of one half, and anywhere below.
            let a = if rng.range_i64(0, 2) == 0 {
                let mut a = b * 0.5;
                for _ in 0..rng.range_i64(0, 8) {
                    a = a.next_down();
                }
                a
            } else {
                b * (rng.range_i64(0, 1 << 20) as f64) / (1u64 << 21) as f64
            };
            for (a, b) in [(a, b), (-a, b), (a, -b), (-a, -b)] {
                if 2.0 * a.abs() < b.abs() * NEAR_HALF {
                    assert_eq!((-a / b).round(), 0.0, "a {a:e} b {b:e}");
                }
            }
        }
    }
}
