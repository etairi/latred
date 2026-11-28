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
}

/// The largest rounding coefficient applied in floating point, $`2^{53}`$.
const MAX_COEFF: f64 = 9_007_199_254_740_992.0;

/// One segment: its R-factor, its transformation, and the work counters of the kernels.
#[derive(Clone, Debug, Default)]
pub(crate) struct Segment {
    /// The order $`w`$.
    pub w: usize,
    /// The R-factor, column by column.
    pub r: Vec<f64>,
    /// The transformation, row by row.
    pub v: Vec<i64>,
    /// Whether the last call changed the segment.
    pub changed: bool,
    overflow: bool,
}

impl Segment {
    /// Prepares the segment for a block of order `w` and resets its transformation to the
    /// identity. The caller fills `r`.
    pub fn reset(&mut self, w: usize) {
        self.w = w;
        self.r.resize(w * w, 0.0);
        self.v.clear();
        self.v.resize(w * w, 0);
        for i in 0..w {
            self.v[i * w + i] = 1;
        }
        self.changed = false;
        self.overflow = false;
    }

    #[inline]
    fn rr(&self, i: usize, j: usize) -> f64 {
        self.r[j * self.w + i]
    }

    /// Replaces $`\mathbf{b}_j`$ by $`\mathbf{b}_j + x \mathbf{b}_i`$ for $`i < j`$.
    #[inline]
    fn add_multiple(&mut self, i: usize, j: usize, x: i64) {
        let w = self.w;
        let xf = x as f64;
        let (lo, hi) = self.r.split_at_mut(j * w);
        for (a, &b) in hi[..=i].iter_mut().zip(&lo[i * w..=i * w + i]) {
            *a += xf * b;
        }
        let (lo, hi) = self.v.split_at_mut(j * w);
        let mut of = false;
        for (a, &b) in hi[..w].iter_mut().zip(&lo[i * w..(i + 1) * w]) {
            let (p, o1) = b.overflowing_mul(x);
            let (s, o2) = a.overflowing_add(p);
            *a = s;
            of |= o1 | o2;
        }
        self.overflow |= of;
        self.changed = true;
    }

    /// Size-reduces $`\mathbf{b}_j`$ with respect to $`\mathbf{b}_i`$, $`i < j`$, rounding half
    /// away from zero as `llround` does in BLASter.
    #[inline]
    fn size_reduce(&mut self, i: usize, j: usize) -> Result<(), KernelError> {
        let q = -self.rr(i, j) / self.rr(i, i);
        if !q.is_finite() {
            return Err(KernelError::NonFinite);
        }
        let x = q.round();
        if x == 0.0 {
            return Ok(());
        }
        if x.abs() > MAX_COEFF {
            return Err(KernelError::LargeCoefficient);
        }
        self.add_multiple(i, j, x as i64);
        Ok(())
    }

    /// Swaps $`\mathbf{b}_k`$ and $`\mathbf{b}_{k+1}`$ and restores the triangular shape of the
    /// R-factor with a Givens rotation of rows $`k`$ and $`k+1`$.
    fn swap(&mut self, k: usize) -> Result<(), KernelError> {
        let w = self.w;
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
        for col in k + 2..w {
            let a = self.r[col * w + k];
            let b = self.r[col * w + k + 1];
            self.r[col * w + k] = c * a + s * b;
            self.r[col * w + k + 1] = s * a - c * b;
        }
        let (lo, hi) = self.r.split_at_mut((k + 1) * w);
        lo[k * w..k * w + k].swap_with_slice(&mut hi[..k]);
        let (lo, hi) = self.v.split_at_mut((k + 1) * w);
        lo[k * w..(k + 1) * w].swap_with_slice(&mut hi[..w]);
        self.changed = true;
        Ok(())
    }

    /// The step budget of one kernel call, far above what a terminating reduction needs.
    fn budget(&self) -> u64 {
        10_000 * (self.w as u64) * (self.w as u64) + 1_000_000
    }

    /// LLL-reduces the first `limit` vectors of the segment \[DPS25, Alg. 3\].
    fn lll_prefix(&mut self, delta: f64, limit: usize, steps: &mut u64) -> Result<(), KernelError> {
        // Loop invariant: the vectors before k are LLL-reduced.
        let mut k = 1;
        while k < limit {
            *steps = steps.checked_sub(1).ok_or(KernelError::NoTermination)?;
            for i in (0..k).rev() {
                self.size_reduce(i, k)?;
            }
            let a = self.rr(k - 1, k - 1);
            let b = self.rr(k - 1, k);
            let c = self.rr(k, k);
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
        let mut steps = self.budget();
        self.lll_prefix(delta, self.w, &mut steps)?;
        self.finish()
    }

    /// Reduces the segment with deep insertions of depth `depth` \[DPS25, Alg. 4\], after LLL.
    pub fn deep_lll(
        &mut self,
        delta: f64,
        depth: usize,
        test: DeepTest,
    ) -> Result<(), KernelError> {
        let w = self.w;
        let mut steps = self.budget();
        self.lll_prefix(delta, w, &mut steps)?;
        // Loop invariant: the vectors before k are deep-LLL-reduced.
        let mut k = 1;
        while k < w {
            steps = steps.checked_sub(1).ok_or(KernelError::NoTermination)?;
            for i in (0..k).rev() {
                self.size_reduce(i, k)?;
            }
            // x = ||pi_i(b_k)||^2, starting with i = 0.
            let mut x: f64 = self.r[k * w..=k * w + k].iter().map(|v| v * v).sum();
            let mut position = None;
            for i in 0..k {
                if i < depth || i + depth >= k {
                    let t = delta * self.rr(i, i) * self.rr(i, i);
                    let insert = match test {
                        DeepTest::Strict => t > x,
                        DeepTest::NonStrict => x <= t,
                    };
                    if insert {
                        position = Some(i);
                        break;
                    }
                }
                x -= self.rr(i, k) * self.rr(i, k);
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
        self.finish()
    }

    fn finish(&self) -> Result<(), KernelError> {
        if self.overflow {
            Err(KernelError::Overflow)
        } else {
            Ok(())
        }
    }
}
