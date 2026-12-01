//! Gram–Schmidt data of a basis through the R-factor of a QR decomposition.
//!
//! For basis rows $`\mathbf{b}_1, \dots, \mathbf{b}_n`$ with Gram–Schmidt vectors
//! $`\mathbf{b}_1^*, \dots, \mathbf{b}_n^*`$, the R-factor is the upper-triangular $`n \times n`$
//! matrix $`\mathbf{R}`$ with
//!
//! ```math
//! R_{ii} = \|\mathbf{b}_i^*\|, \qquad
//! R_{ij} = \frac{\langle \mathbf{b}_j, \mathbf{b}_i^* \rangle}{\|\mathbf{b}_i^*\|} \quad (i < j),
//! ```
//!
//! so that $`\mu_{ji} = R_{ij} / R_{ii}`$. It is computed with Householder reflections, in double
//! precision ([`f64`]) or in double-double precision ([`Dd`]). The methods of [`RFactor`] count
//! indices from 0, so `diag(0)` is $`R_{11}`$.

use std::ops::{Add, Div, Mul, Neg, Sub};

use rayon::prelude::*;

use num_traits::{FromPrimitive, ToPrimitive};

use crate::dd::Dd;
use crate::{BigInt, BigMatrix, Error, IntMatrix, Result};

/// The real number types the R-factor can be computed in.
pub trait Real:
    Copy
    + Send
    + Sync
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// Zero.
    fn zero() -> Self;
    /// The integer `x`, exactly where the type allows it.
    fn from_i64(x: i64) -> Self;
    /// The square root.
    fn sqrt(self) -> Self;
    /// The nearest double.
    fn to_f64(self) -> f64;
    /// Whether the value is finite.
    fn is_finite(self) -> bool;
    /// The unit roundoff of the type.
    fn epsilon() -> f64;
}

impl Real for f64 {
    fn zero() -> Self {
        0.0
    }
    fn from_i64(x: i64) -> Self {
        x as f64
    }
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
    fn epsilon() -> f64 {
        f64::EPSILON / 2.0
    }
}

impl Real for Dd {
    fn zero() -> Self {
        Dd::ZERO
    }
    fn from_i64(x: i64) -> Self {
        Dd::from_i64(x)
    }
    fn sqrt(self) -> Self {
        Dd::sqrt(self)
    }
    fn to_f64(self) -> f64 {
        Dd::to_f64(self)
    }
    fn is_finite(self) -> bool {
        Dd::is_finite(self)
    }
    fn epsilon() -> f64 {
        (-104f64).exp2()
    }
}

/// An upper-triangular R-factor with a nonnegative diagonal.
#[derive(Clone, Debug)]
pub struct RFactor<T> {
    n: usize,
    /// Row-major n × n storage. Entries below the diagonal are zero.
    data: Vec<T>,
}

impl<T: Real> RFactor<T> {
    /// The rank $`n`$.
    pub fn n(&self) -> usize {
        self.n
    }

    /// The entry in row `i` and column `j`, counted from 0, which is zero below the diagonal.
    pub fn get(&self, i: usize, j: usize) -> T {
        self.data[i * self.n + j]
    }

    /// The diagonal entry in row `i`, counted from 0: the norm of the Gram–Schmidt vector of
    /// basis row `i`.
    pub fn diag(&self, i: usize) -> T {
        self.data[i * self.n + i]
    }

    /// The R-factor with the row-major n × n entries `data`, for tests.
    #[cfg(test)]
    pub(crate) fn from_row_major(n: usize, data: Vec<T>) -> Self {
        assert_eq!(data.len(), n * n);
        RFactor { n, data }
    }
}

/// Work above which the reflections of one column are applied in parallel.
const PARALLEL_WORK: usize = 1 << 15;

/// The R-factor of the basis whose rows are `b`, computed with Householder reflections in the
/// precision of `T`.
///
/// Fails with [`Error::NotFullRank`] when the rows are linearly dependent at the precision of
/// `T`: when some $`\|\mathbf{b}_k^*\| \le 16 n \varepsilon \|\mathbf{b}_k\|`$ for the unit
/// roundoff $`\varepsilon`$ of `T`, a norm that rounding errors alone can produce. Fails with
/// [`Error::Overflow`] when a value is not finite.
pub fn r_factor<T: Real>(b: &IntMatrix) -> Result<RFactor<T>> {
    let (n, d) = (b.nrows(), b.ncols());
    if n > d {
        return Err(Error::NotFullRank);
    }
    let a = b.as_slice().iter().map(|&x| T::from_i64(x)).collect();
    let norms = b
        .rows()
        .map(|r| {
            r.iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum::<f64>()
                .sqrt()
        })
        .collect::<Vec<f64>>();
    decompose(a, &norms, n, d)
}

/// [`r_factor`] in double-double precision for a basis with entries of any size, each rounded to
/// the nearest double-double.
pub(crate) fn r_factor_big(b: &BigMatrix) -> Result<RFactor<Dd>> {
    let (n, d) = (b.nrows(), b.ncols());
    if n > d {
        return Err(Error::NotFullRank);
    }
    let a = b.as_slice().par_iter().map(big_to_dd).collect();
    let norms = b
        .rows()
        .map(|r| {
            r.iter()
                .map(|x| x.to_f64().unwrap_or(f64::INFINITY).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .collect::<Vec<f64>>();
    decompose(a, &norms, n, d)
}

/// The double-double nearest to `x`, or an infinite one beyond the range of doubles.
fn big_to_dd(x: &BigInt) -> Dd {
    let hi = x.to_f64().unwrap_or(f64::INFINITY);
    match BigInt::from_f64(hi) {
        Some(h) => Dd::from_f64(hi) + Dd::from_f64((x - h).to_f64().unwrap_or(0.0)),
        None => Dd::from_f64(hi),
    }
}

/// The R-factor of the row-major n × d matrix `a`, whose rows have the Euclidean `norms`, see
/// [`r_factor`].
fn decompose<T: Real>(mut a: Vec<T>, norms: &[f64], n: usize, d: usize) -> Result<RFactor<T>> {
    // Row j of `a` holds basis vector j, which is column j of the matrix being decomposed.
    let mut r = vec![T::zero(); n * n];
    let mut v = vec![T::zero(); d];
    for k in 0..n {
        let len = d - k;
        let x = &a[k * d + k..(k + 1) * d];
        let mut norm2 = T::zero();
        for &xi in x {
            norm2 = norm2 + xi * xi;
        }
        let norm = norm2.sqrt();
        if !norm.is_finite() {
            return Err(Error::Overflow(
                "non-finite value in the QR decomposition".into(),
            ));
        }
        if norm.to_f64() <= 16.0 * n as f64 * T::epsilon() * norms[k] {
            return Err(Error::NotFullRank);
        }
        // Reflect x onto alpha e_1 with alpha = -sign(x_0) ||x||, the stable choice.
        let alpha = if x[0] < T::zero() { norm } else { -norm };
        v[..len].copy_from_slice(x);
        v[0] = v[0] - alpha;
        let mut vtv = T::zero();
        for &vi in &v[..len] {
            vtv = vtv + vi * vi;
        }
        r[k * n + k] = alpha;
        if vtv.to_f64() != 0.0 && k + 1 < n {
            let v = &v[..len];
            let reflect = |row: &mut [T]| {
                let y = &mut row[k..];
                let mut w = T::zero();
                for (&vi, &yi) in v.iter().zip(y.iter()) {
                    w = w + vi * yi;
                }
                let f = (w + w) / vtv;
                for (yi, &vi) in y.iter_mut().zip(v) {
                    *yi = *yi - f * vi;
                }
            };
            let rest = &mut a[(k + 1) * d..];
            if (n - k - 1) * len >= PARALLEL_WORK {
                rest.par_chunks_mut(d).for_each(reflect);
            } else {
                rest.chunks_mut(d).for_each(reflect);
            }
        }
        for j in k + 1..n {
            r[k * n + j] = a[j * d + k];
        }
    }
    // Make the diagonal nonnegative by flipping the sign of whole rows of R.
    for i in 0..n {
        if r[i * n + i] < T::zero() {
            for j in i..n {
                r[i * n + j] = -r[i * n + j];
            }
        }
    }
    Ok(RFactor { n, data: r })
}
