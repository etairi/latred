use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive, Zero};

use crate::dd::Dd;
use crate::gso::{RFactor, r_factor, r_factor_big};
use crate::{BigMatrix, Error, IntMatrix, Result};

/// The LLL conditions a basis is checked against.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LllConditions {
    /// The Lovász parameter $`\delta`$.
    pub delta: f64,
    /// The size-reduction bound $`\eta`$ on $`|\mu_{ij}|`$, 0.51 by default as in fplll.
    pub eta: f64,
    /// The slack $`t`$ for rounding in the reduction: Lovász' condition is accepted down to
    /// $`\delta(1 - t)`$ and size reduction up to $`\eta + t`$.
    pub tolerance: f64,
}

impl Default for LllConditions {
    fn default() -> Self {
        LllConditions {
            delta: 0.99,
            eta: 0.51,
            tolerance: 1e-9,
        }
    }
}

/// How a basis satisfies the LLL conditions.
///
/// A basis $`\mathbf{b}_1, \dots, \mathbf{b}_n`$ with Gram–Schmidt vectors $`\mathbf{b}_i^*`$ and
/// coefficients $`\mu_{ij}`$ is size-reduced when $`|\mu_{ij}| \le \eta`$ for all $`i > j`$, and
/// weakly reduced when every Lovász ratio
///
/// ```math
/// L_k = \frac{\mu_{k,k-1}^2 \|\mathbf{b}_{k-1}^*\|^2 + \|\mathbf{b}_k^*\|^2}{\|\mathbf{b}_{k-1}^*\|^2},
/// \qquad 2 \le k \le n,
/// ```
///
/// is at least $`\delta`$. It is $`\delta`$-LLL-reduced when it is both. Both checks allow the
/// slack of [`LllConditions::tolerance`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct LllReport {
    /// The rank $`n`$.
    pub n: usize,
    /// The largest $`|\mu_{ij}|`$ over $`i > j`$, or 0 for $`n = 1`$.
    pub max_mu: f64,
    /// The smallest Lovász ratio $`L_k`$, or $`+\infty`$ for $`n = 1`$.
    pub min_lovasz: f64,
    /// The index $`k`$ (from 1) of the smallest Lovász ratio, or 0 for $`n = 1`$.
    pub lovasz_index: usize,
    /// Whether $`|\mu_{ij}| \le \eta`$ for all $`i > j`$.
    pub size_reduced: bool,
    /// Whether $`L_k \ge \delta`$ for all $`k`$.
    pub weakly_reduced: bool,
    /// Whether the check was exact (fraction-free) or in double-double arithmetic.
    pub exact: bool,
    /// An estimate of the rounding errors of the double-double R-factor, relative to the diagonal
    /// entry of their row, and so of the errors of the $`\mu_{ij}`$: the largest difference
    /// between two decompositions of the basis, with its coordinates in the given and in the
    /// reverse order, which give the same R-factor in exact arithmetic but other rounding
    /// errors. 0 for the exact check, and infinite when the second decomposition fails.
    pub error: f64,
    /// Whether the two conditions are decided despite these errors: always for the exact check,
    /// and for the double-double one when `max_mu` is further than `error` from its bound and
    /// `min_lovasz` further than six times `error`, which bounds the error of a Lovász ratio of
    /// about one. This is an estimate, not a proof. On size-reduced q-ary bases of dimension 1024
    /// with moduli of 52 bits and more, the double-double check reported violations of the
    /// conditions that FLINT's certificates refuted, and is uncertain there.
    pub certain: bool,
}

impl LllReport {
    /// Whether the basis is $`\delta`$-LLL-reduced: size-reduced and weakly reduced.
    pub fn lll_reduced(&self) -> bool {
        self.size_reduced && self.weakly_reduced
    }
}

/// The LLL report of the basis whose rows are `b`, from a double-double R-factor.
///
/// This is not a proof: the coefficients and ratios carry the rounding errors of a Householder
/// QR decomposition in double-double arithmetic, about 106 bits, so a basis within those errors
/// of a threshold can be reported either way. [`lll_report_exact`] is exact.
pub fn lll_report(b: &IntMatrix, c: &LllConditions) -> Result<LllReport> {
    let rdd = r_factor::<Dd>(b)?;
    let mut report = report_from_r(&rdd, c);
    let mut rev = b.clone();
    for i in 0..rev.nrows() {
        rev.row_mut(i).reverse();
    }
    settle(&mut report, &rdd, r_factor::<Dd>(&rev).ok().as_ref(), c);
    Ok(report)
}

/// [`lll_report`] for a basis with entries of any size, each rounded to the nearest
/// double-double.
pub fn lll_report_big(b: &BigMatrix, c: &LllConditions) -> Result<LllReport> {
    let rdd = r_factor_big(b)?;
    let mut report = report_from_r(&rdd, c);
    let rows: Vec<Vec<_>> = b
        .rows()
        .map(|r| r.iter().rev().cloned().collect())
        .collect();
    let rev = BigMatrix::from_rows(&rows)?;
    settle(&mut report, &rdd, r_factor_big(&rev).ok().as_ref(), c);
    Ok(report)
}

/// Sets `report.error` from the difference of the R-factors `a` and `b` of one basis, and
/// `report.certain` from it, see [`LllReport::certain`].
fn settle(report: &mut LllReport, a: &RFactor<Dd>, b: Option<&RFactor<Dd>>, c: &LllConditions) {
    report.error = difference(a, b);
    let e = report.error;
    let size = (report.max_mu - (c.eta + c.tolerance)).abs() > e || report.n < 2;
    let weak = (report.min_lovasz - c.delta * (1.0 - c.tolerance)).abs() > 6.0 * e || report.n < 2;
    report.certain = e.is_finite() && size && weak;
}

/// The largest difference of the R-factors `a` and `b` of one basis, relative to the diagonal
/// entry of each row and up to the signs of the entries, or infinity without `b`.
fn difference(a: &RFactor<Dd>, b: Option<&RFactor<Dd>>) -> f64 {
    let Some(b) = b else {
        return f64::INFINITY;
    };
    let n = a.n();
    let mut e = 0.0f64;
    for i in 0..n {
        let rii = a.diag(i).to_f64().abs();
        for j in i..n {
            let d = (a.get(i, j).abs() - b.get(i, j).abs()).to_f64().abs() / rii;
            if !d.is_finite() {
                return f64::INFINITY;
            }
            e = e.max(d);
        }
    }
    e
}

/// The LLL report from a double-double R-factor.
fn report_from_r(r: &RFactor<Dd>, c: &LllConditions) -> LllReport {
    let n = r.n();
    let mut max_mu = Dd::ZERO;
    for i in 0..n {
        let rii = r.diag(i);
        for j in i + 1..n {
            let mu = (r.get(i, j) / rii).abs();
            if mu > max_mu {
                max_mu = mu;
            }
        }
    }
    let (mut min_lovasz, mut index) = (f64::INFINITY, 0);
    for k in 1..n {
        let a = r.get(k - 1, k);
        let bk = r.diag(k);
        let prev = r.diag(k - 1);
        let ratio = ((a * a + bk * bk) / (prev * prev)).to_f64();
        if ratio < min_lovasz {
            min_lovasz = ratio;
            index = k + 1;
        }
    }
    let max_mu = max_mu.to_f64();
    LllReport {
        n,
        max_mu,
        min_lovasz,
        lovasz_index: index,
        size_reduced: max_mu <= c.eta + c.tolerance,
        weakly_reduced: min_lovasz >= c.delta * (1.0 - c.tolerance),
        exact: false,
        error: 0.0,
        certain: true,
    }
}

/// The LLL report of the basis whose rows are `b`, computed exactly with the fraction-free
/// Gram–Schmidt quantities, which are integers: the leading principal minors $`d_i`$ of the Gram
/// matrix and $`\lambda_{ij} = d_j \mu_{ij}`$. The cost is $`O(n^3)`$ operations on integers of
/// $`O(n \log \|\mathbf{B}\|)`$ bits, for the largest norm $`\|\mathbf{B}\|`$ of a row, so it is
/// meant for small ranks.
pub fn lll_report_exact(b: &IntMatrix, c: &LllConditions) -> Result<LllReport> {
    let n = b.nrows();
    let gram: Vec<Vec<BigInt>> = (0..n)
        .map(|i| {
            (0..=i)
                .map(|j| {
                    b.row(i)
                        .iter()
                        .zip(b.row(j))
                        .fold(BigInt::zero(), |acc, (&x, &y)| {
                            acc + BigInt::from(x as i128 * y as i128)
                        })
                })
                .collect()
        })
        .collect();
    report_from_gram(&gram, c)
}

/// [`lll_report_exact`] for a basis with entries of any size.
pub fn lll_report_exact_big(b: &BigMatrix, c: &LllConditions) -> Result<LllReport> {
    let n = b.nrows();
    let gram: Vec<Vec<BigInt>> = (0..n)
        .map(|i| {
            (0..=i)
                .map(|j| b.row(i).iter().zip(b.row(j)).map(|(x, y)| x * y).sum())
                .collect()
        })
        .collect();
    report_from_gram(&gram, c)
}

/// The exact LLL report from the lower triangle of the Gram matrix, `gram[i][j]` for `j <= i`.
fn report_from_gram(gram: &[Vec<BigInt>], c: &LllConditions) -> Result<LllReport> {
    let n = gram.len();
    // d[i + 1] = d_i with d[0] = 1; lam[i][j] = λ_ij for j < i (0-indexed).
    let mut d = vec![BigInt::from(1); n + 1];
    let mut lam: Vec<Vec<BigInt>> = (0..n).map(|i| vec![BigInt::zero(); i]).collect();
    for i in 0..n {
        for j in 0..=i {
            let mut u = gram[i][j].clone();
            for k in 0..j {
                u = (&d[k + 1] * &u - &lam[i][k] * &lam[j][k]) / &d[k];
            }
            if j < i {
                lam[i][j] = u;
            } else {
                if u.is_zero() {
                    return Err(Error::NotFullRank);
                }
                d[i + 1] = u;
            }
        }
    }
    let (eta_num, eta_den) = f64_ratio(c.eta + c.tolerance);
    let (delta_num, delta_den) = f64_ratio(c.delta * (1.0 - c.tolerance));
    let mut size_reduced = true;
    let mut max_mu = 0.0f64;
    for row in &lam {
        for (j, l) in row.iter().enumerate() {
            let a = l.abs();
            if &a * &eta_den > &eta_num * &d[j + 1] {
                size_reduced = false;
            }
            max_mu = max_mu.max(ratio_f64(&a, &d[j + 1]));
        }
    }
    let (mut weakly_reduced, mut min_lovasz, mut index) = (true, f64::INFINITY, 0);
    for k in 1..n {
        // Lovász at (k-1, k): δ d_{k-1}^2 <= d_k d_{k-2} + λ_{k,k-1}^2 (0-indexed, d_{-1} = 1).
        let lhs = &d[k + 1] * &d[k - 1] + &lam[k][k - 1] * &lam[k][k - 1];
        let dk1 = &d[k] * &d[k];
        if &lhs * &delta_den < &delta_num * &dk1 {
            weakly_reduced = false;
        }
        let ratio = ratio_f64(&lhs, &dk1);
        if ratio < min_lovasz {
            min_lovasz = ratio;
            index = k + 1;
        }
    }
    Ok(LllReport {
        n,
        max_mu,
        min_lovasz,
        lovasz_index: index,
        size_reduced,
        weakly_reduced,
        exact: true,
        error: 0.0,
        certain: true,
    })
}

/// The double `x > 0` as an exact fraction (numerator, denominator).
fn f64_ratio(x: f64) -> (BigInt, BigInt) {
    assert!(
        x.is_finite() && x > 0.0,
        "parameters must be positive and finite"
    );
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i64;
    let frac = bits & ((1u64 << 52) - 1);
    let (mant, e) = if exp == 0 {
        (frac, -1074)
    } else {
        (frac | (1 << 52), exp - 1075)
    };
    let mant = BigInt::from(mant);
    if e >= 0 {
        (mant << e as usize, BigInt::from(1))
    } else {
        (mant, BigInt::from(1) << (-e) as usize)
    }
}

/// num / den as a double, for den > 0 and numbers of any size.
fn ratio_f64(num: &BigInt, den: &BigInt) -> f64 {
    if num.is_zero() {
        return 0.0;
    }
    let shift = num.bits() as i64 - den.bits() as i64 - 64;
    let q = if shift >= 0 {
        num / (den << shift as usize)
    } else {
        (num << (-shift) as usize) / den
    };
    q.to_f64().unwrap_or(f64::NAN) * (shift as f64).exp2()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn certainty_of_the_double_double_check() {
        let c = LllConditions::default();
        // A reduced basis: certain.
        let id = IntMatrix::identity(6);
        let r = lll_report(&id, &c).unwrap();
        assert!(r.lll_reduced() && r.certain && !r.exact);
        // Nearly parallel rows (determinant 1): the double-double decompositions agree, and
        // mu = 1 - 2^-40 to about 2^-50 as the exact check says.
        let big = 1i64 << 40;
        let close = IntMatrix::from_rows(&[[big, 1], [big - 1, 1]]).unwrap();
        let (r, e) = (
            lll_report(&close, &c).unwrap(),
            lll_report_exact(&close, &c).unwrap(),
        );
        assert!(r.certain && e.certain && !r.size_reduced && !e.size_reduced);
        assert!((r.max_mu - e.max_mu).abs() < 1e-12);
        // A Lovasz ratio of 1.0625, 0.0725 above delta, and two R-factors 0.05 apart relative to
        // the diagonal, which can move it by 0.3: uncertain. 1e-6 apart: certain.
        let dd = |v: &[f64]| v.iter().map(|&x| Dd::from_f64(x)).collect::<Vec<_>>();
        let a = RFactor::from_row_major(2, dd(&[2.0, 0.5, 0.0, 2.0]));
        let mut r = report_from_r(&a, &c);
        assert!(r.lll_reduced() && (r.min_lovasz - 1.0625).abs() < 1e-12);
        let far = RFactor::from_row_major(2, dd(&[2.0, 0.6, 0.0, 2.0]));
        settle(&mut r, &a, Some(&far), &c);
        assert!((r.error - 0.05).abs() < 1e-12 && !r.certain);
        let near = RFactor::from_row_major(2, dd(&[2.0, 0.5 + 2e-6, 0.0, 2.0]));
        settle(&mut r, &a, Some(&near), &c);
        assert!(r.certain);
        settle(&mut r, &a, None, &c);
        assert!(!r.certain && r.error.is_infinite());
    }
}
