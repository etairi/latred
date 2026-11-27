use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive, Zero};

use crate::dd::Dd;
use crate::gso::r_factor;
use crate::{Error, IntMatrix, Result};

/// The LLL conditions a basis is checked against.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LllConditions {
    /// The Lovász parameter δ.
    pub delta: f64,
    /// The size-reduction bound η on |μ<sub>ij</sub>|, 0.51 by default as in fplll.
    pub eta: f64,
    /// Relative slack: Lovász' condition is accepted down to δ(1 − tolerance) and size
    /// reduction up to η + tolerance, so that rounding in the reduction does not fail a check.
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
#[derive(Clone, Debug, PartialEq)]
pub struct LllReport {
    /// The rank.
    pub n: usize,
    /// The largest |μ<sub>ij</sub>| over i > j, or 0 for n = 1.
    pub max_mu: f64,
    /// The smallest Lovász ratio (μ<sub>k,k−1</sub><sup>2</sup> ‖**b**<sub>k−1</sub><sup>\*</sup>‖<sup>2</sup> + ‖**b**<sub>k</sub><sup>\*</sup>‖<sup>2</sup>) / ‖**b**<sub>k−1</sub><sup>\*</sup>‖<sup>2</sup>, or +∞ for n = 1.
    pub min_lovasz: f64,
    /// The index k (from 1) of the smallest Lovász ratio, or 0 for n = 1.
    pub lovasz_index: usize,
    /// Whether |μ<sub>ij</sub>| ≤ η for all i > j.
    pub size_reduced: bool,
    /// Whether every Lovász ratio is at least δ.
    pub weakly_reduced: bool,
    /// Whether the check was exact (fraction-free) or in double-double arithmetic.
    pub exact: bool,
}

impl LllReport {
    /// Whether the basis is δ-LLL-reduced: size-reduced and weakly reduced.
    pub fn lll_reduced(&self) -> bool {
        self.size_reduced && self.weakly_reduced
    }
}

/// The LLL report of the basis whose rows are `b`, from a double-double R-factor.
pub fn lll_report(b: &IntMatrix, c: &LllConditions) -> Result<LllReport> {
    let r = r_factor::<Dd>(b)?;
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
    Ok(LllReport {
        n,
        max_mu,
        min_lovasz,
        lovasz_index: index,
        size_reduced: max_mu <= c.eta + c.tolerance,
        weakly_reduced: min_lovasz >= c.delta * (1.0 - c.tolerance),
        exact: false,
    })
}

/// The LLL report of the basis whose rows are `b`, computed exactly with the fraction-free
/// Gram–Schmidt quantities d<sub>i</sub> (the leading minors of the Gram matrix) and
/// λ<sub>ij</sub> = d<sub>j</sub> μ<sub>ij</sub>, which are integers. The cost is O(n<sup>3</sup>)
/// operations on integers of O(n log ‖**B**‖) bits, so it is meant for small ranks.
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
