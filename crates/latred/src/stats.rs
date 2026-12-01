//! Quality measures of a basis.
//!
//! The profile of a basis $`\mathbf{b}_1, \dots, \mathbf{b}_n`$ of a lattice $`\Lambda`$ is
//! $`(\ell_1, \dots, \ell_n)`$ with $`\ell_i = \lg \|\mathbf{b}_i^*\|`$, for the binary logarithm
//! $`\lg`$ and the Gram–Schmidt vectors $`\mathbf{b}_i^*`$. The slope, the root Hermite factor and
//! the potential follow the formulas of BLASter's `stats.py` \[DPS25\], so that the numbers of the
//! two libraries compare directly.
//!
//! \[DPS25\] L. Ducas, L. N. Pulles, M. Stevens. Towards a Modern LLL Implementation. ASIACRYPT
//! 2025. <https://eprint.iacr.org/2025/774>

use crate::dd::Dd;
use crate::gso::{Real, r_factor, r_factor_big};
use crate::{BigMatrix, Error, IntMatrix, Result};

/// The profile of the basis whose rows are `b`, from a double-double QR decomposition.
pub fn profile(b: &IntMatrix) -> Result<Vec<f64>> {
    let r = r_factor::<Dd>(b)?;
    Ok((0..r.n()).map(|i| r.diag(i).log2()).collect())
}

/// [`profile`] for a basis with entries of any size, each rounded to the nearest double-double.
pub fn profile_big(b: &BigMatrix) -> Result<Vec<f64>> {
    let r = r_factor_big(b)?;
    Ok((0..r.n()).map(|i| r.diag(i).log2()).collect())
}

/// The profile from the diagonal of an R-factor.
pub fn profile_from_diagonal<T: Real>(diag: impl IntoIterator<Item = T>) -> Vec<f64> {
    diag.into_iter().map(|x| x.to_f64().abs().log2()).collect()
}

/// The slope of the least-squares line through the profile, as in BLASter's `slope`:
///
/// ```math
/// \frac{\sum_{i=1}^n (i - c)\,\ell_i}{\sum_{i=1}^n (i - c)^2}, \qquad c = \frac{n+1}{2}.
/// ```
///
/// A slope closer to zero means a more reduced basis.
pub fn slope(profile: &[f64]) -> f64 {
    let n = profile.len();
    if n < 2 {
        return 0.0;
    }
    let mean = (n as f64 - 1.0) * 0.5;
    let (mut num, mut den) = (0.0, 0.0);
    for (i, &p) in profile.iter().enumerate() {
        let x = i as f64 - mean;
        num += p * x;
        den += x * x;
    }
    num / den
}

/// The root Hermite factor $`\bigl(\|\mathbf{b}_1\| / \det(\Lambda)^{1/n}\bigr)^{1/n}`$, as in
/// BLASter's `rhf`.
pub fn rhf(profile: &[f64]) -> f64 {
    let n = profile.len() as f64;
    let mean = profile.iter().sum::<f64>() / n;
    ((profile[0] - mean) / n).exp2()
}

/// The quantity $`\sum_{i=1}^n (n - i + 1)\,\ell_i`$, which is what BLASter's `potential`
/// reports. It is half the binary logarithm of the potential
/// $`\prod_{i=1}^n \|\mathbf{b}_i^*\|^{2(n-i+1)}`$ of \[DPS25, Sec. 2.3\].
pub fn log_potential(profile: &[f64]) -> f64 {
    let n = profile.len();
    profile
        .iter()
        .enumerate()
        .map(|(i, &p)| (n - i) as f64 * p)
        .sum()
}

/// The natural logarithm of $`\Gamma(n/2 + 1)`$, exactly up to rounding.
fn ln_gamma_half_plus_one(n: usize) -> f64 {
    if n.is_multiple_of(2) {
        (1..=n / 2).map(|i| (i as f64).ln()).sum()
    } else {
        // Γ(m + 3/2) = (m + 1/2)(m - 1/2) ... (1/2) √π for n = 2m + 1.
        0.5 * std::f64::consts::PI.ln() + (0..=n / 2).map(|i| (i as f64 + 0.5).ln()).sum::<f64>()
    }
}

/// The Gaussian heuristic $`\mathrm{GH}(n) \det(\Lambda)^{1/n}`$ for the length of a shortest
/// nonzero vector, with $`\mathrm{GH}(n) = \Gamma(n/2 + 1)^{1/n} / \sqrt{\pi}`$ computed exactly.
/// BLASter uses the approximation $`\sqrt{n / (2 \pi e)}`$ of $`\mathrm{GH}(n)`$ from $`n = 100`$
/// on, so the two differ slightly there.
pub fn gaussian_heuristic(profile: &[f64]) -> f64 {
    let n = profile.len();
    let log2_det = profile.iter().sum::<f64>();
    let gh = (ln_gamma_half_plus_one(n) / n as f64).exp() / std::f64::consts::PI.sqrt();
    gh * (log2_det / n as f64).exp2()
}

/// The quality measures of a basis together.
#[derive(Clone, Debug, PartialEq)]
pub struct Quality {
    /// The rank $`n`$.
    pub n: usize,
    /// $`\lg \|\mathbf{b}_1\|`$.
    pub log2_b1: f64,
    /// See [`slope`].
    pub slope: f64,
    /// See [`rhf`].
    pub rhf: f64,
    /// See [`log_potential`].
    pub log_potential: f64,
    /// $`\lg \det(\Lambda)`$, the sum of the profile.
    pub log2_det: f64,
}

/// The quality measures of the basis whose rows are `b`.
pub fn quality(b: &IntMatrix) -> Result<Quality> {
    if b.nrows() == 0 {
        return Err(Error::Shape("empty basis".into()));
    }
    let p = profile(b)?;
    Ok(quality_of_profile(&p))
}

/// [`quality`] for a basis with entries of any size, see [`profile_big`].
pub fn quality_big(b: &BigMatrix) -> Result<Quality> {
    if b.nrows() == 0 {
        return Err(Error::Shape("empty basis".into()));
    }
    Ok(quality_of_profile(&profile_big(b)?))
}

/// The quality measures of a profile, which must not be empty.
pub fn quality_of_profile(p: &[f64]) -> Quality {
    Quality {
        n: p.len(),
        log2_b1: p[0],
        slope: slope(p),
        rhf: rhf(p),
        log_potential: log_potential(p),
        log2_det: p.iter().sum(),
    }
}
