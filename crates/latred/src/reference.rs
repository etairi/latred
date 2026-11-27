//! A slow exact LLL, the reference that the fast reductions are tested against.
//!
//! This is the integral LLL algorithm from Cohen's book \[Coh93, Sec. 2.6\] with a rational
//! $`\delta`$. All Gram–Schmidt quantities are integers ($`d_i`$ and
//! $`\lambda_{ij} = d_j \mu_{ij}`$), so the result is exactly $`\delta`$-LLL-reduced with
//! $`|\mu_{ij}| \le 1/2`$. It runs on big integers and is meant for small ranks.
//!
//! \[Coh93\] H. Cohen. A Course in Computational Algebraic Number Theory. Graduate Texts in
//! Mathematics 138, Springer, 1993.

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{Signed, ToPrimitive, Zero};

use crate::{Error, IntMatrix, Result};

/// Reduces the basis $`\mathbf{B}`$ whose rows are `b` with $`\delta`$ = `delta_num` /
/// `delta_den`, which must lie in $`(1/4, 1)`$. Returns the reduced basis $`\mathbf{B}'`$ and the
/// unimodular $`\mathbf{U}`$ with $`\mathbf{B}' = \mathbf{U}\mathbf{B}`$.
pub fn lll(b: &IntMatrix, delta_num: u64, delta_den: u64) -> Result<(IntMatrix, IntMatrix)> {
    assert!(
        4 * delta_num > delta_den && delta_num < delta_den,
        "delta must lie in (1/4, 1)"
    );
    let n = b.nrows();
    if n == 0 {
        return Ok((b.clone(), IntMatrix::identity(0)));
    }
    // 1-indexed as in Cohen: basis vector k is bb[k - 1], d[0] = 1.
    let mut bb: Vec<Vec<BigInt>> = b
        .rows()
        .map(|r| r.iter().map(|&x| BigInt::from(x)).collect())
        .collect();
    let mut h: Vec<Vec<BigInt>> = (0..n)
        .map(|i| (0..n).map(|j| BigInt::from((i == j) as i64)).collect())
        .collect();
    let mut d = vec![BigInt::zero(); n + 1];
    let mut lam = vec![vec![BigInt::zero(); n + 1]; n + 1];
    let (num, den) = (BigInt::from(delta_num), BigInt::from(delta_den));
    let dot =
        |x: &[BigInt], y: &[BigInt]| x.iter().zip(y).fold(BigInt::zero(), |a, (p, q)| a + p * q);

    d[0] = BigInt::from(1);
    d[1] = dot(&bb[0], &bb[0]);
    if d[1].is_zero() {
        return Err(Error::NotFullRank);
    }
    let (mut k, mut kmax) = (2usize, 1usize);
    while k <= n {
        // Step 2: incremental Gram–Schmidt.
        if k > kmax {
            kmax = k;
            for j in 1..=k {
                let mut u = dot(&bb[k - 1], &bb[j - 1]);
                for i in 1..j {
                    u = (&d[i] * &u - &lam[k][i] * &lam[j][i]) / &d[i - 1];
                }
                if j < k {
                    lam[k][j] = u;
                } else {
                    if u.is_zero() {
                        return Err(Error::NotFullRank);
                    }
                    d[k] = u;
                }
            }
        }
        // Step 3: the LLL condition, swapping until it holds at k.
        loop {
            red(k, k - 1, &mut bb, &mut h, &d, &mut lam);
            let lhs = (&d[k] * &d[k - 2] + &lam[k][k - 1] * &lam[k][k - 1]) * &den;
            let rhs = &d[k - 1] * &d[k - 1] * &num;
            if lhs < rhs {
                swap(k, kmax, &mut bb, &mut h, &mut d, &mut lam);
                k = (k - 1).max(2);
            } else {
                for l in (1..k - 1).rev() {
                    red(k, l, &mut bb, &mut h, &d, &mut lam);
                }
                k += 1;
                break;
            }
        }
    }
    let to_matrix = |rows: &[Vec<BigInt>]| -> Result<IntMatrix> {
        let data: Option<Vec<i64>> = rows.iter().flatten().map(|x| x.to_i64()).collect();
        let data = data.ok_or_else(|| Error::Overflow("reference LLL result".into()))?;
        IntMatrix::from_vec(rows.len(), rows.first().map_or(0, Vec::len), data)
    };
    Ok((to_matrix(&bb)?, to_matrix(&h)?))
}

/// Cohen's RED(k, l): size-reduce $`\mathbf{b}_k`$ with respect to $`\mathbf{b}_l`$.
fn red(
    k: usize,
    l: usize,
    bb: &mut [Vec<BigInt>],
    h: &mut [Vec<BigInt>],
    d: &[BigInt],
    lam: &mut [Vec<BigInt>],
) {
    if BigInt::from(2) * lam[k][l].abs() <= d[l] {
        return;
    }
    // The nearest integer to λ_kl / d_l.
    let q = (BigInt::from(2) * &lam[k][l] + &d[l]).div_floor(&(BigInt::from(2) * &d[l]));
    let (row_l, row_k) = (bb[l - 1].clone(), &mut bb[k - 1]);
    for (x, y) in row_k.iter_mut().zip(&row_l) {
        *x -= &q * y;
    }
    let (hl, hk) = (h[l - 1].clone(), &mut h[k - 1]);
    for (x, y) in hk.iter_mut().zip(&hl) {
        *x -= &q * y;
    }
    lam[k][l] -= &q * &d[l];
    for i in 1..l {
        let t = &q * &lam[l][i];
        lam[k][i] -= t;
    }
}

/// Cohen's SWAP(k): exchange $`\mathbf{b}_k`$ and $`\mathbf{b}_{k-1}`$ and update the Gram–Schmidt
/// quantities.
fn swap(
    k: usize,
    kmax: usize,
    bb: &mut [Vec<BigInt>],
    h: &mut [Vec<BigInt>],
    d: &mut [BigInt],
    lam: &mut [Vec<BigInt>],
) {
    bb.swap(k - 1, k - 2);
    h.swap(k - 1, k - 2);
    for j in 1..k - 1 {
        let t = std::mem::take(&mut lam[k][j]);
        lam[k][j] = std::mem::replace(&mut lam[k - 1][j], t);
    }
    let l = lam[k][k - 1].clone();
    let b = (&d[k - 2] * &d[k] + &l * &l) / &d[k - 1];
    for row in lam.iter_mut().take(kmax + 1).skip(k + 1) {
        let t = row[k].clone();
        row[k] = (&d[k] * &row[k - 1] - &l * &t) / &d[k - 1];
        row[k - 1] = (&b * &t + &l * &row[k]) / &d[k];
    }
    d[k - 1] = b;
}
