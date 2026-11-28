//! Exact products of 64-bit integer matrices that report overflow instead of wrapping around.
//!
//! The products run as double-precision matrix products, which are several times faster than
//! integer arithmetic on current processors, and stay exact. The right factor is split into
//! balanced digits in base $`2^\beta`$, with $`\beta`$ chosen so that
//! $`k \max|a| \, 2^{\beta - 1} \le 2^{53}`$ for the inner dimension $`k`$. Then every partial sum
//! of a product of the left factor with one digit matrix is an integer of absolute value at most
//! $`2^{53}`$, which a double holds exactly, so the result is exact in any order of summation,
//! as in the stacked products of [DPS25, Sec. 6.1]. The digit products are recombined in 128-bit
//! integers, and each entry of the result is checked to fit in 64 bits.
//!
//! When the left factor is too large for digits of a useful size, the products accumulate in
//! 64-bit integers if the entries bound every partial sum below $`2^{63}`$, and in 128-bit
//! integers otherwise.
//!
//! # References
//!
//! - [DPS25] L. Ducas, L. N. Pulles, M. Stevens. Towards a Modern LLL Implementation.
//!   ASIACRYPT 2025. <https://eprint.iacr.org/2025/774>

use faer::{Accum, Mat, MatRef, Par};
use rayon::prelude::*;

use crate::lll::dense;
use crate::{Error, Result};

/// The smallest digit size worth splitting into, in bits.
const MIN_DIGIT_BITS: u32 = 12;
/// Products of at most this many multiply-adds use 64-bit integer loops when those are exact.
const SMALL_PRODUCT: usize = 1 << 21;
/// Rows of the result per parallel task of the integer fallbacks.
const ROW_BLOCK: usize = 8;
/// Columns of the result kept in cache together by the integer fallbacks.
const COL_BLOCK: usize = 512;
/// Inner indices processed together by the integer fallbacks.
const INNER_BLOCK: usize = 128;

/// The largest absolute value of the entries, or 0.
pub(crate) fn max_abs(x: &[i64]) -> u64 {
    x.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0)
}

/// Whether `a` · `b` · `terms` + `extra` stays below $`2^{63}`$, so that 64-bit arithmetic is exact.
pub(crate) fn fits(a: u64, b: u64, terms: usize, extra: u64) -> bool {
    (a as u128) * (b as u128) * (terms as u128) + (extra as u128) < (1u128 << 63)
}

/// The overflow error for `what`.
pub(crate) fn overflow(what: &str) -> Error {
    Error::Overflow(format!("{what} does not fit in 64 bits"))
}

/// The structure of the left factor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    /// Any matrix.
    General,
    /// Square and lower triangular: row $`r`$ has no nonzero entry after column $`r`$, so the
    /// rows up to $`r`$ of the right factor suffice for row $`r`$ of the result.
    Lower,
}

/// `out` = `a` · `b` for the row-major matrices `a` (m × k) and `b` (k × p), exactly. Fails with
/// [`Error::Overflow`] when an entry of the product does not fit in 64 bits.
pub(crate) fn mul(
    a: &[i64],
    b: &[i64],
    m: usize,
    k: usize,
    p: usize,
    out: &mut [i64],
) -> Result<()> {
    mul_shaped(a, b, m, k, p, out, Shape::General)
}

/// [`mul`] for a left factor of the given shape.
pub(crate) fn mul_shaped(
    a: &[i64],
    b: &[i64],
    m: usize,
    k: usize,
    p: usize,
    out: &mut [i64],
    shape: Shape,
) -> Result<()> {
    debug_assert!(a.len() == m * k && b.len() == k * p && out.len() == m * p);
    debug_assert!(shape == Shape::General || m == k);
    if m == 0 || p == 0 {
        return Ok(());
    }
    let (a_max, b_max) = (max_abs(a), max_abs(b));
    if a_max == 0 || b_max == 0 || k == 0 {
        out.fill(0);
        return Ok(());
    }
    let exact_i64 = fits(a_max, b_max, k, 0);
    // Small products stay in integer loops where those are exact: the first product of the
    // floating-point library costs a fixed setup (about 70 ms on the server, see `lll::dense`).
    if exact_i64 && m.saturating_mul(k).saturating_mul(p) <= SMALL_PRODUCT {
        out.par_chunks_mut(ROW_BLOCK * p)
            .enumerate()
            .for_each(|(blk, rows)| mul_block_i64(a, b, k, p, blk * ROW_BLOCK, rows));
        return Ok(());
    }
    // beta = 54 - ceil(lg(k a_max)) gives k a_max 2^(beta - 1) <= 2^53.
    let ka = (k as u128) * (a_max as u128);
    let lg = 128 - (ka - 1).leading_zeros();
    if lg + MIN_DIGIT_BITS <= 54 {
        let beta = 54 - lg;
        return mul_f64(a, b, m, k, p, out, shape, beta, digits(b_max, beta));
    }
    if exact_i64 {
        out.par_chunks_mut(ROW_BLOCK * p)
            .enumerate()
            .for_each(|(blk, rows)| mul_block_i64(a, b, k, p, blk * ROW_BLOCK, rows));
        Ok(())
    } else {
        out.par_chunks_mut(ROW_BLOCK * p)
            .enumerate()
            .try_for_each(|(blk, rows)| mul_block_i128(a, b, k, p, blk * ROW_BLOCK, rows))
    }
}

/// The number of balanced digits in base $`2^\beta`$, each in $`[-2^{\beta-1}, 2^{\beta-1})`$,
/// that represent every integer of absolute value at most `max`: the smallest $`L`$ with
/// $`(2^{\beta-1} - 1) \sum_{t < L} 2^{\beta t} \ge`$ `max`. The representation is unique on
/// that range, and the digit loop of [`mul_f64`] finds it.
fn digits(max: u64, beta: u32) -> usize {
    let top = (1u128 << (beta - 1)) - 1;
    let (mut reach, mut scale, mut l) = (0u128, 1u128, 0usize);
    while reach < max as u128 {
        reach += top * scale;
        scale <<= beta;
        l += 1;
    }
    l.max(1)
}

/// The product with the right factor split into `nd` balanced digits of `beta` bits.
#[allow(clippy::too_many_arguments)]
fn mul_f64(
    a: &[i64],
    b: &[i64],
    m: usize,
    k: usize,
    p: usize,
    out: &mut [i64],
    shape: Shape,
    beta: u32,
    nd: usize,
) -> Result<()> {
    // `a` row-major is the column-major k × m matrix a^T, exact in doubles since
    // a_max < 2^53 / k.
    let af: Vec<f64> = a.par_iter().map(|&x| x as f64).collect();
    // The digits of `b` as the column-major (nd p) × k matrix whose column l holds digit 0 of
    // row l of `b`, then digit 1, and so on.
    let mut dg = vec![0.0f64; nd * p * k];
    let half = 1i128 << (beta - 1);
    let base = 1i128 << beta;
    dg.par_chunks_mut(nd * p)
        .zip(b.par_chunks(p))
        .try_for_each(|(col, row)| {
            for (j, &x) in row.iter().enumerate() {
                let mut v = x as i128;
                for t in 0..nd {
                    let mut d = v.rem_euclid(base);
                    if d >= half {
                        d -= base;
                    }
                    col[t * p + j] = d as f64;
                    v = (v - d) >> beta;
                }
                if v != 0 {
                    return Err(Error::Overflow("digit split of an integer product".into()));
                }
            }
            Ok(())
        })?;
    let at = MatRef::from_column_major_slice(&af, k, m);
    let dm = MatRef::from_column_major_slice(&dg, nd * p, k);
    // Rows of the result per task: enough tasks for the threads, each a sizeable product.
    let rb = (m / (4 * rayon::current_num_threads())).clamp(16, 128);
    out.par_chunks_mut(rb * p)
        .enumerate()
        .try_for_each(|(blk, rows)| {
            let r0 = blk * rb;
            let nr = rows.len() / p;
            // Zero rows of `a` give zero rows of the result, for sparse left factors.
            if a[r0 * k..(r0 + nr) * k].iter().all(|&x| x == 0) {
                rows.fill(0);
                return Ok(());
            }
            // Transposed: (out^T)[:, r0..r0 + nr] = sum over digits of (digits)^T a^T[:, r0..].
            let keff = match shape {
                Shape::General => k,
                Shape::Lower => (r0 + nr).min(k),
            };
            let mut c = Mat::<f64>::zeros(nd * p, nr);
            dense::matmul(
                c.as_mut(),
                Accum::Replace,
                dm.submatrix(0, 0, nd * p, keff),
                at.submatrix(0, r0, keff, nr),
                1.0,
                Par::Seq,
            );
            for i in 0..nr {
                let col = c.col_as_slice(i);
                for (j, o) in rows[i * p..(i + 1) * p].iter_mut().enumerate() {
                    let mut acc = 0i128;
                    for t in (0..nd).rev() {
                        acc = (acc << beta) + col[t * p + j] as i128;
                    }
                    *o = i64::try_from(acc)
                        .map_err(|_| overflow("an entry of an integer matrix product"))?;
                }
            }
            Ok(())
        })
}

/// Rows `r0..` of the product, in 64-bit arithmetic, which the caller has shown to be exact.
fn mul_block_i64(a: &[i64], b: &[i64], k: usize, p: usize, r0: usize, rows: &mut [i64]) {
    rows.fill(0);
    let nrows = rows.len() / p;
    for c0 in (0..p).step_by(COL_BLOCK) {
        let c1 = p.min(c0 + COL_BLOCK);
        for k0 in (0..k).step_by(INNER_BLOCK) {
            let k1 = k.min(k0 + INNER_BLOCK);
            for r in 0..nrows {
                let arow = &a[(r0 + r) * k..(r0 + r + 1) * k];
                let orow = &mut rows[r * p + c0..r * p + c1];
                for (kk, &x) in arow.iter().enumerate().take(k1).skip(k0) {
                    if x == 0 {
                        continue;
                    }
                    let brow = &b[kk * p + c0..kk * p + c1];
                    for (o, &y) in orow.iter_mut().zip(brow) {
                        *o = o.wrapping_add(x.wrapping_mul(y));
                    }
                }
            }
        }
    }
}

/// Rows `r0..` of the product, accumulated in 128-bit integers.
fn mul_block_i128(
    a: &[i64],
    b: &[i64],
    k: usize,
    p: usize,
    r0: usize,
    rows: &mut [i64],
) -> Result<()> {
    let nrows = rows.len() / p;
    let mut acc = vec![0i128; p];
    for r in 0..nrows {
        acc.fill(0);
        let arow = &a[(r0 + r) * k..(r0 + r + 1) * k];
        for (kk, &x) in arow.iter().enumerate() {
            if x == 0 {
                continue;
            }
            let x = x as i128;
            for (s, &y) in acc.iter_mut().zip(&b[kk * p..(kk + 1) * p]) {
                // A product of two i64 is below 2^126 in absolute value, so only the sums can
                // overflow.
                *s = s
                    .checked_add(x * y as i128)
                    .ok_or_else(|| overflow("a partial sum of an integer matrix product"))?;
            }
        }
        for (o, &s) in rows[r * p..(r + 1) * p].iter_mut().zip(&acc) {
            *o = i64::try_from(s).map_err(|_| overflow("an entry of an integer matrix product"))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn naive(a: &[i64], b: &[i64], m: usize, k: usize, p: usize) -> Vec<Option<i64>> {
        (0..m * p)
            .map(|ij| {
                let (i, j) = (ij / p, ij % p);
                let s: i128 = (0..k)
                    .map(|t| a[i * k + t] as i128 * b[t * p + j] as i128)
                    .sum();
                i64::try_from(s).ok()
            })
            .collect()
    }

    fn check(a: &[i64], b: &[i64], m: usize, k: usize, p: usize, shape: Shape) {
        let expected = naive(a, b, m, k, p);
        let mut out = vec![0; m * p];
        let res = mul_shaped(a, b, m, k, p, &mut out, shape);
        if expected.iter().all(Option::is_some) {
            res.unwrap_or_else(|e| panic!("{m} x {k} x {p}: {e}"));
            assert!(
                out.iter().zip(&expected).all(|(x, e)| Some(*x) == *e),
                "{m} x {k} x {p}"
            );
        } else {
            assert!(matches!(res, Err(Error::Overflow(_))), "{m} x {k} x {p}");
        }
    }

    #[test]
    fn products_match_128_bit_arithmetic() {
        let mut rng = Rng::new(1);
        for (m, k, p, abound, bbound) in [
            (1, 1, 1, 10, 10),
            (3, 5, 7, 1000, 1000),
            (17, 9, 600, 1 << 20, 1 << 20),
            (40, 300, 33, 1 << 40, 1 << 40),
            (9, 70, 1100, 1 << 30, 1 << 30),
            (64, 64, 300, 1 << 17, 1 << 45),
            (130, 130, 70, 1 << 25, 1 << 60),
            (50, 200, 50, 1 << 5, i64::MAX / 4),
        ] {
            let a: Vec<i64> = (0..m * k).map(|_| rng.range_i64(-abound, abound)).collect();
            let b: Vec<i64> = (0..k * p).map(|_| rng.range_i64(-bbound, bbound)).collect();
            check(&a, &b, m, k, p, Shape::General);
        }
    }

    #[test]
    fn digits_cover_the_extremes() {
        // Entries at the limits of i64 and at digit boundaries, with a small left factor so that
        // the digit path runs.
        let vals = [
            i64::MAX,
            i64::MIN + 1,
            i64::MIN,
            0,
            1,
            -1,
            1 << 40,
            -(1 << 40),
            (1 << 41) - 1,
        ];
        for &v in &vals {
            let a = [1i64, 0, 0, 1];
            let b = [v, 3, -7, v];
            check(&a, &b, 2, 2, 2, Shape::General);
        }
        assert_eq!(digits(1 << 38, 28), 2);
        assert_eq!(digits((1 << 27) - 1, 28), 1);
        assert_eq!(digits(1 << 27, 28), 2);
        // Every value of every size round-trips through its digits.
        for beta in [12, 20, 31, 40, 53] {
            for max in [
                1u64,
                2,
                (1 << (beta - 1)) - 1,
                1 << (beta - 1),
                1 << 62,
                1 << 63,
            ] {
                let nd = digits(max, beta);
                for x in [
                    max as i128,
                    -(max as i128),
                    max as i128 - 1,
                    1 - max as i128,
                ] {
                    let (base, half) = (1i128 << beta, 1i128 << (beta - 1));
                    let (mut v, mut back, mut scale) = (x, 0i128, 1i128);
                    for _ in 0..nd {
                        let mut d = v.rem_euclid(base);
                        if d >= half {
                            d -= base;
                        }
                        back += d * scale;
                        scale <<= beta;
                        v = (v - d) >> beta;
                    }
                    assert_eq!((v, back), (0, x), "beta {beta}, max {max}, x {x}");
                }
            }
        }
    }

    #[test]
    fn lower_triangular_left_factors() {
        let mut rng = Rng::new(2);
        for n in [1, 2, 17, 64, 200] {
            let a: Vec<i64> = (0..n * n)
                .map(|ij| {
                    let (i, j) = (ij / n, ij % n);
                    if i == j {
                        1
                    } else if j < i {
                        rng.range_i64(-(1 << 17), 1 << 17)
                    } else {
                        0
                    }
                })
                .collect();
            let b: Vec<i64> = (0..n * 90)
                .map(|_| rng.range_i64(-(1 << 38), 1 << 38))
                .collect();
            check(&a, &b, n, n, 90, Shape::Lower);
        }
    }

    #[test]
    fn overflow_is_reported_and_exact_large_products_are_not() {
        let big = i64::MAX / 2;
        let a = [big, big];
        let b = [2, 2];
        let mut out = [0];
        assert!(matches!(
            mul(&a, &b, 1, 2, 1, &mut out),
            Err(Error::Overflow(_))
        ));
        let a = [big, big, -big];
        let b = [1, 1, 1];
        mul(&a, &b, 1, 3, 1, &mut out).unwrap();
        assert_eq!(out[0], big);
        // Partial sums beyond 64 bits that cancel are fine.
        let a = [i64::MAX, i64::MAX, i64::MIN + 1, i64::MIN + 1];
        let b = [1, 1, 1, 1];
        mul(&a, &b, 1, 4, 1, &mut out).unwrap();
        assert_eq!(out[0], 0);
        // The digit path with a result just beyond 64 bits.
        let a = [1i64, 1];
        let b = [i64::MAX, 1];
        assert!(matches!(
            mul(&a, &b, 1, 2, 1, &mut out),
            Err(Error::Overflow(_))
        ));
    }
}
