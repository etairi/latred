//! Exact products of 64-bit integer matrices that report overflow instead of wrapping around.
//!
//! When the entries bound every partial sum below $`2^{63}`$, the products run in plain 64-bit
//! arithmetic, which is then exact. Otherwise they accumulate in 128-bit integers and check that
//! each entry of the result fits in 64 bits.

use rayon::prelude::*;

use crate::{Error, Result};

/// Rows of the result computed by one parallel task.
const ROW_BLOCK: usize = 8;
/// Columns of the result kept in cache together.
const COL_BLOCK: usize = 512;
/// Inner indices processed together, so that their rows of the right factor stay in cache.
const INNER_BLOCK: usize = 128;

/// The largest absolute value of the entries, or 0.
pub(crate) fn max_abs(x: &[i64]) -> u64 {
    x.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0)
}

/// Whether `a` · `b` · `terms` + `extra` stays below $`2^{63}`$, so that 64-bit arithmetic is exact.
pub(crate) fn fits(a: u64, b: u64, terms: usize, extra: u64) -> bool {
    (a as u128) * (b as u128) * (terms as u128) + (extra as u128) < (1u128 << 63)
}

/// `out` = `a` · `b` for the row-major matrices `a` (m × k) and `b` (k × p), exactly.
///
/// Zero entries of `a` are skipped, which makes triangular and sparse left factors cheaper. Fails
/// with [`Error::Overflow`] when an entry of the product does not fit in 64 bits.
pub(crate) fn mul(
    a: &[i64],
    b: &[i64],
    m: usize,
    k: usize,
    p: usize,
    out: &mut [i64],
) -> Result<()> {
    debug_assert!(a.len() == m * k && b.len() == k * p && out.len() == m * p);
    if m == 0 || p == 0 {
        return Ok(());
    }
    if fits(max_abs(a), max_abs(b), k, 0) {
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

/// The overflow error for `what`.
pub(crate) fn overflow(what: &str) -> Error {
    Error::Overflow(format!("{what} does not fit in 64 bits"))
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

    #[test]
    fn products_match_128_bit_arithmetic() {
        let mut rng = Rng::new(1);
        for (m, k, p, bound) in [
            (1, 1, 1, 10),
            (3, 5, 7, 1000),
            (17, 9, 600, 1 << 20),
            (40, 300, 33, 1 << 40),
            (9, 70, 1100, 1 << 30),
        ] {
            let a: Vec<i64> = (0..m * k).map(|_| rng.range_i64(-bound, bound)).collect();
            let b: Vec<i64> = (0..k * p).map(|_| rng.range_i64(-bound, bound)).collect();
            let expected = naive(&a, &b, m, k, p);
            let mut out = vec![0; m * p];
            let res = mul(&a, &b, m, k, p, &mut out);
            if expected.iter().all(Option::is_some) {
                res.unwrap();
                assert!(
                    out.iter().zip(&expected).all(|(x, e)| Some(*x) == *e),
                    "{m} x {k} x {p}"
                );
            } else {
                assert!(matches!(res, Err(Error::Overflow(_))), "{m} x {k} x {p}");
            }
        }
    }

    #[test]
    fn overflow_is_reported_and_exact_large_products_are_not() {
        let big = i64::MAX / 2;
        // 2 * big + 2 * big overflows, big * 1 + big * 1 - big does not.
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
        // Partial sums beyond 64 bits that cancel are fine with 128-bit accumulation.
        let a = [i64::MAX, i64::MAX, i64::MIN + 1, i64::MIN + 1];
        let b = [1, 1, 1, 1];
        mul(&a, &b, 1, 4, 1, &mut out).unwrap();
        assert_eq!(out[0], 0);
    }
}
