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
