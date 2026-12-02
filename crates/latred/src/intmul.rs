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
//! A reduction whose 64-bit integers overflow is repeated with 128-bit ones ([`Int`]). Its
//! products take a 128-bit right factor, split as $`\mathbf{B} = 2^{62} \mathbf{B}_1 +
//! \mathbf{B}_0`$ into two 64-bit ones ([`mul_wide`]), and keep their results in 128 bits.
//! Products with a right factor of integers of any size split it the same way into as many
//! 64-bit ones as needed ([`mul_big`]).
//!
//! # References
//!
//! - [DPS25] L. Ducas, L. N. Pulles, M. Stevens. Towards a Modern LLL Implementation.
//!   ASIACRYPT 2025. <https://eprint.iacr.org/2025/774>

use faer::{Accum, Mat, MatRef, Par};
use num_bigint::BigInt;
use num_traits::ToPrimitive;
use rayon::prelude::*;

use crate::dd::Dd;
use crate::i256::I256;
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
/// The product can exceed $`2^{128}`$ when both factors have entries near $`2^{62}`$, as in 128-bit
/// reductions, so it is checked.
pub(crate) fn fits(a: u64, b: u64, terms: usize, extra: u64) -> bool {
    (a as u128)
        .checked_mul(b as u128)
        .and_then(|p| p.checked_mul(terms as u128))
        .and_then(|p| p.checked_add(extra as u128))
        .is_some_and(|v| v < (1u128 << 63))
}

/// The overflow error for `what`.
pub(crate) fn overflow(what: &str) -> Error {
    Error::Overflow(format!("{what} does not fit in 64 bits"))
}

/// The overflow error for `what` in a 128-bit reduction.
pub(crate) fn overflow128(what: &str) -> Error {
    Error::Overflow(format!("{what} does not fit in 128 bits"))
}

/// The entries of a product's result: checked 64-bit integers, or 128-bit ones.
pub(crate) trait Out: Copy + Send + Sync + Default + 'static {
    /// `x` as an entry, or the overflow error for `what`.
    fn from_i128(x: i128, what: &str) -> Result<Self>;
    /// Adds `x` · `y`, for 64-bit entries only where the caller has shown 64-bit arithmetic to
    /// be exact.
    fn mac(&mut self, x: i64, y: i64);
}

impl Out for i64 {
    fn from_i128(x: i128, what: &str) -> Result<i64> {
        i64::try_from(x).map_err(|_| overflow(what))
    }
    #[inline]
    fn mac(&mut self, x: i64, y: i64) {
        *self = self.wrapping_add(x.wrapping_mul(y));
    }
}

impl Out for i128 {
    fn from_i128(x: i128, _: &str) -> Result<i128> {
        Ok(x)
    }
    #[inline]
    fn mac(&mut self, x: i64, y: i64) {
        *self += x as i128 * y as i128;
    }
}

/// The integers of the basis and of $`\mathbf{U}`$ during a reduction: 64 bits, or 128 bits
/// when the 64-bit reduction overflowed.
pub(crate) trait Int: Out + PartialEq + std::fmt::Debug {
    /// The width, for messages.
    const BITS: u32;
    fn from_i64(x: i64) -> Self;
    /// The integer if it fits in 128 bits.
    fn try_to_i128(self) -> Option<i128>;
    /// The bit length of the absolute value, 0 for zero.
    fn bits(self) -> u32;
    /// The remainder modulo `p` > 0, in `0..p`.
    fn rem_u64(self, p: u64) -> u64;
    /// The integer as a double-double number, exact below $`2^{106}`$.
    fn to_dd(self) -> Dd;
    /// The integer as a [`BigInt`].
    fn to_big(self) -> BigInt;
    /// The integer `x` if it fits.
    fn from_big(x: &BigInt) -> Option<Self>;
    /// `self` times `x`, or `None` on overflow.
    fn checked_mul_i128(self, x: i128) -> Option<Self>;
    fn to_f64(self) -> f64;
    fn is_negative(self) -> bool;
    fn checked_add(self, other: Self) -> Option<Self>;
    fn checked_sub(self, other: Self) -> Option<Self>;
    fn try_from_i128(x: i128) -> Option<Self>;
    /// `out` = `a` · `b` for the row-major matrices `a` (m × k) and `b` (k × p), exactly.
    #[allow(clippy::too_many_arguments)]
    fn mul(
        a: &[i64],
        b: &[Self],
        m: usize,
        k: usize,
        p: usize,
        out: &mut [Self],
        shape: Shape,
    ) -> Result<()>;
    /// The overflow error for `what` at this width.
    fn overflow(what: &str) -> Error;
}

impl Int for i64 {
    const BITS: u32 = 64;
    fn from_i64(x: i64) -> i64 {
        x
    }
    fn try_to_i128(self) -> Option<i128> {
        Some(self as i128)
    }
    fn bits(self) -> u32 {
        64 - self.unsigned_abs().leading_zeros()
    }
    fn rem_u64(self, p: u64) -> u64 {
        (self as i128).rem_euclid(p as i128) as u64
    }
    fn to_dd(self) -> Dd {
        Dd::from_i128(self as i128)
    }
    fn to_big(self) -> BigInt {
        BigInt::from(self)
    }
    fn from_big(x: &BigInt) -> Option<i64> {
        x.to_i64()
    }
    fn checked_mul_i128(self, x: i128) -> Option<i64> {
        i64::try_from(x).ok().and_then(|x| self.checked_mul(x))
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
    fn is_negative(self) -> bool {
        self < 0
    }
    fn checked_add(self, other: i64) -> Option<i64> {
        i64::checked_add(self, other)
    }
    fn checked_sub(self, other: i64) -> Option<i64> {
        i64::checked_sub(self, other)
    }
    fn try_from_i128(x: i128) -> Option<i64> {
        i64::try_from(x).ok()
    }
    fn mul(
        a: &[i64],
        b: &[i64],
        m: usize,
        k: usize,
        p: usize,
        out: &mut [i64],
        shape: Shape,
    ) -> Result<()> {
        mul_shaped(a, b, m, k, p, out, shape)
    }
    fn overflow(what: &str) -> Error {
        overflow(what)
    }
}

impl Int for i128 {
    const BITS: u32 = 128;
    fn from_i64(x: i64) -> i128 {
        x as i128
    }
    fn try_to_i128(self) -> Option<i128> {
        Some(self)
    }
    fn bits(self) -> u32 {
        128 - self.unsigned_abs().leading_zeros()
    }
    fn rem_u64(self, p: u64) -> u64 {
        self.rem_euclid(p as i128) as u64
    }
    fn to_dd(self) -> Dd {
        Dd::from_i128(self)
    }
    fn to_big(self) -> BigInt {
        BigInt::from(self)
    }
    fn from_big(x: &BigInt) -> Option<i128> {
        x.to_i128()
    }
    fn checked_mul_i128(self, x: i128) -> Option<i128> {
        self.checked_mul(x)
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
    fn is_negative(self) -> bool {
        self < 0
    }
    fn checked_add(self, other: i128) -> Option<i128> {
        i128::checked_add(self, other)
    }
    fn checked_sub(self, other: i128) -> Option<i128> {
        i128::checked_sub(self, other)
    }
    fn try_from_i128(x: i128) -> Option<i128> {
        Some(x)
    }
    fn mul(
        a: &[i64],
        b: &[i128],
        m: usize,
        k: usize,
        p: usize,
        out: &mut [i128],
        shape: Shape,
    ) -> Result<()> {
        mul_wide(a, b, m, k, p, out, shape)
    }
    fn overflow(what: &str) -> Error {
        overflow128(what)
    }
}

impl Out for I256 {
    fn from_i128(x: i128, _: &str) -> Result<I256> {
        Ok(I256::from_i128(x))
    }
    #[inline]
    fn mac(&mut self, x: i64, y: i64) {
        *self = self
            .checked_add(I256::from_i128(x as i128 * y as i128))
            .expect("a 256-bit sum of 128-bit products");
    }
}

impl Int for I256 {
    const BITS: u32 = 256;
    fn from_i64(x: i64) -> I256 {
        I256::from_i128(x as i128)
    }
    fn try_to_i128(self) -> Option<i128> {
        I256::try_to_i128(self)
    }
    fn bits(self) -> u32 {
        I256::bits(self)
    }
    fn rem_u64(self, p: u64) -> u64 {
        I256::rem_u64(self, p)
    }
    fn to_dd(self) -> Dd {
        I256::to_dd(self)
    }
    fn to_big(self) -> BigInt {
        I256::to_big(self)
    }
    fn from_big(x: &BigInt) -> Option<I256> {
        I256::from_big(x)
    }
    fn checked_mul_i128(self, x: i128) -> Option<I256> {
        I256::checked_mul_i128(self, x)
    }
    fn to_f64(self) -> f64 {
        I256::to_f64(self)
    }
    fn is_negative(self) -> bool {
        I256::is_negative(self)
    }
    fn checked_add(self, other: I256) -> Option<I256> {
        I256::checked_add(self, other)
    }
    fn checked_sub(self, other: I256) -> Option<I256> {
        I256::checked_sub(self, other)
    }
    fn try_from_i128(x: i128) -> Option<I256> {
        Some(I256::from_i128(x))
    }
    fn mul(
        a: &[i64],
        b: &[I256],
        m: usize,
        k: usize,
        p: usize,
        out: &mut [I256],
        shape: Shape,
    ) -> Result<()> {
        mul_256(a, b, m, k, p, out, shape)
    }
    fn overflow(what: &str) -> Error {
        overflow256(what)
    }
}

/// The overflow error for `what` in a 256-bit reduction.
pub(crate) fn overflow256(what: &str) -> Error {
    Error::Overflow(format!("{what} does not fit in 256 bits"))
}

/// `out` = `a` · `b` for a 64-bit left factor and a 256-bit right factor, exactly: the right
/// factor is split into balanced digits of $`s`$ bits with $`k \max|a| \, 2^{s-1} < 2^{126}`$,
/// so that every product of the left factor with one digit matrix is exact in 128-bit
/// integers, and the products are combined from the top digit down with checked 256-bit
/// arithmetic. Fails with [`Error::Overflow`] when an entry of the result does not fit.
pub(crate) fn mul_256(
    a: &[i64],
    b: &[I256],
    m: usize,
    k: usize,
    p: usize,
    out: &mut [I256],
    shape: Shape,
) -> Result<()> {
    debug_assert!(a.len() == m * k && b.len() == k * p && out.len() == m * p);
    let a_max = max_abs(a);
    if a_max == 0 || k == 0 {
        out.fill(I256::ZERO);
        return Ok(());
    }
    // lg bounds k a_max, and k a_max 2^(s-1) < 2^(lg + s - 1) <= 2^126.
    let lg = 128 - ((k as u128) * (a_max as u128)).leading_zeros();
    let s = 127u32.saturating_sub(lg).min(62);
    if s < MIN_DIGIT_BITS {
        return Err(overflow256("a factor of an integer matrix product"));
    }
    let bits = b.iter().map(|x| x.bits()).max().unwrap_or(0);
    let count = (bits as usize + 1).div_ceil(s as usize).max(1);
    // digits[i * count + t]: digit t of entry i.
    let mut digits = vec![0i64; b.len() * count];
    digits
        .par_chunks_mut(count)
        .zip(b.par_iter())
        .for_each(|(dst, x)| {
            let (limbs, negative) = x.limbs();
            balanced_digits_limbs(&limbs, negative, s, dst);
        });
    let mut acc = vec![I256::ZERO; m * p];
    let mut plane = vec![0i64; k * p];
    let mut prod = vec![0i128; m * p];
    for t in (0..count).rev() {
        plane
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, d)| *d = digits[i * count + t]);
        mul_into(a, &plane, m, k, p, &mut prod, shape)?;
        acc.par_iter_mut().zip(&prod).try_for_each(|(x, &v)| {
            *x = x
                .checked_mul_i128(1i128 << s)
                .and_then(|y| y.checked_add(I256::from_i128(v)))
                .ok_or_else(|| overflow256("an entry of an integer matrix product"))?;
            Ok::<(), Error>(())
        })?;
    }
    out.copy_from_slice(&acc);
    Ok(())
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
    mul_into(a, b, m, k, p, out, shape)
}

/// `out` = `a` · `b` for a 64-bit left factor and a 128-bit right factor, with a 128-bit result:
/// the right factor is split as $`2^{62} \mathbf{B}_1 + \mathbf{B}_0`$ with
/// $`\mathbf{B}_0`$ balanced in $`[-2^{61}, 2^{61})`$, and the two 64-bit products are combined
/// with checked arithmetic. Fails with [`Error::Overflow`] when an entry of `b` is at least
/// about $`2^{125}`$ or an entry of the result does not fit in 128 bits.
pub(crate) fn mul_wide(
    a: &[i64],
    b: &[i128],
    m: usize,
    k: usize,
    p: usize,
    out: &mut [i128],
    shape: Shape,
) -> Result<()> {
    const SPLIT: u32 = 62;
    let (half, base) = (1i128 << (SPLIT - 1), 1i128 << SPLIT);
    let mut lo = vec![0i64; b.len()];
    let mut hi = vec![0i64; b.len()];
    lo.par_iter_mut()
        .zip(hi.par_iter_mut())
        .zip(b.par_iter())
        .try_for_each(|((l, h), &x)| {
            let mut r = x.rem_euclid(base);
            if r >= half {
                r -= base;
            }
            *l = r as i64;
            *h = i64::try_from((x - r) >> SPLIT)
                .map_err(|_| overflow128("an entry of a 128-bit factor, split in two,"))?;
            Ok::<(), Error>(())
        })?;
    mul_into(a, &lo, m, k, p, out, shape)?;
    if hi.iter().any(|&x| x != 0) {
        let mut top = vec![0i128; m * p];
        mul_into(a, &hi, m, k, p, &mut top, shape)?;
        out.par_iter_mut().zip(&top).try_for_each(|(o, &t)| {
            *o = t
                .checked_mul(base)
                .and_then(|v| v.checked_add(*o))
                .ok_or_else(|| overflow128("an entry of an integer matrix product"))?;
            Ok::<(), Error>(())
        })?;
    }
    Ok(())
}

/// `a` · `b` for a 64-bit left factor (`m` × `k`) and a right factor of integers of any size
/// (`k` × `p`), exactly, in row order. The right factor is split into balanced digits,
/// $`\mathbf{B} = \sum_t 2^{62 t} \mathbf{B}_t`$ with the entries of $`\mathbf{B}_t`$ in
/// $`[-2^{61}, 2^{61}]`$, the products $`\mathbf{A} \mathbf{B}_t`$ are computed exactly in 128-bit
/// integers, and their sum is formed from the top digit down. Fails with [`Error::Overflow`]
/// when an entry of one of these products does not fit in 128 bits.
pub(crate) fn mul_big(
    a: &[i64],
    b: &[BigInt],
    m: usize,
    k: usize,
    p: usize,
) -> Result<Vec<BigInt>> {
    const SPLIT: u32 = 62;
    debug_assert!(a.len() == m * k && b.len() == k * p);
    let bits = b.iter().map(BigInt::bits).max().unwrap_or(0);
    // Balanced digits of an integer of `bits` bits need one more bit for the carry.
    let count = (bits as usize + 1).div_ceil(SPLIT as usize).max(1);
    // digits[i * count + t]: digit t of entry i.
    let mut digits = vec![0i64; b.len() * count];
    digits
        .par_chunks_mut(count)
        .zip(b.par_iter())
        .for_each(|(out, x)| balanced_digits(x, SPLIT, out));
    let mut acc = vec![BigInt::default(); m * p];
    let mut plane = vec![0i64; k * p];
    let mut prod = vec![0i128; m * p];
    for t in (0..count).rev() {
        plane
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, d)| *d = digits[i * count + t]);
        mul_into(a, &plane, m, k, p, &mut prod, Shape::General)?;
        acc.par_iter_mut().zip(&prod).for_each(|(s, &v)| {
            *s <<= SPLIT;
            *s += v;
        });
    }
    Ok(acc)
}

/// The balanced digits of `x` in base $`2^{s}`$, least significant first, each in
/// $`[-2^{s-1}, 2^{s-1}]`$, into `out`, which must have room for all of them.
fn balanced_digits(x: &BigInt, s: u32, out: &mut [i64]) {
    let (sign, limbs) = x.to_u64_digits();
    balanced_digits_limbs(&limbs, sign == num_bigint::Sign::Minus, s, out);
}

/// [`balanced_digits`] of the integer with absolute value `limbs` (least significant first) and
/// the given sign.
fn balanced_digits_limbs(limbs: &[u64], negative: bool, s: u32, out: &mut [i64]) {
    let mask = (1u64 << s) - 1;
    let half = 1i64 << (s - 1);
    let mut carry = 0i64;
    for (t, d) in out.iter_mut().enumerate() {
        let bit = t * s as usize;
        let (limb, shift) = (bit / 64, (bit % 64) as u32);
        let lo = limbs.get(limb).map_or(0, |&l| l >> shift);
        let hi = match (shift, limbs.get(limb + 1)) {
            (0, _) | (_, None) => 0,
            (sh, Some(&l)) => l << (64 - sh),
        };
        let mut v = ((lo | hi) & mask) as i64 + carry;
        carry = 0;
        if v > half {
            v -= 1 << s;
            carry = 1;
        }
        *d = if negative { -v } else { v };
    }
    debug_assert_eq!(carry, 0, "not enough digits");
}

/// The product with results of type `O`, see [`mul_shaped`].
fn mul_into<O: Out>(
    a: &[i64],
    b: &[i64],
    m: usize,
    k: usize,
    p: usize,
    out: &mut [O],
    shape: Shape,
) -> Result<()> {
    debug_assert!(a.len() == m * k && b.len() == k * p && out.len() == m * p);
    debug_assert!(shape == Shape::General || m == k);
    if m == 0 || p == 0 {
        return Ok(());
    }
    let (a_max, b_max) = (max_abs(a), max_abs(b));
    if a_max == 0 || b_max == 0 || k == 0 {
        out.fill(O::default());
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
fn mul_f64<O: Out>(
    a: &[i64],
    b: &[i64],
    m: usize,
    k: usize,
    p: usize,
    out: &mut [O],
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
                rows.fill(O::default());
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
                    *o = O::from_i128(acc, "an entry of an integer matrix product")?;
                }
            }
            Ok(())
        })
}

/// Rows `r0..` of the product, in 64-bit arithmetic, which the caller has shown to be exact.
fn mul_block_i64<O: Out>(a: &[i64], b: &[i64], k: usize, p: usize, r0: usize, rows: &mut [O]) {
    rows.fill(O::default());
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
                        o.mac(x, y);
                    }
                }
            }
        }
    }
}

/// Rows `r0..` of the product, accumulated in 128-bit integers.
fn mul_block_i128<O: Out>(
    a: &[i64],
    b: &[i64],
    k: usize,
    p: usize,
    r0: usize,
    rows: &mut [O],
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
            *o = O::from_i128(s, "an entry of an integer matrix product")?;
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

    /// [`mul_wide`] against products of big integers: equal where the result fits in 128 bits,
    /// an overflow error otherwise.
    #[test]
    fn big_products_match_big_integers() {
        let mut rng = Rng::new(11);
        let big = |rng: &mut Rng, bits: u64| -> BigInt {
            let mut x = BigInt::from(rng.range_i64(-(1 << 40), 1 << 40));
            while x.bits() < bits {
                x = (x << 37u32) + rng.range_i64(0, 1 << 37);
            }
            let extra = x.bits() - bits;
            x >> extra
        };
        for (m, k, p, abound, bbits) in [
            (1, 1, 1, 3, 1),
            (2, 3, 4, 1000, 61),
            (2, 3, 4, 1000, 62),
            (3, 3, 3, 1 << 30, 63),
            (5, 7, 9, 1 << 20, 124),
            (16, 40, 33, 1 << 12, 400),
            (40, 40, 300, 1 << 40, 130),
            (8, 8, 8, i64::MAX / 4, 1000),
        ] {
            let a: Vec<i64> = (0..m * k).map(|_| rng.range_i64(-abound, abound)).collect();
            let mut b: Vec<BigInt> = (0..k * p).map(|_| big(&mut rng, bbits)).collect();
            // Edge values: the extremes of the balanced digits, and zero.
            b[0] = BigInt::from(1i64 << 61);
            if b.len() > 2 {
                b[1] = BigInt::from(-(1i64 << 61) - 1);
                b[2] = BigInt::from(0);
            }
            let got = mul_big(&a, &b, m, k, p).unwrap();
            for i in 0..m {
                for j in 0..p {
                    let want: BigInt = (0..k)
                        .map(|t| BigInt::from(a[i * k + t]) * &b[t * p + j])
                        .sum();
                    assert_eq!(got[i * p + j], want, "({m}, {k}, {p}) entry ({i}, {j})");
                }
            }
        }
        let mut d = [0i64; 3];
        for x in [
            -(BigInt::from(1u8) << 123u32),
            (BigInt::from(1u8) << 123u32) - 1,
            BigInt::from(-5),
        ] {
            balanced_digits(&x, 62, &mut d);
            let back: BigInt = d
                .iter()
                .rev()
                .fold(BigInt::from(0u8), |acc, &v| (acc << 62u32) + v);
            assert_eq!(back, x);
            assert!(d.iter().all(|&v| v.unsigned_abs() <= 1 << 61));
        }
    }

    #[test]
    fn wide_products_match_big_integers() {
        use num_bigint::BigInt;
        let mut rng = Rng::new(7);
        let wide = |rng: &mut Rng, bits: u32| -> i128 {
            // A uniform-ish entry of about `bits` bits, of either sign.
            let hi = rng.range_i64(-(1 << 30), 1 << 30) as i128;
            let lo = rng.range_i64(0, i64::MAX) as i128;
            let x = (hi << 63) | lo;
            if bits >= 126 { x } else { x >> (126 - bits) }
        };
        for (m, k, p, abound, bbits, shape) in [
            (1, 1, 1, 10, 70, Shape::General),
            (3, 5, 7, 1000, 100, Shape::General),
            (17, 9, 600, 1 << 20, 90, Shape::General),
            (40, 300, 33, 1 << 40, 80, Shape::General),
            (64, 64, 300, 1 << 17, 110, Shape::General),
            (30, 30, 40, 1 << 30, 60, Shape::Lower),
            (20, 50, 20, i64::MAX / 4, 120, Shape::General),
            (8, 8, 8, 1 << 62, 124, Shape::General),
        ] {
            let mut a: Vec<i64> = (0..m * k).map(|_| rng.range_i64(-abound, abound)).collect();
            if shape == Shape::Lower {
                for i in 0..m {
                    for j in i + 1..k {
                        a[i * k + j] = 0;
                    }
                }
            }
            let b: Vec<i128> = (0..k * p).map(|_| wide(&mut rng, bbits)).collect();
            let expected: Vec<Option<i128>> = (0..m * p)
                .map(|ij| {
                    let (i, j) = (ij / p, ij % p);
                    let s: BigInt = (0..k)
                        .map(|t| BigInt::from(a[i * k + t]) * BigInt::from(b[t * p + j]))
                        .sum();
                    i128::try_from(&s).ok()
                })
                .collect();
            let mut out = vec![0i128; m * p];
            let res = mul_wide(&a, &b, m, k, p, &mut out, shape);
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
        // A right factor beyond the split's range is refused.
        let mut out = vec![0i128; 1];
        assert!(matches!(
            mul_wide(&[1], &[1i128 << 126], 1, 1, 1, &mut out, Shape::General),
            Err(Error::Overflow(_))
        ));
    }

    /// The 128-bit results of 64-bit factors, beyond 64 bits.
    #[test]
    fn products_with_128_bit_results() {
        let mut rng = Rng::new(9);
        for (m, k, p, abound, bbound) in [
            (3, 5, 7, 1 << 40, 1 << 40),
            (40, 300, 33, 1 << 40, 1 << 40),
            (9, 70, 300, 1 << 60, 1 << 62),
        ] {
            let a: Vec<i64> = (0..m * k).map(|_| rng.range_i64(-abound, abound)).collect();
            let b: Vec<i64> = (0..k * p).map(|_| rng.range_i64(-bbound, bbound)).collect();
            let mut out = vec![0i128; m * p];
            mul_into(&a, &b, m, k, p, &mut out, Shape::General).unwrap();
            for (ij, &o) in out.iter().enumerate() {
                let (i, j) = (ij / p, ij % p);
                let s: i128 = (0..k)
                    .map(|t| a[i * k + t] as i128 * b[t * p + j] as i128)
                    .sum();
                assert_eq!(o, s, "{m} x {k} x {p}");
            }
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
