//! Householder reflections in fixed point on limb arrays, for the R-factors of 256-bit
//! reductions (see [`qr::r_factor_fixed`](super::qr::r_factor_fixed)).
//!
//! An entry is an integer of `l` 64-bit limbs in two's complement, least significant first,
//! standing for itself over $`2^f`$. The arithmetic is that of the big-integer version it
//! replaces, operation for operation, so the results are the same integers: dot products are
//! summed exactly and shifted once (rounding toward $`-\infty`$), the coefficient of each
//! reflection is a quotient rounded toward zero, and every update is a product shifted right.
//! The quotients and square roots, a few per row, go through [`BigInt`]; the products and sums,
//! which are most of the work, use the limbs directly, without allocations.

use num_bigint::{BigInt, Sign};
use num_traits::Zero;
use rayon::prelude::*;

/// Whether the two's complement integer `x` is negative.
fn negative(x: &[u64]) -> bool {
    x.last().is_some_and(|&t| t >> 63 == 1)
}

/// The absolute value of `x` into `out` (same length), returning whether `x` was negative.
fn magnitude_into(x: &[u64], out: &mut [u64]) -> bool {
    out.copy_from_slice(x);
    let neg = negative(x);
    if neg {
        negate(out);
    }
    neg
}

/// `x = -x`, in place.
fn negate(x: &mut [u64]) {
    let mut carry = true;
    for t in x.iter_mut() {
        let (s, c) = (!*t).overflowing_add(u64::from(carry));
        *t = s;
        carry = c;
    }
}

/// `acc += sign * a * b` for the magnitudes `a` and `b`, with `acc` in two's complement and long
/// enough for the result.
fn mac(acc: &mut [u64], a: &[u64], b: &[u64], subtract: bool, prod: &mut [u64]) {
    let len = a.len() + b.len();
    let prod = &mut prod[..len];
    prod.fill(0);
    for (i, &ai) in a.iter().enumerate() {
        if ai == 0 {
            continue;
        }
        let mut carry = 0u128;
        for (j, &bj) in b.iter().enumerate() {
            let t = u128::from(ai) * u128::from(bj) + u128::from(prod[i + j]) + carry;
            prod[i + j] = t as u64;
            carry = t >> 64;
        }
        prod[i + b.len()] = carry as u64;
    }
    if subtract {
        let mut borrow = false;
        for (k, t) in acc.iter_mut().enumerate() {
            let p = prod.get(k).copied().unwrap_or(0);
            let (s, b1) = t.overflowing_sub(p);
            let (s, b2) = s.overflowing_sub(u64::from(borrow));
            *t = s;
            borrow = b1 || b2;
        }
    } else {
        let mut carry = false;
        for (k, t) in acc.iter_mut().enumerate() {
            let p = prod.get(k).copied().unwrap_or(0);
            let (s, c1) = t.overflowing_add(p);
            let (s, c2) = s.overflowing_add(u64::from(carry));
            *t = s;
            carry = c1 || c2;
        }
    }
}

/// The two's complement integer `x` as a [`BigInt`].
fn to_big(x: &[u64]) -> BigInt {
    let mut m = x.to_vec();
    let neg = negative(x);
    if neg {
        negate(&mut m);
    }
    let digits: Vec<u32> = m
        .iter()
        .flat_map(|&l| [l as u32, (l >> 32) as u32])
        .collect();
    BigInt::from_slice(if neg { Sign::Minus } else { Sign::Plus }, &digits)
}

/// `x` into the `l`-limb two's complement `out`. `x` must fit.
fn from_big(x: &BigInt, out: &mut [u64]) {
    let (sign, digits) = x.to_u64_digits();
    out.fill(0);
    debug_assert!(
        digits.len() <= out.len(),
        "a fixed-point entry does not fit"
    );
    out[..digits.len()].copy_from_slice(&digits);
    if sign == Sign::Minus {
        negate(out);
    }
}

/// `y -= (c * v) >> f` for the `l`-limb `y`, the magnitudes `cm` of `c` and `vm` of `v`, whose
/// product has the sign `negative`, with the scratch `prod` of `cm.len() + l` limbs and `wide`
/// of one more.
fn sub_scaled(
    y: &mut [u64],
    cm: &[u64],
    vm: &[u64],
    negative: bool,
    f: u32,
    prod: &mut [u64],
    wide: &mut [u64],
) {
    // wide = sign * cm * vm, exactly, in two's complement.
    wide.fill(0);
    mac(wide, cm, vm, negative, prod);
    // Arithmetic shift right by f, keeping the low l limbs of the result.
    let (limb, bit) = ((f / 64) as usize, f % 64);
    let fill = if negative && wide.iter().any(|&t| t != 0) {
        u64::MAX
    } else {
        0
    };
    let at = |k: usize| wide.get(k).copied().unwrap_or(fill);
    let mut borrow = false;
    for (k, t) in y.iter_mut().enumerate() {
        let lo = at(k + limb) >> bit;
        let hi = if bit == 0 {
            0
        } else {
            at(k + limb + 1) << (64 - bit)
        };
        let (s, b1) = t.overflowing_sub(lo | hi);
        let (s, b2) = s.overflowing_sub(u64::from(borrow));
        *t = s;
        borrow = b1 || b2;
    }
}

/// [`householder_rows_big`](super::qr) on limb arrays: the `m` rows of `a`, each `len0` entries
/// of `l` limbs, row-major, in fixed point with `frac` fraction bits. Returns the upper
/// triangular factor, row-major $`m \times m`$, as [`BigInt`]s in the same fixed point.
pub(crate) fn householder_rows(
    a: &mut [u64],
    m: usize,
    len0: usize,
    l: usize,
    frac: u32,
) -> Vec<BigInt> {
    let mut rr = vec![BigInt::ZERO; m * m];
    let row_len = len0 * l;
    // Scratch: sums of squares and products need 2 l limbs and a few bits more.
    let wl = 2 * l + 1;
    let mut acc = vec![0u64; wl];
    let mut prod = vec![0u64; 2 * l];
    let mut mag = vec![0u64; l];
    for k in 0..m {
        let (done, rest) = a.split_at_mut((k + 1) * row_len);
        let x = &done[k * row_len + k * l..];
        let len = len0 - k;
        // ||x||^2, exactly, then its square root and alpha as in the big-integer version.
        acc.fill(0);
        for i in 0..len {
            magnitude_into(&x[i * l..(i + 1) * l], &mut mag);
            mac(&mut acc, &mag, &mag, false, &mut prod);
        }
        let norm = to_big(&acc).sqrt();
        let x0_negative = negative(&x[..l]);
        let alpha = if x0_negative { norm } else { -norm };
        // v = x with v_0 - alpha, as magnitudes and signs.
        let mut v = x[..len * l].to_vec();
        let mut v0 = vec![0u64; l];
        from_big(&(to_big(&v[..l]) - &alpha), &mut v0);
        v[..l].copy_from_slice(&v0);
        let mut vm = vec![0u64; len * l];
        let mut vneg = vec![false; len];
        for i in 0..len {
            vneg[i] = magnitude_into(&v[i * l..(i + 1) * l], &mut vm[i * l..(i + 1) * l]);
        }
        acc.fill(0);
        for i in 0..len {
            let vi = &vm[i * l..(i + 1) * l];
            mac(&mut acc, vi, vi, false, &mut prod);
        }
        let vtv = to_big(&acc);
        rr[k * m + k] = alpha;
        if vtv.is_zero() || k + 1 == m {
            continue;
        }
        rest.par_chunks_mut(row_len).for_each(|row| {
            let y = &mut row[k * l..];
            let mut acc = vec![0u64; wl];
            let mut prod = vec![0u64; 2 * l];
            let mut ym = vec![0u64; l];
            for i in 0..len {
                let yneg = magnitude_into(&y[i * l..(i + 1) * l], &mut ym);
                mac(
                    &mut acc,
                    &vm[i * l..(i + 1) * l],
                    &ym,
                    vneg[i] != yneg,
                    &mut prod,
                );
            }
            // 2 v^T y / v^T v at scale 2^f, rounded toward zero.
            let c = (to_big(&acc) << (frac + 1)) / &vtv;
            if c.is_zero() {
                return;
            }
            let (csign, cm) = c.to_u64_digits();
            let mut wide = vec![0u64; cm.len() + l + 1];
            let mut prod2 = vec![0u64; cm.len() + l];
            for i in 0..len {
                let neg = (csign == Sign::Minus) != vneg[i];
                sub_scaled(
                    &mut y[i * l..(i + 1) * l],
                    &cm,
                    &vm[i * l..(i + 1) * l],
                    neg,
                    frac,
                    &mut prod2,
                    &mut wide,
                );
            }
        });
        for j in k + 1..m {
            rr[k * m + j] = to_big(&a[j * row_len + k * l..j * row_len + (k + 1) * l]);
        }
    }
    rr
}

/// The limbs of the entries of `a`, `l` per entry.
pub(crate) fn to_limbs(a: &[BigInt], l: usize) -> Vec<u64> {
    let mut out = vec![0u64; a.len() * l];
    out.par_chunks_mut(l)
        .zip(a.par_iter())
        .for_each(|(dst, x)| from_big(x, dst));
    out
}
