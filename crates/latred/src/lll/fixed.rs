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

/// `acc += a * b` for the unsigned `a` and `b`, with `acc` unsigned and long enough for the sum.
#[inline]
fn mac_into(acc: &mut [u64], a: &[u64], b: &[u64]) {
    for (i, &ai) in a.iter().enumerate() {
        if ai == 0 {
            continue;
        }
        let row = &mut acc[i..];
        let mut carry = 0u128;
        for (r, &bj) in row.iter_mut().zip(b) {
            let t = u128::from(*r) + u128::from(ai) * u128::from(bj) + carry;
            *r = t as u64;
            carry = t >> 64;
        }
        let mut k = b.len();
        while carry != 0 {
            let t = u128::from(row[k]) + carry;
            row[k] = t as u64;
            carry = t >> 64;
            k += 1;
        }
    }
}

/// The unsigned integer `x` as a [`BigInt`].
fn unsigned_to_big(x: &[u64]) -> BigInt {
    let digits: Vec<u32> = x
        .iter()
        .flat_map(|&l| [l as u32, (l >> 32) as u32])
        .collect();
    BigInt::from_slice(Sign::Plus, &digits)
}

/// `out = p >> f` for the unsigned `p` (the low `out.len()` limbs of the result), and whether a
/// bit of `p` below bit `f` is set.
#[inline]
fn shr_into(p: &[u64], f: u32, out: &mut [u64]) -> bool {
    let (limb, bit) = ((f / 64) as usize, f % 64);
    let at = |k: usize| p.get(k).copied().unwrap_or(0);
    for (k, o) in out.iter_mut().enumerate() {
        let lo = at(k + limb) >> bit;
        let hi = if bit == 0 {
            0
        } else {
            at(k + limb + 1) << (64 - bit)
        };
        *o = lo | hi;
    }
    p[..limb.min(p.len())].iter().any(|&t| t != 0)
        || (bit > 0 && limb < p.len() && p[limb] & ((1u64 << bit) - 1) != 0)
}

/// `y += x + extra` (with `subtract`, `y -= x`), modulo `2^(64 l)` for the `l` limbs of `y`.
#[inline]
fn add_sub_into(y: &mut [u64], x: &[u64], extra: bool, subtract: bool) {
    if subtract {
        let mut borrow = false;
        for (t, &q) in y.iter_mut().zip(x) {
            let (s, b1) = t.overflowing_sub(q);
            let (s, b2) = s.overflowing_sub(u64::from(borrow));
            *t = s;
            borrow = b1 || b2;
        }
    } else {
        let mut carry = extra;
        for (t, &q) in y.iter_mut().zip(x) {
            let (s, c1) = t.overflowing_add(q);
            let (s, c2) = s.overflowing_add(u64::from(carry));
            *t = s;
            carry = c1 || c2;
        }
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
    let mut acc = vec![0u64; wl + 1];
    let mut mag = vec![0u64; l];
    for k in 0..m {
        let (done, rest) = a.split_at_mut((k + 1) * row_len);
        let x = &done[k * row_len + k * l..];
        let len = len0 - k;
        // ||x||^2, exactly, then its square root and alpha as in the big-integer version.
        acc.fill(0);
        for i in 0..len {
            magnitude_into(&x[i * l..(i + 1) * l], &mut mag);
            mac_into(&mut acc, &mag, &mag);
        }
        let norm = unsigned_to_big(&acc).sqrt();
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
            mac_into(&mut acc, vi, vi);
        }
        let vtv = unsigned_to_big(&acc);
        rr[k * m + k] = alpha;
        if vtv.is_zero() || k + 1 == m {
            continue;
        }
        macro_rules! fixed_width {
            ($($w:literal)*) => {
                match l {
                    $($w => {
                        rest.par_chunks_mut(row_len).for_each(|row| {
                            update_row::<$w>(&mut row[k * $w..], &vm, &vneg, len, frac, &vtv)
                        });
                        for j in k + 1..m {
                            rr[k * m + j] =
                                to_big(&a[j * row_len + k * l..j * row_len + (k + 1) * l]);
                        }
                        continue;
                    })*
                    _ => {}
                }
            };
        }
        fixed_width!(3 4 5 6 7 8 9 10 11 12 13 14 15 16);
        rest.par_chunks_mut(row_len).for_each(|row| {
            let y = &mut row[k * l..];
            // v^T y: the products of positive and of negative sign summed apart.
            let (mut pos, mut neg) = (vec![0u64; wl + 1], vec![0u64; wl + 1]);
            let mut ym = vec![0u64; l];
            for i in 0..len {
                let yneg = magnitude_into(&y[i * l..(i + 1) * l], &mut ym);
                let acc = if vneg[i] != yneg { &mut neg } else { &mut pos };
                mac_into(acc, &vm[i * l..(i + 1) * l], &ym);
            }
            // 2 v^T y / v^T v at scale 2^f, rounded toward zero.
            let c = ((unsigned_to_big(&pos) - unsigned_to_big(&neg)) << (frac + 1)) / &vtv;
            if c.is_zero() {
                return;
            }
            let (csign, cm) = c.to_u64_digits();
            // y_i -= floor(c v_i / 2^f): for a negative product -P, floor(-P / 2^f) is
            // -ceil(P / 2^f).
            let mut prod = vec![0u64; cm.len() + l + 1];
            let mut q = vec![0u64; l];
            for i in 0..len {
                let negative = (csign == Sign::Minus) != vneg[i];
                prod.fill(0);
                mac_into(&mut prod, &cm, &vm[i * l..(i + 1) * l]);
                let low = shr_into(&prod, frac, &mut q);
                let yi = &mut y[i * l..(i + 1) * l];
                if negative {
                    add_sub_into(yi, &q, low, false);
                } else {
                    add_sub_into(yi, &q, false, true);
                }
            }
        });
        for j in k + 1..m {
            rr[k * m + j] = to_big(&a[j * row_len + k * l..j * row_len + (k + 1) * l]);
        }
    }
    rr
}

/// The update of one later row `y` by reflector `(vm, vneg)` of `len` entries, for entries of
/// `L` limbs: the loop of [`householder_rows`] with the widths known at compile time.
fn update_row<const L: usize>(
    y: &mut [u64],
    vm: &[u64],
    vneg: &[bool],
    len: usize,
    frac: u32,
    vtv: &BigInt,
) {
    let wl = 2 * L + 2;
    let (mut pos, mut neg) = (vec![0u64; wl], vec![0u64; wl]);
    let mut ym = [0u64; L];
    for i in 0..len {
        let yi: &[u64; L] = y[i * L..(i + 1) * L].try_into().expect("L limbs");
        let vi: &[u64; L] = vm[i * L..(i + 1) * L].try_into().expect("L limbs");
        let yneg = negative(yi);
        let acc = if vneg[i] != yneg { &mut neg } else { &mut pos };
        if yneg {
            ym.copy_from_slice(yi);
            negate(&mut ym);
            mac_fixed::<L>(acc, vi, &ym);
        } else {
            mac_fixed::<L>(acc, vi, yi);
        }
    }
    let c = ((unsigned_to_big(&pos) - unsigned_to_big(&neg)) << (frac + 1)) / vtv;
    if c.is_zero() {
        return;
    }
    let (csign, cm) = c.to_u64_digits();
    let mut prod = vec![0u64; cm.len() + L + 1];
    let mut q = [0u64; L];
    for i in 0..len {
        let vi: &[u64; L] = vm[i * L..(i + 1) * L].try_into().expect("L limbs");
        let negative = (csign == Sign::Minus) != vneg[i];
        prod.fill(0);
        for (t, &ct) in cm.iter().enumerate() {
            if ct == 0 {
                continue;
            }
            let row = &mut prod[t..t + L + 1];
            let mut carry = 0u128;
            for j in 0..L {
                let x = u128::from(row[j]) + u128::from(ct) * u128::from(vi[j]) + carry;
                row[j] = x as u64;
                carry = x >> 64;
            }
            let x = u128::from(row[L]) + carry;
            row[L] = x as u64;
            // The top limb cannot overflow: the product fits in cm.len() + L limbs.
            debug_assert!(x >> 64 == 0 || t + L + 1 < prod.len());
            if x >> 64 != 0 {
                let mut k = t + L + 1;
                let mut carry = x >> 64;
                while carry != 0 {
                    let x = u128::from(prod[k]) + carry;
                    prod[k] = x as u64;
                    carry = x >> 64;
                    k += 1;
                }
            }
        }
        let low = shr_into(&prod, frac, &mut q);
        let yi = &mut y[i * L..(i + 1) * L];
        if negative {
            add_sub_into(yi, &q, low, false);
        } else {
            add_sub_into(yi, &q, false, true);
        }
    }
}

/// `acc += a * b` for `L`-limb unsigned `a` and `b`, with `acc` at least `2 L + 2` limbs.
#[inline(always)]
fn mac_fixed<const L: usize>(acc: &mut [u64], a: &[u64; L], b: &[u64; L]) {
    let acc = &mut acc[..2 * L + 2];
    for i in 0..L {
        let ai = a[i];
        if ai == 0 {
            continue;
        }
        let mut carry = 0u128;
        for j in 0..L {
            let t = u128::from(acc[i + j]) + u128::from(ai) * u128::from(b[j]) + carry;
            acc[i + j] = t as u64;
            carry = t >> 64;
        }
        let mut k = i + L;
        while carry != 0 {
            let t = u128::from(acc[k]) + carry;
            acc[k] = t as u64;
            carry = t >> 64;
            k += 1;
        }
    }
}

/// The limbs of the entries of `a`, `l` per entry.
pub(crate) fn to_limbs(a: &[BigInt], l: usize) -> Vec<u64> {
    let mut out = vec![0u64; a.len() * l];
    out.par_chunks_mut(l)
        .zip(a.par_iter())
        .for_each(|(dst, x)| from_big(x, dst));
    out
}
