//! A signed 256-bit integer for reductions whose entries outgrow 128 bits.
//!
//! The reduction is generic over its integers ([`Int`](crate::intmul::Int)). Bases whose reduced
//! vectors have entries of about $`2^{125}`$, as NTRU-like bases with 128-bit moduli do, need
//! more than 128 bits once a transformation multiplies them. [`I256`] is a plain two's
//! complement integer of four 64-bit limbs, `Copy` like the primitive integers, with checked
//! arithmetic that reports overflow instead of wrapping around.

use num_bigint::{BigInt, Sign};

use crate::dd::Dd;

/// A signed 256-bit integer in two's complement, least significant limb first.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) struct I256([u64; 4]);

impl std::fmt::Debug for I256 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.to_big())
    }
}

/// The top bit of the top limb.
const SIGN: u64 = 1 << 63;

impl I256 {
    /// Zero.
    pub(crate) const ZERO: I256 = I256([0; 4]);

    /// The integer `x`.
    pub(crate) fn from_i128(x: i128) -> I256 {
        let lo = x as u128;
        let ext = if x < 0 { u64::MAX } else { 0 };
        I256([lo as u64, (lo >> 64) as u64, ext, ext])
    }

    /// Whether the integer is negative.
    pub(crate) fn is_negative(self) -> bool {
        self.0[3] & SIGN != 0
    }

    fn wrapping_add(self, o: I256) -> I256 {
        let mut r = [0u64; 4];
        let mut carry = false;
        for (i, x) in r.iter_mut().enumerate() {
            let (s, c1) = self.0[i].overflowing_add(o.0[i]);
            let (s, c2) = s.overflowing_add(u64::from(carry));
            *x = s;
            carry = c1 || c2;
        }
        I256(r)
    }

    fn wrapping_sub(self, o: I256) -> I256 {
        let mut r = [0u64; 4];
        let mut borrow = false;
        for (i, x) in r.iter_mut().enumerate() {
            let (s, b1) = self.0[i].overflowing_sub(o.0[i]);
            let (s, b2) = s.overflowing_sub(u64::from(borrow));
            *x = s;
            borrow = b1 || b2;
        }
        I256(r)
    }

    fn wrapping_neg(self) -> I256 {
        I256::ZERO.wrapping_sub(self)
    }

    /// `self + o`, or `None` on overflow.
    pub(crate) fn checked_add(self, o: I256) -> Option<I256> {
        let r = self.wrapping_add(o);
        let neg = self.is_negative();
        (neg != o.is_negative() || r.is_negative() == neg).then_some(r)
    }

    /// `self - o`, or `None` on overflow.
    pub(crate) fn checked_sub(self, o: I256) -> Option<I256> {
        let r = self.wrapping_sub(o);
        let neg = self.is_negative();
        (neg == o.is_negative() || r.is_negative() == neg).then_some(r)
    }

    /// The absolute value, as an unsigned 256-bit integer (which holds that of the minimum too).
    fn magnitude(self) -> [u64; 4] {
        if self.is_negative() {
            self.wrapping_neg().0
        } else {
            self.0
        }
    }

    /// The integer with absolute value `mag` and the given sign, or `None` if it does not fit.
    fn from_magnitude(mag: [u64; 4], negative: bool) -> Option<I256> {
        if mag[3] & SIGN != 0 {
            return (negative && mag == [0, 0, 0, SIGN]).then_some(I256(mag));
        }
        let x = I256(mag);
        Some(if negative { x.wrapping_neg() } else { x })
    }

    /// The bit length of the absolute value, 0 for zero.
    pub(crate) fn bits(self) -> u32 {
        let m = self.magnitude();
        (0..4)
            .rev()
            .find(|&i| m[i] != 0)
            .map_or(0, |i| 64 * i as u32 + 64 - m[i].leading_zeros())
    }

    /// The nearest double (ties to even).
    pub(crate) fn to_f64(self) -> f64 {
        let m = self.magnitude();
        let bits = self.bits();
        let v = if bits <= 128 {
            (u128::from(m[0]) | (u128::from(m[1]) << 64)) as f64
        } else {
            // The top 64 bits, with a sticky bit for the ones below, rounded once by the
            // conversion of a 64-bit integer: its 11 bits below the rounding position hold the
            // sticky bit, so the rounding is the correct one.
            let shift = bits - 64;
            let top = shr_u64(&m, shift);
            let sticky = low_bits_nonzero(&m, shift);
            ((top | u64::from(sticky)) as f64) * f64::from(shift as i32).exp2()
        };
        if self.is_negative() { -v } else { v }
    }

    /// The integer if it fits in 128 bits.
    pub(crate) fn try_to_i128(self) -> Option<i128> {
        let lo = u128::from(self.0[0]) | (u128::from(self.0[1]) << 64);
        let x = lo as i128;
        let ext = if x < 0 { u64::MAX } else { 0 };
        (self.0[2] == ext && self.0[3] == ext).then_some(x)
    }

    /// The integer as a [`BigInt`].
    pub(crate) fn to_big(self) -> BigInt {
        let m = self.magnitude();
        let digits: Vec<u32> = m
            .iter()
            .flat_map(|&l| [l as u32, (l >> 32) as u32])
            .collect();
        let sign = if self.is_negative() {
            Sign::Minus
        } else {
            Sign::Plus
        };
        BigInt::from_slice(sign, &digits)
    }

    /// The integer `x`, or `None` if it does not fit in 256 bits.
    pub(crate) fn from_big(x: &BigInt) -> Option<I256> {
        let (sign, digits) = x.to_u64_digits();
        if digits.len() > 4 {
            return None;
        }
        let mut mag = [0u64; 4];
        mag[..digits.len()].copy_from_slice(&digits);
        I256::from_magnitude(mag, sign == Sign::Minus)
    }

    /// The remainder modulo `p` > 0, in `0..p`.
    pub(crate) fn rem_u64(self, p: u64) -> u64 {
        let m = self.magnitude();
        let r = m
            .iter()
            .rev()
            .fold(0u128, |r, &l| ((r << 64) | u128::from(l)) % u128::from(p))
            as u64;
        if self.is_negative() && r != 0 {
            p - r
        } else {
            r
        }
    }

    /// `self` times `x`, or `None` on overflow.
    pub(crate) fn checked_mul_i128(self, x: i128) -> Option<I256> {
        let a = self.magnitude();
        let b = x.unsigned_abs();
        let b = [b as u64, (b >> 64) as u64];
        let mut prod = [0u64; 6];
        for (i, &ai) in a.iter().enumerate() {
            let mut carry = 0u128;
            for (j, &bj) in b.iter().enumerate() {
                let t = u128::from(ai) * u128::from(bj) + u128::from(prod[i + j]) + carry;
                prod[i + j] = t as u64;
                carry = t >> 64;
            }
            let mut k = i + 2;
            while carry != 0 {
                let t = u128::from(prod[k]) + carry;
                prod[k] = t as u64;
                carry = t >> 64;
                k += 1;
            }
        }
        if prod[4] != 0 || prod[5] != 0 {
            return None;
        }
        let mag = [prod[0], prod[1], prod[2], prod[3]];
        let negative = (self.is_negative() != (x < 0)) && mag != [0; 4];
        I256::from_magnitude(mag, negative)
    }

    /// The integer as a double-double number: exact up to $`2^{106}`$, otherwise rounded, as
    /// [`Dd::from_i128`].
    pub(crate) fn to_dd(self) -> Dd {
        if let Some(x) = self.try_to_i128() {
            return Dd::from_i128(x);
        }
        let hi = self.to_f64();
        // `hi` is an integer within an ulp of the value, so the difference is exact.
        let rest = self
            .checked_sub(I256::from_integral_f64(hi))
            .expect("the rounding error of a double fits")
            .to_f64();
        let s = hi + rest;
        Dd {
            hi: s,
            lo: rest - (s - hi),
        }
    }

    /// The integral double `x`, exactly. `x` must be an integer below $`2^{255}`$ in absolute
    /// value.
    fn from_integral_f64(x: f64) -> I256 {
        if x == 0.0 {
            return I256::ZERO;
        }
        let bits = x.abs().to_bits();
        let exp = ((bits >> 52) & 0x7ff) as i32;
        let mant = (bits & ((1 << 52) - 1)) | (1 << 52);
        // x = mant * 2^(exp - 1075)
        let shift = exp - 1075;
        let mut mag = [0u64; 4];
        if shift <= 0 {
            mag[0] = mant >> (-shift);
        } else {
            let (limb, bit) = ((shift / 64) as usize, (shift % 64) as u32);
            mag[limb] = mant << bit;
            if bit > 0 && limb + 1 < 4 {
                mag[limb + 1] = mant >> (64 - bit);
            }
        }
        I256::from_magnitude(mag, x < 0.0).expect("an integral double below 2^255")
    }

    /// The limbs of the absolute value, least significant first, and the sign.
    pub(crate) fn limbs(self) -> ([u64; 4], bool) {
        (self.magnitude(), self.is_negative())
    }
}

/// The 64 bits of `m` from bit `shift` on.
fn shr_u64(m: &[u64; 4], shift: u32) -> u64 {
    let (limb, bit) = ((shift / 64) as usize, shift % 64);
    let lo = m[limb] >> bit;
    let hi = if bit > 0 && limb + 1 < 4 {
        m[limb + 1] << (64 - bit)
    } else {
        0
    };
    lo | hi
}

/// Whether some bit of `m` below bit `shift` is set.
fn low_bits_nonzero(m: &[u64; 4], shift: u32) -> bool {
    let (limb, bit) = ((shift / 64) as usize, shift % 64);
    m[..limb].iter().any(|&l| l != 0) || (bit > 0 && m[limb] & ((1u64 << bit) - 1) != 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use num_traits::ToPrimitive;

    fn random(rng: &mut Rng, bits: u32) -> BigInt {
        let mut x = BigInt::from(rng.next_u64() >> 1);
        while x.bits() < u64::from(bits) {
            x = (x << 64u32) + rng.next_u64();
        }
        x >>= (x.bits() - u64::from(bits)) as u32;
        if rng.below(2) == 0 { -x } else { x }
    }

    #[test]
    fn arithmetic_agrees_with_big_integers() {
        let mut rng = Rng::new(1);
        let max = BigInt::from(1) << 255u32;
        let fits = |x: &BigInt| *x < max && *x >= -&max;
        for _ in 0..2000 {
            let (ba, bb) = (rng.below(256) as u32 + 1, rng.below(256) as u32 + 1);
            let (x, y) = (random(&mut rng, ba.min(255)), random(&mut rng, bb.min(255)));
            let (a, b) = (I256::from_big(&x).unwrap(), I256::from_big(&y).unwrap());
            assert_eq!(a.to_big(), x);
            assert_eq!(a.bits() as u64, x.bits());
            let sum = &x + &y;
            assert_eq!(
                a.checked_add(b).map(I256::to_big),
                fits(&sum).then_some(sum)
            );
            let diff = &x - &y;
            assert_eq!(
                a.checked_sub(b).map(I256::to_big),
                fits(&diff).then_some(diff)
            );
            let zb = rng.below(127) as u32 + 1;
            let z = random(&mut rng, zb).to_i128().unwrap();
            let prod = &x * z;
            assert_eq!(
                a.checked_mul_i128(z).map(I256::to_big),
                fits(&prod).then_some(prod)
            );
            assert_eq!(a.to_f64(), x.to_f64().unwrap());
            let p = rng.below(u64::MAX - 1) + 1;
            let r = ((&x % p) + p) % p;
            assert_eq!(BigInt::from(a.rem_u64(p)), r);
            assert_eq!(a.try_to_i128(), x.to_i128());
            let dd = a.to_dd();
            // hi + lo is the value to about 2^-106 relative (both are integers beyond 128 bits).
            let back = if a.try_to_i128().is_some() {
                BigInt::from(dd.hi as i128) + BigInt::from(dd.lo as i128)
            } else {
                I256::from_integral_f64(dd.hi).to_big() + I256::from_integral_f64(dd.lo).to_big()
            };
            let err = (&back - &x).to_f64().unwrap().abs();
            assert!(
                err <= x.to_f64().unwrap().abs() * 2f64.powi(-100) + 1.0,
                "{x} as {dd:?}"
            );
        }
    }

    #[test]
    fn edges() {
        let min = I256([0, 0, 0, SIGN]);
        let max = I256([u64::MAX, u64::MAX, u64::MAX, !SIGN]);
        let one = I256::from_i128(1);
        assert_eq!(max.checked_add(one), None);
        assert_eq!(min.checked_sub(one), None);
        assert_eq!(min.checked_mul_i128(-1), None);
        assert_eq!(min.to_big(), -(BigInt::from(1) << 255u32));
        assert_eq!(I256::from_big(&(BigInt::from(1) << 255u32)), None);
        assert_eq!(I256::from_big(&-(BigInt::from(1) << 255u32)), Some(min));
        assert_eq!(I256::from_i128(i128::MIN).try_to_i128(), Some(i128::MIN));
        assert_eq!(
            I256::from_i128(i128::MAX)
                .checked_add(one)
                .unwrap()
                .try_to_i128(),
            None
        );
        assert_eq!(I256::from_i128(-5).rem_u64(3), 1);
        assert_eq!(I256::ZERO.bits(), 0);
    }
}
