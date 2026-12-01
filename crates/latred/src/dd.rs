//! Double-double arithmetic: an unevaluated sum $`\mathrm{hi} + \mathrm{lo}`$ of two doubles, with
//! about 106 bits of precision.
//!
//! The verifier uses it so that its Gram–Schmidt data does not share the rounding errors of the
//! double-precision code it checks. The algorithms are the classical error-free transformations
//! (Knuth's two-sum, Dekker's product through a fused multiply-add) and the accurate
//! double-double sum.

use std::cmp::Ordering;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// A double-double number $`\mathrm{hi} + \mathrm{lo}`$ with
/// $`|\mathrm{lo}| \le \mathrm{ulp}(\mathrm{hi})/2`$.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Dd {
    /// The leading double.
    pub hi: f64,
    /// The trailing double.
    pub lo: f64,
}

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

#[inline]
fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    (s, b - (s - a))
}

#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, a.mul_add(b, -p))
}

impl Dd {
    /// Zero.
    pub const ZERO: Dd = Dd { hi: 0.0, lo: 0.0 };
    /// One.
    pub const ONE: Dd = Dd { hi: 1.0, lo: 0.0 };

    /// The double `x`, exactly.
    pub fn from_f64(x: f64) -> Dd {
        Dd { hi: x, lo: 0.0 }
    }

    /// The integer `x`, exactly.
    pub fn from_i64(x: i64) -> Dd {
        Self::from_i128(x as i128)
    }

    /// The integer `x`, exactly when $`|x| < 2^{106}`$, otherwise rounded.
    pub fn from_i128(x: i128) -> Dd {
        let hi = x as f64;
        // `hi` is an integer within 2^127 of x, so the remainder is exact in i128.
        let hi_int = hi as i128;
        let lo = x.wrapping_sub(hi_int) as f64;
        let (s, e) = quick_two_sum(hi, lo);
        Dd { hi: s, lo: e }
    }

    /// The nearest double.
    pub fn to_f64(self) -> f64 {
        self.hi + self.lo
    }

    /// Whether both parts are finite.
    pub fn is_finite(self) -> bool {
        self.hi.is_finite() && self.lo.is_finite()
    }

    /// The absolute value.
    pub fn abs(self) -> Dd {
        if self.hi < 0.0 || (self.hi == 0.0 && self.lo < 0.0) {
            -self
        } else {
            self
        }
    }

    /// The product with a double.
    pub fn mul_f64(self, b: f64) -> Dd {
        let (p, e) = two_prod(self.hi, b);
        let e = e + self.lo * b;
        let (s, e) = quick_two_sum(p, e);
        Dd { hi: s, lo: e }
    }

    /// The square root, or NaN for a negative number.
    pub fn sqrt(self) -> Dd {
        if self.hi <= 0.0 {
            return if self.hi == 0.0 {
                Dd::ZERO
            } else {
                Dd {
                    hi: f64::NAN,
                    lo: f64::NAN,
                }
            };
        }
        // One Newton step from the double square root doubles the precision.
        let q = self.hi.sqrt();
        let (p, e) = two_prod(q, q);
        let r = (Dd {
            hi: self.hi,
            lo: self.lo,
        } - Dd { hi: p, lo: e })
        .to_f64();
        let (s, e) = quick_two_sum(q, r / (2.0 * q));
        Dd { hi: s, lo: e }
    }

    /// The binary logarithm, to double precision.
    pub fn log2(self) -> f64 {
        self.hi.log2() + (self.lo / self.hi) / std::f64::consts::LN_2
    }
}

impl Add for Dd {
    type Output = Dd;
    #[inline]
    fn add(self, b: Dd) -> Dd {
        let (s, e) = two_sum(self.hi, b.hi);
        let (t, f) = two_sum(self.lo, b.lo);
        let (s, e) = quick_two_sum(s, e + t);
        let (s, e) = quick_two_sum(s, e + f);
        Dd { hi: s, lo: e }
    }
}

impl Neg for Dd {
    type Output = Dd;
    #[inline]
    fn neg(self) -> Dd {
        Dd {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
}

impl Sub for Dd {
    type Output = Dd;
    #[inline]
    fn sub(self, b: Dd) -> Dd {
        self + (-b)
    }
}

impl Mul for Dd {
    type Output = Dd;
    #[inline]
    fn mul(self, b: Dd) -> Dd {
        let (p, e) = two_prod(self.hi, b.hi);
        let e = e + (self.hi * b.lo + self.lo * b.hi);
        let (s, e) = quick_two_sum(p, e);
        Dd { hi: s, lo: e }
    }
}

impl Div for Dd {
    type Output = Dd;
    #[inline]
    fn div(self, b: Dd) -> Dd {
        let q1 = self.hi / b.hi;
        let r = self - b.mul_f64(q1);
        let q2 = r.hi / b.hi;
        let r = r - b.mul_f64(q2);
        let q3 = r.hi / b.hi;
        let (s, e) = quick_two_sum(q1, q2);
        Dd { hi: s, lo: e } + Dd::from_f64(q3)
    }
}

impl PartialOrd for Dd {
    fn partial_cmp(&self, other: &Dd) -> Option<Ordering> {
        match self.hi.partial_cmp(&other.hi) {
            Some(Ordering::Equal) => self.lo.partial_cmp(&other.lo),
            o => o,
        }
    }
}
