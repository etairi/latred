//! Reductions of bases with entries beyond 64 bits by lifting, see `lll::reduce_big`.

use latred::lll::{Params, reduce, reduce_big};
use latred::rng::Rng;
use latred::verify::{LllConditions, lll_report_exact_big};
use latred::{BigInt, BigMatrix, IntMatrix, generate};

/// A random integer of exactly `bits` bits (at least 1), of either sign when `signed`.
fn random_big(rng: &mut Rng, bits: u64, signed: bool) -> BigInt {
    let mut x = BigInt::from(1u8);
    while x.bits() < bits {
        x = (x << 31u32) + rng.range_i64(0, 1 << 31);
    }
    x >>= x.bits() - bits;
    if signed && rng.range_i64(0, 2) == 1 {
        -x
    } else {
        x
    }
}

/// The determinant, by fraction-free (Bareiss) elimination.
fn det(m: &BigMatrix) -> BigInt {
    let n = m.nrows();
    let mut a: Vec<Vec<BigInt>> = m.rows().map(|r| r.to_vec()).collect();
    let (mut prev, mut sign) = (BigInt::from(1u8), 1i8);
    for k in 0..n {
        let Some(p) = (k..n).find(|&i| a[i][k] != BigInt::from(0u8)) else {
            return BigInt::from(0u8);
        };
        if p != k {
            a.swap(p, k);
            sign = -sign;
        }
        for i in k + 1..n {
            for j in k + 1..n {
                a[i][j] = (&a[i][j] * &a[k][k] - &a[i][k] * &a[k][j]) / &prev;
            }
        }
        prev = a[k][k].clone();
    }
    if sign < 0 { -prev } else { prev }
}

/// Checks that `out` is U `b` for the unimodular `u` and that it is LLL-reduced, exactly.
fn check(b: &BigMatrix, out: &BigMatrix, u: &BigMatrix) {
    assert_eq!(&u.mul(b).unwrap(), out, "the output is not U B");
    let d = det(u);
    assert!(d == BigInt::from(1) || d == BigInt::from(-1), "det U = {d}");
    let r = lll_report_exact_big(out, &LllConditions::default()).unwrap();
    assert!(r.lll_reduced(), "not LLL-reduced: {r:?}");
}

#[test]
fn knapsack_bases_with_large_entries() {
    let mut rng = Rng::new(1);
    for (n, bits) in [(10, 100u64), (20, 300), (30, 200)] {
        let mut b = BigMatrix::zeros(n, n + 1);
        for i in 0..n {
            b.set(i, 0, random_big(&mut rng, bits, false));
            b.set(i, i + 1, BigInt::from(1u8));
        }
        let red = reduce_big(&b, &Params::default()).unwrap();
        assert!(red.lifts > 0, "n = {n}, {bits} bits: no lifting");
        assert!(
            red.basis.max_bits() < bits / 2,
            "n = {n}: {} bits",
            red.basis.max_bits()
        );
        check(&b, &red.basis, &red.transform);
    }
}

#[test]
fn qary_bases_with_a_64_bit_modulus() {
    // q = 2^64 - 59, the largest prime below 2^64.
    let q: BigInt = (BigInt::from(1u8) << 64u32) - 59u8;
    let mut rng = Rng::new(2);
    for n in [8, 16, 24] {
        let k = n / 2;
        let mut b = BigMatrix::zeros(n, n);
        for i in 0..n - k {
            b.set(i, i, BigInt::from(1u8));
            for j in n - k..n {
                let a = random_big(&mut rng, 64, false) % &q;
                b.set(i, j, a);
            }
        }
        for i in n - k..n {
            b.set(i, i, q.clone());
        }
        // Reduced directly in 128-bit integers, which keeps the q-vectors.
        let red = reduce_big(&b, &Params::default()).unwrap();
        assert!(red.wide && red.lifts == 0 && red.reversed);
        check(&b, &red.basis, &red.transform);
        // And by lifting, in the order given.
        let mut p = Params::default();
        p.order = latred::lll::InputOrder::AsGiven;
        let red = reduce_big(&b, &p).unwrap();
        check(&b, &red.basis, &red.transform);
    }
}

#[test]
fn uniform_bases_beyond_64_bits() {
    // The reduced vectors are about as long as the input ones, so the lifting stops early and
    // the reduction continues in 128-bit integers.
    let mut rng = Rng::new(3);
    for (n, bits) in [(6, 70u64), (12, 90)] {
        let rows: Vec<Vec<BigInt>> = (0..n)
            .map(|_| (0..n).map(|_| random_big(&mut rng, bits, true)).collect())
            .collect();
        let b = BigMatrix::from_rows(&rows).unwrap();
        let red = reduce_big(&b, &Params::default()).unwrap();
        assert!(red.wide);
        check(&b, &red.basis, &red.transform);
    }
}

#[test]
fn scrambled_bases() {
    // A short basis times a random unimodular matrix with large entries: the rows of the input
    // agree in their leading bits, so its scaled copies are singular.
    let mut rng = Rng::new(4);
    for (n, rounds) in [(6, 40), (10, 60)] {
        let mut b = BigMatrix::identity(n);
        for i in 0..n {
            b.set(i, (i + 1) % n, BigInt::from(rng.range_i64(-3, 4)));
        }
        let mut rows: Vec<Vec<BigInt>> = b.rows().map(|r| r.to_vec()).collect();
        for _ in 0..rounds {
            let (i, j) = (
                rng.range_i64(0, n as i64 - 1) as usize,
                rng.range_i64(0, n as i64 - 1) as usize,
            );
            if i == j {
                continue;
            }
            let f = BigInt::from(rng.range_i64(1, 1 << 20));
            let rj = rows[j].clone();
            for (x, y) in rows[i].iter_mut().zip(&rj) {
                *x += &f * y;
            }
        }
        let b = BigMatrix::from_rows(&rows).unwrap();
        assert!(b.max_bits() > 100, "{} bits", b.max_bits());
        let red = reduce_big(&b, &Params::default()).unwrap();
        assert!(red.basis.max_bits() <= 4, "{} bits", red.basis.max_bits());
        check(&b, &red.basis, &red.transform);
    }
}

#[test]
fn small_entries_as_reduce() {
    let mut rng = Rng::new(5);
    let n = 12;
    let rows: Vec<Vec<i64>> = (0..n)
        .map(|_| (0..n).map(|_| rng.range_i64(-1000, 1000)).collect())
        .collect();
    let b = IntMatrix::from_rows(&rows).unwrap();
    let p = Params::default();
    let small = reduce(&b, &p).unwrap();
    let big = reduce_big(&BigMatrix::from(&b), &p).unwrap();
    assert_eq!(big.lifts, 0);
    assert_eq!(big.basis, BigMatrix::from(&small.basis));
    assert_eq!(big.transform, BigMatrix::from(&small.transform));
}

#[test]
fn without_the_transformation() {
    let mut rng = Rng::new(6);
    let n = 16;
    let mut b = BigMatrix::zeros(n, n + 1);
    for i in 0..n {
        b.set(i, 0, random_big(&mut rng, 150, false));
        b.set(i, i + 1, BigInt::from(1u8));
    }
    let mut p = Params::default();
    p.transform = false;
    let red = reduce_big(&b, &p).unwrap();
    assert_eq!(red.transform.nrows(), 0);
    let with = reduce_big(&b, &Params::default()).unwrap();
    assert_eq!(red.basis, with.basis);
}

#[test]
fn qary_generator_for_any_modulus() {
    // Below 2^63 the entries are those of `generate::qary` with the same seed.
    let small = generate::qary_big(12, 5, &BigInt::from(1031), 7).unwrap();
    assert_eq!(
        small,
        BigMatrix::from(generate::qary(12, 5, 1031, 7).unwrap())
    );
    for q in [
        "18446744073709551557",
        "170141183460469231731687303715884105727",
    ] {
        let q: BigInt = q.parse().unwrap();
        let (n, k) = (10, 4);
        let b = generate::qary_big(n, k, &q, 3).unwrap();
        assert_eq!(b, generate::qary_big(n, k, &q, 3).unwrap());
        let mut a = Vec::new();
        for i in 0..n {
            for j in 0..n {
                let x = b.get(i, j);
                if i < n - k && j >= n - k {
                    assert!(*x >= BigInt::from(0) && *x < q, "entry {x} outside [0, q)");
                    a.push(x.clone());
                } else if i == j {
                    assert_eq!(
                        *x,
                        if i < n - k {
                            BigInt::from(1)
                        } else {
                            q.clone()
                        }
                    );
                } else {
                    assert_eq!(*x, BigInt::from(0));
                }
            }
        }
        // All 24 entries below q/2 would have probability 2^-24: the top bits are drawn.
        assert!(a.iter().any(|x| *x > &q >> 1u32));
    }
    let q = BigInt::from(97);
    assert!(generate::qary_big(4, 2, &BigInt::from(1), 0).is_err());
    assert!(generate::qary_big(4, 5, &q, 0).is_err());
}

/// NTRU-like bases with 128-bit moduli, written by fplll's `latticegen -randseed 1 n 8 128 b`
/// and `n 16 128 b`. Their moduli exceed 2^127, and their reductions need 256-bit integers and
/// R-factors beyond double-double, which 0.3.0 did not have: it failed at the first rank check.
#[test]
fn ntru_like_bases_with_128_bit_moduli() {
    for text in [
        include_str!("data/ntru128-n16.lat"),
        include_str!("data/ntru128-n32.lat"),
    ] {
        let b = latred::io::parse_basis(text).unwrap().into_big();
        assert!(b.max_bits() > 127);
        let red = reduce_big(&b, &Params::default()).unwrap();
        check(&b, &red.basis, &red.transform);
        // The secret key of the scheme is a short vector of the lattice, which comes first.
        let first: BigInt = red.basis.row(0).iter().map(|x| x * x).sum();
        assert!(first.bits() < 16, "|b_1|^2 = {first}");
    }
}

/// q-ary bases with moduli beyond 120 bits: no 128-bit q-ary reduction, so the lifting, whose
/// second pass ends in 256-bit integers. 0.3.0 failed on them.
#[test]
fn qary_bases_with_moduli_beyond_120_bits() {
    for (n, bits) in [(32, 127u32), (24, 200)] {
        let q = (BigInt::from(1) << bits) - 1;
        let b = generate::qary_big(n, n / 2, &q, 1).unwrap();
        let red = reduce_big(&b, &Params::default()).unwrap();
        check(&b, &red.basis, &red.transform);
        assert!(
            red.basis.max_bits() < u64::from(bits) / 2 + 8,
            "{} bits",
            red.basis.max_bits()
        );
    }
}

/// A chain b_i = B e_(i-1) + e_i with B = 2^70 + 3, a basis of Z^n whose reduction needs
/// coefficients of about 2^140 where two large ones meet, beyond the 128-bit transformations of
/// Seysen's reduction. 0.3.0 failed on it at the first rank check. Its transformation, the
/// inverse of the chain, has entries B^(n-1), beyond the 256-bit integers of the reduction from
/// n = 5 on: the reduction after the lifting solves for it instead (0.3.2 reduced the chain only
/// without it from n = 5 on).
#[test]
fn chained_large_coefficients() {
    let big: BigInt = (BigInt::from(1) << 70u32) + 3;
    for (n, transform) in [(4, true), (6, true), (8, true), (6, false)] {
        let mut b = BigMatrix::zeros(n, n);
        for i in 0..n {
            b.set(i, i, BigInt::from(1));
            if i > 0 {
                b.set(i, i - 1, big.clone());
            }
        }
        let mut p = Params::default();
        p.transform = transform;
        let red = reduce_big(&b, &p).unwrap();
        if transform {
            check(&b, &red.basis, &red.transform);
        } else {
            let r = lll_report_exact_big(&red.basis, &LllConditions::default()).unwrap();
            assert!(r.lll_reduced());
        }
        // The lattice is Z^n, so the reduced basis is made of unit vectors.
        assert!(red.basis.max_bits() <= 1, "{:?}", red.basis);
    }
}
