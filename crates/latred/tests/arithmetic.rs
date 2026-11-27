//! The random generator, exact matrix products and double-double arithmetic.

use latred::dd::Dd;
use latred::rng::Rng;
use latred::{Error, IntMatrix};

#[test]
fn rng_is_reproducible_and_stays_in_range() {
    let (mut a, mut b) = (Rng::new(42), Rng::new(42));
    for _ in 0..1000 {
        assert_eq!(a.next_u64(), b.next_u64());
    }
    let mut r = Rng::new(1);
    let mut seen = [false; 7];
    for _ in 0..1000 {
        let x = r.below(7);
        assert!(x < 7);
        seen[x as usize] = true;
        let y = r.range_i64(-3, 3);
        assert!((-3..=3).contains(&y));
    }
    assert!(seen.iter().all(|&s| s));
    let z = r.range_i64(i64::MIN, i64::MAX);
    let _ = z;
}

#[test]
fn matrix_product_is_exact_and_checked() {
    let a = IntMatrix::from_rows(&[[1, 2, 3], [4, 5, 6]]).unwrap();
    let b = IntMatrix::from_rows(&[[7, 8], [9, 10], [11, 12]]).unwrap();
    assert_eq!(
        a.mul(&b).unwrap(),
        IntMatrix::from_rows(&[[58, 64], [139, 154]]).unwrap()
    );
    let big = IntMatrix::from_rows(&[[i64::MAX, i64::MAX]]).unwrap();
    let ones = IntMatrix::from_rows(&[[1], [1]]).unwrap();
    assert!(matches!(big.mul(&ones), Err(Error::Overflow(_))));
    assert!(matches!(a.mul(&a), Err(Error::Shape(_))));
}

#[test]
fn row_operations() {
    let mut m = IntMatrix::from_rows(&[[1, 2], [3, 4], [5, 6]]).unwrap();
    m.swap_rows(0, 2);
    assert_eq!(m.row(0), &[5, 6]);
    m.reverse_rows();
    assert_eq!(m, IntMatrix::from_rows(&[[1, 2], [3, 4], [5, 6]]).unwrap());
    assert_eq!(
        m.transpose(),
        IntMatrix::from_rows(&[[1, 3, 5], [2, 4, 6]]).unwrap()
    );
    assert_eq!(m.max_abs(), 6);
}

fn dd_to_i128(x: Dd) -> i128 {
    x.hi as i128 + x.lo as i128
}

#[test]
fn double_double_integers_are_exact() {
    for x in [0, 1, -1, i64::MAX, i64::MIN, (1 << 53) + 1, -(1 << 60) - 7] {
        assert_eq!(dd_to_i128(Dd::from_i64(x)), x as i128, "{x}");
    }
    let mut rng = Rng::new(3);
    for _ in 0..1000 {
        let (a, b) = (
            (rng.next_u64() >> 12) as i64 - (1 << 51),
            (rng.next_u64() >> 12) as i64 - (1 << 51),
        );
        let p = Dd::from_i64(a) * Dd::from_i64(b);
        assert_eq!(dd_to_i128(p), a as i128 * b as i128, "{a} * {b}");
        let s = Dd::from_i64(a) + Dd::from_i64(b) - Dd::from_i64(b);
        assert_eq!(dd_to_i128(s), a as i128);
    }
}

#[test]
fn double_double_division_and_square_root_are_accurate() {
    let mut rng = Rng::new(4);
    for _ in 0..1000 {
        let x = Dd::from_i64((rng.next_u64() >> 2) as i64 + 1)
            * Dd::from_f64(1.0 + rng.below(1000) as f64);
        let y = Dd::from_i64((rng.next_u64() >> 20) as i64 + 1);
        let q = x / y;
        let back = (q * y - x).to_f64().abs() / x.to_f64();
        assert!(back < 1e-30, "division error {back}");
        let r = x.sqrt();
        let sq = (r * r - x).to_f64().abs() / x.to_f64();
        assert!(sq < 1e-30, "square root error {sq}");
    }
    assert_eq!(Dd::from_f64(0.0).sqrt(), Dd::ZERO);
    assert!(Dd::from_f64(-1.0).sqrt().hi.is_nan());
}
