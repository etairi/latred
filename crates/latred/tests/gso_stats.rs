//! R-factors and quality measures.

use latred::dd::Dd;
use latred::gso::{Real, r_factor};
use latred::rng::Rng;
use latred::{Error, IntMatrix, generate, stats};

#[test]
fn r_factor_of_a_known_basis() {
    // b1 = (3, 0), b2 = (4, 5): R11 = 3, R12 = <b2, b1>/|b1| = 4, R22 = |b2*| = 5.
    let b = IntMatrix::from_rows(&[[3, 0], [4, 5]]).unwrap();
    let r = r_factor::<f64>(&b).unwrap();
    assert_eq!(
        (r.get(0, 0), r.get(0, 1), r.get(1, 1), r.get(1, 0)),
        (3.0, 4.0, 5.0, 0.0)
    );
    // The sign convention of the input does not change the R-factor's diagonal.
    let neg = IntMatrix::from_rows(&[[-3, 0], [4, -5]]).unwrap();
    let r = r_factor::<Dd>(&neg).unwrap();
    assert_eq!((r.diag(0).to_f64(), r.diag(1).to_f64()), (3.0, 5.0));
}

/// Max relative error of the entries of RᵀR against the exact Gram matrix.
fn gram_error<T: Real>(b: &IntMatrix) -> f64 {
    let r = r_factor::<T>(b).unwrap();
    let n = b.nrows();
    let mut worst: f64 = 0.0;
    for i in 0..n {
        for j in i..n {
            let exact: i128 = b
                .row(i)
                .iter()
                .zip(b.row(j))
                .map(|(&x, &y)| x as i128 * y as i128)
                .sum();
            let mut s = T::zero();
            for k in 0..=i {
                s = s + r.get(k, i) * r.get(k, j);
            }
            let scale = (b.row(i).iter().map(|&x| (x as f64).powi(2)).sum::<f64>()
                * b.row(j).iter().map(|&x| (x as f64).powi(2)).sum::<f64>())
            .sqrt();
            worst = worst.max(((s.to_f64() - exact as f64) / scale).abs());
        }
    }
    worst
}

#[test]
fn r_factor_reproduces_the_gram_matrix() {
    let mut rng = Rng::new(11);
    for &(n, d) in &[(5, 5), (20, 24), (60, 60)] {
        let data = (0..n * d)
            .map(|_| rng.range_i64(-1 << 20, 1 << 20))
            .collect();
        let b = IntMatrix::from_vec(n, d, data).unwrap();
        let (e64, edd) = (gram_error::<f64>(&b), gram_error::<Dd>(&b));
        assert!(e64 < 1e-12, "f64 error {e64} at n = {n}");
        // The comparison is in f64, so double-double agrees up to the last bits of a double.
        assert!(edd < 1e-15, "double-double error {edd} at n = {n}");
    }
}

#[test]
fn r_factor_rejects_dependent_rows() {
    let b = IntMatrix::from_rows(&[[1, 2, 3], [2, 4, 6]]).unwrap();
    assert_eq!(r_factor::<f64>(&b).unwrap_err(), Error::NotFullRank);
    let wide = IntMatrix::from_rows(&[[1, 0], [0, 1], [1, 1]]).unwrap();
    assert_eq!(r_factor::<Dd>(&wide).unwrap_err(), Error::NotFullRank);
}

#[test]
fn statistics_follow_blasters_formulas() {
    let linear: Vec<f64> = (0..50).map(|i| 3.0 - 0.05 * i as f64).collect();
    assert!((stats::slope(&linear) + 0.05).abs() < 1e-12);
    let p = [2.0, 1.0, 0.0];
    assert!((stats::rhf(&p) - (1.0f64 / 3.0).exp2()).abs() < 1e-15);
    assert_eq!(stats::log_potential(&p), 3.0 * 2.0 + 2.0 * 1.0);
    // GH(1) = Γ(3/2) / √π = 1/2 and GH(2) = 1/√π, for unit volume.
    assert!((stats::gaussian_heuristic(&[0.0]) - 0.5).abs() < 1e-15);
    assert!(
        (stats::gaussian_heuristic(&[0.0, 0.0]) - 1.0 / std::f64::consts::PI.sqrt()).abs() < 1e-15
    );
}

#[test]
fn profile_of_a_qary_basis_sums_to_its_determinant() {
    let b = generate::qary(40, 20, 1031, 5).unwrap();
    let q = stats::quality(&b).unwrap();
    assert!(
        (q.log2_det - 20.0 * (1031f64).log2()).abs() < 1e-9,
        "{}",
        q.log2_det
    );
    assert_eq!(q.n, 40);
    let b1 = b
        .row(0)
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt()
        .log2();
    assert!((q.log2_b1 - b1).abs() < 1e-12);
}
