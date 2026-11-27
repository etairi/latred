//! The verifier and the exact reference LLL.

use latred::verify::{
    LatticeCheck, LllConditions, TransformSource, VerifyOptions, det_mod, detect_qary, lll_report,
    lll_report_exact, qary_transform, transform_matches, unimodular_sign, verify,
};
use latred::{IntMatrix, generate, reference};

const EXACT: LllConditions = LllConditions {
    delta: 0.99,
    eta: 0.5,
    tolerance: 0.0,
};

/// A reduced basis from the exact reference LLL, with its input and transformation.
fn reduced(n: usize, k: usize, q: i64, seed: u64) -> (IntMatrix, IntMatrix, IntMatrix) {
    let (input, _) =
        generate::scramble(&generate::qary(n, k, q, seed).unwrap(), 3 * n, 3, seed).unwrap();
    let (out, u) = reference::lll(&input, 99, 100).unwrap();
    (input, out, u)
}

#[test]
fn reference_lll_output_is_exactly_reduced_and_equivalent() {
    for seed in 0..6 {
        let (input, out, u) = reduced(16, 8, 97, seed);
        let r = lll_report_exact(&out, &EXACT).unwrap();
        assert!(r.lll_reduced(), "seed {seed}: {r:?}");
        assert!(r.max_mu <= 0.5 && r.min_lovasz >= 0.99);
        assert_eq!(u.mul(&input).unwrap(), out);
        assert!(unimodular_sign(&u, 4, seed).is_some());
    }
}

#[test]
fn verify_accepts_correct_results() {
    let (input, out, u) = reduced(20, 10, 257, 1);
    let opts = VerifyOptions::default();
    let v = verify(&input, &out, Some(&u), &opts).unwrap();
    assert!(
        matches!(
            v.lattice,
            LatticeCheck::Verified {
                via: TransformSource::Given,
                ..
            }
        ),
        "{:?}",
        v.lattice
    );
    assert!(v.lll.lll_reduced() && v.lll.exact);
    // Without U, the q-ary structure of the latticegen-layout input gives it back.
    let q = generate::qary(20, 10, 257, 1).unwrap();
    let (out, _) = reference::lll(&q, 99, 100).unwrap();
    let v = verify(&q, &out, None, &opts).unwrap();
    assert!(
        matches!(
            v.lattice,
            LatticeCheck::Verified {
                via: TransformSource::Qary,
                ..
            }
        ),
        "{:?}",
        v.lattice
    );
    // Above exact_up_to, the double-double check gives the same verdict.
    let v = verify(
        &q,
        &out,
        None,
        &VerifyOptions {
            exact_up_to: 0,
            ..opts
        },
    )
    .unwrap();
    assert!(v.lll.lll_reduced() && !v.lll.exact);
}

#[test]
fn verify_rejects_a_corrupted_output() {
    let (input, out, u) = reduced(16, 8, 97, 2);
    let mut bad = out.clone();
    bad.set(3, 5, bad.get(3, 5) + 1);
    let v = verify(&input, &bad, Some(&u), &VerifyOptions::default()).unwrap();
    assert!(
        matches!(v.lattice, LatticeCheck::Failed(_)),
        "{:?}",
        v.lattice
    );
    assert!(!transform_matches(&input, &bad, &u, 3, 9).unwrap());
}

#[test]
fn verify_rejects_a_wrong_or_non_unimodular_transform() {
    let (input, out, u) = reduced(16, 8, 97, 3);
    let mut bad_u = u.clone();
    bad_u.set(0, 0, bad_u.get(0, 0) + 1);
    assert!(!transform_matches(&input, &out, &bad_u, 3, 1).unwrap());
    // A sublattice of index 2: output = U input holds, but det U = 2.
    let mut double = IntMatrix::identity(16);
    double.set(0, 0, 2);
    let sub = double.mul(&input).unwrap();
    assert!(transform_matches(&input, &sub, &double, 3, 1).unwrap());
    let v = verify(&input, &sub, Some(&double), &VerifyOptions::default()).unwrap();
    assert_eq!(
        v.lattice,
        LatticeCheck::Failed("U is not unimodular".into())
    );
}

#[test]
fn qary_reconstruction_rejects_vectors_outside_the_lattice() {
    let q = generate::qary(12, 6, 31, 4).unwrap();
    let s = detect_qary(&q).unwrap();
    assert_eq!((s.q, s.identity.len(), s.qcols.len()), (31, 6, 6));
    let mut reversed = q.clone();
    reversed.reverse_rows();
    assert!(detect_qary(&reversed).is_some());
    let mut bad = q.clone();
    bad.set(0, 0, 2);
    let err = qary_transform(&q, &bad, &s).unwrap_err();
    assert!(err.contains("not in the lattice"), "{err}");
    // A non-q-ary basis has no structure, and the lattice check is then unknown.
    let plain = IntMatrix::from_rows(&[[2, 1], [1, 3]]).unwrap();
    assert!(detect_qary(&plain).is_none());
    let v = verify(&plain, &plain, None, &VerifyOptions::default()).unwrap();
    assert_eq!(v.lattice, LatticeCheck::Unknown);
}

#[test]
fn lll_conditions_detect_violations_in_both_precisions() {
    let (_, out, _) = reduced(16, 8, 97, 5);
    // Not size-reduced: b_2 += 5 b_1.
    let mut nsr = out.clone();
    for j in 0..nsr.ncols() {
        nsr.set(1, j, nsr.get(1, j) + 5 * nsr.get(0, j));
    }
    for r in [
        lll_report_exact(&nsr, &EXACT).unwrap(),
        lll_report(&nsr, &EXACT).unwrap(),
    ] {
        assert!(!r.size_reduced && r.weakly_reduced, "{r:?}");
    }
    // Lovász fails for the swapped orthogonal basis (0, 10), (1, 0): ratio 1/100.
    let swapped = IntMatrix::from_rows(&[[0, 10], [1, 0]]).unwrap();
    for r in [
        lll_report_exact(&swapped, &EXACT).unwrap(),
        lll_report(&swapped, &EXACT).unwrap(),
    ] {
        assert!(r.size_reduced && !r.weakly_reduced, "{r:?}");
        assert!((r.min_lovasz - 0.01).abs() < 1e-15 && r.lovasz_index == 2);
    }
}

#[test]
fn exact_and_double_double_reports_agree() {
    for seed in 0..4 {
        let (input, out, _) = reduced(24, 12, 1009, seed);
        for b in [&input, &out] {
            let (e, d) = (
                lll_report_exact(b, &EXACT).unwrap(),
                lll_report(b, &EXACT).unwrap(),
            );
            assert_eq!(
                (e.size_reduced, e.weakly_reduced),
                (d.size_reduced, d.weakly_reduced)
            );
            assert!((e.max_mu - d.max_mu).abs() <= 1e-12 * e.max_mu.max(1.0));
            assert!((e.min_lovasz - d.min_lovasz).abs() <= 1e-12 * e.min_lovasz.max(1.0));
            assert_eq!(e.lovasz_index, d.lovasz_index);
        }
    }
}

#[test]
fn determinant_modulo_a_prime() {
    let p = 2_147_483_647;
    let m = IntMatrix::from_rows(&[[2, 1], [1, 1]]).unwrap();
    assert_eq!(det_mod(&m, p), 1);
    let m = IntMatrix::from_rows(&[[0, 3], [5, 0]]).unwrap();
    assert_eq!(det_mod(&m, p), p - 15);
    let singular = IntMatrix::from_rows(&[[1, 2], [2, 4]]).unwrap();
    assert_eq!(det_mod(&singular, p), 0);
    let (_, u) = generate::scramble(&IntMatrix::identity(30), 200, 5, 8).unwrap();
    assert!(unimodular_sign(&u, 4, 2).is_some());
}
