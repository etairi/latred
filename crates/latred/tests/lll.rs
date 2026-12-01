//! Tests of the LLL reduction, every output checked by the independent verifier.

use latred::generate::{qary, scramble};
use latred::lll::{DeepTest, GlobalStep, InputOrder, Params, Reduction, reduce, reduce_with};
use latred::stats::{profile, slope};
use latred::verify::{VerifyOptions, verify};
use latred::{Error, IntMatrix, reference};

/// The smallest prime above 2^(n/8), at least 11, as in the instance set S1.
fn s1_prime(n: usize) -> i64 {
    let lo = (2f64.powf(n as f64 / 8.0).floor() as i64 + 1).max(11);
    (lo..)
        .find(|&q| (2..).take_while(|d| d * d <= q).all(|d| q % d != 0))
        .unwrap()
}

/// A q-ary basis with the q-vectors first, as BLASter reads latticegen's files.
fn qary_reversed(n: usize, q: i64, seed: u64) -> IntMatrix {
    let mut b = qary(n, n / 2, q, seed).unwrap();
    b.reverse_rows();
    b
}

fn params() -> Params {
    Params::default()
}

/// Reduces `b`, checks the result with the verifier and returns it.
fn reduce_checked(b: &IntMatrix, p: &Params) -> Reduction {
    let red = reduce(b, p).unwrap_or_else(|e| panic!("{} x {}: {e}", b.nrows(), b.ncols()));
    assert_eq!(
        red.transform.mul(b).unwrap(),
        red.basis,
        "output is not U times input"
    );
    let v = verify(
        b,
        &red.basis,
        Some(&red.transform),
        &VerifyOptions::default(),
    )
    .unwrap();
    assert!(v.lattice.is_verified(), "{:?}", v.lattice);
    if p.size_reduce_output {
        assert!(v.lll.lll_reduced(), "n = {}: {:?}", b.nrows(), v.lll);
    } else {
        assert!(v.lll.weakly_reduced, "n = {}: {:?}", b.nrows(), v.lll);
    }
    red
}

#[test]
fn reduces_qary_lattices_in_both_orders() {
    let mut given = params();
    given.order = InputOrder::AsGiven;
    for n in [2, 3, 5, 17, 40, 64, 65, 100] {
        let q = s1_prime(n);
        for seed in 0..2 {
            reduce_checked(&qary_reversed(n, q, seed), &params());
            reduce_checked(&qary(n, n / 2, q, seed).unwrap(), &params());
            reduce_checked(&qary(n, n / 2, q, seed).unwrap(), &given);
        }
    }
}

/// Moduli whose rows have norms far beyond their Gram–Schmidt norms. The first QR decomposition
/// factors only the coordinates after the q-vectors, which it extracts exactly, so it is exact
/// here; 0.2.0 measured its rounding errors against the whole rows and rejected these bases.
#[test]
fn large_moduli_at_the_first_decomposition() {
    for (n, bits) in [(16, 50), (32, 48), (64, 44)] {
        let b = qary(n, n / 2, (1i64 << bits) - 1, 1).unwrap();
        let red = reduce_checked(&b, &params());
        assert!(red.reversed, "n = {n}");
    }
}

/// Moduli whose reductions overflow 64-bit integers: they are repeated with 128-bit ones, whose
/// segments stop at the cap on their transformations and continue in the next iteration. Release
/// builds only: their double-double decompositions are slow without optimizations.
#[test]
#[cfg_attr(debug_assertions, ignore = "slow without optimizations")]
fn wide_reductions_after_an_overflow() {
    for (n, bits) in [(16, 60), (128, 42), (128, 50)] {
        let b = qary(n, n / 2, (1i64 << bits) - 1, 0).unwrap();
        let red = reduce_checked(&b, &params());
        assert!(red.wide, "n = {n}, {bits} bits");
    }
    // In range, the 64-bit reduction suffices.
    let b = qary(64, 32, (1i64 << 30) - 1, 0).unwrap();
    assert!(!reduce_checked(&b, &params()).wide);
}

#[test]
fn small_segments_and_odd_sizes() {
    for (n, segment) in [(40, 2), (40, 3), (41, 8), (63, 16), (70, 64), (30, 100)] {
        let mut p = params();
        p.segment = segment;
        reduce_checked(&qary_reversed(n, s1_prime(n.max(60)), 7), &p);
    }
}

#[test]
fn deep_lll_both_tests() {
    for n in [10, 40, 80] {
        let b = qary_reversed(n, s1_prime(n), 3);
        for test in [DeepTest::Strict, DeepTest::NonStrict] {
            let mut p = params();
            p.depth = 4;
            p.deep_test = test;
            reduce_checked(&b, &p);
        }
    }
}

#[test]
fn deep_insertions_improve_the_slope_on_average() {
    let (mut plain, mut deep) = (0.0, 0.0);
    for seed in 0..4 {
        let b = qary_reversed(80, s1_prime(80), seed);
        let mut p = params();
        plain += slope(&profile(&reduce_checked(&b, &p).basis).unwrap());
        p.depth = 4;
        deep += slope(&profile(&reduce_checked(&b, &p).basis).unwrap());
    }
    // The slopes are negative: deep-LLL flattens the profile.
    assert!(deep > plain, "deep-LLL {deep} against LLL {plain}");
}

#[test]
fn size_reduction_as_the_global_step() {
    for n in [5, 40, 100] {
        let mut p = params();
        p.global_step = GlobalStep::SizeReduction;
        reduce_checked(&qary_reversed(n, s1_prime(n), 1), &p);
    }
}

#[test]
fn weakly_reduced_output_without_the_final_size_reduction() {
    let mut p = params();
    p.size_reduce_output = false;
    for n in [40, 100] {
        reduce_checked(&qary_reversed(n, s1_prime(n), 2), &p);
    }
}

#[test]
fn other_deltas() {
    for delta in [0.3, 0.75, 0.999] {
        let mut p = params();
        p.delta = delta;
        let red = reduce(&qary_reversed(60, s1_prime(60), 5), &p).unwrap();
        let mut opts = VerifyOptions::default();
        opts.conditions.delta = delta;
        let b = qary_reversed(60, s1_prime(60), 5);
        let v = verify(&b, &red.basis, Some(&red.transform), &opts).unwrap();
        assert!(
            v.lattice.is_verified() && v.lll.lll_reduced(),
            "delta {delta}: {:?}",
            v.lll
        );
    }
}

#[test]
fn scrambled_bases_and_the_reference_lll() {
    for (n, seed) in [(8, 1), (12, 2), (20, 3), (30, 4)] {
        let (b, _) = scramble(&qary_reversed(n, 1009, seed), 4 * n, 3, seed).unwrap();
        let red = reduce_checked(&b, &params());
        let (refb, refu) = reference::lll(&b, 99, 100).unwrap();
        let v = verify(&b, &refb, Some(&refu), &VerifyOptions::default()).unwrap();
        assert!(v.lattice.is_verified() && v.lll.lll_reduced());
        // Both are 0.99-LLL-reduced bases of the same lattice, so their first vectors are within
        // the LLL bound of each other, far below this factor in practice.
        let norm = |m: &IntMatrix| {
            m.row(0)
                .iter()
                .map(|&x| (x as f64).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        let ratio = norm(&red.basis) / norm(&refb);
        assert!((0.25..4.0).contains(&ratio), "n = {n}: ratio {ratio}");
    }
}

#[test]
fn thread_counts_and_determinism() {
    let b = qary_reversed(130, s1_prime(130), 9);
    for threads in [1, 3] {
        let mut p = params();
        p.threads = threads;
        p.segment = 32;
        let first = reduce_checked(&b, &p);
        let again = reduce(&b, &p).unwrap();
        assert_eq!(first.basis, again.basis, "{threads} threads");
        assert_eq!(first.transform, again.transform, "{threads} threads");
    }
}

#[test]
fn iteration_callback_sees_a_decreasing_potential() {
    let b = qary_reversed(100, s1_prime(100), 4);
    let mut seen = Vec::new();
    let red = reduce_with(&b, &params(), |it| {
        let n = it.profile.len();
        let pot: f64 = it
            .profile
            .iter()
            .enumerate()
            .map(|(i, &p)| (n - i) as f64 * p)
            .sum();
        seen.push((it.index, pot));
    })
    .unwrap();
    assert_eq!(seen.len(), red.iterations);
    assert!(
        seen.iter()
            .enumerate()
            .all(|(i, &(index, _))| index == i + 1)
    );
    assert!(seen.windows(2).all(|w| w[1].1 <= w[0].1 + 1e-6), "{seen:?}");
}

#[test]
fn the_transformation_on_request() {
    for (n, depth) in [(40, 0), (100, 0), (100, 4)] {
        let b = qary_reversed(n, s1_prime(n), 6);
        let mut p = params();
        p.depth = depth;
        let with = reduce_checked(&b, &p);
        p.transform = false;
        let without = reduce(&b, &p).unwrap();
        assert_eq!(without.basis, with.basis, "n = {n}, depth {depth}");
        assert_eq!(
            (without.transform.nrows(), without.transform.ncols()),
            (0, 0)
        );
        // The verifier reconstructs the transformation of a q-ary basis.
        let v = verify(&b, &without.basis, None, &VerifyOptions::default()).unwrap();
        assert!(v.lattice.is_verified() && v.lll.lll_reduced());
    }
}

#[test]
fn qary_bases_with_their_q_vectors_last_are_reversed() {
    let mut given = params();
    given.order = InputOrder::AsGiven;
    for (n, depth) in [(40, 0), (64, 4), (100, 0)] {
        let b = qary(n, n / 2, s1_prime(n), 3).unwrap();
        let mut p = params();
        p.depth = depth;
        given.depth = depth;
        // The default reverses the latticegen layout, and U refers to the input as given.
        let auto = reduce_checked(&b, &p);
        assert!(auto.reversed, "n = {n}");
        let mut rev = b.clone();
        rev.reverse_rows();
        let mut p_rev = p.clone();
        p_rev.order = InputOrder::AsGiven;
        let on_rev = reduce_checked(&rev, &p_rev);
        assert_eq!(
            auto.basis, on_rev.basis,
            "n = {n}: same reduction as of the reversed basis"
        );
        // The given order, and a reversed q-ary basis, are kept.
        let kept = reduce_checked(&b, &given);
        assert!(!kept.reversed);
        assert!(!reduce_checked(&rev, &p).reversed);
    }
    // Other bases keep their order, even when their last row is a unit vector.
    let id = IntMatrix::identity(4);
    let red = reduce(&id, &params()).unwrap();
    assert!(!red.reversed);
    assert_eq!(red.basis, id);
}

/// Bases whose first vectors are multiples of distinct coordinate vectors, in scattered
/// coordinates and with signs and sizes that differ, followed by dense vectors: not q-ary, so the
/// transformation is tracked through the iterations.
#[test]
fn leading_multiples_of_coordinate_vectors() {
    let mut rng = latred::rng::Rng::new(41);
    for (n, h, entry) in [(12, 5, 7i64), (40, 15, 97), (70, 40, 1009), (90, 30, -5)] {
        let mut rows = vec![vec![0i64; n]; n];
        // Head vector i is c_i e_{(11 i + 3) mod n}, with 11 coprime to n so the columns differ.
        let cols: Vec<usize> = (0..n).map(|i| (11 * i + 3) % n).collect();
        assert!((0..h).all(|i| cols[..i].iter().all(|&c| c != cols[i])));
        for i in 0..h {
            let sign = if i % 3 == 1 { -1 } else { 1 };
            rows[i][cols[i]] = sign * (entry.abs() + (i as i64 % 4));
        }
        for row in rows.iter_mut().skip(h) {
            for x in row.iter_mut() {
                *x = rng.range_i64(-50, 50);
            }
        }
        let b = IntMatrix::from_rows(&rows).unwrap();
        assert!(latred::verify::detect_qary(&b).is_none());
        for depth in [0, 4] {
            let mut p = params();
            p.depth = depth;
            reduce_checked(&b, &p);
        }
    }
}

/// With the segment size left to `reduce`, a basis on which the larger segments run out of
/// precision is reduced again with 64: a q-ary basis of dimension 512 with a 30-bit modulus, kept
/// in latticegen's order, where segments of 96 failed on the laptop and the server.
#[test]
#[cfg_attr(debug_assertions, ignore = "dimension 512: runs with --release")]
fn automatic_segments_fall_back_to_64() {
    let b = qary(512, 256, 968_665_207, 0).unwrap();
    let mut p = params();
    p.order = InputOrder::AsGiven;
    p.transform = false;
    // The fallback to lifting would hide the failure of the larger segments.
    p.lift = latred::lll::Lift::Never;
    p.segment = 96;
    // A 64-bit reduction that runs out of precision is repeated with 128-bit integers.
    let large_fails = match reduce(&b, &p) {
        Err(Error::Precision(_)) => true,
        Ok(red) => red.wide,
        Err(e) => panic!("{e}"),
    };
    p.segment = 0;
    let red = reduce(&b, &p).unwrap();
    assert_eq!(red.segment, if large_fails { 64 } else { 96 });
    let v = verify(&b, &red.basis, None, &VerifyOptions::default()).unwrap();
    assert!(v.lattice.is_verified() && v.lll.lll_reduced());
}

#[test]
fn trivial_and_invalid_inputs() {
    // One vector, and an already reduced basis.
    let one = IntMatrix::from_rows(&[[3, 4]]).unwrap();
    let red = reduce(&one, &params()).unwrap();
    assert_eq!((red.basis, red.transform), (one, IntMatrix::identity(1)));
    let id = IntMatrix::identity(5);
    let red = reduce(&id, &params()).unwrap();
    assert_eq!(red.basis, id);
    // Dependent rows, a zero vector and more vectors than coordinates.
    let dep = IntMatrix::from_rows(&[[1, 2, 3], [2, 4, 6], [0, 1, 1]]).unwrap();
    assert_eq!(reduce(&dep, &params()).unwrap_err(), Error::NotFullRank);
    // Independent (determinant 1), but equal rows in double precision: lifting reduces it to a
    // basis of Z^2.
    let big = 1i64 << 62;
    let close = IntMatrix::from_rows(&[[big, 1], [big - 1, 1]]).unwrap();
    let red = reduce(&close, &params()).unwrap();
    assert!(red.lifts > 0);
    assert_eq!(red.transform.mul(&close).unwrap(), red.basis);
    assert_eq!(red.basis.max_abs(), 1);
    let mut p = params();
    p.lift = latred::lll::Lift::Never;
    assert!(matches!(reduce(&close, &p), Err(Error::Precision(_))));
    let zero = IntMatrix::from_rows(&[[0, 0]]).unwrap();
    assert_eq!(reduce(&zero, &params()).unwrap_err(), Error::NotFullRank);
    let wide = IntMatrix::from_rows(&[[1, 0], [0, 1], [1, 1]]).unwrap();
    assert_eq!(reduce(&wide, &params()).unwrap_err(), Error::NotFullRank);
    // Parameters out of range.
    for (delta, segment) in [(0.25, 64), (1.0, 64), (f64::NAN, 64), (0.99, 1)] {
        let mut p = params();
        p.delta = delta;
        p.segment = segment;
        assert!(matches!(reduce(&id, &p), Err(Error::Shape(_))));
    }
}

#[test]
fn huge_entries_fail_cleanly_or_verify() {
    // Entries near 2^62: double precision cannot represent the R-factor exactly, and the
    // transformations may overflow. Either the result verifies or an error is returned.
    let big = 1i64 << 62;
    let cases = [
        IntMatrix::from_rows(&[[big, 1], [big - 1, 1]]).unwrap(),
        IntMatrix::from_rows(&[[big, 0, 0], [big - 3, 1, 0], [big - 5, 0, 1]]).unwrap(),
        IntMatrix::from_rows(&[[1, big], [0, 1]]).unwrap(),
    ];
    for b in &cases {
        match reduce(b, &params()) {
            Ok(red) => {
                assert_eq!(red.transform.mul(b).unwrap(), red.basis);
                let v = verify(
                    b,
                    &red.basis,
                    Some(&red.transform),
                    &VerifyOptions::default(),
                )
                .unwrap();
                assert!(v.lattice.is_verified(), "{b:?}: {:?}", v.lattice);
                assert!(v.lll.lll_reduced(), "{b:?}: {:?}", v.lll);
            }
            Err(Error::Overflow(_) | Error::Precision(_)) => {}
            Err(e) => panic!("{b:?}: unexpected error {e}"),
        }
    }
}
