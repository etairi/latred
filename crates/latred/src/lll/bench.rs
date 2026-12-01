//! Microbenchmarks of the global kernels, as ignored tests that print their timings:
//!
//! ```text
//! cargo test -p latred --release --lib -- --ignored --nocapture --test-threads=1 bench_
//! ```
//!
//! `LATRED_BENCH_N` sets the orders (comma-separated, default 128,256,512,1024) and
//! `LATRED_BENCH_THREADS` the thread count of the parallel variants (default 8).

use std::time::{Duration, Instant};

use faer::{Accum, Mat, Par};

use crate::rng::Rng;

fn orders() -> Vec<usize> {
    std::env::var("LATRED_BENCH_N")
        .unwrap_or_else(|_| "128,256,512,1024".into())
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect()
}

fn threads() -> usize {
    std::env::var("LATRED_BENCH_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8)
}

/// The best of `reps` runs of `f`, after one warm-up run.
fn best<T>(reps: usize, mut f: impl FnMut() -> T) -> Duration {
    std::hint::black_box(f());
    (0..reps)
        .map(|_| {
            let t = Instant::now();
            std::hint::black_box(f());
            t.elapsed()
        })
        .min()
        .unwrap()
}

fn ms(d: Duration) -> String {
    format!("{:9.3}", d.as_secs_f64() * 1e3)
}

fn reps(n: usize) -> usize {
    if n <= 256 {
        10
    } else if n <= 512 {
        5
    } else {
        3
    }
}

/// A random basis with entries below 2^bits, row-major n × n.
fn basis(n: usize, bits: u32, seed: u64) -> Vec<i64> {
    let mut rng = Rng::new(seed);
    (0..n * n)
        .map(|_| rng.range_i64(-(1 << bits), 1 << bits))
        .collect()
}

/// An R-factor shaped like that of an LLL-reduced basis: a geometric profile from 2^30 down,
/// off-diagonal entries R_ij = mu R_ii with |mu| <= 1/2.
fn reduced_r(n: usize, seed: u64) -> Mat<f64> {
    let mut rng = Rng::new(seed);
    let diag: Vec<f64> = (0..n)
        .map(|i| 2f64.powf(30.0 - 30.0 * i as f64 / n as f64))
        .collect();
    Mat::from_fn(n, n, |i, j| {
        if i > j {
            0.0
        } else if i == j {
            diag[i]
        } else {
            diag[i] * (rng.range_i64(-1000, 1000) as f64 / 2000.0)
        }
    })
}

#[test]
#[ignore = "microbenchmark"]
fn bench_dense() {
    let t = threads();
    println!("\nDense kernels, best of several runs, milliseconds (Par::Seq and Par::rayon({t}))");
    println!(
        "    n |  faer QR  | faer QR par |  own QR  | own QR par |  gemm seq | gemm par | trsm seq"
    );
    for n in orders() {
        let b = basis(n, 30, 1);
        let r = reps(n);
        let mut qr = super::qr::Qr::new(n, n, Par::Seq);
        let mut rr = Mat::zeros(n, n);
        let faer_qr = best(r, || qr.r_factor(&b, &mut rr).unwrap());
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build()
            .unwrap();
        let faer_qr_par = pool.install(|| {
            let mut qr = super::qr::Qr::new(n, n, Par::rayon(t));
            best(r, || qr.r_factor(&b, &mut rr).unwrap())
        });
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let own_qr = one.install(|| best(r, || qr.r_factor_own(&b, &mut rr).unwrap()));
        let own_qr_par = pool.install(|| best(r, || qr.r_factor_own(&b, &mut rr).unwrap()));
        let a = Mat::from_fn(n, n, |i, j| ((i * 7 + j * 3) % 13) as f64 - 6.0);
        let c = Mat::from_fn(n, n, |i, j| ((i * 5 + j * 11) % 17) as f64 - 8.0);
        let mut d = Mat::<f64>::zeros(n, n);
        let gemm = best(r, || {
            faer::linalg::matmul::matmul(
                d.as_mut(),
                Accum::Replace,
                a.as_ref(),
                c.as_ref(),
                1.0,
                Par::Seq,
            )
        });
        let gemm_par = pool.install(|| {
            best(r, || {
                faer::linalg::matmul::matmul(
                    d.as_mut(),
                    Accum::Replace,
                    a.as_ref(),
                    c.as_ref(),
                    1.0,
                    Par::rayon(t),
                )
            })
        });
        let u = reduced_r(n, 2);
        let trsm = best(r, || {
            let mut x = c.clone();
            faer::linalg::triangular_solve::solve_upper_triangular_in_place(
                u.as_ref(),
                x.as_mut(),
                Par::Seq,
            );
            x
        });
        println!(
            "{n:5} | {} | {}  | {} | {}  | {} | {} | {}",
            ms(faer_qr),
            ms(faer_qr_par),
            ms(own_qr),
            ms(own_qr_par),
            ms(gemm),
            ms(gemm_par),
            ms(trsm)
        );
    }
}

#[test]
#[ignore = "microbenchmark"]
fn bench_global_steps() {
    let t = threads();
    println!("\nGlobal steps, best of several runs, milliseconds, {t} threads where parallel");
    println!("    n |  seysen  | seysen par | size red | intmul T*B (T 2^17, B 2^38)");
    for n in orders() {
        let r = reps(n);
        let ranges = super::global::reduction_ranges(n);
        let r0 = reduced_r(n, 3);
        let mut w = vec![0i64; n * n];
        for i in 0..n {
            w[i * n + i] = 1;
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build()
            .unwrap();
        let seysen = pool.install(|| {
            best(r, || {
                let mut rr = r0.clone();
                super::global::seysen(
                    rr.as_mut(),
                    &mut w,
                    n,
                    &ranges,
                    Par::Seq,
                    super::global::EXACT,
                )
                .unwrap();
            })
        });
        let seysen_par = pool.install(|| {
            best(r, || {
                let mut rr = r0.clone();
                super::global::seysen(
                    rr.as_mut(),
                    &mut w,
                    n,
                    &ranges,
                    Par::rayon(t),
                    super::global::EXACT,
                )
                .unwrap();
            })
        });
        let size = pool.install(|| {
            best(r, || {
                let mut rr = r0.clone();
                super::global::size_reduce(
                    rr.as_mut(),
                    &mut w,
                    n,
                    &ranges,
                    Par::Seq,
                    super::global::EXACT,
                )
                .unwrap();
            })
        });
        // A lower unitriangular T, row-major, as the global step applies it.
        let mut rng = Rng::new(4);
        let tmat: Vec<i64> = (0..n * n)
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
        let bm = basis(n, 38, 5);
        let mut out = vec![0i64; n * n];
        let intmul = pool.install(|| {
            best(r, || {
                crate::intmul::mul_shaped(
                    &tmat,
                    &bm,
                    n,
                    n,
                    n,
                    &mut out,
                    crate::intmul::Shape::Lower,
                )
                .unwrap()
            })
        });
        println!(
            "{n:5} | {} | {}  | {} | {}",
            ms(seysen),
            ms(seysen_par),
            ms(size),
            ms(intmul)
        );
    }
}

#[test]
#[ignore = "microbenchmark"]
fn bench_seysen_threads() {
    for n in orders() {
        let ranges = super::global::reduction_ranges(n);
        let r0 = reduced_r(n, 3);
        let mut line = format!("{n:5}");
        for t in [1, 2, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(t)
                .build()
                .unwrap();
            let mut w = vec![0i64; n * n];
            for i in 0..n {
                w[i * n + i] = 1;
            }
            let d = pool.install(|| {
                best(reps(n), || {
                    let mut rr = r0.clone();
                    super::global::seysen(
                        rr.as_mut(),
                        &mut w,
                        n,
                        &ranges,
                        Par::Seq,
                        super::global::EXACT,
                    )
                    .unwrap();
                })
            });
            line += &format!(" | {t} threads {}", ms(d));
        }
        println!("{line}");
    }
}

#[test]
#[ignore = "microbenchmark"]
fn bench_qr_blocks() {
    let t = threads();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(t)
        .build()
        .unwrap();
    for n in orders() {
        let b = basis(n, 30, 1);
        let mut qr = super::qr::Qr::new(n, n, Par::Seq);
        let mut rr = Mat::zeros(n, n);
        let mut line = format!("{n:5}");
        for block in [16, 32, 64] {
            let d = pool.install(|| {
                best(reps(n), || {
                    qr.r_factor_own_block(&b, &mut rr, block).unwrap()
                })
            });
            line += &format!(" | block {block:2} {}", ms(d));
        }
        println!("{line}");
    }
}

/// The kernels on the inputs of real reductions, against the kernels of latred 0.1.1.
/// `LATRED_BENCH_INSTANCES` lists bases in fplll's format (comma-separated) and
/// `LATRED_BENCH_DEPTH` the depth (default 0, LLL). The inputs are captured with the thread
/// count of `LATRED_BENCH_THREADS`, and the kernels then run one after another on one thread.
/// The critical path is the sum over the local steps of their slowest call, a lower bound on the
/// wall time of the local steps on any number of threads.
#[test]
#[ignore = "microbenchmark"]
fn bench_kernels() {
    use super::local::reference::Reference;
    use super::local::{CAPTURE, Counters, Segment};
    let paths = std::env::var("LATRED_BENCH_INSTANCES").expect("set LATRED_BENCH_INSTANCES");
    let depth: usize = std::env::var("LATRED_BENCH_DEPTH")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let t = threads();
    println!("\nKernels on the inputs of real reductions, depth {depth}, milliseconds");
    println!(
        "instance | calls | steps | tests | candidates | nonzero | R entries | swaps | rotated | \
         widened | 0.1.1 | now | speedup | critical path 0.1.1 | now"
    );
    for path in paths.split(',') {
        let b = crate::io::read_matrix_file(path.trim()).unwrap();
        *CAPTURE.lock().unwrap() = Some(Vec::new());
        let p = super::Params {
            depth,
            threads: t,
            ..Default::default()
        };
        super::reduce(&b, &p).unwrap();
        let corpus = CAPTURE.lock().unwrap().take().unwrap();
        let run = |seg: &mut Segment, w: usize, r: &[f64]| {
            seg.reset(w);
            seg.r.copy_from_slice(r);
            if depth == 0 {
                seg.lll(0.99)
            } else {
                seg.deep_lll(0.99, depth, Default::default())
            }
            .unwrap();
        };
        let run_ref = |seg: &mut Reference, w: usize, r: &[f64]| {
            seg.reset(w);
            seg.r.copy_from_slice(r);
            if depth == 0 {
                seg.lll(0.99)
            } else {
                seg.deep_lll(0.99, depth, Default::default())
            }
            .unwrap();
        };
        let (mut seg, mut reference) = (Segment::default(), Reference::default());
        let mut total = Counters::default();
        let mut per_call = Vec::with_capacity(corpus.len());
        for (_, w, r) in &corpus {
            let d_ref = best(2, || run_ref(&mut reference, *w, r));
            let d = best(2, || run(&mut seg, *w, r));
            total += seg.counters;
            assert_eq!(seg.v, reference.v);
            assert!(
                seg.r
                    .iter()
                    .zip(&reference.r)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            per_call.push((d_ref, d));
        }
        let all_ref = best(3, || {
            for (_, w, r) in &corpus {
                run_ref(&mut reference, *w, r);
            }
        });
        let all = best(3, || {
            for (_, w, r) in &corpus {
                run(&mut seg, *w, r);
            }
        });
        let mut steps = std::collections::BTreeMap::<u64, (Duration, Duration)>::new();
        for ((step, _, _), (d_ref, d)) in corpus.iter().zip(&per_call) {
            let e = steps.entry(*step).or_default();
            e.0 = e.0.max(*d_ref);
            e.1 = e.1.max(*d);
        }
        let critical_ref: Duration = steps.values().map(|e| e.0).sum();
        let critical: Duration = steps.values().map(|e| e.1).sum();
        let name = std::path::Path::new(path.trim())
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        println!(
            "{name} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {:.2}x | {} | {}",
            corpus.len(),
            total.steps,
            total.tests,
            total.candidates,
            total.nonzero,
            total.r_entries,
            total.swaps,
            total.rotated,
            total.widened,
            ms(all_ref),
            ms(all),
            all_ref.as_secs_f64() / all.as_secs_f64(),
            ms(critical_ref),
            ms(critical)
        );
    }
}
