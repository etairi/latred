# Changelog

## 0.3.3 (2026-12-05)

latred now solves for the transformation of a reduction after the lifting where it would not fit
in the reduction's integers, and requesting the transformation of a 256-bit reduction is faster.

- **Exact transformations beyond the reduction's integers.** When the lifting of `reduce_big`
  ends in a reduction whose transformation would not fit in its 128-bit or 256-bit integers, even
  though the basis does, the reduction now runs without the transformation and solves for it
  afterwards, exactly and modulo primes. A chain `b_i = B e_(i-1) + e_i` with `B = 2^70 + 3`, whose
  inverse has entries `B^(n-1)`, is now reduced with its transformation from dimension 5 on as
  well, which 0.3.2 could do only without one. Requesting the transformation of a 256-bit
  reduction is also faster, since the reduction no longer carries it through the iterations: on
  the NTRU-like bases of S4 with 128-bit moduli at dimension 256, 55 s with 4 threads instead of
  58 s. On the bases of S4 the outputs, the transformations included, are those of 0.3.2, byte for
  byte.

## 0.3.2 (2026-12-04)

latred now reduces q-ary bases of dimension 1024 with 63- and 64-bit moduli, with a last attempt
that has the fixed-point fallbacks of the 256-bit reductions, and its 256-bit reductions are
faster.

- **A last attempt with the fixed-point fallbacks.** Where every other attempt, lifting included,
  fails, a careful 128-bit reduction runs once more with the fallbacks of the 256-bit reductions
  (R-factors in fixed point, exact size reductions, segments that stop at large coefficients, a
  final check in fixed point), and continues in 256-bit integers where its entries outgrow 128
  bits. q-ary bases of dimension 1024 with 63- and 64-bit moduli are reduced this way (1145 s
  and 1080 s with 8 threads, FLINT certified), on which 0.3.1 failed at the final check.
- **Faster 256-bit reductions.** The fixed-point Householder decompositions use limb kernels of
  fixed width, with the same results, and the reduction no longer decomposes a basis it has just
  decomposed: after a global step whose transformation fails, and after an exact size reduction.
  On the NTRU-like bases of S4 with 128-bit moduli, with 4 threads: 5.3 s at dimension 128
  (0.3.1: 9.1 s) and 58 s at dimension 256 (0.3.1: 110 s). A second decomposition may start at
  another precision, so the outputs can differ from those of 0.3.1: one of these six did, and
  FLINT certified all six. Bases of dimension 512 are still not reduced.
- On all 170 bases of S1 and S2, the 990 of S3, the 96 of S3X that 0.3.0 reduced and the 99 of S4
  other than the NTRU-like ones with 128-bit moduli, the outputs are those of 0.3.0, byte for
  byte.

## 0.3.1 (2026-12-03)

latred now reduces NTRU-like bases with 128-bit moduli and q-ary bases with moduli beyond 120
bits, with reductions in 256-bit integers where the lifting fails.

- **NTRU-like bases with 128-bit moduli.** Where the lifting of `reduce_big` fails, a second pass
  runs with columns of 60 bits, each measured by its second longest entry, and its reduction of
  the full entries continues in 256-bit integers where 128-bit ones fail, with R-factors in fixed
  point at the precision the basis needs, from a Householder decomposition on big integers, exact
  size reductions where Seysen's step on an R-factor in doubles fails, segments that stop at a
  size-reduction coefficient beyond 2⁵³ as at the cap on their transformations, and a final check
  in fixed point (see docs/reduction.md, "256-bit reductions"). 0.3.0 failed on these bases at its
  first rank check. 0.3.1 reduces them up to dimension 256, slowly: at dimension 512 it did not
  finish within 6 hours. Bases that 0.3.0 reduces take none of these steps: on all 170 bases of S1 and
  S2 and on S4 without these bases, the outputs are those of 0.3.0, byte for byte.
- **q-ary bases with moduli beyond 120 bits**, which have no 128-bit q-ary reduction, take the
  lifting's second pass and its 256-bit reductions. 0.3.0 failed on them with `Overflow` or
  `Precision` errors. 0.3.1 reduced those with 127-bit moduli up to dimension 512, the largest
  tried (in 248 s with 4 threads), and those with 200- and 250-bit moduli at dimensions 128 and
  64, and FLINT certified the outputs.
- **q-ary bases with any modulus.** `generate::qary_big` returns the q-ary bases of
  `generate::qary` as `BigMatrix` for moduli of any size, with the same entries below 2⁶³, and
  `latred gen qary` takes such moduli. It read the modulus as a 64-bit signed integer before.

## 0.3.0 (2026-12-02)

latred now reduces bases beyond the range of 64-bit integers and double precision, by repeating
a reduction with more where it fails: q-ary bases with moduli of up to 64 bits at every dimension
up to 512, where 0.2.1 reached 35 to 42 bits, up to 60 bits at dimension 1024 and 54 bits at
dimension 2048, the largest tried, NTRU-like bases with 62-bit moduli up to dimension 512, and
bases with entries of any size by lifting. The 64-bit reduction in double precision runs first,
as in 0.2.2: on all 170 bases of S1 and S2 it returned the same bases as 0.2.2, byte for byte, and
took as long, within 2.3% in medians of 10 runs with 8 threads at dimensions 256 to 1024.

Code written for 0.2.x compiles unchanged unless it builds a `verify::LllReport` or matches all
its fields, since `LllReport` gains two fields and becomes non-exhaustive. Otherwise the API only
gains items, `Reduction` gains a matrix type parameter that defaults to `IntMatrix`, and the
other structures that gain fields were non-exhaustive already.

- **128-bit integers.** A reduction whose 64-bit integers overflow, or which runs out of precision
  with the segments of [DPS25], is repeated with 128-bit integers (`Reduction::wide`), whose
  global steps take rounding coefficients up to 2⁶² and whose segments cap the entries of their
  transformations at 2³⁰. Double-double R-factors follow iterations without progress and global
  steps whose coefficients leave their range, and a careful attempt computes them wherever double
  precision may be inaccurate. A global step whose coefficients leave the range of a 64-bit
  transformation even then is Seysen's reduction with a 128-bit transformation, with coefficients
  up to 2¹⁰⁰, applied exactly. NTRU-like bases of dimension 512 with 62-bit moduli need it.
- **Larger moduli.** The rank check after the first QR decomposition runs on the coordinates
  after leading multiples of coordinate vectors, which lets q-ary bases with larger moduli
  through.
- **Entries of any size.** `BigMatrix` (with `num_bigint::BigInt` entries, re-exported as
  `latred::BigInt`), `io::parse_basis`, `read_basis` and `read_basis_file` (`io::Basis`),
  `io::format_big_matrix` and `write_big_matrix`, and `lll::reduce_big` and `reduce_big_with`.
  q-ary bases with moduli of up to 120 bits are reduced in 128-bit integers, other bases by
  lifting: with their columns scaled to their most significant bits first [SMSV14], each step's
  transformation applied exactly, until the basis itself fits the reduction.
  `Reduction::lifts` and `Timings::lift` report the lifting steps.
- **Lifting after failures.** `Params::lift` (`Lift::Auto` by default, `Always`, `Never`) and
  `Params::lift_bits`: `reduce` repeats a reduction that fails for lack of precision or of
  128-bit integers by lifting, and returns its first error if that fails too.
- **Command-line tool.** `latred lll` reads entries of any size and writes them when the output
  needs them, with `--lift` and `--lift-bits`, and `-v` reports `wide`, `lifts` and `t_lift`.
  `latred stats` and `latred verify` accept entries of any size: `verify::verify_big` checks a
  given transformation by exact Freivalds tests and its determinant modulo random primes, and the
  LLL conditions exactly or in double-double (`verify::lll_report_big`, `lll_report_exact_big`,
  `transform_matches_big`, `unimodular_sign_big`, `stats::profile_big`, `quality_big`).
- **Certainty of the LLL check.** The double-double check of the LLL conditions repeats its QR
  decomposition with the coordinates reversed and reports the largest difference relative to the
  diagonal (`LllReport::error`), and whether the conditions are decided despite it
  (`LllReport::certain`). The check had reported q-ary bases of dimension 1024 with 52- to 60-bit
  moduli as not reduced, which FLINT certified. `latred verify` reports `error` and `certain`, and
  `--require weak` and `--require lll` need a certain answer.
- **Benchmarks.** The harness has the sets S3 and S3X (q-ary, lg q = 10 to 64, dimensions 16 to
  2048) and S4 (knapsack, uniform and NTRU-like bases with entries of up to 512 bits, and bases
  scrambled by random unimodular matrices), `--bits`, `--families`, and `LATRED_BIN` for the
  binary to run, and checks lattices beyond q-ary ones with FLINT when `tools/crosscheck` is
  built, and records in `lll_certain` whether the verifier could decide the LLL conditions. The
  cross-check's outputs mode records the modulus of each case.

## 0.2.2 (2026-12-01)

Results are unchanged on the benchmark sets: on all 170 bases of S1 and S2, 0.2.2 returned the
same bases as 0.2.1, byte for byte, and `latred verify` found every one δ-LLL-reduced. The changes
are to the final check, which decides whether a basis is returned.

- **Faster final check.** Its double-double QR decomposition applies the reflectors a panel at a
  time, keeps four partial sums in its dot products, and on x86-64 uses the fused multiply-add
  instruction where the processor has it (without the target feature, `f64::mul_add` is a library
  call there). On a block of 832 vectors, as in the final check of an S2 basis of dimension 1024, it
  took 0.17 s instead of 0.58 s with 8 threads on an AMD EPYC server. On the S2 bases of dimension
  512 and 1024, the median times of 10 alternating runs with 8 threads were 2.01 s and 4.26 s for
  0.2.2, against 2.06 s and 4.80 s for 0.2.1 and 1.90 s and 4.11 s for 0.2.0.
- **Fix.** The estimate of the R-factor's rounding errors, which decides whether the final check
  runs in double or double-double precision, took each column's own term,
  16 n ε ‖bᵢ‖ / Rᵢᵢ, but missed that Rᵢⱼ moves with the length of the later vector bⱼ. A
  development version returned NTRU-like bases of dimension 128 and 256 with 62-bit moduli that
  are not size-reduced, with |μᵢⱼ| up to 16.8. The estimate now takes the smallest Rᵢᵢ up to j,
  and the final check allows for the remaining error: it adds it to the |μᵢⱼ| it compares with η,
  and checks a Lovász ratio within that error of δ again in double-double, where a ratio that
  close is decided as computed. 0.2.1's 64-bit reduction did not reach such bases: on 309
  NTRU-like, knapsack and uniform bases tried, it returned only δ-LLL-reduced ones.
- **Fix.** With `--global size` (`GlobalStep::SizeReduction`), the final check decided on a
  size-reduced basis, whose R-factor is badly conditioned, so that its estimate of the rounding
  errors could be far too small (see the limitations in docs/reduction.md). A Seysen step now comes
  first, so that the final check always decides on a Seysen-reduced basis.
- **Corrections to 0.2.1's entry.** Its guard does compute a double-double R-factor on the S2
  bases of dimension 512 and 1024: with the same bases as 0.2.0, 0.2.1 took 8% to 15% longer at
  dimension 512 and 13% to 17% at 1024 in two comparisons. And its bound on the rounding errors is
  an estimate, not a bound: on the Seysen-reduced bases on which the final check decides it held
  with a wide margin, but on size-reduced ones it can be far too small.

## 0.2.1 (2026-11-30)

- **Fix.** The final check decided whether the basis is δ-LLL-reduced on an R-factor computed in
  double precision without bounding the rounding errors of that decomposition. For bases whose
  vectors are far longer than their Gram–Schmidt norms, it could let a basis pass that is not
  δ-LLL-reduced. It now bounds those errors and computes the R-factor in double-double precision
  when they may exceed 2⁻²⁰ of a diagonal entry. Results are unchanged where they stay below, as
  on all the benchmark sets of [docs/performance.md](docs/performance.md). The wrong output
  appeared in a development version that reduces q-ary bases with larger moduli. In 0.2.0 the
  rank check at the start rejects such bases, and on 357 q-ary bases near its limits 0.2.0
  returned no wrong output.

## 0.2.0 (2026-11-30)

Reductions now return different bases than 0.1.x for many inputs: still δ-LLL-reduced bases of the
same lattice, verified as before, but not the same ones. Code written for 0.1.x compiles
unchanged: the API only gains items, and the structures that gain fields are non-exhaustive.
Setting `Params::order` to `InputOrder::AsGiven` and `Params::segment` to 64 keeps the input order
and the segment size of 0.1.x, while the other changes below still apply.

- `lll::reduce` reverses q-ary bases whose q-vectors come last, the layout of fplll's
  `latticegen` and of `generate::qary`, as `latred lll` and BLASter do: in that order double
  precision runs out sooner. `Params::order` (`InputOrder::Auto` by default, or
  `InputOrder::AsGiven`) controls it, `Reduction::reversed` reports it, and the transformation
  refers to the input as given. `latred lll` now reverses exactly these bases, where it used to
  reverse every basis whose last row has a single nonzero entry.
- Faster and more accurate iterations: after the local step, the R-factor is updated through the
  segments' transformations instead of computed with a second QR decomposition, which in double
  precision lost much of the accuracy of the small Gram–Schmidt norms.
- Faster reduction of bases that start with multiples of coordinate vectors, such as q-ary bases
  with their q-vectors first: those vectors stay out of the QR decompositions and the global
  steps while they are unchanged.
- The transformation of a square q-ary basis is computed once from the reduced basis.
- The segment size is chosen from the dimension by default: `Params::segment` is now 0, which
  takes 64 below 512 vectors, 96 below 2048 and 128 from there on, and repeats a reduction with 64
  when the larger segments run out of precision. `Reduction::segment` reports the size used, and
  `latred lll --segment` defaults to 0. Setting `segment` to a size keeps it fixed.
- The final size reduction runs column by column, and its check of the |μᵢⱼ| includes its
  rounding error. The recursive size reduction used before can compute an R-factor that drifts
  from the transformation it applies, so that a basis that is not size-reduced passes the check.
  This was seen during development, not in outputs of 0.1.x.
- The global update skips the zero part of the transformation of the basis vectors that the local
  steps have not reached yet.
- The example `reference_lll` reduces basis files with the exact reference LLL of
  `latred::reference`.
- **Cross-checks with other libraries.** `tools/crosscheck` certifies the LLL conditions of
  latred's outputs with FLINT, proves exactly that they generate the input's lattice, runs fplll's
  proved LLL on them, which must return them unchanged, and compares the reference LLL with NTL's
  exact LLL, as described in [docs/verification.md](docs/verification.md#checking-with-other-libraries).
  The CI runs it on every push.
- **Documentation.** [docs/performance.md](docs/performance.md) gives the timings of latred,
  BLASter, flatter and fplll on the q-ary instance sets of [DPS25] and on an extension of S2 to
  n = 2048.

## 0.1.2 (2026-11-29)

- Faster local reductions. The segment kernels keep the transformation in double precision while
  its entries allow exact updates, update it once per size-reduced column, skip most divisions,
  and use AVX2 on x86-64 processors that have it. They give the same results as before.
- `docs/reduction.md` explains when segments larger than 64 help and when they exceed double
  precision, and that q-ary bases in the layout of fplll's `latticegen`, also those of
  `generate::qary`, should be reversed before `lll::reduce`: in the given order double precision
  runs out sooner, and at dimension 1024 with a 30-bit modulus every basis tried failed.

## 0.1.1 (2026-11-28)

- Faster global steps of the reduction. Exact integer matrix products now run as double-precision
  products of digit matrices. Seysen's reduction runs in parallel and skips the blocks where
  nothing changed. Large bases use a parallel QR decomposition. The global update multiplies only
  the basis vectors that changed.
- The transformation is computed only on request: `Params::transform` in the library (on by
  default), `--transform` on the command line. Without it, `Reduction::transform` is the empty
  matrix.

## 0.1.0 (2026-11-28)

The first release, of the library `latred` and of the command-line tool `latred-cli`.

- LLL and deep-LLL reduction with the segmented algorithm of BLASter [DPS25] on multiple threads
  (`lll::reduce`, `latred lll`). It returns a δ-LLL-reduced basis and its unimodular
  transformation, or an error. Every update of the basis and of the transformation is exact and
  checked for overflow. A final size reduction makes the output δ-LLL-reduced and not only
  weakly reduced. Options: δ, the segment size, the depth of deep insertions, the thread counts,
  the global step (Seysen's reduction or size reduction), a log per iteration and the profile of
  the output. See `docs/reduction.md`.
- An independent verifier of reduction results (`verify`, `latred verify`): Freivalds' test and a
  determinant test modulo random primes for the transformation, its reconstruction for q-ary
  inputs, and the LLL conditions, exactly up to rank 64 by default and in double-double arithmetic
  above. See `docs/verification.md`.
- Quality measures with BLASter's formulas (`stats`, `latred stats`), an exact reference LLL
  (`reference`), test bases (`generate`, `latred gen`), and bases in fplll's text format (`io`).
- A benchmark harness for latred, fplll, flatter and BLASter (`tools/`). See
  `docs/benchmarking.md`.

[DPS25] L. Ducas, L. N. Pulles, M. Stevens. Towards a Modern LLL Implementation. ASIACRYPT 2025.
https://eprint.iacr.org/2025/774

[SMSV14] Saruchi, I. Morel, D. Stehlé, G. Villard. LLL Reducing with the Most Significant Bits.
ISSAC 2014, pages 367–374. https://doi.org/10.1145/2608628.2608645
