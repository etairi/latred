# Changelog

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
