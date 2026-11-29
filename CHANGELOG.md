# Changelog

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
