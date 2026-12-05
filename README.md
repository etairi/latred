# latred

*Fast LLL lattice basis reduction in Rust, for multicore machines.*

[![crates.io](https://img.shields.io/crates/v/latred.svg)](https://crates.io/crates/latred)
[![docs.rs](https://img.shields.io/docsrs/latred)](https://docs.rs/latred)
[![CI](https://github.com/etairi/latred/actions/workflows/ci.yml/badge.svg)](https://github.com/etairi/latred/actions/workflows/ci.yml)
[![license](https://img.shields.io/crates/l/latred.svg)](https://github.com/etairi/latred/blob/main/LICENSE)

latred is a Rust library and command-line tool for lattice basis reduction, aiming at a fast
implementation of the LLL algorithm [LLL82]. It returns a δ-LLL-reduced basis together with the
unimodular transformation that produced it, or an error when it cannot. Every integer operation is
exact and checked for overflow. latred also includes an independent verifier of reduction results,
and its reductions are cross-checked with FLINT and fplll in CI.

latred starts from BLASter [DPS25], a proof of concept by Ducas, Pulles and Stevens, which combines
segmented LLL in the style of Neumaier and Stehlé [NS16], parallel reduction of disjoint segments,
Seysen's reduction [Sey93] as proposed by Kirchner, Espitau and Fouque [KEF21], and dense linear
algebra for the global steps.

## Installation

The library is on crates.io: `cargo add latred`. The command-line tool is the crate `latred-cli`:
`cargo install latred-cli` installs the `latred` command. Both need Rust 1.88 or later, and are
tested on Linux, macOS and Windows. To build from a clone instead, `cargo build --release` writes
`target/release/latred`.

## Quick start

Generate a q-ary basis, reduce it, check the result and print its quality measures:

```sh
latred gen qary 256 128 829561 --seed 1 > in.lat
latred lll in.lat -o out.lat --transform u.lat
latred verify --input in.lat --output out.lat --transform u.lat --require lll
latred stats out.lat
```

From Rust:

```rust
use latred::lll::{Params, reduce};

let b = latred::io::read_matrix_file("in.lat")?;
let red = reduce(&b, &Params::default())?;
// red.basis is δ-LLL-reduced, and red.basis = red.transform · b.
assert_eq!(red.transform.mul(&b)?, red.basis);
```

## What latred reduces

Beyond the lattices that double precision alone can handle, latred reduces:

- **q-ary bases with moduli up to 64 bits** at every dimension up to 512. For comparison, BLASter's
  region, where machine precision suffices, ends between 54 bits at dimension 16 and 32 bits at
  dimension 512.
- **At dimension 1024**, q-ary bases with moduli up to 60 bits and with 63- and 64-bit moduli, and
  **at dimension 2048**, up to 54 bits, the largest tried.
- **q-ary bases with moduli beyond 120 bits**, such as 127-bit moduli, up to dimension 512.
- **NTRU-like bases** with 62-bit moduli up to dimension 512, and with 128-bit moduli up to
  dimension 256.
- **Bases with entries of any size**, such as knapsack bases with 512-bit entries, by lifting with
  the most significant bits first [SMSV14].

The [CHANGELOG](https://github.com/etairi/latred/blob/main/CHANGELOG.md) records which version
introduced each capability.

## Speed

Mean time per basis to LLL-reduce the q-ary bases of [DPS25] (set S2, extended to dimension 2048
as S2X), with latred 0.2.0, 8 threads. In parentheses, how many times longer the tool took than
latred. fplll runs on one thread, as it is single-threaded.

| Dimension | latred | BLASter | flatter | fplll |
|---:|---:|---:|---:|---:|
| 128 | 0.053 s | 0.635 s (11.9×) | 1.76 s (33.1×) | 0.810 s (15.2×) |
| 256 | 0.466 s | 1.46 s (3.1×) | 23.9 s (51.2×) | 420 s (900×) |
| 512 | 2.12 s | 11.5 s (5.4×) | 168 s (79.4×) | 4.7 h (7896×) |
| 1024 | 4.10 s | 62.1 s (15.1×) | 968 s (236×) | 30.4 h (26701×) |
| 2048 | 8.67 s | 348 s (40.1×) | not comparable | not finished |

flatter at dimension 2048 returns the S2X bases almost unchanged, so its time is not comparable.
fplll at dimension 2048 had not finished. On one thread, latred reduces the dimension-1024 bases
in 11.5 s, against 133 s for BLASter and 30.4 hours for fplll, about 9,500× longer. latred's
deep-LLL (`--depth 4`) was 2.8× to 57× faster than BLASter's up to dimension 1024. For comparison,
on q-ary lattices that machine precision can handle, [DPS25] reports BLASter itself more than 10×
faster than flatter [RH23] and 100× faster than fplll [fplll] in dimensions 256 to 1024.

The times were measured on one shared 128-core AMD EPYC server. Since 0.2.1 a check of rounding
errors at the end makes latred slower on some bases, at dimensions 512 and 1024 by 6% and 4% in
this comparison, and 0.3.0 takes as long as 0.2.2. The full tables, including sets S1, S3 and S4
and runs on 1 to 8 threads, are in
[docs/performance.md](https://github.com/etairi/latred/blob/main/docs/performance.md).

## Features

- **LLL and deep-LLL reduction** (`latred lll`, module `lll`) with the segmented algorithm of
  BLASter [DPS25] on multiple threads. It returns a δ-LLL-reduced basis and the unimodular
  transformation that produced it. Where 64-bit integers or double precision do not suffice, it
  repeats the reduction with 128-bit integers, with double-double R-factors, and by lifting, and
  returns an error when none of these suffices. Every integer operation is exact and checked for
  overflow. The algorithm, its options and its differences from BLASter are described in
  [docs/reduction.md](https://github.com/etairi/latred/blob/main/docs/reduction.md).
- **Entries of any size** (`lll::reduce_big`, `BigMatrix`): q-ary bases with moduli of up to 120
  bits are reduced in 128-bit integers, and other bases by lifting, with their most significant
  bits first [SMSV14], such as knapsack bases with 512-bit entries.
- **Bases in fplll's text format**, which fplll, NTL and flatter also read and write, with entries
  of any size. Windows line endings and UTF-16 files with a byte order mark are read too.
- **An independent verifier of reduction results** (`latred verify`, module `verify`). It checks
  that an output basis generates the same lattice as the input, with the transformation when the
  reduction returns one, and otherwise for q-ary inputs by reconstructing it. It also reports how
  far the output satisfies the LLL conditions, exactly in small dimensions. The checks and their
  error probabilities are described in [docs/verification.md](https://github.com/etairi/latred/blob/main/docs/verification.md).
  `tools/crosscheck` also checks latred's reductions with FLINT and fplll, in CI on every push.
- **Quality measures** (`latred stats`, module `stats`): the Gram–Schmidt profile, its slope, the
  root Hermite factor, the potential and the Gaussian heuristic, computed with BLASter's formulas
  so that the numbers of the two libraries compare directly.
- **An exact reference LLL** (module `reference`): the integral LLL of Cohen [Coh93] on big
  integers, which returns an exactly δ-LLL-reduced basis and its transformation.
- **Test bases** (`latred gen`, module `generate`): q-ary bases in the layout of fplll's
  `latticegen`, and random unimodular transformations of a basis.
- **A benchmark harness** (`tools/`) that builds fplll, flatter and BLASter at pinned versions,
  generates the instance sets of [DPS25], and runs and verifies every tool on them. See
  [docs/benchmarking.md](https://github.com/etairi/latred/blob/main/docs/benchmarking.md).

## Limitations

- The reduction computes Gram–Schmidt data in double precision, as BLASter does, with
  double-double and fixed point only in its fallbacks, which limits the lattices it can reduce
  [DPS25, Sec. 5.4]. Beyond that limit it returns an error.
- The reduction itself runs in 64-bit, 128-bit or 256-bit integers: a basis whose reduction needs
  entries beyond 256 bits fails. The 256-bit reductions, which NTRU-like bases with 128-bit moduli
  need, compute R-factors in fixed point and are slow: 58 s at dimension 256 with 4 threads.
- The final check of the LLL conditions rests on an estimate of the rounding errors, not on a
  proof. `latred verify` and FLINT check outputs independently: [docs/reduction.md](https://github.com/etairi/latred/blob/main/docs/reduction.md#limitations)
  gives the measurements.
- The verifier's lattice check is randomized, and its LLL check is exact only up to rank 64 by
  default. [docs/verification.md](https://github.com/etairi/latred/blob/main/docs/verification.md#limitations) gives the details.

## Usage

The `latred` command reads and writes bases in fplll's format and prints its results as one line
of JSON. `latred verify` checks the outputs of other tools as well, such as
`fplll in.lat > out.lat`. It exits with status 0 when the required checks pass, 1 when they do
not, and 2 on a usage error or an input it cannot read. `latred --help` lists the commands and
their options.

From Rust, for entries of any size:

```rust
use latred::lll::{Params, reduce_big};

let b = latred::io::read_basis_file("knapsack.lat")?.into_big();
let red = reduce_big(&b, &Params::default())?;
assert_eq!(red.transform.mul(&b)?, red.basis);
```

The API documentation is on [docs.rs](https://docs.rs/latred) and writes its formulas in KaTeX.
In a clone, `cargo docs` builds it with the KaTeX header `crates/latred/katex-header.html`, as
docs.rs does, and `cargo docs --open` also opens it.

## Credits

latred builds on BLASter [DPS25] by Léo Ducas, Ludo N. Pulles and Marc Stevens, released under the
MIT license, including its enumeration code by Marc Stevens (MIT). The `lll` module is ported from
BLASter, whose copyright notice and license are in
[THIRD-PARTY-NOTICES.md](https://github.com/etairi/latred/blob/main/THIRD-PARTY-NOTICES.md). latred uses faer [faer] for dense linear
algebra.

## License

MIT, see [LICENSE](https://github.com/etairi/latred/blob/main/LICENSE).

## References

[Coh93] H. Cohen. A Course in Computational Algebraic Number Theory. Graduate Texts in Mathematics
138, Springer, 1993.

[DPS25] L. Ducas, L. N. Pulles, M. Stevens. Towards a Modern LLL Implementation. ASIACRYPT 2025.
https://eprint.iacr.org/2025/774. Code: BLASter, https://github.com/ludopulles/BLASter, commit
`a3ce954`.

[faer] S. Quiñones. faer, a linear algebra library for Rust, version 0.24.
https://codeberg.org/sarah-quinones/faer

[fplll] The FPLLL development team. fplll, a lattice reduction library, version 5.5.0, 2024.
https://github.com/fplll/fplll

[KEF21] P. Kirchner, T. Espitau, P.-A. Fouque. Towards Faster Polynomial-Time Lattice Reduction.
CRYPTO 2021. https://doi.org/10.1007/978-3-030-84245-1_26

[LLL82] A. K. Lenstra, H. W. Lenstra Jr., L. Lovász. Factoring Polynomials with Rational
Coefficients. Mathematische Annalen 261, 1982. https://doi.org/10.1007/BF01457454

[NS16] A. Neumaier, D. Stehlé. Faster LLL-type Reduction of Lattice Bases. ISSAC 2016.
https://doi.org/10.1145/2930889.2930917

[RH23] K. Ryan, N. Heninger. Fast Practical Lattice Reduction through Iterated Compression. CRYPTO
2023. https://eprint.iacr.org/2023/237. Code: flatter, https://github.com/keeganryan/flatter

[Sey93] M. Seysen. Simultaneous Reduction of a Lattice Basis and its Reciprocal Basis.
Combinatorica 13(3), 1993. https://doi.org/10.1007/BF01202355

[SMSV14] Saruchi, I. Morel, D. Stehlé, G. Villard. LLL Reducing with the Most Significant Bits.
ISSAC 2014, pages 367–374. https://doi.org/10.1145/2608628.2608645
