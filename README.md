# latred

latred is a Rust library for lattice basis reduction, aiming at a fast implementation of the LLL
algorithm [LLL82] on multicore machines. Every basis it returns is to be δ-LLL-reduced and to
come with the unimodular transformation that produced it.

latred starts from BLASter [DPS25], a proof of concept by Ducas, Pulles and Stevens. BLASter
combines segmented LLL in the style of Neumaier and Stehlé [NS16], parallel reduction of disjoint
segments and Seysen's reduction [Sey93] as proposed by Kirchner, Espitau and Fouque [KEF21], and
dense linear algebra for the global steps. On q-ary lattices that machine precision can handle,
[DPS25] reports BLASter more than 10× faster than flatter [RH23] and 100× faster than fplll
[fplll] in dimensions 256 to 1024.

## Features

- **LLL and deep-LLL reduction** (`latred lll`, module `lll`) with the segmented algorithm of
  BLASter [DPS25] on multiple threads. It returns a δ-LLL-reduced basis and the unimodular
  transformation that produced it, or an error when double precision or 64-bit integers do not
  suffice. Every integer operation is exact and checked for overflow. The algorithm, its options
  and its differences from BLASter are described in [docs/reduction.md](docs/reduction.md).
- **Bases in fplll's text format**, which fplll, NTL and flatter also read and write, with 64-bit
  integer entries. Windows line endings and UTF-16 files with a byte order mark are read too.
- **An independent verifier of reduction results** (`latred verify`, module `verify`). It checks
  that an output basis generates the same lattice as the input, with the transformation when the
  reduction returns one, and otherwise for q-ary inputs by reconstructing it. It also reports how
  far the output satisfies the LLL conditions, exactly in small dimensions. The checks and their
  error probabilities are described in [docs/verification.md](docs/verification.md).
- **Quality measures** (`latred stats`, module `stats`): the Gram–Schmidt profile, its slope, the
  root Hermite factor, the potential and the Gaussian heuristic, computed with BLASter's formulas
  so that the numbers of the two libraries compare directly.
- **An exact reference LLL** (module `reference`): the integral LLL of Cohen [Coh93] on big
  integers, which returns an exactly δ-LLL-reduced basis and its transformation.
- **Test bases** (`latred gen`, module `generate`): q-ary bases in the layout of fplll's
  `latticegen`, and random unimodular transformations of a basis.
- **A benchmark harness** (`tools/`) that builds fplll, flatter and BLASter at pinned versions,
  generates the instance sets of [DPS25], and runs and verifies every tool on them. See
  [docs/benchmarking.md](docs/benchmarking.md).

latred is tested on Linux, macOS and Windows, with Rust 1.88 and later.

### Limitations

- The reduction computes Gram–Schmidt data in double precision, as BLASter does, which limits
  the lattices it can reduce [DPS25, Sec. 5.4]. Beyond that limit it returns an error.
- Basis entries must fit in 64 bits, and so must those of the transformation.
- The verifier's lattice check is randomized, and its LLL check is exact only up to rank 64 by
  default. [docs/verification.md](docs/verification.md#limitations) gives the details.

## Usage

The `latred` command reads and writes bases in fplll's format and prints its results as one line
of JSON. For example, to reduce a q-ary basis and check the result:

```sh
cargo build --release
target/release/latred gen qary 256 128 829561 --seed 1 > in.lat
target/release/latred lll in.lat -o out.lat --transform u.lat
target/release/latred verify --input in.lat --output out.lat --transform u.lat --require lll
target/release/latred stats out.lat
```

`latred verify` checks the outputs of other tools as well, such as `fplll in.lat > out.lat`.

`latred verify` exits with status 0 when the required checks pass, 1 when they do not, and 2 on a
usage error or an input it cannot read. `latred --help` lists the commands and their options.

The API documentation writes its formulas in KaTeX. `cargo docs` builds it with the KaTeX header
`crates/latred/katex-header.html`, as docs.rs does, and `cargo docs --open` also opens it.

## Credits

latred builds on BLASter [DPS25] by Léo Ducas, Ludo N. Pulles and Marc Stevens, released under the
MIT license, including its enumeration code by Marc Stevens (MIT). The reduction in
`crates/latred/src/lll` is ported from BLASter, whose copyright notice and license are in
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md). latred uses faer [faer] for dense linear
algebra.

## License

MIT, see [LICENSE](LICENSE).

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
