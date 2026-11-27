# latred

latred is a Rust library for lattice basis reduction, aiming at a fast implementation of the LLL
algorithm [LLL82] on multicore machines. Every basis it returns is to be δ-LLL-reduced and to
come with the unimodular transformation that produced it.

latred starts from BLASter [DPS25], a proof of concept by Ducas, Pulles and Stevens. BLASter
combines segmented LLL in the style of Neumaier and Stehlé [NS16], parallel reduction of disjoint
segments and Seysen's reduction [Sey93] as proposed by Kirchner, Espitau and Fouque [KEF21], and
dense linear algebra for the global steps. On q-ary lattices that machine precision can handle,
[DPS25] reports BLASter more than 10× faster than flatter [RH23] and 100× faster than fplll
[fplll] in dimensions 256 to 1024. Its authors describe it as a fragile proof of concept and
encourage the community to build a robust lattice reduction library from its ideas. latred is an
attempt at that library.

## Status

Early development. The foundations are in place: reading and writing bases in fplll's format, an
independent verifier of reduction results, quality measures, an exact reference LLL for tests,
and a benchmark harness. The fast reduction algorithms are not there yet.

## Credits

latred builds on BLASter [DPS25] by Léo Ducas, Ludo N. Pulles and Marc Stevens, released under the
MIT license, including its enumeration code by Marc Stevens (MIT). Code ported from BLASter keeps
their copyright notices, which will be listed in a third-party notice file when the first ported
code lands.

## License

MIT, see [LICENSE](LICENSE).

## References

[DPS25] L. Ducas, L. N. Pulles, M. Stevens. Towards a Modern LLL Implementation. ASIACRYPT 2025.
https://eprint.iacr.org/2025/774. Code: BLASter, https://github.com/ludopulles/BLASter, commit
`a3ce954`.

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
