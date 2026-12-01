# LLL reduction

`latred lll`, and the function `latred::lll::reduce` behind it, LLL-reduces a basis with the
segmented algorithm of BLASter [DPS25]. For an input basis $`\mathbf{B}`$, with basis vectors as
rows, it returns a $`\delta`$-LLL-reduced basis $`\mathbf{B}'`$ of the same lattice together
with the unimodular matrix $`\mathbf{U}`$ such that $`\mathbf{B}' = \mathbf{U}\mathbf{B}`$, or an
error.

```sh
latred gen qary 256 128 829561 --seed 1 > in.lat
latred lll in.lat -o out.lat --transform u.lat -v
latred verify --input in.lat --output out.lat --transform u.lat --require lll
```

## Algorithm

Let $`\ell`$ be the segment size, chosen from the dimension by default (see
[Segment size](#segment-size)). Each iteration [DPS25, Alg. 2]

1. computes the R-factor of the basis with a Householder QR decomposition in double precision,
2. splits the basis into segments of $`\ell`$ consecutive vectors, starting at index
   $`\ell/2`$ in odd iterations and at index 0 in even ones,
3. LLL-reduces each segment on its diagonal block of the R-factor, all segments in parallel,
   with size reduction column by column and Givens rotations for the swaps [DPS25, Alg. 3],
4. applies the integer transformations of the segments to the basis, to $`\mathbf{U}`$ and to
   the R-factor (see below),
5. reduces the R-factor globally, with Seysen's reduction [Sey93, KEF21] by default
   [DPS25, Alg. 1], or with size reduction [DPS25, App. A],
6. applies that transformation, and stops once Lovász' condition
   $`\delta R_{ii}^2 \le R_{i,i+1}^2 + R_{i+1,i+1}^2`$ holds at every index.

In step 4, [DPS25] and BLASter compute the R-factor again with a second QR decomposition. latred
updates it instead. In the column convention the local step replaces the basis
$`\mathbf{B} = \mathbf{Q}\mathbf{R}`$ by $`\mathbf{B}\mathbf{V}^T`$, with $`\mathbf{V}`$ block
diagonal, one block per segment. $`\mathbf{R}\mathbf{V}^T`$ is then block upper triangular, and a
QR decomposition of each diagonal block, applied to its block row, makes it triangular again. This
costs about $`3 n^2 \ell`$ operations against $`\tfrac{4}{3} n^3`$ for a QR decomposition of a
square basis, and it is much more accurate (see [Issues found](#issues-found)). One QR
decomposition per iteration remains, after the global step, when the basis is well conditioned.

With `--depth d`, step 3 uses deep insertions of depth $`d`$ in the segments [DPS25, Alg. 4],
which gives stronger bases. [DPS25] uses $`d = 4`$. The stopping rule stays Lovász' condition, as
in BLASter.

Seysen's reduction keeps the R-factor well conditioned, but it leaves the basis only weakly
reduced: Lovász' condition holds, while some $`|\mu_{ij}|`$ can be large. latred then size-reduces
the basis once, so that $`|\mu_{ij}| \le 1/2`$ up to rounding. Seysen's reduction already
size-reduces the superdiagonal of the R-factor [DPS25, Remark 2], which is all that Lovász'
condition depends on, so the condition still holds afterwards. Both conditions are checked on the
size-reduced R-factor before the basis is returned. That R-factor comes from a QR decomposition in
double precision, or in double-double precision when the estimated rounding errors of the former
exceed $`2^{-20}`$ of a diagonal entry (see [Issues found](#issues-found)). Both conditions allow
for the remaining error: the bound on the $`|\mu_{ij}|`$ holds with it added, and when a Lovász
ratio is closer to $`\delta`$ than its error, the check is repeated in double-double, where a ratio
that close is decided as computed. With `--global size`, the basis is size-reduced at that point,
which makes the estimate unreliable, so a Seysen step comes first. `--weak` skips this step and
returns BLASter's weakly reduced output.

**Rounding errors of the R-factor.** A Householder QR decomposition in double precision is the
exact decomposition of a basis whose vectors moved by up to about
$`16 n \varepsilon \lVert\mathbf{b}_j\rVert`$. With the earlier vectors held fixed, this moves
$`R_{ij}`$, and so $`\mu_{ji} = R_{ij} / R_{ii}`$, by up to about
$`16 n \varepsilon \lVert\mathbf{b}_j\rVert / R_{ii}`$, and latred estimates the errors of an
R-factor by the largest of these over $`i \le j`$. This is an estimate, not a bound: the moves of
the earlier vectors also turn the directions against which the later ones are measured, by more
the worse the basis is conditioned. On the Seysen-reduced bases on which the final check decides,
compared with a double-double R-factor of the basis with its coordinates reversed, the R-factors
in double precision were 110 to 1500 times more accurate than estimated (NTRU-like, knapsack and
uniform bases of dimension 128), and those in double-double within $`1.1 \cdot 10^{-15}`$ of a
diagonal entry (q-ary bases of dimension 512 to 2048). On size-reduced bases it can be far too
small (see [Limitations](#limitations)).

Before the reduction, a q-ary basis with its q-vectors $`q\,\mathbf{e}_j`$ after all the other
vectors, the layout of fplll's `latticegen` and of `generate::qary`, is reversed, as BLASter
reverses it (`Params::order`, `InputOrder::Auto` by default; `Reduction::reversed` tells whether
it happened). In the given order, the Gram–Schmidt norms of such a basis rise from 1 to $`q`$,
they span more bits, and double precision runs out sooner: at dimension 1024 with a 30-bit modulus,
every basis tried failed with a `Precision` error in the given order and reduced in the reversed
one. `InputOrder::AsGiven`, and `--no-reverse` for `latred lll`, keep the order. The
transformation refers to the input as given either way: that of the reversed basis
$`\mathbf{P}\mathbf{B}`$ is $`\mathbf{U}`$, and that of $`\mathbf{B}`$ is
$`\mathbf{U}\mathbf{P}`$.

Leading vectors that are multiples of distinct coordinate vectors, such as the q-vectors of a
reversed q-ary basis, take no part in the QR decompositions and the global steps for as long as
the local steps leave them unchanged. Their Gram–Schmidt vectors are the coordinate vectors, so
their part of the R-factor is known exactly, and the global step reduces the other vectors against
them by reducing the corresponding coordinates modulo their entries. On q-ary bases of dimension
1024 and more with a 30-bit modulus, a large part of the q-vectors stays unchanged until the end.

For a square q-ary basis, $`\mathbf{U}`$ is computed once from the reduced basis instead of being
updated in every iteration: a vector $`\mathbf{v}`$ of the lattice is $`\mathbf{u}\mathbf{B}`$
for the $`\mathbf{u}`$ whose entries are the coordinates of $`\mathbf{v}`$ at the identity
columns and $`(v_j - \sum_i v_i a_{ij}) / q`$ at the q-columns.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--delta` | 0.99 | the factor $`\delta \in (1/4, 1)`$ of Lovász' condition |
| `-L`, `--segment` | 0 | the segment size $`\ell \ge 2`$, or 0 to choose it from the dimension |
| `-d`, `--depth` | 0 | the depth of deep insertions, 0 for LLL |
| `-j`, `--threads` | 0 | the number of threads, 0 for one per core |
| `--linalg-threads` | 1 | the threads of the QR decompositions and of the global step's products and solves, 0 for all of them |
| `--global` | `seysen` | the global step, `seysen` or `size` |
| `--deep-test` | `strict` | insert when $`\delta R_{ii}^2 > x`$ as in [DPS25, Alg. 4] (`strict`), or when $`x \le \delta R_{ii}^2`$ as in BLASter's code (`non-strict`) |
| `--weak` | off | skip the final size reduction |
| `--no-reverse` | off | keep the order of a q-ary input |
| `--transform FILE` | none | also compute and write $`\mathbf{U}`$, which otherwise is not computed |
| `--log FILE` | none | one CSV line per iteration: iteration, wall time, root Hermite factor, slope, potential |
| `-v`, `--verbose` | off | the number of iterations and the time of each step, as JSON on standard error |
| `-p`, `--profile` | off | the profile $`(\lg \lVert\mathbf{b}_i^*\rVert)_i`$ of the output, its slope and root Hermite factor, as JSON on standard error |

The library takes the same parameters in `latred::lll::Params`. `reduce_with` also calls a
function after every iteration with the current profile.

## Guarantees and errors

All updates of the basis and of $`\mathbf{U}`$ are exact integer operations, and each of them is
checked for overflow, so $`\mathbf{B}' = \mathbf{U}\mathbf{B}`$ holds exactly and
$`\mathbf{U}`$ is unimodular. The integer matrix products run as double-precision products,
which are faster, and stay exact: the right factor is split into digits small enough that every
partial sum is an integer below $`2^{53}`$, and the digit products are recombined in 128-bit
integers. The library computes $`\mathbf{U}`$ only when `Params::transform` is set, which is the
default, and `latred lll` only with `--transform`. The LLL conditions are established in double precision. They are
not proved, and `latred verify` checks them independently, exactly or in double-double
arithmetic (see [verification.md](verification.md)).

| Error | When |
|---|---|
| `NotFullRank` | the rows are linearly dependent, or there are more rows than columns |
| `Overflow` | an integer of the basis or of $`\mathbf{U}`$ does not fit in 64 bits |
| `Precision` | double precision does not suffice: a non-finite value, a rounding coefficient above $`2^{53}`$, no decrease of the potential for 4 iterations, a segment whose reduction does not terminate, rows that are independent but too close to dependent, or no result within the iteration limit |
| `Shape` | a parameter out of range |

A basis whose Gram–Schmidt norms look zero in double precision is either dependent or beyond
double precision. latred computes its rank modulo random primes to tell the two apart: a full rank
modulo one prime proves independence. The rows are reported dependent when their rank is deficient
modulo four primes, which a basis of independent rows passes only if one prime divides all its
maximal minors for all four.

The output is reproducible: the same input, parameters and number of threads give the same
basis. In the runs of [performance.md](performance.md), 2, 4 and 8 threads also gave the same
basis for every input. From dimension 512 on, one thread uses another routine for the QR
decomposition, and its basis can differ, while still δ-LLL-reduced: it differed for 18 of the 20
inputs of dimension 512 and 1024, and for none of the 10 of dimension 2048. The two routines round
differently in the last bits, which changes some rounding decisions of the reduction. When only
size reductions change, the bases keep the same Gram–Schmidt vectors, and the final size
reduction returns the same basis: in a traced reduction of dimension 2048, the bases differed
from the third iteration on and the outputs were equal. When a swap changes too, the reduction
ends at another δ-LLL-reduced basis, as in a traced reduction of dimension 1024.

## Differences from BLASter

- **The final size reduction** makes the output $`\delta`$-LLL-reduced. BLASter returns the
  weakly reduced basis that Seysen's reduction leaves.
- **Integer overflow is detected.** BLASter does not report an overflow while updating the basis
  [DPS25, Sec. 5.4]. latred checks every entry of every product.
- **Termination is enforced.** A segment whose reduction exceeds a large step budget, a potential
  that stops decreasing, or an iteration limit returns an error. [DPS25, Sec. 5.4] reports runs
  where a local reduction never terminated.
- **The QR decomposition** is latred's own blocked Householder decomposition, as LAPACK's
  `dgeqrf`, for up to 128 vectors and, in parallel over blocks of columns, from 512 vectors on
  several threads. In between, it is faer's [faer], repeated with latred's own whenever faer
  reports a rank deficiency (see below). BLASter calls NumPy's `qr`, which uses LAPACK.
- **Seysen's reduction** recurses over the tree of intervals, reduces the two halves of an
  interval in parallel, and combines them in parallel over blocks of columns, skipping the
  blocks where nothing changed. It computes $`\mathbf{R}_{11}^{-1}\mathbf{R}_{12}`$ with a
  triangular solve, where BLASter forms the inverse of $`\mathbf{R}_{11}`$ explicitly, and
  runs its loop over the tree in Python.
- **The segment kernels** keep the transformation of a segment in double precision while a
  bound on its entries stays at most $`2^{52}`$, so that every update is exact, and in checked
  64-bit integers beyond. They update it once per size-reduced column, with all the column's
  coefficients, skip the division in size-reduction tests whose coefficient is certainly 0, and
  run as AVX2 code on x86-64 processors that have it. BLASter updates 64-bit integers once per
  coefficient.
- **The R-factor after the local step** is updated through the segments' transformations instead
  of computed with a second QR decomposition (see [Algorithm](#algorithm)), and leading multiples
  of coordinate vectors stay out of the QR decompositions and the global steps.
- **The global update** multiplies only the basis vectors that the global step changed.
- **The transformation** $`\mathbf{U}`$ is computed only on request, and for square q-ary bases
  once at the end.

The rest follows BLASter at commit `a3ce954`: the segments, their alternation, the rounding rules
(half away from zero in the segments, half to even in the global steps), and the order of the
global steps over the same tree of intervals.

## Segment size

Larger segments do more of the work in the parallel local reductions and leave fewer iterations,
each with a QR decomposition and a global step. [DPS25, Fig. 7] found $`\ell = 96`$ faster than
$`\ell = 64`$ at dimensions 512 and 1024. Larger segments also need more precision. By default
(`Params::segment` 0, `--segment 0`), latred takes $`\ell = 64`$ below dimension 512, 96 below
2048 and 128 from there on, and `Reduction::segment` reports the size used. On q-ary bases of
dimension 512 to 2048 with a 30-bit modulus, in the reversed order, these sizes needed about half
as many iterations as 64, every basis tried was reduced, and LLL was 1.2 to 2.3 times faster;
below 512, larger segments were slower. Before the R-factor was updated through the local step
instead of computed again, $`\ell = 96`$ failed on some of these bases with rounding coefficients
beyond $`2^{53}`$. In the order of fplll's `latticegen`, with the q-vectors last, $`\ell = 96`$
still fails at dimension 512, where 64 succeeds. A reduction with the default whose larger segments
run out of precision is therefore repeated with $`\ell = 64`$, which costs the time of the first
attempt. A segment size given explicitly is used as it is.

## Issues found

- **The final check could decide on an inaccurate R-factor.** Up to 0.2.0, it checked the
  conditions on an R-factor computed in double precision, whose rounding errors in column $`i`$
  are of order $`16 n \varepsilon \lVert\mathbf{b}_i\rVert`$, without bounding them. For bases
  whose vectors are far longer than their Gram–Schmidt norms, those errors exceed the margins of
  the conditions. A development version of latred that reduces q-ary bases with larger moduli
  returned such a basis of dimension 1024 with a 42-bit modulus as reduced, with
  $`|\mu_{ij}|`$ up to 0.5187 and a Lovász ratio of 0.9874, which FLINT's exact check confirmed
  is not $`\delta`$-LLL-reduced. Since 0.2.1 the final check estimates those errors and computes
  the R-factor in double-double precision when they may exceed $`2^{-20}`$ of a diagonal entry.
  latred 0.2.0 rejects such bases at the start, with its rank check, and on 357 q-ary bases near
  its limits it returned no wrong output.
- **The estimate of the R-factor's rounding errors missed the cross terms.** The final check of
  0.2.1 estimated them by $`16 n \varepsilon \lVert\mathbf{b}_i\rVert / R_{ii}`$, column by
  column. An entry $`R_{ij}`$ moves with the length of the later vector $`\mathbf{b}_j`$, so
  $`\mu_{ji}`$ moves by up to $`16 n \varepsilon \lVert\mathbf{b}_j\rVert / R_{ii}`$, far more
  when a later vector is much longer than an earlier Gram–Schmidt vector. A development version
  of latred returned NTRU-like bases of dimension 128 and 256 with 62-bit moduli as reduced, with
  $`|\mu_{ij}|`$ up to 1.39 and 16.8. Since 0.2.2 the estimate takes the smallest $`R_{ii}`$ up to
  $`j`$, and the final check adds the remaining error to the $`|\mu_{ij}|`$ and allows for it in
  the Lovász ratios. 0.2.1's 64-bit reduction did not reach such bases: on 309 NTRU-like, knapsack
  and uniform bases from fplll's `latticegen`, of dimension 32 to 512 with entries of 20 to 62
  bits, it returned 169 bases, all $`\delta`$-LLL-reduced, and failed with errors on the others.
- **The guard of 0.2.1 cost time on S2.** Its estimate asks for a double-double R-factor in the
  final check of the S2 bases of dimension 512 and 1024, which 0.2.1's changelog said it would not
  do on the benchmark sets: it returned the same bases as 0.2.0 but took 8% to 15% longer at
  dimension 512 and 13% to 17% at 1024, in two comparisons. The double-double decomposition of
  0.2.2 is faster (see the changelog).
- **The recursive size reduction's R-factor can drift from its transformation.** The size
  reduction of [DPS25, App. A] applies, for each pair of halves of an interval, coefficients
  relative to the already reduced left half to the R-factor in double precision, and composes the
  transformation exactly. Where those coefficients are large and the composed ones small, the
  update of the R-factor cancels. On a q-ary basis of dimension 2048 reduced with deep insertions,
  the R-factor it computed showed every $`|\mu_{ij}|`$ at most 0.503, while the basis it returned
  had 0.523, and a development version of latred returned that basis as reduced. The final size
  reduction now runs column by column, each column with Babai's nearest plane against the R-factor
  as given, so that its intermediate values are partial sums of the result, and the bound on the
  $`|\mu_{ij}|`$ is checked with their rounding error added.
- **The second QR decomposition of each iteration is inaccurate.** After the local step, the basis
  vectors can be long compared with their Gram–Schmidt norms, since the segments are reduced
  independently, and a Householder QR decomposition in double precision has a relative error of
  order $`\varepsilon \sum_i (\lVert\mathbf{b}_i\rVert / R_{ii}) |R_{ij}|`$ in $`R_{jj}`$.
  Compared with a decomposition in double-double precision, on q-ary bases of dimension 512 and
  1024 with a 30-bit modulus, some diagonal entries came out wrong by up to 4.3 times their value
  in the first iterations, and by 1 to 9 percent from the tenth iteration on. Seysen's reduction
  then runs on that R-factor. The R-factor updated through the segments' transformations stayed
  within $`10^{-4}`$ of the double-double one, relative to the diagonal, on the diagonal and in the
  segments' blocks, about the accuracy of the QR decomposition of the well-conditioned basis that
  it starts from.
- **faer's QR decomposition estimates the rank.** It treats a column whose new diagonal entry is
  below about $`16 (d - k) \varepsilon`$ times the norm of the previous columns as dependent and
  leaves it out. Midway through reducing a q-ary basis of dimension 1024 with a 30-bit modulus,
  the basis vectors were about $`2^{40}`$ long while some Gram–Schmidt norms were about 1. faer
  returned 0 for a norm whose double-double value is 1.45, and the next global step failed. LAPACK
  returns an approximate value there, which is what BLASter's iterations need. latred therefore
  repeats the decomposition with its own implementation of LAPACK's algorithm when faer reports a
  rank below $`n`$.
- **faer's first matrix product reads the cache sizes of every CPU** from
  `/sys/devices/system/cpu` on Linux, which took about 70 ms on a 128-core machine. latred uses
  plain loops for products and triangular solves of up to $`64^3`$ multiply-adds and for the QR
  decompositions of up to 128 vectors, so that small reductions do not pay this cost.
- **Parallel dense linear algebra can be much slower on a busy machine.** On a server whose other
  jobs kept most cores busy, faer's QR decompositions with 8 threads took 4 to 40 times as long
  as with one, for bases of 144 to 512 vectors. latred therefore runs the dense linear algebra on
  one thread by default, as BLASter's benchmarks run their BLAS library, and the segments and the
  integer products on all threads. `--linalg-threads` raises the former, which can pay off on an
  idle machine.
- **Size reduction worsens the conditioning.** A size-reduced basis has a much worse conditioned
  R-factor than a Seysen-reduced one [DPS25, Sec. 2.2]. A QR decomposition of the size-reduced
  output in double precision, at dimension 512 with a 30-bit modulus, was too inaccurate to
  confirm Lovász' condition where it holds by a small margin, and the reduction then cycled.
  latred checks the output on the R-factor that the size reduction computes from the accurate
  Seysen-reduced one instead.

## Limitations

- **Double precision.** The R-factor and the global steps use doubles, as in BLASter, which
  bounds the lattices latred can reduce. [DPS25, Sec. 5.4] maps this region for q-ary lattices.
  Outside it, latred returns a `Precision` or `Overflow` error rather than a wrong result.
- **The final check is not a proof.** Its estimate of the R-factor's rounding errors can be far
  too small on size-reduced bases, which are badly conditioned [DPS25, Sec. 2.2]: for a
  size-reduced q-ary basis of dimension 1024 with a 60-bit modulus, two double-double
  decompositions, one with the coordinates reversed, differed by 2.0 of a diagonal entry, where the
  estimate is about $`10^{-8}`$. Up to 0.2.1, `--global size` made the final check decide on such a
  basis: on S2 bases of dimension 256, the double-precision R-factors it accepted were off by twice
  their estimate ($`1.4 \cdot 10^{-7}`$ against $`7.1 \cdot 10^{-8}`$), and on the larger moduli
  that a development version reaches, by up to $`2.9 \cdot 10^{-3}`$ against
  $`5.3 \cdot 10^{-7}`$. Since 0.2.2 a Seysen step comes first there: on the same S2 bases the
  estimate was then 1000 to 2300 times above the error, as in the default mode, where the final
  check always decided on a Seysen-reduced basis. `latred verify` and FLINT check the outputs
  independently.
- **64-bit integers.** Basis entries, and those of $`\mathbf{U}`$, must fit in 64 bits.
- **The transformation**, when requested and the basis is not q-ary, costs as much as updating the
  basis when the basis is square.

## References

[DPS25] L. Ducas, L. N. Pulles, M. Stevens. Towards a Modern LLL Implementation. ASIACRYPT 2025.
https://eprint.iacr.org/2025/774. Code: BLASter, https://github.com/ludopulles/BLASter, commit
`a3ce954`.

[faer] S. Quiñones. faer, a linear algebra library for Rust, version 0.24.
https://codeberg.org/sarah-quinones/faer

[KEF21] P. Kirchner, T. Espitau, P.-A. Fouque. Towards Faster Polynomial-Time Lattice Reduction.
CRYPTO 2021. https://doi.org/10.1007/978-3-030-84245-1_26

[Sey93] M. Seysen. Simultaneous Reduction of a Lattice Basis and its Reciprocal Basis.
Combinatorica 13(3), 1993. https://doi.org/10.1007/BF01202355
