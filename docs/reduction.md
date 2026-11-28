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

Let $`\ell`$ be the segment size, 64 by default as in [DPS25] (see
[Segment size](#segment-size)). Each iteration [DPS25, Alg. 2]

1. computes the R-factor of the basis with a Householder QR decomposition in double precision,
2. splits the basis into segments of $`\ell`$ consecutive vectors, starting at index
   $`\ell/2`$ in odd iterations and at index 0 in even ones,
3. LLL-reduces each segment on its diagonal block of the R-factor, all segments in parallel,
   with size reduction column by column and Givens rotations for the swaps [DPS25, Alg. 3],
4. applies the integer transformations of the segments to the basis and to $`\mathbf{U}`$,
5. computes the R-factor again and reduces it globally, with Seysen's reduction
   [Sey93, KEF21] by default [DPS25, Alg. 1], or with size reduction [DPS25, App. A],
6. applies that transformation, and stops once Lovász' condition
   $`\delta R_{ii}^2 \le R_{i,i+1}^2 + R_{i+1,i+1}^2`$ holds at every index.

With `--depth d`, step 3 uses deep insertions of depth $`d`$ in the segments [DPS25, Alg. 4],
which gives stronger bases. [DPS25] uses $`d = 4`$. The stopping rule stays Lovász' condition, as
in BLASter.

Seysen's reduction keeps the R-factor well conditioned, but it leaves the basis only weakly
reduced: Lovász' condition holds, while some $`|\mu_{ij}|`$ can be large. latred then size-reduces
the basis once, so that $`|\mu_{ij}| \le 1/2`$ up to rounding. Seysen's reduction already
size-reduces the superdiagonal of the R-factor [DPS25, Remark 2], which is all that Lovász'
condition depends on, so the condition still holds afterwards. Both conditions are checked on the
size-reduced R-factor before the basis is returned. `--weak` skips this step and returns BLASter's
weakly reduced output.

Before the reduction, `latred lll` reverses a basis whose last row has a single nonzero entry, a
q-ary basis in the layout of fplll's `latticegen` with its q-vectors last, as BLASter does.
`--no-reverse` keeps the order. The transformation written with `--transform` refers to the
input as given. The library's `lll::reduce` keeps the order it is given, so reverse such bases
first (`IntMatrix::reverse_rows`), including those of `generate::qary`: in the given order, the
Gram–Schmidt norms span more bits and double precision runs out sooner. At dimension 1024 with a
30-bit modulus, every basis tried failed with a `Precision` error in the given order and reduced
in the reversed one. At dimension 512 the reversed order was faster, and it is the order in which
segments larger than 64 stayed within double precision (see [Segment size](#segment-size)).
The transformation of the reversed basis $`\mathbf{P}\mathbf{B}`$ is $`\mathbf{U}`$, and that of
$`\mathbf{B}`$ is $`\mathbf{U}\mathbf{P}`$: reverse the order of the entries in each row of
$`\mathbf{U}`$.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--delta` | 0.99 | the factor $`\delta \in (1/4, 1)`$ of Lovász' condition |
| `-L`, `--segment` | 64 | the segment size $`\ell \ge 2`$ |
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
basis.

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
- **The global update** multiplies only the basis vectors that the global step changed.
- **The transformation** $`\mathbf{U}`$ is computed only on request.

The rest follows BLASter at commit `a3ce954`: the segments, their alternation, the rounding rules
(half away from zero in the segments, half to even in the global steps), and the order of the
global steps over the same tree of intervals.

## Segment size

Larger segments do more of the work in the parallel local reductions and leave fewer iterations,
each with two QR decompositions and a global step. [DPS25, Fig. 7] found $`\ell = 96`$ faster
than $`\ell = 64`$ at dimensions 512 and 1024. Larger segments also need more precision. On
q-ary bases of dimension 512 and 1024 with a 30-bit modulus, reversed as `latred lll` reverses
them, $`\ell = 80`$ was faster than 64 and reduced every basis tried. $`\ell = 96`$ failed in
most runs at dimension 512 and $`\ell = 128`$ in all of them: the global step met rounding
coefficients beyond $`2^{53}`$, and latred returned a `Precision` error. BLASter, which does not
check these coefficients, failed in one of four runs with $`\ell = 96`$. In the order of fplll's
`latticegen`, with the q-vectors last, $`\ell = 80`$ failed on every basis of dimension 512
tried, where 64 reduced them all. The default therefore stays 64. `--segment 80` can pay off for
large q-ary bases in the reversed order. Below dimension 512, larger segments were not faster.

## Issues found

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
- **64-bit integers.** Basis entries, and those of $`\mathbf{U}`$, must fit in 64 bits.
- **The transformation is always computed**, which costs as much as updating the basis when
  the basis is square.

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
