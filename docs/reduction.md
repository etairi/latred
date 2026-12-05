# LLL reduction

`latred lll`, and the functions `latred::lll::reduce` and `reduce_big` behind it, LLL-reduce a
basis with the segmented algorithm of BLASter [DPS25]. For an input basis $`\mathbf{B}`$, with
basis vectors as rows, they return a $`\delta`$-LLL-reduced basis $`\mathbf{B}'`$ of the same
lattice together with the unimodular matrix $`\mathbf{U}`$ such that
$`\mathbf{B}' = \mathbf{U}\mathbf{B}`$, or an error. `reduce` takes and returns 64-bit
integers, `reduce_big` integers of any size (see [Entries of any size](#entries-of-any-size)).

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

Before the reduction, a q-ary basis with its q-vectors $`q\,\mathbf{e}_j`$ after all the other
vectors, the layout of fplll's `latticegen` and of `generate::qary`, is reversed, as BLASter
reverses it (`Params::order`, `InputOrder::Auto` by default, with `Reduction::reversed` telling
whether it happened). In the given order, the Gram–Schmidt norms of such a basis rise from 1 to $`q`$,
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

## Precision and integer width

The reduction runs in 64-bit integers and double precision for as long as they suffice, and
otherwise repeats itself with more:

1. **Smaller segments.** With the segment size left to latred, a reduction whose larger segments
   run out of precision is repeated with $`\ell = 64`$ (see [Segment size](#segment-size)).
2. **128-bit integers.** A reduction whose 64-bit integers overflow, or which still runs out of
   precision, is repeated with 128-bit integers for the basis and $`\mathbf{U}`$
   (`Reduction::wide`). Products with a 128-bit factor split it into two 64-bit digits and stay
   exact. The global steps take rounding coefficients up to $`2^{62}`$ instead of $`2^{53}`$:
   doubles of that size are integers, so the transformation stays exact. A segment stops before
   an entry of its transformation exceeds $`2^{30}`$, its R-factor column restored, so that the
   products of transformations with the long vectors of such bases fit in 128 bits: with
   $`2^{50}`$, global coefficients reached $`2^{85}`$ on q-ary bases of dimension 128 with 50-bit
   moduli, with $`2^{30}`$ these were reduced.
3. **Double-double R-factors.** A 128-bit reduction computes the R-factor in double-double
   precision after an iteration without progress, and when the coefficients of a global step
   leave their range or its 64-bit transformation overflows. One that still runs out of
   precision is repeated in a careful mode that computes in double-double every R-factor whose
   rounding errors may exceed $`2^{-10}`$ of a diagonal entry (see below). Doing so in every
   iteration made a q-ary basis of dimension 2048 with a 42-bit modulus nine times slower, and
   the estimate is pessimistic: on q-ary bases of dimension 512 with 46-bit moduli it exceeded 1
   in most iterations, while double precision succeeded there four times faster.
4. **128-bit global steps.** A global step of a 128-bit reduction whose coefficients leave the
   range of a 64-bit transformation even on a double-double R-factor is Seysen's reduction with a
   128-bit transformation, with coefficients up to $`2^{100}`$. It is applied in 128-bit
   arithmetic, each entry summed modulo $`2^{128}`$ and in double precision, where a bound on the
   rounding errors of the latter shows the entry below $`2^{126}`$, so that the former is exact
   even when partial sums exceed 128 bits. NTRU-like bases of dimension 512 with 62-bit moduli
   need such steps: their reduction moves the short vectors of the lattice to the front, with
   Gram–Schmidt norms near 1, while later vectors still have entries of 62 bits and more, and
   their global steps needed coefficients beyond $`2^{62}`$, up to $`2^{66.4}`$ in the runs
   traced. Capping the segments' transformations lower, so that the vectors grow less between
   global steps, only moved the limit: with $`2^{16}`$ instead of $`2^{30}`$, one of three such
   bases was reduced, and the other two only with $`2^{8}`$, in about 2,300 iterations each,
   against 330 to 1,050 iterations with 128-bit global steps.
5. **Lifting.** A reduction that fails in all these attempts is repeated by lifting (see
   [Entries of any size](#entries-of-any-size)), unless `Params::lift` is `Lift::Never`.
6. **A last attempt with the fixed-point fallbacks.** Where lifting fails too, a careful 128-bit
   reduction runs once more with the fallbacks of the
   [256-bit reductions](#256-bit-reductions): R-factors in fixed point, exact size reductions,
   segments that stop at large coefficients, and a final check in fixed point. Where its entries
   outgrow 128 bits, it continues in 256-bit integers. q-ary bases of dimension 1024 with 63- and
   64-bit moduli are reduced this way, on which latred 0.3.1 failed at the final check. The
   reduction's first error is returned if this attempt fails too.

A reduction that succeeds in 64-bit integers takes none of these steps. On all 170 bases of S1
and S2 it returned the same bases as 0.2.2, byte for byte, and on those of dimension 256 to 1024
that were timed it took as long, within 2.3% in medians of 10 runs with 8 threads in two
comparisons.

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
diagonal entry (q-ary bases of dimension 512 to 2048, NTRU-like ones of dimension 128 and 256). On
size-reduced bases the estimate can be far too small (see [Limitations](#limitations)). The final
check computes the R-factor in double-double when the estimate exceeds $`2^{-20}`$, adds the
remaining error, multiplied by the coefficients of the size reduction, to the $`|\mu_{ij}|`$ that
it compares with $`\eta`$, checks a Lovász ratio within that error of $`\delta`$ again in
double-double, and fails with a `Precision` error when even double-double is not accurate enough
(see [Issues found](#issues-found)).

**The rank check** after the first QR decomposition runs on the coordinates after the leading
multiples of coordinate vectors (see [Algorithm](#algorithm)), whose Gram–Schmidt norms are known
exactly. On q-ary bases this lets larger moduli through: at dimension 16, up to 54 bits instead
of 42.

## Entries of any size

`latred lll` reads entries of any size, and `latred::BigMatrix` holds them, with
`latred::io::parse_basis` and its relatives to read them. A basis whose entries fit in 64 bits is
reduced as above, and written as such when the output fits too. `latred::lll::reduce_big` reduces
the others, and those whose reduction fails or whose output does not fit:

- **q-ary bases** with a modulus of up to 120 bits are reduced in 128-bit integers, in the
  reversed order, so that their q-vectors stay exact. Lifting them (below) would not work from
  dimension 512 on: after a lifting step the basis is no longer q-ary, and the Gram–Schmidt norms
  of a reduced q-ary basis of that dimension spread too far for double precision.
- **Other bases are lifted**: reduced with their most significant bits first, an idea of
  [SMSV14], here column by column. A lifting step scales every column of $`\mathbf{B}`$ to
  `lift_bits` bits, $`\mathbf{C} = \lfloor \mathbf{B}\mathbf{D} \rceil`$ with
  $`\mathbf{D} = \operatorname{diag}(2^{-s_j})`$, reduces $`\mathbf{C}`$ as above, and replaces
  $`\mathbf{B}`$ by $`\mathbf{U}\mathbf{B}`$ for the transformation $`\mathbf{U}`$ of that
  reduction, computed exactly. Columns that are short already, such as the identity part of a
  knapsack basis, keep all their bits. Once every column has at most `lift_bits` bits, the basis
  itself is reduced, so the output is $`\delta`$-LLL-reduced as above, whatever the lifting
  steps did.
- A scaled basis too close to singular, as when the rows of $`\mathbf{B}`$ agree in their
  leading bits, is reduced with an identity block appended, $`(\mathbf{C} \mid \mathbf{I})`$,
  whose rows are independent. A scaled basis that still runs out of precision, or whose
  transformation overflows, is scaled to narrower columns.
- When the steps stop shortening the scaled columns, the reduction continues on the full entries
  in 128-bit integers, which reduces bases whose reduced vectors are long themselves and lifted
  NTRU-like bases. Where that fails, and where the final reduction runs out of precision, as for
  a basis of small entries times a unimodular matrix with large ones, a basis that fits in 64
  bits gets the same steps at full scale, on $`(\mathbf{B} \mid \mathbf{I})`$, for as long as
  they make its largest entry smaller, and then narrower columns. A reduction takes at most 1000
  lifting steps.
- Where the lifting fails in all these ways, it runs a **second pass** with wider columns,
  measured differently, whose reduction of the full entries continues in **256-bit integers**
  where 128-bit ones overflow or run out of precision (see
  [256-bit reductions](#256-bit-reductions)). Bases that the first pass reduces never get there,
  and neither do q-ary bases with moduli of up to 120 bits, whose lifting fails (see
  [Limitations](#limitations)) and which have the reductions above. q-ary bases with larger
  moduli do get there, and the second pass reduced those with 127-bit moduli up to dimension 512,
  on which latred 0.3.0 failed.

The products with large entries split them into balanced 62-bit digits and run as the exact
products above, one per digit. `--lift` lifts from the start, and `--lift-bits` sets the width,
by default $`\min(43 - \lceil \lg n \rceil, b_n - 4)`$ for $`n`$ vectors, at least 12, where
$`b_n`$ is about the largest modulus of a q-ary basis that the 64-bit reduction handles (54 bits
at $`n \le 16`$ down to 30 from $`n = 1024`$ on).

### 256-bit reductions

NTRU-like bases with 128-bit moduli have moduli above $`2^{127}`$, and their reduced bases keep
a vector of about $`2^{122}`$ next to the planted short vector, of norm 8 in the bases of S4 at
dimension 128. The lifting above takes their entries from 128 to about 122 bits and stops there:
the column shifts follow the longest entry of each column, and the reduced basis itself has one
that long. The basis it leaves has vectors of about $`2^{113}`$ whose Gram–Schmidt norms fall
to $`2^{14}`$, and a Householder decomposition gives its $`\mu_{ij}`$ only at about 250 bits of
precision: compared with one at 1000 bits, the errors were up to $`7 \cdot 10^{32}`$ at 106 bits
(double-double), $`5 \cdot 10^{16}`$ at 159 bits, 1.8 at 212 bits and $`4 \cdot 10^{-16}`$ at
265 bits. latred 0.3.0 failed on these bases. Where the lifting fails, a second pass now runs
with two changes:

- **Columns measured by their second longest entry**, with the longest kept within 62 bits after
  the shift, so that one long vector does not stop the shifts from shrinking.
- **Columns of 60 bits** instead of the default width (30 bits at dimension 256), whose scaled
  reductions run in 128-bit integers. Narrower columns cannot see the Gram–Schmidt norms below
  $`2^{\ell - b}`$ for columns of $`\ell`$ bits scaled to $`b`$. On an NTRU-like basis of
  dimension 256 with a 128-bit modulus, the reduction took 92 s with 60-bit columns, 141 s with
  46-bit ones, and 997 s with the first pass's columns.

The reduction of the full entries at the end of that pass continues in 256-bit integers where
128-bit ones fail, with four more fallbacks, which 128-bit reductions use only in their last
attempt (see [Precision and integer width](#precision-and-integer-width)):

1. **R-factors in fixed point.** Once the rank check fails in double precision, the R-factor
   comes from a Householder decomposition in fixed point on big integers, at the precision that
   an estimate asks for: a decomposition at precision $`p`$ moves $`\mu_{ji}`$ by about
   $`2^{4-p} \|\mathbf{b}_j\| \|\mathbf{b}_i\| / R_{ii}^2`$, within a factor of 5 of the
   errors above. The diagonal needs far less precision, so the estimate starts from a
   double-double decomposition, or from the precision of the previous iteration, and the
   precision rises until the estimate stops asking for more. The R-factor is then rounded to
   doubles, as the double-double one is. A basis is not decomposed twice in a row: a global step
   whose transformation fails restores the R-factor it ran on, and the iteration after an exact
   size reduction starts from the decomposition that ended it.
2. **Exact size reductions.** Where Seysen's step fails, as when it needs coefficients beyond
   $`2^{120}`$ (the bound of its 128-bit transformation in these reductions, instead of
   $`2^{100}`$), the vectors are size-reduced on the fixed-point R-factor itself, with exact
   roundings. Coefficients computed from an R-factor in doubles carry its relative error of
   about $`2^{-53}`$, so a coefficient of $`2^{111}`$, as these bases need to reduce their long
   vector against the short one, comes out wrong by about $`2^{58}`$.
3. **Segments that stop at large coefficients.** Within a segment, swaps between vectors whose
   Gram–Schmidt norms differ by a factor $`F`$ produce size-reduction coefficients of up to about
   $`F`$, beyond $`2^{53}`$ in these bases. Such a coefficient stops the segment as the cap on its
   transformation does, and the next global step and iteration continue.
4. **A final check in fixed point**, at the precision that brings the estimate of the rounding
   errors below a quarter of its tolerance, where the double-double one exceeds it.

The products with 256-bit entries split them into balanced digits small enough for exact
products in 128-bit integers. The fixed-point decompositions dominate the time of these
reductions: 80 of the 92 s above.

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
| `--lift` | off | reduce by lifting from the start (see [Entries of any size](#entries-of-any-size)) |
| `--lift-bits` | 0 | the width of the scaled columns of lifting, at most 62, or 0 to choose it from the dimension |

The library takes the same parameters in `latred::lll::Params`, with `Params::lift` for when to
lift (`Lift::Auto`, `Always` or `Never`). `reduce_with` and `reduce_big_with` also call a
function after every iteration with the current profile.

## Guarantees and errors

All updates of the basis and of $`\mathbf{U}`$ are exact integer operations, and each of them is
checked for overflow, so $`\mathbf{B}' = \mathbf{U}\mathbf{B}`$ holds exactly and
$`\mathbf{U}`$ is unimodular. The integer matrix products run as double-precision products,
which are faster, and stay exact: the right factor is split into digits small enough that every
partial sum is an integer below $`2^{53}`$, and the digit products are recombined in 128-bit
integers. The library computes $`\mathbf{U}`$ only when `Params::transform` is set, which is the
default, and `latred lll` only with `--transform`. The LLL conditions are established in double
precision, or double-double where the estimate of its rounding errors asks for it. They are not
proved, and `latred verify` checks them independently, exactly or in double-double arithmetic
(see [verification.md](verification.md)).

| Error | When |
|---|---|
| `NotFullRank` | the rows are linearly dependent, or there are more rows than columns |
| `Overflow` | an integer of the reduction does not fit in 128 bits, or, for `reduce`, an entry of the output in 64 bits |
| `Precision` | the precision does not suffice, in every attempt: a non-finite value, a rounding coefficient above $`2^{53}`$ ($`2^{62}`$ in 128-bit integers), no decrease of the potential for 4 iterations, a segment whose reduction does not terminate, rows that are independent but too close to dependent, a final check that double-double cannot decide, or no result within the iteration limit |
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
as many iterations as 64, every basis tried was reduced, and LLL was 1.2 to 2.3 times faster.
Below 512, larger segments were slower. Before the R-factor was updated through the local step
instead of computed again, $`\ell = 96`$ failed on some of these bases with rounding coefficients
beyond $`2^{53}`$. In the order of fplll's `latticegen`, with the q-vectors last, $`\ell = 96`$
still fails at dimension 512, where 64 succeeds. A reduction with the default whose larger segments
run out of precision is therefore repeated with $`\ell = 64`$, which costs the time of the first
attempt. A segment size given explicitly is used as it is.

## Issues found

- **The estimate of the R-factor's rounding errors missed the cross terms.** The final check of
  0.2.1 estimated them by $`16 n \varepsilon \lVert\mathbf{b}_i\rVert / R_{ii}`$, column by
  column. An entry $`R_{ij}`$ moves with the length of the later vector $`\mathbf{b}_j`$, so
  $`\mu_{ji}`$ moves by up to $`16 n \varepsilon \lVert\mathbf{b}_j\rVert / R_{ii}`$, far more
  when a later vector is much longer than an earlier Gram–Schmidt vector. After the reduction of
  NTRU-like bases with large moduli, the short vectors come first, with Gram–Schmidt norms near
  $`2^5`$, and long ones after, near $`2^{57}`$. A development version of latred returned such
  bases of dimension 128 and 256 with 62-bit moduli as reduced, with $`|\mu_{ij}|`$ up to 1.39
  and 16.8. Since 0.2.2 the estimate takes the smallest $`R_{ii}`$ up to $`j`$ (see
  [Precision and integer width](#precision-and-integer-width)), and the final check adds the
  remaining error to the $`|\mu_{ij}|`$ and allows for it in the Lovász ratios. 0.2.1 has the same
  estimate, but its 64-bit reduction did not reach such bases: on 309 NTRU-like, knapsack and uniform bases from
  fplll's `latticegen`, of dimension 32 to 512 with entries of 20 to 62 bits, it returned 169
  bases, all $`\delta`$-LLL-reduced (123 checked exactly, the others in double-double), and
  failed with errors on the others.
- **Lifting a q-ary basis loses its structure.** Lifting q-ary bases of dimension 512 to 2048 with
  42- to 62-bit moduli failed with `Precision` errors within seconds. After the first lifting
  step the basis is no longer q-ary, and the Gram–Schmidt norms of a reduced q-ary basis of these
  dimensions span more bits than double precision tells apart from zero. `reduce_big` therefore
  reduces q-ary bases in 128-bit integers and lifts the others.
- **The final check could decide on an inaccurate R-factor.** Up to 0.2.0, it checked the
  conditions on an R-factor computed in double precision, whose rounding errors in column $`i`$
  are of order $`16 n \varepsilon \lVert\mathbf{b}_i\rVert`$, without estimating them. For bases
  whose vectors are far longer than their Gram–Schmidt norms, those errors exceed the margins of
  the conditions. A development version of latred that reduces q-ary bases with larger moduli
  returned such a basis of dimension 1024 with a 42-bit modulus as reduced, with
  $`|\mu_{ij}|`$ up to 0.5187 and a Lovász ratio of 0.9874, which FLINT's exact check confirmed
  is not $`\delta`$-LLL-reduced. Since 0.2.1 the final check estimates those errors and computes
  the R-factor in double-double precision when they may exceed $`2^{-20}`$ of a diagonal entry.
  latred 0.2.0 rejects such bases at the start, with its rank check, and on 357 q-ary bases near
  its limits it returned no wrong output.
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

- **Double precision.** The R-factor and the global steps use doubles, with double-double only
  where the fallbacks above use it, and fixed point only in 256-bit reductions and the last
  attempt of 128-bit ones, which bounds the lattices latred can reduce. [DPS25, Sec. 5.4] maps
  this region for BLASter on q-ary lattices.
  Outside it, latred returns a `Precision` or `Overflow` error rather than a wrong result. The
  segments compute in doubles throughout: with the fixed-point fallbacks they stop at
  coefficients beyond $`2^{53}`$ rather than fail, which costs iterations.
- **The final check is not a proof.** Its estimate of the R-factor's rounding errors (see
  [Precision and integer width](#precision-and-integer-width)) can be far too small on
  size-reduced bases, which are badly conditioned [DPS25, Sec. 2.2]: for latred's output of
  dimension 1024 with a 60-bit modulus, two double-double decompositions, one with the coordinates
  reversed, differed by 2.0 of a diagonal entry, where the estimate is about $`10^{-8}`$. Up to
  0.2.1, and in the development version before 0.2.2's changes, `--global size`
  (`GlobalStep::SizeReduction`) made the final check decide on such a basis. On S2 bases of
  dimension 256, the double-precision R-factors it accepted were off by twice their estimate
  ($`1.4 \cdot 10^{-7}`$ against $`7.1 \cdot 10^{-8}`$). On larger moduli they were off by up to
  $`2.9 \cdot 10^{-3}`$ of a diagonal entry against an estimate of $`5.3 \cdot 10^{-7}`$ in double
  precision, and by $`2.3 \cdot 10^{-3}`$ against $`3.9 \cdot 10^{-8}`$ in double-double (q-ary
  bases of dimension 512 with 50- and 60-bit moduli), and by $`4 \cdot 10^{-4}`$ against
  $`5 \cdot 10^{-8}`$ on an NTRU-like basis of dimension 256 with a 62-bit modulus. Since 0.2.2 a
  Seysen step comes first there: on the same S2 bases the estimate was then 1000 to 2300 times
  above the error, as in the default mode, where the final check always decides on a
  Seysen-reduced basis. A Lovász ratio within the estimated error of $`\delta`$ is checked again
  in double-double, where it is decided as computed. `latred verify` and FLINT check the outputs
  independently.
- **Integer width.** The reduction itself runs in 64-bit, 128-bit or 256-bit integers, the last
  only in the second pass of the lifting and in the last attempt. `reduce_big` takes entries of
  any size, but a basis whose reduction needs entries beyond 256 bits fails. `reduce` returns
  64-bit entries only.
- **Speed of 256-bit reductions.** Their fixed-point decompositions cost far more than
  double-double ones: 20 to 25 times at 260 bits on bases of dimension 128 and 256, and the
  precision needed reached 540 to 790 bits in a reduction of dimension 256 with the first pass's
  columns. Kernels of fixed width and fewer decompositions cut the time of these reductions by
  42% and 47% in latred 0.3.2, on the NTRU-like bases of S4 with 128-bit moduli at dimensions 128
  and 256. NTRU-like bases of dimension 512 with 128-bit moduli were not reduced: with 4 threads,
  latred 0.3.2 failed after 1.0 to 4.7 hours when its 256-bit reduction failed too. Reusing the
  R-factor that Seysen's step leaves, instead of decomposing the basis again, was twice as fast on
  these bases of dimension 256 in a development version, but that R-factor is updated in double
  precision, far below the precision these reductions need, and with it the q-ary bases of
  dimension 1024 with 63- and 64-bit moduli failed again.
- **Large coefficients.** A global step with a 128-bit transformation takes coefficients up to
  $`2^{100}`$ ($`2^{120}`$ in 256-bit reductions), but the entries of that transformation compose them, as
  $`\mathbf{W}_{12} = \mathbf{W}_{11} \mathbf{U}_{12}'`$ in Seysen's reduction [DPS25, Alg. 1], and
  can exceed 128 bits where two large coefficients meet, even when the vectors they produce are
  short. Such a step fails with an `Overflow` error, and the fallbacks above take over: a chain
  $`\mathbf{b}_i = B \mathbf{e}_{i-1} + \mathbf{e}_i`$ with $`B = 2^{70} + 3`$, whose reduction
  needs coefficients of about $`2^{140}`$, is reduced since latred 0.3.1 (0.3.0 failed on it).
  Applying the reductions of the tree level by level would avoid the overflow, but has not been
  needed on the bases tried. The transformation of that chain, its inverse, has entries
  $`B^{n-1}`$, beyond the 256-bit integers of the reduction from dimension 5 on. Where a reduction
  after the lifting (see [Entries of any size](#entries-of-any-size)) would need a transformation
  wider than its integers like this, it reduces the basis without one and solves for the
  transformation afterwards, exactly and modulo primes, so the chain is reduced with its
  transformation from dimension 5 on as well, which latred 0.3.2 could do only without one. More
  precision does not
  reduce the coefficients: in a development version that computes Seysen's step in double-double,
  they still reached $`2^{62.7}`$, $`2^{64.0}`$ and $`2^{65.1}`$ on the NTRU-like bases of
  dimension 512 with 62-bit moduli.
- **Larger moduli in higher dimensions.** The segment reductions and Seysen's step compute in
  double precision even when the R-factor comes from a double-double QR decomposition. q-ary
  bases of dimension 1024 were reduced up to 60-bit moduli by latred 0.3.0. At 61 and 62 bits the
  iterations stopped making progress. At 63 and 64 bits the reduction got to the final check,
  whose estimate of the rounding errors of a double-double R-factor exceeded its tolerance of
  $`2^{-20}`$ of a diagonal entry, and the last attempt of latred 0.3.2 reduces these. At 61 and
  62 bits that attempt stops making progress too, after 331 and 347 iterations, so these bases
  fail after 17 minutes with 8 threads instead of 7. In a development version that reused the
  R-factor of Seysen's step (see above), the vectors grew beyond 128 bits in that attempt, and its
  continuation in 256-bit integers stalled as well. A development version that computes Seysen's
  step in double-double got no further: 61 bits still stalled, and 62 bits failed at the final
  check too. latred 0.2.1 reduced them up to 31 bits. q-ary bases of dimension 2048 were reduced
  up to 54-bit moduli, the largest tried, and by 0.2.1 up to 32 bits.
- **Lifting.** A lifting step shortens the scaled columns by about $`k/2 - \lg n`$ bits for a width
  of $`k`$ bits, so it gains less as the dimension grows. Scrambled bases of dimension 256 with
  128-bit entries needed the fallbacks described above. One of dimension 512 (`latticegen u 512
  16` scrambled to 128-bit entries) was reduced in 9.3 s with 4 threads, as by latred 0.3.0, and
  larger ones have not been tried.
  q-ary bases with moduli of up to 120 bits are not lifted (see [Issues found](#issues-found)).
  Larger moduli are, which failed from dimension 512 on when tried on q-ary bases with 42- to
  62-bit moduli. With the second pass, the bases of `latred gen qary` with 127-bit moduli were
  reduced up to dimension 512, the largest tried, in 248 s with 4 threads at that dimension, and
  those with 200- and 250-bit moduli at dimensions 128 and 64. Larger dimensions and moduli
  have not been tried.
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

[SMSV14] Saruchi, I. Morel, D. Stehlé, G. Villard. LLL Reducing with the Most Significant Bits.
ISSAC 2014, pages 367–374. https://doi.org/10.1145/2608628.2608645
