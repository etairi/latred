# Verifying reduction results

`latred verify`, and the function `latred::verify::verify` behind it, checks the result of a
lattice reduction independently of the code that produced it. For an input basis $`\mathbf{B}`$
and an output basis $`\mathbf{B}'`$, with basis vectors as rows, it answers two questions.

1. Do the two bases generate the same lattice? That is, is $`\mathbf{B}' = \mathbf{U}\mathbf{B}`$
   for an integer matrix $`\mathbf{U}`$ with $`\det \mathbf{U} = \pm 1`$?
2. How far does $`\mathbf{B}'`$ satisfy the LLL conditions?

It also reports the quality measures of `latred stats` for $`\mathbf{B}'`$. For a q-ary input
reduced by fplll:

```sh
latred gen qary 40 20 1009 --seed 1 > in.lat
fplll in.lat > out.lat
latred verify --input in.lat --output out.lat --require lll
```

```json
{"lattice":{"det_u":-1,"verified":true,"via":"qary"},"lll":{"exact":true,"lll_reduced":true,"lovasz_index":19,"max_mu":0.5098034992630267,"min_lovasz":1.0010318523512138,"size_reduced":true,"weakly_reduced":true},"ok":true,"quality":{"log2_b1":6.035563562474155,"log2_det":199.57420918212713,"log_potential":4384.455825397273,"n":40,"rhf":1.0182947442725465,"slope":-0.05500647976804243}}
```

## Same lattice

### With the transformation

When the reduction returns $`\mathbf{U}`$, given with `--transform`, two checks run.

**The product.** Freivalds' test compares $`\mathbf{B}'\mathbf{x}`$ with
$`\mathbf{U}(\mathbf{B}\mathbf{x})`$ for a random vector $`\mathbf{x}`$ with entries uniform in
$`[0, 2^{32})`$, exactly, in 128-bit and big-integer arithmetic. For $`n \times d`$ bases, a trial
costs $`O(n^2 + nd)`$ operations instead of the $`O(n^2 d)`$ of the product. If
$`\mathbf{B}' \ne \mathbf{U}\mathbf{B}`$, some row $`\mathbf{m}`$ of the difference is nonzero, and
once the other entries of $`\mathbf{x}`$ are fixed, $`\langle \mathbf{m}, \mathbf{x} \rangle = 0`$
holds for at most one value of an entry $`x_j`$ with $`m_j \ne 0`$. A wrong product therefore
passes $`t`$ trials (`--trials`, 3 by default) with probability at most $`2^{-32t}`$.

**Unimodularity.** The determinant of $`\mathbf{U}`$ is computed modulo random primes $`p`$, drawn
independently and uniformly from the 50,697,537 primes in $`[2^{30}, 2^{31})`$. It must be
$`1 \bmod p`$ for all of them, or $`-1 \bmod p`$ for all of them. Let $`H = \prod_i \|\mathbf{u}_i\|`$
be the Hadamard bound of the rows of $`\mathbf{U}`$. If $`\det \mathbf{U} \ne \pm 1`$, the
integers $`\det \mathbf{U} \mp 1`$ are nonzero and at most $`H + 1`$ in absolute value, so each
has at most $`k = \lg(H + 1)/30`$ prime factors in that range. Such a matrix passes $`t`$ primes
(`--primes`, 4 by default) with probability at most

```math
2 \left( \frac{k}{50{,}697{,}537} \right)^t,
```

which is below $`10^{-18}`$ for $`t = 4`$ and a $`1024 \times 1024`$ matrix with entries below
$`2^{32}`$. A unimodular $`\mathbf{U}`$ always passes, and the report gives its determinant.

### Without the transformation

Without $`\mathbf{U}`$, as for the outputs of other tools in the benchmarks, the verifier
reconstructs $`\mathbf{U}`$ exactly for a q-ary input, as fplll's `latticegen q` writes it. Such a basis has $`k`$
rows $`q\,\mathbf{e}_j`$, for the q-columns $`j`$, and its other rows are
$`\mathbf{e}_i + \sum_j a_{ij} \mathbf{e}_j`$ for the identity columns $`i`$, in any order. Its
lattice is the set of the $`\mathbf{x} \in \mathbb{Z}^n`$ with
$`x_j \equiv \sum_i x_i a_{ij} \pmod q`$ for every q-column $`j`$. For an output row $`\mathbf{v}`$,
the row of $`\mathbf{U}`$ has the entry $`v_i`$ at the row of identity column $`i`$ and
$`(v_j - \sum_i v_i a_{ij})/q`$ at the row of q-column $`j`$. These divisions are exact if and only
if $`\mathbf{v}`$ lies in the lattice, and then $`\mathbf{U}\mathbf{B} = \mathbf{B}'`$ by
construction. The unimodularity check above follows.

For other inputs without a transformation, the lattice check reports `"verified": null`.

## LLL conditions

Let $`\mathbf{b}_1^*, \dots, \mathbf{b}_n^*`$ be the Gram–Schmidt vectors of $`\mathbf{B}'`$,
$`\mu_{ij}`$ its Gram–Schmidt coefficients, and

```math
L_k = \frac{\mu_{k,k-1}^2 \|\mathbf{b}_{k-1}^*\|^2 + \|\mathbf{b}_k^*\|^2}{\|\mathbf{b}_{k-1}^*\|^2},
\qquad 2 \le k \le n,
```

its Lovász ratios. The basis is

- **size-reduced** when $`|\mu_{ij}| \le \eta`$ for all $`i > j`$,
- **weakly reduced** when $`L_k \ge \delta`$ for all $`k`$, which is Lovász' condition,
- **$`\delta`$-LLL-reduced** when it is both.

The defaults are $`\delta = 0.99`$ and $`\eta = 0.51`$, as in fplll. A slack $`t`$
(`--tolerance`, $`10^{-9}`$ by default) absorbs the rounding of floating-point reductions:
Lovász' condition is accepted down to $`\delta (1 - t)`$ and size reduction up to $`\eta + t`$.

Up to rank 64 (`--exact-up-to`), the conditions are checked exactly, with the integers
$`d_i`$, the leading principal minors of the Gram matrix, and $`\lambda_{ij} = d_j \mu_{ij}`$.
Lovász' condition at $`k`$ becomes $`\delta\, d_{k-1}^2 \le d_k d_{k-2} + \lambda_{k,k-1}^2`$, with
$`d_0 = 1`$, and the thresholds are compared as exact fractions. Above that rank, the conditions
are evaluated on a Householder QR decomposition in double-double arithmetic, about 106 bits.

The double-double decomposition is repeated with the coordinates in the reverse order, which
gives the same R-factor in exact arithmetic but other rounding errors. Their largest difference,
relative to the diagonal entry of its row, is the report's error estimate (`error`), about the
error of the $`\mu_{ij}`$. The report is `certain` when `max_mu` is further than `error` from
$`\eta + t`$ and `min_lovasz` further than six times `error` from $`\delta (1 - t)`$, which bounds
the error of a Lovász ratio of about 1. The exact check is always certain. This is an estimate,
not a proof: two decompositions can share an error. On the outputs that FLINT had certified, it
gave $`2 \cdot 10^{-9}`$ for a q-ary basis of dimension 1024 with a 30-bit modulus, $`6 \cdot
10^{-13}`$ at dimension 512 with a 63-bit modulus, and 0.37 at dimension 1024 with a 52-bit
modulus, where the double-double check had reported violations.

The report gives the largest $`|\mu_{ij}|`$ (`max_mu`), the smallest Lovász ratio
(`min_lovasz`) and its index $`k`$ (`lovasz_index`), the three verdicts, `exact`, `error` and
`certain`. Some reductions can
return bases that are weakly reduced without being size-reduced in this sense, such as those that
use Seysen's reduction [Sey93, KEF21] in place of the classical size reduction. `--require`
chooses what the exit status asks for:

| `--require` | exit status 0 when |
|---|---|
| `lattice` (default) | the lattice check passes |
| `weak` | the lattice check passes and the output is certainly weakly reduced |
| `lll` | the lattice check passes and the output is certainly $`\delta`$-LLL-reduced |

Otherwise the exit status is 1, also when the lattice check is unknown. It is 2 on a usage error
or an input that cannot be processed, such as a malformed file, bases of different shapes or
linearly dependent rows.

## Checking with other libraries

`latred verify` shares no code with the reductions, but it is part of latred. The tools in
`tools/crosscheck` check latred's results with other libraries.

A lattice has many δ-LLL-reduced bases, and which one a reduction returns depends on the order of
its swaps and size reductions. latred, fplll, BLASter and flatter use different orders: on the
instance sets S1 and S2 of [benchmarking.md](benchmarking.md), none of the 170 bases that latred
returned equals the one that fplll, BLASter or flatter returned. The checks therefore compare what
does not depend on the order.

- **xcheck** (`tools/crosscheck/xcheck.c`) uses FLINT [FLINT] only. It certifies the LLL
  conditions with `fmpz_lll_is_reduced_d` and `fmpz_lll_is_reduced_mpfr`, which follow Villard's
  certification of the QR factor [Vil07]: they bound the rounding errors of a floating-point QR
  decomposition with directed rounding, and accept a basis only when the conditions hold despite
  them. With `--exact`, a basis that they cannot certify is decided exactly. xcheck also proves
  that the output generates the input's lattice. For a q-ary input, every output row satisfies the
  congruences that define the lattice and $`|\det \mathbf{B}'| = q^k`$ exactly, for $`q`$ of any
  size, and for a prime $`q`$ that fits in a machine word the reduced row echelon forms of both
  bases modulo $`q`$ are equal. For any other input, the Hermite normal forms of both bases are
  equal. With `--transform`, it checks that $`\mathbf{U}\mathbf{B} = \mathbf{B}'`$ and
  $`\det \mathbf{U} = \pm 1`$ exactly.
- **fplll's proved LLL as a fixpoint.** `fplll -a lll -m proved` runs the L² algorithm [NS09] at
  the precision for which its theorem guarantees the result, and changes a basis only where it
  finds $`|\mu_{ij}| > \eta`$ or Lovász' condition violated. A $`\delta`$-LLL-reduced output comes
  back unchanged, as integers.
- **One exact algorithm in two libraries.** `latred::reference`, the integral LLL of [Coh93] with
  $`\delta = 99/100`$ that the tests compare the fast reductions with, and NTL's exact LLL [NTL]
  implement the same algorithm. Their bases must be equal, up to exact ties
  $`\mu_{ij} = \pm 1/2`$ that they resolve differently and vectors that one of them negates.

```sh
cargo build --release -p latred-cli
tools/crosscheck/build.sh                     # xcheck, with FLINT 3
python3 tools/crosscheck/crosscheck.py families --dims 20,40,80 --seeds 0-1
python3 tools/crosscheck/crosscheck.py outputs --set S2 --dir latred-t8 --dims 512
python3 tools/crosscheck/crosscheck.py reference   # NTL, with SageMath
```

`families` reduces bases of seven families of fplll's `latticegen`: uniform, knapsack-like,
simultaneous Diophantine approximation, NTRU-like with either layout, q-ary with a prime modulus,
and lower triangular. It checks every output with xcheck and with fplll. `outputs` checks the
outputs of `tools/bench/run.py`, and `--lattice-only` restricts it to the lattice for tools that
do not return δ-LLL-reduced bases, such as flatter and BLASter. `reference` compares the two exact
LLLs on 90 bases of five families with 10 to 60 vectors. With its defaults, they returned the same
basis for 80, differed only at exact ties for 9 and by the sign of one vector for 1, and xcheck
certified all 180 of their bases. The CI runs `families` with 20 to 120 vectors on every push.

## Limitations

- **The randomized checks have a fixed default seed.** For a given `--seed`, the Freivalds and
  determinant checks are deterministic. Their error probabilities hold for results that do not
  depend on the seed, which covers bugs in a reduction, but not a basis crafted with knowledge of
  the seed. Another seed gives independent checks.
- **Above the exact rank, the LLL check is not a proof.** A basis within the rounding errors of
  the double-double computation of a threshold can be reported either way. A larger
  `--exact-up-to` gives an exact answer, at the cost of $`O(n^3)`$ operations on integers of
  $`O(n \log \|\mathbf{B}'\|)`$ bits, for the largest norm $`\|\mathbf{B}'\|`$ of a row.
- **Badly conditioned bases defeat the double-double check.** A size-reduced basis has a badly
  conditioned R-factor [DPS25, Sec. 2.2], and for q-ary bases of dimension 1024 with moduli of
  52 to 60 bits, the double-double QR decomposition of latred's outputs was far off: it reported
  Lovász ratios down to 0.08 and $`|\mu_{ij}|`$ up to 2.5, and a determinant $`2^{0.42}`$ times
  too large, for outputs that FLINT certified as reduced at 128-bit precision (see
  [Checking with other libraries](#checking-with-other-libraries)). Since the error estimate
  above, such reports are uncertain rather than false negatives, but an uncertain report decides
  nothing: the FLINT certificate is the one to rely on for such bases. Close to a threshold, the
  check is uncertain too: at dimension 1024 with a 48-bit modulus, a Lovász ratio 0.0001 above
  its bound with an error estimate of 0.002. latred's outputs for NTRU-like bases with 128-bit
  moduli, which keep a vector of about $`2^{122}`$ next to one of norm 8, get uncertain reports
  too (error estimates of several thousand), while FLINT certified all of those tried, of
  dimension 16 to 256.
- **Only q-ary inputs can be checked without the transformation**, for entries beyond 64 bits
  only with the transformation.
- **Integer width.** A reconstructed $`\mathbf{U}`$ must fit in 64 bits: if one does not, the
  lattice check fails, although the lattice may be the same.
- **Full rank.** The rows of both bases must be linearly independent.

## References

[Coh93] H. Cohen. A Course in Computational Algebraic Number Theory. Graduate Texts in Mathematics
138, Springer, 1993.

[DPS25] L. Ducas, L. N. Pulles, M. Stevens. Towards a Modern LLL Implementation. ASIACRYPT 2025.
https://eprint.iacr.org/2025/774

[FLINT] The FLINT team. FLINT: Fast Library for Number Theory, version 3. https://flintlib.org

[KEF21] P. Kirchner, T. Espitau, P.-A. Fouque. Towards Faster Polynomial-Time Lattice Reduction.
CRYPTO 2021. https://doi.org/10.1007/978-3-030-84245-1_26

[NS09] P. Q. Nguyen, D. Stehlé. An LLL Algorithm with Quadratic Complexity. SIAM Journal on
Computing 39(3), 2009.

[NTL] V. Shoup. NTL: A Library for doing Number Theory. https://libntl.org

[Sey93] M. Seysen. Simultaneous Reduction of a Lattice Basis and its Reciprocal Basis.
Combinatorica 13(3), 1993. https://doi.org/10.1007/BF01202355

[Vil07] G. Villard. Certification of the QR Factor R and of Lattice Basis Reducedness. ISSAC 2007,
pages 361–368.
