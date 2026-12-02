//! The global steps on the whole R-factor: Seysen's reduction \[DPS25, Alg. 1\] and size reduction
//! with matrix operations \[DPS25, App. A\].
//!
//! Both run without recursion over the same tree of intervals as BLASter's
//! `src/blaster/size_reduction.py`. The R-factor is a column-major [`Mat`]. The transformation
//! $`\mathbf{W}`$ is an upper unitriangular $`n \times n`$ integer matrix stored column by
//! column, so that column $`c`$, the coefficients of the new basis vector $`c`$, is contiguous.
//! Both functions overwrite every entry of $`\mathbf{W}`$ above the diagonal and leave the
//! others, which the caller sets to the identity once.

use faer::reborrow::{Reborrow, ReborrowMut};
use std::collections::HashMap;

use faer::{Accum, Mat, MatMut, MatRef, Par};
use rayon::prelude::*;

use super::dense::{matmul, solve_upper};
use crate::intmul::{self, fits, max_abs, overflow};
use crate::{Error, Result};

/// $`2^{53}`$: integers up to this size are exact in a double. The 64-bit reduction bounds the
/// rounding coefficients and the entries of $`\mathbf{W}`$ that enter floating-point products by
/// it.
pub(crate) const EXACT: f64 = 9_007_199_254_740_992.0;

/// $`2^{62}`$: the bound of the 128-bit reduction. Doubles of at least $`2^{52}`$ are integers,
/// so its larger rounding coefficients are still integers, stored exactly in 64 bits, and
/// $`\mathbf{W}`$ stays unimodular. Its products in doubles and the R-factor after the step are
/// then approximate, which only weakens the step: every iteration starts with a new QR
/// decomposition of the exact basis, and the final check computes its own.
pub(crate) const WIDE: f64 = 4_611_686_018_427_387_904.0;

/// $`2^{100}`$: the bound of a global step with a 128-bit transformation (see [`Coef`]), far
/// below $`2^{127}`$ so that the coefficients times the entries of the basis vectors they apply to
/// can still fit in 128 bits.
pub(crate) const WIDER: f64 = 1_267_650_600_228_229_401_496_703_205_376.0;

/// $`2^{120}`$: the bound of a global step with a 128-bit transformation in a reduction with
/// 256-bit integers, whose products with the entries are checked.
pub(crate) const WIDEST: f64 = 1_329_227_995_784_915_872_903_807_060_280_344_576.0;

/// The name of a bound in messages.
fn bound_name(bound: f64) -> String {
    if bound == EXACT {
        "the exact range of doubles".into()
    } else {
        format!("2^{}", bound.log2().round())
    }
}

/// The entries of the transformation $`\mathbf{W}`$ of a global step: 64-bit integers, or
/// 128-bit ones for the steps of a 128-bit reduction whose coefficients exceed [`WIDE`].
pub(crate) trait Coef: Copy + Send + Sync + Default + PartialEq + 'static {
    /// The rounded coefficient `u`, an integer within the bound of the step.
    fn from_f64(u: f64) -> Self;
    fn to_f64(self) -> f64;
    /// `out` = `a` · `b` for the row-major matrices `a` (m × k) and `b` (k × p), exactly. Fails
    /// with [`Error::Overflow`] when an entry of the product does not fit.
    fn mul(a: &[Self], b: &[Self], m: usize, k: usize, p: usize, out: &mut [Self]) -> Result<()>;
}

impl Coef for i64 {
    fn from_f64(u: f64) -> i64 {
        u as i64
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
    fn mul(a: &[i64], b: &[i64], m: usize, k: usize, p: usize, out: &mut [i64]) -> Result<()> {
        intmul::mul(a, b, m, k, p, out)
    }
}

impl Coef for i128 {
    fn from_f64(u: f64) -> i128 {
        u as i128
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
    /// With checked 128-bit arithmetic, row by row in parallel: these products are rare, and
    /// their entries too large for the digit products of [`intmul`].
    fn mul(a: &[i128], b: &[i128], _: usize, k: usize, p: usize, out: &mut [i128]) -> Result<()> {
        out.par_chunks_mut(p)
            .zip(a.par_chunks(k))
            .try_for_each(|(row, arow)| {
                row.fill(0);
                for (t, &x) in arow.iter().enumerate() {
                    if x == 0 {
                        continue;
                    }
                    for (o, &y) in row.iter_mut().zip(&b[t * p..(t + 1) * p]) {
                        *o = x
                            .checked_mul(y)
                            .and_then(|v| o.checked_add(v))
                            .ok_or_else(|| {
                                intmul::overflow128("an entry of the global transformation")
                            })?;
                    }
                }
                Ok(())
            })
    }
}

/// The intervals of the iterative reductions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Ranges {
    /// Indices $`i`$ such that $`i + 1`$ is reduced with respect to $`i`$.
    pub base: Vec<usize>,
    /// Triples $`(i, j, k)`$ such that $`[j, k)`$ is reduced with respect to $`[i, j)`$, children
    /// before their parents.
    pub ranges: Vec<(usize, usize, usize)>,
}

/// The intervals for order `n`, as BLASter's `__reduction_ranges`: level $`t`$ of the tree splits
/// $`[0, n)`$ at $`\lfloor n c / 2^t \rfloor`$. Every pair $`i < j`$ is either a base case with
/// $`j = i + 1`$ or lies across exactly one triple, $`i \in [u, v)`$ and $`j \in [v, w)`$.
pub(crate) fn reduction_ranges(n: usize) -> Ranges {
    let (mut shift, mut parts) = (1u32, 1usize);
    let (mut base, mut ranges) = (Vec::new(), Vec::new());
    while parts < n {
        let (mut left_bound, mut left) = (0usize, 0usize);
        for _ in 0..parts {
            let right_bound = left_bound + 2 * n;
            let mid = (left_bound + n) >> shift;
            let right = right_bound >> shift;
            if right > left + 1 {
                if right == left + 2 {
                    base.push(left);
                } else {
                    ranges.push((left, mid, right));
                }
            }
            left_bound = right_bound;
            left = right;
        }
        parts *= 2;
        shift += 1;
    }
    ranges.reverse();
    Ranges { base, ranges }
}

/// For Babai's nearest plane on order `m`: at index $`j`$, the triple $`(i, j, k)`$ whose
/// reduction is propagated once the coefficients of $`[j, k)`$ are known, or `None` when $`j`$
/// only propagates to $`j - 1`$.
fn babai_ranges(m: usize) -> Vec<Option<(usize, usize)>> {
    let mut around = vec![None; m];
    for (i, j, k) in reduction_ranges(m).ranges {
        around[j] = Some((i, k));
    }
    around
}

/// Rounds a coefficient half to even, as NumPy's `rint` and Python's `round` do, and checks
/// that it is exact as a double.
#[inline]
fn round_coefficient(x: f64, bound: f64) -> Result<f64> {
    let y = x.round_ties_even();
    if y.is_finite() && y.abs() <= bound {
        Ok(y)
    } else {
        Err(Error::Precision(format!(
            "a rounding coefficient of the global step is {x:e}, beyond {}",
            bound_name(bound)
        )))
    }
}

/// The block of `w` with rows `r0..r0 + nr` and columns `c0..c0 + nc`, as doubles, with entries
/// at most `bound`, where `w` stores columns from `base` on, each of length `n`, column-major.
#[allow(clippy::too_many_arguments)]
fn block_to_f64<T: Coef>(
    w: &[T],
    n: usize,
    r0: usize,
    base: usize,
    nr: usize,
    nc: usize,
    c0: usize,
    bound: f64,
) -> Result<Mat<f64>> {
    let col = |b: usize| &w[(c0 + b - base) * n + r0..(c0 + b - base) * n + r0 + nr];
    if (0..nc).any(|b| col(b).iter().any(|x| x.to_f64().abs() > bound)) {
        return Err(Error::Precision(format!(
            "an entry of the global transformation exceeds {}",
            if bound == EXACT {
                "2^53".into()
            } else {
                bound_name(bound)
            }
        )));
    }
    Ok(Mat::from_fn(nr, nc, |a, b| col(b)[a].to_f64()))
}

/// Writes the integers `x` into the block of `w` with rows from `r0` and columns from `c0`.
fn store_block(w: &mut [i64], n: usize, r0: usize, c0: usize, x: MatRef<'_, f64>) {
    for b in 0..x.ncols() {
        let col = &mut w[(c0 + b) * n + r0..(c0 + b) * n + r0 + x.nrows()];
        for (a, v) in col.iter_mut().enumerate() {
            *v = x[(a, b)] as i64;
        }
    }
}

/// The base cases: $`\mathbf{b}_{i+1} \gets \mathbf{b}_{i+1} - \lfloor R_{i,i+1} / R_{ii} \rceil
/// \mathbf{b}_i`$, where the columns of `w` are `n` apart.
fn base_cases(
    r: &mut MatMut<'_, f64>,
    w: &mut [i64],
    n: usize,
    base: &[usize],
    bound: f64,
) -> Result<()> {
    for &i in base {
        let u = round_coefficient(-(r[(i, i + 1)] / r[(i, i)]), bound)?;
        w[(i + 1) * n + i] = u as i64;
        r[(i, i + 1)] += r[(i, i)] * u;
    }
    Ok(())
}

/// $`\mathbf{W}_{12} \gets \mathbf{W}_{11} \mathbf{W}_{12}`$ in place, for the blocks of the
/// triple $`(i, j, k)`$, column by column and with overflow checks.
fn mul_w11_in_place(w: &mut [i64], n: usize, i: usize, j: usize, k: usize) -> Result<()> {
    let m = j - i;
    if m < 2 {
        return Ok(());
    }
    let (left, right) = w.split_at_mut(j * n);
    let left = &*left;
    let u_col = |t: usize| &left[(i + t) * n + i..(i + t) * n + i + t];
    let u_max = (1..m).map(|t| max_abs(u_col(t))).max().unwrap_or(0);
    if u_max == 0 {
        return Ok(());
    }
    right[..(k - j) * n].par_chunks_mut(n).try_for_each(|col| {
        let y = &mut col[i..j];
        let y_max = max_abs(y);
        if y_max == 0 {
            return Ok(());
        }
        // Step t adds column t of W11 times the old y_t to y_0, ..., y_{t-1}, which keeps every
        // partial sum below y_max + (m - 1) u_max y_max.
        let exact = fits(u_max, y_max, m, y_max);
        for t in 1..m {
            let yt = y[t];
            if yt == 0 {
                continue;
            }
            let (head, _) = y.split_at_mut(t);
            if exact {
                for (a, &b) in head.iter_mut().zip(u_col(t)) {
                    *a = a.wrapping_add(b.wrapping_mul(yt));
                }
            } else {
                for (a, &b) in head.iter_mut().zip(u_col(t)) {
                    *a = b
                        .checked_mul(yt)
                        .and_then(|p| a.checked_add(p))
                        .ok_or_else(|| overflow("an entry of the global transformation"))?;
                }
            }
        }
        Ok(())
    })
}

/// Seysen-reduces the R-factor `r` in place \[DPS25, Alg. 1\] and writes the transformation into
/// `w`, so that the new `r` is the old one times $`\mathbf{W}`$.
///
/// `r` is $`m \times m`$, possibly a diagonal block of a larger R-factor, `ranges` are those of
/// order $`m`$, and `w` holds the block's transformation from its first entry on, with columns
/// `stride` entries apart, so that entry $`(i, j)`$ of the block is `w[j * stride + i]`.
///
/// It recurses over the same tree of intervals as BLASter's iterative version. The two halves of
/// an interval are reduced in parallel, and the step that combines them runs in parallel over
/// blocks of columns, each block with sequential products and solves.
pub(crate) fn seysen<T: Coef>(
    r: MatMut<'_, f64>,
    w: &mut [T],
    stride: usize,
    ranges: &Ranges,
    par: Par,
    bound: f64,
) -> Result<()> {
    let m = r.nrows();
    let mids: HashMap<(usize, usize), usize> =
        ranges.ranges.iter().map(|&(i, j, k)| ((i, k), j)).collect();
    seysen_node(r, w, stride, 0, m, &mids, par, bound)
}

/// Intervals at least this long reduce their two halves in parallel.
const PARALLEL_SPAN: usize = 64;

/// Seysen's reduction of the interval $`[i, k)`$: `r` is its diagonal block of the R-factor and
/// `w` holds columns $`i, \dots, k - 1`$ of $`\mathbf{W}`$, each of length $`n`$.
#[allow(clippy::too_many_arguments)]
fn seysen_node<T: Coef>(
    mut r: MatMut<'_, f64>,
    w: &mut [T],
    n: usize,
    i: usize,
    k: usize,
    mids: &HashMap<(usize, usize), usize>,
    par: Par,
    bound: f64,
) -> Result<()> {
    let m = k - i;
    if m < 2 {
        return Ok(());
    }
    if m == 2 {
        let u = round_coefficient(-(r[(0, 1)] / r[(0, 0)]), bound)?;
        w[n + i] = T::from_f64(u);
        r[(0, 1)] += r[(0, 0)] * u;
        return Ok(());
    }
    let j = mids[&(i, k)];
    let m1 = j - i;
    let (mut r11, r12, _, mut r22) = r.rb_mut().split_at_mut(m1, m1);
    let (w1, w2) = w.split_at_mut(m1 * n);
    if m >= PARALLEL_SPAN {
        let (a, b) = rayon::join(
            || seysen_node(r11.rb_mut(), &mut *w1, n, i, j, mids, par, bound),
            || seysen_node(r22.rb_mut(), &mut *w2, n, j, k, mids, par, bound),
        );
        a?;
        b?;
    } else {
        seysen_node(r11.rb_mut(), &mut *w1, n, i, j, mids, par, bound)?;
        seysen_node(r22.rb_mut(), &mut *w2, n, j, k, mids, par, bound)?;
    }
    combine(r11.rb(), r12, w1, w2, n, (i, j, k), par, bound)
}

/// The combination step of Seysen's reduction for the interval $`[i, k)`$ split at $`j`$, with
/// both halves reduced: $`\mathbf{S}_{12}' = \mathbf{R}_{12}\mathbf{W}_{22}`$,
/// $`\mathbf{U}_{12}' = \lfloor -\mathbf{S}_{11}^{-1}\mathbf{S}_{12}' \rceil`$,
/// $`\mathbf{R}_{12} \gets \mathbf{S}_{12}' + \mathbf{S}_{11}\mathbf{U}_{12}'`$ and
/// $`\mathbf{W}_{12} \gets \mathbf{W}_{11}\mathbf{U}_{12}'`$, column block by column block.
#[allow(clippy::too_many_arguments)]
fn combine<T: Coef>(
    s11: MatRef<'_, f64>,
    r12: MatMut<'_, f64>,
    w1: &[T],
    w2: &mut [T],
    n: usize,
    (i, j, k): (usize, usize, usize),
    par: Par,
    bound: f64,
) -> Result<()> {
    let (m1, m2) = (j - i, k - j);
    let cs = m2.div_ceil(2 * rayon::current_num_threads()).max(16);
    // S12' = R12 W22, where W22 is upper unitriangular, so that the columns c0.. of the product
    // need only the rows up to c0 + nc of W22. Where those columns of W22 are those of the
    // identity, which becomes common as the basis converges, S12' is R12.
    let mut s12 = Mat::<f64>::zeros(m1, m2);
    {
        let (r12, w2) = (r12.rb(), &*w2);
        s12.par_col_chunks_mut(cs)
            .enumerate()
            .try_for_each(|(blk, mut sc)| {
                let (c0, nc) = (blk * cs, sc.ncols());
                let identity = (c0..c0 + nc).all(|c| {
                    w2[c * n + j..c * n + j + c]
                        .iter()
                        .all(|&x| x == T::default())
                });
                if identity {
                    sc.copy_from(r12.submatrix(0, c0, m1, nc));
                } else {
                    let u22 = block_to_f64(w2, n, j, 0, c0 + nc, nc, c0, bound)?;
                    matmul(
                        sc.rb_mut(),
                        Accum::Replace,
                        r12.submatrix(0, 0, m1, c0 + nc),
                        u22.as_ref(),
                        1.0,
                        par,
                    );
                }
                Ok::<(), Error>(())
            })?;
    }
    // U12' = round(-S11^-1 S12') and R12 = S12' + S11 U12', column block by column block, with
    // U12' stored column by column, that is (U12')^T row by row. Only the nonzero columns of U12'
    // enter the product.
    let mut xt = vec![T::default(); m2 * m1];
    r12.par_col_chunks_mut(cs)
        .zip(s12.par_col_chunks(cs))
        .zip(xt.par_chunks_mut(cs * m1))
        .try_for_each(|((mut rc, sc), xc)| {
            let nc = rc.ncols();
            let mut x = sc.to_owned();
            solve_upper(s11, x.as_mut(), par);
            let mut nonzero = Vec::new();
            for b in 0..nc {
                let mut any = false;
                for a in 0..m1 {
                    let u = round_coefficient(-x[(a, b)], bound)?;
                    x[(a, b)] = u;
                    xc[b * m1 + a] = T::from_f64(u);
                    any |= u != 0.0;
                }
                if any {
                    nonzero.push(b);
                }
            }
            rc.copy_from(sc);
            if !nonzero.is_empty() {
                let xs = Mat::from_fn(m1, nonzero.len(), |a, q| x[(a, nonzero[q])]);
                let mut prod = Mat::<f64>::zeros(m1, nonzero.len());
                matmul(prod.as_mut(), Accum::Replace, s11, xs.as_ref(), 1.0, par);
                for (q, &b) in nonzero.iter().enumerate() {
                    for a in 0..m1 {
                        rc[(a, b)] += prod[(a, q)];
                    }
                }
            }
            Ok::<(), Error>(())
        })?;
    // W12 = W11 U12' exactly, as the row-major product (W12)^T = (U12')^T W11^T, where W11 stored
    // column by column is W11^T row by row, over the nonzero columns of U12' only.
    let nonzero: Vec<usize> = (0..m2)
        .filter(|&b| xt[b * m1..(b + 1) * m1].iter().any(|&x| x != T::default()))
        .collect();
    let mut out = vec![T::default(); nonzero.len() * m1];
    if !nonzero.is_empty() {
        let w11: Vec<T> = (0..m1)
            .flat_map(|c| w1[c * n + i..c * n + j].iter().copied())
            .collect();
        let xs: Vec<T> = nonzero
            .iter()
            .flat_map(|&b| xt[b * m1..(b + 1) * m1].iter().copied())
            .collect();
        T::mul(&xs, &w11, nonzero.len(), m1, m1, &mut out)?;
    }
    let mut slot = vec![usize::MAX; m2];
    for (q, &b) in nonzero.iter().enumerate() {
        slot[b] = q;
    }
    w2.par_chunks_mut(n)
        .zip(slot.par_iter())
        .for_each(|(col, &q)| {
            if q == usize::MAX {
                col[i..j].fill(T::default());
            } else {
                col[i..j].copy_from_slice(&out[q * m1..(q + 1) * m1]);
            }
        });
    Ok(())
}

/// Size-reduces the R-factor `r` in place \[DPS25, App. A\] and writes the transformation into
/// `w`, so that afterwards $`|R_{ij}| \le |R_{ii}|/2`$ up to rounding for all $`i < j`$. The
/// arguments are as for [`seysen`].
pub(crate) fn size_reduce(
    mut r: MatMut<'_, f64>,
    w: &mut [i64],
    n: usize,
    ranges: &Ranges,
    par: Par,
    bound: f64,
) -> Result<()> {
    base_cases(&mut r, w, n, &ranges.base, bound)?;
    for &(i, j, k) in &ranges.ranges {
        let (m1, m2) = (j - i, k - j);
        // T = R12 U22.
        let u22 = block_to_f64(w, n, j, 0, m2, m2, j, bound)?;
        let mut t = Mat::<f64>::zeros(m1, m2);
        matmul(
            t.as_mut(),
            Accum::Replace,
            r.rb().submatrix(i, j, m1, m2),
            u22.as_ref(),
            1.0,
            par,
        );
        // U12', S12 = NearestPlane(S11, T).
        let mut u12 = Mat::<f64>::zeros(m1, m2);
        nearest_plane(
            r.rb().submatrix(i, i, m1, m1),
            t.as_mut(),
            u12.as_mut(),
            par,
            bound,
        )?;
        r.rb_mut().submatrix_mut(i, j, m1, m2).copy_from(t.as_ref());
        // U12 = U11 U12'.
        store_block(w, n, i, j, u12.as_ref());
        mul_w11_in_place(w, n, i, j, k)?;
    }
    Ok(())
}

/// Size-reduces the R-factor `r` column by column, each column with Babai's nearest plane
/// algorithm against the R-factor as given, all columns in parallel, and writes the coefficients
/// into `w` (arguments as for [`seysen`]). Returns a bound on the error of the new
/// $`R_{ij} / R_{ii}`$, from its rounding and from `r_err`, a bound on the errors of the entries
/// of `r` relative to the diagonal entry of their row.
///
/// Unlike [`size_reduce`], whose recursion applies coefficients relative to already reduced blocks
/// to the R-factor in double precision while it composes the transformation exactly, every
/// intermediate value here is a partial sum of the new R-factor $`\mathbf{R}\mathbf{W}`$, so the
/// result stays consistent with $`\mathbf{W}`$. With $`\rho_i = \max_k |R_{ik}| / R_{ii}`$ and
/// the coefficients $`u`$ of column $`j`$, the error of entry $`(i, j)`$ relative to $`R_{ii}`$
/// is below $`m \varepsilon \rho_i (1 + \sum |u|)`$. The errors of `r` add up to `r_err`
/// $`(1 + \sum |u|)`$ to it, since the new column is the old one plus $`\sum u_k`$ times column
/// $`k`$. The returned bound is the largest sum of the two.
pub(crate) fn size_reduce_columns(
    mut r: MatMut<'_, f64>,
    w: &mut [i64],
    stride: usize,
    bound: f64,
    r_err: f64,
) -> Result<f64> {
    let m = r.nrows();
    if m < 2 {
        return Ok(r_err);
    }
    let r0 = r.rb().to_owned();
    let rho: Vec<f64> = (0..m)
        .map(|i| (i..m).map(|k| r0[(i, k)].abs()).fold(0.0, f64::max) / r0[(i, i)])
        .collect();
    let rho_max = rho.iter().copied().fold(0.0, f64::max);
    // Column j of the result, its coefficients, and 1 + the sum of their absolute values.
    let cols: Vec<(Vec<f64>, Vec<i64>, f64)> = (1..m)
        .into_par_iter()
        .map(|j| {
            let mut t = r0.col_as_slice(j)[..j].to_vec();
            let mut u = vec![0i64; j];
            let mut total = 1.0f64;
            for i in (0..j).rev() {
                let y = round_coefficient(-(t[i] / r0[(i, i)]), bound)?;
                if y != 0.0 {
                    for (a, &x) in t[..=i].iter_mut().zip(&r0.col_as_slice(i)[..=i]) {
                        *a += y * x;
                    }
                    u[i] = y as i64;
                    total += y.abs();
                }
            }
            Ok((t, u, total))
        })
        .collect::<Result<_>>()?;
    let mut bound = 0.0f64;
    for (q, (t, u, total)) in cols.into_iter().enumerate() {
        let j = q + 1;
        r.rb_mut()
            .col_mut(j)
            .subrows_mut(0, j)
            .iter_mut()
            .zip(&t)
            .for_each(|(x, &y)| *x = y);
        w[j * stride..j * stride + j].copy_from_slice(&u);
        bound = bound.max((m as f64 * f64::EPSILON * rho_max + r_err) * total);
    }
    Ok(bound)
}

/// Babai's nearest plane algorithm on all columns of `t` at once \[DPS25, Alg. 6\], iteratively:
/// writes integer coefficients into `u` such that $`\mathbf{T} + \mathbf{R}\mathbf{U}`$ is in
/// the fundamental domain, $`|(\mathbf{T} + \mathbf{R}\mathbf{U})_{ij}| \le |R_{ii}|/2`$, and
/// replaces `t` by it.
fn nearest_plane(
    rr: MatRef<'_, f64>,
    mut t: MatMut<'_, f64>,
    mut u: MatMut<'_, f64>,
    par: Par,
    bound: f64,
) -> Result<()> {
    let (m, p) = (rr.nrows(), t.ncols());
    let around = babai_ranges(m);
    for jj in (0..m).rev() {
        // Coordinate jj of every target is final once the coefficients after jj are applied.
        let rjj = rr[(jj, jj)];
        let inv = 1.0 / rjj;
        for c in 0..p {
            let y = round_coefficient(-(inv * t[(jj, c)]), bound)?;
            u[(jj, c)] = y;
            t[(jj, c)] += rjj * y;
        }
        if jj == 0 {
            break;
        }
        match around[jj] {
            None => {
                let rj = rr[(jj - 1, jj)];
                for c in 0..p {
                    t[(jj - 1, c)] += rj * u[(jj, c)];
                }
            }
            Some((ii, kk)) => matmul(
                t.rb_mut().submatrix_mut(ii, 0, jj - ii, p),
                Accum::Add,
                rr.submatrix(ii, jj, jj - ii, kk - jj),
                u.rb().submatrix(jj, 0, kk - jj, p),
                1.0,
                par,
            ),
        }
    }
    Ok(())
}

/// The smallest Lovász ratio $`(R_{i,i+1}^2 + R_{i+1,i+1}^2) / R_{ii}^2`$ minus `delta`, over
/// every $`i`$: nonnegative exactly when [`is_weakly_reduced`] holds, up to rounding.
pub(crate) fn lovasz_margin(r: MatRef<'_, f64>, delta: f64) -> f64 {
    (0..r.nrows().saturating_sub(1))
        .map(|i| {
            let (a, b, c) = (r[(i, i)], r[(i, i + 1)], r[(i + 1, i + 1)]);
            (b * b + c * c) / (a * a) - delta
        })
        .fold(f64::INFINITY, f64::min)
}

/// Whether the R-factor satisfies Lovász' condition $`\delta R_{ii}^2 \le R_{i,i+1}^2 +
/// R_{i+1,i+1}^2`$ at every $`i`$, Equation (1) of \[DPS25\].
pub(crate) fn is_weakly_reduced(r: MatRef<'_, f64>, delta: f64) -> bool {
    (0..r.nrows().saturating_sub(1)).all(|i| {
        let (a, b, c) = (r[(i, i)], r[(i, i + 1)], r[(i + 1, i + 1)]);
        delta * a * a <= b * b + c * c
    })
}

/// The largest $`|R_{ij} / R_{ii}| = |\mu_{ji}|`$ over $`i < j`$.
pub(crate) fn max_mu(r: MatRef<'_, f64>) -> f64 {
    let n = r.nrows();
    let inv: Vec<f64> = (0..n).map(|i| 1.0 / r[(i, i)].abs()).collect();
    let mut m = 0.0f64;
    for j in 1..n {
        for (i, &s) in inv.iter().enumerate().take(j) {
            m = m.max((r[(i, j)] * s).abs());
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_cover_every_pair_once() {
        for n in 1..200 {
            let rg = reduction_ranges(n);
            let mut count = vec![0u32; n * n];
            for &i in &rg.base {
                count[i * n + i + 1] += 1;
            }
            for &(u, v, w) in &rg.ranges {
                assert!(
                    u < v && v < w && w <= n,
                    "n = {n}: bad triple ({u}, {v}, {w})"
                );
                for i in u..v {
                    for j in v..w {
                        count[i * n + j] += 1;
                    }
                }
            }
            for i in 0..n {
                for j in i + 1..n {
                    assert_eq!(count[i * n + j], 1, "n = {n}: pair ({i}, {j})");
                }
            }
            // Children come before their parents.
            for (pos, &(u, _, w)) in rg.ranges.iter().enumerate() {
                for &(u2, _, w2) in &rg.ranges[pos + 1..] {
                    assert!(
                        !(u <= u2 && w2 <= w && (u, w) != (u2, w2)),
                        "n = {n}: order"
                    );
                }
            }
        }
    }

    #[test]
    fn small_ranges_match_blaster() {
        // From BLASter's __reduction_ranges(n) in Python.
        assert_eq!(
            reduction_ranges(4),
            Ranges {
                base: vec![0, 2],
                ranges: vec![(0, 2, 4)]
            }
        );
        assert_eq!(
            reduction_ranges(5),
            Ranges {
                base: vec![0, 3],
                ranges: vec![(2, 3, 5), (0, 2, 5)]
            }
        );
        assert_eq!(
            reduction_ranges(7),
            Ranges {
                base: vec![1, 3, 5],
                ranges: vec![(3, 5, 7), (0, 1, 3), (0, 3, 7)]
            }
        );
        assert_eq!(
            reduction_ranges(12),
            Ranges {
                base: vec![1, 4, 7, 10],
                ranges: vec![
                    (9, 10, 12),
                    (6, 7, 9),
                    (3, 4, 6),
                    (0, 1, 3),
                    (6, 9, 12),
                    (0, 3, 6),
                    (0, 6, 12)
                ]
            }
        );
    }

    /// The R-factor of a reduced q-ary basis mixed by a random unimodular transformation with
    /// small coefficients, as the global steps see them during a reduction.
    fn random_r(n: usize, seed: u64) -> Mat<f64> {
        let mut b = crate::generate::qary(n, n / 2, 1009, seed).unwrap();
        b.reverse_rows();
        let b = crate::lll::reduce(&b, &crate::lll::Params::default())
            .unwrap()
            .basis;
        let (b, _) = crate::generate::scramble(&b, 3 * n, 3, seed).unwrap();
        let mut r = Mat::zeros(n, n);
        super::super::qr::Qr::new(n, n, Par::Seq)
            .r_factor(b.as_slice(), &mut r)
            .unwrap();
        r
    }

    fn check_transform(r0: &Mat<f64>, r: &Mat<f64>, w: &[i64]) {
        let n = r0.nrows();
        for j in 0..n {
            assert_eq!(w[j * n + j], 1);
            assert!(
                w[j * n + j + 1..(j + 1) * n].iter().all(|&x| x == 0),
                "W not upper triangular"
            );
            for i in 0..=j {
                // (R0 W)_ij = sum_l R0_il W_lj.
                let s: f64 = (i..=j).map(|l| r0[(i, l)] * w[j * n + l] as f64).sum();
                let scale: f64 = (i..=j)
                    .map(|l| (r0[(i, l)] * w[j * n + l] as f64).abs())
                    .sum();
                assert!(
                    (s - r[(i, j)]).abs() <= 1e-9 * (1.0 + scale),
                    "R W mismatch at ({i}, {j})"
                );
            }
        }
    }

    #[test]
    fn size_reduction_bounds_every_coefficient() {
        for (n, seed) in [(2, 1), (7, 2), (40, 3), (100, 4)] {
            let r0 = random_r(n, seed);
            let mut r = r0.clone();
            let mut w = vec![0i64; n * n];
            for i in 0..n {
                w[i * n + i] = 1;
            }
            size_reduce(r.as_mut(), &mut w, n, &reduction_ranges(n), Par::Seq, EXACT).unwrap();
            check_transform(&r0, &r, &w);
            assert!(
                max_mu(r.as_ref()) <= 0.5 + 1e-9,
                "n = {n}: {}",
                max_mu(r.as_ref())
            );
            for i in 0..n {
                assert_eq!(r[(i, i)], r0[(i, i)]);
            }
        }
    }

    /// With a 128-bit transformation, Seysen's reduction computes the same transformation and
    /// R-factor as with a 64-bit one, and it takes coefficients beyond 2^62, which fail with a
    /// 64-bit one.
    #[test]
    fn seysen_reduction_with_a_wide_transformation() {
        for (n, seed) in [(9, 6), (64, 7), (100, 8)] {
            let r0 = random_r(n, seed);
            let rg = reduction_ranges(n);
            let (mut r1, mut r2) = (r0.clone(), r0.clone());
            let mut w1 = vec![0i64; n * n];
            let mut w2 = vec![0i128; n * n];
            for i in 0..n {
                w1[i * n + i] = 1;
                w2[i * n + i] = 1;
            }
            seysen(r1.as_mut(), &mut w1, n, &rg, Par::Seq, WIDE).unwrap();
            seysen(r2.as_mut(), &mut w2, n, &rg, Par::Seq, WIDER).unwrap();
            assert!(w1.iter().zip(&w2).all(|(&a, &b)| a as i128 == b), "n = {n}");
            assert_eq!(r1, r2, "n = {n}");
        }
        // Basis vectors up to 2^70 along the first Gram-Schmidt vector, of length 1.
        let n = 4;
        let mut r0 = Mat::<f64>::identity(n, n);
        r0[(0, 1)] = 2f64.powi(70);
        r0[(0, 2)] = -3.0 * 2f64.powi(68);
        r0[(0, 3)] = 2f64.powi(66) + 4.0;
        r0[(1, 3)] = 3.0;
        let rg = reduction_ranges(n);
        let mut w1 = vec![0i64; n * n];
        let mut w2 = vec![0i128; n * n];
        for i in 0..n {
            w1[i * n + i] = 1;
            w2[i * n + i] = 1;
        }
        let mut r = r0.clone();
        assert!(matches!(
            seysen(r.as_mut(), &mut w1, n, &rg, Par::Seq, WIDE),
            Err(Error::Precision(_))
        ));
        let mut r = r0.clone();
        seysen(r.as_mut(), &mut w2, n, &rg, Par::Seq, WIDER).unwrap();
        assert!(max_mu(r.as_ref()) <= 0.5, "{}", max_mu(r.as_ref()));
        assert_eq!(w2[n], -(1i128 << 70));
    }

    #[test]
    fn seysen_reduction_satisfies_its_definition() {
        for (n, seed) in [(2, 5), (9, 6), (64, 7), (100, 8)] {
            let r0 = random_r(n, seed);
            let mut r = r0.clone();
            let mut w = vec![0i64; n * n];
            for i in 0..n {
                w[i * n + i] = 1;
            }
            let rg = reduction_ranges(n);
            seysen(r.as_mut(), &mut w, n, &rg, Par::Seq, EXACT).unwrap();
            check_transform(&r0, &r, &w);
            // [DPS25, Def. 1]: |(R11^-1 R12)_ab| <= 1/2 for every triple, and the base cases are
            // size-reduced. With Remark 2, the superdiagonal is size-reduced.
            for &(i, j, k) in &rg.ranges {
                let mut x = r.as_ref().submatrix(i, j, j - i, k - j).to_owned();
                faer::linalg::triangular_solve::solve_upper_triangular_in_place(
                    r.as_ref().submatrix(i, i, j - i, j - i),
                    x.as_mut(),
                    Par::Seq,
                );
                for b in 0..k - j {
                    for a in 0..j - i {
                        assert!(
                            x[(a, b)].abs() <= 0.5 + 1e-6,
                            "n = {n}, ({i}, {j}, {k}): {}",
                            x[(a, b)]
                        );
                    }
                }
            }
            for i in 0..n - 1 {
                assert!(
                    r[(i, i + 1)].abs() <= 0.5 * r[(i, i)] + 1e-9,
                    "superdiagonal at {i}"
                );
            }
        }
    }

    #[test]
    #[ignore = "writes the ranges for n < 300 to RANGES_OUT, to compare with BLASter's Python"]
    fn dump_ranges() {
        let all: Vec<String> = (1..300)
            .map(|n| {
                let r = reduction_ranges(n);
                format!("({:?}, {:?})", r.base, r.ranges)
            })
            .collect();
        std::fs::write(
            std::env::var("RANGES_OUT").unwrap(),
            format!("[{}]", all.join(", ")),
        )
        .unwrap();
    }
}
