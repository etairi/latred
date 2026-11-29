//! The R-factor after the local step, computed from the R-factor that the segments were reduced on
//! and their transformations, instead of a new QR decomposition of the basis.
//!
//! In the column convention, the local step replaces the basis $`\mathbf{B} = \mathbf{Q}\mathbf{R}`$
//! by $`\mathbf{B}\mathbf{V}^T`$, where $`\mathbf{V}`$ is block diagonal with one block per
//! segment. The matrix $`\mathbf{R}\mathbf{V}^T`$ is block upper triangular with full diagonal
//! blocks. A QR decomposition $`\mathbf{G}_s \mathbf{T}_s`$ of each diagonal block, applied to its
//! block row, triangularizes it, so the new R-factor is $`\mathbf{G}^T\mathbf{R}\mathbf{V}^T`$ with
//! $`\mathbf{G}`$ block diagonal. This costs about $`3 n^2 \ell`$ flops, against
//! $`\tfrac{4}{3} n^3`$ for a QR decomposition of a square basis.
//!
//! It is also much more accurate. After the local step, the basis vectors are long compared with
//! their Gram–Schmidt norms, because the segments are reduced independently, and a Householder QR
//! decomposition of that basis in double precision has a relative error of order
//! $`\varepsilon \sum_i (\|\mathbf{b}_i\| / R_{ii}) |R_{ij}|`$ in $`R_{jj}`$. On q-ary bases of
//! dimension 512 and 1024 with a 30-bit modulus, compared with a decomposition in double-double
//! precision, this reached several times $`R_{jj}`$ itself. The products here have errors of order
//! $`\varepsilon`$ times the entries of $`\mathbf{V}`$ and of the previous R-factor, which the
//! global step keeps small.

use faer::MatMut;
use faer::reborrow::ReborrowMut;
use rayon::prelude::*;

use super::local::Segment;

/// $`2^{53}`$: integers up to this size are exact in a double.
const EXACT: u64 = 1 << 53;

/// Replaces `r`, the R-factor that the local step reduced its segments on, by the R-factor of the
/// basis after it. The segments start at `offset` and have `ell` vectors each, the last one fewer,
/// and the transformation of a changed segment maps its vectors to
/// $`\mathbf{b}_{a+i} \gets \sum_k v_{ik} \mathbf{b}_{a+k}`$.
///
/// Returns `false`, leaving `r` unchanged, when a transformation has an entry beyond $`2^{53}`$,
/// which doubles do not represent exactly. The caller then computes a QR decomposition instead.
pub(crate) fn propagate(
    mut r: MatMut<'_, f64>,
    segments: &[Segment],
    offset: usize,
    ell: usize,
) -> bool {
    let n = r.nrows();
    if segments
        .iter()
        .any(|s| s.changed && s.v.iter().any(|x| x.unsigned_abs() > EXACT))
    {
        return false;
    }
    // Columns: the columns of segment s, rows 0..a + w, become R V_s^T.
    r.rb_mut()
        .subcols_mut(offset, n - offset)
        .par_col_chunks_mut(ell)
        .zip(segments.par_iter())
        .enumerate()
        .for_each(|(s, (cols, seg))| {
            if !seg.changed {
                return;
            }
            let (a, w) = (offset + s * ell, seg.w);
            let mut cols = cols;
            // The old columns, rows 0..a + w, side by side.
            let len = a + w;
            let mut old = vec![0.0; len * w];
            for k in 0..w {
                old[k * len..(k + 1) * len].copy_from_slice(&col_slice(&mut cols, k)[..len]);
            }
            // Plain loops rather than faer's product, whose first call costs about 70 ms on a
            // machine with many cores, which latred avoids below dimension 129.
            for i in 0..w {
                let col = &mut col_slice(&mut cols, i)[..len];
                col.fill(0.0);
                for (k, &c) in seg.v[i * w..(i + 1) * w].iter().enumerate() {
                    if c == 0 {
                        continue;
                    }
                    let c = c as f64;
                    for (x, &y) in col.iter_mut().zip(&old[k * len..(k + 1) * len]) {
                        *x += c * y;
                    }
                }
            }
        });
    // Rows: a QR decomposition of each changed diagonal block, applied to its block row.
    r.subrows_mut(offset, n - offset)
        .par_row_chunks_mut(ell)
        .zip(segments.par_iter())
        .enumerate()
        .for_each(|(s, (rows, seg))| {
            if !seg.changed {
                return;
            }
            let a = offset + s * ell;
            triangularize(rows.subcols_mut(a, n - a));
        });
    true
}

/// Householder QR decomposition of the $`w \times w`$ block in the first columns of the
/// $`w \times m`$ matrix `x`, applied to all of its columns: afterwards the block is upper
/// triangular with a nonnegative diagonal, and the other columns are multiplied by the same
/// orthogonal matrix.
fn triangularize(mut x: MatMut<'_, f64>) {
    let (w, m) = (x.nrows(), x.ncols());
    debug_assert!(w <= m);
    // The reflectors I - tau v v^T with v_0 = 1, v stored in `vs` column by column.
    let mut vs = vec![0.0; w * w];
    let mut taus = vec![0.0; w];
    for k in 0..w {
        // Apply the earlier reflectors to column k, then compute reflector k from it.
        let col = col_slice(&mut x, k);
        for (l, &tau) in taus.iter().enumerate().take(k) {
            reflect(&vs[l * w + l..(l + 1) * w], tau, &mut col[l..]);
        }
        let (beta, tau) = householder(&mut col[k..]);
        taus[k] = tau;
        let v = &mut vs[k * w + k..(k + 1) * w];
        v[0] = 1.0;
        v[1..].copy_from_slice(&col[k + 1..]);
        col[k] = beta;
        col[k + 1..].fill(0.0);
    }
    // The other columns, one at a time, so that the reflectors stay in cache.
    for j in w..m {
        let col = col_slice(&mut x, j);
        for (l, &tau) in taus.iter().enumerate() {
            reflect(&vs[l * w + l..(l + 1) * w], tau, &mut col[l..]);
        }
    }
    // A nonnegative diagonal.
    for k in 0..w {
        if x[(k, k)] < 0.0 {
            for j in k..m {
                x[(k, j)] = -x[(k, j)];
            }
        }
    }
}

/// Column `j` of `x` as a slice. The rows of a column are contiguous in latred's column-major
/// matrices, also in the row blocks that [`propagate`] takes.
fn col_slice<'a>(x: &'a mut MatMut<'_, f64>, j: usize) -> &'a mut [f64] {
    x.rb_mut()
        .col_mut(j)
        .try_as_col_major_mut()
        .expect("contiguous columns")
        .as_slice_mut()
}

/// The Householder reflector $`\mathbf{I} - \tau \mathbf{v}\mathbf{v}^T`$ with $`v_0 = 1`$ that
/// maps `x` to $`\beta \mathbf{e}_1`$, as LAPACK's `dlarfg`: writes $`v_1, v_2, \dots`$ into the
/// rest of `x` and returns $`(\beta, \tau)`$, with $`\tau = 0`$ when `x` is already a multiple of
/// $`\mathbf{e}_1`$.
fn householder(x: &mut [f64]) -> (f64, f64) {
    let alpha = x[0];
    let xnorm = x[1..].iter().map(|t| t * t).sum::<f64>().sqrt();
    if xnorm == 0.0 {
        return (alpha, 0.0);
    }
    let beta = -alpha.signum() * alpha.hypot(xnorm);
    let scale = 1.0 / (alpha - beta);
    for t in &mut x[1..] {
        *t *= scale;
    }
    (beta, (beta - alpha) / beta)
}

/// Applies $`\mathbf{I} - \tau \mathbf{v}\mathbf{v}^T`$ to `y`, where `v` has $`v_0 = 1`$ and as
/// many entries as `y`.
#[inline]
fn reflect(v: &[f64], tau: f64, y: &mut [f64]) {
    if tau == 0.0 {
        return;
    }
    let s = tau * v.iter().zip(y.iter()).map(|(a, b)| a * b).sum::<f64>();
    for (b, &a) in y.iter_mut().zip(v) {
        *b -= s * a;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use faer::{Mat, Par};

    /// The R-factor of a random basis, propagated through random unimodular segment
    /// transformations, matches the QR decomposition of the transformed basis.
    #[test]
    fn propagated_r_matches_a_new_decomposition() {
        let mut rng = Rng::new(11);
        for (n, ell, offset) in [
            (7, 3, 0),
            (10, 4, 2),
            (64, 16, 8),
            (130, 32, 16),
            (100, 64, 0),
        ] {
            let d = n + 3;
            let basis: Vec<i64> = (0..n * d).map(|_| rng.range_i64(-50, 50)).collect();
            let mut r = Mat::zeros(n, n);
            super::super::qr::Qr::new(n, d, Par::Seq)
                .r_factor(&basis, &mut r)
                .unwrap();
            let count = (n - offset).div_ceil(ell);
            let mut segments: Vec<Segment> = (0..count).map(|_| Segment::default()).collect();
            let mut new_basis = basis.clone();
            for (s, seg) in segments.iter_mut().enumerate() {
                let a = offset + s * ell;
                let w = ell.min(n - a);
                seg.w = w;
                seg.changed = s % 3 != 1;
                // A unimodular w x w matrix: a product of random elementary row operations.
                let mut v = vec![0i64; w * w];
                for i in 0..w {
                    v[i * w + i] = 1;
                }
                if seg.changed {
                    for _ in 0..3 * w {
                        let i = rng.range_i64(0, w as i64 - 1) as usize;
                        let k = rng.range_i64(0, w as i64 - 1) as usize;
                        if i != k {
                            let c = rng.range_i64(-2, 2);
                            for j in 0..w {
                                v[i * w + j] += c * v[k * w + j];
                            }
                        }
                    }
                    if w >= 2 {
                        // Swap the first two rows.
                        for j in 0..w {
                            v.swap(j, w + j);
                        }
                    }
                }
                for i in 0..w {
                    for col in 0..d {
                        new_basis[(a + i) * d + col] = (0..w)
                            .map(|k| v[i * w + k] * basis[(a + k) * d + col])
                            .sum();
                    }
                }
                seg.v = v;
            }
            assert!(propagate(r.as_mut(), &segments, offset, ell));
            let mut fresh = Mat::zeros(n, n);
            super::super::qr::Qr::new(n, d, Par::Seq)
                .r_factor(&new_basis, &mut fresh)
                .unwrap();
            for j in 0..n {
                for i in 0..n {
                    let scale = 1.0 + fresh[(i, i)].abs() + fresh[(i, j)].abs();
                    assert!(
                        (r[(i, j)] - fresh[(i, j)]).abs() <= 1e-9 * scale,
                        "n = {n}, ({i}, {j}): {} against {}",
                        r[(i, j)],
                        fresh[(i, j)]
                    );
                }
            }
        }
    }
}
