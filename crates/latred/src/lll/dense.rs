//! Dense products and triangular solves in double precision: plain loops for small matrices,
//! faer's routines for large ones.
//!
//! The first call of faer's matrix product reads the cache sizes of every CPU from
//! `/sys/devices/system/cpu` on Linux, which took about 70 ms on a 128-core machine, and its
//! dispatch has a fixed cost per call. Small reductions therefore never call it.

use faer::linalg::triangular_solve::solve_upper_triangular_in_place;
use faer::{Accum, Mat, MatMut, MatRef, Par};

/// The work, in multiply-adds, up to which the plain loops are used: $`64^3`$.
const SMALL: usize = 64 * 64 * 64;

/// `dst` = `lhs` · `rhs` times `alpha`, added to `dst` with [`Accum::Add`].
pub(crate) fn matmul(
    dst: MatMut<'_, f64>,
    accum: Accum,
    lhs: MatRef<'_, f64>,
    rhs: MatRef<'_, f64>,
    alpha: f64,
    par: Par,
) {
    let (m, k, n) = (lhs.nrows(), lhs.ncols(), rhs.ncols());
    if m * k * n > SMALL {
        faer::linalg::matmul::matmul(dst, accum, lhs, rhs, alpha, par);
        return;
    }
    // Column-major copies, so that the inner loop runs over contiguous columns.
    let a = Mat::from_fn(m, k, |i, j| lhs[(i, j)]);
    let mut out = Mat::<f64>::zeros(m, n);
    for j in 0..n {
        let o = out.col_as_slice_mut(j);
        for l in 0..k {
            let b = alpha * rhs[(l, j)];
            if b != 0.0 {
                for (x, &y) in o.iter_mut().zip(a.col_as_slice(l)) {
                    *x += y * b;
                }
            }
        }
    }
    let mut dst = dst;
    for j in 0..n {
        for i in 0..m {
            let v = out[(i, j)];
            dst[(i, j)] = match accum {
                Accum::Replace => v,
                Accum::Add => dst[(i, j)] + v,
            };
        }
    }
}

/// Solves $`\mathbf{U}\mathbf{X} = \mathbf{B}`$ in place of $`\mathbf{B}`$ for the upper
/// triangular `u`.
pub(crate) fn solve_upper(u: MatRef<'_, f64>, b: MatMut<'_, f64>, par: Par) {
    let (m, n) = (u.nrows(), b.ncols());
    if m * m * n / 2 > SMALL {
        solve_upper_triangular_in_place(u, b, par);
        return;
    }
    let uc = Mat::from_fn(m, m, |i, j| u[(i, j)]);
    let mut b = b;
    let mut x = vec![0.0; m];
    for c in 0..n {
        for (i, v) in x.iter_mut().enumerate() {
            *v = b[(i, c)];
        }
        for j in (0..m).rev() {
            x[j] /= uc[(j, j)];
            let xj = x[j];
            for (v, &w) in x[..j].iter_mut().zip(&uc.col_as_slice(j)[..j]) {
                *v -= xj * w;
            }
        }
        for (i, &v) in x.iter().enumerate() {
            b[(i, c)] = v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_and_large_paths_agree() {
        let mut rng = crate::rng::Rng::new(3);
        let mut rand =
            |r: usize, c: usize| Mat::from_fn(r, c, |_, _| rng.range_i64(-1000, 1000) as f64 / 7.0);
        for (m, k, n) in [
            (1, 1, 1),
            (5, 3, 7),
            (40, 50, 30),
            (64, 64, 64),
            (70, 80, 90),
        ] {
            let (a, b, c0) = (rand(m, k), rand(k, n), rand(m, n));
            for accum in [Accum::Replace, Accum::Add] {
                let mut x = c0.clone();
                matmul(x.as_mut(), accum, a.as_ref(), b.as_ref(), 0.5, Par::Seq);
                let mut y = c0.clone();
                faer::linalg::matmul::matmul(
                    y.as_mut(),
                    accum,
                    a.as_ref(),
                    b.as_ref(),
                    0.5,
                    Par::Seq,
                );
                for j in 0..n {
                    for i in 0..m {
                        assert!((x[(i, j)] - y[(i, j)]).abs() <= 1e-9 * (1.0 + y[(i, j)].abs()));
                    }
                }
            }
        }
        for (m, n) in [(1, 1), (7, 3), (60, 60), (90, 40)] {
            let u = Mat::from_fn(m, m, |i, j| {
                if i == j {
                    2.0 + (i % 5) as f64
                } else if i < j {
                    ((i * 7 + j * 3) % 11) as f64 / 11.0 - 0.5
                } else {
                    0.0
                }
            });
            let b = rand(m, n);
            let mut x = b.clone();
            solve_upper(u.as_ref(), x.as_mut(), Par::Seq);
            let mut y = b.clone();
            solve_upper_triangular_in_place(u.as_ref(), y.as_mut(), Par::Seq);
            for j in 0..n {
                for i in 0..m {
                    assert!((x[(i, j)] - y[(i, j)]).abs() <= 1e-9 * (1.0 + y[(i, j)].abs()));
                }
            }
        }
    }
}
