//! The R-factor of the global basis by a Householder QR decomposition in double precision.
//!
//! Large bases use faer's blocked QR decomposition. faer estimates the rank, though: it treats a
//! column whose new diagonal entry is below about $`16 (d - k) \varepsilon`$ times the norm of
//! the previous columns as dependent and leaves it out. In the middle of a reduction, the basis
//! vectors can be long compared with their smallest Gram–Schmidt norms. The R-factor then has
//! large relative errors in its small diagonal entries, but BLASter's iterations need these
//! approximate values, as LAPACK computes them, and not zeros. When faer reports a rank below
//! $`n`$, the decomposition is therefore repeated with latred's own implementation of LAPACK's
//! `dgeqrf`: each panel of [`BLOCK`] columns is factored column by column, and its reflectors are
//! applied to the remaining columns at once in the compact WY form
//! $`\mathbf{I} - \mathbf{V}\mathbf{T}\mathbf{V}^T`$. Small bases use that implementation
//! directly, which avoids faer's fixed costs, see [`dense`](super::dense).

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::qr::no_pivoting::factor::{
    qr_in_place, qr_in_place_scratch, recommended_block_size,
};
use faer::reborrow::{Reborrow, ReborrowMut};
use faer::{Accum, Mat, Par};

use super::dense::matmul;
use crate::{Error, Result};

/// The panel width.
const BLOCK: usize = 32;
/// The largest rank decomposed without faer.
const SMALL_N: usize = 128;

/// faer's buffers.
struct FaerQr {
    /// The block Householder coefficients.
    h: Mat<f64>,
    mem: MemBuffer,
}

/// The buffers of repeated QR decompositions of $`n \times d`$ bases.
pub(crate) struct Qr {
    n: usize,
    d: usize,
    /// The basis as a $`d \times n`$ column-major matrix: column $`j`$ is basis vector $`j`$.
    a: Mat<f64>,
    faer: Option<FaerQr>,
    par: Par,
}

/// The Householder reflector $`\mathbf{I} - \tau \mathbf{v}\mathbf{v}^T`$ with $`v_0 = 1`$ that
/// maps `x` to $`\beta \mathbf{e}_1`$, as LAPACK's `dlarfg`: writes $`\beta`$ into `x[0]` and
/// $`v_1, v_2, \dots`$ into the rest of `x`, and returns $`\tau`$.
fn householder(x: &mut [f64]) -> f64 {
    let alpha = x[0];
    let xnorm = x[1..].iter().map(|v| v * v).sum::<f64>().sqrt();
    if xnorm == 0.0 {
        return 0.0;
    }
    let beta = -alpha.signum() * alpha.hypot(xnorm);
    let scale = 1.0 / (alpha - beta);
    for v in &mut x[1..] {
        *v *= scale;
    }
    x[0] = beta;
    (beta - alpha) / beta
}

/// Applies $`\mathbf{I} - \tau \mathbf{v}\mathbf{v}^T`$, with $`v_0 = 1`$ and the rest of
/// $`\mathbf{v}`$ in `v[1..]`, to `y`.
fn reflect(v: &[f64], tau: f64, y: &mut [f64]) {
    let s = tau * (y[0] + v[1..].iter().zip(&y[1..]).map(|(a, b)| a * b).sum::<f64>());
    y[0] -= s;
    for (b, &a) in y[1..].iter_mut().zip(&v[1..]) {
        *b -= s * a;
    }
}

impl Qr {
    /// Buffers for bases of `n` vectors in dimension `d`, with $`n \le d`$.
    pub fn new(n: usize, d: usize, par: Par) -> Self {
        let faer = (n > SMALL_N).then(|| {
            let block = recommended_block_size::<f64>(d, n);
            FaerQr {
                h: Mat::zeros(block, n.min(d)),
                mem: MemBuffer::new(qr_in_place_scratch::<f64>(
                    d,
                    n,
                    block,
                    par,
                    Default::default(),
                )),
            }
        });
        Qr {
            n,
            d,
            a: Mat::zeros(d, n),
            faer,
            par,
        }
    }

    fn load(&mut self, basis: &[i64]) {
        let d = self.d;
        for j in 0..self.n {
            let col = self.a.col_as_slice_mut(j);
            for (x, &y) in col.iter_mut().zip(&basis[j * d..(j + 1) * d]) {
                *x = y as f64;
            }
        }
    }

    /// Writes the R-factor of the basis whose rows are `basis` (row-major $`n \times d`$) into
    /// the $`n \times n`$ matrix `r`, with a nonnegative diagonal and zeros below it.
    pub fn r_factor(&mut self, basis: &[i64], r: &mut Mat<f64>) -> Result<()> {
        let n = self.n;
        self.load(basis);
        let full_rank = match &mut self.faer {
            Some(f) => {
                let info = qr_in_place(
                    self.a.as_mut(),
                    f.h.as_mut(),
                    self.par,
                    MemStack::new(&mut f.mem),
                    Default::default(),
                );
                info.rank == n.min(self.d)
            }
            None => false,
        };
        if !full_rank {
            if self.faer.is_some() {
                self.load(basis);
            }
            self.factor();
        }
        for j in 0..n {
            let src = &self.a.col_as_slice(j)[..=j];
            if !src.iter().all(|x| x.is_finite()) {
                return Err(Error::Precision(
                    "non-finite value in the QR decomposition".into(),
                ));
            }
            let dst = r.col_as_slice_mut(j);
            dst[..=j].copy_from_slice(src);
            dst[j + 1..].fill(0.0);
        }
        for i in 0..n {
            if r[(i, i)] < 0.0 {
                for j in i..n {
                    r[(i, j)] = -r[(i, j)];
                }
            }
        }
        Ok(())
    }

    /// Overwrites `a` with its R-factor on and above the diagonal, and with the Householder
    /// vectors below it.
    fn factor(&mut self) {
        let (n, d, par) = (self.n, self.d, self.par);
        let mut tau = [0.0; BLOCK];
        let mut v = vec![0.0; d];
        for j0 in (0..n).step_by(BLOCK) {
            let jb = BLOCK.min(n - j0);
            // Factor the panel column by column.
            for (k, t) in tau.iter_mut().enumerate().take(jb) {
                let c = j0 + k;
                let col = &mut self.a.col_as_slice_mut(c)[c..];
                *t = householder(col);
                if *t == 0.0 {
                    continue;
                }
                let m = d - c;
                v[..m].copy_from_slice(col);
                for c2 in c + 1..j0 + jb {
                    reflect(&v[..m], *t, &mut self.a.col_as_slice_mut(c2)[c..]);
                }
            }
            let rest = n - j0 - jb;
            if rest == 0 {
                continue;
            }
            // V, unit lower trapezoidal, and T with H_0 H_1 ... = I - V T V^T (LAPACK's dlarft).
            let m = d - j0;
            let mut vd = Mat::<f64>::zeros(m, jb);
            for k in 0..jb {
                let src = &self.a.col_as_slice(j0 + k)[j0 + k..];
                let dst = &mut vd.col_as_slice_mut(k)[k..];
                dst[0] = 1.0;
                dst[1..].copy_from_slice(&src[1..]);
            }
            let mut t = Mat::<f64>::zeros(jb, jb);
            for i in 0..jb {
                t[(i, i)] = tau[i];
                if i == 0 || tau[i] == 0.0 {
                    continue;
                }
                // z = V[:, ..i]^T v_i, then T[..i, i] = -tau_i T[..i, ..i] z.
                let vi = vd.col_as_slice(i);
                let z: Vec<f64> = (0..i)
                    .map(|l| {
                        let vl = vd.col_as_slice(l);
                        vl[i..].iter().zip(&vi[i..]).map(|(a, b)| a * b).sum()
                    })
                    .collect();
                for row in 0..i {
                    let s: f64 = (row..i).map(|l| t[(row, l)] * z[l]).sum();
                    t[(row, i)] = -tau[i] * s;
                }
            }
            // C <- (I - V T V^T)^T C = C - V T^T (V^T C) for the remaining columns.
            let mut c = self.a.as_mut().submatrix_mut(j0, j0 + jb, m, rest);
            let mut w = Mat::<f64>::zeros(jb, rest);
            matmul(w.as_mut(), Accum::Replace, vd.transpose(), c.rb(), 1.0, par);
            let mut w2 = Mat::<f64>::zeros(jb, rest);
            matmul(
                w2.as_mut(),
                Accum::Replace,
                t.transpose(),
                w.as_ref(),
                1.0,
                par,
            );
            matmul(c.rb_mut(), Accum::Add, vd.as_ref(), w2.as_ref(), -1.0, par);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The R-factor reproduces the Gram matrix of the basis.
    #[test]
    fn r_factor_matches_the_gram_matrix() {
        let mut rng = crate::rng::Rng::new(5);
        for (n, d) in [
            (1, 1),
            (2, 3),
            (5, 5),
            (31, 40),
            (33, 33),
            (70, 90),
            (100, 100),
            (150, 170),
        ] {
            let basis: Vec<i64> = (0..n * d).map(|_| rng.range_i64(-1000, 1000)).collect();
            let mut qr = Qr::new(n, d, Par::Seq);
            let mut r = Mat::zeros(n, n);
            qr.r_factor(&basis, &mut r).unwrap();
            for i in 0..n {
                assert!(r[(i, i)] > 0.0);
                for j in 0..n {
                    let g: f64 = (0..d)
                        .map(|k| (basis[i * d + k] * basis[j * d + k]) as f64)
                        .sum();
                    let rr: f64 = (0..=i.min(j)).map(|k| r[(k, i)] * r[(k, j)]).sum();
                    assert!(
                        (g - rr).abs() <= 1e-9 * (1.0 + g.abs()),
                        "({n}, {d}) at ({i}, {j})"
                    );
                }
            }
        }
    }

    /// A basis with a vector that is a huge multiple of another plus a unit vector, so that its
    /// Gram–Schmidt norm, at most 1, is below faer's rank threshold: faer leaves the column out,
    /// and the fallback still gives a positive norm.
    #[test]
    fn nearly_dependent_vectors_keep_a_positive_norm() {
        let (n, k) = (150, 75);
        let mut rng = crate::rng::Rng::new(9);
        let mut basis: Vec<i64> = (0..n * n).map(|_| rng.range_i64(-100, 100)).collect();
        for j in 0..n {
            basis[k * n + j] = (1 << 40) * basis[(k - 1) * n + j];
        }
        basis[k * n] += 1;
        let mut a = Mat::from_fn(n, n, |i, j| basis[j * n + i] as f64);
        let block = recommended_block_size::<f64>(n, n);
        let mut h = Mat::zeros(block, n);
        let mut mem = MemBuffer::new(qr_in_place_scratch::<f64>(
            n,
            n,
            block,
            Par::Seq,
            Default::default(),
        ));
        let info = qr_in_place(
            a.as_mut(),
            h.as_mut(),
            Par::Seq,
            MemStack::new(&mut mem),
            Default::default(),
        );
        assert!(info.rank < n, "faer kept the column");
        let mut qr = Qr::new(n, n, Par::Seq);
        let mut r = Mat::zeros(n, n);
        qr.r_factor(&basis, &mut r).unwrap();
        assert!((0..n).all(|i| r[(i, i)] > 0.0));
    }
}
