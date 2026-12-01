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
//! $`\mathbf{I} - \mathbf{V}\mathbf{T}\mathbf{V}^T`$, in parallel over blocks of columns. Small
//! bases use that implementation directly, which avoids faer's fixed costs (see
//! [`dense`](super::dense)), and so do large ones on several threads, where its coarse-grained
//! parallelism makes it faster than faer's sequential decomposition.

use crate::dd::Dd;
use crate::intmul::Int;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::qr::no_pivoting::factor::{
    qr_in_place, qr_in_place_scratch, recommended_block_size,
};
use faer::reborrow::{Reborrow, ReborrowMut};
use faer::{Accum, Mat, MatMut, Par};
use rayon::prelude::*;

use super::dense::matmul;
use crate::{Error, Result};

/// The panel width.
const BLOCK: usize = 32;
/// The largest number of vectors decomposed without faer.
const SMALL_N: usize = 128;
/// The smallest number of vectors from which latred's own decomposition runs in parallel instead
/// of faer's: with 8 threads on the server, 1.1 times faster than faer on one thread at 512, 1.8
/// times at 1024 and 2.7 times at 2048, and slower below 512. Both bounds apply to the whole basis,
/// also when a head is skipped: choosing by the size of the decomposed block instead made the
/// decompositions at dimension 512 slower (0.93 s against 0.79 s per reduction, server).
const OWN_PAR_N: usize = 512;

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
    let xnorm = dot(&x[1..], &x[1..]).sqrt();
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

/// The dot product, with eight partial sums so that the compiler vectorizes it.
#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    let mut acc = [0.0; 8];
    for (x, y) in ca.iter().zip(cb) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    let tail: f64 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    acc.iter().sum::<f64>() + tail
}

/// Applies $`\mathbf{I} - \tau \mathbf{v}\mathbf{v}^T`$, with $`v_0 = 1`$ and the rest of
/// $`\mathbf{v}`$ in `v[1..]`, to `y`.
fn reflect(v: &[f64], tau: f64, y: &mut [f64]) {
    let s = tau * (y[0] + dot(&v[1..], &y[1..]));
    y[0] -= s;
    for (b, &a) in y[1..].iter_mut().zip(&v[1..]) {
        *b -= s * a;
    }
}

/// $`\mathbf{C} \gets (\mathbf{I} - \mathbf{V}\mathbf{T}\mathbf{V}^T)^T \mathbf{C} = \mathbf{C} -
/// \mathbf{V}\mathbf{T}^T(\mathbf{V}^T\mathbf{C})`$, with sequential products.
fn apply_wy(mut c: MatMut<'_, f64>, vd: &Mat<f64>, t: &Mat<f64>, par: Par) {
    let (jb, nc) = (vd.ncols(), c.ncols());
    let mut w = Mat::<f64>::zeros(jb, nc);
    matmul(w.as_mut(), Accum::Replace, vd.transpose(), c.rb(), 1.0, par);
    let mut w2 = Mat::<f64>::zeros(jb, nc);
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

impl Qr {
    /// Buffers for bases of `n` vectors in dimension `d`, with $`n \le d`$.
    pub fn new(n: usize, d: usize, par: Par) -> Self {
        let own = n <= SMALL_N || (n >= OWN_PAR_N && rayon::current_num_threads() > 1);
        let faer = (!own).then(|| {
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

    /// Loads basis vectors `from..` into the columns of `a`.
    fn load<I: Int>(&mut self, basis: &[I], from: usize) {
        let d = self.d;
        for j in from..self.n {
            let col = self.a.col_as_slice_mut(j);
            for (x, &y) in col.iter_mut().zip(&basis[j * d..(j + 1) * d]) {
                *x = y.to_f64();
            }
        }
    }

    /// Writes the R-factor of the basis whose rows are `basis` (row-major $`n \times d`$) into
    /// the $`n \times n`$ matrix `r`, with a nonnegative diagonal and zeros below it.
    #[cfg(test)]
    pub fn r_factor(&mut self, basis: &[i64], r: &mut Mat<f64>) -> Result<()> {
        self.r_factor_skip(basis, 0, r)
    }

    /// [`r_factor`](Self::r_factor) for a basis whose first `skip` vectors are
    /// $`c_i \mathbf{e}_i`$ with $`c_i \ne 0`$: their Gram–Schmidt vectors are the coordinate
    /// vectors, so the R-factor is $`|c_i|`$ on their diagonal and the coordinates of the later
    /// vectors, signed like $`c_i`$, in their rows, and only the trailing block, the later
    /// vectors without their first `skip` coordinates, is decomposed.
    pub fn r_factor_skip<I: Int>(
        &mut self,
        basis: &[I],
        skip: usize,
        r: &mut Mat<f64>,
    ) -> Result<()> {
        let (n, d) = (self.n, self.d);
        if skip >= n {
            return self.extract(basis, n, r);
        }
        self.load(basis, skip);
        let full_rank = match &mut self.faer {
            Some(f) => {
                let info = qr_in_place(
                    self.a
                        .as_mut()
                        .submatrix_mut(skip, skip, d - skip, n - skip),
                    f.h.as_mut().subcols_mut(0, (n - skip).min(d - skip)),
                    self.par,
                    MemStack::new(&mut f.mem),
                    Default::default(),
                );
                info.rank == (n - skip).min(d - skip)
            }
            None => false,
        };
        if !full_rank {
            if self.faer.is_some() {
                self.load(basis, skip);
            }
            self.factor_with(BLOCK, skip);
        }
        self.extract(basis, skip, r)
    }

    /// [`r_factor`](Self::r_factor) with latred's own decomposition only.
    #[cfg(test)]
    pub fn r_factor_own(&mut self, basis: &[i64], r: &mut Mat<f64>) -> Result<()> {
        self.load(basis, 0);
        self.factor_with(BLOCK, 0);
        self.extract(basis, 0, r)
    }

    /// [`r_factor_own`](Self::r_factor_own) with panels of `block` columns, for benchmarks.
    #[cfg(test)]
    pub fn r_factor_own_block(
        &mut self,
        basis: &[i64],
        r: &mut Mat<f64>,
        block: usize,
    ) -> Result<()> {
        self.load(basis, 0);
        self.factor_with(block, 0);
        self.extract(basis, 0, r)
    }

    /// Writes the R-factor into `r`, with a nonnegative diagonal and zeros below it: the first
    /// `skip` rows from `basis` (see [`r_factor_skip`](Self::r_factor_skip)), the others from
    /// the decomposition in `a`.
    fn extract<I: Int>(&self, basis: &[I], skip: usize, r: &mut Mat<f64>) -> Result<()> {
        let (n, d) = (self.n, self.d);
        for j in 0..n {
            let dst = r.col_as_slice_mut(j);
            if j < skip {
                dst.fill(0.0);
                dst[j] = basis[j * d + j].to_f64().abs();
                continue;
            }
            let src = &self.a.col_as_slice(j)[..=j];
            if !src[skip..].iter().all(|x| x.is_finite()) {
                return Err(Error::Precision(
                    "non-finite value in the QR decomposition".into(),
                ));
            }
            for (i, x) in dst[..skip].iter_mut().enumerate() {
                let c = basis[j * d + i].to_f64();
                *x = if basis[i * d + i].is_negative() {
                    -c
                } else {
                    c
                };
            }
            dst[skip..=j].copy_from_slice(&src[skip..]);
            dst[j + 1..].fill(0.0);
        }
        for i in skip..n {
            if r[(i, i)] < 0.0 {
                for j in i..n {
                    r[(i, j)] = -r[(i, j)];
                }
            }
        }
        Ok(())
    }

    /// Overwrites the trailing block of `a`, rows and columns from `skip` on, with its R-factor on
    /// and above the diagonal and with the Householder vectors below it, with panels of `block`
    /// columns. (Grouping panels into wider super-panels that update the columns after them in
    /// one pass did not help: with 8 threads, panels of 32 alone were as fast as any grouping up
    /// to n = 2048.)
    fn factor_with(&mut self, block: usize, skip: usize) {
        let (n, d, par) = (self.n, self.d, self.par);
        let mut tau = vec![0.0; block];
        let mut v = vec![0.0; d];
        for j0 in (skip..n).step_by(block) {
            let jb = block.min(n - j0);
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
                break;
            }
            // The remaining columns, in parallel over blocks of columns, each block with
            // sequential products.
            let (vd, t) = self.compact_wy(j0, jb, &tau[..jb]);
            let chunk = (rest / (2 * rayon::current_num_threads())).max(32);
            let c = self.a.as_mut().submatrix_mut(j0, j0 + jb, d - j0, rest);
            c.par_col_chunks_mut(chunk)
                .for_each(|cc| apply_wy(cc, &vd, &t, par));
        }
    }

    /// The unit lower trapezoidal $`\mathbf{V}`$ and the upper triangular $`\mathbf{T}`$ of the
    /// panel of `jb` columns from `j0`, with $`\mathbf{H}_0 \mathbf{H}_1 \cdots =
    /// \mathbf{I} - \mathbf{V}\mathbf{T}\mathbf{V}^T`$ (LAPACK's `dlarft`).
    fn compact_wy(&self, j0: usize, jb: usize, tau: &[f64]) -> (Mat<f64>, Mat<f64>) {
        let m = self.d - j0;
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
                .map(|l| dot(&vd.col_as_slice(l)[i..], &vi[i..]))
                .collect();
            for row in 0..i {
                let s: f64 = (row..i).map(|l| t[(row, l)] * z[l]).sum();
                t[(row, i)] = -tau[i] * s;
            }
        }
        (vd, t)
    }
}

/// The R-factor of the basis, row-major n × d, computed in double-double precision and rounded to
/// doubles, for when the decomposition in double precision is too inaccurate (see
/// [`error_bound`]): Householder reflections on the coordinates after the first `skip`, whose
/// rows are extracted exactly as in [`Qr::r_factor_skip`].
pub(crate) fn r_factor_dd<I: Int>(
    basis: &[I],
    n: usize,
    d: usize,
    skip: usize,
    r: &mut Mat<f64>,
) -> Result<()> {
    let (m, len0) = (n - skip, d - skip);
    // Row j of `a` holds the coordinates after `skip` of basis vector skip + j.
    let mut a: Vec<Dd> = (skip..n)
        .flat_map(|i| {
            basis[i * d + skip..(i + 1) * d]
                .iter()
                .map(|x| Dd::from_i128(x.to_i128()))
        })
        .collect();
    let mut rr = vec![Dd::ZERO; m * m];
    let mut v = vec![Dd::ZERO; len0];
    for k in 0..m {
        let len = len0 - k;
        let x = &a[k * len0 + k..(k + 1) * len0];
        let norm = x.iter().fold(Dd::ZERO, |s, &xi| s + xi * xi).sqrt();
        if !norm.is_finite() {
            return Err(Error::Precision(
                "non-finite value in the double-double QR decomposition".into(),
            ));
        }
        // Reflect x onto alpha e_1 with alpha = -sign(x_0) ||x||, the stable choice.
        let alpha = if x[0] < Dd::ZERO { norm } else { -norm };
        v[..len].copy_from_slice(x);
        v[0] = v[0] - alpha;
        let vtv = v[..len].iter().fold(Dd::ZERO, |s, &vi| s + vi * vi);
        rr[k * m + k] = alpha;
        if vtv.to_f64() != 0.0 && k + 1 < m {
            let v = &v[..len];
            a[(k + 1) * len0..].par_chunks_mut(len0).for_each(|row| {
                let y = &mut row[k..];
                let w = v
                    .iter()
                    .zip(y.iter())
                    .fold(Dd::ZERO, |s, (&vi, &yi)| s + vi * yi);
                let f = (w + w) / vtv;
                for (yi, &vi) in y.iter_mut().zip(v) {
                    *yi = *yi - f * vi;
                }
            });
        }
        for j in k + 1..m {
            rr[k * m + j] = a[j * len0 + k];
        }
    }
    for j in 0..n {
        let dst = r.col_as_slice_mut(j);
        dst.fill(0.0);
        if j < skip {
            dst[j] = basis[j * d + j].to_f64().abs();
            continue;
        }
        for (i, x) in dst[..skip].iter_mut().enumerate() {
            let c = basis[j * d + i].to_f64();
            *x = if basis[i * d + i].is_negative() {
                -c
            } else {
                c
            };
        }
        // A nonnegative diagonal: row i of the block negated where its diagonal entry is negative.
        let jj = j - skip;
        for (ii, x) in dst[skip..=j].iter_mut().enumerate() {
            let y = rr[ii * m + jj].to_f64();
            *x = if rr[ii * m + ii] < Dd::ZERO { -y } else { y };
        }
    }
    Ok(())
}

/// A bound on the rounding errors of the R-factor `r` of the basis (row-major n × d) as
/// [`Qr::r_factor_skip`] computes it with the head `skip`, relative to the diagonal entry of their
/// row: the largest $`16 n \varepsilon \|\mathbf{b}_j'\| / R_{ii}`$ over $`i \le j`$ after the
/// head, with $`\mathbf{b}_j'`$ the coordinates of $`\mathbf{b}_j`$ after `skip`, which are the
/// ones factored. Householder's decomposition is the exact one of a basis whose vectors moved by
/// up to $`16 n \varepsilon \|\mathbf{b}_j'\|`$ (to first order), which moves $`R_{ij}`$, and so
/// $`\mu_{ji} = R_{ij} / R_{ii}`$, by about that much over $`R_{ii}`$. A later vector much longer
/// than an earlier Gram–Schmidt vector, as in NTRU-like bases whose short vectors come first,
/// makes this far larger than for $`i = j`$ alone.
pub(crate) fn error_bound<I: Int>(
    basis: &[I],
    n: usize,
    d: usize,
    skip: usize,
    r: &Mat<f64>,
) -> f64 {
    let mut min_diag = f64::INFINITY;
    (skip..n)
        .map(|j| {
            min_diag = min_diag.min(r[(j, j)]);
            let norm = basis[j * d + skip..(j + 1) * d]
                .iter()
                .map(|&x| x.to_f64() * x.to_f64())
                .sum::<f64>()
                .sqrt();
            16.0 * n as f64 * f64::EPSILON * norm / min_diag
        })
        .fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The R-factor reproduces the Gram matrix of the basis.
    /// The double-double R-factor agrees with the generic one of `gso` without a head, and with
    /// the double-precision one on a well-conditioned basis with a head.
    #[test]
    fn double_double_r_factor() {
        use crate::gso;
        use crate::rng::Rng;
        let mut rng = Rng::new(5);
        let (n, d) = (40, 44);
        let basis: Vec<i64> = (0..n * d).map(|_| rng.range_i64(-1000, 1000)).collect();
        let mut r = Mat::zeros(n, n);
        r_factor_dd(&basis, n, d, 0, &mut r).unwrap();
        let g =
            gso::r_factor::<Dd>(&crate::IntMatrix::from_vec(n, d, basis.clone()).unwrap()).unwrap();
        for j in 0..n {
            for i in 0..=j {
                let e = g.get(i, j).to_f64();
                assert!(
                    (r[(i, j)] - e).abs() <= 1e-15 * (1.0 + e.abs()),
                    "({i}, {j})"
                );
            }
        }
        // A head of 5 vectors c e_i, then random rows.
        let mut b2 = vec![0i64; n * d];
        for i in 0..5 {
            b2[i * d + i] = if i % 2 == 0 { 97 } else { -97 };
        }
        for x in b2[5 * d..].iter_mut() {
            *x = rng.range_i64(-50, 50);
        }
        let mut rd = Mat::zeros(n, n);
        r_factor_dd(&b2, n, d, 5, &mut rd).unwrap();
        let mut rf = Mat::zeros(n, n);
        Qr::new(n, d, Par::Seq)
            .r_factor_skip(&b2, 5, &mut rf)
            .unwrap();
        for j in 0..n {
            for i in 0..=j {
                assert!(
                    (rd[(i, j)] - rf[(i, j)]).abs() <= 1e-9 * (1.0 + rf[(i, i)].abs()),
                    "({i}, {j})"
                );
            }
        }
        assert!(error_bound(&b2, n, d, 5, &rf) < 1e-9);
    }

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
