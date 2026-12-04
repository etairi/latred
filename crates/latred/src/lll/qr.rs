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
use num_bigint::{BigInt, Sign};
use num_traits::ToPrimitive;
#[cfg(test)]
use num_traits::Zero;
use rayon::prelude::*;

use super::dense::matmul;
use super::fixed;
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

/// The dot product of `x` and `y` in double-double, with four independent partial sums so that
/// the additions overlap instead of waiting for each other.
#[inline(always)]
fn dot_dd(x: &[Dd], y: &[Dd]) -> Dd {
    let mut s = [Dd::ZERO; 4];
    let (xc, xr) = x.split_at(x.len() / 4 * 4);
    let (yc, yr) = y.split_at(xc.len());
    for (a, b) in xc.as_chunks::<4>().0.iter().zip(yc.as_chunks::<4>().0) {
        s[0] = s[0] + a[0] * b[0];
        s[1] = s[1] + a[1] * b[1];
        s[2] = s[2] + a[2] * b[2];
        s[3] = s[3] + a[3] * b[3];
    }
    for (&a, &b) in xr.iter().zip(yr) {
        s[0] = s[0] + a * b;
    }
    (s[0] + s[1]) + (s[2] + s[3])
}

/// Applies the reflection with vector `v` and $`\mathbf{v}^T\mathbf{v}`$ = `vtv` to `y`.
#[inline(always)]
fn reflect_dd(y: &mut [Dd], v: &[Dd], vtv: Dd) {
    let w = dot_dd(v, y);
    let f = (w + w) / vtv;
    for (yi, &vi) in y.iter_mut().zip(v) {
        *yi = *yi - f * vi;
    }
}

/// A panel's reflectors: the first column, the vector from there on, and its squared norm when it
/// is not zero.
type Panel = [(usize, Vec<Dd>, Option<Dd>)];

/// Applies the reflectors of `panel`, in order, to `row`.
#[inline(always)]
fn apply_panel_portable(row: &mut [Dd], panel: &Panel) {
    for (k, v, vtv) in panel {
        if let Some(vtv) = vtv {
            reflect_dd(&mut row[*k..], v, *vtv);
        }
    }
}

/// [`apply_panel_portable`] with the fused multiply-add of the double-double products as an
/// instruction: without the target feature, `f64::mul_add` is a library call on x86-64, which
/// made the decomposition twice as slow. The results are the same, since both round once.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn apply_panel_fma(row: &mut [Dd], panel: &Panel) {
    apply_panel_portable(row, panel)
}

/// Whether the FMA version of the double-double kernels can run.
#[cfg(target_arch = "x86_64")]
fn fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// Applies the reflectors of `panel` to `row`, with the fused multiply-add as an instruction when
/// `fma` says the CPU has it.
#[inline(always)]
fn apply_panel(row: &mut [Dd], panel: &Panel, fma: bool) {
    #[cfg(target_arch = "x86_64")]
    if fma {
        // SAFETY: `fma` comes from `fma()`, so the CPU supports AVX2 and FMA.
        #[allow(unsafe_code)]
        return unsafe { apply_panel_fma(row, panel) };
    }
    let _ = fma;
    apply_panel_portable(row, panel)
}

/// Rows per panel of reflectors in [`householder_rows_dd`].
const DD_PANEL: usize = 16;

/// Householder reflections in double-double on the `m` rows of `a`, each `len0` long, row-major,
/// as in an LQ decomposition: reflector k maps row k, from column k on, onto
/// $`\alpha \mathbf{e}_1`$ with $`\alpha = -\operatorname{sign}(x_0) \lVert\mathbf{x}\rVert`$, the
/// stable choice. Returns the upper triangular factor, row-major $`m \times m`$.
///
/// The reflectors are computed a panel of [`DD_PANEL`] rows at a time and then applied to every
/// later row in turn, with one parallel pass per panel instead of one per reflector, the dot
/// products keep four partial sums (see [`dot_dd`]), and on x86-64 the products use the fused
/// multiply-add instruction where the CPU has it. On a block of 832 rows, as in the final check of
/// a q-ary basis of dimension 1024, this took 0.17 s instead of 0.61 s with 8 threads on an AMD
/// EPYC server.
fn householder_rows_dd(a: &mut [Dd], m: usize, len0: usize) -> Result<Vec<Dd>> {
    #[cfg(target_arch = "x86_64")]
    let fma = fma();
    #[cfg(not(target_arch = "x86_64"))]
    let fma = false;
    let mut rr = vec![Dd::ZERO; m * m];
    let mut k0 = 0;
    while k0 < m {
        let k1 = (k0 + DD_PANEL).min(m);
        let mut panel: Vec<(usize, Vec<Dd>, Option<Dd>)> = Vec::with_capacity(k1 - k0);
        for k in k0..k1 {
            let x = &a[k * len0 + k..(k + 1) * len0];
            let norm = dot_dd(x, x).sqrt();
            if !norm.is_finite() {
                return Err(Error::Precision(
                    "non-finite value in the double-double QR decomposition".into(),
                ));
            }
            let alpha = if x[0] < Dd::ZERO { norm } else { -norm };
            let mut v = x.to_vec();
            v[0] = v[0] - alpha;
            let vtv = dot_dd(&v, &v);
            rr[k * m + k] = alpha;
            let vtv = (vtv.to_f64() != 0.0 && k + 1 < m).then_some(vtv);
            panel.push((k, v, vtv));
            // The rest of the panel receives this reflector now, the later rows after the panel.
            let one = &panel[panel.len() - 1..];
            for row in a[(k + 1) * len0..k1 * len0].chunks_mut(len0) {
                apply_panel(row, one, fma);
            }
        }
        if k1 < m {
            a[k1 * len0..]
                .par_chunks_mut(len0)
                .for_each(|row| apply_panel(row, &panel, fma));
        }
        // Column k of a later row is final once reflector k has passed over it.
        for k in k0..k1 {
            for j in k + 1..m {
                rr[k * m + j] = a[j * len0 + k];
            }
        }
        k0 = k1;
    }
    Ok(rr)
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
        .flat_map(|i| basis[i * d + skip..(i + 1) * d].iter().map(|x| x.to_dd()))
        .collect();
    let rr = householder_rows_dd(&mut a, m, len0)?;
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

/// An estimate of the rounding errors of the R-factor `r` of the basis (row-major n × d) as
/// [`Qr::r_factor_skip`] computes it with the head `skip`, relative to the diagonal entry of their
/// row: the largest $`16 n \varepsilon \|\mathbf{b}_j'\| / R_{ii}`$ over $`i \le j`$ after the
/// head, with $`\mathbf{b}_j'`$ the coordinates of $`\mathbf{b}_j`$ after `skip`, which are the
/// ones factored. Householder's decomposition is the exact one of a basis whose vectors moved by
/// up to $`16 n \varepsilon \|\mathbf{b}_j'\|`$ (to first order), which moves $`R_{ij}`$, and so
/// $`\mu_{ji} = R_{ij} / R_{ii}`$, by about that much over $`R_{ii}`$ when the earlier vectors are
/// held fixed. A later vector much longer than an earlier Gram–Schmidt vector, as in NTRU-like
/// bases whose short vectors come first, makes this far larger than for $`i = j`$ alone. It is not
/// a bound: the moves of the earlier vectors also turn the directions that the later ones are
/// measured against, by more the worse the basis is conditioned. It held with a wide margin on the
/// Seysen-reduced bases of the final check, and not on size-reduced ones.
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

/// The precision, in bits, at which Householder's decomposition of the basis gives the
/// $`\mu_{ji}`$ to about $`2^{-40}`$, given an R-factor `r` whose diagonal is accurate.
///
/// A Householder decomposition with unit roundoff $`2^{-p}`$ is the exact one of a basis whose
/// vectors moved by a multiple of $`2^{-p} \|\mathbf{b}_i\|`$. A move of $`\mathbf{b}_i`$ turns
/// the direction of $`\mathbf{b}_i^*`$ by up to that over $`R_{ii}`$, which moves
/// $`\mu_{ji} = \langle \mathbf{b}_j, \mathbf{b}_i^* \rangle / R_{ii}^2`$ by up to
/// $`2^{-p} \|\mathbf{b}_j\| \|\mathbf{b}_i\| / R_{ii}^2`$ for every later $`j`$. The errors of
/// the $`\mu_{ji}`$ measured on a lifted NTRU-like basis with a 128-bit modulus were within a
/// factor of 5 of $`2^{\lg(\|\mathbf{b}_j\| \|\mathbf{b}_i\| / R_{ii}^2) - p + 4}`$ at 106,
/// 159, 212 and 265 bits.
/// The diagonal itself needs only $`\lg(\|\mathbf{b}_i\| / R_{ii})`$ bits and a margin, so it
/// can come from a decomposition at a lower precision. The norms are those of the coordinates
/// after `skip`, which are the ones factored.
pub(crate) fn needed_precision<I: Int>(
    basis: &[I],
    n: usize,
    d: usize,
    skip: usize,
    r: &Mat<f64>,
) -> u32 {
    let lg_norm: Vec<f64> = (skip..n)
        .map(|j| {
            let s: f64 = basis[j * d + skip..(j + 1) * d]
                .iter()
                .map(|&x| x.to_f64() * x.to_f64())
                .sum();
            0.5 * s.log2()
        })
        .collect();
    let m = n - skip;
    let mut later = f64::NEG_INFINITY;
    let mut worst = 0.0f64;
    for k in (0..m).rev() {
        let i = skip + k;
        if later.is_finite() {
            let rii = r[(i, i)].abs();
            let lg_r = if rii > 0.0 {
                rii.log2()
            } else {
                f64::NEG_INFINITY
            };
            worst = worst.max(later + lg_norm[k] - 2.0 * lg_r);
        }
        later = later.max(lg_norm[k]);
    }
    let bits = worst + 4.0 + 40.0;
    if bits.is_finite() {
        bits.clamp(53.0, MAX_PRECISION as f64).ceil() as u32
    } else {
        MAX_PRECISION
    }
}

/// The R-factor of the basis at a precision that gives the $`\mu_{ji}`$ to about $`2^{-40}`$:
/// double-double first, or [`r_factor_big`] at `start` bits when that exceeds 106, then
/// [`r_factor_big`] at the precision that [`needed_precision`] asks for, again at a higher one
/// while the new R-factor asks for more, which happens when the diagonal of the previous one was
/// inaccurate too. Returns the precision used (106 for double-double) and the one to start the
/// next decomposition from: 106 when this one needed no more, otherwise what it needed plus a
/// margin, at most the precision it used.
pub(crate) fn r_factor_precise<I: Int>(
    basis: &[I],
    n: usize,
    d: usize,
    skip: usize,
    r: &mut Mat<f64>,
    start: u32,
) -> Result<(u32, u32)> {
    // From the precision of the previous decomposition, where that exceeded double-double: the
    // bases of one reduction change little from one iteration to the next.
    let mut used = if start > 106 {
        r_factor_big(basis, n, d, skip, r, start)?;
        start
    } else {
        r_factor_dd(basis, n, d, skip, r)?;
        106
    };
    loop {
        let need = needed_precision(basis, n, d, skip, r);
        if need <= used {
            // The next decomposition starts from what this one needed.
            let next = if need <= 106 {
                106
            } else {
                used.min(need + 32)
            };
            return Ok((used, next));
        }
        if used >= MAX_PRECISION {
            return Err(Error::Precision(format!(
                "the R-factor needs more than {MAX_PRECISION} bits of precision"
            )));
        }
        // At least half again as much, so that the ladder ends after a few steps.
        let next = need.max(used + used / 2).min(MAX_PRECISION);
        r_factor_big(basis, n, d, skip, r, next)?;
        used = next;
    }
}

/// The largest precision of [`r_factor_big`].
pub(crate) const MAX_PRECISION: u32 = 8192;

/// Householder reflections on the `m` rows of `a`, each `len0` long, row-major, as in
/// [`householder_rows_dd`], in fixed point: an entry $`x`$ stands for $`x / 2^f`$ for the
/// `frac` bits $`f`$. Every dot product is summed exactly and truncated once, every other
/// operation is truncated to $`2^{-f}`$, so the absolute error of each is at most $`2^{-f}`$.
/// Returns the upper triangular factor, row-major $`m \times m`$, in the same fixed point.
#[cfg(test)]
fn householder_rows_big(a: &mut [BigInt], m: usize, len0: usize, frac: u32) -> Vec<BigInt> {
    let mut rr = vec![BigInt::ZERO; m * m];
    for k in 0..m {
        let (done, rest) = a.split_at_mut((k + 1) * len0);
        let x = &done[k * len0 + k..];
        let sq: BigInt = x.iter().map(|t| t * t).sum();
        let norm = sq.sqrt();
        let alpha = if x[0].sign() == Sign::Minus {
            norm
        } else {
            -norm
        };
        let mut v = x.to_vec();
        v[0] -= &alpha;
        // v^T v at scale 2^(2f), kept exact.
        let vtv: BigInt = v.iter().map(|t| t * t).sum();
        rr[k * m + k] = alpha;
        if vtv.is_zero() || k + 1 == m {
            continue;
        }
        rest.par_chunks_mut(len0).for_each(|row| {
            let y = &mut row[k..];
            let s: BigInt = v.iter().zip(y.iter()).map(|(p, q)| p * q).sum();
            // 2 v^T y / v^T v at scale 2^f.
            let c = (s << (frac + 1)) / &vtv;
            for (yi, vi) in y.iter_mut().zip(&v) {
                *yi -= (&c * vi) >> frac;
            }
        });
        for j in k + 1..m {
            rr[k * m + j] = a[j * len0 + k].clone();
        }
    }
    rr
}

/// The block of the R-factor after the first `skip` rows and columns, in fixed point with
/// `precision` bits relative to the largest entry: row-major $`m \times m`$ for
/// $`m = n - `$ `skip`, entry $`(i, j)`$ standing for $`R_{ij} / 2^f`$, with a nonnegative
/// diagonal, and the fraction bits $`f`$. See [`r_factor_big`].
pub(crate) fn r_factor_fixed<I: Int>(
    basis: &[I],
    n: usize,
    d: usize,
    skip: usize,
    precision: u32,
) -> (Vec<BigInt>, u32) {
    let (m, len0) = (n - skip, d - skip);
    let top = basis.iter().map(|x| x.bits()).max().unwrap_or(0);
    // The norms are up to sqrt(len0) times the largest entry, a few bits more.
    let frac = precision.saturating_sub(top).max(64);
    let a: Vec<BigInt> = (skip..n)
        .flat_map(|i| {
            basis[i * d + skip..(i + 1) * d]
                .iter()
                .map(|x| x.to_big() << frac)
        })
        .collect();
    // Limbs for the entries and the norms of the rows, with a sign bit and room to spare.
    let lg_len = usize::BITS - len0.max(1).leading_zeros();
    let l = ((top + frac + lg_len + 16) as usize).div_ceil(64);
    let mut limbs = fixed::to_limbs(&a, l);
    drop(a);
    let mut rr = fixed::householder_rows(&mut limbs, m, len0, l, frac);
    // A nonnegative diagonal: row i negated where its diagonal entry is negative.
    for i in 0..m {
        if rr[i * m + i].sign() == Sign::Minus {
            for x in &mut rr[i * m + i..(i + 1) * m] {
                *x = -std::mem::take(x);
            }
        }
    }
    (rr, frac)
}

/// The R-factor of the basis, row-major n × d, computed in fixed point with `precision` bits
/// relative to the largest entry and rounded to doubles, for bases beyond double-double (see
/// [`needed_precision`]): as [`r_factor_dd`] otherwise, with the same layout and signs.
pub(crate) fn r_factor_big<I: Int>(
    basis: &[I],
    n: usize,
    d: usize,
    skip: usize,
    r: &mut Mat<f64>,
    precision: u32,
) -> Result<()> {
    let m = n - skip;
    let (rr, frac) = r_factor_fixed(basis, n, d, skip, precision);
    let scale = (-(frac as f64)).exp2();
    let to_f64 = |x: &BigInt| x.to_f64().unwrap_or(f64::INFINITY) * scale;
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
        let jj = j - skip;
        for (ii, x) in dst[skip..=j].iter_mut().enumerate() {
            *x = to_f64(&rr[ii * m + jj]);
        }
    }
    if (skip..n).any(|i| !r[(i, i)].is_finite()) {
        return Err(Error::Precision(
            "non-finite value in the R-factor in fixed point".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The one-reflector-at-a-time double-double decomposition that [`householder_rows_dd`]
    /// replaced, as a reference.
    fn householder_rows_dd_reference(a: &mut [Dd], m: usize, len0: usize) -> Vec<Dd> {
        let mut rr = vec![Dd::ZERO; m * m];
        let mut v = vec![Dd::ZERO; len0];
        for k in 0..m {
            let len = len0 - k;
            let x = &a[k * len0 + k..(k + 1) * len0];
            let norm = x.iter().fold(Dd::ZERO, |s, &xi| s + xi * xi).sqrt();
            if !norm.is_finite() {
                panic!("non-finite");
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
        rr
    }

    /// The blocked decomposition agrees with the reference to double-double precision.
    #[test]
    fn blocked_double_double_householder_agrees() {
        use crate::rng::Rng;
        let mut rng = Rng::new(11);
        for (m, len0) in [(1, 1), (3, 5), (16, 16), (17, 20), (40, 44), (70, 70)] {
            let a0: Vec<Dd> = (0..m * len0)
                .map(|_| Dd::from_i64(rng.range_i64(-1 << 40, 1 << 40)))
                .collect();
            let (mut a1, mut a2) = (a0.clone(), a0);
            let r1 = householder_rows_dd(&mut a1, m, len0).unwrap();
            let r2 = householder_rows_dd_reference(&mut a2, m, len0);
            for k in 0..m {
                let scale = r2[k * m + k].abs().to_f64();
                for j in k..m {
                    let e = (r1[k * m + j] - r2[k * m + j]).abs().to_f64();
                    assert!(e <= 1e-28 * scale, "{m} x {len0}: ({k}, {j}) off by {e:e}");
                }
            }
        }
    }

    /// Time of the double-double decomposition at the size of the final check on S2 at n = 1024.
    #[test]
    #[ignore]
    fn time_double_double_householder() {
        use crate::rng::Rng;
        let (m, len0) = (832, 832);
        let mut rng = Rng::new(3);
        let a0: Vec<Dd> = (0..m * len0)
            .map(|_| Dd::from_i64(rng.range_i64(-1 << 30, 1 << 30)))
            .collect();
        for round in 0..3 {
            let mut a = a0.clone();
            let t = std::time::Instant::now();
            householder_rows_dd(&mut a, m, len0).unwrap();
            let blocked = t.elapsed();
            let mut a = a0.clone();
            let t = std::time::Instant::now();
            householder_rows_dd_reference(&mut a, m, len0);
            let reference = t.elapsed();
            eprintln!("round {round}: blocked {blocked:?}, reference {reference:?}");
        }
    }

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

    /// The Gram–Schmidt data of the rows of `basis` (n × d), exactly: the integral Gram–Schmidt
    /// process [Cohen, Alg. 2.6.7], with $`R_{ii}^2 = d_{i+1} / d_i`$ and
    /// $`\mu_{ij} = \lambda_{ij} / d_{j+1}`$, rounded to doubles at the end.
    fn exact_gso(basis: &[i128], n: usize, d: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
        let row = |i: usize| &basis[i * d..(i + 1) * d];
        let g: Vec<Vec<BigInt>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        row(i)
                            .iter()
                            .zip(row(j))
                            .map(|(&a, &b)| BigInt::from(a) * b)
                            .sum()
                    })
                    .collect()
            })
            .collect();
        let mut dd = vec![BigInt::from(1)];
        let mut lambda = vec![vec![BigInt::ZERO; n]; n];
        for i in 0..n {
            for j in 0..=i {
                let mut u = g[i][j].clone();
                for k in 0..j {
                    u = (&dd[k + 1] * u - &lambda[i][k] * &lambda[j][k]) / &dd[k];
                }
                if j < i {
                    lambda[i][j] = u;
                } else {
                    dd.push(u);
                }
            }
        }
        let ratio = |a: &BigInt, b: &BigInt| {
            let shift = (b.bits() + 64).saturating_sub(a.bits()) as i32;
            ((a << shift as u32) / b).to_f64().unwrap() * f64::from(-shift).exp2()
        };
        let r = (0..n).map(|i| ratio(&dd[i + 1], &dd[i]).sqrt()).collect();
        let mu = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        if j < i {
                            ratio(&lambda[i][j], &dd[j + 1])
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect();
        (r, mu)
    }

    /// The largest error of the diagonal (relative) and of the mu (absolute up to 1, relative
    /// beyond, since a double holds a large mu only to 53 bits) of `r` against the exact ones.
    fn gso_errors(r: &Mat<f64>, exact: &(Vec<f64>, Vec<Vec<f64>>)) -> (f64, f64) {
        let n = exact.0.len();
        let (mut er, mut emu) = (0.0f64, 0.0f64);
        for i in 0..n {
            er = er.max((r[(i, i)] - exact.0[i]).abs() / exact.0[i]);
            for j in 0..i {
                let m = exact.1[i][j];
                emu = emu.max((r[(j, i)] / r[(j, j)] - m).abs() / m.abs().max(1.0));
            }
        }
        (er, emu)
    }

    /// A basis like a lifted NTRU-like one: a short vector, then vectors
    /// $`c_i \mathbf{w} + \mathbf{s}_i`$ with one long $`\mathbf{w}`$ of about 2^`bits`, small
    /// $`c_i`$ and short $`\mathbf{s}_i`$, which are long but have small Gram–Schmidt norms and
    /// small $`\mu_{ij}`$ after the first two.
    fn long_short_basis(n: usize, bits: u32, seed: u64) -> Vec<i128> {
        let mut rng = crate::rng::Rng::new(seed);
        let w: Vec<i128> = (0..n)
            .map(|_| i128::from(rng.range_i64(1 << 40, 1 << 41)) << (bits - 41))
            .collect();
        let mut b = vec![0i128; n * n];
        for i in 0..n {
            let c = if i == 0 {
                0
            } else {
                i128::from(rng.range_i64(1, 9))
            };
            for t in 0..n {
                let s = i128::from(rng.range_i64(-3, 3)) + if t == i { 8 } else { 0 };
                b[i * n + t] = c * w[t] + s;
            }
        }
        b
    }

    #[test]
    fn fixed_point_r_factor_agrees_with_double_double() {
        let (n, d) = (24, 30);
        let mut rng = crate::rng::Rng::new(17);
        let basis: Vec<i128> = (0..n * d)
            .map(|_| i128::from(rng.range_i64(-1000, 1000)))
            .collect();
        let (mut r1, mut r2) = (Mat::zeros(n, n), Mat::zeros(n, n));
        r_factor_dd(&basis, n, d, 0, &mut r1).unwrap();
        r_factor_big(&basis, n, d, 0, &mut r2, 200).unwrap();
        for j in 0..n {
            for i in 0..=j {
                assert!((r1[(i, j)] - r2[(i, j)]).abs() <= 1e-14 * r1[(i, i)].abs().max(1.0));
            }
        }
    }

    #[test]
    fn fixed_point_r_factor_where_double_double_is_not_enough() {
        let n = 10;
        let basis = long_short_basis(n, 118, 5);
        let exact = exact_gso(&basis, n, n);
        let mut r = Mat::zeros(n, n);
        r_factor_dd(&basis, n, n, 0, &mut r).unwrap();
        let (_, emu_dd) = gso_errors(&r, &exact);
        assert!(
            emu_dd > 1e-3,
            "double-double was accurate ({emu_dd:e}): the test is too easy"
        );
        let (p, _) = r_factor_precise(&basis, n, n, 0, &mut r, 106).unwrap();
        assert!(p > 200, "used {p} bits");
        let (er, emu) = gso_errors(&r, &exact);
        assert!(
            er < 1e-12 && emu < 1e-9,
            "relative error {er:e} of the diagonal, {emu:e} of mu"
        );
    }

    #[test]
    fn fixed_point_r_factor_keeps_the_head_exact() {
        // A q-ary basis with its q-vectors first, as the 128-bit reductions see it.
        let (n, k, q) = (12, 5, 1_000_003i128);
        let mut rng = crate::rng::Rng::new(2);
        let mut basis = vec![0i128; n * n];
        for i in 0..k {
            basis[i * n + i] = q;
        }
        for i in k..n {
            basis[i * n + i] = 1;
            for j in 0..k {
                basis[i * n + j] = i128::from(rng.range_i64(0, 1_000_002));
            }
        }
        let (mut r1, mut r2) = (Mat::zeros(n, n), Mat::zeros(n, n));
        r_factor_dd(&basis, n, n, k, &mut r1).unwrap();
        r_factor_big(&basis, n, n, k, &mut r2, 160).unwrap();
        for j in 0..n {
            for i in 0..=j {
                assert!((r1[(i, j)] - r2[(i, j)]).abs() <= 1e-13 * r1[(i, i)].abs().max(1.0));
            }
        }
    }

    #[test]
    #[ignore = "timing"]
    fn bench_fixed_point_r_factor() {
        for n in [128, 256] {
            let mut rng = crate::rng::Rng::new(3);
            let basis: Vec<i128> = (0..n * n)
                .map(|_| {
                    (i128::from(rng.next_u64() as i64) << 56) | i128::from(rng.next_u64() >> 8)
                })
                .collect();
            let mut r = Mat::zeros(n, n);
            let t = std::time::Instant::now();
            r_factor_dd(&basis, n, n, 0, &mut r).unwrap();
            let dd = t.elapsed();
            let t = std::time::Instant::now();
            r_factor_big(&basis, n, n, 0, &mut r, 260).unwrap();
            eprintln!(
                "n = {n}: dd {dd:?}, fixed point at 260 bits {:?}",
                t.elapsed()
            );
        }
    }

    #[test]
    fn fixed_point_on_limbs_equals_big_integers() {
        // The same integers, operation for operation, on random rows of mixed signs and sizes.
        let mut rng = crate::rng::Rng::new(8);
        // 2 and 18 limbs take the generic loops, the others the ones of fixed width.
        for (m, len0, bits, frac) in [
            (4, 5, 20u32, 40u32),
            (6, 9, 40, 70),
            (12, 12, 120, 150),
            (20, 31, 200, 300),
            (5, 7, 600, 500),
        ] {
            let a: Vec<BigInt> = (0..m * len0)
                .map(|_| {
                    let mut x = BigInt::from(rng.next_u64() >> 1);
                    while x.bits() < u64::from(bits) {
                        x = (x << 64u32) + rng.next_u64();
                    }
                    x >>= (x.bits() - u64::from(bits.saturating_sub(rng.below(20) as u32))) as u32;
                    let x = x << frac;
                    if rng.below(2) == 0 { -x } else { x }
                })
                .collect();
            let mut big = a.clone();
            let r1 = householder_rows_big(&mut big, m, len0, frac);
            let l = ((bits + frac + 16 + 6) as usize).div_ceil(64);
            let mut limbs = fixed::to_limbs(&a, l);
            let r2 = fixed::householder_rows(&mut limbs, m, len0, l, frac);
            assert_eq!(r1, r2, "m = {m}, len0 = {len0}");
        }
    }
}
