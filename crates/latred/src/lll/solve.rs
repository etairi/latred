//! The transformation between two bases of one lattice, solved for exactly. The reduction at the
//! end of the lifting (see `lift::finish_wide`) does not carry its transformation, whose entries
//! can exceed the integers of the reduction where the basis does not, and solves for it
//! afterwards.

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{One, ToPrimitive, Zero};
use rayon::prelude::*;

use crate::intmul::mul_big;
use crate::verify::modp::is_prime;
use crate::{Error, Result};

/// Work above which a step of an elimination runs its rows in parallel.
const PARALLEL_WORK: usize = 1 << 14;

/// The primes below $`2^{31}`$, from the largest down.
fn primes() -> impl Iterator<Item = u64> {
    (0u64..1 << 29)
        .map(|i| (1u64 << 31) - 1 - 2 * i)
        .filter(|&c| is_prime(c))
}

/// $`b^e \bmod p`$ for a prime $`p < 2^{31}`$.
fn pow_mod(mut b: u64, mut e: u64, p: u64) -> u64 {
    let mut r = 1u64;
    b %= p;
    while e > 0 {
        if e & 1 == 1 {
            r = r * b % p;
        }
        b = b * b % p;
        e >>= 1;
    }
    r
}

/// `x` modulo `p`, in $`[0, p)`$.
fn residue(x: &BigInt, p: &BigInt) -> u64 {
    x.mod_floor(p).to_u64().expect("a residue below p")
}

/// Reduction modulo a prime $`p < 2^{31}`$ by Barrett's method, with $`m = \lfloor 2^{64} / p
/// \rfloor`$: for $`x < 2^{64}`$, $`q = \lfloor x m / 2^{64} \rfloor`$ is $`\lfloor x / p
/// \rfloor`$ or one less, so $`x - q p < 2p`$.
#[derive(Clone, Copy)]
struct Barrett {
    p: u64,
    m: u64,
}

impl Barrett {
    fn new(p: u64) -> Self {
        Self {
            p,
            m: ((1u128 << 64) / u128::from(p)) as u64,
        }
    }

    #[inline(always)]
    fn reduce(self, x: u64) -> u64 {
        let q = ((u128::from(x) * u128::from(self.m)) >> 64) as u64;
        let r = x - q * self.p;
        if r >= self.p { r - self.p } else { r }
    }
}

/// Adds `f` times `pivot` to `row` modulo `p`, from column `from` on.
#[inline]
fn add_multiple(row: &mut [u64], pivot: &[u64], from: usize, f: u64, p: Barrett) {
    // Every operand is below p < 2^31, so the sum stays below 2^63.
    for (r, &v) in row[from..].iter_mut().zip(&pivot[from..]) {
        *r = p.reduce(*r + f * v);
    }
}

/// The columns of the first `n` pivots of the `n` × `d` matrix `a` modulo `p`, by Gaussian
/// elimination, or `None` when its rank modulo `p` is smaller than `n`.
fn pivot_columns(a: &mut [u64], n: usize, d: usize, p: u64) -> Option<Vec<usize>> {
    let bar = Barrett::new(p);
    let mut cols = Vec::with_capacity(n);
    for c in 0..d {
        let rank = cols.len();
        if rank == n {
            break;
        }
        let Some(piv) = (rank..n).find(|&r| a[r * d + c] != 0) else {
            continue;
        };
        if piv != rank {
            for j in c..d {
                a.swap(rank * d + j, piv * d + j);
            }
        }
        let inv = pow_mod(a[rank * d + c], p - 2, p);
        let (top, rest) = a.split_at_mut((rank + 1) * d);
        let pivot = &top[rank * d..];
        let step = |row: &mut [u64]| {
            let f = row[c] * inv % p;
            if f != 0 {
                add_multiple(row, pivot, c, p - f, bar);
            }
        };
        if (n - rank) * (d - c) >= PARALLEL_WORK {
            rest.par_chunks_mut(d).for_each(step);
        } else {
            rest.chunks_mut(d).for_each(step);
        }
        cols.push(c);
    }
    (cols.len() == n).then_some(cols)
}

/// Gauss–Jordan elimination modulo `p` of the `n` × `w` matrix `m`, whose first `n` columns
/// become the identity, so that the others become their inverse times what they were. Returns
/// `false` when those columns are singular modulo `p`.
fn gauss_jordan(m: &mut [u64], n: usize, w: usize, p: u64) -> bool {
    let bar = Barrett::new(p);
    let mut pivot = vec![0u64; w];
    for c in 0..n {
        let Some(piv) = (c..n).find(|&r| m[r * w + c] != 0) else {
            return false;
        };
        if piv != c {
            for j in c..w {
                m.swap(c * w + j, piv * w + j);
            }
        }
        let inv = pow_mod(m[c * w + c], p - 2, p);
        for j in c..w {
            m[c * w + j] = m[c * w + j] * inv % p;
        }
        pivot[c..].copy_from_slice(&m[c * w + c..(c + 1) * w]);
        let step = |(r, row): (usize, &mut [u64])| {
            let f = row[c];
            if r != c && f != 0 {
                add_multiple(row, &pivot, c, p - f, bar);
            }
        };
        if n * (w - c) >= PARALLEL_WORK {
            m.par_chunks_mut(w).enumerate().for_each(step);
        } else {
            m.chunks_mut(w).enumerate().for_each(step);
        }
    }
    true
}

/// The exact product of the row-major `m` × `k` matrix `a` and `k` × `q` matrix `b`.
pub(super) fn mul_exact(a: &[BigInt], b: &[BigInt], m: usize, k: usize, q: usize) -> Vec<BigInt> {
    debug_assert!(a.len() == m * k && b.len() == k * q);
    if let Some(small) = a
        .iter()
        .map(ToPrimitive::to_i64)
        .collect::<Option<Vec<i64>>>()
        && let Ok(prod) = mul_big(&small, b, m, k, q)
    {
        return prod;
    }
    let mut out = vec![BigInt::zero(); m * q];
    out.par_chunks_mut(q.max(1))
        .enumerate()
        .for_each(|(i, row)| {
            for (t, x) in a[i * k..(i + 1) * k].iter().enumerate() {
                if x.is_zero() {
                    continue;
                }
                for (s, y) in row.iter_mut().zip(&b[t * q..(t + 1) * q]) {
                    *s += x * y;
                }
            }
        });
    out
}

/// The matrix $`\mathbf{U}`$ with `output` $`= \mathbf{U}\,`$`input`, row-major `n` × `n`, for
/// row-major `n` × `d` matrices whose rows are independent bases of the same lattice, so that
/// $`\mathbf{U}`$ is unique and unimodular.
///
/// For `n` columns $`S`$ where the input is invertible, found modulo a prime, $`\mathbf{U}`$
/// solves $`\mathbf{U} \mathbf{A} = \mathbf{C}`$ for the columns $`\mathbf{A}`$ of the input
/// and $`\mathbf{C}`$ of the output in $`S`$. It is solved modulo primes below $`2^{31}`$ and
/// reconstructed by the Chinese remainder theorem, in symmetric residues, until a prime leaves
/// it unchanged. It is then returned if $`\mathbf{U} \cdot `$`input` $`=`$ `output` exactly, on
/// every column. By Cramer's rule and Hadamard's bound, $`|U_{ij}|`$ is at most the norm of row
/// $`i`$ of $`\mathbf{C}`$ times the product of the norms of the rows of $`\mathbf{A}`$, so a
/// modulus beyond twice that bound reconstructs $`\mathbf{U}`$ in any case. Fails with
/// [`Error::NotFullRank`] when no columns are found modulo four primes, and with
/// [`Error::Overflow`] when the output is not an integer combination of the input.
pub(super) fn transform_between(
    input: &[BigInt],
    output: &[BigInt],
    n: usize,
    d: usize,
) -> Result<Vec<BigInt>> {
    debug_assert!(input.len() == n * d && output.len() == n * d);
    if n == 0 {
        return Ok(Vec::new());
    }
    let cols = primes()
        .take(4)
        .find_map(|p| {
            let pb = BigInt::from(p);
            let mut a: Vec<u64> = input.par_iter().map(|x| residue(x, &pb)).collect();
            pivot_columns(&mut a, n, d, p)
        })
        .ok_or(Error::NotFullRank)?;
    // The bound, in bits: norms of rows of the columns S are at most sqrt(n) times their largest
    // entry.
    let half_lg = (n as f64).log2() / 2.0;
    let row_bits = |m: &[BigInt], i: usize| {
        cols.iter().map(|&j| m[i * d + j].bits()).max().unwrap_or(0) as f64 + half_lg
    };
    let bound = (0..n).map(|i| row_bits(output, i)).fold(0.0, f64::max)
        + (0..n).map(|i| row_bits(input, i)).sum::<f64>()
        + 2.0;
    // The columns S of the input and the output, transposed, side by side: modulo each prime,
    // Gauss-Jordan elimination turns (A^T | C^T) into (I | U^T).
    let w = 2 * n;
    let mut u = vec![BigInt::zero(); n * n];
    let mut modulus = BigInt::one();
    let mut m = vec![0u64; n * w];
    for p in primes() {
        let pb = BigInt::from(p);
        m.par_chunks_mut(w).enumerate().for_each(|(i, row)| {
            let c = cols[i];
            for k in 0..n {
                row[k] = residue(&input[k * d + c], &pb);
                row[n + k] = residue(&output[k * d + c], &pb);
            }
        });
        if !gauss_jordan(&mut m, n, w, p) {
            continue;
        }
        // Entry (k, i) of U modulo p is entry (i, n + k) of m. The new residues, in
        // (-modulus p / 2, modulus p / 2].
        let inv = pow_mod(residue(&modulus, &pb), p - 2, p);
        let next = &modulus * p;
        let half = &next >> 1u32;
        let changed = u
            .par_iter_mut()
            .enumerate()
            .map(|(idx, x)| {
                let (k, i) = (idx / n, idx % n);
                let t = (m[i * w + n + k] + p - residue(x, &pb)) % p * inv % p;
                if t == 0 {
                    return false;
                }
                *x += &modulus * t;
                if *x > half {
                    *x -= &next;
                }
                true
            })
            .reduce(|| false, |a, b| a || b);
        modulus = next;
        let complete = modulus.bits() as f64 > bound;
        if (!changed || complete) && mul_exact(&u, input, n, n, d) == output {
            return Ok(u);
        }
        if complete {
            break;
        }
    }
    Err(Error::Overflow(
        "the reduced basis is not an integer combination of the basis it came from".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    /// A random integer of about `bits` bits, of either sign.
    fn random(rng: &mut Rng, bits: u32) -> BigInt {
        let mut x = BigInt::from(rng.range_i64(1, (1 << 30) - 1));
        while x.bits() < u64::from(bits) {
            x = (x << 30u32) + rng.range_i64(0, (1 << 30) - 1);
        }
        if rng.range_i64(0, 1) == 1 { -x } else { x }
    }

    /// A unimodular `n` × `n` matrix with large entries, from row operations on the identity.
    fn unimodular(rng: &mut Rng, n: usize, rounds: usize, bits: u32) -> Vec<BigInt> {
        let mut u: Vec<BigInt> = (0..n * n)
            .map(|i| BigInt::from(u8::from(i / n == i % n)))
            .collect();
        for _ in 0..rounds {
            let (i, j) = (
                rng.range_i64(0, n as i64 - 1) as usize,
                rng.range_i64(0, n as i64 - 1) as usize,
            );
            if i == j {
                continue;
            }
            let f = random(rng, bits);
            let rj: Vec<BigInt> = u[j * n..(j + 1) * n].to_vec();
            for (x, y) in u[i * n..(i + 1) * n].iter_mut().zip(&rj) {
                *x += &f * y;
            }
        }
        u
    }

    #[test]
    fn barrett_reduction_is_exact() {
        let mut rng = Rng::new(12);
        for p in primes().take(3).chain([(1 << 30) + 3, 3, 5]) {
            let b = Barrett::new(p);
            let edge = [0, 1, p - 1, p, p + 1, 2 * p - 1, u64::MAX - 1, u64::MAX];
            for x in edge.into_iter().chain((0..10_000).map(|_| rng.next_u64())) {
                assert_eq!(b.reduce(x), x % p, "x = {x}, p = {p}");
            }
        }
    }

    #[test]
    fn recovers_large_transformations() {
        let mut rng = Rng::new(11);
        for (n, d, rounds, bits) in [
            (1, 1, 0, 8),
            (5, 5, 30, 40),
            (8, 11, 60, 70),
            (16, 16, 80, 30),
        ] {
            let b: Vec<BigInt> = (0..n * d).map(|_| random(&mut rng, 100)).collect();
            let u = unimodular(&mut rng, n, rounds, bits);
            let out = mul_exact(&u, &b, n, n, d);
            assert_eq!(
                transform_between(&b, &out, n, d).unwrap(),
                u,
                "n = {n}, d = {d}"
            );
        }
    }

    #[test]
    fn chain_with_transformation_beyond_256_bits() {
        // b_i = B e_(i-1) + e_i: its inverse has entries B^(n-1), here 2^(70 * 7).
        let (n, big) = (8, (BigInt::from(1) << 70u32) + 3u32);
        let mut b = vec![BigInt::zero(); n * n];
        for i in 0..n {
            b[i * n + i] = BigInt::one();
            if i > 0 {
                b[i * n + i - 1] = big.clone();
            }
        }
        let id: Vec<BigInt> = (0..n * n)
            .map(|i| BigInt::from(u8::from(i / n == i % n)))
            .collect();
        let u = transform_between(&b, &id, n, n).unwrap();
        assert!(u.iter().map(BigInt::bits).max().unwrap() > 480);
        assert_eq!(mul_exact(&u, &b, n, n, n), id);
    }

    #[test]
    fn rejects_dependent_rows_and_other_lattices() {
        let v = |x: &[i64]| x.iter().map(|&a| BigInt::from(a)).collect::<Vec<_>>();
        // Dependent rows.
        let b = v(&[1, 2, 3, 2, 4, 6]);
        assert_eq!(transform_between(&b, &b, 2, 3), Err(Error::NotFullRank));
        // A row outside the row space, and a rational combination.
        let b = v(&[1, 0, 0, 0, 1, 0]);
        assert!(matches!(
            transform_between(&b, &v(&[1, 0, 1, 0, 1, 0]), 2, 3),
            Err(Error::Overflow(_))
        ));
        let b = v(&[2, 0, 0, 2]);
        assert!(matches!(
            transform_between(&b, &v(&[1, 0, 0, 2]), 2, 2),
            Err(Error::Overflow(_))
        ));
    }
}
