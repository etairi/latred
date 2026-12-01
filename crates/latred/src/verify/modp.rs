use num_bigint::BigInt;
use num_integer::Integer;
use rayon::prelude::*;

use crate::rng::Rng;
use crate::{BigMatrix, IntMatrix};

/// Whether `n` is prime, by the deterministic Miller–Rabin test for 64-bit integers.
pub(crate) fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    const BASES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for p in BASES {
        if n.is_multiple_of(p) {
            return n == p;
        }
    }
    let (mut d, mut s) = (n - 1, 0);
    while d % 2 == 0 {
        d /= 2;
        s += 1;
    }
    let mul = |a: u64, b: u64| ((a as u128 * b as u128) % n as u128) as u64;
    let pow = |mut a: u64, mut e: u64| {
        let mut r = 1u64;
        while e > 0 {
            if e & 1 == 1 {
                r = mul(r, a);
            }
            a = mul(a, a);
            e >>= 1;
        }
        r
    };
    'bases: for a in BASES {
        let mut x = pow(a, d);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..s {
            x = mul(x, x);
            if x == n - 1 {
                continue 'bases;
            }
        }
        return false;
    }
    true
}

/// A uniform random prime in $`[2^{30}, 2^{31})`$.
pub(crate) fn random_prime(rng: &mut Rng) -> u64 {
    loop {
        let c = (1u64 << 30) + rng.below(1 << 30);
        if is_prime(c) {
            return c;
        }
    }
}

/// Work above which the elimination of one column runs in parallel.
const PARALLEL_WORK: usize = 1 << 14;

/// The determinant of the square matrix `m` modulo the prime $`p < 2^{31}`$, by Gaussian
/// elimination.
pub fn det_mod(m: &IntMatrix, p: u64) -> u64 {
    assert_eq!(m.nrows(), m.ncols(), "det_mod needs a square matrix");
    assert!(p < (1 << 31), "det_mod needs p < 2^31");
    let n = m.nrows();
    let mut a: Vec<u64> = m
        .as_slice()
        .iter()
        .map(|&x| x.rem_euclid(p as i64) as u64)
        .collect();
    let pow = |mut b: u64, mut e: u64| {
        let mut r = 1u64;
        while e > 0 {
            if e & 1 == 1 {
                r = r * b % p;
            }
            b = b * b % p;
            e >>= 1;
        }
        r
    };
    let mut det = 1u64;
    for c in 0..n {
        let Some(piv) = (c..n).find(|&r| a[r * n + c] != 0) else {
            return 0;
        };
        if piv != c {
            for j in 0..n {
                a.swap(c * n + j, piv * n + j);
            }
            det = (p - det) % p;
        }
        let pivot = a[c * n + c];
        det = det * pivot % p;
        let inv = pow(pivot, p - 2);
        let (top, rest) = a.split_at_mut((c + 1) * n);
        let pivot_row = &top[c * n..];
        let eliminate = |row: &mut [u64]| {
            let f = row[c] * inv % p;
            if f == 0 {
                return;
            }
            let g = p - f;
            for j in c..n {
                // g < 2^31 and pivot_row[j] < 2^31, so the sum stays below 2^63.
                row[j] = (row[j] + g * pivot_row[j]) % p;
            }
        };
        if (n - c - 1) * (n - c) >= PARALLEL_WORK {
            rest.par_chunks_mut(n).for_each(eliminate);
        } else {
            rest.chunks_mut(n).for_each(eliminate);
        }
    }
    det
}

/// The rank of `m` modulo the prime $`p < 2^{31}`$, by Gaussian elimination. It is at most the
/// rank over the rationals, with equality unless $`p`$ divides every maximal nonzero minor.
pub(crate) fn rank_mod(m: &IntMatrix, p: u64) -> usize {
    assert!(p < (1 << 31), "rank_mod needs p < 2^31");
    let (n, d) = (m.nrows(), m.ncols());
    let mut a: Vec<u64> = m
        .as_slice()
        .iter()
        .map(|&x| x.rem_euclid(p as i64) as u64)
        .collect();
    let pow = |mut b: u64, mut e: u64| {
        let mut r = 1u64;
        while e > 0 {
            if e & 1 == 1 {
                r = r * b % p;
            }
            b = b * b % p;
            e >>= 1;
        }
        r
    };
    let mut rank = 0;
    for c in 0..d {
        if rank == n {
            break;
        }
        let Some(piv) = (rank..n).find(|&r| a[r * d + c] != 0) else {
            continue;
        };
        for j in 0..d {
            a.swap(rank * d + j, piv * d + j);
        }
        let inv = pow(a[rank * d + c], p - 2);
        let (top, rest) = a.split_at_mut((rank + 1) * d);
        let pivot_row = &top[rank * d..];
        for row in rest.chunks_mut(d) {
            let f = row[c] * inv % p;
            if f != 0 {
                let g = p - f;
                for j in c..d {
                    row[j] = (row[j] + g * pivot_row[j]) % p;
                }
            }
        }
        rank += 1;
    }
    rank
}

/// `Some(s)` if $`\det \mathbf{U} \equiv s \pmod p`$ with the same $`s \in \{1, -1\}`$ for `primes`
/// random primes $`p`$, drawn independently and uniformly from the primes in
/// $`[2^{30}, 2^{31})`$, and `None` otherwise.
///
/// Let $`t`$ be the number of primes and $`H = \prod_i \|\mathbf{u}_i\|`$ the Hadamard bound of
/// the rows of $`\mathbf{U}`$. If $`\det \mathbf{U} \ne \pm 1`$, the integers
/// $`\det \mathbf{U} \mp 1`$ are nonzero and at most $`H + 1`$ in absolute value, so each has at
/// most $`k = \lg(H + 1)/30`$ prime factors in $`[2^{30}, 2^{31})`$, which holds 50,697,537
/// primes. A matrix that is not unimodular therefore passes with probability at most
/// $`2\,(k / 50{,}697{,}537)^t`$: below $`10^{-18}`$ for $`t = 4`$ and a $`1024 \times 1024`$
/// matrix with entries below $`2^{32}`$. The probability is over the seed, with the generator
/// taken as uniform.
pub fn unimodular_sign(u: &IntMatrix, primes: usize, seed: u64) -> Option<i8> {
    if u.nrows() != u.ncols() {
        return None;
    }
    let mut rng = Rng::new(seed ^ 0x6465_7465_726d);
    let mut sign = 0i8;
    for _ in 0..primes.max(1) {
        let p = random_prime(&mut rng);
        let s = match det_mod(u, p) {
            1 => 1,
            x if x == p - 1 => -1,
            _ => return None,
        };
        if sign != 0 && s != sign {
            return None;
        }
        sign = s;
    }
    Some(sign)
}

/// [`unimodular_sign`] for a matrix with entries of any size: each prime sees the entries
/// reduced modulo it. The bound on the error probability holds with $`H`$ the Hadamard bound of
/// the matrix, so a matrix with larger entries needs more primes for the same bound.
pub fn unimodular_sign_big(u: &BigMatrix, primes: usize, seed: u64) -> Option<i8> {
    if u.nrows() != u.ncols() {
        return None;
    }
    let mut rng = Rng::new(seed ^ 0x6465_7465_726d);
    let mut sign = 0i8;
    for _ in 0..primes.max(1) {
        let p = random_prime(&mut rng);
        let pb = BigInt::from(p);
        let residues = u
            .as_slice()
            .iter()
            .map(|x| {
                let r = x.mod_floor(&pb);
                i64::try_from(r).expect("a residue below a 31-bit prime")
            })
            .collect();
        let m = IntMatrix::from_vec(u.nrows(), u.ncols(), residues).expect("n x n entries");
        let s = match det_mod(&m, p) {
            1 => 1,
            x if x == p - 1 => -1,
            _ => return None,
        };
        if sign != 0 && s != sign {
            return None;
        }
        sign = s;
    }
    Some(sign)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn miller_rabin_on_known_numbers() {
        for p in [
            2u64,
            3,
            5,
            97,
            7919,
            (1 << 31) - 1,
            (1 << 61) - 1,
            18_446_744_073_709_551_557,
        ] {
            assert!(is_prime(p), "{p} is prime");
        }
        // Composites, including Carmichael numbers and a strong pseudoprime to small bases.
        for c in [
            0u64,
            1,
            4,
            561,
            1105,
            1729,
            3_215_031_751,
            (1 << 31) - 3,
            4_294_967_297,
        ] {
            assert!(!is_prime(c), "{c} is composite");
        }
    }

    #[test]
    fn random_primes_have_31_bits() {
        let mut rng = Rng::new(5);
        for _ in 0..20 {
            let p = random_prime(&mut rng);
            assert!(((1 << 30)..(1 << 31)).contains(&p) && is_prime(p));
        }
    }
}
