use rayon::prelude::*;

use crate::IntMatrix;
use crate::rng::Rng;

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

/// A uniform random prime in [2<sup>30</sup>, 2<sup>31</sup>).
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

/// The determinant of the square matrix `m` modulo the prime `p < 2^31`, by Gaussian elimination.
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

/// `Some(±1)` if det **U** is ±1 modulo `primes` random primes of 31 bits with the same sign for
/// all, and `None` otherwise.
///
/// A non-unimodular **U** has det **U** ∓ 1 ≠ 0, and a random 31-bit prime divides that integer
/// with probability at most (lg H / 30) / 5·10<sup>7</sup> for the Hadamard bound H of **U**, so
/// four primes make a false pass negligible.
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
