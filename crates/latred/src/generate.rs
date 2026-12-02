//! Generators of test lattices.
//!
//! The benchmarks use fplll's `latticegen`, so that every tool reads the same instances. These
//! generators produce bases of the same shapes for tests, from latred's own random generator, so
//! their entries differ from `latticegen`'s for the same seed.

use num_bigint::{BigInt, BigUint, Sign};
use num_traits::ToPrimitive;

use crate::rng::Rng;
use crate::{BigMatrix, Error, IntMatrix, Result};

/// A q-ary basis in the layout of `latticegen q n k q q`: the first $`n - k`$ rows are
/// $`[\mathbf{I}_{n-k} \mid \mathbf{A}]`$ with the entries of $`\mathbf{A}`$ uniform in
/// $`[0, q)`$, and the last $`k`$ rows are $`[\mathbf{0} \mid q\,\mathbf{I}_k]`$.
///
/// The rows generate the lattice of the $`\mathbf{x} \in \mathbb{Z}^n`$ whose last $`k`$
/// coordinates are congruent modulo $`q`$ to $`(x_1, \dots, x_{n-k})\,\mathbf{A}`$.
pub fn qary(n: usize, k: usize, q: i64, seed: u64) -> Result<IntMatrix> {
    if k > n {
        return Err(Error::Shape(format!("k = {k} exceeds n = {n}")));
    }
    if q < 2 {
        return Err(Error::Shape(format!("q = {q} must be at least 2")));
    }
    let mut rng = Rng::new(seed);
    let m = n - k;
    let mut b = IntMatrix::zeros(n, n);
    for i in 0..m {
        b.set(i, i, 1);
        for j in m..n {
            b.set(i, j, rng.below(q as u64) as i64);
        }
    }
    for j in m..n {
        b.set(j, j, q);
    }
    Ok(b)
}

/// [`qary`] for a modulus of any size, as a [`BigMatrix`].
///
/// For $`q < 2^{63}`$ it returns the entries of [`qary`] with the same seed. For larger moduli
/// the entries of $`\mathbf{A}`$ are uniform in $`[0, q)`$ as well, drawn by rejection from
/// random 64-bit words.
pub fn qary_big(n: usize, k: usize, q: &BigInt, seed: u64) -> Result<BigMatrix> {
    if k > n {
        return Err(Error::Shape(format!("k = {k} exceeds n = {n}")));
    }
    let Some(qu) = q.to_biguint().filter(|q| *q >= BigUint::from(2u8)) else {
        return Err(Error::Shape(format!("q = {q} must be at least 2")));
    };
    let mut rng = Rng::new(seed);
    let m = n - k;
    let mut b = BigMatrix::zeros(n, n);
    for i in 0..m {
        b.set(i, i, BigInt::from(1));
        for j in m..n {
            let a = match qu.to_u64() {
                Some(q64) => BigUint::from(rng.below(q64)),
                None => below_big(&mut rng, &qu),
            };
            b.set(i, j, BigInt::from_biguint(Sign::Plus, a));
        }
    }
    for j in m..n {
        b.set(j, j, q.clone());
    }
    Ok(b)
}

/// A uniform integer in `0..q`, for `q` beyond 64 bits: random words for the bits of `q`, the top
/// one masked, until the result is below `q` (at most two draws on average).
fn below_big(rng: &mut Rng, q: &BigUint) -> BigUint {
    let bits = q.bits();
    let words = bits.div_ceil(64) as usize;
    let top = bits - 64 * (words as u64 - 1);
    loop {
        let mut digits: Vec<u64> = (0..words).map(|_| rng.next_u64()).collect();
        if top < 64 {
            digits[words - 1] &= (1u64 << top) - 1;
        }
        let x = BigUint::from_slice(
            &digits
                .iter()
                .flat_map(|d| [*d as u32, (*d >> 32) as u32])
                .collect::<Vec<u32>>(),
        );
        if x < *q {
            return x;
        }
    }
}

/// A random unimodular transformation applied to the rows of `b`: `steps` random row operations
/// $`\mathbf{b}_i \gets \mathbf{b}_i + c\,\mathbf{b}_j`$ with $`1 \le |c| \le`$ `max_coeff`, each
/// followed with probability 1/4 by a swap of two rows, and a final random sign for every row.
///
/// Returns `(u * b, u)`. Fails with [`Error::Overflow`] when an entry leaves 64 bits.
pub fn scramble(
    b: &IntMatrix,
    steps: usize,
    max_coeff: i64,
    seed: u64,
) -> Result<(IntMatrix, IntMatrix)> {
    let n = b.nrows();
    let mut rng = Rng::new(seed);
    let mut out = b.clone();
    let mut u = IntMatrix::identity(n);
    if n < 2 {
        return Ok((out, u));
    }
    let max_coeff = max_coeff.max(1);
    for _ in 0..steps {
        let i = rng.below(n as u64) as usize;
        let mut j = rng.below(n as u64 - 1) as usize;
        if j >= i {
            j += 1;
        }
        let mut c = rng.range_i64(1, max_coeff);
        if rng.below(2) == 0 {
            c = -c;
        }
        add_row(&mut out, i, j, c)?;
        add_row(&mut u, i, j, c)?;
        if rng.below(4) == 0 {
            let a = rng.below(n as u64) as usize;
            let z = rng.below(n as u64) as usize;
            out.swap_rows(a, z);
            u.swap_rows(a, z);
        }
    }
    for i in 0..n {
        if rng.below(2) == 0 {
            negate_row(&mut out, i)?;
            negate_row(&mut u, i)?;
        }
    }
    Ok((out, u))
}

/// `m_i += c m_j`, checked.
fn add_row(m: &mut IntMatrix, i: usize, j: usize, c: i64) -> Result<()> {
    for col in 0..m.ncols() {
        let v = m
            .get(j, col)
            .checked_mul(c)
            .and_then(|t| t.checked_add(m.get(i, col)))
            .ok_or_else(|| Error::Overflow(format!("row operation on row {i}")))?;
        m.set(i, col, v);
    }
    Ok(())
}

fn negate_row(m: &mut IntMatrix, i: usize) -> Result<()> {
    for x in m.row_mut(i) {
        *x = x
            .checked_neg()
            .ok_or_else(|| Error::Overflow(format!("negating row {i}")))?;
    }
    Ok(())
}
