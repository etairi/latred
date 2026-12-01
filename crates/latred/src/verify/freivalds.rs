use num_bigint::BigInt;

use crate::rng::Rng;
use crate::{BigMatrix, Error, IntMatrix, Result};

/// Whether $`\mathbf{B}' = \mathbf{U}\mathbf{B}`$ for the `input` $`\mathbf{B}`$, the `output`
/// $`\mathbf{B}'`$ and `u` $`= \mathbf{U}`$, by `trials` Freivalds tests: for a random
/// $`\mathbf{x}`$ with entries uniform in $`[0, 2^{32})`$, compare $`\mathbf{B}'\mathbf{x}`$ with
/// $`\mathbf{U}(\mathbf{B}\mathbf{x})`$ exactly.
///
/// For $`n \times d`$ bases, each trial costs $`O(n^2 + nd)`$ operations instead of a full
/// product. If $`\mathbf{B}' \ne \mathbf{U}\mathbf{B}`$, a nonzero row $`\mathbf{m}`$ of
/// $`\mathbf{B}' - \mathbf{U}\mathbf{B}`$ has $`\langle \mathbf{m}, \mathbf{x} \rangle = 0`$ for at
/// most one value of one entry of $`\mathbf{x}`$ once the others are fixed, so a wrong product
/// passes one trial with probability at most $`2^{-32}`$, and $`t`$ trials with probability at
/// most $`2^{-32t}`$. The probability is over the seed, with the generator taken as uniform.
pub fn transform_matches(
    input: &IntMatrix,
    output: &IntMatrix,
    u: &IntMatrix,
    trials: usize,
    seed: u64,
) -> Result<bool> {
    let (n, d) = (input.nrows(), input.ncols());
    if output.nrows() != n || output.ncols() != d || u.nrows() != n || u.ncols() != n {
        return Err(Error::Shape("Freivalds test: shapes do not match".into()));
    }
    let mut rng = Rng::new(seed ^ 0x4672_6569_7661_6c64);
    for _ in 0..trials.max(1) {
        let x: Vec<i128> = (0..d).map(|_| (rng.next_u64() >> 32) as i128).collect();
        let times_x = |m: &IntMatrix| -> Result<Vec<i128>> {
            m.rows()
                .map(|row| {
                    row.iter().zip(&x).try_fold(0i128, |acc, (&a, &xi)| {
                        acc.checked_add(a as i128 * xi)
                            .ok_or_else(|| Error::Overflow("Freivalds test".into()))
                    })
                })
                .collect()
        };
        let y = times_x(input)?;
        let w = times_x(output)?;
        for (i, wi) in w.iter().enumerate() {
            let mut z = BigInt::from(0);
            for (j, yj) in y.iter().enumerate() {
                let c = u.get(i, j);
                if c != 0 {
                    z += BigInt::from(c) * BigInt::from(*yj);
                }
            }
            if z != BigInt::from(*wi) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// [`transform_matches`] for matrices with entries of any size.
pub fn transform_matches_big(
    input: &BigMatrix,
    output: &BigMatrix,
    u: &BigMatrix,
    trials: usize,
    seed: u64,
) -> Result<bool> {
    let (n, d) = (input.nrows(), input.ncols());
    if output.nrows() != n || output.ncols() != d || u.nrows() != n || u.ncols() != n {
        return Err(Error::Shape("Freivalds test: shapes do not match".into()));
    }
    let mut rng = Rng::new(seed ^ 0x4672_6569_7661_6c64);
    for _ in 0..trials.max(1) {
        let x: Vec<BigInt> = (0..d).map(|_| BigInt::from(rng.next_u64() >> 32)).collect();
        let times = |m: &BigMatrix, x: &[BigInt]| -> Vec<BigInt> {
            m.rows()
                .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
                .collect()
        };
        let y = times(input, &x);
        if times(u, &y) != times(output, &x) {
            return Ok(false);
        }
    }
    Ok(true)
}
