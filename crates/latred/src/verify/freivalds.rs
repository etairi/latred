use num_bigint::BigInt;

use crate::rng::Rng;
use crate::{Error, IntMatrix, Result};

/// Whether `output` = `u` · `input`, by `trials` Freivalds tests: for random
/// **x** ∈ [0, 2<sup>32</sup>)<sup>d</sup>, compare output · **x** with u · (input · **x**) exactly.
///
/// Each trial costs O(n<sup>2</sup> + nd) operations instead of a full product. A wrong product
/// passes one trial with probability at most 2<sup>−32</sup>.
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
