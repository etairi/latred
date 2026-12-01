//! The transformation of a q-ary basis, computed once from the reduced basis instead of being
//! updated in every iteration.
//!
//! For a square q-ary basis $`\mathbf{B}`$ ([`QaryStructure`]), every lattice vector
//! $`\mathbf{v}`$ is $`\mathbf{u}\mathbf{B}`$ for the unique $`\mathbf{u}`$ with $`u = v_i`$ at
//! the row of identity column $`i`$ and $`u = (v_j - \sum_i v_i a_{ij}) / q`$ at the row of
//! q-column $`j`$. The reduced basis $`\mathbf{B}'`$ thus determines $`\mathbf{U}`$ with
//! $`\mathbf{B}' = \mathbf{U}\mathbf{B}`$, at the cost of one product of an $`n \times m`$ and an
//! $`m \times k`$ matrix for $`m`$ identity columns and $`k`$ q-columns, and exact divisions.

use rayon::prelude::*;

use crate::verify::QaryStructure;
use crate::{Error, IntMatrix, Result};

/// The transformation $`\mathbf{U}`$ with `output` $`= \mathbf{U}\,`$`input` for a q-ary `input`
/// with the structure `s`. Fails with [`Error::Overflow`] when an entry of $`\mathbf{U}`$ does
/// not fit in 64 bits, and with [`Error::Precision`] when a row of `output` is not in the lattice,
/// which a correct reduction never returns.
pub(crate) fn transform(
    input: &IntMatrix,
    output: &IntMatrix,
    s: &QaryStructure,
) -> Result<IntMatrix> {
    let n = input.nrows();
    let (m, k) = (s.identity.len(), s.qcols.len());
    // a[ii * k + jj] = a_{ij} for identity column s.identity[ii] and q-column s.qcols[jj].
    let a: Vec<i64> = s
        .identity
        .iter()
        .flat_map(|&(_, row)| s.qcols.iter().map(move |&(j, _)| input.get(row, j)))
        .collect();
    let q = s.q as i128;
    let amax = a.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0) as f64;
    let mut u = vec![0i64; n * n];
    u.par_chunks_mut(n)
        .zip(output.as_slice().par_chunks(n))
        .enumerate()
        .try_for_each(|(r, (urow, v))| {
            // Then every partial sum stays below 2^126 in absolute value, within i128.
            let vmax = s
                .identity
                .iter()
                .map(|&(i, _)| v[i].unsigned_abs())
                .max()
                .unwrap_or(0);
            if vmax as f64 * amax * m as f64 >= 2f64.powi(125) {
                return Err(Error::Overflow(
                    "an entry of the transformation does not fit in 64 bits".into(),
                ));
            }
            let mut acc: Vec<i128> = s.qcols.iter().map(|&(j, _)| v[j] as i128).collect();
            for (ii, &(i, row)) in s.identity.iter().enumerate() {
                let vi = v[i];
                urow[row] = vi;
                if vi == 0 {
                    continue;
                }
                let vi = vi as i128;
                for (x, &aij) in acc.iter_mut().zip(&a[ii * k..(ii + 1) * k]) {
                    *x -= vi * aij as i128;
                }
            }
            for (&x, &(j, qrow)) in acc.iter().zip(&s.qcols) {
                if x % q != 0 {
                    return Err(Error::Precision(format!(
                        "output row {r} is not in the lattice of the q-ary input (column {j})"
                    )));
                }
                urow[qrow] = i64::try_from(x / q).map_err(|_| {
                    Error::Overflow("an entry of the transformation does not fit in 64 bits".into())
                })?;
            }
            Ok(())
        })?;
    debug_assert_eq!(m + k, n);
    Ok(IntMatrix::from_vec(n, n, u).expect("n x n entries"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lll::{Driver, Params};
    use crate::verify::detect_qary;

    /// The transformation from the structure equals the one that the driver tracks through the
    /// iterations, since U is unique for a square basis.
    #[test]
    fn matches_the_tracked_transformation() {
        for (n, q, seed) in [(2, 11, 1), (17, 101, 2), (64, 257, 3), (101, 65537, 4)] {
            let mut b = crate::generate::qary(n, n / 2, q, seed).unwrap();
            for reversed in [false, true] {
                if reversed {
                    b.reverse_rows();
                }
                let s = detect_qary(&b).unwrap();
                let p = Params {
                    segment: 64,
                    ..Default::default()
                };
                assert!(p.transform);
                let red = Driver::<i64>::new(&b, &p, false).run(&mut |_| {}).unwrap();
                assert_eq!(red.transform.mul(&b).unwrap(), red.basis);
                assert_eq!(
                    transform(&b, &red.basis, &s).unwrap(),
                    red.transform,
                    "n = {n}, reversed {reversed}"
                );
                // A row outside the lattice is rejected.
                let mut bad = red.basis.clone();
                bad.set(0, 0, bad.get(0, 0) + 1);
                assert!(matches!(transform(&b, &bad, &s), Err(Error::Precision(_))));
            }
        }
    }
}
