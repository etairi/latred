use std::fmt;

use num_bigint::BigInt;
use num_traits::{One, Signed, ToPrimitive, Zero};

use crate::{Error, IntMatrix, Result};

/// A matrix of integers of any size, stored row by row, for bases whose entries do not fit in
/// 64 bits.
///
/// As a lattice basis, each row is one basis vector, as in [`IntMatrix`]. [`lll::reduce_big`]
/// reduces such bases.
///
/// [`lll::reduce_big`]: crate::lll::reduce_big
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct BigMatrix {
    rows: usize,
    cols: usize,
    data: Vec<BigInt>,
}

impl BigMatrix {
    /// The `rows` × `cols` zero matrix.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        BigMatrix {
            rows,
            cols,
            data: vec![BigInt::zero(); rows * cols],
        }
    }

    /// The `n` × `n` identity matrix.
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = BigInt::one();
        }
        m
    }

    /// A matrix from its entries in row order.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<BigInt>) -> Result<Self> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(Error::Shape(format!(
                "{} entries do not form a {rows} x {cols} matrix",
                data.len()
            )));
        }
        Ok(BigMatrix { rows, cols, data })
    }

    /// A matrix from its rows, which must all have the same length.
    pub fn from_rows<R: AsRef<[BigInt]>>(rows: &[R]) -> Result<Self> {
        let cols = rows.first().map_or(0, |r| r.as_ref().len());
        let mut data = Vec::with_capacity(rows.len() * cols);
        for (i, r) in rows.iter().enumerate() {
            let r = r.as_ref();
            if r.len() != cols {
                return Err(Error::Shape(format!(
                    "row {i} has {} entries, row 0 has {cols}",
                    r.len()
                )));
            }
            data.extend_from_slice(r);
        }
        Ok(BigMatrix {
            rows: rows.len(),
            cols,
            data,
        })
    }

    /// The number of rows, that is, of basis vectors.
    pub fn nrows(&self) -> usize {
        self.rows
    }

    /// The number of columns, that is, the dimension of the ambient space.
    pub fn ncols(&self) -> usize {
        self.cols
    }

    /// The entry in row `i` and column `j`.
    pub fn get(&self, i: usize, j: usize) -> &BigInt {
        assert!(
            i < self.rows && j < self.cols,
            "index ({i}, {j}) out of range"
        );
        &self.data[i * self.cols + j]
    }

    /// Sets the entry in row `i` and column `j`.
    pub fn set(&mut self, i: usize, j: usize, value: BigInt) {
        assert!(
            i < self.rows && j < self.cols,
            "index ({i}, {j}) out of range"
        );
        self.data[i * self.cols + j] = value;
    }

    /// Row `i`.
    pub fn row(&self, i: usize) -> &[BigInt] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }

    /// The rows in order.
    pub fn rows(&self) -> impl Iterator<Item = &[BigInt]> + '_ {
        (0..self.rows).map(move |i| self.row(i))
    }

    /// All entries in row order.
    pub fn as_slice(&self) -> &[BigInt] {
        &self.data
    }

    /// The entries in row order, consuming the matrix.
    pub fn into_vec(self) -> Vec<BigInt> {
        self.data
    }

    /// The largest bit length of the absolute value of an entry, or 0 for a zero or empty matrix.
    pub fn max_bits(&self) -> u64 {
        self.data.iter().map(BigInt::bits).max().unwrap_or(0)
    }

    /// The same matrix with 64-bit entries, or `None` when an entry does not fit.
    pub fn to_int_matrix(&self) -> Option<IntMatrix> {
        let data = self
            .data
            .iter()
            .map(ToPrimitive::to_i64)
            .collect::<Option<Vec<i64>>>()?;
        Some(IntMatrix::from_vec(self.rows, self.cols, data).expect("rows x cols entries"))
    }

    /// The exact product `self` · `other`.
    pub fn mul(&self, other: &BigMatrix) -> Result<BigMatrix> {
        if self.cols != other.rows {
            return Err(Error::Shape(format!(
                "cannot multiply {} x {} by {} x {}",
                self.rows, self.cols, other.rows, other.cols
            )));
        }
        let mut out = Self::zeros(self.rows, other.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let a = &self.data[i * self.cols + k];
                if a.is_zero() {
                    continue;
                }
                for j in 0..other.cols {
                    out.data[i * other.cols + j] += a * &other.data[k * other.cols + j];
                }
            }
        }
        Ok(out)
    }

    /// Whether every entry is zero.
    pub fn is_zero(&self) -> bool {
        self.data.iter().all(Zero::is_zero)
    }

    /// The largest absolute value of an entry, or 0 for an empty matrix.
    pub fn max_abs(&self) -> BigInt {
        self.data
            .iter()
            .map(Signed::abs)
            .max()
            .unwrap_or_else(BigInt::zero)
    }
}

impl From<&IntMatrix> for BigMatrix {
    fn from(m: &IntMatrix) -> Self {
        BigMatrix {
            rows: m.nrows(),
            cols: m.ncols(),
            data: m.as_slice().iter().map(|&x| BigInt::from(x)).collect(),
        }
    }
}

impl From<IntMatrix> for BigMatrix {
    fn from(m: IntMatrix) -> Self {
        BigMatrix::from(&m)
    }
}

impl std::ops::Index<(usize, usize)> for BigMatrix {
    type Output = BigInt;
    fn index(&self, (i, j): (usize, usize)) -> &BigInt {
        self.get(i, j)
    }
}

impl fmt::Debug for BigMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "BigMatrix {} x {} [", self.rows, self.cols)?;
        for r in self.rows() {
            write!(f, " ")?;
            for x in r {
                write!(f, " {x}")?;
            }
            writeln!(f)?;
        }
        write!(f, "]")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversions_and_products() {
        let big = BigInt::from(1u8) << 70u32;
        let m = BigMatrix::from_rows(&[
            vec![big.clone(), BigInt::from(-3)],
            vec![BigInt::from(2), BigInt::from(5)],
        ])
        .unwrap();
        assert_eq!(m.max_bits(), 71);
        assert_eq!(m.to_int_matrix(), None);
        let u = BigMatrix::from(IntMatrix::from_rows(&[[1i64, 1], [0, 1]]).unwrap());
        let p = u.mul(&m).unwrap();
        assert_eq!(p[(0, 0)], &big + 2);
        assert_eq!(p[(0, 1)], BigInt::from(2));
        let small = BigMatrix::from(IntMatrix::from_rows(&[[i64::MIN, i64::MAX]]).unwrap());
        assert_eq!(
            small.to_int_matrix().unwrap().as_slice(),
            &[i64::MIN, i64::MAX]
        );
        assert!(BigMatrix::from_rows(&[vec![BigInt::zero()], vec![]]).is_err());
        assert_eq!(BigMatrix::identity(2).max_abs(), BigInt::one());
    }
}
