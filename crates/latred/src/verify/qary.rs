use crate::IntMatrix;

/// The structure of a q-ary basis as `latticegen q` writes it, in any row order.
///
/// k rows are q·**e**<sub>j</sub> for the q-columns j, and the other rows are
/// **e**<sub>i</sub> + Σ<sub>j</sub> a<sub>ij</sub> **e**<sub>j</sub> for the identity columns i,
/// with the sum over the q-columns. The lattice is the set of **x** with
/// x<sub>j</sub> ≡ Σ<sub>i</sub> x<sub>i</sub> a<sub>ij</sub> (mod q) for every q-column j.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QaryStructure {
    /// The modulus.
    pub q: i64,
    /// The identity columns, with the input row that holds each.
    pub identity: Vec<(usize, usize)>,
    /// The q-columns, with the input row that holds each.
    pub qcols: Vec<(usize, usize)>,
}

/// The q-ary structure of a square basis, if it has one.
pub fn detect_qary(b: &IntMatrix) -> Option<QaryStructure> {
    let n = b.nrows();
    if n == 0 || b.ncols() != n {
        return None;
    }
    // A q-row has exactly one nonzero entry, q > 1. Every q-row must have the same q.
    let mut q = 0i64;
    let mut is_qrow = vec![false; n];
    let mut col_role = vec![0u8; n]; // 0 unknown, 1 identity, 2 q-column
    let mut qcols = Vec::new();
    for (r, row) in b.rows().enumerate() {
        let mut nz = row.iter().enumerate().filter(|&(_, &x)| x != 0);
        if let (Some((j, &x)), None) = (nz.next(), nz.next())
            && x > 1
        {
            if q != 0 && x != q {
                return None;
            }
            q = x;
            if col_role[j] != 0 {
                return None;
            }
            col_role[j] = 2;
            is_qrow[r] = true;
            qcols.push((j, r));
        }
    }
    if q == 0 {
        return None;
    }
    // Every other row is a unit vector on the identity columns plus entries on the q-columns.
    let mut identity = Vec::new();
    for (r, row) in b.rows().enumerate() {
        if is_qrow[r] {
            continue;
        }
        let mut unit = None;
        for (j, &x) in row.iter().enumerate() {
            if col_role[j] == 2 {
                continue;
            }
            match (x, unit) {
                (0, _) => {}
                (1, None) => unit = Some(j),
                _ => return None,
            }
        }
        let i = unit?;
        if col_role[i] != 0 {
            return None;
        }
        col_role[i] = 1;
        identity.push((i, r));
    }
    if col_role.contains(&0) {
        return None;
    }
    Some(QaryStructure { q, identity, qcols })
}

/// The transformation **U** with output = **U** · input for a q-ary input, reconstructed exactly
/// from its structure, or the reason why an output row is not in the lattice.
pub fn qary_transform(
    input: &IntMatrix,
    output: &IntMatrix,
    s: &QaryStructure,
) -> std::result::Result<IntMatrix, String> {
    let n = input.nrows();
    if output.nrows() != n || output.ncols() != n {
        return Err("output shape differs from the input".into());
    }
    let mut u = IntMatrix::zeros(n, n);
    for (r, v) in output.rows().enumerate() {
        // The coefficient of the identity row of column i is v_i.
        for &(i, row) in &s.identity {
            u.set(r, row, v[i]);
        }
        // The coefficient of the q-row of column j is (v_j - Σ_i v_i a_ij) / q.
        for &(j, qrow) in &s.qcols {
            let mut acc = v[j] as i128;
            for &(i, row) in &s.identity {
                let a = input.get(row, j);
                if a != 0 {
                    acc = acc
                        .checked_sub(v[i] as i128 * a as i128)
                        .ok_or("overflow reconstructing U")?;
                }
            }
            if acc % s.q as i128 != 0 {
                return Err(format!("output row {r} is not in the lattice (column {j})"));
            }
            let c = i64::try_from(acc / s.q as i128)
                .map_err(|_| "an entry of U does not fit in 64 bits")?;
            u.set(r, qrow, c);
        }
    }
    Ok(u)
}
