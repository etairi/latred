//! [`reduce_big`]: LLL reduction of bases with entries of any size, by lifting.

use std::time::Instant;

use num_bigint::{BigInt, BigUint};
use num_traits::{One, Signed, ToPrimitive};
use rayon::prelude::*;

#[cfg(doc)]
use super::reduce;
use super::{
    InputOrder, Iteration, Lift, Params, Raw, Reduction, Timings, check_params, in_pool,
    reduce_ordered, reduce_ordered_with, reduce_wide, reduce_wide_with, solve,
};
use crate::i256::I256;
use crate::intmul::{self, Int, mul_big};
use crate::{BigMatrix, Error, IntMatrix, Result};

/// LLL-reduces the basis whose rows are `b`, whose entries can have any size.
///
/// The entries of a basis can carry far more bits than its reduction needs, as those of a q-ary
/// basis with a large modulus or of a knapsack basis do. A lifting step scales every column of
/// the basis $`\mathbf{B}`$ to [`Params::lift_bits`] bits,
/// $`\mathbf{C} = \lfloor \mathbf{B} \mathbf{D} \rceil`$ with
/// $`\mathbf{D} = \operatorname{diag}(2^{-s_j})`$, where $`s_j`$ is the bit length of column
/// $`j`$ less `lift_bits` (and 0 if that is negative), reduces $`\mathbf{C}`$ with [`reduce`],
/// and replaces $`\mathbf{B}`$ by $`\mathbf{U}\mathbf{B}`$, computed exactly, for the
/// transformation $`\mathbf{U}`$ of that reduction. The rows of $`\mathbf{U}\mathbf{C}`$ are
/// short, and $`\mathbf{U}\mathbf{B}\mathbf{D}`$ differs from $`\mathbf{U}\mathbf{C}`$ by at most
/// half the absolute row sums of $`\mathbf{U}`$, so the scaled columns of the new basis are
/// shorter when $`\mathbf{U}`$ is small. This reduces with the most significant bits first, an
/// idea of \[SMSV14\], here column by column: columns that are short already, such as the
/// identity part of a knapsack basis, keep all their bits.
///
/// The lattice stays the same, since every $`\mathbf{U}`$ is unimodular. Once every column has at
/// most `lift_bits` bits, [`reduce`] reduces the basis itself, so the output is
/// $`\delta`$-LLL-reduced as an output of [`reduce`] is, whatever the lifting steps did.
///
/// When $`\mathbf{C}`$ is too close to singular for [`reduce`], as when the rows of
/// $`\mathbf{B}`$ agree in their leading bits, the step reduces $`(\mathbf{C} \mid \mathbf{I})`$
/// instead, whose rows are independent, and whose reduction finds integer combinations of the
/// rows of $`\mathbf{C}`$ with small entries. A step that still fails scales to narrower columns.
/// When the steps stop shortening the scaled columns, the reduction continues on the full
/// entries in 128-bit integers, which reduces bases whose reduced vectors are themselves long and
/// lifted NTRU-like bases. Where that fails, and where the basis itself is too far from reduced
/// for [`reduce`], as a basis of small entries times a unimodular matrix with large ones is, a
/// basis that fits in 64 bits gets the same steps at full scale, on
/// $`(\mathbf{B} \mid \mathbf{I})`$, for as long as they make its largest entry smaller, and
/// then narrower columns. A reduction takes at most 1000 lifting steps.
///
/// The errors are those of [`reduce`], and [`Error::Overflow`] when the reduction continues in
/// 128-bit integers and the entries do not fit. A basis whose columns all have at most
/// `lift_bits` bits is reduced as [`reduce`] reduces it.
///
/// \[SMSV14\] Saruchi, I. Morel, D. Stehlé, G. Villard. LLL Reducing with the Most Significant
/// Bits. ISSAC 2014, pages 367–374. <https://doi.org/10.1145/2608628.2608645>
pub fn reduce_big(b: &BigMatrix, params: &Params) -> Result<Reduction<BigMatrix>> {
    reduce_big_with(b, params, |_| {})
}

/// [`reduce_big`], calling `on_iteration` after every iteration of every reduction that it runs,
/// see [`reduce_with`](super::reduce_with).
pub fn reduce_big_with<F>(
    b: &BigMatrix,
    params: &Params,
    mut on_iteration: F,
) -> Result<Reduction<BigMatrix>>
where
    F: FnMut(&Iteration<'_>) + Send,
{
    check_params(params)?;
    if b.nrows() > b.ncols() {
        return Err(Error::NotFullRank);
    }
    in_pool(params.threads, || lift(b, params, &mut on_iteration))
}

/// The default of [`Params::lift_bits`] for `n` vectors: the largest width at which the first
/// QR decomposition of [`reduce`] tells the vectors of a knapsack-like basis apart (see
/// [`Error::Precision`]), and about the largest moduli of q-ary bases that [`reduce`] reduces
/// in 64-bit integers, each less a margin.
fn default_bits(n: usize) -> u64 {
    let lg = u64::from(usize::BITS - n.max(2).saturating_sub(1).leading_zeros());
    let qary = match n {
        0..=16 => 50,
        17..=32 => 46,
        33..=64 => 42,
        65..=512 => 30,
        _ => 26,
    };
    (47u64.saturating_sub(4 + lg)).min(qary).max(MIN_BITS)
}

/// The narrowest width of the scaled columns.
const MIN_BITS: u64 = 12;

/// The width of the scaled columns in the second pass of the lifting (see [`lift_from`]).
const WIDE_LIFT_BITS: u64 = 60;

/// The most lifting steps of one reduction.
const MAX_LIFTS: usize = 1000;

/// How much narrower a lifting step scales the columns after a reduction ran out of precision.
const NARROWER: u64 = 8;

/// The sums over the reductions that a lifting runs.
#[derive(Clone, Copy, Default)]
struct Totals {
    iterations: usize,
    wide: bool,
    timings: Timings,
}

impl Totals {
    fn add(&mut self, r: &Reduction) {
        self.iterations += r.iterations;
        self.wide |= r.wide;
        self.timings.add(&r.timings);
    }
}

/// The largest modulus, in bits, of a q-ary basis beyond 64 bits that [`reduce_big`] first tries
/// to reduce in 128-bit integers, see [`reduce_qary_wide`].
const QARY_WIDE_BITS: u64 = 120;

/// [`reduce`] in the current thread pool: the reduction of the basis itself, and lifting where
/// [`Params::lift`] asks for it.
pub(super) fn reduce_int(
    b: &IntMatrix,
    params: &Params,
    on_iteration: &mut dyn FnMut(&Iteration<'_>),
) -> Result<Reduction> {
    let direct = match params.lift {
        Lift::Always => None,
        _ => match reduce_ordered(b, params, on_iteration) {
            Err(e @ (Error::Precision(_) | Error::Overflow(_))) if params.lift == Lift::Auto => {
                Some(e)
            }
            res => return res,
        },
    };
    // q-ary bases have moduli below 2^63 here: lifting them destroys their structure (see
    // `lift`), and only its first pass runs, as in 0.3.0.
    let big = BigMatrix::from(b);
    let lifted = if crate::verify::detect_qary(b).is_some() {
        lift_with(&big, params, on_iteration, false)
    } else {
        lift_from(&big, params, on_iteration)
    };
    let lifted = lifted.and_then(|r| {
        let narrow =
            |m: BigMatrix, what: &str| m.to_int_matrix().ok_or_else(|| intmul::overflow(what));
        Ok(Reduction {
            basis: narrow(r.basis, "an entry of the reduced basis")?,
            transform: narrow(r.transform, "an entry of the transformation")?,
            iterations: r.iterations,
            threads: r.threads,
            reversed: r.reversed,
            segment: r.segment,
            wide: r.wide,
            lifts: r.lifts,
            timings: r.timings,
        })
    });
    match (lifted, direct) {
        // Last, a careful 128-bit attempt with the fallbacks beyond double-double, and the first
        // error if that fails too.
        (Err(_), Some(e)) => reduce_ordered_with(b, params, on_iteration, true).map_err(|_| e),
        (res, _) => res,
    }
}

/// [`reduce_big`] in the current thread pool.
fn lift(
    b: &BigMatrix,
    params: &Params,
    on_iteration: &mut dyn FnMut(&Iteration<'_>),
) -> Result<Reduction<BigMatrix>> {
    if params.lift == Lift::Always {
        return lift_from(b, params, on_iteration);
    }
    if let Some(m) = b.to_int_matrix() {
        return reduce_int(&m, params, on_iteration).map(Reduction::into_big);
    }
    // A q-ary basis keeps its q-vectors, which the reduction treats exactly, only without
    // lifting: after a lifting step the basis is no longer q-ary, and from dimension 512 on its
    // Gram-Schmidt norms then spread too far for double precision.
    if let Some(s) = detect_qary_big(b).filter(|s| s.q.bits() <= QARY_WIDE_BITS) {
        match reduce_qary_wide(b, &s, params, on_iteration, false) {
            Err(e @ (Error::Precision(_) | Error::Overflow(_))) => {
                // Only the first pass of the lifting, as in 0.3.0: lifting a q-ary basis
                // destroys its structure, and the second pass is for moduli beyond these. Last,
                // a careful 128-bit attempt with the fallbacks beyond double-double.
                let lifted = if params.lift == Lift::Never {
                    Err(e.clone())
                } else {
                    lift_with(b, params, on_iteration, false)
                };
                return lifted
                    .or_else(|_| reduce_qary_wide(b, &s, params, on_iteration, true))
                    .map_err(|_| e);
            }
            res => return res,
        }
    }
    if params.lift == Lift::Never {
        return Err(Error::Overflow(
            "entries beyond 64 bits in a basis that is not q-ary, which needs lifting".into(),
        ));
    }
    lift_from(b, params, on_iteration)
}

/// The lifting itself, see [`reduce_big`]: as in 0.3.0 first, and where that fails, again with
/// a 256-bit reduction after a failed 128-bit one at the end (see [`finish_wide`]), so that the
/// bases that the first pass reduces keep their results.
fn lift_from(
    b: &BigMatrix,
    params: &Params,
    on_iteration: &mut dyn FnMut(&Iteration<'_>),
) -> Result<Reduction<BigMatrix>> {
    lift_with(b, params, on_iteration, false)
        .or_else(|e| lift_with(b, params, on_iteration, true).map_err(|_| e))
}

/// One pass of the lifting, with the 256-bit reduction where `wider`.
fn lift_with(
    b: &BigMatrix,
    params: &Params,
    on_iteration: &mut dyn FnMut(&Iteration<'_>),
    wider: bool,
) -> Result<Reduction<BigMatrix>> {
    let start = Instant::now();
    let (n, d) = (b.nrows(), b.ncols());
    let mut bits = match params.lift_bits {
        // The second pass scales to wider columns, whose reductions run in 128-bit integers:
        // with 30 bits at dimension 256, the scaled reductions of an NTRU-like basis with a
        // 128-bit modulus could not see its Gram-Schmidt norms below 2^(len - 30), and the
        // reduction after the lifting ran for more than 800 s, while with 60 bits it took 92 s.
        0 if wider => WIDE_LIFT_BITS,
        0 => default_bits(n),
        k => u64::from(k),
    };
    // The lifting steps need the transformations of their reductions.
    let mut inner = params.clone();
    inner.transform = true;
    let mut basis = b.as_slice().to_vec();
    let mut total = if params.transform {
        BigMatrix::identity(n).into_vec()
    } else {
        Vec::new()
    };
    let mut sums = Totals::default();
    let mut lifts = 0;
    // The sum of the shifts before the last lifting step at the current width, and whether a
    // step at this width shortened the scaled columns.
    let (mut before, mut progressed) = (u64::MAX, false);
    loop {
        let t = Instant::now();
        let shifts = column_shifts(&basis, d, bits, wider);
        let excess: u64 = shifts.iter().sum();
        sums.timings.lift += t.elapsed();
        if excess == 0 {
            // Every column has at most `bits` <= 62 bits: the reduction proper.
            let entries = basis.iter().map(|x| x.to_i64().expect("at most 62 bits"));
            let m = IntMatrix::from_vec(n, d, entries.collect())?;
            match reduce_ordered(&m, params, on_iteration) {
                // The basis is short but too far from reduced for double precision, as a basis
                // of small entries times a unimodular matrix with large ones is: steps at full
                // scale on the augmented basis, whose rows are independent, for as long as they
                // shorten it.
                Err(e @ Error::Precision(_)) => {
                    if full_scale_step(
                        &mut basis,
                        &mut total,
                        n,
                        d,
                        &inner,
                        &mut sums,
                        on_iteration,
                    )? {
                        lifts += 1;
                        continue;
                    }
                    if bits <= MIN_BITS {
                        return Err(e);
                    }
                    bits = bits.saturating_sub(NARROWER).max(MIN_BITS);
                    (before, progressed) = (u64::MAX, false);
                    continue;
                }
                // The reduction needs 128-bit integers for its transformation.
                Err(Error::Overflow(_)) => {
                    return finish_wide(
                        basis,
                        total,
                        n,
                        d,
                        params,
                        sums,
                        lifts,
                        start,
                        on_iteration,
                        wider,
                    );
                }
                res => return finish(res?, total, n, params, sums, lifts, start),
            }
        }
        if lifts >= MAX_LIFTS {
            return Err(Error::Precision(format!(
                "lifting did not converge in {MAX_LIFTS} steps"
            )));
        }
        if excess >= before {
            // The last step did not shorten the scaled columns: first the reduction of the full
            // entries in 128-bit integers, which reduces bases whose reduced vectors are about as
            // long as the basis, and a lifted NTRU-like basis. Where that fails, as for a basis of
            // small entries times a unimodular matrix with large ones, a basis that fits in 64
            // bits gets steps at full scale while they shorten it, and after steps that did
            // shorten the scaled columns, narrower ones go on.
            let wide = finish_wide(
                basis.clone(),
                total.clone(),
                n,
                d,
                params,
                sums,
                lifts,
                start,
                on_iteration,
                wider,
            );
            match wide {
                Err(e @ (Error::Precision(_) | Error::Overflow(_))) => {
                    if full_scale_step(
                        &mut basis,
                        &mut total,
                        n,
                        d,
                        &inner,
                        &mut sums,
                        on_iteration,
                    )? {
                        lifts += 1;
                        (before, progressed) = (u64::MAX, false);
                        continue;
                    }
                    if progressed && bits > MIN_BITS {
                        bits = bits.saturating_sub(NARROWER).max(MIN_BITS);
                        (before, progressed) = (u64::MAX, false);
                        continue;
                    }
                    return Err(e);
                }
                res => return res,
            }
        }
        progressed = before != u64::MAX;
        let t = Instant::now();
        let c = scaled(&basis, n, d, &shifts);
        sums.timings.lift += t.elapsed();
        let red = match reduce_ordered(&c, &inner, on_iteration) {
            Err(Error::NotFullRank | Error::Precision(_)) => {
                reduce_ordered(&augmented(&c), &inner, on_iteration)
            }
            res => res,
        };
        let red = match red {
            // Narrower columns need less precision and smaller transformations. At the narrowest
            // width, the reduction in 128-bit integers, and then steps at full scale.
            Err(Error::NotFullRank | Error::Precision(_) | Error::Overflow(_)) => {
                if bits > MIN_BITS {
                    bits = bits.saturating_sub(NARROWER).max(MIN_BITS);
                    (before, progressed) = (u64::MAX, false);
                    continue;
                }
                let wide = finish_wide(
                    basis.clone(),
                    total.clone(),
                    n,
                    d,
                    params,
                    sums,
                    lifts,
                    start,
                    on_iteration,
                    wider,
                );
                match wide {
                    Err(e @ (Error::Precision(_) | Error::Overflow(_))) => {
                        if full_scale_step(
                            &mut basis,
                            &mut total,
                            n,
                            d,
                            &inner,
                            &mut sums,
                            on_iteration,
                        )? {
                            lifts += 1;
                            (before, progressed) = (u64::MAX, false);
                            continue;
                        }
                        return Err(e);
                    }
                    res => return res,
                }
            }
            res => res?,
        };
        sums.add(&red);
        apply(&red.transform, &mut basis, &mut total, n, d, &mut sums)?;
        lifts += 1;
        before = excess;
    }
}

/// A step at full scale: when the basis fits in 64 bits, reduces $`(\mathbf{B} \mid \mathbf{I})`$,
/// whose rows are independent, and applies the transformation if it makes the largest entry of
/// the basis smaller. Returns whether it did.
fn full_scale_step(
    basis: &mut Vec<BigInt>,
    total: &mut Vec<BigInt>,
    n: usize,
    d: usize,
    inner: &Params,
    sums: &mut Totals,
    on_iteration: &mut dyn FnMut(&Iteration<'_>),
) -> Result<bool> {
    let Some(entries) = basis
        .iter()
        .map(ToPrimitive::to_i64)
        .collect::<Option<Vec<i64>>>()
    else {
        return Ok(false);
    };
    let m = IntMatrix::from_vec(n, d, entries)?;
    let red = match reduce_ordered(&augmented(&m), inner, on_iteration) {
        Err(Error::NotFullRank | Error::Precision(_) | Error::Overflow(_)) => return Ok(false),
        res => res?,
    };
    let (mut next, mut next_total) = (basis.clone(), total.clone());
    apply(&red.transform, &mut next, &mut next_total, n, d, sums)?;
    let longest = BigUint::from(m.max_abs());
    if next
        .iter()
        .map(BigInt::magnitude)
        .max()
        .is_none_or(|x| *x >= longest)
    {
        return Ok(false);
    }
    sums.add(&red);
    (*basis, *total) = (next, next_total);
    Ok(true)
}

/// Replaces the basis by `u` times it, and `total` by `u` times it unless it is empty.
fn apply(
    u: &IntMatrix,
    basis: &mut Vec<BigInt>,
    total: &mut Vec<BigInt>,
    n: usize,
    d: usize,
    sums: &mut Totals,
) -> Result<()> {
    let t = Instant::now();
    *basis = mul_big(u.as_slice(), basis, n, n, d)?;
    if !total.is_empty() {
        *total = mul_big(u.as_slice(), total, n, n, n)?;
    }
    sums.timings.lift += t.elapsed();
    Ok(())
}

/// The result of the reduction proper `red` after `lifts` lifting steps whose transformations
/// multiply to `total`.
fn finish(
    red: Reduction,
    total: Vec<BigInt>,
    n: usize,
    params: &Params,
    mut sums: Totals,
    lifts: usize,
    start: Instant,
) -> Result<Reduction<BigMatrix>> {
    sums.add(&red);
    let transform = if params.transform {
        let t = Instant::now();
        let u = mul_big(red.transform.as_slice(), &total, n, n, n)?;
        sums.timings.lift += t.elapsed();
        BigMatrix::from_vec(n, n, u)?
    } else {
        BigMatrix::zeros(0, 0)
    };
    sums.timings.total = start.elapsed();
    Ok(Reduction {
        basis: BigMatrix::from(red.basis),
        transform,
        iterations: sums.iterations,
        threads: rayon::current_num_threads(),
        reversed: lifts == 0 && red.reversed,
        segment: red.segment,
        wide: sums.wide,
        lifts,
        timings: sums.timings,
    })
}

/// The reduction of a basis that the lifting steps stopped shortening, in 128-bit integers.
///
/// The 256-bit reduction does not carry its transformation: the entries of that transformation
/// can exceed 256 bits where those of the basis do not, as for a chain
/// $`\mathbf{b}_i = B \mathbf{e}_{i-1} + \mathbf{e}_i`$, whose transformation has entries
/// $`B^{n-1}`$. It is solved for afterwards, exactly (see [`solve::transform_between`]). The
/// 128-bit reduction carries it, as before.
#[allow(clippy::too_many_arguments)]
fn finish_wide(
    basis: Vec<BigInt>,
    total: Vec<BigInt>,
    n: usize,
    d: usize,
    params: &Params,
    mut sums: Totals,
    lifts: usize,
    start: Instant,
    on_iteration: &mut dyn FnMut(&Iteration<'_>),
    wider: bool,
) -> Result<Reduction<BigMatrix>> {
    // In 128-bit integers, and, where `wider`, in 256-bit ones where the entries do not fit or
    // the reduction overflows or runs out of precision: those also take R-factors beyond
    // double-double and exact size reductions where they need them, as for NTRU-like bases with
    // 128-bit moduli.
    let narrow128 = basis
        .iter()
        .map(ToPrimitive::to_i128)
        .collect::<Option<Vec<i128>>>();
    let too_wide = |basis: &[BigInt], width: u32| {
        let bits = basis.iter().map(BigInt::bits).max().unwrap_or(0);
        Error::Overflow(format!(
            "lifting stopped shortening the basis at entries of {bits} bits, which do not fit in \
             {width} bits"
        ))
    };
    // The 128-bit reduction carries the transformation, as before. The 256-bit one runs without
    // it, and it is solved for afterwards.
    let mut inner = params.clone();
    inner.transform = false;
    let first = narrow128.map(|e| reduce_wide(e, n, d, params, on_iteration));
    let (mut raw, solved) = match first {
        Some(Err(Error::Overflow(_) | Error::Precision(_))) | None if wider => {
            let entries = basis
                .iter()
                .map(I256::from_big)
                .collect::<Option<Vec<I256>>>()
                .ok_or_else(|| too_wide(&basis, 256))?;
            (
                widen(reduce_wide(entries, n, d, &inner, on_iteration)?),
                true,
            )
        }
        None => return Err(too_wide(&basis, 128)),
        Some(res) => (widen(res?), false),
    };
    sums.iterations += raw.iterations;
    sums.wide = true;
    sums.timings.add(&raw.timings);
    let t = Instant::now();
    let big = |v: Vec<BigInt>| v;
    let transform = if params.transform {
        let u = if solved {
            solve::transform_between(&basis, &raw.basis, n, d)?
        } else {
            std::mem::take(&mut raw.transform)
        };
        BigMatrix::from_vec(n, n, solve::mul_exact(&u, &total, n, n, n))?
    } else {
        BigMatrix::zeros(0, 0)
    };
    sums.timings.lift += t.elapsed();
    sums.timings.total = start.elapsed();
    Ok(Reduction {
        basis: BigMatrix::from_vec(n, d, big(raw.basis))?,
        transform,
        iterations: sums.iterations,
        threads: rayon::current_num_threads(),
        reversed: false,
        segment: raw.segment,
        wide: true,
        lifts,
        timings: sums.timings,
    })
}

/// The q-ary structure of a square basis with entries of any size, as
/// [`detect_qary`](crate::verify::detect_qary) finds it in a 64-bit one.
struct BigQary {
    q: BigInt,
    /// The identity columns, with the row that holds each.
    identity: Vec<(usize, usize)>,
    /// The q-columns, with the row that holds each.
    qcols: Vec<(usize, usize)>,
}

fn detect_qary_big(b: &BigMatrix) -> Option<BigQary> {
    let n = b.nrows();
    if n == 0 || b.ncols() != n {
        return None;
    }
    let one = BigInt::one();
    let mut q: Option<&BigInt> = None;
    let mut is_qrow = vec![false; n];
    let mut col_role = vec![0u8; n];
    let mut qcols = Vec::new();
    for (r, row) in b.rows().enumerate() {
        let mut nz = row.iter().enumerate().filter(|(_, x)| x.bits() != 0);
        if let (Some((j, x)), None) = (nz.next(), nz.next())
            && *x > one
        {
            if q.is_some_and(|q| q != x) || col_role[j] != 0 {
                return None;
            }
            q = Some(x);
            col_role[j] = 2;
            is_qrow[r] = true;
            qcols.push((j, r));
        }
    }
    let q = q?.clone();
    let mut identity = Vec::new();
    for (r, row) in b.rows().enumerate() {
        if is_qrow[r] {
            continue;
        }
        let mut unit = None;
        for (j, x) in row.iter().enumerate() {
            if col_role[j] == 2 || x.bits() == 0 {
                continue;
            }
            match unit {
                None if *x == one => unit = Some(j),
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
    Some(BigQary { q, identity, qcols })
}

/// Reduces a q-ary basis whose entries fit in 128 bits as [`reduce`] reduces one in 64 bits
/// after an overflow: reversed if its q-vectors are last and [`Params::order`] is
/// [`InputOrder::Auto`], in 128-bit integers, and with the transformation computed from the
/// q-ary structure at the end.
fn reduce_qary_wide(
    b: &BigMatrix,
    s: &BigQary,
    params: &Params,
    on_iteration: &mut dyn FnMut(&Iteration<'_>),
    fixed_only: bool,
) -> Result<Reduction<BigMatrix>> {
    let start = Instant::now();
    let n = b.nrows();
    let k = s.qcols.len();
    let reverse = params.order == InputOrder::Auto
        && n > 1
        && k < n
        && s.qcols.iter().all(|&(_, row)| row >= n - k);
    let mut entries = b
        .as_slice()
        .iter()
        .map(ToPrimitive::to_i128)
        .collect::<Option<Vec<i128>>>()
        .ok_or_else(|| Error::Overflow("an entry of a q-ary basis beyond 128 bits".into()))?;
    if reverse {
        let rows: Vec<Vec<i128>> = entries.chunks(n).rev().map(<[i128]>::to_vec).collect();
        entries = rows.concat();
    }
    let mut inner = params.clone();
    inner.transform = false;
    let raw = reduce_wide_with(entries, n, n, &inner, on_iteration, fixed_only)?;
    let basis = BigMatrix::from_vec(n, n, raw.basis.into_iter().map(BigInt::from).collect())?;
    let mut timings = raw.timings;
    let transform = if params.transform {
        let t = Instant::now();
        let u = qary_transform_big(b, &basis, s)?;
        timings.finish += t.elapsed();
        u
    } else {
        BigMatrix::zeros(0, 0)
    };
    timings.total = start.elapsed();
    Ok(Reduction {
        basis,
        transform,
        iterations: raw.iterations,
        threads: rayon::current_num_threads(),
        reversed: reverse,
        segment: raw.segment,
        wide: true,
        lifts: 0,
        timings,
    })
}

/// The transformation $`\mathbf{U}`$ with `output` $`= \mathbf{U}\,`$`input` for a q-ary
/// `input`, as `qary::transform` computes it for 64-bit ones. Fails with [`Error::Overflow`] when
/// an entry of `output` does not fit in 64 bits.
fn qary_transform_big(input: &BigMatrix, output: &BigMatrix, s: &BigQary) -> Result<BigMatrix> {
    let n = input.nrows();
    let (m, k) = (s.identity.len(), s.qcols.len());
    let a: Vec<BigInt> = s
        .identity
        .iter()
        .flat_map(|&(_, row)| s.qcols.iter().map(move |&(j, _)| input.get(row, j).clone()))
        .collect();
    let v: Vec<i64> = (0..n)
        .flat_map(|r| s.identity.iter().map(move |&(i, _)| (r, i)))
        .map(|(r, i)| output.get(r, i).to_i64())
        .collect::<Option<_>>()
        .ok_or_else(|| {
            Error::Overflow("an entry of the reduced q-ary basis beyond 64 bits".into())
        })?;
    let sums = mul_big(&v, &a, n, m, k)?;
    let mut u = BigMatrix::zeros(n, n);
    for r in 0..n {
        for (ii, &(_, row)) in s.identity.iter().enumerate() {
            u.set(r, row, BigInt::from(v[r * m + ii]));
        }
        for (jj, &(j, row)) in s.qcols.iter().enumerate() {
            let diff = output.get(r, j) - &sums[r * k + jj];
            let (quo, rem) = num_integer::Integer::div_rem(&diff, &s.q);
            if rem.bits() != 0 {
                return Err(Error::Precision(format!(
                    "row {r} of the reduced basis is not in the lattice"
                )));
            }
            u.set(r, row, quo);
        }
    }
    Ok(u)
}

/// For each column of the row-major `basis` with `d` columns, by how many bits its bit length
/// exceeds `bits`, or 0. With `robust`, the bit length is that of the second longest entry of the
/// column, as long as the longest stays within 62 bits after the shift.
fn column_shifts(basis: &[BigInt], d: usize, bits: u64, robust: bool) -> Vec<u64> {
    let (mut len1, mut len2) = (vec![0u64; d], vec![0u64; d]);
    for row in basis.chunks(d) {
        for ((l1, l2), x) in len1.iter_mut().zip(len2.iter_mut()).zip(row) {
            let b = x.bits();
            if b > *l1 {
                *l2 = *l1;
                *l1 = b;
            } else if b > *l2 {
                *l2 = b;
            }
        }
    }
    len1.into_iter()
        .zip(len2)
        .map(|(l1, l2)| {
            if robust {
                // From the second longest entry, with the longest kept within 62 bits: a
                // reduced basis can have one vector far longer than the others, as NTRU-like
                // ones with large moduli do, and the shifts would then stop shrinking at it.
                l2.saturating_sub(bits).max(l1.saturating_sub(62))
            } else {
                l1.saturating_sub(bits)
            }
        })
        .collect()
}

/// The basis with column `j` divided by $`2^{s_j}`$ for the `shifts` $`s_j`$, rounded to the
/// nearest integers (halves away from zero).
fn scaled(basis: &[BigInt], n: usize, d: usize, shifts: &[u64]) -> IntMatrix {
    let entries = basis
        .par_iter()
        .enumerate()
        .map(|(i, x)| round_shift(x, shifts[i % d]))
        .collect();
    IntMatrix::from_vec(n, d, entries).expect("n x d entries")
}

/// $`x / 2^s`$ rounded to the nearest integer, halves away from zero, which must fit in 64 bits.
fn round_shift(x: &BigInt, s: u64) -> i64 {
    let v = if s == 0 {
        x.magnitude().clone()
    } else {
        (x.magnitude() + (BigUint::one() << (s - 1))) >> s
    };
    let v = v.to_i64().expect("a scaled entry fits in 64 bits");
    if x.is_negative() { -v } else { v }
}

/// $`(\mathbf{C} \mid \mathbf{I})`$.
fn augmented(c: &IntMatrix) -> IntMatrix {
    let (n, d) = (c.nrows(), c.ncols());
    let mut a = IntMatrix::zeros(n, d + n);
    for i in 0..n {
        a.row_mut(i)[..d].copy_from_slice(c.row(i));
        a.row_mut(i)[d + i] = 1;
    }
    a
}

/// The result of a reduction in the integers `I`, with entries of any size.
fn widen<I: Int>(raw: Raw<I>) -> Raw<BigInt> {
    let big = |v: Vec<I>| v.into_iter().map(Int::to_big).collect();
    Raw {
        basis: big(raw.basis),
        transform: big(raw.transform),
        iterations: raw.iterations,
        segment: raw.segment,
        timings: raw.timings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_of_scaled_entries() {
        for (x, s, want) in [
            (5i64, 1u64, 3i64),
            (-5, 1, -3),
            (4, 1, 2),
            (7, 2, 2),
            (-7, 2, -2),
            (6, 2, 2),
            (-6, 2, -2),
            (0, 5, 0),
            (-1, 0, -1),
        ] {
            assert_eq!(round_shift(&BigInt::from(x), s), want, "{x} / 2^{s}");
        }
        let big = (BigInt::one() << 100u32) - 1;
        assert_eq!(round_shift(&big, 40), 1i64 << 60);
        assert_eq!(round_shift(&-big, 41), -(1i64 << 59));
    }

    #[test]
    fn shifts_per_column() {
        let b: Vec<BigInt> = [1i64, 1 << 40, -(1 << 20), 3]
            .iter()
            .map(|&x| BigInt::from(x))
            .collect();
        assert_eq!(column_shifts(&b, 2, 30, false), vec![0, 11]);
        // Robust: the second longest entry of each column, the longest kept within 62 bits.
        let c: Vec<BigInt> = [1i64 << 50, 1, 1 << 20, 1, 1 << 10, 1]
            .iter()
            .map(|&x| BigInt::from(x))
            .collect();
        assert_eq!(column_shifts(&c, 2, 8, false), vec![43, 0]);
        assert_eq!(column_shifts(&c, 2, 8, true), vec![13, 0]);
        let long = [
            BigInt::from(1) << 100u32,
            BigInt::from(1),
            BigInt::from(1 << 20),
            BigInt::from(1),
        ];
        assert_eq!(column_shifts(&long, 2, 8, true), vec![39, 0]);
        let c = scaled(&b, 2, 2, &[0, 11]);
        assert_eq!(c.as_slice(), &[1, 1 << 29, -(1 << 20), 0]);
        let a = augmented(&c);
        assert_eq!(a.row(1), &[-(1 << 20), 0, 0, 1]);
    }
}
