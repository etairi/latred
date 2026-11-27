//! Reading and writing bases in fplll's format.

use latred::rng::Rng;
use latred::{Error, IntMatrix, io};

/// The output of `latticegen -randseed 0 q 8 4 31 q` (fplll 5.5.0).
const LATTICEGEN: &str = "[[1 0 0 0 11 24 1 19]
[0 1 0 0 7 8 26 19]
[0 0 1 0 28 19 23 27]
[0 0 0 1 8 29 15 8]
[0 0 0 0 31 0 0 0]
[0 0 0 0 0 31 0 0]
[0 0 0 0 0 0 31 0]
[0 0 0 0 0 0 0 31]]
";

#[test]
fn reads_latticegen_output() {
    let m = io::parse_matrix(LATTICEGEN).unwrap();
    assert_eq!((m.nrows(), m.ncols()), (8, 8));
    assert_eq!(m.row(0), &[1, 0, 0, 0, 11, 24, 1, 19]);
    assert_eq!(m.get(7, 7), 31);
}

#[test]
fn reads_the_layouts_of_fplll_and_blaster() {
    let expected = IntMatrix::from_rows(&[[1, -2], [3, 4]]).unwrap();
    for text in [
        "[[1 -2]\n[3 4]\n]\n",
        "[[1 -2]\n[3 4]]\n",
        "  [ [1  -2] [+3 4] ]  ",
        "[[1 -2][3 4]]",
    ] {
        assert_eq!(io::parse_matrix(text).unwrap(), expected, "{text:?}");
    }
}

#[test]
fn writes_what_it_reads() {
    let mut rng = Rng::new(7);
    for (rows, cols) in [(1, 1), (3, 5), (20, 20)] {
        let data = (0..rows * cols)
            .map(|_| rng.next_u64() as i64 >> rng.below(64))
            .collect();
        let m = IntMatrix::from_vec(rows, cols, data).unwrap();
        let text = io::format_matrix(&m);
        assert!(text.starts_with("[[") && text.ends_with("]\n]\n"));
        assert_eq!(io::parse_matrix(&text).unwrap(), m);
    }
}

#[test]
fn reads_the_extreme_64_bit_values() {
    let m = io::parse_matrix("[[-9223372036854775808 9223372036854775807]]").unwrap();
    assert_eq!(m.row(0), &[i64::MIN, i64::MAX]);
}

#[test]
fn rejects_malformed_input() {
    for text in [
        "",
        "[]",
        "[[]]",
        "[[1 2]",
        "[[1 2] x]",
        "[[1 2]] x",
        "[[1a 2]]",
        "[[1 - 2]]",
        "[[1 2][3]]",
        "[1 2]",
        "[[9223372036854775808]]",
        "[[1,2]]",
    ] {
        match io::parse_matrix(text) {
            Err(Error::Parse { .. }) => {}
            other => panic!("{text:?} gave {other:?}"),
        }
    }
}

#[test]
fn reports_where_the_error_is() {
    let Err(Error::Parse {
        line,
        column,
        message,
    }) = io::parse_matrix("[[1 2]\n[3 x]]")
    else {
        panic!("expected a parse error");
    };
    assert_eq!((line, column), (2, 4));
    assert!(message.contains("expected an integer"), "{message}");
    let Err(Error::Parse { message, .. }) = io::parse_matrix("[[99999999999999999999]]") else {
        panic!("expected a parse error");
    };
    assert!(message.contains("64 bits"), "{message}");
}
