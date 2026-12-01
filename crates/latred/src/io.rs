//! Reading and writing bases in fplll's text format, which NTL and flatter also use.
//!
//! A basis with rows `(1, 2)` and `(3, 4)` is written `[[1 2]\n[3 4]\n]`. Whitespace between the
//! tokens is free, so `[[1 2] [3 4]]` reads as the same matrix, and so are Windows line endings.
//! Files and streams are read as UTF-8, with or without a byte order mark, or as UTF-16 with a
//! byte order mark, which Windows PowerShell 5 writes when output is redirected with `>`.
//!
//! [`parse_matrix`] and its relatives read 64-bit entries into an [`IntMatrix`]. [`parse_basis`]
//! and its relatives read entries of any size, into a [`BigMatrix`] when some entry does not fit
//! in 64 bits.

use std::io::{Read, Write};
use std::path::Path;

use num_bigint::BigInt;

use crate::{BigMatrix, Error, IntMatrix, Result};

/// A basis read by [`parse_basis`]: in 64-bit integers when all its entries fit, and in integers
/// of any size otherwise.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Basis {
    /// Every entry fits in 64 bits.
    Int(IntMatrix),
    /// Some entry does not fit in 64 bits.
    Big(BigMatrix),
}

impl Basis {
    /// The basis in integers of any size.
    pub fn into_big(self) -> BigMatrix {
        match self {
            Basis::Int(m) => BigMatrix::from(m),
            Basis::Big(m) => m,
        }
    }
}

/// Parses a matrix in fplll's format. A leading byte order mark is skipped. Fails on an entry
/// that does not fit in 64 bits, which [`parse_basis`] reads.
pub fn parse_matrix(text: &str) -> Result<IntMatrix> {
    IntMatrix::from_rows(&parse_rows::<i64>(text).0?)
}

/// Parses a matrix in fplll's format with entries of any size, see [`Basis`].
pub fn parse_basis(text: &str) -> Result<Basis> {
    match parse_rows::<i64>(text) {
        (Ok(rows), _) => Ok(Basis::Int(IntMatrix::from_rows(&rows)?)),
        (Err(_), true) => Ok(Basis::Big(BigMatrix::from_rows(
            &parse_rows::<BigInt>(text).0?,
        )?)),
        (Err(e), false) => Err(e),
    }
}

/// An entry type of the parser.
trait Entry: Sized {
    /// The value of an optionally signed string of decimal digits, or `None` when it does not
    /// fit.
    fn parse(text: &str) -> Option<Self>;
}

impl Entry for i64 {
    fn parse(text: &str) -> Option<Self> {
        text.parse().ok()
    }
}

impl Entry for BigInt {
    fn parse(text: &str) -> Option<Self> {
        text.parse().ok()
    }
}

/// The rows of a matrix in fplll's format, and whether the parse failed only because an entry
/// does not fit in `T`.
fn parse_rows<T: Entry>(text: &str) -> (Result<Vec<Vec<T>>>, bool) {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut p = Parser {
        bytes: text.as_bytes(),
        pos: 0,
        line: 1,
        col: 1,
        too_large: false,
    };
    let rows = p.rows::<T>();
    (rows, p.too_large)
}

/// Reads a matrix in fplll's format.
pub fn read_matrix<R: Read>(mut reader: R) -> Result<IntMatrix> {
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes)?;
    parse_matrix(&decode(bytes).map_err(Error::Io)?)
}

/// Reads a matrix in fplll's format from a file.
pub fn read_matrix_file<P: AsRef<Path>>(path: P) -> Result<IntMatrix> {
    let path = path.as_ref();
    let in_file = |e: String| Error::Io(format!("{}: {e}", path.display()));
    let bytes = std::fs::read(path).map_err(|e| in_file(e.to_string()))?;
    parse_matrix(&decode(bytes).map_err(in_file)?)
}

/// Reads a matrix in fplll's format with entries of any size, see [`Basis`].
pub fn read_basis<R: Read>(mut reader: R) -> Result<Basis> {
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes)?;
    parse_basis(&decode(bytes).map_err(Error::Io)?)
}

/// Reads a matrix in fplll's format with entries of any size from a file, see [`Basis`].
pub fn read_basis_file<P: AsRef<Path>>(path: P) -> Result<Basis> {
    let path = path.as_ref();
    let in_file = |e: String| Error::Io(format!("{}: {e}", path.display()));
    let bytes = std::fs::read(path).map_err(|e| in_file(e.to_string()))?;
    parse_basis(&decode(bytes).map_err(in_file)?)
}

/// The text of a file: UTF-8, or UTF-16 if it starts with a UTF-16 byte order mark.
fn decode(bytes: Vec<u8>) -> std::result::Result<String, String> {
    let utf16 = |rest: &[u8], unit: fn([u8; 2]) -> u16| {
        if !rest.len().is_multiple_of(2) {
            return Err("UTF-16 text with an odd number of bytes".to_string());
        }
        let units: Vec<u16> = rest.as_chunks::<2>().0.iter().map(|&c| unit(c)).collect();
        String::from_utf16(&units).map_err(|_| "invalid UTF-16 text".to_string())
    };
    match bytes.as_slice() {
        [0xff, 0xfe, rest @ ..] => utf16(rest, u16::from_le_bytes),
        [0xfe, 0xff, rest @ ..] => utf16(rest, u16::from_be_bytes),
        _ => String::from_utf8(bytes)
            .map_err(|_| "not UTF-8 text, nor UTF-16 with a byte order mark".to_string()),
    }
}

/// Writes a matrix in fplll's format, as the `fplll` command prints it.
pub fn write_matrix<W: Write>(mut writer: W, m: &IntMatrix) -> std::io::Result<()> {
    writer.write_all(format_matrix(m).as_bytes())
}

/// A matrix in fplll's format, as the `fplll` command prints it.
pub fn format_matrix(m: &IntMatrix) -> String {
    format_rows(m.rows(), m.nrows() * m.ncols() * 4 + 4)
}

/// Writes a matrix with entries of any size in fplll's format, see [`write_matrix`].
pub fn write_big_matrix<W: Write>(mut writer: W, m: &BigMatrix) -> std::io::Result<()> {
    writer.write_all(format_big_matrix(m).as_bytes())
}

/// A matrix with entries of any size in fplll's format, see [`format_matrix`].
pub fn format_big_matrix(m: &BigMatrix) -> String {
    let digits = (m.max_bits() as f64 * std::f64::consts::LOG10_2) as usize + 2;
    format_rows(m.rows(), m.nrows() * m.ncols() * digits + 4)
}

fn format_rows<'a, T: ToString + 'a, R: Iterator<Item = &'a [T]>>(rows: R, cap: usize) -> String {
    let mut s = String::with_capacity(cap);
    s.push('[');
    for r in rows {
        s.push('[');
        for (j, x) in r.iter().enumerate() {
            if j > 0 {
                s.push(' ');
            }
            s.push_str(&x.to_string());
        }
        s.push_str("]\n");
    }
    s.push_str("]\n");
    s
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    line: usize,
    col: usize,
    /// Whether an entry did not fit in the entry type.
    too_large: bool,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) {
        if let Some(c) = self.peek() {
            self.pos += 1;
            if c == b'\n' {
                self.line += 1;
                self.col = 1;
            } else {
                self.col += 1;
            }
        }
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(c) if c.is_ascii_whitespace()) {
            self.bump();
        }
    }

    fn error(&self, message: &str) -> Error {
        Error::Parse {
            line: self.line,
            column: self.col,
            message: message.to_string(),
        }
    }

    fn expect(&mut self, c: u8) -> Result<()> {
        if self.peek() == Some(c) {
            self.bump();
            Ok(())
        } else {
            Err(self.error(&format!("expected '{}'", c as char)))
        }
    }

    /// The rows of a matrix, up to and including its closing bracket and the whitespace after it.
    fn rows<T: Entry>(&mut self) -> Result<Vec<Vec<T>>> {
        let p = self;
        p.skip_ws();
        p.expect(b'[')?;
        let mut rows: Vec<Vec<T>> = Vec::new();
        loop {
            p.skip_ws();
            match p.peek() {
                Some(b']') => {
                    p.bump();
                    break;
                }
                Some(b'[') => {
                    p.bump();
                    let row = p.row()?;
                    if let Some(first) = rows.first()
                        && first.len() != row.len()
                    {
                        return Err(p.error(&format!(
                            "row {} has {} entries, row 1 has {}",
                            rows.len() + 1,
                            row.len(),
                            first.len()
                        )));
                    }
                    rows.push(row);
                }
                Some(c) => {
                    return Err(p.error(&format!("expected '[' or ']', found '{}'", c as char)));
                }
                None => return Err(p.error("unexpected end of input")),
            }
        }
        p.skip_ws();
        if p.peek().is_some() {
            return Err(p.error("unexpected text after the matrix"));
        }
        if rows.is_empty() {
            return Err(p.error("the matrix has no rows"));
        }
        Ok(rows)
    }

    /// The entries of a row whose opening bracket was consumed, up to and including its `]`.
    fn row<T: Entry>(&mut self) -> Result<Vec<T>> {
        let mut row = Vec::new();
        loop {
            self.skip_ws();
            match self.peek() {
                Some(b']') => {
                    self.bump();
                    if row.is_empty() {
                        return Err(self.error("empty row"));
                    }
                    return Ok(row);
                }
                Some(c) if c == b'-' || c == b'+' || c.is_ascii_digit() => {
                    row.push(self.integer()?)
                }
                Some(c) => {
                    return Err(self.error(&format!("expected an integer, found '{}'", c as char)));
                }
                None => return Err(self.error("unexpected end of input inside a row")),
            }
        }
    }

    fn integer<T: Entry>(&mut self) -> Result<T> {
        let (line, column) = (self.line, self.col);
        let start = self.pos;
        if matches!(self.peek(), Some(b'-' | b'+')) {
            self.bump();
        }
        let digits = self.pos;
        while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
            self.bump();
        }
        if self.pos == digits {
            return Err(self.error("a sign must be followed by digits"));
        }
        if matches!(self.peek(), Some(c) if !c.is_ascii_whitespace() && c != b']') {
            return Err(self.error("an integer must be followed by a space or ']'"));
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos]).expect("ASCII digits");
        T::parse(text).ok_or_else(|| {
            self.too_large = true;
            Error::Parse {
                line,
                column,
                message: format!(
                    "{text} does not fit in 64 bits (io::parse_basis reads entries of any size)"
                ),
            }
        })
    }
}
