use std::fmt;

/// The errors returned by latred.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The text is not a matrix in fplll's format.
    Parse {
        /// Line of the problem, counted from 1.
        line: usize,
        /// Column of the problem, counted from 1.
        column: usize,
        /// What is wrong.
        message: String,
    },
    /// The dimensions of the matrices do not fit the operation.
    Shape(String),
    /// An integer does not fit in 64 bits, or an exact computation overflowed.
    Overflow(String),
    /// The basis vectors are not linearly independent.
    NotFullRank,
    /// The floating-point precision does not suffice to reduce the basis: a non-finite value, a
    /// rounding coefficient beyond the exact range of doubles, or no progress.
    Precision(String),
    /// Reading or writing a file failed.
    Io(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Parse {
                line,
                column,
                message,
            } => {
                write!(f, "parse error at line {line}, column {column}: {message}")
            }
            Error::Shape(m) => write!(f, "dimension mismatch: {m}"),
            Error::Overflow(m) => write!(f, "integer overflow: {m}"),
            Error::NotFullRank => write!(f, "the basis vectors are linearly dependent"),
            Error::Precision(m) => write!(f, "insufficient floating-point precision: {m}"),
            Error::Io(m) => write!(f, "I/O error: {m}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e.to_string())
    }
}

/// The result type of latred's fallible functions.
pub type Result<T> = std::result::Result<T, Error>;
