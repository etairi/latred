//! latred is a library for lattice basis reduction.
//!
//! [`lll::reduce`] LLL-reduces a basis with the segmented algorithm of BLASter, optionally with
//! deep insertions. Around it are
//!
//! - [`IntMatrix`], an integer matrix whose rows are the basis vectors, as in fplll, NTL and Sage,
//!   and [`BigMatrix`] for entries beyond 64 bits, which [`lll::reduce_big`] reduces,
//! - reading and writing bases in fplll's text format ([`io`]),
//! - generators for test lattices ([`generate`]),
//! - Gram–Schmidt data in double and double-double precision ([`gso`], [`dd`]),
//! - quality measures of a basis ([`stats`]),
//! - an independent verifier of reduction results ([`verify`]),
//! - and a slow exact LLL used as a reference in tests ([`reference`](mod@reference)).

mod bigmatrix;
pub mod dd;
mod error;
pub mod generate;
pub mod gso;
mod i256;
mod intmul;
pub mod io;
pub mod lll;
mod matrix;
pub mod reference;
pub mod rng;
pub mod stats;
pub mod verify;

pub use bigmatrix::BigMatrix;
pub use error::{Error, Result};
pub use matrix::IntMatrix;
/// The integers of any size of [`BigMatrix`], from the `num-bigint` crate.
pub use num_bigint::BigInt;
