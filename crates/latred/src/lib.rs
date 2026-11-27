//! latred is a library for lattice basis reduction.
//!
//! This release contains the foundations that the reduction algorithms are built and tested on:
//!
//! - [`IntMatrix`], an integer matrix whose rows are the basis vectors, as in fplll, NTL and Sage,
//! - reading and writing bases in fplll's text format ([`io`]),
//! - generators for test lattices ([`generate`]),
//! - Gram–Schmidt data in double and double-double precision ([`gso`], [`dd`]),
//! - quality measures of a basis ([`stats`]),
//! - an independent verifier of reduction results ([`verify`]),
//! - and a slow exact LLL used as a reference in tests ([`reference`](mod@reference)).

pub mod dd;
mod error;
pub mod generate;
pub mod gso;
pub mod io;
mod matrix;
pub mod reference;
pub mod rng;
pub mod stats;
pub mod verify;

pub use error::{Error, Result};
pub use matrix::IntMatrix;
