//! A compact format for arrays in memory of which any value can be read without reading others.
//!
//! It is made for speed: values are packed in blocks, with the format that takes the fewest bits for
//! each of them, and instructions that work on several values at a time unpack them.

mod binary;
mod bits;
mod hex;
mod ints;
mod numbers;
mod primitive;
mod rows;
mod simd;
mod template;
mod tokens;

pub use binary::{CompressedBinary, SharedTokens};
pub use bits::CompressedBits;
pub use ints::CompressedNumbers;
pub use primitive::CompressedPrimitive;
pub use rows::{RowRange, RowRef, RowRun, Rows, Split};

#[cfg(test)]
mod tests;
