//! Backend contracts (ADR-002): views of the GGUF weights, the dimensions and weight views of each
//! block, and (next) the `Backend` trait with buffers, per-sequence state and block-level ops.
//!
//! No computation lives here: backends prepare the views in their own format and run the blocks.

pub mod blocks;
mod tensor;

pub use tensor::{QTensor, ViewError};
