//! Backend contracts (ADR-002): views of the GGUF weights, the dimensions and weight views of each
//! block, and the `Backend` trait with buffers, per-sequence state and block-level ops.
//!
//! No computation lives here: backends prepare the views in their own format and run the blocks.

mod backend;
pub mod blocks;
mod tensor;

pub use backend::Backend;
pub use tensor::{QTensor, ViewError};
