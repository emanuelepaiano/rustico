//! Backend contracts (ADR-002): views of the GGUF weights, the dimensions and weight views of each
//! block, and the `Backend` trait with buffers, per-sequence state and block-level ops.
//!
//! The blocks' arithmetic lives in the backends; only the discrete host-side choices shared by all
//! of them (routing, block selection, hashing) are here, in [`host`].

mod backend;
pub mod blocks;
pub mod host;
mod tensor;

pub use backend::{AttentionMark, Backend, DeviceReport, EngramMark, Heatmap};
pub use tensor::{QTensor, ViewError};
