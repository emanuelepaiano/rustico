//! CUDA backend: device memory pool, streams, kernels compiled from .cu sources.
//!
//! No `cudarc` type may appear in this crate's public API (see AGENTS.md).

pub mod hwbench;

/// Errors returned by the CUDA backend.
#[derive(Debug, thiserror::Error)]
pub enum CudaError {
    #[error("CUDA driver error: {0}")]
    Driver(String),
}

impl From<cudarc::driver::DriverError> for CudaError {
    fn from(e: cudarc::driver::DriverError) -> Self {
        CudaError::Driver(format!("{e:?}"))
    }
}

pub type Result<T> = std::result::Result<T, CudaError>;
