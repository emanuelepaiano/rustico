//! CUDA backend: device, streams, events, pinned memory, a device memory pool under a VRAM budget
//! and the kernels compiled from `kernels/*.cu` by `build.rs` (`ops` launches them), and
//! [`CudaBackend`], the `Backend` trait over all of it.
//!
//! No `cudarc` type may appear in this crate's public API (see AGENTS.md).

mod backend;
mod device;
mod experts;
mod hostio;
pub mod hwbench;
mod kernels;
pub mod nemochonk;
pub mod ops;
mod paged;
mod pool;
pub mod quant;
mod vision;

pub use backend::{
    AttentionState, AttentionWeights, CudaBackend, DeltaNetState, DeltaNetWeights, EngramState,
    EngramWeights, HcMixWeights, MoeProfile, MoeWeights, SharedExpertWeights,
};
pub use device::{Device, DeviceInfo, Event, PinnedBuf, Scalar, Stream, pinned_bytes};
pub use experts::{CudaOptions, ExpertPlacement};
pub use kernels::{KernelBuild, Kernels, kernel_build};
pub use paged::PagedStats;
pub use pool::{DeviceBuf, MemPool, PoolStats, size_class};
pub use quant::{ARENA_ALIGN, ARENA_CHUNK, ARENA_OWN_MIN, Blas, QMatrix, WeightArena};
pub use rustico_cpu::kernels::experts::HostOptions;
pub use rustico_moe::CacheStats;
pub use vision::{
    VIT_MAX_TOKENS, VitDType, VitGpu, VitInklingInput, VitInput, VitSpec, VitWeights,
};

/// Errors returned by the CUDA backend.
#[derive(Debug, thiserror::Error)]
pub enum CudaError {
    #[error("CUDA driver error: {0}")]
    Driver(String),
    #[error("no CUDA device {0}")]
    NoDevice(usize),
    #[error("VRAM budget exceeded: {requested} more bytes with {in_use} in use, budget {budget}")]
    OutOfBudget {
        requested: usize,
        in_use: usize,
        budget: usize,
    },
    #[error("kernel: {0}")]
    Kernel(String),
    #[error("buffer too small: {need} bytes needed, {have} available")]
    Size { need: usize, have: usize },
}

impl From<cudarc::driver::DriverError> for CudaError {
    fn from(e: cudarc::driver::DriverError) -> Self {
        CudaError::Driver(format!("{e:?}"))
    }
}

pub type Result<T> = std::result::Result<T, CudaError>;
