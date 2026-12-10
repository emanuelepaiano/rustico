//! CPU backend: SIMD (AVX2/AVX-512) quantized kernels and MoE expert FFN.

mod backend;
pub mod engram;
pub mod hwbench;
pub mod kernels;
pub mod reference;
pub mod threads;

pub use backend::CpuBackend;
