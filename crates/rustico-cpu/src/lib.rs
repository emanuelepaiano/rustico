//! CPU backend: SIMD (AVX2/AVX-512) quantized kernels and MoE expert FFN.

mod backend;
pub mod hwbench;
pub mod reference;

pub use backend::CpuBackend;
