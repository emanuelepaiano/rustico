//! CPU backend: SIMD (AVX2/AVX-512) quantized kernels and MoE expert FFN.

// This crate's MSRV is 1.89 (AVX-512 intrinsics), which turns on `as_chunks` suggestions for the
// block loops: `chunks_exact` over GGUF blocks stays, the same as in the other crates (MSRV 1.85).
#![allow(clippy::chunks_exact_to_as_chunks)]

mod backend;
pub mod engram;
pub mod fast;
pub mod hwbench;
pub mod kernels;
pub mod minicpm;
pub mod moe_arch;
pub mod pager;
pub mod reference;
pub mod threads;

pub use backend::CpuBackend;
pub use fast::FastCpuBackend;
