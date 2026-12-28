//! The model on the CPU alone (`--cpu`).

use anyhow::Result;
use rustico_cpu::FastCpuBackend;

use crate::gpu::GpuArgs;

/// `RUSTICO_CPU_REFERENCE=1`: the f32 reference the kernels are tested against, one token at a
/// time and slow, to tell a numerical difference from a bug.
pub fn reference() -> bool {
    std::env::var_os("RUSTICO_CPU_REFERENCE").is_some_and(|v| v != "0")
}

/// The backend, on `--cpu-threads`, else `threads`, else one thread per physical core.
pub fn backend(a: &GpuArgs, threads: Option<usize>) -> Result<FastCpuBackend> {
    let cache = rustico_moe::parse_size(&a.engram_cache)? as usize;
    Ok(FastCpuBackend::new(a.cpu_threads.or(threads)).with_engram_cache(cache))
}
