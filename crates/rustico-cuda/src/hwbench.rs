//! Host <-> device transfer and device memory bandwidth micro-benchmarks (M0).

use std::time::Instant;

use cudarc::driver::{CudaContext, sys};

use crate::Result;

/// Device description used in benchmark reports.
#[derive(Debug, Clone)]
pub struct DeviceSummary {
    pub name: String,
    pub total_mem: usize,
    pub free_mem: usize,
}

/// Result of a transfer benchmark, in GB/s (1e9 bytes).
#[derive(Debug, Clone, Copy)]
pub struct TransferReport {
    pub bytes: usize,
    pub h2d_pinned: f64,
    pub d2h_pinned: f64,
    pub h2d_pageable: f64,
    pub d2d: f64,
}

pub fn device_summary(ordinal: usize) -> Result<DeviceSummary> {
    let ctx = CudaContext::new(ordinal)?;
    let name = ctx.name()?;
    let (free_mem, total_mem) = cudarc::driver::result::mem_get_info()?;
    Ok(DeviceSummary {
        name,
        total_mem,
        free_mem,
    })
}

fn best<F: FnMut() -> Result<()>>(iters: usize, mut f: F) -> Result<f64> {
    f()?; // warm-up
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let t0 = Instant::now();
        f()?;
        best = best.min(t0.elapsed().as_secs_f64());
    }
    Ok(best)
}

/// Measures H2D/D2H (pinned and pageable) and device-to-device copy bandwidth.
pub fn transfer_bandwidth(ordinal: usize, bytes: usize, iters: usize) -> Result<TransferReport> {
    let ctx = CudaContext::new(ordinal)?;
    let stream = ctx.default_stream();
    let mut dev = stream.alloc_zeros::<u8>(bytes)?;
    let mut dev2 = stream.alloc_zeros::<u8>(bytes)?;
    // SAFETY: the pinned buffer is fully written by `memcpy_dtoh` before any host read.
    let mut pinned =
        unsafe { ctx.alloc_pinned_with_flags::<u8>(bytes, sys::CU_MEMHOSTALLOC_PORTABLE)? };
    let mut pageable = vec![1u8; bytes];
    let gbs = |t: f64| bytes as f64 / t / 1e9;

    let h2d_pinned = best(iters, || {
        stream.memcpy_htod(&pinned, &mut dev)?;
        stream.synchronize()?;
        Ok(())
    })?;
    let d2h_pinned = best(iters, || {
        stream.memcpy_dtoh(&dev, &mut pinned)?;
        stream.synchronize()?;
        Ok(())
    })?;
    let h2d_pageable = best(iters, || {
        stream.memcpy_htod(&pageable, &mut dev)?;
        stream.synchronize()?;
        Ok(())
    })?;
    // read + write of `bytes` each: report effective bandwidth (2x bytes moved).
    let d2d = best(iters, || {
        stream.memcpy_dtod(&dev, &mut dev2)?;
        stream.synchronize()?;
        Ok(())
    })?;
    pageable[0] = 0;
    Ok(TransferReport {
        bytes,
        h2d_pinned: gbs(h2d_pinned),
        d2h_pinned: gbs(d2h_pinned),
        h2d_pageable: gbs(h2d_pageable),
        d2d: 2.0 * gbs(d2d),
    })
}
