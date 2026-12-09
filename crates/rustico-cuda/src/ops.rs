//! Safe wrappers that launch the kernels: each checks buffer sizes before launching.

use cudarc::driver::PushKernelArg;

use crate::device::Stream;
use crate::kernels::Kernels;
use crate::pool::DeviceBuf;
use crate::{CudaError, Result};

fn launch_err(e: cudarc::driver::DriverError) -> CudaError {
    CudaError::from(e)
}

/// Sets the first `n` f32 of `x` to `v`.
pub fn fill_f32(k: &Kernels, x: &mut DeviceBuf, v: f32, n: usize, s: &Stream) -> Result<()> {
    x.check_len::<f32>(n)?;
    let f = k.function("util", "fill_f32")?;
    let n64 = n as u64;
    let mut b = s.inner.launch_builder(&f);
    b.arg(x.raw_mut()).arg(&v).arg(&n64);
    // SAFETY: `fill_f32(float*, float, unsigned long long)` matches the arguments, and `x`
    // holds at least `n` f32 (checked above).
    unsafe { b.launch(k.grid_1d(n)) }.map_err(launch_err)?;
    Ok(())
}

/// `y[i] = a·x[i] + y[i]` for the first `n` f32.
pub fn axpy_f32(
    k: &Kernels,
    y: &mut DeviceBuf,
    x: &DeviceBuf,
    a: f32,
    n: usize,
    s: &Stream,
) -> Result<()> {
    y.check_len::<f32>(n)?;
    x.check_len::<f32>(n)?;
    let f = k.function("util", "axpy_f32")?;
    let n64 = n as u64;
    let mut b = s.inner.launch_builder(&f);
    b.arg(y.raw_mut()).arg(x.raw()).arg(&a).arg(&n64);
    // SAFETY: `axpy_f32(float*, const float*, float, unsigned long long)` matches the
    // arguments; `x` and `y` are distinct buffers (one borrowed mutably) of at least `n` f32.
    unsafe { b.launch(k.grid_1d(n)) }.map_err(launch_err)?;
    Ok(())
}
