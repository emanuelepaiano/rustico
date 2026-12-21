//! Safe wrappers that launch the kernels: each checks buffer sizes before launching.

use cudarc::driver::{LaunchConfig, PushKernelArg};
use rustico_backend::blocks::Rope;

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

/// One block per row; 256 threads, 1024 for long rows.
fn grid_rows(nrows: usize, ncols: usize) -> Result<LaunchConfig> {
    let rows = u32::try_from(nrows).map_err(|_| CudaError::Size {
        need: nrows,
        have: u32::MAX as usize,
    })?;
    Ok(LaunchConfig {
        grid_dim: (rows, 1, 1),
        block_dim: (if ncols > 2048 { 1024 } else { 256 }, 1, 1),
        shared_mem_bytes: 0,
    })
}

fn u32_arg(v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| CudaError::Size {
        need: v,
        have: u32::MAX as usize,
    })
}

/// RMSNorm of `nrows` rows of `ncols`: `y = x / sqrt(mean(x²) + eps) · w[row % w_rows]`; with
/// `w = None` no scale. `w` holds `w_rows × ncols` f32 (one weight for every row, or one per
/// group of rows such as per head).
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_f32(
    k: &Kernels,
    y: &mut DeviceBuf,
    x: &DeviceBuf,
    w: Option<(&DeviceBuf, usize)>,
    ncols: usize,
    nrows: usize,
    eps: f32,
    s: &Stream,
) -> Result<()> {
    if nrows == 0 {
        return Ok(());
    }
    y.check_len::<f32>(nrows * ncols)?;
    x.check_len::<f32>(nrows * ncols)?;
    let f = k.function("basic", "rms_norm_f32")?;
    let null = 0u64;
    let (w_rows, nc) = (w.map_or(1, |(_, r)| r).max(1) as u32, u32_arg(ncols)?);
    let mut b = s.inner.launch_builder(&f);
    b.arg(y.raw_mut()).arg(x.raw());
    match w {
        Some((w, rows)) => {
            w.check_len::<f32>(rows.max(1) * ncols)?;
            b.arg(w.raw());
        }
        None => {
            b.arg(&null);
        }
    }
    b.arg(&w_rows).arg(&nc).arg(&eps);
    // SAFETY: the arguments match `rms_norm_f32(float*, const float*, const float*, uint, uint,
    // float)` (a null `w` is a zero pointer); `x`, `y` hold `nrows × ncols` f32 and `w` holds
    // `w_rows × ncols` (checked above).
    unsafe { b.launch(grid_rows(nrows, ncols)?) }.map_err(launch_err)?;
    Ok(())
}

/// Row-wise softmax of `nrows` rows of `ncols`.
pub fn softmax_f32(
    k: &Kernels,
    y: &mut DeviceBuf,
    x: &DeviceBuf,
    ncols: usize,
    nrows: usize,
    s: &Stream,
) -> Result<()> {
    if nrows == 0 {
        return Ok(());
    }
    y.check_len::<f32>(nrows * ncols)?;
    x.check_len::<f32>(nrows * ncols)?;
    let f = k.function("basic", "softmax_f32")?;
    let nc = u32_arg(ncols)?;
    let mut b = s.inner.launch_builder(&f);
    b.arg(y.raw_mut()).arg(x.raw()).arg(&nc);
    // SAFETY: matches `softmax_f32(float*, const float*, uint)`; sizes checked above.
    unsafe { b.launch(grid_rows(nrows, ncols)?) }.map_err(launch_err)?;
    Ok(())
}

/// `out = silu(gate) · up` over `n` f32.
pub fn swiglu_f32(
    k: &Kernels,
    out: &mut DeviceBuf,
    gate: &DeviceBuf,
    up: &DeviceBuf,
    n: usize,
    s: &Stream,
) -> Result<()> {
    out.check_len::<f32>(n)?;
    gate.check_len::<f32>(n)?;
    up.check_len::<f32>(n)?;
    let f = k.function("basic", "swiglu_f32")?;
    let n64 = n as u64;
    let mut b = s.inner.launch_builder(&f);
    b.arg(out.raw_mut()).arg(gate.raw()).arg(up.raw()).arg(&n64);
    // SAFETY: matches `swiglu_f32(float*, const float*, const float*, u64)`; sizes checked.
    unsafe { b.launch(k.grid_1d(n)) }.map_err(launch_err)?;
    Ok(())
}

/// `y += x` over `n` f32 (residual add).
pub fn add_assign_f32(
    k: &Kernels,
    y: &mut DeviceBuf,
    x: &DeviceBuf,
    n: usize,
    s: &Stream,
) -> Result<()> {
    y.check_len::<f32>(n)?;
    x.check_len::<f32>(n)?;
    let f = k.function("basic", "add_assign_f32")?;
    let n64 = n as u64;
    let mut b = s.inner.launch_builder(&f);
    b.arg(y.raw_mut()).arg(x.raw()).arg(&n64);
    // SAFETY: matches `add_assign_f32(float*, const float*, u64)`; sizes checked.
    unsafe { b.launch(k.grid_1d(n)) }.map_err(launch_err)?;
    Ok(())
}

/// RoPE in place on `x` (`n_tokens × n_heads × head_dim` f32); `pos` holds 4 i32 per token
/// (t, h, w, e; all the token index for text).
#[allow(clippy::too_many_arguments)]
pub fn rope_f32(
    k: &Kernels,
    x: &mut DeviceBuf,
    pos: &DeviceBuf,
    rope: &Rope,
    n_heads: usize,
    head_dim: usize,
    n_tokens: usize,
    s: &Stream,
) -> Result<()> {
    if rope.n_dims > head_dim || rope.n_dims % 2 != 0 {
        return Err(CudaError::Kernel(format!(
            "rope: n_dims {} with head_dim {head_dim}",
            rope.n_dims
        )));
    }
    let pairs = n_tokens * n_heads * rope.n_dims / 2;
    if pairs == 0 {
        return Ok(());
    }
    x.check_len::<f32>(n_tokens * n_heads * head_dim)?;
    pos.check_len::<i32>(4 * n_tokens)?;
    let f = k.function("basic", "rope_f32")?;
    // Same expression as the CPU reference, so the angle recurrence matches bit for bit.
    let theta_scale = rope.freq_base.powf(-2.0 / rope.n_dims as f32);
    let [s0, s1, s2, s3] = rope.sections;
    let (nt, nh, hd, nd) = (
        u32_arg(n_tokens)?,
        u32_arg(n_heads)?,
        u32_arg(head_dim)?,
        u32_arg(rope.n_dims)?,
    );
    let inter = rope.interleaved as u32;
    let mut b = s.inner.launch_builder(&f);
    b.arg(x.raw_mut())
        .arg(pos.raw())
        .arg(&nt)
        .arg(&nh)
        .arg(&hd)
        .arg(&nd);
    b.arg(&theta_scale)
        .arg(&s0)
        .arg(&s1)
        .arg(&s2)
        .arg(&s3)
        .arg(&inter);
    // SAFETY: matches `rope_f32(float*, const int*, uint×4, float, uint×5)`; `x` holds
    // `n_tokens × n_heads × head_dim` f32 and `pos` 4 i32 per token (checked); `n_dims ≤ head_dim`.
    unsafe { b.launch(k.grid_1d(pairs)) }.map_err(launch_err)?;
    Ok(())
}

/// Storage type of an embedding table row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowType {
    F32,
    F16,
    Bf16,
}

impl RowType {
    pub fn size(self) -> usize {
        match self {
            RowType::F32 => 4,
            RowType::F16 | RowType::Bf16 => 2,
        }
    }
}

/// Rows `ids` (`n` u32) of `table` (`rows × ncols` of `ty`) into `out` (`n × ncols` f32). An
/// out-of-range id gives a row of NaN (the kernel never reads outside the table).
#[allow(clippy::too_many_arguments)]
pub fn get_rows(
    k: &Kernels,
    out: &mut DeviceBuf,
    table: &DeviceBuf,
    ty: RowType,
    rows: usize,
    ncols: usize,
    ids: &DeviceBuf,
    n: usize,
    s: &Stream,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    out.check_len::<f32>(n * ncols)?;
    table.check_len::<u8>(rows * ncols * ty.size())?;
    ids.check_len::<u32>(n)?;
    let name = match ty {
        RowType::F32 => "get_rows_f32",
        RowType::F16 => "get_rows_f16",
        RowType::Bf16 => "get_rows_bf16",
    };
    let f = k.function("basic", name)?;
    let (nn, nc, nr) = (u32_arg(n)?, u32_arg(ncols)?, u32_arg(rows)?);
    let mut b = s.inner.launch_builder(&f);
    b.arg(out.raw_mut()).arg(table.raw()).arg(ids.raw());
    b.arg(&nn).arg(&nc).arg(&nr);
    // SAFETY: matches `get_rows_*(float*, const T*, const uint*, uint, uint, uint)` with `T` of
    // `ty`'s size; `table` holds `rows × ncols` elements, `ids` `n`, `out` `n × ncols` (checked);
    // the kernel bounds-checks every id.
    unsafe { b.launch(k.grid_1d(n * ncols)) }.map_err(launch_err)?;
    Ok(())
}

/// GPU per-row argmax (`k == 1`, ties to lower column index): writes packed `[idx, f32_bits(val)]`
/// pairs (`2 * rows` u32) into `out_u32`.
#[allow(clippy::too_many_arguments)]
pub fn argmax_rows(
    k: &Kernels,
    x: &DeviceBuf,
    rows: usize,
    cols: usize,
    part_idx: &mut DeviceBuf,
    part_val: &mut DeviceBuf,
    out_u32: &mut DeviceBuf,
    s: &Stream,
) -> Result<()> {
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    let parts = cols.div_ceil(4096).clamp(1, 128);
    x.check_len::<f32>(rows * cols)?;
    part_idx.check_len::<u32>(rows * parts)?;
    part_val.check_len::<f32>(rows * parts)?;
    out_u32.check_len::<u32>(2 * rows)?;
    let (nc, np) = (u32_arg(cols)?, u32_arg(parts)?);
    let f1 = k.function("basic", "argmax_rows_stage1")?;
    let cfg1 = LaunchConfig {
        grid_dim: (np, u32_arg(rows)?, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut b1 = s.inner.launch_builder(&f1);
    b1.arg(part_idx.raw_mut())
        .arg(part_val.raw_mut())
        .arg(x.raw())
        .arg(&nc)
        .arg(&np);
    // SAFETY: matches `argmax_rows_stage1(uint*, float*, const float*, uint, uint)`;
    // `x` holds `rows × cols`, `part_idx`/`part_val` hold `rows × parts` (checked above).
    unsafe { b1.launch(cfg1) }.map_err(launch_err)?;

    let f2 = k.function("basic", "argmax_rows_stage2")?;
    let cfg2 = LaunchConfig {
        grid_dim: (u32_arg(rows)?, 1, 1),
        block_dim: (if parts <= 64 { 64 } else { 128 }, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut b2 = s.inner.launch_builder(&f2);
    b2.arg(out_u32.raw_mut())
        .arg(part_idx.raw())
        .arg(part_val.raw())
        .arg(&np);
    // SAFETY: matches `argmax_rows_stage2(uint*, const uint*, const float*, uint)`;
    // `out_u32` holds `2 * rows` u32 and `part_*` hold `rows × parts` (checked above).
    unsafe { b2.launch(cfg2) }.map_err(launch_err)?;
    Ok(())
}

/// GPU per-row top-`k` (`1 <= k <= 64`, `cols.div_ceil(4096) * k <= 4096`, ties to lower column):
/// writes `rows × k` packed `[idx, f32_bits(val)]` pairs (`2 * rows * k` u32) into `out_u32`.
#[allow(clippy::too_many_arguments)]
pub fn topk_rows(
    k: &Kernels,
    x: &DeviceBuf,
    rows: usize,
    cols: usize,
    top_k: usize,
    part_idx: &mut DeviceBuf,
    part_val: &mut DeviceBuf,
    out_u32: &mut DeviceBuf,
    s: &Stream,
) -> Result<()> {
    if rows == 0 || cols == 0 || top_k == 0 {
        return Ok(());
    }
    let parts = cols.div_ceil(4096).max(1);
    let n_cand = parts * top_k;
    if top_k > 64 || n_cand > 4096 {
        return Err(CudaError::Kernel(format!(
            "topk_rows: unsupported top_k={top_k}, parts={parts} (n_cand={n_cand} > 4096)"
        )));
    }
    x.check_len::<f32>(rows * cols)?;
    part_idx.check_len::<u32>(rows * n_cand)?;
    part_val.check_len::<f32>(rows * n_cand)?;
    out_u32.check_len::<u32>(2 * rows * top_k)?;
    let (nc, np, ku, ncu) = (
        u32_arg(cols)?,
        u32_arg(parts)?,
        u32_arg(top_k)?,
        u32_arg(n_cand)?,
    );
    let f1 = k.function("basic", "topk_rows_stage1")?;
    let cfg1 = LaunchConfig {
        grid_dim: (np, u32_arg(rows)?, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut b1 = s.inner.launch_builder(&f1);
    b1.arg(part_idx.raw_mut())
        .arg(part_val.raw_mut())
        .arg(x.raw())
        .arg(&nc)
        .arg(&np)
        .arg(&ku);
    // SAFETY: matches `topk_rows_stage1(uint*, float*, const float*, uint, uint, uint)`;
    // `x` holds `rows × cols` and `part_*` hold `rows × parts × top_k` (checked above).
    unsafe { b1.launch(cfg1) }.map_err(launch_err)?;

    let f2 = k.function("basic", "topk_rows_stage2")?;
    let cfg2 = LaunchConfig {
        grid_dim: (u32_arg(rows)?, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut b2 = s.inner.launch_builder(&f2);
    b2.arg(out_u32.raw_mut())
        .arg(part_idx.raw())
        .arg(part_val.raw())
        .arg(&ncu)
        .arg(&ku);
    // SAFETY: matches `topk_rows_stage2(uint*, const uint*, const float*, uint, uint)`;
    // `n_cand <= 4096` (checked above) and `out_u32` holds `2 * rows * top_k` u32.
    unsafe { b2.launch(cfg2) }.map_err(launch_err)?;
    Ok(())
}
