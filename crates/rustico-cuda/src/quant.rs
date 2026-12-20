//! Quantized weights in VRAM and their products: the matvec kernel for small batches (decode,
//! up to 8 tokens per weight read) and, for larger batches, dequantization of row tiles to f32
//! followed by cuBLAS SGEMM (prefill).
//!
//! The public functions work on whole buffers; the crate-internal `*_view` ones on device views,
//! so the blocks can address sub-matrices (one expert of a 3-D tensor) and buffer offsets.

use std::sync::{Arc, Mutex};

use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, sys::cublasOperation_t};
use cudarc::driver::{CudaView, CudaViewMut, LaunchConfig, PushKernelArg};
use rustico_gguf::GgmlType;

use crate::device::Stream;
use crate::kernels::Kernels;
use crate::pool::{DeviceBuf, MemPool};
use crate::{CudaError, Result};

/// The three kernel names (dequant, matvec, gather) of the types with CUDA kernels.
fn names(ty: GgmlType) -> Option<[&'static str; 3]> {
    macro_rules! k {
        ($s:literal) => {
            [
                concat!("dequant_", $s),
                concat!("matvec_", $s),
                concat!("gather_", $s),
            ]
        };
    }
    Some(match ty {
        GgmlType::F32 => k!("f32"),
        GgmlType::F16 => k!("f16"),
        GgmlType::BF16 => k!("bf16"),
        GgmlType::Q4_0 => k!("q4_0"),
        GgmlType::Q8_0 => k!("q8_0"),
        GgmlType::IQ4_NL => k!("iq4_nl"),
        GgmlType::Q4_K => k!("q4_k"),
        GgmlType::Q5_K => k!("q5_k"),
        GgmlType::Q6_K => k!("q6_k"),
        GgmlType::IQ2_XXS => k!("iq2_xxs"),
        GgmlType::IQ2_XS => k!("iq2_xs"),
        GgmlType::IQ2_S => k!("iq2_s"),
        GgmlType::IQ3_XXS => k!("iq3_xxs"),
        GgmlType::IQ3_S => k!("iq3_s"),
        GgmlType::IQ1_S => k!("iq1_s"),
        GgmlType::IQ1_M => k!("iq1_m"),
        GgmlType::IQ4_XS => k!("iq4_xs"),
        _ => return None,
    })
}

/// The integer-dot matvec kernels (`mmvq.cu`) of `ty` for 1, 2, 4 and 8 tokens per block.
fn mmvq_names(ty: GgmlType) -> Option<[&'static str; 4]> {
    macro_rules! k {
        ($s:literal) => {
            [
                concat!("mmvq_", $s, "_1"),
                concat!("mmvq_", $s, "_2"),
                concat!("mmvq_", $s, "_4"),
                concat!("mmvq_", $s, "_8"),
            ]
        };
    }
    Some(match ty {
        GgmlType::Q8_0 => k!("q8_0"),
        GgmlType::Q4_K => k!("q4_k"),
        GgmlType::Q5_K => k!("q5_k"),
        GgmlType::Q6_K => k!("q6_k"),
        GgmlType::IQ2_XXS => k!("iq2_xxs"),
        GgmlType::IQ2_XS => k!("iq2_xs"),
        GgmlType::IQ2_S => k!("iq2_s"),
        GgmlType::IQ3_XXS => k!("iq3_xxs"),
        GgmlType::IQ3_S => k!("iq3_s"),
        GgmlType::IQ1_M => k!("iq1_m"),
        GgmlType::IQ4_XS => k!("iq4_xs"),
        _ => return None,
    })
}

/// Threads of the integer-dot kernel on one row of `cols` values of `ty` (`cols / qk · qi / vdr`,
/// the kernels' `MV` table): up to 64, the short-row kernels ([`mmvq_warp_kernels`]).
fn mmvq_threads_per_row(ty: GgmlType, cols: usize) -> usize {
    let per_block = match ty {
        GgmlType::Q8_0 => 4,
        GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K => 16,
        GgmlType::IQ1_M => 8,
        _ => 8, // IQ2_*, IQ3_* (qi 16, vdr 2), IQ4_XS (qi 32, vdr 4)
    };
    cols / ty.block_size() as usize * per_block
}

/// The short-row kernels of `ty` for rows of `cols` values: (one token, grouped, rows per block),
/// one warp per row up to 32 threads, two up to 64 (`mmvq_warp_rows`); `None` for longer rows.
fn mmvq_warp_kernels(ty: GgmlType, cols: usize) -> Option<(&'static str, &'static str, usize)> {
    macro_rules! k {
        ($s:literal) => {
            [
                (
                    concat!("mmvq_", $s, "_1w"),
                    concat!("mmvq_grouped_", $s, "_w"),
                    4,
                ),
                (
                    concat!("mmvq_", $s, "_1w2"),
                    concat!("mmvq_grouped_", $s, "_w2"),
                    2,
                ),
            ]
        };
    }
    let forms = match ty {
        GgmlType::Q8_0 => k!("q8_0"),
        GgmlType::Q4_K => k!("q4_k"),
        GgmlType::Q5_K => k!("q5_k"),
        GgmlType::Q6_K => k!("q6_k"),
        GgmlType::IQ2_XXS => k!("iq2_xxs"),
        GgmlType::IQ2_XS => k!("iq2_xs"),
        GgmlType::IQ2_S => k!("iq2_s"),
        GgmlType::IQ3_XXS => k!("iq3_xxs"),
        GgmlType::IQ3_S => k!("iq3_s"),
        GgmlType::IQ1_M => k!("iq1_m"),
        GgmlType::IQ4_XS => k!("iq4_xs"),
        _ => return None,
    };
    match mmvq_threads_per_row(ty, cols) {
        0..=32 => Some(forms[0]),
        33..=64 => Some(forms[1]),
        _ => None,
    }
}

/// Low-register single-token grouped MMVQ (K4.2): when `broadcast` is true, every pair reads
/// `xq` row 0 (no `gather_rows_f32` needed for `n == 1` decode); otherwise pair `p` reads `xq[p]`.
///
/// # Safety
/// Every pointer in `wptr` (`nz * np` u64) must address valid `rows × row_bytes` weights.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn mmvq_grouped_n1(
    k: &Kernels,
    y: &mut CudaViewMut<'_, u8>,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    wptr: &CudaView<'_, u8>,
    xq: &CudaView<'_, u8>,
    np: usize,
    nz: usize,
    broadcast: bool,
    s: &Stream,
) -> Result<()> {
    if np == 0 || nz == 0 {
        return Ok(());
    }
    let fallback = match ty {
        GgmlType::Q8_0 => "mmvq_grouped_q8_0",
        GgmlType::Q4_K => "mmvq_grouped_q4_k",
        GgmlType::Q5_K => "mmvq_grouped_q5_k",
        GgmlType::Q6_K => "mmvq_grouped_q6_k",
        GgmlType::IQ2_XXS => "mmvq_grouped_iq2_xxs",
        GgmlType::IQ2_XS => "mmvq_grouped_iq2_xs",
        GgmlType::IQ2_S => "mmvq_grouped_iq2_s",
        GgmlType::IQ3_XXS => "mmvq_grouped_iq3_xxs",
        GgmlType::IQ3_S => "mmvq_grouped_iq3_s",
        GgmlType::IQ1_M => "mmvq_grouped_iq1_m",
        GgmlType::IQ4_XS => "mmvq_grouped_iq4_xs",
        _ => return Err(CudaError::Kernel(format!("no mmvq_grouped for {ty}"))),
    };
    let row_bytes = row_bytes_of(ty, cols)?;
    let xq_need = if broadcast {
        cols / 32 * Q8_1_BYTES
    } else {
        np * cols / 32 * Q8_1_BYTES
    };
    if cols % 256 != 0
        || wptr.len() < np * nz * 8
        || xq.len() < xq_need
        || y.len() < np * nz * rows * 4
    {
        return Err(CudaError::Kernel("mmvq_grouped_n1: bad shape".into()));
    }
    let (name, rpb) = match mmvq_warp_kernels(ty, cols) {
        Some((_, g, rpb)) => (g, rpb),
        None => (fallback, if ty == GgmlType::IQ1_M { 2 } else { 1 }),
    };
    let f = k.function("mmvq", name)?;
    let (nr, nc, rb, npp, bc) = (
        rows as u32,
        cols as u32,
        row_bytes as u32,
        np as u32,
        u32::from(broadcast),
    );
    let cfg = LaunchConfig {
        grid_dim: (rows.div_ceil(rpb) as u32, np as u32, nz as u32),
        block_dim: (32, 4, 1),
        shared_mem_bytes: 0,
    };
    let mut b = s.inner.launch_builder(&f);
    b.arg(y).arg(wptr).arg(xq);
    b.arg(&nr).arg(&nc).arg(&rb).arg(&npp).arg(&bc);
    // SAFETY: matches `mmvq_grouped_*(float*, const u64*, const u8*, uint×5)`; sizes checked.
    unsafe { b.launch(cfg) }?;
    Ok(())
}

/// Per-expert multi-token grouped MMVQ (K4.2): group `g < ng` multiplies matrix `wptr[z*ng + g]`
/// (`rows × cols` of type `ty`) by `xq[tok[off[g]..off[g+1]]]` (at most 4 tokens per group) and
/// writes `y[(z * np + out_row[p]) * rows]`, reading each expert's weights ONCE across its tokens.
///
/// # Safety
/// Every pointer in `wptr` (`nz * ng` u64) must address valid `rows × row_bytes` weights; `off`
/// holds `ng + 1` offsets with `1 <= off[g+1] - off[g] <= 4`; `tok` and `out_row` hold valid
/// indices into `xq` and `y`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn mmvq_grouped_multi(
    k: &Kernels,
    y: &mut CudaViewMut<'_, u8>,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    wptr: &CudaView<'_, u8>,
    xq: &CudaView<'_, u8>,
    off: &CudaView<'_, u8>,
    tok: &CudaView<'_, u8>,
    out_row: &CudaView<'_, u8>,
    np: usize,
    ng: usize,
    nz: usize,
    s: &Stream,
) -> Result<()> {
    if np == 0 || ng == 0 || nz == 0 {
        return Ok(());
    }
    macro_rules! gm {
        ($s:literal) => {
            [
                concat!("mmvq_grouped_multi_", $s, "_w"),
                concat!("mmvq_grouped_multi_", $s, "_w2"),
                concat!("mmvq_grouped_multi_", $s),
            ]
        };
    }
    let names = match ty {
        GgmlType::Q8_0 => gm!("q8_0"),
        GgmlType::Q4_K => gm!("q4_k"),
        GgmlType::Q5_K => gm!("q5_k"),
        GgmlType::Q6_K => gm!("q6_k"),
        GgmlType::IQ2_XXS => gm!("iq2_xxs"),
        GgmlType::IQ2_XS => gm!("iq2_xs"),
        GgmlType::IQ2_S => gm!("iq2_s"),
        GgmlType::IQ3_XXS => gm!("iq3_xxs"),
        GgmlType::IQ3_S => gm!("iq3_s"),
        GgmlType::IQ1_M => gm!("iq1_m"),
        GgmlType::IQ4_XS => gm!("iq4_xs"),
        _ => return Err(CudaError::Kernel(format!("no mmvq_grouped_multi for {ty}"))),
    };
    let row_bytes = row_bytes_of(ty, cols)?;
    if cols % 256 != 0
        || wptr.len() < ng * nz * 8
        || off.len() < (ng + 1) * 4
        || tok.len() < np * 4
        || out_row.len() < np * 4
        || y.len() < np * nz * rows * 4
    {
        return Err(CudaError::Kernel("mmvq_grouped_multi: bad shape".into()));
    }
    let (name, rpb) = match mmvq_threads_per_row(ty, cols) {
        0..=32 => (names[0], 4usize),
        33..=64 => (names[1], 2usize),
        _ => (names[2], 1usize),
    };
    let f = k.function("mmvq", name)?;
    let (nr, nc, rb, npp, ngg) = (
        rows as u32,
        cols as u32,
        row_bytes as u32,
        np as u32,
        ng as u32,
    );
    let cfg = LaunchConfig {
        grid_dim: (rows.div_ceil(rpb) as u32, ng as u32, nz as u32),
        block_dim: (32, 4, 1),
        shared_mem_bytes: 0,
    };
    let mut b = s.inner.launch_builder(&f);
    b.arg(y).arg(wptr).arg(xq).arg(off).arg(tok).arg(out_row);
    b.arg(&nr).arg(&nc).arg(&rb).arg(&npp).arg(&ngg);
    // SAFETY: matches `mmvq_grouped_multi_*(float*, const u64*, const u8*, const uint*×3, uint×5)`;
    // sizes checked above and matrix/index validity is the caller's contract.
    unsafe { b.launch(cfg) }?;
    Ok(())
}

/// `yq` ← q8_1(silu(gu[..half]) · gu[half..2·half]) (half a multiple of 32).
pub(crate) fn swiglu_q8_1(
    k: &Kernels,
    yq: &mut CudaViewMut<'_, u8>,
    gu: &CudaView<'_, u8>,
    half: usize,
    s: &Stream,
) -> Result<()> {
    if half % 32 != 0 || yq.len() < half / 32 * Q8_1_BYTES {
        return Err(CudaError::Kernel("swiglu_q8_1: bad shape".into()));
    }
    need(gu.len(), 2 * half)?;
    let f = k.function("mmvq", "swiglu_q8_1")?;
    let h = half as u64;
    let mut b = s.inner.launch_builder(&f);
    b.arg(yq).arg(gu).arg(&h);
    let cfg = LaunchConfig {
        grid_dim: (half.div_ceil(256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: matches `swiglu_q8_1(u8*, const float*, u64)`; gu holds 2·half f32, yq half / 32
    // blocks (checked); half is a multiple of 32, so warps are whole or absent.
    unsafe { b.launch(cfg) }?;
    Ok(())
}

/// Whether `ty` has an integer-dot (q8_1 activations) matvec kernel.
pub fn has_mmvq(ty: GgmlType) -> bool {
    mmvq_names(ty).is_some()
}

/// Type suffix of the int8 tensor-core kernels (`mmq.cu`) of `ty`.
fn mmq_type(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::Q4_0 => "q4_0",
        GgmlType::Q8_0 => "q8_0",
        GgmlType::IQ4_NL => "iq4_nl",
        GgmlType::Q4_K => "q4_k",
        GgmlType::Q5_K => "q5_k",
        GgmlType::Q6_K => "q6_k",
        GgmlType::IQ2_XXS => "iq2_xxs",
        GgmlType::IQ2_XS => "iq2_xs",
        GgmlType::IQ2_S => "iq2_s",
        GgmlType::IQ3_XXS => "iq3_xxs",
        GgmlType::IQ3_S => "iq3_s",
        GgmlType::IQ1_S => "iq1_s",
        GgmlType::IQ1_M => "iq1_m",
        GgmlType::IQ4_XS => "iq4_xs",
        _ => return None,
    })
}

/// An MMQ tile shape: `warps` × 16 weight rows by `bn` tokens.
#[derive(Clone, Copy, Debug)]
struct MmqCfg {
    warps: usize,
    bn: usize,
}

impl MmqCfg {
    fn rows(self) -> usize {
        16 * self.warps
    }
    /// Dynamic shared memory (`MmqSmem<BM, BN>` in mmq.cu).
    fn smem(self) -> u32 {
        const KC: usize = 256; // MMQ_KC
        let (bm, bn, spc) = (self.rows(), self.bn, KC / 32);
        ((bm + bn) * (KC + 16) + bm * (2 * spc + 1) * 4 + (bm + 2 * bn) * (spc + 1) * 4) as u32
    }
    fn name(self, ty: GgmlType, grouped: bool) -> String {
        format!(
            "mmq_{}{}_{}_{}",
            if grouped { "grouped_" } else { "" },
            mmq_type(ty).expect("checked"),
            self.warps,
            self.bn
        )
    }
}

/// The tile shape for `rows × n` outputs: the large tiles above 64 tokens when they still give
/// two blocks per SM, else the small ones (`RUSTICO_MMQ_CFG=4x64|8x128` forces one, for measurements).
fn mmq_cfg(k: &Kernels, rows: usize, n: usize) -> MmqCfg {
    const SMALL: MmqCfg = MmqCfg { warps: 4, bn: 64 };
    const LARGE: MmqCfg = MmqCfg { warps: 8, bn: 128 };
    match std::env::var("RUSTICO_MMQ_CFG").as_deref() {
        Ok("4x64") => return SMALL,
        Ok("8x128") => return LARGE,
        _ => {}
    }
    let sms = k.device().info().sm_count.max(1) as usize;
    if n > SMALL.bn && rows.div_ceil(LARGE.rows()) * n.div_ceil(LARGE.bn) >= 2 * sms {
        LARGE
    } else {
        SMALL
    }
}

/// The kernel `name` of module mmq, with its dynamic shared memory allowed (above 48 KiB it
/// must be set per function).
fn mmq_function(k: &Kernels, name: String, smem: u32) -> Result<cudarc::driver::CudaFunction> {
    let name: &'static str = MMQ_NAMES.with(|m| {
        *m.borrow_mut()
            .entry(name.clone())
            .or_insert_with(|| Box::leak(name.into_boxed_str()))
    });
    let f = k.function("mmq", name)?;
    f.set_attribute(
        cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        smem as i32,
    )
    .map_err(|e| CudaError::Kernel(format!("{name}: shared memory {smem}: {e:?}")))?;
    Ok(f)
}

thread_local! {
    /// Interned kernel names (the kernel cache is keyed by `&'static str`).
    static MMQ_NAMES: std::cell::RefCell<std::collections::HashMap<String, &'static str>> =
        Default::default();
}

/// Whether the MMQ kernels can multiply `ty` with `cols` columns on this device (int8 tensor
/// cores of sm_80+, whole 256-column stages).
pub fn has_mmq(k: &Kernels, ty: GgmlType, cols: usize) -> bool {
    let (major, _) = k.device().info().compute_capability;
    major >= 8 && cols % 256 == 0 && mmq_type(ty).is_some()
}

/// `y[t] = W · x[t]` for `n` tokens with the int8 tensor-core kernel, `xq` the q8_1 activations
/// (`n × cols / 32` blocks). Check [`has_mmq`] first.
pub(crate) fn mmq_view(
    k: &Kernels,
    y: &mut CudaViewMut<'_, u8>,
    w: &WView<'_>,
    xq: &CudaView<'_, u8>,
    n: usize,
    s: &Stream,
) -> Result<()> {
    if n == 0 || w.rows == 0 {
        return Ok(());
    }
    if !has_mmq(k, w.ty, w.cols) || xq.len() < n * w.cols / 32 * Q8_1_BYTES {
        return Err(CudaError::Kernel(format!(
            "mmq: bad shape or type {}",
            w.ty
        )));
    }
    need(y.len(), n * w.rows)?;
    let c = mmq_cfg(k, w.rows, n);
    let f = mmq_function(k, c.name(w.ty, false), c.smem())?;
    let (nr, nc, rb, nn) = (w.rows as u32, w.cols as u32, w.row_bytes as u32, n as u32);
    let cfg = LaunchConfig {
        grid_dim: (w.rows.div_ceil(c.rows()) as u32, n.div_ceil(c.bn) as u32, 1),
        block_dim: (32 * c.warps as u32, 1, 1),
        shared_mem_bytes: c.smem(),
    };
    let mut b = s.inner.launch_builder(&f);
    b.arg(y).arg(&w.data).arg(xq);
    b.arg(&nr).arg(&nc).arg(&rb).arg(&nn);
    // SAFETY: matches `mmq_*(float*, const u8*, const u8*, uint rows, uint cols,
    // uint row_bytes, uint n)`; the weight view holds `rows × row_bytes` bytes of whole blocks
    // (cols a multiple of 256, checked), xq `n × cols / 32` q8_1 blocks and y `n × rows` f32
    // (checked); rows past the matrix are clamped and tokens past `n` read as zero and are not
    // written; the shared memory is the kernel's `MmqSmem` for this tile shape (allowed above).
    unsafe { b.launch(cfg) }?;
    Ok(())
}

/// Experts of one layer in one launch (arrays as device bytes: `wptr` u64, the others u32):
/// group `z < groups` multiplies the matrix at `wptr[z]`
/// (`rows × cols` of type `ty`) by the q8_1 rows `tok[off[z] .. off[z+1]]` of `xq` and writes
/// rows `out_row[off[z] ..]` of `y` (leading dimension `ldy`). `max_group` bounds
/// `off[z+1] − off[z]`.
///
/// # Safety
/// `wptr`, `off` (groups + 1 entries), `tok` and `out_row` are device arrays as described, every
/// matrix pointer addresses `rows × row_bytes` bytes that stay alive until the kernel has run,
/// every `tok` entry is a row of `xq` and every `out_row` entry a row of `y`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn mmq_grouped(
    k: &Kernels,
    y: &mut CudaViewMut<'_, u8>,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    ldy: usize,
    wptr: &CudaView<'_, u8>,
    xq: &CudaView<'_, u8>,
    off: &CudaView<'_, u8>,
    tok: &CudaView<'_, u8>,
    out_row: &CudaView<'_, u8>,
    groups: usize,
    max_group: usize,
    s: &Stream,
) -> Result<()> {
    if groups == 0 || max_group == 0 {
        return Ok(());
    }
    if !has_mmq(k, ty, cols) || wptr.len() < 8 * groups || off.len() < 4 * (groups + 1) {
        return Err(CudaError::Kernel(format!(
            "mmq_grouped: bad shape or type {ty}"
        )));
    }
    let row_bytes = cols / ty.block_size() as usize * ty.type_size() as usize;
    let c = mmq_cfg(k, rows, max_group);
    let f = mmq_function(k, c.name(ty, true), c.smem())?;
    let (nr, nc, rb, ld) = (rows as u32, cols as u32, row_bytes as u32, ldy as u32);
    let cfg = LaunchConfig {
        grid_dim: (
            rows.div_ceil(c.rows()) as u32,
            max_group.div_ceil(c.bn) as u32,
            groups as u32,
        ),
        block_dim: (32 * c.warps as u32, 1, 1),
        shared_mem_bytes: c.smem(),
    };
    let mut b = s.inner.launch_builder(&f);
    b.arg(y).arg(wptr).arg(xq).arg(off).arg(tok).arg(out_row);
    b.arg(&nr).arg(&nc).arg(&rb).arg(&ld);
    // SAFETY: matches `mmq_grouped_*(float*, const u64*, const u8*, const uint*, const uint*,
    // const uint*, uint rows, uint cols, uint row_bytes, uint ldy)`; the arrays are as the
    // caller guarantees; blocks past a group's tokens return before touching memory.
    unsafe { b.launch(cfg) }?;
    Ok(())
}

/// Bytes of one q8_1 block (f16 scale, f16 scaled sum, 32 int8).
pub const Q8_1_BYTES: usize = 36;

/// `xq` ← q8_1 quantization of `n × cols` f32 values (cols a multiple of 32).
pub(crate) fn quantize_q8_1(
    k: &Kernels,
    xq: &mut CudaViewMut<'_, u8>,
    x: &CudaView<'_, u8>,
    n: usize,
    cols: usize,
    s: &Stream,
) -> Result<()> {
    if cols % 32 != 0 {
        return Err(CudaError::Kernel(format!("q8_1: {cols} columns")));
    }
    let total = n * cols;
    need(x.len(), total)?;
    if xq.len() < total / 32 * Q8_1_BYTES {
        return Err(CudaError::Kernel("q8_1: output too small".into()));
    }
    let f = k.function("mmvq", "quantize_q8_1")?;
    let t = total as u64;
    let mut b = s.inner.launch_builder(&f);
    b.arg(xq).arg(x).arg(&t);
    let cfg = LaunchConfig {
        grid_dim: (total.div_ceil(256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: matches `quantize_q8_1(u8*, const float*, u64)`; x holds `total` f32 (checked),
    // xq `total / 32` blocks of 36 bytes (checked); total is a multiple of 32, so every warp is
    // whole or absent.
    unsafe { b.launch(cfg) }?;
    Ok(())
}

/// `y[t] = W · x[t]` for `n` tokens with the integer-dot kernel, `xq` the q8_1 activations.
pub(crate) fn mmvq_view(
    k: &Kernels,
    y: &mut CudaViewMut<'_, u8>,
    w: &WView<'_>,
    xq: &CudaView<'_, u8>,
    n: usize,
    s: &Stream,
) -> Result<()> {
    if n == 0 || w.rows == 0 {
        return Ok(());
    }
    let names =
        mmvq_names(w.ty).ok_or_else(|| CudaError::Kernel(format!("no mmvq for {}", w.ty)))?;
    if w.cols % w.ty.block_size() as usize != 0 || xq.len() < n * w.cols / 32 * Q8_1_BYTES {
        return Err(CudaError::Kernel("mmvq: bad shape".into()));
    }
    need(y.len(), n * w.rows)?;
    if n == 1
        && let Some((one, _, rpb)) = mmvq_warp_kernels(w.ty, w.cols)
    {
        let f = k.function("mmvq", one)?;
        let (nr, ncol, rb) = (w.rows as u32, w.cols as u32, w.row_bytes as u32);
        let cfg = LaunchConfig {
            grid_dim: (w.rows.div_ceil(rpb) as u32, 1, 1),
            block_dim: (32, 4, 1),
            shared_mem_bytes: 0,
        };
        let mut b = s.inner.launch_builder(&f);
        b.arg(y).arg(&w.data).arg(xq);
        b.arg(&nr).arg(&ncol).arg(&rb);
        // SAFETY: matches `mmvq_*_1w(float*, const u8*, const u8*, uint rows, uint cols,
        // uint row_bytes)`; the weight view holds `rows × row_bytes` bytes of whole blocks, xq
        // `cols / 32` q8_1 blocks and y `rows` f32 (checked above); one or two warps per row.
        unsafe { b.launch(cfg) }?;
        return Ok(());
    }
    let (name, nc) = match n {
        1 => (names[0], 1),
        2 => (names[1], 2),
        3 | 4 => (names[2], 4),
        _ => (names[3], 8),
    };
    let rpb = if nc == 1 {
        if w.ty == GgmlType::IQ1_M { 2 } else { 1 }
    } else {
        2
    };
    let warps = 4; // the kernel's nwarps (the same at every NC: batch-invariant rows)
    let f = k.function("mmvq", name)?;
    let (nr, ncol, rb, nn) = (w.rows as u32, w.cols as u32, w.row_bytes as u32, n as u32);
    let cfg = LaunchConfig {
        grid_dim: (w.rows.div_ceil(rpb) as u32, n.div_ceil(nc) as u32, 1),
        block_dim: (32, warps, 1),
        shared_mem_bytes: 0,
    };
    let mut b = s.inner.launch_builder(&f);
    b.arg(y).arg(&w.data).arg(xq);
    b.arg(&nr).arg(&ncol).arg(&rb).arg(&nn);
    // SAFETY: matches `mmvq_*(float*, const u8*, const u8*, uint rows, uint cols,
    // uint row_bytes, uint n)`; the weight view holds `rows × row_bytes` bytes of whole blocks,
    // xq `n × cols / 32` q8_1 blocks and y `n × rows` f32 (checked); the block size is the one
    // the kernel was compiled for (its static shared memory included).
    unsafe { b.launch(cfg) }?;
    Ok(())
}

/// Whether `ty` has dequantization and matvec kernels.
pub fn is_supported(ty: GgmlType) -> bool {
    names(ty).is_some()
}

/// A weight matrix (`rows × cols`, GGUF layout) in device memory. A 3-D tensor of `n` matrices
/// is stored as one matrix of `n × rows` rows (see [`QMatrix::sub`]).
pub struct QMatrix {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    row_bytes: usize,
    data: Storage,
}

/// Bytes of a matrix: its own pool buffer, or a range of a [`WeightArena`] chunk.
enum Storage {
    Own(DeviceBuf),
    Shared {
        chunk: Arc<DeviceBuf>,
        off: usize,
        len: usize,
    },
}

impl Storage {
    fn view(&self) -> CudaView<'_, u8> {
        match self {
            Storage::Own(b) => b.raw().slice(..),
            Storage::Shared { chunk, off, len } => chunk.raw().slice(*off..*off + *len),
        }
    }
}

/// Packs weights that live for the whole run into large pool chunks, so each tensor costs its
/// own bytes (256-byte aligned) instead of a pool size class (2 MiB multiples above 1 MiB).
/// Tensors of at least `own_min` bytes get a pool buffer of their own (rounding ≤ 2 MiB on
/// ≥ 16 MiB: < 12.5%); the others go first-fit into the open chunks.
pub struct WeightArena {
    chunk_bytes: usize,
    own_min: usize,
    chunks: Mutex<Vec<(Arc<DeviceBuf>, usize)>>,
}

/// Alignment of the tensors in an arena chunk.
pub const ARENA_ALIGN: usize = 256;
/// Default chunk size of the arena.
pub const ARENA_CHUNK: usize = 64 << 20;
/// Tensors this large get their own pool buffer.
pub const ARENA_OWN_MIN: usize = 16 << 20;

impl Default for WeightArena {
    fn default() -> Self {
        Self::new(ARENA_CHUNK, ARENA_OWN_MIN)
    }
}

impl WeightArena {
    pub fn new(chunk_bytes: usize, own_min: usize) -> Self {
        Self {
            chunk_bytes,
            own_min: own_min.min(chunk_bytes),
            chunks: Mutex::new(Vec::new()),
        }
    }

    /// Bytes reserved by the chunks and bytes handed out from them.
    pub fn usage(&self) -> (usize, usize) {
        let c = self.chunks.lock().unwrap_or_else(|e| e.into_inner());
        (
            c.iter().map(|(b, _)| b.bytes()).sum(),
            c.iter().map(|(_, u)| *u).sum(),
        )
    }

    /// Uploads `bytes` into the arena.
    fn put(&self, pool: &MemPool, s: &Stream, bytes: &[u8]) -> Result<Storage> {
        let len = bytes.len().max(1);
        if len >= self.own_min {
            let mut b = pool.alloc(len, s)?;
            b.upload(bytes, s)?;
            return Ok(Storage::Own(b));
        }
        let mut chunks = self.chunks.lock().unwrap_or_else(|e| e.into_inner());
        let fit = chunks
            .iter()
            .position(|(c, used)| used.next_multiple_of(ARENA_ALIGN) + len <= c.bytes());
        let i = match fit {
            Some(i) => i,
            None => {
                chunks.push((Arc::new(pool.alloc(self.chunk_bytes, s)?), 0));
                chunks.len() - 1
            }
        };
        let (chunk, used) = &mut chunks[i];
        let off = used.next_multiple_of(ARENA_ALIGN);
        // SAFETY: bytes off .. off + len of the chunk were never handed out, and are handed out
        // only once (to the storage returned here) after this copy completes.
        unsafe { chunk.write_shared(off, bytes, s) }?;
        *used = off + len;
        Ok(Storage::Shared {
            chunk: chunk.clone(),
            off,
            len: bytes.len(),
        })
    }
}

/// Bytes per row of `cols` values of `ty`, checking that the kernels support the shape.
fn row_bytes_of(ty: GgmlType, cols: usize) -> Result<usize> {
    if names(ty).is_none() {
        return Err(CudaError::Kernel(format!(
            "no CUDA kernels for {}",
            ty.name()
        )));
    }
    if cols % 32 != 0 {
        return Err(CudaError::Kernel(format!(
            "{cols} columns: the kernels need a multiple of 32"
        )));
    }
    Ok(ty
        .row_bytes(cols as u64)
        .ok_or_else(|| CudaError::Kernel(format!("{cols} columns of {}", ty.name())))?
        as usize)
}

/// Rows of a [`QMatrix`] as a device view.
pub(crate) struct WView<'a> {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    pub data: CudaView<'a, u8>,
}

impl QMatrix {
    /// Uploads `rows` rows of `cols` values of type `ty` (`bytes`, as stored in GGUF) into its
    /// own pool buffer.
    pub fn upload(
        pool: &MemPool,
        s: &Stream,
        ty: GgmlType,
        cols: usize,
        rows: usize,
        bytes: &[u8],
    ) -> Result<Self> {
        Self::upload_to(None, pool, s, ty, cols, rows, bytes)
    }

    /// A matrix over `data`, which holds (or will hold, once an upload completes) the GGUF bytes
    /// of `rows` rows of `cols` values of type `ty`.
    /// A matrix in bytes `off ..` of a buffer shared with others (several experts uploaded in
    /// one copy).
    pub(crate) fn from_shared(
        ty: GgmlType,
        cols: usize,
        rows: usize,
        chunk: Arc<DeviceBuf>,
        off: usize,
    ) -> Result<Self> {
        let row_bytes = row_bytes_of(ty, cols)?;
        let len = rows * row_bytes;
        if chunk.bytes() < off + len {
            return Err(CudaError::Size {
                need: off + len,
                have: chunk.bytes(),
            });
        }
        Ok(Self {
            ty,
            rows,
            cols,
            row_bytes,
            data: Storage::Shared { chunk, off, len },
        })
    }

    pub fn from_buffer(ty: GgmlType, cols: usize, rows: usize, data: DeviceBuf) -> Result<Self> {
        let row_bytes = row_bytes_of(ty, cols)?;
        if data.bytes() < rows * row_bytes {
            return Err(CudaError::Size {
                need: rows * row_bytes,
                have: data.bytes(),
            });
        }
        Ok(Self {
            ty,
            rows,
            cols,
            row_bytes,
            data: Storage::Own(data),
        })
    }

    /// As [`QMatrix::upload`], into `arena` when given.
    pub fn upload_to(
        arena: Option<&WeightArena>,
        pool: &MemPool,
        s: &Stream,
        ty: GgmlType,
        cols: usize,
        rows: usize,
        bytes: &[u8],
    ) -> Result<Self> {
        let row_bytes = row_bytes_of(ty, cols)?;
        if bytes.len() != rows * row_bytes {
            return Err(CudaError::Size {
                need: rows * row_bytes,
                have: bytes.len(),
            });
        }
        let data = match arena {
            Some(a) => a.put(pool, s, bytes)?,
            None => {
                let mut b = pool.alloc(bytes.len().max(1), s)?;
                b.upload(bytes, s)?;
                Storage::Own(b)
            }
        };
        Ok(Self {
            ty,
            rows,
            cols,
            row_bytes,
            data,
        })
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Bytes in device memory.
    pub fn bytes(&self) -> usize {
        self.rows * self.row_bytes
    }

    /// All rows.
    /// Device address of row `r0`.
    pub(crate) fn device_ptr(&self, r0: usize, s: &Stream) -> u64 {
        use cudarc::driver::DevicePtr;
        let v = self.data.view();
        let (p, _guard) = v.device_ptr(&s.inner);
        p + (r0 * self.row_bytes) as u64
    }

    pub(crate) fn view(&self) -> WView<'_> {
        self.sub(0, self.rows)
    }

    /// Rows `r0 .. r0 + rows` (matrix `i` of a 3-D tensor of `rows`-row matrices: `r0 = i·rows`).
    pub(crate) fn sub(&self, r0: usize, rows: usize) -> WView<'_> {
        assert!(r0 + rows <= self.rows, "rows {r0}+{rows} of {}", self.rows);
        WView {
            ty: self.ty,
            rows,
            cols: self.cols,
            row_bytes: self.row_bytes,
            data: self
                .data
                .view()
                .slice(r0 * self.row_bytes..(r0 + rows) * self.row_bytes),
        }
    }
}

fn need(len_bytes: usize, f32s: usize) -> Result<()> {
    if len_bytes < f32s * 4 {
        return Err(CudaError::Size {
            need: f32s * 4,
            have: len_bytes,
        });
    }
    Ok(())
}

/// Dequantizes rows `r0 .. r0 + rows` of `w` into `out` (`rows × cols` f32).
pub fn dequant(
    k: &Kernels,
    out: &mut DeviceBuf,
    w: &QMatrix,
    r0: usize,
    rows: usize,
    s: &Stream,
) -> Result<()> {
    if r0 + rows > w.rows {
        return Err(CudaError::Size {
            need: r0 + rows,
            have: w.rows,
        });
    }
    dequant_view(k, &mut out.raw_mut().slice_mut(..), &w.sub(r0, rows), s)
}

pub(crate) fn dequant_view(
    k: &Kernels,
    out: &mut CudaViewMut<'_, u8>,
    w: &WView<'_>,
    s: &Stream,
) -> Result<()> {
    if w.rows == 0 {
        return Ok(());
    }
    need(out.len(), w.rows * w.cols)?;
    let f = k.function("quant", names(w.ty).expect("checked at upload")[0])?;
    let (nr, nc, rb) = (w.rows as u32, w.cols as u32, w.row_bytes as u32);
    let mut b = s.inner.launch_builder(&f);
    b.arg(out).arg(&w.data).arg(&nr).arg(&nc).arg(&rb);
    // SAFETY: matches `dequant_*(float*, const u8*, uint rows, uint cols, uint row_bytes)`;
    // the view holds `rows` rows of `row_bytes`, `out` `rows × cols` f32 (checked).
    unsafe { b.launch(k.grid_1d(w.rows * w.cols / 32)) }?;
    Ok(())
}

/// Tokens per weight read in the matvec kernel.
pub const MATVEC_MAX_BATCH: usize = 8;
const MATVEC_WARPS: usize = 8;
const MATVEC_SMEM: usize = 48 << 10;

/// `y[t] = W · x[t]` for `n` tokens (`x`: `n × cols`, `y`: `n × rows`) with the matvec kernel.
pub fn matvec(
    k: &Kernels,
    y: &mut DeviceBuf,
    w: &QMatrix,
    x: &DeviceBuf,
    n: usize,
    s: &Stream,
) -> Result<()> {
    matvec_view_inner(
        k,
        &mut y.raw_mut().slice_mut(..),
        &w.view(),
        &x.raw().slice(..),
        n,
        s,
        true,
    )
}

fn matvec_view_inner(
    k: &Kernels,
    y: &mut CudaViewMut<'_, u8>,
    w: &WView<'_>,
    x: &CudaView<'_, u8>,
    n: usize,
    s: &Stream,
    fast_dense: bool,
) -> Result<()> {
    if n == 0 || w.rows == 0 {
        return Ok(());
    }
    need(x.len(), n * w.cols)?;
    need(y.len(), n * w.rows)?;
    // Coalesced warp-per-row path for 1-value dense types (F32, BF16, F16, K4.1); skipped in
    // `exact` mode so `f32_matvec_matches_its_arithmetic_bit_for_bit` keeps the reference order.
    if fast_dense
        && w.cols % 4 == 0
        && let Some((n1_name, n4_name, n8_name, r1_name)) = match w.ty {
            GgmlType::F32 => Some((
                "matvec_dense_1_f32",
                "matvec_dense_4_f32",
                "matvec_dense_f32",
                "matvec_dense_r1_f32",
            )),
            GgmlType::BF16 => Some((
                "matvec_dense_1_bf16",
                "matvec_dense_4_bf16",
                "matvec_dense_bf16",
                "matvec_dense_r1_bf16",
            )),
            GgmlType::F16 => Some((
                "matvec_dense_1_f16",
                "matvec_dense_4_f16",
                "matvec_dense_f16",
                "matvec_dense_r1_f16",
            )),
            _ => None,
        }
    {
        let (nr, nc, rb, nn) = (w.rows as u32, w.cols as u32, w.row_bytes as u32, n as u32);
        if w.rows == 1 {
            let f = k.function("quant", r1_name)?;
            let cfg = LaunchConfig {
                grid_dim: (1, n.div_ceil(MATVEC_MAX_BATCH) as u32, 1),
                block_dim: (32, MATVEC_WARPS as u32, 1),
                shared_mem_bytes: 0,
            };
            let mut b = s.inner.launch_builder(&f);
            b.arg(y).arg(&w.data).arg(x).arg(&nc).arg(&nn);
            // SAFETY: matches `matvec_dense_r1_*(float*, const u8*, const float*, uint, uint)`.
            unsafe { b.launch(cfg) }?;
            return Ok(());
        }
        let nwarps = if w.rows <= 64 { 1usize } else { 4usize };
        if n == 1 {
            let f = k.function("quant", n1_name)?;
            let cfg = LaunchConfig {
                grid_dim: (w.rows.div_ceil(nwarps) as u32, 1, 1),
                block_dim: (32, nwarps as u32, 1),
                shared_mem_bytes: 0,
            };
            let mut b = s.inner.launch_builder(&f);
            b.arg(y).arg(&w.data).arg(x).arg(&nr).arg(&nc).arg(&rb);
            // SAFETY: matches `matvec_dense_1_*(float*, const u8*, const float*, uint×3)`.
            unsafe { b.launch(cfg) }?;
            return Ok(());
        }
        let (name, nc_step) = if n <= 4 {
            (n4_name, 4usize)
        } else {
            (n8_name, MATVEC_MAX_BATCH)
        };
        let f = k.function("quant", name)?;
        let cfg = LaunchConfig {
            grid_dim: (
                w.rows.div_ceil(nwarps) as u32,
                n.div_ceil(nc_step) as u32,
                1,
            ),
            block_dim: (32, nwarps as u32, 1),
            shared_mem_bytes: 0,
        };
        let mut b = s.inner.launch_builder(&f);
        b.arg(y)
            .arg(&w.data)
            .arg(x)
            .arg(&nr)
            .arg(&nc)
            .arg(&rb)
            .arg(&nn);
        // SAFETY: matches `matvec_dense_[4_]*(float*, const u8*, const float*, uint×4)`.
        unsafe { b.launch(cfg) }?;
        return Ok(());
    }
    let f = k.function("quant", names(w.ty).expect("checked at upload")[1])?;
    // Tokens per block: the staged chunk of x (32 + 1 floats per 32 values) fits in 48 KiB.
    let tok_bytes = w.cols / 32 * 33 * 4;
    let tpb = (MATVEC_SMEM / tok_bytes).min(MATVEC_MAX_BATCH);
    if tpb == 0 {
        return Err(CudaError::Kernel(format!(
            "matvec: {} columns exceed the shared-memory chunk",
            w.cols
        )));
    }
    // Rows per warp: amortize the staging of x over more rows when there are enough blocks.
    let sms = k.device().info().sm_count.max(1) as usize;
    let rpw = (w.rows / (MATVEC_WARPS * sms * 4)).clamp(1, 4);
    let (nr, nc, rb, nn, tb, rp) = (
        w.rows as u32,
        w.cols as u32,
        w.row_bytes as u32,
        n as u32,
        tpb as u32,
        rpw as u32,
    );
    let cfg = LaunchConfig {
        grid_dim: (
            w.rows.div_ceil(MATVEC_WARPS * rpw) as u32,
            n.div_ceil(tpb) as u32,
            1,
        ),
        block_dim: (32, MATVEC_WARPS as u32, 1),
        shared_mem_bytes: (tpb.min(n) * tok_bytes) as u32,
    };
    let mut b = s.inner.launch_builder(&f);
    b.arg(y).arg(&w.data).arg(x);
    b.arg(&nr).arg(&nc).arg(&rb).arg(&nn).arg(&tb).arg(&rp);
    // SAFETY: matches `matvec_*(float*, const u8*, const float*, uint rows, uint cols,
    // uint row_bytes, uint n, uint tpb, uint rpw)`; the weight view holds `rows × row_bytes`
    // bytes, `x` `n × cols` and `y` `n × rows` f32 (checked); each block stages at most `tpb`
    // tokens, which the dynamic shared memory holds.
    unsafe { b.launch(cfg) }?;
    Ok(())
}

/// cuBLAS on one stream, with a small persistent q8_1 scratch for decode matvecs and lazy
/// pool-backed buffers for prefill MMQ activations and dequantized SGEMM tiles (K1.4).
pub struct Blas {
    inner: CudaBlas,
    pool: MemPool,
    /// Persistent scratch for small-batch `quantize_q8_1` (`Q8_BUF_BYTES`, zero allocations on
    /// the decode hot path).
    q8_buf: DeviceBuf,
    /// Small batches with the f32 matvec (the reference's arithmetic) instead of the
    /// integer-dot kernel on q8_1 activations.
    /// Also keeps the SGEMM in full f32: otherwise it runs on TF32 tensor cores (10-bit
    /// mantissa products, f32 accumulation), several times faster for the prefill.
    pub exact: bool,
    /// Batches above the matvec range on the int8 tensor-core kernels (MMQ) where the type has
    /// one; otherwise dequantized tiles + SGEMM. Off with `RUSTICO_NO_MMQ=1` (A/B measurements).
    pub mmq: bool,
    /// Math mode last set on the handle (true: TF32).
    tf32: Option<bool>,
}

/// Persistent q8_1 scratch kept on `Blas` for decode/verify `mmvq` (256 KiB covers up to
/// n = 14, cols = 16384 without touching the pool).
const Q8_BUF_BYTES: usize = 256 << 10;
/// Maximum bytes of dequantized weights per SGEMM tile (allocated lazily on prefill only).
const TILE_BYTES: usize = 16 << 20;

impl Blas {
    pub fn new(pool: &MemPool, s: &Stream) -> Result<Self> {
        let inner = CudaBlas::new(s.inner.clone())
            .map_err(|e| CudaError::Kernel(format!("cuBLAS: {e:?}")))?;
        Ok(Self {
            inner,
            pool: pool.clone(),
            q8_buf: pool.alloc(Q8_BUF_BYTES, s)?,
            exact: false,
            mmq: std::env::var("RUSTICO_NO_MMQ").map_or(true, |v| v != "1"),
            tf32: None,
        })
    }

    /// Sets the handle's math mode to match `exact` (before an SGEMM).
    fn math_mode(&mut self) -> Result<()> {
        let tf32 = !self.exact;
        if self.tf32 != Some(tf32) {
            use cudarc::cublas::sys;
            let mode = if tf32 {
                sys::cublasMath_t::CUBLAS_TF32_TENSOR_OP_MATH
            } else {
                sys::cublasMath_t::CUBLAS_DEFAULT_MATH
            };
            // SAFETY: the handle is alive (owned by `inner`); the call only sets a flag of it.
            let st = unsafe { sys::cublasSetMathMode(*self.inner.handle(), mode) };
            if st != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                return Err(CudaError::Kernel(format!("cublasSetMathMode: {st:?}")));
            }
            self.tf32 = Some(tf32);
        }
        Ok(())
    }
}

/// `y[t] = W · x[t]` for `n` tokens: the matvec kernel for small batches, f32 tiles + SGEMM for
/// larger ones. `blas` must be bound to `s`.
pub fn matmul(
    k: &Kernels,
    blas: &mut Blas,
    y: &mut DeviceBuf,
    w: &QMatrix,
    x: &DeviceBuf,
    n: usize,
    s: &Stream,
) -> Result<()> {
    matmul_view(
        k,
        blas,
        &mut y.raw_mut().slice_mut(..),
        &w.view(),
        &x.raw().slice(..),
        n,
        s,
    )
}

/// Batches up to this size use the matvec kernel.
pub(crate) const SGEMM_MIN_BATCH: usize = 2 * MATVEC_MAX_BATCH + 1;

/// Multiplies `w` by pre-quantized `q8_1` activations `xq` (`n` rows) when `w` supports MMVQ
/// (`n < SGEMM_MIN_BATCH` and `!blas.exact`); falls back to [`matmul_view`] using `x` otherwise
/// (`K4.3`, avoids re-quantizing shared input `x` across parallel projections).
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_view_q8(
    k: &Kernels,
    blas: &mut Blas,
    y: &mut CudaViewMut<'_, u8>,
    w: &WView<'_>,
    x: &CudaView<'_, u8>,
    xq: &CudaView<'_, u8>,
    n: usize,
    s: &Stream,
) -> Result<()> {
    if !blas.exact && n < SGEMM_MIN_BATCH && has_mmvq(w.ty) && w.cols % 256 == 0 {
        let mut t0 = 0;
        while t0 < n {
            let m = (n - t0).min(MATVEC_MAX_BATCH);
            let mut yv = y.slice_mut(t0 * w.rows * 4..(t0 + m) * w.rows * 4);
            let xv = xq.slice(t0 * w.cols / 32 * Q8_1_BYTES..);
            mmvq_view(k, &mut yv, w, &xv, m, s)?;
            t0 += m;
        }
        return Ok(());
    }
    matmul_view(k, blas, y, w, x, n, s)
}

pub(crate) fn matmul_view(
    k: &Kernels,
    blas: &mut Blas,
    y: &mut CudaViewMut<'_, u8>,
    w: &WView<'_>,
    x: &CudaView<'_, u8>,
    n: usize,
    s: &Stream,
) -> Result<()> {
    matmul_view_upto(k, blas, y, w, x, n, s, SGEMM_MIN_BATCH - 1)
}

/// [`matmul_view`] with the integer-dot kernels for up to `mmvq_max` tokens (small matrices,
/// such as the experts', are cheaper read a few times than dequantized for the SGEMM).
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_view_upto(
    k: &Kernels,
    blas: &mut Blas,
    y: &mut CudaViewMut<'_, u8>,
    w: &WView<'_>,
    x: &CudaView<'_, u8>,
    n: usize,
    s: &Stream,
    mmvq_max: usize,
) -> Result<()> {
    let mmvq = !blas.exact && has_mmvq(w.ty) && w.cols % 256 == 0;
    if n < SGEMM_MIN_BATCH || (mmvq && n <= mmvq_max) {
        if mmvq {
            let xq_len = n * w.cols / 32 * Q8_1_BYTES;
            let mut tmp = if xq_len > blas.q8_buf.bytes() {
                Some(blas.pool.alloc(xq_len, s)?)
            } else {
                None
            };
            let qbuf = tmp.as_mut().unwrap_or(&mut blas.q8_buf);
            let mut xq = qbuf.raw_mut().slice_mut(..xq_len);
            quantize_q8_1(k, &mut xq, x, n, w.cols, s)?;
            let xq = qbuf.raw().slice(..xq_len);
            let mut t0 = 0;
            while t0 < n {
                let m = (n - t0).min(MATVEC_MAX_BATCH);
                let mut yv = y.slice_mut(t0 * w.rows * 4..(t0 + m) * w.rows * 4);
                let xv = xq.slice(t0 * w.cols / 32 * Q8_1_BYTES..);
                mmvq_view(k, &mut yv, w, &xv, m, s)?;
                t0 += m;
            }
            return Ok(());
        }
        return matvec_view_inner(k, y, w, x, n, s, !blas.exact);
    }
    if !blas.exact && blas.mmq && has_mmq(k, w.ty, w.cols) {
        let xq_len = n * w.cols / 32 * Q8_1_BYTES;
        let mut xq_buf = blas.pool.alloc(xq_len, s)?;
        let mut xq = xq_buf.raw_mut().slice_mut(..xq_len);
        quantize_q8_1(k, &mut xq, x, n, w.cols, s)?;
        let xq = xq_buf.raw().slice(..xq_len);
        return mmq_view(k, y, w, &xq, n, s);
    }
    need(x.len(), n * w.cols)?;
    need(y.len(), n * w.rows)?;
    blas.math_mode()?;
    let tile = (TILE_BYTES / 4 / w.cols).clamp(1, w.rows);
    let mut tile_buf = blas.pool.alloc(tile * w.cols * 4, s)?;
    let mut r0 = 0;
    while r0 < w.rows {
        let rows = tile.min(w.rows - r0);
        let wt = WView {
            ty: w.ty,
            rows,
            cols: w.cols,
            row_bytes: w.row_bytes,
            data: w.data.slice(r0 * w.row_bytes..(r0 + rows) * w.row_bytes),
        };
        dequant_view(k, &mut tile_buf.raw_mut().slice_mut(..), &wt, s)?;
        // Row-major Y (n × rows) is column-major Yᵀ (rows × n, ld rows); the tile is a
        // column-major (cols × rows) matrix, X a column-major (cols × n) one:
        // Yᵀ[r0..r0+rows, :] = tileᵀ · X.
        let cfg = GemmConfig {
            transa: cublasOperation_t::CUBLAS_OP_T,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: rows as i32,
            n: n as i32,
            k: w.cols as i32,
            alpha: 1.0f32,
            lda: w.cols as i32,
            ldb: w.cols as i32,
            beta: 0.0f32,
            ldc: w.rows as i32,
        };
        let a_len = rows * w.cols;
        let c_len = n * w.rows - r0;
        // SAFETY: the views reinterpret device bytes as f32 (4-byte aligned offsets, sizes
        // checked above); A holds `rows × cols`, B `n × cols`, and C starts at row `r0` of a
        // `n × rows` matrix with leading dimension `rows`, so the last element written is
        // `(n − 1)·rows + r0 + rows − 1 < n·rows`.
        unsafe {
            let a = tile_buf.raw().transmute::<f32>(a_len).expect("tile fits");
            let b = x.transmute::<f32>(n * w.cols).expect("checked");
            let mut cv = y.slice_mut(r0 * 4..);
            let mut c = cv.transmute_mut::<f32>(c_len).expect("checked");
            blas.inner
                .gemm(cfg, &a, &b, &mut c)
                .map_err(|e| CudaError::Kernel(format!("SGEMM: {e:?}")))?;
        }
        r0 += rows;
    }
    Ok(())
}
