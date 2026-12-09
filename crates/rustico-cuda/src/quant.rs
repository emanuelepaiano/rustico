//! Quantized weights in VRAM and their products: the matvec kernel for small batches (decode,
//! up to 8 tokens per weight read) and, for larger batches, dequantization of row tiles to f32
//! followed by cuBLAS SGEMM (prefill).

use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, sys::cublasOperation_t};
use cudarc::driver::{LaunchConfig, PushKernelArg};
use rustico_gguf::GgmlType;

use crate::device::Stream;
use crate::kernels::Kernels;
use crate::pool::{DeviceBuf, MemPool};
use crate::{CudaError, Result};

/// Kernel name suffix of the types with CUDA kernels.
fn suffix(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::F32 => "f32",
        GgmlType::F16 => "f16",
        GgmlType::BF16 => "bf16",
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

/// Whether `ty` has dequantization and matvec kernels.
pub fn is_supported(ty: GgmlType) -> bool {
    suffix(ty).is_some()
}

/// A weight matrix (`rows × cols`, GGUF layout) in device memory.
pub struct QMatrix {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    row_bytes: usize,
    data: DeviceBuf,
}

impl QMatrix {
    /// Uploads `rows` rows of `cols` values of type `ty` (`bytes`, as stored in GGUF).
    pub fn upload(
        pool: &MemPool,
        s: &Stream,
        ty: GgmlType,
        cols: usize,
        rows: usize,
        bytes: &[u8],
    ) -> Result<Self> {
        if suffix(ty).is_none() {
            return Err(CudaError::Kernel(format!(
                "no CUDA kernels for {}",
                ty.name()
            )));
        }
        if cols % 32 != 0 {
            return Err(CudaError::Kernel(format!(
                "{} columns: the kernels need a multiple of 32",
                cols
            )));
        }
        let row_bytes = ty
            .row_bytes(cols as u64)
            .ok_or_else(|| CudaError::Kernel(format!("{cols} columns of {}", ty.name())))?
            as usize;
        if bytes.len() != rows * row_bytes {
            return Err(CudaError::Size {
                need: rows * row_bytes,
                have: bytes.len(),
            });
        }
        let mut data = pool.alloc(bytes.len(), s)?;
        data.upload(bytes, s)?;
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
    out.check_len::<f32>(rows * w.cols)?;
    let f = k.function("quant", dequant_name(w.ty))?;
    let src = w
        .data
        .raw()
        .slice(r0 * w.row_bytes..(r0 + rows) * w.row_bytes);
    let (nr, nc, rb) = (rows as u32, w.cols as u32, w.row_bytes as u32);
    let mut b = s.inner.launch_builder(&f);
    b.arg(out.raw_mut()).arg(&src).arg(&nr).arg(&nc).arg(&rb);
    // SAFETY: matches `dequant_*(float*, const u8*, uint rows, uint cols, uint row_bytes)`;
    // `src` holds `rows` rows of `row_bytes`, `out` `rows × cols` f32 (checked).
    unsafe { b.launch(k.grid_1d(rows * w.cols / 32)) }?;
    Ok(())
}

fn dequant_name(ty: GgmlType) -> &'static str {
    match suffix(ty).expect("checked at upload") {
        "f32" => "dequant_f32",
        "f16" => "dequant_f16",
        "bf16" => "dequant_bf16",
        "q4_0" => "dequant_q4_0",
        "q8_0" => "dequant_q8_0",
        "iq4_nl" => "dequant_iq4_nl",
        "q4_k" => "dequant_q4_k",
        "q5_k" => "dequant_q5_k",
        "q6_k" => "dequant_q6_k",
        "iq2_xxs" => "dequant_iq2_xxs",
        "iq2_xs" => "dequant_iq2_xs",
        "iq2_s" => "dequant_iq2_s",
        "iq3_xxs" => "dequant_iq3_xxs",
        "iq3_s" => "dequant_iq3_s",
        "iq1_s" => "dequant_iq1_s",
        "iq1_m" => "dequant_iq1_m",
        _ => "dequant_iq4_xs",
    }
}

fn matvec_name(ty: GgmlType) -> &'static str {
    match suffix(ty).expect("checked at upload") {
        "f32" => "matvec_f32",
        "f16" => "matvec_f16",
        "bf16" => "matvec_bf16",
        "q4_0" => "matvec_q4_0",
        "q8_0" => "matvec_q8_0",
        "iq4_nl" => "matvec_iq4_nl",
        "q4_k" => "matvec_q4_k",
        "q5_k" => "matvec_q5_k",
        "q6_k" => "matvec_q6_k",
        "iq2_xxs" => "matvec_iq2_xxs",
        "iq2_xs" => "matvec_iq2_xs",
        "iq2_s" => "matvec_iq2_s",
        "iq3_xxs" => "matvec_iq3_xxs",
        "iq3_s" => "matvec_iq3_s",
        "iq1_s" => "matvec_iq1_s",
        "iq1_m" => "matvec_iq1_m",
        _ => "matvec_iq4_xs",
    }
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
    if n == 0 {
        return Ok(());
    }
    x.check_len::<f32>(n * w.cols)?;
    y.check_len::<f32>(n * w.rows)?;
    let f = k.function("quant", matvec_name(w.ty))?;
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
    b.arg(y.raw_mut()).arg(w.data.raw()).arg(x.raw());
    b.arg(&nr).arg(&nc).arg(&rb).arg(&nn).arg(&tb).arg(&rp);
    // SAFETY: matches `matvec_*(float*, const u8*, const float*, uint rows, uint cols,
    // uint row_bytes, uint n, uint tpb, uint rpw)`; the weight holds `rows × row_bytes` bytes,
    // `x` `n × cols` and `y` `n × rows` f32 (checked); each block stages at most `tpb` tokens,
    // which the dynamic shared memory holds.
    unsafe { b.launch(cfg) }?;
    Ok(())
}

/// cuBLAS on one stream, with a scratch buffer for dequantized weight tiles.
pub struct Blas {
    inner: CudaBlas,
    scratch: DeviceBuf,
}

/// Bytes of dequantized weights per SGEMM tile.
const TILE_BYTES: usize = 64 << 20;

impl Blas {
    pub fn new(pool: &MemPool, s: &Stream) -> Result<Self> {
        let inner = CudaBlas::new(s.inner.clone())
            .map_err(|e| CudaError::Kernel(format!("cuBLAS: {e:?}")))?;
        Ok(Self {
            inner,
            scratch: pool.alloc(TILE_BYTES, s)?,
        })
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
    if n <= 2 * MATVEC_MAX_BATCH {
        return matvec(k, y, w, x, n, s);
    }
    x.check_len::<f32>(n * w.cols)?;
    y.check_len::<f32>(n * w.rows)?;
    let tile = (TILE_BYTES / 4 / w.cols).clamp(1, w.rows);
    let mut r0 = 0;
    while r0 < w.rows {
        let rows = tile.min(w.rows - r0);
        dequant(k, &mut blas.scratch, w, r0, rows, s)?;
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
        // SAFETY: the views reinterpret device bytes as f32 (4-byte aligned allocations, sizes
        // checked above); A holds `rows × cols`, B `n × cols`, and C starts at row `r0` of a
        // `n × rows` matrix with leading dimension `rows`, so the last element written is
        // `(n − 1)·rows + r0 + rows − 1 < n·rows`.
        unsafe {
            let a = blas
                .scratch
                .raw()
                .transmute::<f32>(a_len)
                .expect("tile fits");
            let b = x.raw().transmute::<f32>(n * w.cols).expect("checked");
            let c_len = n * w.rows - r0;
            let mut cv = y.raw_mut().slice_mut(r0 * 4..);
            let mut c = cv.transmute_mut::<f32>(c_len).expect("checked");
            blas.inner
                .gemm(cfg, &a, &b, &mut c)
                .map_err(|e| CudaError::Kernel(format!("SGEMM: {e:?}")))?;
        }
        r0 += rows;
    }
    Ok(())
}
