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

/// The grouped integer-dot kernel of `ty` (one matrix per expert-token pair).
fn mmvq_grouped_name(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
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
        _ => return None,
    })
}

/// Expert products of one layer in one launch: for table `z < nz` and pair `p < np`,
/// `y[z·np + p] = W(wptr[z·np + p]) · xq[p]`, every matrix `rows × cols` of type `ty`.
///
/// # Safety
/// Every pointer of `wptr` must address `rows × row_bytes` bytes of `ty` blocks in device memory
/// that stay alive and unwritten until the kernel has run (the caller holds the matrices).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn mmvq_grouped(
    k: &Kernels,
    y: &mut CudaViewMut<'_, u8>,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    wptr: &CudaView<'_, u8>,
    xq: &CudaView<'_, u8>,
    np: usize,
    nz: usize,
    s: &Stream,
) -> Result<()> {
    if np == 0 || nz == 0 {
        return Ok(());
    }
    let name =
        mmvq_grouped_name(ty).ok_or_else(|| CudaError::Kernel(format!("no mmvq for {ty}")))?;
    let row_bytes = row_bytes_of(ty, cols)?;
    if cols % 256 != 0
        || wptr.len() < np * nz * 8
        || xq.len() < np * cols / 32 * Q8_1_BYTES
        || y.len() < np * nz * rows * 4
    {
        return Err(CudaError::Kernel("mmvq_grouped: bad shape".into()));
    }
    let rpb = if ty == GgmlType::IQ1_M { 2 } else { 1 };
    let f = k.function("mmvq", name)?;
    let (nr, nc, rb, npp) = (rows as u32, cols as u32, row_bytes as u32, np as u32);
    let cfg = LaunchConfig {
        grid_dim: (rows.div_ceil(rpb) as u32, np as u32, nz as u32),
        block_dim: (32, 4, 1),
        shared_mem_bytes: 0,
    };
    let mut b = s.inner.launch_builder(&f);
    b.arg(y).arg(wptr).arg(xq);
    b.arg(&nr).arg(&nc).arg(&rb).arg(&npp);
    // SAFETY: matches `mmvq_grouped_*(float*, const u64*, const u8*, uint, uint, uint, uint)`;
    // sizes checked above, the matrices behind the pointers are the caller's contract.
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
    let warps = if nc <= 4 { 4 } else { 2 };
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
    matvec_view(
        k,
        &mut y.raw_mut().slice_mut(..),
        &w.view(),
        &x.raw().slice(..),
        n,
        s,
    )
}

pub(crate) fn matvec_view(
    k: &Kernels,
    y: &mut CudaViewMut<'_, u8>,
    w: &WView<'_>,
    x: &CudaView<'_, u8>,
    n: usize,
    s: &Stream,
) -> Result<()> {
    if n == 0 || w.rows == 0 {
        return Ok(());
    }
    need(x.len(), n * w.cols)?;
    need(y.len(), n * w.rows)?;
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

/// cuBLAS on one stream, with a scratch buffer for dequantized weight tiles.
pub struct Blas {
    inner: CudaBlas,
    scratch: DeviceBuf,
    /// Small batches with the f32 matvec (the reference's arithmetic) instead of the
    /// integer-dot kernel on q8_1 activations.
    /// Also keeps the SGEMM in full f32: otherwise it runs on TF32 tensor cores (10-bit
    /// mantissa products, f32 accumulation), several times faster for the prefill.
    pub exact: bool,
    /// Math mode last set on the handle (true: TF32).
    tf32: Option<bool>,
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
            exact: false,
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
            let mut xq = blas
                .scratch
                .raw_mut()
                .slice_mut(..n * w.cols / 32 * Q8_1_BYTES);
            quantize_q8_1(k, &mut xq, x, n, w.cols, s)?;
            let xq = blas.scratch.raw().slice(..n * w.cols / 32 * Q8_1_BYTES);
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
        return matvec_view(k, y, w, x, n, s);
    }
    need(x.len(), n * w.cols)?;
    need(y.len(), n * w.rows)?;
    blas.math_mode()?;
    let tile = (TILE_BYTES / 4 / w.cols).clamp(1, w.rows);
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
        dequant_view(k, &mut blas.scratch.raw_mut().slice_mut(..), &wt, s)?;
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
            let a = blas
                .scratch
                .raw()
                .transmute::<f32>(a_len)
                .expect("tile fits");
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
