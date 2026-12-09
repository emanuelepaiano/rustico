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
const SGEMM_MIN_BATCH: usize = 2 * MATVEC_MAX_BATCH + 1;

pub(crate) fn matmul_view(
    k: &Kernels,
    blas: &mut Blas,
    y: &mut CudaViewMut<'_, u8>,
    w: &WView<'_>,
    x: &CudaView<'_, u8>,
    n: usize,
    s: &Stream,
) -> Result<()> {
    if n < SGEMM_MIN_BATCH {
        return matvec_view(k, y, w, x, n, s);
    }
    need(x.len(), n * w.cols)?;
    need(y.len(), n * w.rows)?;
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
