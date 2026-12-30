//! `SyclBackend`: the `Backend` trait over a SYCL device (M13, ADR-005), ported from
//! `rustico-vulkan`. Activations, scratch, recurrent state and the KV cache live on the device and
//! every block of the model (hyper-connections, DeltaNet, sparse attention, MoE, Engram) runs as
//! SYCL kernels (`cpp/blocks.cpp`). Only the embedding gather and the Engram hashing/table lookup
//! stay on the host, as in Vulkan. Weights that do not fit on the device (or whose type has no
//! kernel) stay on the host and run through the CPU backend.
//!
//! The block kernels have no host stub (decision D-042): with the stub they return an error.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use rustico_backend::blocks::{
    DeltaNetDims, DeltaNetViews, EngramParams, EngramViews, HcDims, HcMixViews, MoeDims, MoeViews,
    QsaDims, QsaViews, Rope,
};
use rustico_backend::{AttentionMark, Backend, EngramMark, QTensor};
use rustico_cpu::CpuBackend;
use rustico_cpu::engram::EngramRows;
use rustico_cpu::reference::moe::MoeWeights;
use rustico_cpu::reference::{Matrix, WeightError};
use rustico_gguf::GgmlType as G;

use crate::{DeviceBuf, QuantType, SyclDevice, SyclError};

#[derive(Debug, thiserror::Error)]
pub enum SyclBackendError {
    #[error(transparent)]
    Sycl(#[from] SyclError),
    #[error(transparent)]
    Cpu(#[from] WeightError),
    #[error("{0}")]
    Other(String),
}

type Result<T> = std::result::Result<T, SyclBackendError>;

fn other(s: impl Into<String>) -> SyclBackendError {
    SyclBackendError::Other(s.into())
}

const PREFILL_XMX_MIN: usize = 16;

fn use_prefill_xmx() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RUSTICO_SYCL_NO_PREFILL_XMX").is_none())
}

/// The XMX prefill attention past `top_k` (bf16); `RUSTICO_SYCL_NO_SPARSE_XMX=1` keeps the f32 one.
fn use_sparse_xmx() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RUSTICO_SYCL_NO_SPARSE_XMX").is_none())
}

/// An f32 activation buffer on the device.
pub struct SyclBuf {
    buf: DeviceBuf,
    len: usize,
}

/// A norm scale: on the host (for fallbacks and sizes) and on the device.
pub struct SyclVector {
    host: Vec<f32>,
    gpu: DeviceBuf,
}

/// A weight matrix on the device in its GGUF layout, repacked int8 VNNI for ESIMD DPAS, or on the
/// host when no kernel handles its type or it did not fit.
pub enum SyclMatrix<'m> {
    Device {
        buf: DeviceBuf,
        ty: QuantType,
        rows: usize,
        cols: usize,
    },
    /// Load-time repacked per-row symmetric int8 in `[128 k × 16 n]` VNNI tiles (`cpp/dpas.cpp`).
    DpasI8 {
        w: DeviceBuf,
        scale: DeviceBuf,
        rows: usize,
        cols: usize,
        stream_l2: bool,
    },
    /// Load-time repacked bf16 in `[128 k × 16 n]` VNNI tiles for F32 routers (`cpp/dpas.cpp`).
    DpasBf16 {
        w: DeviceBuf,
        rows: usize,
        cols: usize,
    },
    /// Two-stage vocabulary head (S2.4): keeps the exact GGUF buffer for full-logits `matmul` and
    /// candidate rescoring plus a W4G128 VNNI shortlist for `matmul_argmax` (`cpp/lm_head.cpp`).
    LmHead2Stage(Box<LmHead2Stage>),
    Host(Matrix<'m>),
}

pub struct LmHead2Stage {
    raw: DeviceBuf,
    ty: QuantType,
    w4_codes: DeviceBuf,
    w4_scales: DeviceBuf,
    rows: usize,
    cols: usize,
}

pub struct SyclAttention<'m> {
    q: SyclMatrix<'m>,
    /// Fused `[k | v | idx_k]` DpasI8 matrix when all three share type and cols (S2.2, 1 GEMV vs 3).
    kvi: Option<SyclMatrix<'m>>,
    k: Option<SyclMatrix<'m>>,
    v: Option<SyclMatrix<'m>>,
    o: SyclMatrix<'m>,
    idx_q: SyclMatrix<'m>,
    idx_k: Option<SyclMatrix<'m>>,
    q_norm: DeviceBuf,
    k_norm: DeviceBuf,
    idx_q_norm: DeviceBuf,
    idx_k_norm: DeviceBuf,
}

/// KV cache and indexer keys of one sparse-attention layer of one sequence (capacity grows by
/// doubling).
pub struct SyclAttnState {
    k: DeviceBuf,
    v: DeviceBuf,
    raw: DeviceBuf,
    pooled: DeviceBuf,
    len: usize,
    cap: usize,
    kv_dim: usize,
    ihd: usize,
    kpool: usize,
    /// RoPE positions for the next call (see `set_rope_positions`).
    pos: Option<Vec<i32>>,
}

/// Engram weights: the table stays on the host (one row gathered per head and token), read from
/// the mapped file ahead of its use and cached in RAM.
pub struct SyclEngram<'m> {
    rows: Mutex<EngramRows<'m>>,
    key: SyclMatrix<'m>,
    value: SyclMatrix<'m>,
    norm_key: DeviceBuf,
    norm_query: DeviceBuf,
    norm_conv: DeviceBuf,
    conv1d: DeviceBuf,
}

/// Engram state: the previous tokens (host) and the conv history (device).
pub struct SyclEngramState {
    prev: Vec<Option<u32>>,
    conv: DeviceBuf,
    conv_len: usize,
    capture: bool,
    snap: Option<EngramSnaps>,
}

/// The Engram state after each token of the last captured pass.
struct EngramSnaps {
    conv: DeviceBuf,
    cap: usize,
    prev: Vec<Vec<Option<u32>>>,
}

pub struct SyclHcMix<'m> {
    norm: DeviceBuf,
    down: SyclMatrix<'m>,
    up: SyclMatrix<'m>,
    down_rows: usize,
}

pub struct SyclDeltaNet<'m> {
    qkvz: SyclMatrix<'m>,
    beta_alpha: SyclMatrix<'m>,
    out: SyclMatrix<'m>,
    conv1d: DeviceBuf,
    dt_bias: DeviceBuf,
    a: DeviceBuf,
    norm: DeviceBuf,
}

pub struct SyclDeltaState {
    conv: DeviceBuf,
    ssm: DeviceBuf,
    conv_len: usize,
    ssm_len: usize,
    capture: bool,
    snap: Option<DeltaSnaps>,
    /// Logged tokens (`0..pending`) from `snap` logically committed onto `ssm`, replayed lazily at
    /// the start of the next `delta_net` call (or flushed before `save_delta_net` / `copy_delta_net`).
    pending: AtomicUsize,
}

/// Lightweight replay log of the last captured verification pass (`n` positions kept): replaces
/// per-token 2 MB SSM snapshots with ~32 KB/token of post-L2 `conv` + `ba` activations.
struct DeltaSnaps {
    /// Conv history snapshot after each captured token (`cap × conv_len` floats).
    conv: DeviceBuf,
    /// Double-buffered post-L2 `conv` replay log (`[cur]` holds the last captured pass; `[cur ^ 1]`
    /// receives the next captured pass without aliasing an in-flight lazy replay).
    log_conv: [DeviceBuf; 2],
    /// Double-buffered `beta_alpha` replay log (`cap × 2 * n_v` floats each).
    log_ba: [DeviceBuf; 2],
    cur: usize,
    /// Layer constants (`n_v` floats each) for standalone flushes (`save_delta_net` / `copy_delta_net`).
    dt_bias: DeviceBuf,
    a: DeviceBuf,
    dims: DeltaNetDims,
    cap: usize,
    n: usize,
    /// True after a captured `delta_net` until `delta_net_restore` or `delta_net_capture(false)`.
    uncommitted: bool,
}

/// Stacked expert matrices on the device (`n` matrices of `rows × cols`, one tensor).
pub struct SyclExperts {
    buf: DeviceBuf,
    ty: QuantType,
    rows: usize,
    cols: usize,
}

struct SyclShared<'m> {
    up: SyclMatrix<'m>,
    gate: SyclMatrix<'m>,
    down: SyclMatrix<'m>,
    gate_inp: SyclMatrix<'m>,
}

struct W4SharedDpas {
    sgu_w: DeviceBuf,
    sgu_sc: DeviceBuf,
    sdn_w: DeviceBuf,
    sdn_sc: DeviceBuf,
    gate_inp_w: DeviceBuf,
    inter: usize,
}

struct W4DpasMoe<'m> {
    router: SyclMatrix<'m>,
    blobs: DeviceBuf,
    shared: Option<W4SharedDpas>,
    hidden: usize,
    inter: usize,
    g32: bool,
    expert_stride: usize,
    gu_codes_off: usize,
    gu_scales_off: usize,
    dn_codes_off: usize,
    dn_scales_off: usize,
}

struct RawDevMoe<'m> {
    router: SyclMatrix<'m>,
    up: SyclExperts,
    gate: SyclExperts,
    down: SyclExperts,
    shared: Option<SyclShared<'m>>,
}

enum DevMoe<'m> {
    W4Dpas(Box<W4DpasMoe<'m>>),
    Raw(Box<RawDevMoe<'m>>),
}

/// The MoE of a layer: on the device when every weight made it there, always with the host weights
/// as the fallback.
pub struct SyclMoe<'m> {
    dev: Option<DevMoe<'m>>,
    host: MoeWeights<'m>,
}

/// Fused 3-D expert bank (`gate_up_exps` + `down_exps`) resident on SYCL device for Inkling2 SiTU MoE.
pub struct SyclFusedMoe {
    gate_up: DeviceBuf,
    gu_ty: QuantType,
    down: DeviceBuf,
    dn_ty: QuantType,
    hidden: usize,
    inter: usize,
}

fn is_q4_0_g128(data: &[u8], n_expert: usize, rows: usize, cols: usize) -> bool {
    if cols % 128 != 0 {
        return false;
    }
    let nb_row = cols / 32;
    let total_rows = n_expert * rows;
    if data.len() < total_rows * nb_row * 18 {
        return false;
    }
    let groups = cols / 128;
    for r in 0..total_rows {
        let row = &data[r * nb_row * 18..];
        for g in 0..groups {
            let b0 = g * 4 * 18;
            let d0 = &row[b0..b0 + 2];
            for s in 1..4 {
                let bs = (g * 4 + s) * 18;
                if &row[bs..bs + 2] != d0 {
                    return false;
                }
            }
        }
    }
    true
}

fn quant_type(t: G) -> Option<QuantType> {
    Some(match t {
        G::F32 => QuantType::F32,
        G::F16 => QuantType::F16,
        G::BF16 => QuantType::Bf16,
        G::Q8_0 => QuantType::Q8_0,
        G::Q4_K => QuantType::Q4K,
        G::Q5_K => QuantType::Q5K,
        G::Q6_K => QuantType::Q6K,
        G::IQ4_XS => QuantType::Iq4Xs,
        G::IQ2_XXS => QuantType::Iq2Xxs,
        G::IQ2_XS => QuantType::Iq2Xs,
        G::IQ2_S => QuantType::Iq2S,
        G::IQ3_XXS => QuantType::Iq3Xxs,
        G::IQ3_S => QuantType::Iq3S,
        G::IQ1_S => QuantType::Iq1S,
        G::IQ1_M => QuantType::Iq1M,
        G::Q4_0 => QuantType::Q4_0,
        _ => return None,
    })
}

/// Batches of at least this many tokens use the tiled product instead of one matvec per token.
const GEMM_MIN_TOKENS: usize = 192;
/// From this many tokens the expert matvec groups the slots by expert (each expert read once).
const SORTED_MIN_TOKENS: usize = 3;
/// Columns of a row per work-group of the device top-k (each returns its own best `k`).
const TOPK_CHUNK: usize = 16384;
/// Positions the per-token state snapshots of a verification pass are sized for (at least).
const SNAP_POSITIONS: usize = 9;

pub struct SyclBackend {
    dev: SyclDevice,
    cpu: CpuBackend,
    tables: DeviceBuf,
    /// Scratch buffers by slot, grown on demand (the queue is in order: no hazards).
    scratch: Mutex<Vec<Option<Arc<DeviceBuf>>>>,
    name: String,
    /// Bytes of Engram table rows cached in RAM.
    engram_cache: usize,
}

/// Default of [`SyclBackend::with_engram_cache`] (as on CUDA).
const ENGRAM_CACHE: usize = 256 << 20;

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Shares the q8_1 copy of a block's input among its matvecs while alive (SyclDevice::keep_q8);
/// released on drop, also when the block returns early with an error.
struct KeptQ8<'a>(&'a SyclDevice);

impl Drop for KeptQ8<'_> {
    fn drop(&mut self) {
        self.0.release_q8();
    }
}

impl SyclBackend {
    /// Keeps the q8_1 copy of `x` (`n` rows of `w`'s columns) for the matvecs of `w`-shaped inputs
    /// that follow, until the guard is dropped. `x` must not be written while the guard lives.
    fn keep_q8<'a>(&'a self, w: &SyclMatrix<'_>, x: &DeviceBuf, n: usize) -> KeptQ8<'a> {
        if let SyclMatrix::Device { cols, .. } = w {
            self.dev.keep_q8(x, n, *cols);
        }
        KeptQ8(&self.dev)
    }

    pub fn new(device: usize) -> Result<Self> {
        let dev = SyclDevice::new(device)?;
        let t = rustico_quant::iq_buffer::iq_tables();
        let tables = dev.alloc(t.len())?;
        tables.write(&t)?;
        let name = format!(
            "sycl:{} ({}){}",
            crate::devices().get(device).cloned().unwrap_or_default(),
            crate::device_backend(device).unwrap_or_default(),
            if crate::is_stub() { " (stub)" } else { "" }
        );
        Ok(Self {
            dev,
            cpu: CpuBackend::new(),
            tables,
            scratch: Mutex::new(Vec::new()),
            name,
            engram_cache: ENGRAM_CACHE,
        })
    }

    /// Bytes of RAM for cached Engram table rows (0: every row is read from the mapping).
    pub fn with_engram_cache(mut self, bytes: usize) -> Self {
        self.engram_cache = bytes;
        self
    }

    pub fn device(&self) -> &SyclDevice {
        &self.dev
    }

    /// Waits for the queued work.
    pub fn synchronize(&self) -> Result<()> {
        Ok(self.dev.wait()?)
    }

    /// Scratch buffer `slot` of at least `floats` f32.
    fn scratch(&self, slot: usize, floats: usize) -> Result<Arc<DeviceBuf>> {
        let mut v = self.scratch.lock().expect("scratch");
        if v.len() <= slot {
            v.resize(slot + 1, None);
        }
        let bytes = (4 * floats).max(16);
        match &v[slot] {
            Some(b) if b.len() >= bytes => Ok(b.clone()),
            old => {
                // A slot that grows (the block scores grow with the context) doubles: freeing the
                // old buffer drains the queue (`rsycl_free` waits), so it must not happen every
                // few tokens of the decode.
                let bytes = match old {
                    Some(o) => bytes.max(2 * o.len()),
                    None => bytes,
                };
                let b = Arc::new(self.dev.alloc(bytes)?);
                self.dev.zero(&b)?;
                v[slot] = Some(b.clone());
                Ok(b)
            }
        }
    }

    /// Enqueues the upload of `v` without waiting (staged copy, in queue order: kernels enqueued
    /// after this call see the data; large copies block).
    fn write_f32(&self, v: &[f32], b: &DeviceBuf) -> Result<()> {
        if v.is_empty() {
            return Ok(());
        }
        Ok(b.write_async(&f32_bytes(v))?)
    }

    fn vec_buf(&self, v: &[f32]) -> Result<DeviceBuf> {
        let b = self.dev.alloc(4 * v.len().max(1))?;
        self.dev.zero(&b)?;
        self.write_f32(v, &b)?;
        Ok(b)
    }

    fn read_f32(&self, b: &DeviceBuf, n: usize) -> Result<Vec<f32>> {
        let mut v = vec![0f32; n];
        self.read_f32_into(b, 0, &mut v)?;
        Ok(v)
    }

    /// `out.len()` f32 of `b` from the f32 at `from`, straight into `out`.
    fn read_f32_into(&self, b: &DeviceBuf, from: usize, out: &mut [f32]) -> Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        // SAFETY: `out` is a live, exclusive slice of f32, seen as its bytes; any bytes are valid
        // f32 (the device and the host are both little endian).
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), size_of_val(out))
        };
        Ok(b.read_at(4 * from, bytes)?)
    }

    /// Rows `from..to` (`width` f32 each) of a device buffer.
    fn rows(&self, b: &DeviceBuf, from: usize, to: usize, width: usize) -> Result<Vec<f32>> {
        if to <= from {
            return Ok(Vec::new());
        }
        let mut v = vec![0f32; (to - from) * width];
        self.read_f32_into(b, from * width, &mut v)?;
        Ok(v)
    }

    /// The first `n` f32 of `b` on the host (zero padded when the buffer is shorter).
    fn host(&self, b: &SyclBuf, n: usize) -> Result<Vec<f32>> {
        let mut v = self.read_f32(&b.buf, n.min(b.len))?;
        v.resize(n, 0.0);
        Ok(v)
    }

    fn put(&self, v: &[f32], b: &SyclBuf) -> Result<()> {
        if v.len() > b.len {
            return Err(other(format!("{} f32 into a buffer of {}", v.len(), b.len)));
        }
        self.write_f32(v, &b.buf)
    }

    /// Weight bytes to the device, or `None` when the allocation fails (it then stays on the host).
    fn upload_weights(&self, data: &[u8]) -> Result<Option<DeviceBuf>> {
        // a little padding: the kernels may read a few bytes past the last block
        let Ok(buf) = self.dev.alloc(data.len() + 8) else {
            return Ok(None);
        };
        buf.write(data)?;
        Ok(Some(buf))
    }

    fn prepare_moe_w4_dpas<'m>(
        &self,
        d: &MoeDims,
        v: &MoeViews<'m>,
    ) -> Result<Option<W4DpasMoe<'m>>> {
        if crate::is_stub() || std::env::var_os("RUSTICO_SYCL_NO_MOE_DPAS").is_some() {
            return Ok(None);
        }
        if v.gate.ty != G::Q4_0 || v.up.ty != G::Q4_0 || v.down.ty != G::Q4_0 {
            return Ok(None);
        }
        let (h, inter, ne_x) = (v.gate.cols, v.gate.rows, d.n_expert);
        if ne_x == 0
            || ne_x > 1024
            || d.n_used == 0
            || d.n_used > 8
            || h % 128 != 0
            || inter % 128 != 0
            || v.up.rows != inter
            || v.up.cols != h
            || v.down.rows != h
            || v.down.cols != inter
        {
            return Ok(None);
        }
        let router = self.prepare_matrix(&v.router)?;
        if !matches!(
            router,
            SyclMatrix::Device { .. }
                | SyclMatrix::DpasI8 { .. }
                | SyclMatrix::DpasBf16 { .. }
                | SyclMatrix::LmHead2Stage(_)
        ) {
            return Ok(None);
        }
        let shared = match &v.shared {
            Some(s) => {
                let (Some(gu_ty), Some(dn_ty)) = (quant_type(s.gate.ty), quant_type(s.down.ty))
                else {
                    return Ok(None);
                };
                let si = s.gate.rows;
                if s.gate.ty != s.up.ty
                    || s.up.rows != si
                    || s.gate.cols != h
                    || s.up.cols != h
                    || s.down.rows != h
                    || s.down.cols != si
                    || si % 128 != 0
                    || h % gu_ty.block().1 != 0
                    || si % dn_ty.block().1 != 0
                {
                    return Ok(None);
                }
                let mut gu_bytes = Vec::with_capacity(s.gate.data().len() + s.up.data().len());
                gu_bytes.extend_from_slice(s.gate.data());
                gu_bytes.extend_from_slice(s.up.data());
                let Some(gu_tmp) = self.upload_weights(&gu_bytes)? else {
                    return Ok(None);
                };
                let (Ok(sgu_w), Ok(sgu_sc)) =
                    (self.dev.alloc(2 * si * h), self.dev.alloc(4 * 2 * si))
                else {
                    return Ok(None);
                };
                self.dev.repack_i8(
                    gu_ty,
                    &gu_tmp,
                    &sgu_w,
                    &sgu_sc,
                    2 * si,
                    h,
                    Some(&self.tables),
                )?;
                drop(gu_tmp);
                let Some(dn_tmp) = self.upload_weights(s.down.data())? else {
                    return Ok(None);
                };
                let (Ok(sdn_w), Ok(sdn_sc)) = (self.dev.alloc(h * si), self.dev.alloc(4 * h))
                else {
                    return Ok(None);
                };
                self.dev
                    .repack_i8(dn_ty, &dn_tmp, &sdn_w, &sdn_sc, h, si, Some(&self.tables))?;
                drop(dn_tmp);
                let gi_host = self.cpu.prepare_vector(&s.gate_inp)?;
                if gi_host.len() != h {
                    return Ok(None);
                }
                let gate_inp_w = self.vec_buf(&gi_host)?;
                Some(W4SharedDpas {
                    sgu_w,
                    sgu_sc,
                    sdn_w,
                    sdn_sc,
                    gate_inp_w,
                    inter: si,
                })
            }
            None => None,
        };

        let all_g128 = is_q4_0_g128(v.gate.data(), ne_x, inter, h)
            && is_q4_0_g128(v.up.data(), ne_x, inter, h)
            && is_q4_0_g128(v.down.data(), ne_x, h, inter);
        let g32 = !all_g128;
        let s_per_g = if g32 { 4usize } else { 1usize };
        let (g_h, g_i) = (h / 128, inter / 128);
        let (tiles_i, tiles_h) = (inter / 16, h / 16);
        let gu_codes_off = 0usize;
        let gu_codes_bytes = g_h * (2 * tiles_i) * 1024;
        let gu_scales_off = gu_codes_bytes;
        let gu_scales_bytes = g_h * s_per_g * (2 * inter) * 2;
        let dn_codes_off = (gu_scales_off + gu_scales_bytes).div_ceil(1024) * 1024;
        let dn_codes_bytes = g_i * tiles_h * 1024;
        let dn_scales_off = dn_codes_off + dn_codes_bytes;
        let dn_scales_bytes = g_i * s_per_g * h * 2;
        let expert_stride = (dn_scales_off + dn_scales_bytes).div_ceil(4096) * 4096;

        let Ok(blobs) = self.dev.alloc(ne_x * expert_stride) else {
            return Ok(None);
        };
        // Repack gate -> up -> down one tensor at a time so peak temp VRAM stays ~144 MB.
        let Some(tmp_gate) = self.upload_weights(v.gate.data())? else {
            return Ok(None);
        };
        self.dev.repack_moe_q4_0(
            &tmp_gate,
            &blobs,
            ne_x,
            inter,
            h,
            2 * inter,
            0,
            g32,
            expert_stride,
            gu_codes_off,
            gu_scales_off,
        )?;
        drop(tmp_gate);
        let Some(tmp_up) = self.upload_weights(v.up.data())? else {
            return Ok(None);
        };
        self.dev.repack_moe_q4_0(
            &tmp_up,
            &blobs,
            ne_x,
            inter,
            h,
            2 * inter,
            inter,
            g32,
            expert_stride,
            gu_codes_off,
            gu_scales_off,
        )?;
        drop(tmp_up);
        let Some(tmp_down) = self.upload_weights(v.down.data())? else {
            return Ok(None);
        };
        self.dev.repack_moe_q4_0(
            &tmp_down,
            &blobs,
            ne_x,
            h,
            inter,
            h,
            0,
            g32,
            expert_stride,
            dn_codes_off,
            dn_scales_off,
        )?;
        drop(tmp_down);

        Ok(Some(W4DpasMoe {
            router,
            blobs,
            shared,
            hidden: h,
            inter,
            g32,
            expert_stride,
            gu_codes_off,
            gu_scales_off,
            dn_codes_off,
            dn_scales_off,
        }))
    }

    fn experts(&self, t: &QTensor<'_>) -> Result<Option<SyclExperts>> {
        let Some(ty) = quant_type(t.ty) else {
            return Ok(None);
        };
        if t.cols % ty.block().1 != 0 {
            return Ok(None);
        }
        Ok(self.upload_weights(t.data())?.map(|buf| SyclExperts {
            buf,
            ty,
            rows: t.rows,
            cols: t.cols,
        }))
    }

    fn matvec_ids(
        &self,
        w: &SyclExperts,
        x: &DeviceBuf,
        y: &DeviceBuf,
        ids: &DeviceBuf,
        slots: usize,
        xdiv: usize,
    ) -> Result<()> {
        Ok(self.dev.matvec_ids(
            w.ty,
            &w.buf,
            x,
            y,
            ids,
            w.rows,
            w.cols,
            slots,
            xdiv,
            Some(&self.tables),
        )?)
    }

    /// `y = W x` for `n` tokens on raw buffers.
    fn matmul_raw(&self, w: &SyclMatrix<'_>, x: &DeviceBuf, y: &DeviceBuf, n: usize) -> Result<()> {
        match w {
            SyclMatrix::Device {
                buf,
                ty,
                rows,
                cols,
            } => {
                if n >= GEMM_MIN_TOKENS && crate::kernels::gemm_ok(*ty, *cols) {
                    Ok(self
                        .dev
                        .gemm(*ty, buf, x, y, *rows, *cols, n, Some(&self.tables))?)
                } else {
                    Ok(self
                        .dev
                        .matvec(*ty, buf, x, y, *rows, *cols, n, Some(&self.tables))?)
                }
            }
            SyclMatrix::DpasI8 {
                w,
                scale,
                rows,
                cols,
                stream_l2,
            } => {
                if n >= PREFILL_XMX_MIN && use_prefill_xmx() {
                    Ok(self.dev.dpas_i8_prefill(w, scale, x, y, *rows, *cols, n)?)
                } else {
                    Ok(self
                        .dev
                        .dpas_i8(w, scale, x, y, *rows, *cols, n, *stream_l2)?)
                }
            }
            SyclMatrix::DpasBf16 { w, rows, cols } => {
                Ok(self.dev.dpas_bf16(w, x, y, *rows, *cols, n)?)
            }
            SyclMatrix::LmHead2Stage(h) => {
                if n >= GEMM_MIN_TOKENS && crate::kernels::gemm_ok(h.ty, h.cols) {
                    Ok(self
                        .dev
                        .gemm(h.ty, &h.raw, x, y, h.rows, h.cols, n, Some(&self.tables))?)
                } else {
                    Ok(self.dev.matvec(
                        h.ty,
                        &h.raw,
                        x,
                        y,
                        h.rows,
                        h.cols,
                        n,
                        Some(&self.tables),
                    )?)
                }
            }
            SyclMatrix::Host(m) => {
                let xh = self.read_f32(x, n * m.cols)?;
                let mut yh = vec![0.0; n * m.rows];
                self.cpu.matmul(m, &xh, &mut yh, n)?;
                self.write_f32(&yh, y)
            }
        }
    }

    /// Makes room for `rows` positions in the cache.
    fn grow(&self, st: &mut SyclAttnState, rows: usize) -> Result<()> {
        if rows <= st.cap {
            return Ok(());
        }
        let cap = rows.max(st.cap * 2).div_ceil(st.kpool) * st.kpool;
        let nb = cap / st.kpool;
        let mk = |old: &DeviceBuf, used: usize, row: usize, new_rows: usize| -> Result<DeviceBuf> {
            let b = self.dev.alloc(4 * (new_rows * row).max(4))?;
            self.dev.zero(&b)?;
            if used > 0 {
                self.dev.copy(old, 0, &b, 0, 4 * used * row)?;
            }
            Ok(b)
        };
        let nbl = st.len / st.kpool;
        st.k = mk(&st.k, st.len, st.kv_dim, cap)?;
        st.v = mk(&st.v, st.len, st.kv_dim, cap)?;
        st.raw = mk(&st.raw, st.len, st.ihd, cap)?;
        st.pooled = mk(&st.pooled, nbl, st.ihd, nb)?;
        st.cap = cap;
        Ok(())
    }

    fn rope(
        &self,
        r: &Rope,
        x: &DeviceBuf,
        pos: &DeviceBuf,
        tokens: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let theta_scale = r.freq_base.powf(-2.0 / r.n_dims as f32);
        let s = r.sections.map(|v| v as i32);
        Ok(self.dev.rope(
            x,
            pos,
            tokens,
            heads,
            head_dim,
            r.n_dims,
            theta_scale,
            s,
            r.interleaved,
        )?)
    }

    /// One elementwise step of the hyper-connections, with the buffer sizes checked here (the
    /// kernel does not): the extents are those of `hc.comp`.
    #[allow(clippy::too_many_arguments)]
    fn hc_op(
        &self,
        mode: i32,
        d: &HcDims,
        n: usize,
        down_rows: usize,
        x: &DeviceBuf,
        y: &DeviceBuf,
        o: &DeviceBuf,
        o2: &DeviceBuf,
    ) -> Result<()> {
        let (ne, count, lr) = (d.n_embd, d.count, d.low_rank);
        let width = d.width();
        // (buffer, floats) the kernel touches in each mode
        let need: Vec<(&DeviceBuf, usize, &str)> = match mode {
            0 => vec![(x, n * ne, "x"), (o, n * width, "o")],
            1 => vec![
                (x, n * ne, "x"),
                (y, n * width, "y"),
                (o, n * count * 2 * ne, "o"),
            ],
            2 => {
                let mut v = vec![(x, n * down_rows, "x"), (o, n * lr, "o")];
                if down_rows > lr {
                    v.push((o2, n * count, "o2"));
                }
                v
            }
            3 => vec![(x, n * width, "x"), (y, n * width, "y"), (o, n * ne, "o")],
            4 => vec![(x, n * ne, "x"), (y, n * count, "y"), (o, n * width, "o")],
            _ => return Err(other(format!("hc mode {mode}"))),
        };
        for (b, floats, what) in need {
            if b.len() < 4 * floats {
                return Err(other(format!(
                    "hc mode {mode}: {what} has {} bytes, {} needed",
                    b.len(),
                    4 * floats
                )));
            }
        }
        Ok(self
            .dev
            .hc(mode, n, ne, count, lr, down_rows, x, y, o, o2)?)
    }

    /// Commits any lazily logged tokens in `s.snap` onto `s.ssm` (needed before reading/copying
    /// `s.ssm` directly or reallocating `s.snap`).
    fn flush_delta_pending(&self, s: &SyclDeltaState) -> Result<()> {
        let p = s.pending.load(Ordering::Relaxed);
        if p == 0 {
            return Ok(());
        }
        if let Some(sn) = s.snap.as_ref() {
            let d = &sn.dims;
            let use_fused = std::env::var_os("RUSTICO_SYCL_NO_GDN_FUSE").is_none()
                && d.head_dim <= 128
                && d.head_dim % 32 == 0;
            if use_fused {
                self.dev.dn_delta_norm_gate(
                    None,
                    None,
                    None,
                    &sn.dt_bias,
                    &sn.a,
                    None,
                    &s.ssm,
                    None,
                    None,
                    0,
                    d.n_v_heads,
                    d.n_k_heads,
                    d.head_dim,
                    d.conv_channels(),
                    d.qk_dim(),
                    d.conv_channels() + d.v_dim(),
                    d.eps,
                    Some((&sn.log_conv[sn.cur], &sn.log_ba[sn.cur], p)),
                    true,
                )?;
            } else {
                self.dev.dn_delta(
                    None,
                    None,
                    &sn.dt_bias,
                    &sn.a,
                    &s.ssm,
                    None,
                    0,
                    d.n_v_heads,
                    d.n_k_heads,
                    d.head_dim,
                    d.conv_channels(),
                    d.qk_dim(),
                    Some((&sn.log_conv[sn.cur], &sn.log_ba[sn.cur], p)),
                    true,
                )?;
            }
        }
        s.pending.store(0, Ordering::Relaxed);
        Ok(())
    }

    /// Runs a host op over `ins` (downloaded) and `outs` (downloaded, written back after).
    fn on_host<F>(
        &self,
        ins: &[(&SyclBuf, usize)],
        outs: &mut [(&mut SyclBuf, usize)],
        f: F,
    ) -> Result<()>
    where
        F: FnOnce(&[Vec<f32>], &mut [Vec<f32>]) -> std::result::Result<(), WeightError>,
    {
        let hin = ins
            .iter()
            .map(|(b, n)| self.host(b, *n))
            .collect::<Result<Vec<_>>>()?;
        let mut hout = outs
            .iter()
            .map(|(b, n)| self.host(b, *n))
            .collect::<Result<Vec<_>>>()?;
        f(&hin, &mut hout)?;
        for ((b, _), v) in outs.iter().zip(&hout) {
            self.put(v, b)?;
        }
        Ok(())
    }
}

impl Drop for SyclBackend {
    fn drop(&mut self) {
        crate::print_profile();
    }
}

impl Backend for SyclBackend {
    type Error = SyclBackendError;
    type Buffer = SyclBuf;
    type Vector<'m> = SyclVector;
    type Matrix<'m> = SyclMatrix<'m>;
    type Embedding<'m> = Matrix<'m>;
    type HcMix<'m> = SyclHcMix<'m>;
    type DeltaNet<'m> = SyclDeltaNet<'m>;
    type Attention<'m> = SyclAttention<'m>;
    type Moe<'m> = SyclMoe<'m>;
    type Engram<'m> = SyclEngram<'m>;
    type FusedMoe<'m> = SyclFusedMoe;
    type DeltaNetState = SyclDeltaState;
    type AttentionState = SyclAttnState;
    type EngramState = SyclEngramState;

    // below GEMM_MIN_TOKENS rows every product is the integer matvec, row by row; from it the
    // tiled GEMM (dense and per expert), whose bits differ
    fn uniform_rows(&self) -> usize {
        let m = GEMM_MIN_TOKENS - 1;
        if use_prefill_xmx() {
            m.min(PREFILL_XMX_MIN - 1)
        } else {
            m
        }
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn report(&self) -> rustico_backend::DeviceReport {
        let (in_use, peak, budget) = self.dev.memory_stats();
        let mut g = vec![
            ("vram_pool_in_use_bytes".to_string(), in_use as f64),
            ("vram_pool_peak_bytes".to_string(), peak as f64),
        ];
        if budget > 0 {
            g.push(("vram_pool_budget_bytes".to_string(), budget as f64));
        }
        rustico_backend::DeviceReport {
            gauges: g,
            heatmap: None,
        }
    }

    fn alloc(&self, len: usize) -> Result<SyclBuf> {
        let buf = self.dev.alloc(4 * len.max(1))?;
        self.dev.zero(&buf)?;
        Ok(SyclBuf { buf, len })
    }

    fn upload(&self, src: &[f32], dst: &mut SyclBuf) -> Result<()> {
        self.put(src, dst)
    }

    fn download(&self, src: &SyclBuf, dst: &mut [f32]) -> Result<()> {
        // Straight into `dst` (the logits of every decoded token: no temporary vectors).
        let n = dst.len().min(src.len);
        if n > 0 {
            // SAFETY: the byte view covers exactly dst[..n]; any bytes are a valid f32.
            let bytes =
                unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), 4 * n) };
            src.buf.read(bytes)?;
            // the device stores little-endian f32
            if cfg!(target_endian = "big") {
                for v in &mut dst[..n] {
                    *v = f32::from_bits(v.to_bits().swap_bytes());
                }
            }
        }
        dst[n..].fill(0.0);
        Ok(())
    }

    fn copy_rows(
        &self,
        src: &SyclBuf,
        src_row: usize,
        dst: &mut SyclBuf,
        dst_row: usize,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        if (src_row + rows) * width > src.len || (dst_row + rows) * width > dst.len {
            return Err(other("copy_rows out of range"));
        }
        Ok(self.dev.copy(
            &src.buf,
            4 * src_row * width,
            &dst.buf,
            4 * dst_row * width,
            4 * rows * width,
        )?)
    }

    fn prepare_vector<'m>(&self, t: &QTensor<'m>) -> Result<SyclVector> {
        let host = self.cpu.prepare_vector(t)?;
        let gpu = self.vec_buf(&host)?;
        Ok(SyclVector { host, gpu })
    }

    fn prepare_matrix<'m>(&self, t: &QTensor<'m>) -> Result<SyclMatrix<'m>> {
        if let Some(ty) = quant_type(t.ty)
            && t.n == 1
            && t.cols % ty.block().1 == 0
            && let Some(buf) = self.upload_weights(t.data())?
        {
            // S2.4: two-stage lm_head (W4G128 shortlist + exact original-weight rescore) for large
            // vocabulary heads (e.g. Q6_K 248320×2048). `RUSTICO_SYCL_NO_LM2STAGE=1` opts out.
            let lm2_on =
                !crate::is_stub() && std::env::var_os("RUSTICO_SYCL_NO_LM2STAGE").is_none();
            let lm2_min_rows: usize = std::env::var("RUSTICO_SYCL_LM2STAGE_MIN_ROWS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(65_536);
            let lm2_ty = matches!(
                ty,
                QuantType::Q6K
                    | QuantType::Q8_0
                    | QuantType::Q5K
                    | QuantType::Q4K
                    | QuantType::Q4_0
                    | QuantType::F16
                    | QuantType::Bf16
                    | QuantType::F32
            );
            if lm2_on && lm2_ty && t.rows >= lm2_min_rows && t.cols % 128 == 0 {
                let n_pad = t.rows.div_ceil(16) * 16;
                let groups = t.cols / 128;
                let codes_bytes = groups * (n_pad / 16) * 1024;
                let scales_bytes = groups * n_pad * 2;
                if let (Ok(w4_codes), Ok(w4_scales)) =
                    (self.dev.alloc(codes_bytes), self.dev.alloc(scales_bytes))
                {
                    self.dev.repack_lm_head_w4(
                        ty,
                        &buf,
                        &w4_codes,
                        &w4_scales,
                        t.rows,
                        t.cols,
                        Some(&self.tables),
                    )?;
                    return Ok(SyclMatrix::LmHead2Stage(Box::new(LmHead2Stage {
                        raw: buf,
                        ty,
                        w4_codes,
                        w4_scales,
                        rows: t.rows,
                        cols: t.cols,
                    })));
                }
            }
            // Explicit load-time repacking (AGENTS.md §5) into VNNI int8 tiles for ESIMD DPAS.
            // `RUSTICO_SYCL_NO_DPAS=1` disables repacking for A/B comparison.
            let dpas_on = !crate::is_stub() && std::env::var_os("RUSTICO_SYCL_NO_DPAS").is_none();
            // Keep Q6_K (`output`, 248320×2048) on its 413 GB/s kernel by default until S2.4
            // two-stage shortlist (`RUSTICO_SYCL_DPAS_Q6K=1` opts in).
            let dpas_ty = matches!(
                ty,
                QuantType::Q5K
                    | QuantType::Q8_0
                    | QuantType::Q4K
                    | QuantType::Q4_0
                    | QuantType::Bf16
            ) || (ty == QuantType::Q6K
                && std::env::var_os("RUSTICO_SYCL_DPAS_Q6K").is_some());
            let bf16_router_on =
                dpas_on && std::env::var_os("RUSTICO_SYCL_NO_BF16_ROUTER").is_none();
            if bf16_router_on && ty == QuantType::F32 && t.cols % 16 == 0 && t.rows >= 64 {
                let n_pad = t.rows.div_ceil(16) * 16;
                if let Ok(w) = self.dev.alloc(2 * n_pad * t.cols) {
                    self.dev
                        .repack_bf16(ty, &buf, &w, t.rows, t.cols, Some(&self.tables))?;
                    return Ok(SyclMatrix::DpasBf16 {
                        w,
                        rows: t.rows,
                        cols: t.cols,
                    });
                }
            }
            // Skip INT8 DPAS expansion on MoE expert slices (`_exps`), which would double VRAM
            // footprint from 4-bit to 8-bit across thousands of experts.
            let is_expert_slice = t.name.contains("_exps");
            if dpas_on && dpas_ty && !is_expert_slice && t.cols % 16 == 0 && t.rows >= 64 {
                let n_pad = t.rows.div_ceil(16) * 16;
                if let (Ok(w), Ok(scale)) =
                    (self.dev.alloc(n_pad * t.cols), self.dev.alloc(4 * n_pad))
                {
                    self.dev
                        .repack_i8(ty, &buf, &w, &scale, t.rows, t.cols, Some(&self.tables))?;
                    // `buf` drops here (synchronized by `rsycl_free`), leaving only the repacked copy.
                    return Ok(SyclMatrix::DpasI8 {
                        w,
                        scale,
                        rows: t.rows,
                        cols: t.cols,
                        stream_l2: n_pad * t.cols >= 4 * 1024 * 1024,
                    });
                }
            }
            return Ok(SyclMatrix::Device {
                buf,
                ty,
                rows: t.rows,
                cols: t.cols,
            });
        }
        Ok(SyclMatrix::Host(self.cpu.prepare_matrix(t)?))
    }

    fn prepare_embedding<'m>(&self, t: &QTensor<'m>) -> Result<Matrix<'m>> {
        Ok(self.cpu.prepare_embedding(t)?)
    }

    fn prepare_hc_mix<'m>(&self, d: &HcDims, v: &HcMixViews<'m>) -> Result<SyclHcMix<'m>> {
        let h = self.cpu.prepare_hc_mix(d, v)?;
        Ok(SyclHcMix {
            norm: self.vec_buf(&h.norm)?,
            down: self.prepare_matrix(&v.down)?,
            up: self.prepare_matrix(&v.up)?,
            down_rows: v.down.rows,
        })
    }

    fn prepare_delta_net<'m>(
        &self,
        d: &DeltaNetDims,
        v: &DeltaNetViews<'m>,
    ) -> Result<SyclDeltaNet<'m>> {
        let h = self.cpu.prepare_delta_net(d, v)?;
        Ok(SyclDeltaNet {
            qkvz: self.prepare_matrix(&v.qkvz)?,
            beta_alpha: self.prepare_matrix(&v.beta_alpha)?,
            out: self.prepare_matrix(&v.out)?,
            conv1d: self.vec_buf(&h.conv1d)?,
            dt_bias: self.vec_buf(&h.dt_bias)?,
            a: self.vec_buf(&h.a)?,
            norm: self.vec_buf(&h.norm)?,
        })
    }

    fn prepare_attention<'m>(&self, d: &QsaDims, v: &QsaViews<'m>) -> Result<SyclAttention<'m>> {
        let h = self.cpu.prepare_attention(d, v)?;
        let qsa_fuse = !crate::is_stub()
            && std::env::var_os("RUSTICO_SYCL_NO_DPAS").is_none()
            && std::env::var_os("RUSTICO_SYCL_NO_QSA_FUSE").is_none();
        let kvi = if qsa_fuse
            && v.k.ty == v.v.ty
            && v.k.ty == v.idx_k.ty
            && v.k.cols == v.v.cols
            && v.k.cols == v.idx_k.cols
            && v.k.n == 1
            && v.v.n == 1
            && v.idx_k.n == 1
            && v.k.cols % 16 == 0
            && let Some(ty) = quant_type(v.k.ty)
            && v.k.cols % ty.block().1 == 0
            && matches!(
                ty,
                QuantType::Q5K
                    | QuantType::Q8_0
                    | QuantType::Q4K
                    | QuantType::Q4_0
                    | QuantType::Bf16
            ) {
            let total_rows = v.k.rows + v.v.rows + v.idx_k.rows;
            let n_pad = total_rows.div_ceil(16) * 16;
            let mut cat =
                Vec::with_capacity(v.k.data().len() + v.v.data().len() + v.idx_k.data().len());
            cat.extend_from_slice(v.k.data());
            cat.extend_from_slice(v.v.data());
            cat.extend_from_slice(v.idx_k.data());
            if let Some(tmp) = self.upload_weights(&cat)?
                && let (Ok(w_buf), Ok(sc_buf)) =
                    (self.dev.alloc(n_pad * v.k.cols), self.dev.alloc(4 * n_pad))
            {
                self.dev.repack_i8(
                    ty,
                    &tmp,
                    &w_buf,
                    &sc_buf,
                    total_rows,
                    v.k.cols,
                    Some(&self.tables),
                )?;
                Some(SyclMatrix::DpasI8 {
                    w: w_buf,
                    scale: sc_buf,
                    rows: total_rows,
                    cols: v.k.cols,
                    stream_l2: n_pad * v.k.cols >= 4 * 1024 * 1024,
                })
            } else {
                None
            }
        } else {
            None
        };
        let (k, vm, idx_k) = if kvi.is_some() {
            (None, None, None)
        } else {
            (
                Some(self.prepare_matrix(&v.k)?),
                Some(self.prepare_matrix(&v.v)?),
                Some(self.prepare_matrix(&v.idx_k)?),
            )
        };
        Ok(SyclAttention {
            q: self.prepare_matrix(&v.q)?,
            kvi,
            k,
            v: vm,
            o: self.prepare_matrix(&v.o)?,
            idx_q: self.prepare_matrix(&v.idx_q)?,
            idx_k,
            q_norm: self.vec_buf(&h.q_norm)?,
            k_norm: self.vec_buf(&h.k_norm)?,
            idx_q_norm: self.vec_buf(&h.idx_q_norm)?,
            idx_k_norm: self.vec_buf(&h.idx_k_norm)?,
        })
    }

    fn prepare_moe<'m>(&self, d: &MoeDims, v: &MoeViews<'m>) -> Result<SyclMoe<'m>> {
        let host = self.cpu.prepare_moe(d, v)?;
        if let Some(w4) = self.prepare_moe_w4_dpas(d, v)? {
            return Ok(SyclMoe {
                dev: Some(DevMoe::W4Dpas(Box::new(w4))),
                host,
            });
        }
        let dev = match (
            self.experts(&v.up)?,
            self.experts(&v.gate)?,
            self.experts(&v.down)?,
        ) {
            (Some(up), Some(gate), Some(down)) => {
                let router = self.prepare_matrix(&v.router)?;
                let shared = match &v.shared {
                    Some(s) => Some(SyclShared {
                        up: self.prepare_matrix(&s.up)?,
                        gate: self.prepare_matrix(&s.gate)?,
                        down: self.prepare_matrix(&s.down)?,
                        gate_inp: self.prepare_matrix(&s.gate_inp)?,
                    }),
                    None => None,
                };
                let on_dev = |m: &SyclMatrix<'_>| {
                    matches!(
                        m,
                        SyclMatrix::Device { .. }
                            | SyclMatrix::DpasI8 { .. }
                            | SyclMatrix::DpasBf16 { .. }
                            | SyclMatrix::LmHead2Stage(_)
                    )
                };
                let ok = on_dev(&router)
                    && d.n_expert <= 1024
                    && shared.as_ref().is_none_or(|s| {
                        on_dev(&s.up) && on_dev(&s.gate) && on_dev(&s.down) && on_dev(&s.gate_inp)
                    });
                ok.then_some(DevMoe::Raw(Box::new(RawDevMoe {
                    router,
                    up,
                    gate,
                    down,
                    shared,
                })))
            }
            _ => None,
        };
        Ok(SyclMoe { dev, host })
    }

    fn prepare_engram<'m>(&self, p: &EngramParams, v: &EngramViews<'m>) -> Result<SyclEngram<'m>> {
        let host = self.cpu.prepare_engram(p, v)?;
        let t = &v.table;
        Ok(SyclEngram {
            rows: Mutex::new(EngramRows::new(
                t.ty,
                t.cols,
                &t.data()[..t.rows * t.row_bytes()],
                self.engram_cache,
            )),
            key: self.prepare_matrix(&v.key)?,
            value: self.prepare_matrix(&v.value)?,
            norm_key: self.vec_buf(&host.norm_key)?,
            norm_query: self.vec_buf(&host.norm_query)?,
            norm_conv: self.vec_buf(&host.norm_conv)?,
            conv1d: self.vec_buf(&host.conv1d)?,
        })
    }

    fn new_delta_net_state(&self, d: &DeltaNetDims) -> Result<SyclDeltaState> {
        let conv_len = d.conv_channels() * (d.conv_kernel - 1);
        let ssm_len = d.n_v_heads * d.head_dim * d.head_dim;
        Ok(SyclDeltaState {
            conv: self.vec_buf(&vec![0.0; conv_len])?,
            ssm: self.vec_buf(&vec![0.0; ssm_len])?,
            conv_len,
            ssm_len,
            capture: false,
            snap: None,
            pending: AtomicUsize::new(0),
        })
    }

    fn new_attention_state(&self, d: &QsaDims) -> Result<SyclAttnState> {
        let mut st = SyclAttnState {
            k: self.dev.alloc(16)?,
            v: self.dev.alloc(16)?,
            raw: self.dev.alloc(16)?,
            pooled: self.dev.alloc(16)?,
            len: 0,
            cap: 0,
            kv_dim: d.kv_dim(),
            ihd: d.idx_head_dim,
            kpool: d.kpool,
            pos: None,
        };
        self.grow(&mut st, 256)?;
        Ok(st)
    }

    fn new_engram_state(&self, p: &EngramParams) -> Result<SyclEngramState> {
        let conv_len = p.width() * p.history();
        Ok(SyclEngramState {
            prev: vec![None; p.ngram_size - 1],
            conv: self.vec_buf(&vec![0.0; conv_len])?,
            conv_len,
            capture: false,
            snap: None,
        })
    }

    fn set_rope_positions(&self, st: &mut SyclAttnState, pos: Option<Vec<i32>>) -> Result<()> {
        st.pos = pos;
        Ok(())
    }

    fn embed(&self, w: &Matrix<'_>, tokens: &[u32], out: &mut SyclBuf) -> Result<()> {
        let mut rows = vec![0.0; tokens.len() * w.cols];
        self.cpu.embed(w, tokens, &mut rows)?;
        self.put(&rows, out)
    }

    fn matmul(&self, w: &SyclMatrix<'_>, x: &SyclBuf, y: &mut SyclBuf, n: usize) -> Result<()> {
        match w {
            SyclMatrix::Device { rows, cols, .. }
            | SyclMatrix::DpasI8 { rows, cols, .. }
            | SyclMatrix::DpasBf16 { rows, cols, .. } => {
                if x.len < n * cols || y.len < n * rows {
                    return Err(other(format!(
                        "matmul {n} × {cols} → {rows}: buffers of {} and {}",
                        x.len, y.len
                    )));
                }
                self.matmul_raw(w, &x.buf, &y.buf, n)
            }
            SyclMatrix::LmHead2Stage(h) => {
                if x.len < n * h.cols || y.len < n * h.rows {
                    return Err(other(format!(
                        "matmul {n} × {} → {}: buffers of {} and {}",
                        h.cols, h.rows, x.len, y.len
                    )));
                }
                self.matmul_raw(w, &x.buf, &y.buf, n)
            }
            SyclMatrix::Host(m) => {
                let xh = self.host(x, n * m.cols)?;
                let mut yh = vec![0.0; n * m.rows];
                self.cpu.matmul(m, &xh, &mut yh, n)?;
                self.put(&yh, y)
            }
        }
    }

    fn top_k_rows(
        &self,
        x: &SyclBuf,
        rows: usize,
        cols: usize,
        k: usize,
        out: &mut [Vec<(u32, f32)>],
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if k == 0 || k > 32 || cols == 0 || x.len < rows * cols {
            let v = self.host(x, rows * cols)?;
            for (o, row) in out.iter_mut().zip(v.chunks(cols.max(1))).take(rows) {
                *o = rustico_backend::host::top_k(row, k);
            }
            return Ok(());
        }
        let parts = cols.div_ceil(TOPK_CHUNK);
        // Greedy argmax (`k == 1`): reduce completely on device (2 KB SLM vs 64 KB) and return all
        // rows in a single tiny D2H transfer (8 bytes/row instead of 2 D2H copies + host merge).
        // `RUSTICO_SYCL_OLD_ARGMAX=1` keeps the two-copy `topk_parts` path for A/B checks.
        if k == 1 && std::env::var_os("RUSTICO_SYCL_OLD_ARGMAX").is_none() {
            let (vals, ids, pairs) = (
                self.scratch(120, rows * parts)?,
                self.scratch(121, rows * parts)?,
                self.scratch(122, rows * 2)?,
            );
            self.dev
                .argmax_rows(&x.buf, &vals, &ids, &pairs, cols, rows, TOPK_CHUNK)?;
            let mut raw = vec![0u8; 8 * rows];
            pairs.read(&mut raw)?;
            for (r, o) in out.iter_mut().enumerate().take(rows) {
                let id = u32::from_le_bytes(raw[8 * r..8 * r + 4].try_into().expect("4 bytes"));
                let val =
                    f32::from_le_bytes(raw[8 * r + 4..8 * r + 8].try_into().expect("4 bytes"));
                o.clear();
                o.push((id, val));
            }
            return Ok(());
        }
        // each chunk of a row keeps its own best k: rows × chunks × k pairs come back
        let n = rows * parts * k;
        let (vals, ids) = (self.scratch(120, n)?, self.scratch(121, n)?);
        self.dev
            .topk_parts(&x.buf, &vals, &ids, cols, rows, TOPK_CHUNK, k)?;
        let v = self.read_f32(&vals, n)?;
        let mut ib = vec![0u8; 4 * n];
        ids.read(&mut ib)?;
        for (r, o) in out.iter_mut().enumerate().take(rows) {
            let span = r * parts * k..(r + 1) * parts * k;
            o.clear();
            o.extend(span.map(|j| {
                let id = u32::from_le_bytes(ib[4 * j..4 * j + 4].try_into().expect("4 bytes"));
                (id, v[j])
            }));
            rustico_backend::host::merge_top_k(o, k);
        }
        Ok(())
    }

    fn matmul_argmax(
        &self,
        w: &SyclMatrix<'_>,
        x: &SyclBuf,
        logits: &mut SyclBuf,
        rows: usize,
        cols: usize,
        out: &mut [Vec<(u32, f32)>],
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if let SyclMatrix::LmHead2Stage(h) = w
            && h.rows == cols
            && x.len >= rows * h.cols
        {
            const TOP_T: usize = 24; // 24 tiles * 16 = 384 exact candidate tokens per row
            let tiles = h.rows.div_ceil(16);
            let top_t = TOP_T.min(tiles);
            let tile_max = self.scratch(123, rows * tiles)?;
            let top_tiles = self.scratch(124, rows * top_t)?;
            let part_vals = self.scratch(120, rows * top_t)?;
            let part_ids = self.scratch(121, rows * top_t)?;
            let pairs = self.scratch(122, rows * 2)?;
            self.dev.lm_head_w4_tilemax(
                &h.w4_codes,
                &h.w4_scales,
                &x.buf,
                &tile_max,
                h.rows,
                h.cols,
                rows,
            )?;
            self.dev
                .lm_head_top_tiles(&tile_max, &top_tiles, tiles, top_t, rows)?;
            self.dev.lm_head_rescore_argmax(
                h.ty,
                &h.raw,
                &x.buf,
                &top_tiles,
                &part_vals,
                &part_ids,
                &pairs,
                h.rows,
                h.cols,
                top_t,
                rows,
                Some(&self.tables),
            )?;
            let mut raw = vec![0u8; 8 * rows];
            pairs.read(&mut raw)?;
            for (r, o) in out.iter_mut().enumerate().take(rows) {
                let id = u32::from_le_bytes(raw[8 * r..8 * r + 4].try_into().expect("4 bytes"));
                let val =
                    f32::from_le_bytes(raw[8 * r + 4..8 * r + 8].try_into().expect("4 bytes"));
                o.clear();
                o.push((id, val));
            }
            return Ok(());
        }
        self.matmul(w, x, logits, rows)?;
        self.top_k_rows(logits, rows, cols, 1, out)
    }

    fn matmul_top_k(
        &self,
        w: &SyclMatrix<'_>,
        x: &SyclBuf,
        logits: &mut SyclBuf,
        rows: usize,
        cols: usize,
        k: usize,
        out: &mut [Vec<(u32, f32)>],
    ) -> Result<()> {
        if rows == 0 || k == 0 {
            return Ok(());
        }
        if k == 1 {
            return self.matmul_argmax(w, x, logits, rows, cols, out);
        }
        if k <= 256
            && let SyclMatrix::LmHead2Stage(h) = w
            && h.rows == cols
            && x.len >= rows * h.cols
        {
            let tiles = h.rows.div_ceil(16);
            // At least 24 tiles (384 exact rescored candidates) for k <= 128, scaling up to 64 tiles (1024).
            let top_t = (k * 3).div_ceil(16).clamp(24, 64).min(tiles);
            let n_cands = top_t * 16;
            let tile_max = self.scratch(123, rows * tiles)?;
            let top_tiles = self.scratch(124, rows * top_t)?;
            let pairs = self.scratch(122, rows * n_cands * 2)?;
            self.dev.lm_head_w4_tilemax(
                &h.w4_codes,
                &h.w4_scales,
                &x.buf,
                &tile_max,
                h.rows,
                h.cols,
                rows,
            )?;
            self.dev
                .lm_head_top_tiles(&tile_max, &top_tiles, tiles, top_t, rows)?;
            self.dev.lm_head_rescore_cands(
                h.ty,
                &h.raw,
                &x.buf,
                &top_tiles,
                &pairs,
                h.rows,
                h.cols,
                top_t,
                rows,
                Some(&self.tables),
            )?;
            let mut raw = vec![0u8; 8 * rows * n_cands];
            pairs.read(&mut raw)?;
            for (r, o) in out.iter_mut().enumerate().take(rows) {
                o.clear();
                o.reserve(n_cands);
                let base = r * n_cands;
                for c in 0..n_cands {
                    let off = 8 * (base + c);
                    let id = u32::from_le_bytes(raw[off..off + 4].try_into().expect("4 bytes"));
                    if id == u32::MAX {
                        continue;
                    }
                    let val =
                        f32::from_le_bytes(raw[off + 4..off + 8].try_into().expect("4 bytes"));
                    o.push((id, val));
                }
                rustico_backend::host::merge_top_k(o, k);
            }
            return Ok(());
        }
        self.matmul(w, x, logits, rows)?;
        self.top_k_rows(logits, rows, cols, k, out)
    }

    fn matmul_draft_top_k(
        &self,
        w: &SyclMatrix<'_>,
        x: &SyclBuf,
        logits: &mut SyclBuf,
        rows: usize,
        cols: usize,
        k: usize,
        special_base: Option<u32>,
        out: &mut [Vec<(u32, f32)>],
    ) -> Result<()> {
        if rows == 0 || k == 0 {
            return Ok(());
        }
        // `RUSTICO_MTP_DRAFT_VOCAB`:
        //   - unset: default 131072 (first 131k BPE tokens + 128 special tokens around `special_base`;
        //     `draft_ms` 0.80 ms, covers >99.5% of English/Italian/code BPE tokens)
        //   - 0: full W4G128 vocabulary without Stage-3 Q6_K rescore
        //   - < 0: disable fast W4 draft and fall back to exact 2-stage `matmul_top_k`
        static DRAFT_VOCAB: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
        let draft_vocab = *DRAFT_VOCAB.get_or_init(|| {
            std::env::var("RUSTICO_MTP_DRAFT_VOCAB")
                .ok()
                .and_then(|s| s.parse::<i64>().ok())
                .unwrap_or(131_072)
        });
        if draft_vocab >= 0
            && rows == 1
            && k <= 256
            && let SyclMatrix::LmHead2Stage(h) = w
            && h.rows == cols
            && x.len >= h.cols
        {
            let full_tiles = h.rows.div_ceil(16);
            let (draft_tiles, special_tile0, special_tiles) =
                if draft_vocab == 0 || (draft_vocab as usize) >= h.rows {
                    (full_tiles, 0, 0)
                } else {
                    let dt = (draft_vocab as usize).div_ceil(16).min(full_tiles);
                    let (st0, stn) = match special_base {
                        Some(sb) => {
                            let s0 = (sb as usize) / 16;
                            if s0 >= dt && s0 + 8 <= full_tiles {
                                (s0, 8)
                            } else {
                                (0, 0)
                            }
                        }
                        None => (0, 0),
                    };
                    (dt, st0, stn)
                };
            let total_tiles = draft_tiles + special_tiles;
            if k == 1 {
                let part_vals = self.scratch(120, total_tiles)?;
                let part_ids = self.scratch(121, total_tiles)?;
                let pairs = self.scratch(122, 2)?;
                self.dev.lm_head_w4_draft_argmax(
                    &h.w4_codes,
                    &h.w4_scales,
                    &x.buf,
                    &part_vals,
                    &part_ids,
                    &pairs,
                    h.rows,
                    h.cols,
                    draft_tiles,
                    special_tile0,
                    special_tiles,
                )?;
                let mut raw = [0u8; 8];
                pairs.read(&mut raw)?;
                let id = u32::from_le_bytes(raw[0..4].try_into().expect("4 bytes"));
                let val = f32::from_le_bytes(raw[4..8].try_into().expect("4 bytes"));
                out[0].clear();
                out[0].push((id, val));
                return Ok(());
            }
            let top_t = (k * 2).div_ceil(16).clamp(8, 24).min(total_tiles);
            let n_cands = top_t * 16;
            let tile_max = self.scratch(123, total_tiles)?;
            let top_tiles = self.scratch(124, top_t)?;
            let pairs = self.scratch(122, n_cands * 2)?;
            self.dev.lm_head_w4_draft_topk(
                &h.w4_codes,
                &h.w4_scales,
                &x.buf,
                &tile_max,
                &top_tiles,
                &pairs,
                h.rows,
                h.cols,
                draft_tiles,
                special_tile0,
                special_tiles,
                top_t,
            )?;
            let mut raw = vec![0u8; 8 * n_cands];
            pairs.read(&mut raw)?;
            let o = &mut out[0];
            o.clear();
            o.reserve(n_cands);
            for c in 0..n_cands {
                let off = 8 * c;
                let id = u32::from_le_bytes(raw[off..off + 4].try_into().expect("4 bytes"));
                if id == u32::MAX {
                    continue;
                }
                let val = f32::from_le_bytes(raw[off + 4..off + 8].try_into().expect("4 bytes"));
                o.push((id, val));
            }
            rustico_backend::host::merge_top_k(o, k);
            return Ok(());
        }
        self.matmul_top_k(w, x, logits, rows, cols, k, out)
    }

    fn rms_norm(
        &self,
        w: &SyclVector,
        eps: f32,
        x: &SyclBuf,
        y: &mut SyclBuf,
        rows: usize,
    ) -> Result<()> {
        let k = w.host.len();
        if x.len < rows * k || y.len < rows * k {
            return Err(other("rms_norm buffers too small"));
        }
        Ok(self
            .dev
            .rms_norm(&x.buf, Some((&w.gpu, 1)), &y.buf, rows, k, eps)?)
    }

    fn hc_init(&self, d: &HcDims, x: &SyclBuf, res: &mut SyclBuf, n: usize) -> Result<()> {
        self.hc_op(0, d, n, 0, &x.buf, &x.buf, &res.buf, &res.buf)
    }

    fn hc_concat(
        &self,
        d: &HcDims,
        e: &SyclBuf,
        h: &SyclBuf,
        out: &mut SyclBuf,
        n: usize,
    ) -> Result<()> {
        self.hc_op(1, d, n, 0, &e.buf, &h.buf, &out.buf, &out.buf)
    }

    fn hc_mix(
        &self,
        d: &HcDims,
        w: &SyclHcMix<'_>,
        res: &SyclBuf,
        y: &mut SyclBuf,
        inject: Option<&mut SyclBuf>,
        n: usize,
    ) -> Result<()> {
        // rows of `ne` per stream; the weight is `count` rows: row % count = stream
        if res.len < n * d.width() || y.len < n * d.n_embd {
            return Err(other("hc_mix buffers too small"));
        }
        static NO_FUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let no_fuse =
            *NO_FUSE.get_or_init(|| std::env::var_os("RUSTICO_SYCL_NO_HC_FUSE").is_some());
        if !no_fuse
            && d.count <= 8
            && d.n_embd % 16 == 0
            && d.low_rank % 128 == 0
            && let (
                SyclMatrix::DpasI8 {
                    w: dw,
                    scale: dsc,
                    rows: drows,
                    cols: dcols,
                    ..
                },
                SyclMatrix::DpasI8 {
                    w: uw,
                    scale: usc,
                    rows: urows,
                    cols: ucols,
                    ..
                },
            ) = (&w.down, &w.up)
            && *dcols == d.width()
            && *urows == d.width()
            && *ucols == d.low_rank
        {
            let b = |slot: usize, floats: usize| self.scratch(40 + slot, floats);
            let (xn, lo2) = (b(0, n * d.width())?, b(2, n * d.low_rank)?);
            let inj_out = if w.down_rows == d.low_rank + d.count {
                match inject {
                    Some(inj) => {
                        if inj.len < n * d.count {
                            return Err(other("hc_mix inject buffer too small"));
                        }
                        Some(&inj.buf)
                    }
                    None => None,
                }
            } else {
                None
            };
            self.dev.rms_norm(
                &res.buf,
                Some((&w.norm, d.count)),
                &xn,
                n * d.count,
                d.n_embd,
                d.eps,
            )?;
            if n >= PREFILL_XMX_MIN && use_prefill_xmx() {
                self.dev.hc_down_dpas_prefill(
                    dw, dsc, &xn, &lo2, inj_out, *drows, *dcols, d.low_rank, d.count, n,
                )?;
                return Ok(self.dev.hc_up_mix_dpas_prefill(
                    uw, usc, &lo2, &xn, &y.buf, d.n_embd, d.count, d.low_rank, n,
                )?);
            }
            self.dev.hc_down_dpas(
                dw, dsc, &xn, &lo2, inj_out, *drows, *dcols, d.low_rank, d.count, n,
            )?;
            return Ok(self
                .dev
                .hc_up_mix_dpas(uw, usc, &lo2, &xn, &y.buf, d.n_embd, d.count, d.low_rank, n)?);
        }
        let b = |slot: usize, floats: usize| self.scratch(40 + slot, floats);
        let (xn, lo, lo2, inj, gate) = (
            b(0, n * d.width())?,
            b(1, n * w.down_rows)?,
            b(2, n * d.low_rank)?,
            b(3, n * d.count)?,
            b(4, n * d.width())?,
        );
        self.dev.rms_norm(
            &res.buf,
            Some((&w.norm, d.count)),
            &xn,
            n * d.count,
            d.n_embd,
            d.eps,
        )?;
        self.matmul_raw(&w.down, &xn, &lo, n)?;
        self.hc_op(2, d, n, w.down_rows, &lo, &lo, &lo2, &inj)?;
        self.matmul_raw(&w.up, &lo2, &gate, n)?;
        self.hc_op(3, d, n, 0, &xn, &gate, &y.buf, &y.buf)?;
        if let Some(inject) = inject
            && w.down_rows == d.low_rank + d.count
        {
            if inject.len < n * d.count {
                return Err(other("hc_mix inject buffer too small"));
            }
            self.dev.copy(&inj, 0, &inject.buf, 0, 4 * n * d.count)?;
        }
        Ok(())
    }

    fn hc_combine(
        &self,
        d: &HcDims,
        res: &mut SyclBuf,
        out: &SyclBuf,
        inject: &SyclBuf,
        n: usize,
    ) -> Result<()> {
        self.hc_op(4, d, n, 0, &out.buf, &inject.buf, &res.buf, &res.buf)
    }

    fn hc_combine_mix(
        &self,
        d: &HcDims,
        w: &SyclHcMix<'_>,
        res: &mut SyclBuf,
        out: &SyclBuf,
        inject: &mut SyclBuf,
        x: &mut SyclBuf,
        n: usize,
    ) -> Result<()> {
        let (ne, count, lr) = (d.n_embd, d.count, d.low_rank);
        // The fused kernels make the q8_1 copy that the integer-dot matvecs read, so they need those
        // (decode and short verification passes, matrices of a type that has one) and aligned sizes.
        let int_dot = |m: &SyclMatrix<'_>, cols: usize| {
            matches!(m, SyclMatrix::Device { ty, cols: c, .. }
                if *c == cols && matches!(ty, QuantType::Q8_0 | QuantType::Q4K | QuantType::Q5K | QuantType::Q6K))
        };
        // RUSTICO_SYCL_NO_HC_FUSE=1 runs the two separate calls (A/B measurements, bit comparisons).
        static NO_FUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let no_fuse =
            *NO_FUSE.get_or_init(|| std::env::var_os("RUSTICO_SYCL_NO_HC_FUSE").is_some());
        // S2.3: 3-launch fused HC on DpasI8 weights (`combine_norm` + `down_dpas` + `up_mix_dpas`).
        if !no_fuse
            && count <= 8
            && ne % 16 == 0
            && lr % 128 == 0
            && w.down_rows == lr + count
            && res.len >= n * d.width()
            && out.len >= n * ne
            && inject.len >= n * count
            && x.len >= n * ne
            && let (
                SyclMatrix::DpasI8 {
                    w: dw,
                    scale: dsc,
                    rows: drows,
                    cols: dcols,
                    ..
                },
                SyclMatrix::DpasI8 {
                    w: uw,
                    scale: usc,
                    rows: urows,
                    cols: ucols,
                    ..
                },
            ) = (&w.down, &w.up)
            && *dcols == d.width()
            && *urows == d.width()
            && *ucols == lr
        {
            let b = |slot: usize, floats: usize| self.scratch(40 + slot, floats);
            let (xn, lo2) = (b(0, n * d.width())?, b(2, n * lr)?);
            self.dev.hc_combine_norm(
                n,
                ne,
                count,
                d.eps,
                &res.buf,
                &out.buf,
                &inject.buf,
                &w.norm,
                &xn,
            )?;
            if n >= PREFILL_XMX_MIN && use_prefill_xmx() {
                self.dev.hc_down_dpas_prefill(
                    dw,
                    dsc,
                    &xn,
                    &lo2,
                    Some(&inject.buf),
                    *drows,
                    *dcols,
                    lr,
                    count,
                    n,
                )?;
                return Ok(self
                    .dev
                    .hc_up_mix_dpas_prefill(uw, usc, &lo2, &xn, &x.buf, ne, count, lr, n)?);
            }
            self.dev.hc_down_dpas(
                dw,
                dsc,
                &xn,
                &lo2,
                Some(&inject.buf),
                *drows,
                *dcols,
                lr,
                count,
                n,
            )?;
            return Ok(self
                .dev
                .hc_up_mix_dpas(uw, usc, &lo2, &xn, &x.buf, ne, count, lr, n)?);
        }
        let fused = !no_fuse
            && (1..GEMM_MIN_TOKENS).contains(&n)
            && self.dev.mmvq_on()
            && ne % 32 == 0
            && lr % 32 == 0
            && w.down_rows == lr + count
            && count <= 32
            && int_dot(&w.down, d.width())
            && int_dot(&w.up, lr)
            && res.len >= n * d.width()
            && out.len >= n * ne
            && inject.len >= n * count
            && x.len >= n * ne;
        if !fused {
            self.hc_combine(d, res, out, inject, n)?;
            return self.hc_mix(d, w, res, x, Some(inject), n);
        }
        let b = |slot: usize, floats: usize| self.scratch(40 + slot, floats);
        let (xn, lo, lo2, gate) = (
            b(0, n * d.width())?,
            b(1, n * w.down_rows)?,
            b(2, n * lr)?,
            b(4, n * d.width())?,
        );
        self.dev.hc_combine_norm_q8(
            n,
            ne,
            count,
            d.eps,
            &res.buf,
            &out.buf,
            &inject.buf,
            &w.norm,
            &xn,
        )?;
        {
            let _kept = KeptQ8(&self.dev);
            self.matmul_raw(&w.down, &xn, &lo, n)?;
        }
        self.dev.hc_low_q8(n, count, lr, &lo, &lo2, &inject.buf)?;
        {
            let _kept = KeptQ8(&self.dev);
            self.matmul_raw(&w.up, &lo2, &gate, n)?;
        }
        self.hc_op(3, d, n, 0, &xn, &gate, &x.buf, &x.buf)
    }

    fn delta_net(
        &self,
        d: &DeltaNetDims,
        w: &SyclDeltaNet<'_>,
        x: &SyclBuf,
        state: &mut SyclDeltaState,
        y: &mut SyclBuf,
        n: usize,
    ) -> Result<()> {
        let (ch, vd, nv, hd) = (d.conv_channels(), d.v_dim(), d.n_v_heads, d.head_dim);
        let stride = ch + vd;
        if hd % 32 != 0 || hd > 256 || d.conv_kernel > 8 {
            return Err(other(format!(
                "DeltaNet head_dim {hd} / kernel {} unsupported",
                d.conv_kernel
            )));
        }
        let b = |slot: usize, floats: usize| self.scratch(20 + slot, floats);
        let (qkvz, ba, conv, o, normed) = (
            b(0, n * stride)?,
            b(1, n * 2 * nv)?,
            b(2, n * ch)?,
            b(3, n * vd)?,
            b(4, n * vd)?,
        );
        {
            let _kept = self.keep_q8(&w.qkvz, &x.buf, n);
            self.matmul_raw(&w.qkvz, &x.buf, &qkvz, n)?;
            self.matmul_raw(&w.beta_alpha, &x.buf, &ba, n)?;
        }
        // If a previous captured pass was never restored or committed (e.g. multi-chunk capture),
        // fold it into `pending` before running the new tokens.
        if let Some(sn) = state.snap.as_mut()
            && sn.uncommitted
        {
            state.pending.store(sn.n, Ordering::Relaxed);
            sn.uncommitted = false;
        }
        if state.capture && state.snap.as_ref().is_none_or(|s| s.cap < n) {
            // Reallocating `snap`: flush any pending replay from the old log first.
            self.flush_delta_pending(state)?;
            let cap = n.max(SNAP_POSITIONS);
            let dt_bias = self.dev.alloc(4 * nv)?;
            let a = self.dev.alloc(4 * nv)?;
            self.dev.copy(&w.dt_bias, 0, &dt_bias, 0, 4 * nv)?;
            self.dev.copy(&w.a, 0, &a, 0, 4 * nv)?;
            state.snap = Some(DeltaSnaps {
                conv: self.dev.alloc(4 * cap * state.conv_len)?,
                log_conv: [self.dev.alloc(4 * cap * ch)?, self.dev.alloc(4 * cap * ch)?],
                log_ba: [
                    self.dev.alloc(4 * cap * 2 * nv)?,
                    self.dev.alloc(4 * cap * 2 * nv)?,
                ],
                cur: 0,
                dt_bias,
                a,
                dims: *d,
                cap,
                n: 0,
                uncommitted: false,
            });
        }
        let snaps = if state.capture {
            state.snap.as_ref()
        } else {
            None
        };
        static NO_GDN_FUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let no_gdn_fuse =
            *NO_GDN_FUSE.get_or_init(|| std::env::var_os("RUSTICO_SYCL_NO_GDN_FUSE").is_some());
        let use_fused = !no_gdn_fuse && hd <= 128 && hd % 32 == 0 && ch % hd == 0;
        if use_fused {
            let next_slot = state.snap.as_ref().map_or(0, |sn| sn.cur ^ 1);
            let log_conv = if state.capture {
                state.snap.as_ref().map(|sn| &sn.log_conv[next_slot])
            } else {
                None
            };
            let log_ba = if state.capture {
                state.snap.as_ref().map(|sn| &sn.log_ba[next_slot])
            } else {
                None
            };
            self.dev.dn_conv_l2(
                &qkvz,
                &w.conv1d,
                &state.conv,
                &conv,
                log_conv,
                n,
                ch,
                stride,
                d.conv_kernel,
                2 * d.n_k_heads,
                hd,
                d.eps,
                snaps.map(|s| &s.conv),
            )?;
            let pending = state.pending.load(Ordering::Relaxed);
            let prev = (pending > 0)
                .then(|| {
                    state
                        .snap
                        .as_ref()
                        .map(|sn| (&sn.log_conv[sn.cur], &sn.log_ba[sn.cur], pending))
                })
                .flatten();
            if n >= 32 && prev.is_none() && !state.capture && hd == 128 && use_prefill_xmx() {
                self.dev.dn_delta_norm_gate_prefill(
                    &conv,
                    &ba,
                    &qkvz,
                    &w.dt_bias,
                    &w.a,
                    &w.norm,
                    &state.ssm,
                    &normed,
                    n,
                    nv,
                    d.n_k_heads,
                    hd,
                    ch,
                    d.qk_dim(),
                    stride,
                    d.eps,
                )?;
            } else {
                self.dev.dn_delta_norm_gate(
                    Some(&conv),
                    Some(&ba),
                    Some(&qkvz),
                    &w.dt_bias,
                    &w.a,
                    Some(&w.norm),
                    &state.ssm,
                    Some(&normed),
                    log_ba,
                    n,
                    nv,
                    d.n_k_heads,
                    hd,
                    ch,
                    d.qk_dim(),
                    stride,
                    d.eps,
                    prev,
                    !state.capture,
                )?;
            }
            state.pending.store(0, Ordering::Relaxed);
            if state.capture
                && let Some(sn) = state.snap.as_mut()
            {
                sn.cur = next_slot;
                sn.n = n;
                sn.uncommitted = true;
            }
            return self.matmul_raw(&w.out, &normed, &y.buf, n);
        }
        self.dev.dn_conv(
            &qkvz,
            &w.conv1d,
            &state.conv,
            &conv,
            n,
            ch,
            stride,
            d.conv_kernel,
            snaps.map(|s| &s.conv),
        )?;
        self.dev.dn_l2(&conv, 2 * d.n_k_heads, hd, ch, d.eps, n)?;
        let pending = state.pending.load(Ordering::Relaxed);
        let prev = (pending > 0)
            .then(|| {
                state
                    .snap
                    .as_ref()
                    .map(|sn| (&sn.log_conv[sn.cur], &sn.log_ba[sn.cur], pending))
            })
            .flatten();
        // When `state.capture` is true, leave `state.ssm` at the committed pre-pass state (writing
        // only the replayed `pending` state if `pending > 0`) and log the tiny `conv`+`ba` inputs
        // instead of writing 2 MB/token SSM snapshots.
        self.dev.dn_delta(
            Some(&conv),
            Some(&ba),
            &w.dt_bias,
            &w.a,
            &state.ssm,
            Some(&o),
            n,
            nv,
            d.n_k_heads,
            hd,
            ch,
            d.qk_dim(),
            prev,
            !state.capture,
        )?;
        state.pending.store(0, Ordering::Relaxed);
        if state.capture
            && let Some(sn) = state.snap.as_mut()
        {
            let next_slot = sn.cur ^ 1;
            self.dev
                .copy(&conv, 0, &sn.log_conv[next_slot], 0, 4 * n * ch)?;
            self.dev
                .copy(&ba, 0, &sn.log_ba[next_slot], 0, 4 * n * 2 * nv)?;
            sn.cur = next_slot;
            sn.n = n;
            sn.uncommitted = true;
        }
        self.dev
            .rms_norm(&o, Some((&w.norm, 1)), &normed, n * nv, hd, d.eps)?;
        self.dev.dn_gate(&normed, &qkvz, n, vd, stride, ch)?;
        self.matmul_raw(&w.out, &normed, &y.buf, n)
    }

    fn sparse_attention(
        &self,
        d: &QsaDims,
        w: &SyclAttention<'_>,
        x: &SyclBuf,
        st: &mut SyclAttnState,
        y: &mut SyclBuf,
        n: usize,
    ) -> Result<()> {
        let (hd, ihd, kvd, qd) = (d.head_dim, d.idx_head_dim, d.kv_dim(), d.q_dim());
        let pos0 = st.len;
        if d.top_k + d.kpool > 4096 || hd > 256 || ihd > 256 || d.kpool > 256 {
            return Err(other("sparse attention dims unsupported"));
        }
        self.grow(st, pos0 + n)?;
        let b = |slot: usize, floats: usize| self.scratch(60 + slot, floats);
        let (qg, q, gate, kr, vr) = (
            b(0, n * d.n_head * 2 * hd)?,
            b(1, n * qd)?,
            b(2, n * qd)?,
            b(3, n * kvd)?,
            b(4, n * kvd)?,
        );
        let (iraw, iq, pos_buf, o) = (
            b(5, n * ihd)?,
            b(6, n * d.idx_n_head * ihd)?,
            b(7, 4 * n)?,
            b(8, n * qd)?,
        );
        // RoPE positions of the tokens: [p, p, p, 0] unless the caller gave them.
        let pos: Vec<i32> = match st.pos.take() {
            Some(p) if p.len() == 4 * n => p,
            Some(p) => {
                return Err(other(format!("{} rope positions for {n} tokens", p.len())));
            }
            None => (0..n)
                .flat_map(|t| {
                    let p = (pos0 + t) as i32;
                    [p, p, p, 0]
                })
                .collect(),
        };
        let pb: Vec<u8> = pos.iter().flat_map(|v| v.to_le_bytes()).collect();
        pos_buf.write_async(&pb)?;
        static NO_QSA_FUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let no_qsa_fuse =
            *NO_QSA_FUSE.get_or_init(|| std::env::var_os("RUSTICO_SYCL_NO_QSA_FUSE").is_some());
        let row = |r: usize, f: usize| 4 * r * f;
        // projections; x is only read until the indexer query (skipped when dense <= top_k)
        let kept = self.keep_q8(&w.q, &x.buf, n);
        self.matmul_raw(&w.q, &x.buf, &qg, n)?;
        if let Some(kvi_m) = &w.kvi {
            let kvi_buf = b(15, n * (2 * kvd + ihd))?;
            self.matmul_raw(kvi_m, &x.buf, &kvi_buf, n)?;
            let theta_scale = d.rope.freq_base.powf(-2.0 / d.rope.n_dims as f32);
            let s = d.rope.sections.map(|v| v as i32);
            self.dev.qsa_prep(
                &qg,
                &w.q_norm,
                &kvi_buf,
                &w.k_norm,
                &pos_buf,
                &q,
                &gate,
                &st.k,
                &st.v,
                &st.raw,
                d.n_head,
                d.n_head_kv,
                hd,
                ihd,
                pos0,
                d.rope.n_dims,
                theta_scale,
                s,
                d.rope.interleaved,
                d.eps,
                n,
            )?;
        } else {
            self.dev
                .qsa_split(&qg, &w.q_norm, &q, &gate, d.n_head, hd, d.eps, n)?;
            self.rope(&d.rope, &q, &pos_buf, n, d.n_head, hd)?;
            self.matmul_raw(w.k.as_ref().expect("k"), &x.buf, &kr, n)?;
            self.dev
                .rms_norm(&kr, Some((&w.k_norm, 1)), &kr, n * d.n_head_kv, hd, d.eps)?;
            self.rope(&d.rope, &kr, &pos_buf, n, d.n_head_kv, hd)?;
            self.matmul_raw(w.v.as_ref().expect("v"), &x.buf, &vr, n)?;
            self.matmul_raw(w.idx_k.as_ref().expect("idx_k"), &x.buf, &iraw, n)?;
            self.dev.copy(&kr, 0, &st.k, row(pos0, kvd), row(n, kvd))?;
            self.dev.copy(&vr, 0, &st.v, row(pos0, kvd), row(n, kvd))?;
            self.dev
                .copy(&iraw, 0, &st.raw, row(pos0, ihd), row(n, ihd))?;
        }
        st.len += n;
        // pooled keys of the blocks completed by these tokens (always maintained for > top_k)
        let (nb_old, nb_new) = (pos0 / d.kpool, st.len / d.kpool);
        if nb_new > nb_old {
            let m = nb_new - nb_old;
            let pooled = b(9, m * ihd)?;
            self.dev.qsa_pool(
                &st.raw,
                &w.idx_k_norm,
                &pooled,
                nb_old,
                d.kpool,
                ihd,
                d.eps,
                m,
            )?;
            let bpos = b(10, 4 * m)?;
            let p: Vec<u8> = (nb_old..nb_new)
                .flat_map(|bk| [(bk * d.kpool) as i32; 4])
                .flat_map(|v| v.to_le_bytes())
                .collect();
            bpos.write_async(&p)?;
            self.rope(&d.rope, &pooled, &bpos, m, 1, ihd)?;
            self.dev
                .copy(&pooled, 0, &st.pooled, row(nb_old, ihd), row(m, ihd))?;
        }
        let stride = d.top_k + d.kpool;
        let nsplit = SyclDevice::attend_splits(stride, n);
        let part = b(14, n * d.n_head * nsplit * (hd + 2))?;
        let xmx = n >= PREFILL_XMX_MIN
            && use_prefill_xmx()
            && hd == 256
            && d.n_head % d.n_head_kv == 0
            && d.n_head / d.n_head_kv <= 8;
        // S2.2: when every token's causal prefix fits inside `top_k`, every past position is attended,
        // so skip `idx_q`, `rms_norm`, `rope`, `qsa_scores` and `qsa_select` (-5 launches/layer!).
        if !no_qsa_fuse && st.len <= d.top_k {
            drop(kept);
            if xmx {
                self.dev.qsa_attend_dense_prefill(
                    &q,
                    &st.k,
                    &st.v,
                    &gate,
                    &o,
                    d.n_head,
                    d.n_head_kv,
                    hd,
                    n,
                    pos0,
                )?;
            } else {
                self.dev.qsa_attend_dense(
                    &q,
                    &st.k,
                    &st.v,
                    &gate,
                    &o,
                    &part,
                    d.n_head,
                    d.n_head_kv,
                    hd,
                    stride,
                    nsplit,
                    n,
                    pos0,
                )?;
            }
            return self.matmul_raw(&w.o, &o, &y.buf, n);
        }
        // indexer query and block scores (needed once sequence length exceeds `top_k`)
        self.matmul_raw(&w.idx_q, &x.buf, &iq, n)?;
        drop(kept);
        self.dev.rms_norm(
            &iq,
            Some((&w.idx_q_norm, 1)),
            &iq,
            n * d.idx_n_head,
            ihd,
            d.eps,
        )?;
        self.rope(&d.rope, &iq, &pos_buf, n, d.idx_n_head, ihd)?;
        let nbmax = (pos0 + n) / d.kpool;
        let (cells, count) = (b(11, n * stride)?, b(12, n)?);
        if nbmax > 0 {
            let scores = b(13, n * nbmax)?;
            if xmx && d.idx_n_head == 4 && ihd == 128 {
                self.dev.qsa_scores_prefill(
                    &iq,
                    &st.pooled,
                    &scores,
                    pos0,
                    d.idx_n_head,
                    ihd,
                    d.kpool,
                    nbmax,
                    n,
                )?;
            } else {
                self.dev.qsa_scores(
                    &iq,
                    &st.pooled,
                    &scores,
                    pos0,
                    d.idx_n_head,
                    ihd,
                    d.kpool,
                    nbmax,
                    n,
                )?;
            }
            self.dev.qsa_select(
                &scores, &cells, &count, pos0, d.kpool, d.top_k, nbmax, stride, n,
            )?;
        } else {
            // no complete block yet: every token attends its own incomplete block (the tail)
            let scores = b(13, n)?;
            self.dev.qsa_select(
                &scores, &cells, &count, pos0, d.kpool, d.top_k, 1, stride, n,
            )?;
        }
        if xmx && use_sparse_xmx() && 16 % d.kpool == 0 {
            let un = b(
                16,
                n.div_ceil(8) * SyclDevice::union_stride(stride, d.kpool),
            )?;
            self.dev.qsa_attend_sparse_prefill(
                &q,
                &st.k,
                &st.v,
                &cells,
                &count,
                &un,
                &gate,
                &o,
                d.n_head,
                d.n_head_kv,
                hd,
                stride,
                d.kpool,
                n,
                pos0,
            )?;
            return self.matmul_raw(&w.o, &o, &y.buf, n);
        }
        self.dev.qsa_attend(
            &q,
            &st.k,
            &st.v,
            &cells,
            &count,
            &gate,
            &o,
            &part,
            d.n_head,
            d.n_head_kv,
            hd,
            stride,
            nsplit,
            n,
        )?;
        self.matmul_raw(&w.o, &o, &y.buf, n)
    }

    fn prepare_fused_moe<'m>(
        &self,
        gate_up: &QTensor<'m>,
        down: &QTensor<'m>,
    ) -> Result<Option<SyclFusedMoe>> {
        if crate::is_stub() {
            return Ok(None);
        }
        let (Some(gu_ty), Some(dn_ty)) = (quant_type(gate_up.ty), quant_type(down.ty)) else {
            return Ok(None);
        };
        if gate_up.cols % gu_ty.block().1 != 0 || down.cols % dn_ty.block().1 != 0 {
            return Ok(None);
        }
        let (Some(gu_buf), Some(dn_buf)) = (
            self.upload_weights(gate_up.data())?,
            self.upload_weights(down.data())?,
        ) else {
            return Ok(None);
        };
        Ok(Some(SyclFusedMoe {
            gate_up: gu_buf,
            gu_ty,
            down: dn_buf,
            dn_ty,
            hidden: gate_up.cols,
            inter: down.cols,
        }))
    }

    fn fused_moe_situ(
        &self,
        w: &SyclFusedMoe,
        x: &SyclBuf,
        ids: &[u32],
        wts: &[f32],
        y: &mut SyclBuf,
        n: usize,
        n_used: usize,
        beta: f32,
        lb: f32,
    ) -> Result<()> {
        let slots = n * n_used;
        let (e, ff) = (w.hidden, w.inter);
        let b = |slot: usize, floats: usize| self.scratch(slot, floats);
        let (ids_buf, wts_buf, gu_buf, act_buf, dn_buf) = (
            b(1, slots)?,
            b(2, slots)?,
            b(3, slots * 2 * ff)?,
            b(5, slots * ff)?,
            b(6, slots * e)?,
        );
        let dummy = b(7, 1)?;
        // SAFETY: `ids` (`u32`) and `wts` (`f32`) are POD slices with 4-byte little-endian elements.
        let id_bytes =
            unsafe { std::slice::from_raw_parts(ids.as_ptr().cast::<u8>(), ids.len() * 4) };
        let wt_bytes =
            unsafe { std::slice::from_raw_parts(wts.as_ptr().cast::<u8>(), wts.len() * 4) };
        ids_buf.write_async(id_bytes)?;
        wts_buf.write_async(wt_bytes)?;
        self.dev.matvec_ids(
            w.gu_ty,
            &w.gate_up,
            &x.buf,
            &gu_buf,
            &ids_buf,
            2 * ff,
            e,
            slots,
            n_used,
            Some(&self.tables),
        )?;
        self.dev
            .situ_split(&gu_buf, &act_buf, slots, ff, beta, lb)?;
        self.dev.matvec_ids(
            w.dn_ty,
            &w.down,
            &act_buf,
            &dn_buf,
            &ids_buf,
            e,
            ff,
            slots,
            1,
            Some(&self.tables),
        )?;
        self.dev.moe_combine(
            &dn_buf, &wts_buf, &dummy, &dummy, &y.buf, e, n_used, false, n,
        )?;
        Ok(())
    }

    fn moe_ffn(
        &self,
        d: &MoeDims,
        w: &SyclMoe<'_>,
        x: &SyclBuf,
        y: &mut SyclBuf,
        n: usize,
    ) -> Result<()> {
        let Some(dev_moe) = &w.dev else {
            let ne = w.host.router.cols;
            return self.on_host(&[(x, n * ne)], &mut [(y, n * ne)], |i, o| {
                self.cpu.moe_ffn(d, &w.host, &i[0], &mut o[0], n)
            });
        };
        if let DevMoe::W4Dpas(m) = dev_moe {
            let (ne, ne_x, nu, inter) = (m.hidden, d.n_expert, d.n_used, m.inter);
            if x.len < n * ne || y.len < n * ne {
                return Err(other("moe_ffn buffers too small"));
            }
            let b = |slot: usize, floats: usize| self.scratch(slot, floats);
            let shared_gw = m.shared.as_ref().map(|s| &s.gate_inp_w);
            // S3.1: full-batch expert-grouped XMX prefill (`n > 8`): zero copies, each expert
            // loaded once across all `n` tokens instead of `ceil(n/8)` chunks.
            if n >= PREFILL_XMX_MIN && use_prefill_xmx() && ne_x <= 1024 && nu <= 16 {
                let slots = n * nu;
                let (logits, wts, h_buf, out_buf) = (
                    b(0, n * ne_x)?,
                    b(2, slots)?,
                    b(5, slots * inter)?,
                    b(6, slots * ne)?,
                );
                let (sh_out, gl) = (b(7, n * ne)?, b(8, n)?);
                let (exp_counts, exp_offsets, slot_exp, slot_local, sorted_tok, sorted_slot) = (
                    b(130, ne_x)?,
                    b(131, ne_x + 1)?,
                    b(132, slots)?,
                    b(133, slots)?,
                    b(134, slots)?,
                    b(135, slots)?,
                );
                let max_works = ne_x + slots.div_ceil(16);
                let work_buf = b(137, 1 + 3 * max_works)?;
                self.matmul_raw(&m.router, &x.buf, &logits, n)?;
                self.dev.moe_route_prefill(
                    &logits,
                    &x.buf,
                    shared_gw,
                    &wts,
                    &gl,
                    &exp_counts,
                    &exp_offsets,
                    &slot_exp,
                    &slot_local,
                    &sorted_tok,
                    &sorted_slot,
                    &work_buf,
                    ne_x,
                    nu,
                    ne,
                    n,
                )?;
                self.dev.moe_dpas_gu_prefill(
                    &x.buf,
                    &m.blobs,
                    &work_buf,
                    &sorted_tok,
                    &sorted_slot,
                    &h_buf,
                    ne_x,
                    n,
                    nu,
                    ne,
                    inter,
                    m.g32,
                    m.expert_stride,
                    m.gu_codes_off,
                    m.gu_scales_off,
                )?;
                self.dev.moe_dpas_dn_prefill(
                    &h_buf,
                    &m.blobs,
                    &work_buf,
                    &sorted_slot,
                    &out_buf,
                    ne_x,
                    n,
                    nu,
                    ne,
                    inter,
                    m.g32,
                    m.expert_stride,
                    m.dn_codes_off,
                    m.dn_scales_off,
                )?;
                if let Some(s) = &m.shared {
                    let sh_gu_tmp = b(136, n * 2 * s.inter)?;
                    let sh_h = b(11, n * s.inter)?;
                    self.dev.dpas_i8_prefill(
                        &s.sgu_w,
                        &s.sgu_sc,
                        &x.buf,
                        &sh_gu_tmp,
                        2 * s.inter,
                        ne,
                        n,
                    )?;
                    self.dev.swiglu_split(&sh_gu_tmp, &sh_h, n, s.inter)?;
                    self.dev
                        .dpas_i8_prefill(&s.sdn_w, &s.sdn_sc, &sh_h, &sh_out, ne, s.inter, n)?;
                }
                self.dev.moe_combine(
                    &out_buf,
                    &wts,
                    &sh_out,
                    &gl,
                    &y.buf,
                    ne,
                    nu,
                    m.shared.is_some(),
                    n,
                )?;
                return Ok(());
            }
            let max_c = n.min(8);
            let max_slots = max_c * nu;
            let (logits, wts, h_buf, out_buf) = (
                b(0, max_c * ne_x)?,
                b(2, max_slots)?,
                b(5, max_slots * inter)?,
                b(6, max_slots * ne)?,
            );
            let (sh_out, gl, route_buf) = (b(7, max_c * ne)?, b(8, max_c)?, b(14, 1024)?);
            let si = m.shared.as_ref().map_or(1, |s| s.inter);
            let sh_h = b(11, max_c * si)?;
            let shared_gu = m.shared.as_ref().map(|s| (&s.sgu_w, &s.sgu_sc, s.inter));
            let shared_dn = m.shared.as_ref().map(|s| (&s.sdn_w, &s.sdn_sc, s.inter));
            for r0 in (0..n).step_by(8) {
                let mc = (n - r0).min(8);
                let (x_chunk, y_chunk) = if r0 == 0 && mc == n {
                    (&x.buf, &y.buf)
                } else {
                    let xc = b(16, mc * ne)?;
                    let yc = b(17, mc * ne)?;
                    self.dev.copy(&x.buf, 4 * r0 * ne, &xc, 0, 4 * mc * ne)?;
                    // Run directly into `yc` and copy back below.
                    self.matmul_raw(&m.router, &xc, &logits, mc)?;
                    self.dev.moe_route_pack(
                        &logits, &xc, shared_gw, &wts, &gl, &route_buf, ne_x, nu, ne, mc,
                    )?;
                    self.dev.moe_dpas_gu(
                        &xc,
                        &m.blobs,
                        shared_gu,
                        &route_buf,
                        &h_buf,
                        &sh_h,
                        mc,
                        nu,
                        ne,
                        inter,
                        m.g32,
                        m.expert_stride,
                        m.gu_codes_off,
                        m.gu_scales_off,
                    )?;
                    self.dev.moe_dpas_dn(
                        &h_buf,
                        &sh_h,
                        &m.blobs,
                        shared_dn,
                        &route_buf,
                        &out_buf,
                        &sh_out,
                        mc,
                        nu,
                        ne,
                        inter,
                        m.g32,
                        m.expert_stride,
                        m.dn_codes_off,
                        m.dn_scales_off,
                    )?;
                    self.dev.moe_combine(
                        &out_buf,
                        &wts,
                        &sh_out,
                        &gl,
                        &yc,
                        ne,
                        nu,
                        m.shared.is_some(),
                        mc,
                    )?;
                    self.dev.copy(&yc, 0, &y.buf, 4 * r0 * ne, 4 * mc * ne)?;
                    continue;
                };
                // Fast path (`n <= 8`): 5 launches total, zero copies.
                self.matmul_raw(&m.router, x_chunk, &logits, mc)?;
                self.dev.moe_route_pack(
                    &logits, x_chunk, shared_gw, &wts, &gl, &route_buf, ne_x, nu, ne, mc,
                )?;
                self.dev.moe_dpas_gu(
                    x_chunk,
                    &m.blobs,
                    shared_gu,
                    &route_buf,
                    &h_buf,
                    &sh_h,
                    mc,
                    nu,
                    ne,
                    inter,
                    m.g32,
                    m.expert_stride,
                    m.gu_codes_off,
                    m.gu_scales_off,
                )?;
                self.dev.moe_dpas_dn(
                    &h_buf,
                    &sh_h,
                    &m.blobs,
                    shared_dn,
                    &route_buf,
                    &out_buf,
                    &sh_out,
                    mc,
                    nu,
                    ne,
                    inter,
                    m.g32,
                    m.expert_stride,
                    m.dn_codes_off,
                    m.dn_scales_off,
                )?;
                self.dev.moe_combine(
                    &out_buf,
                    &wts,
                    &sh_out,
                    &gl,
                    y_chunk,
                    ne,
                    nu,
                    m.shared.is_some(),
                    mc,
                )?;
            }
            return Ok(());
        }
        let DevMoe::Raw(g) = dev_moe else {
            unreachable!()
        };
        let (ne, nu) = match &g.router {
            SyclMatrix::Device { cols, .. }
            | SyclMatrix::DpasI8 { cols, .. }
            | SyclMatrix::DpasBf16 { cols, .. } => (*cols, d.n_used),
            SyclMatrix::LmHead2Stage(h) => (h.cols, d.n_used),
            SyclMatrix::Host(_) => unreachable!("checked in prepare_moe"),
        };
        let ne_x = d.n_expert;
        if x.len < n * ne || y.len < n * ne {
            return Err(other("moe_ffn buffers too small"));
        }
        let (ffn, slots) = (g.up.rows, n * nu);
        let b = |slot: usize, floats: usize| self.scratch(slot, floats);
        let (logits, ids, wts) = (b(0, n * ne_x)?, b(1, slots)?, b(2, slots)?);
        let (gt, up, h, out) = (
            b(3, slots * ffn)?,
            b(4, slots * ffn)?,
            b(5, slots * ffn)?,
            b(6, slots * ne)?,
        );
        // x is only read until the shared expert's gate
        let kept = self.keep_q8(&g.router, &x.buf, n);
        self.matmul_raw(&g.router, &x.buf, &logits, n)?;
        self.dev.moe_route(&logits, &ids, &wts, ne_x, nu, n)?;
        // a batch: group the slots by expert, then one tiled product per expert (from
        // GEMM_MIN_TOKENS tokens) or the integer matvec reading each expert once for its slots (the
        // same bits per slot as alone). One token has 8 distinct experts; at 2 tokens the sort costs
        // more than the shared reads save (verify pass on text, B60: 18.8 → 19.5 ms; 3 tokens 22.6 →
        // 21.9, 8 tokens 40.2 → 36.2)
        let gemm = n >= GEMM_MIN_TOKENS
            && [&g.gate, &g.up, &g.down]
                .iter()
                .all(|e| crate::kernels::gemm_ok(e.ty, e.cols));
        let sorted = if gemm || n >= SORTED_MIN_TOKENS {
            let (perm, offs) = (b(12, slots)?, b(13, ne_x + 1)?);
            let act = (!gemm).then(|| b(15, slots.min(ne_x))).transpose()?;
            self.dev
                .moe_sort(&ids, &perm, &offs, act.as_deref(), slots, ne_x)?;
            Some((perm, offs, act))
        } else {
            None
        };
        let run = |e: &SyclExperts, x: &DeviceBuf, y: &DeviceBuf, xdiv: usize| -> Result<()> {
            match &sorted {
                Some((perm, offs, _)) if gemm => Ok(self.dev.gemm_ids(
                    e.ty,
                    &e.buf,
                    x,
                    y,
                    perm,
                    offs,
                    e.rows,
                    e.cols,
                    n,
                    slots,
                    xdiv,
                    ne_x,
                    Some(&self.tables),
                )?),
                Some((perm, offs, Some(act)))
                    if self.dev.matvec_sorted(
                        e.ty,
                        &e.buf,
                        x,
                        y,
                        perm,
                        offs,
                        act,
                        e.rows,
                        e.cols,
                        slots,
                        xdiv,
                        ne_x,
                        n,
                        Some(&self.tables),
                    )? =>
                {
                    Ok(())
                }
                _ => self.matvec_ids(e, x, y, &ids, slots, xdiv),
            }
        };
        run(&g.gate, &x.buf, &gt, nu)?;
        run(&g.up, &x.buf, &up, nu)?;
        self.dev.swiglu(&gt, &up, &h, slots * ffn)?;
        run(&g.down, &h, &out, 1)?;
        let (sh, gl) = (b(7, n * ne)?, b(8, n)?);
        if let Some(s) = &g.shared {
            let sffn = match &s.up {
                SyclMatrix::Device { rows, .. }
                | SyclMatrix::DpasI8 { rows, .. }
                | SyclMatrix::DpasBf16 { rows, .. } => *rows,
                SyclMatrix::LmHead2Stage(h) => h.rows,
                SyclMatrix::Host(m) => m.rows,
            };
            let (sg, su, shh) = (b(9, n * sffn)?, b(10, n * sffn)?, b(11, n * sffn)?);
            self.matmul_raw(&s.gate, &x.buf, &sg, n)?;
            self.matmul_raw(&s.up, &x.buf, &su, n)?;
            self.dev.swiglu(&sg, &su, &shh, n * sffn)?;
            self.matmul_raw(&s.down, &shh, &sh, n)?;
            self.matmul_raw(&s.gate_inp, &x.buf, &gl, n)?;
        }
        drop(kept);
        self.dev
            .moe_combine(&out, &wts, &sh, &gl, &y.buf, ne, nu, g.shared.is_some(), n)?;
        Ok(())
    }

    fn engram_prefetch(
        &self,
        p: &EngramParams,
        w: &SyclEngram<'_>,
        tokens: &[u32],
        st: &SyclEngramState,
    ) -> Result<()> {
        lock(&w.rows).prefetch(&rustico_backend::host::hash_rows_ahead(p, tokens, &st.prev));
        Ok(())
    }

    fn engram_hot_rows(&self, w: &SyclEngram<'_>, n: usize) -> Vec<(u32, u32)> {
        lock(&w.rows).hot_rows(n)
    }

    fn engram_warm(&self, w: &SyclEngram<'_>, prior: &[(u32, u32)]) -> usize {
        lock(&w.rows).warm(prior)
    }

    fn engram(
        &self,
        p: &EngramParams,
        w: &SyclEngram<'_>,
        tokens: &[u32],
        st: &mut SyclEngramState,
        res: &mut SyclBuf,
    ) -> Result<()> {
        let n = tokens.len();
        let (ne, width, hist) = (p.n_embd, p.width(), p.history());
        if st.capture {
            if st.snap.as_ref().is_none_or(|s| s.cap < n) {
                let cap = n.max(SNAP_POSITIONS);
                st.snap = Some(EngramSnaps {
                    conv: self.dev.alloc(4 * cap * st.conv_len.max(1))?,
                    cap,
                    prev: Vec::new(),
                });
            }
            if let Some(sn) = st.snap.as_mut() {
                sn.prev.clear();
            }
        }
        if hist > 32 || p.conv_kernel > 8 {
            return Err(other("Engram conv dims unsupported"));
        }
        if res.len < n * width {
            return Err(other("engram residual buffer too small"));
        }
        // hashing and the table rows on the host
        let emb_w = p.n_heads() * p.head_dim;
        let mut emb = vec![0.0; n * emb_w];
        let mut table = lock(&w.rows);
        for (&tok, out) in tokens.iter().zip(emb.chunks_mut(emb_w)) {
            let rows = rustico_backend::host::hash_rows(p, tok, &st.prev);
            st.prev.rotate_right(1);
            if let Some(first) = st.prev.first_mut() {
                *first = Some(tok);
            }
            if st.capture
                && let Some(sn) = st.snap.as_mut()
            {
                sn.prev.push(st.prev.clone());
            }
            for (&r, e) in rows.iter().zip(out.chunks_mut(p.head_dim)) {
                table.read(r, e).map_err(other)?;
            }
        }
        drop(table);
        let b = |slot: usize, floats: usize| self.scratch(80 + slot, floats);
        let (embb, key, value, gate, gated, normed) = (
            b(0, n * emb_w)?,
            b(1, n * width)?,
            b(2, n * ne)?,
            b(3, n * p.count)?,
            b(4, n * width)?,
            b(5, n * width)?,
        );
        self.write_f32(&emb, &embb)?;
        {
            let _kept = self.keep_q8(&w.key, &embb, n);
            self.matmul_raw(&w.key, &embb, &key, n)?;
            self.matmul_raw(&w.value, &embb, &value, n)?;
        }
        self.dev.eg_gate(
            &key,
            &res.buf,
            &w.norm_key,
            &w.norm_query,
            &gate,
            ne,
            p.count,
            p.eps,
            n,
        )?;
        self.dev.eg_mul(&value, &gate, &gated, n, ne, p.count)?;
        self.dev.rms_norm(
            &gated,
            Some((&w.norm_conv, p.count)),
            &normed,
            n * p.count,
            ne,
            p.eps,
        )?;
        self.dev.eg_conv(
            &normed,
            &gated,
            &w.conv1d,
            &st.conv,
            &res.buf,
            n,
            width,
            p.conv_kernel,
            hist,
            p.ngram_size,
            if st.capture {
                st.snap.as_ref().map(|s| &s.conv)
            } else {
                None
            },
        )?;
        Ok(())
    }

    fn save_delta_net(&self, s: &SyclDeltaState) -> Result<Vec<f32>> {
        self.flush_delta_pending(s)?;
        let mut v = vec![0f32; s.conv_len + s.ssm_len];
        let (conv, ssm) = v.split_at_mut(s.conv_len);
        self.read_f32_into(&s.conv, 0, conv)?;
        self.read_f32_into(&s.ssm, 0, ssm)?;
        Ok(v)
    }

    fn load_delta_net(&self, s: &mut SyclDeltaState, data: &[f32]) -> Result<()> {
        if data.len() != s.conv_len + s.ssm_len {
            return Err(other(format!(
                "{} f32 for a DeltaNet state of {}",
                data.len(),
                s.conv_len + s.ssm_len
            )));
        }
        s.pending.store(0, Ordering::Relaxed);
        if let Some(sn) = s.snap.as_mut() {
            sn.n = 0;
            sn.uncommitted = false;
        }
        self.write_f32(&data[..s.conv_len], &s.conv)?;
        self.write_f32(&data[s.conv_len..], &s.ssm)
    }

    fn copy_delta_net(&self, dst: &mut SyclDeltaState, src: &SyclDeltaState) -> Result<()> {
        if dst.conv_len != src.conv_len || dst.ssm_len != src.ssm_len {
            return Err(other("states of other dims"));
        }
        self.flush_delta_pending(src)?;
        dst.pending.store(0, Ordering::Relaxed);
        if let Some(sn) = dst.snap.as_mut() {
            sn.n = 0;
            sn.uncommitted = false;
        }
        self.dev
            .copy(&src.conv, 0, &dst.conv, 0, 4 * src.conv_len)?;
        self.dev.copy(&src.ssm, 0, &dst.ssm, 0, 4 * src.ssm_len)?;
        Ok(())
    }

    fn snapshots_supported(&self) -> bool {
        true
    }

    fn delta_net_capture(&self, s: &mut SyclDeltaState, on: bool) -> Result<()> {
        if !on
            && s.capture
            && let Some(sn) = s.snap.as_mut()
            && sn.uncommitted
        {
            // Full accept (`spec_commit`): defer advancing `ssm` by `sn.n` tokens to the next pass.
            s.pending.store(sn.n, Ordering::Relaxed);
            sn.uncommitted = false;
        }
        s.capture = on;
        Ok(())
    }

    fn delta_net_restore(&self, s: &mut SyclDeltaState, j: usize) -> Result<bool> {
        let Some(sn) = s.snap.as_mut().filter(|sn| j < sn.n) else {
            return Ok(false);
        };
        self.dev
            .copy(&sn.conv, 4 * j * s.conv_len, &s.conv, 0, 4 * s.conv_len)?;
        // `s.ssm` is still at the pre-pass state; replay tokens `0..=j` lazily on the next step.
        s.pending.store(j + 1, Ordering::Relaxed);
        sn.uncommitted = false;
        Ok(true)
    }

    fn engram_capture(&self, s: &mut SyclEngramState, on: bool) -> Result<()> {
        s.capture = on;
        Ok(())
    }

    fn engram_restore(&self, s: &mut SyclEngramState, j: usize) -> Result<bool> {
        let Some(sn) = s.snap.as_ref().filter(|sn| j < sn.prev.len()) else {
            return Ok(false);
        };
        if s.conv_len > 0 {
            self.dev
                .copy(&sn.conv, 4 * j * s.conv_len, &s.conv, 0, 4 * s.conv_len)?;
        }
        s.prev.clone_from(&sn.prev[j]);
        Ok(true)
    }

    fn truncate_attention(&self, _d: &QsaDims, s: &mut SyclAttnState, len: usize) -> Result<bool> {
        if len > s.len {
            return Ok(false);
        }
        s.len = len;
        Ok(true)
    }

    fn mark_attention(&self, d: &QsaDims, s: &SyclAttnState) -> Result<AttentionMark> {
        let ihd = d.idx_head_dim;
        let start = s.len - s.len % d.kpool;
        Ok(AttentionMark {
            len: s.len,
            raw: self.rows(&s.raw, start, s.len, ihd)?,
        })
    }

    fn rewind_attention(
        &self,
        d: &QsaDims,
        s: &mut SyclAttnState,
        m: &AttentionMark,
    ) -> Result<()> {
        let ihd = d.idx_head_dim;
        let start = m.len - m.len % d.kpool;
        if m.len > s.len || m.raw.len() != (m.len - start) * ihd {
            return Err(other(format!(
                "rewind to {} ({} raw f32) in a cache of {}",
                m.len,
                m.raw.len(),
                s.len
            )));
        }
        if !m.raw.is_empty() {
            s.raw.write_at(4 * start * ihd, &f32_bytes(&m.raw))?;
        }
        s.len = m.len;
        Ok(())
    }

    fn export_attention(
        &self,
        d: &QsaDims,
        s: &SyclAttnState,
        from: usize,
        to: usize,
    ) -> Result<Vec<u8>> {
        let (kvd, ihd, kp) = (d.kv_dim(), d.idx_head_dim, d.kpool);
        let aligned = to % kp == 0;
        if from > to || from % kp != 0 || to > s.len || !(aligned || to == s.len) {
            return Err(other(format!(
                "export rows {from}..{to} (kpool {kp}) of a cache of {}",
                s.len
            )));
        }
        let tail = to % kp;
        // (buffer, first row, rows, f32 per row), as little-endian bytes one after the other
        let parts = [
            (&s.k, from, to - from, kvd),
            (&s.v, from, to - from, kvd),
            (&s.pooled, from / kp, to / kp - from / kp, ihd),
            (&s.raw, to - tail, tail, ihd),
        ];
        let total: usize = parts.iter().map(|p| 4 * p.2 * p.3).sum();
        let mut out = Vec::with_capacity(total + 4);
        out.resize(total, 0);
        let mut at = 0;
        for (b, row, rows, width) in parts {
            let len = 4 * rows * width;
            if len > 0 {
                b.read_at(4 * row * width, &mut out[at..at + len])?;
            }
            at += len;
        }
        out.extend((tail as u32).to_le_bytes());
        Ok(out)
    }

    fn import_attention(
        &self,
        d: &QsaDims,
        s: &mut SyclAttnState,
        from: usize,
        data: &[u8],
    ) -> Result<()> {
        let (kvd, ihd, kp) = (d.kv_dim(), d.idx_head_dim, d.kpool);
        let bad = || {
            other(format!(
                "import of {} bytes at {from} into a cache of {}",
                data.len(),
                s.len
            ))
        };
        let (body, t) = data.split_last_chunk::<4>().ok_or_else(bad)?;
        let tail = u32::from_le_bytes(*t) as usize;
        let block_bytes = 4 * (2 * kp * kvd + ihd);
        let tail_bytes = 4 * (2 * tail * kvd + ihd * tail);
        if from != s.len
            || from % kp != 0
            || tail >= kp
            || body.len() < tail_bytes
            || (body.len() - tail_bytes) % block_bytes != 0
        {
            return Err(bad());
        }
        let blocks = (body.len() - tail_bytes) / block_bytes;
        let rows = blocks * kp + tail;
        self.grow(s, from + rows)?;
        let (kb, rest) = body.split_at(4 * rows * kvd);
        let (vb, rest) = rest.split_at(4 * rows * kvd);
        let (pb, rb) = rest.split_at(4 * blocks * ihd);
        if !kb.is_empty() {
            s.k.write_at(4 * from * kvd, kb)?;
            s.v.write_at(4 * from * kvd, vb)?;
        }
        if !pb.is_empty() {
            s.pooled.write_at(4 * (from / kp * ihd), pb)?;
        }
        // raw keys of the complete blocks are never read again; the tail's are real
        if !rb.is_empty() {
            s.raw.write_at(4 * ((from + blocks * kp) * ihd), rb)?;
        }
        s.len = from + rows;
        Ok(())
    }

    fn save_engram(&self, s: &SyclEngramState) -> Result<EngramMark> {
        Ok(EngramMark {
            prev: s.prev.clone(),
            conv: self.read_f32(&s.conv, s.conv_len)?,
        })
    }

    fn load_engram(&self, s: &mut SyclEngramState, m: &EngramMark) -> Result<()> {
        if m.prev.len() != s.prev.len() || m.conv.len() != s.conv_len {
            return Err(other("mark of another Engram shape"));
        }
        s.prev.clone_from(&m.prev);
        self.write_f32(&m.conv, &s.conv)
    }

    fn steer_rows(
        &self,
        buf: &mut SyclBuf,
        dir: &SyclBuf,
        scale: f32,
        mode: u32,
        n_rows: usize,
        n_embd: usize,
    ) -> Result<()> {
        if scale == 0.0 || n_rows == 0 || n_embd == 0 {
            return Ok(());
        }
        unsafe extern "C" {
            fn rsycl_ink_steer(
                c: *mut crate::RawCtx,
                x: *mut f32,
                dir: *const f32,
                scale: f32,
                mode: std::ffi::c_int,
                t: std::ffi::c_int,
                e: std::ffi::c_int,
            ) -> std::ffi::c_int;
        }
        // SAFETY: `buf` holds at least `n_rows * n_embd` f32s and `dir` holds `n_embd` f32s on device.
        let rc = unsafe {
            rsycl_ink_steer(
                self.dev.c(),
                buf.buf.ptr.cast::<f32>(),
                dir.buf.ptr.cast::<f32>(),
                scale,
                mode as std::ffi::c_int,
                n_rows as std::ffi::c_int,
                n_embd as std::ffi::c_int,
            )
        };
        if rc != 0 {
            return Err(other(format!("rsycl_ink_steer failed ({rc})")));
        }
        Ok(())
    }
}
