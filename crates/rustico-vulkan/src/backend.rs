//! [`VulkanBackend`]: the `Backend` trait over a Vulkan device (M12).
//!
//! Ported to the GPU so far: buffers, `matmul` (every quantized type with a shader), `rms_norm`.
//! The embedding stays on the host (one row per token). The block ops (hyper-connections,
//! DeltaNet, sparse attention, MoE, Engram) run on the host reference through a download/upload
//! of their activations, until each gets its own shaders: correct, not fast. Weights of a type
//! without a shader also stay on the host.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use rustico_backend::blocks::{
    DeltaNetDims, DeltaNetViews, EngramParams, EngramViews, HcDims, HcMixViews, MoeDims, MoeViews,
    QsaDims, QsaViews,
};
use rustico_backend::{AttentionMark, Backend, DeviceReport, EngramMark, QTensor};
use rustico_cpu::CpuBackend;
use rustico_cpu::engram::EngramRows;
use rustico_cpu::reference::moe::MoeWeights;
use rustico_cpu::reference::{Matrix, WeightError};
use rustico_gguf::GgmlType;

use crate::tables::{WORDS, iq_tables};
use crate::{Buffer, Pipeline, VkDevice, VkError};

#[derive(Debug, thiserror::Error)]
pub enum VkBackendError {
    #[error(transparent)]
    Vk(#[from] VkError),
    #[error(transparent)]
    Host(#[from] WeightError),
    #[error("{0}")]
    Other(String),
}

type Result<T> = std::result::Result<T, VkBackendError>;

/// An f32 activation buffer on the device.
pub struct VkBuf {
    buf: Buffer,
    len: usize,
}

/// A norm scale: on the host (for fallbacks) and on the device.
pub struct VkVector {
    host: Vec<f32>,
    gpu: Buffer,
}

/// A weight matrix on the device in its GGUF layout, or on the host when no shader handles its
/// type.
pub enum VkMatrix<'m> {
    Gpu {
        buf: Buffer,
        shader: &'static str,
        tabbed: bool,
        rows: usize,
        cols: usize,
    },
    Host(Matrix<'m>),
}

/// Weights of a sparse-attention layer on the device.
pub struct VkAttention<'m> {
    q: VkMatrix<'m>,
    k: VkMatrix<'m>,
    v: VkMatrix<'m>,
    o: VkMatrix<'m>,
    idx_q: VkMatrix<'m>,
    idx_k: VkMatrix<'m>,
    q_norm: Buffer,
    k_norm: Buffer,
    idx_q_norm: Buffer,
    idx_k_norm: Buffer,
}

/// KV cache and indexer keys of one sparse-attention layer of one sequence, on the device
/// (rows appended; capacity grows by doubling).
pub struct VkAttnState {
    k: Buffer,
    v: Buffer,
    raw: Buffer,
    pooled: Buffer,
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
pub struct VkEngram<'m> {
    rows: Mutex<EngramRows<'m>>,
    key: VkMatrix<'m>,
    value: VkMatrix<'m>,
    norm_key: Buffer,
    norm_query: Buffer,
    norm_conv: Buffer,
    conv1d: Buffer,
}

/// Engram state of a sequence: the previous tokens (host) and the conv history (device).
pub struct VkEngramState {
    prev: Vec<Option<u32>>,
    conv: Buffer,
    conv_len: usize,
    capture: bool,
    snap: Option<EngramSnap>,
}

/// What it takes to go back into the last captured pass of the Engram.
struct EngramSnap {
    /// Tokens `x` has room for.
    cap: usize,
    /// The convolution's inputs in that pass.
    x: Buffer,
    /// Its history before the pass.
    before: Buffer,
    /// Previous tokens, after each token.
    prev: Vec<Vec<Option<u32>>>,
    width: usize,
}

/// One hyper-connection mixer on the device.
pub struct VkHcMix<'m> {
    norm: Buffer,
    down: VkMatrix<'m>,
    up: VkMatrix<'m>,
    down_rows: usize,
}

/// Weights of a DeltaNet layer on the device.
pub struct VkDeltaNet<'m> {
    qkvz: VkMatrix<'m>,
    beta_alpha: VkMatrix<'m>,
    out: VkMatrix<'m>,
    rule: Arc<DeltaRule>,
    norm: Buffer,
}

/// Recurrent state of a DeltaNet layer on the device (layout of `DeltaNetState`).
pub struct VkDeltaState {
    conv: Buffer,
    ssm: Buffer,
    conv_len: usize,
    ssm_len: usize,
    capture: bool,
    snap: Option<DeltaSnap>,
}

/// The recurrent part of a DeltaNet layer.
struct DeltaRule {
    conv1d: Buffer,
    dt_bias: Buffer,
    a: Buffer,
    dims: DeltaNetDims,
}

/// What it takes to go back into the last captured pass of a DeltaNet layer: the state before it
/// and the inputs of the recurrence, to run that alone again.
struct DeltaSnap {
    /// Tokens the logs have room for.
    cap: usize,
    /// Tokens of the pass.
    n: usize,
    qkvz: Buffer,
    ba: Buffer,
    conv: Buffer,
    ssm: Buffer,
    rule: Arc<DeltaRule>,
}

/// Stacked expert matrices on the device (`n` matrices of `rows × cols`, one tensor).
pub struct VkExperts {
    buf: Buffer,
    shader: &'static str,
    tabbed: bool,
    rows: usize,
    cols: usize,
}

struct VkShared<'m> {
    up: VkMatrix<'m>,
    gate: VkMatrix<'m>,
    down: VkMatrix<'m>,
    gate_inp: VkMatrix<'m>,
}

struct GpuMoe<'m> {
    router: VkMatrix<'m>,
    up: VkExperts,
    gate: VkExperts,
    down: VkExperts,
    shared: Option<VkShared<'m>>,
}

/// The MoE of a layer: on the device when every weight has a shader, always with the host weights
/// as the fallback.
pub struct VkMoe<'m> {
    gpu: Option<GpuMoe<'m>>,
    host: MoeWeights<'m>,
}

/// The expert-indexed variant of a matvec shader.
fn ids_variant(shader: &str) -> &'static str {
    match shader {
        "matvec_f32" => "matvec_f32_ids",
        "matvec_f16" => "matvec_f16_ids",
        "matvec_bf16" => "matvec_bf16_ids",
        "matvec_q8_0" => "matvec_q8_0_ids",
        "matvec_q4_k" => "matvec_q4_k_ids",
        "matvec_q5_k" => "matvec_q5_k_ids",
        "matvec_q6_k" => "matvec_q6_k_ids",
        "matvec_iq4_xs" => "matvec_iq4_xs_ids",
        "matvec_iq2_xxs" => "matvec_iq2_xxs_ids",
        "matvec_iq2_xs" => "matvec_iq2_xs_ids",
        "matvec_iq2_s" => "matvec_iq2_s_ids",
        "matvec_iq3_xxs" => "matvec_iq3_xxs_ids",
        "matvec_iq3_s" => "matvec_iq3_s_ids",
        "matvec_iq1_s" => "matvec_iq1_s_ids",
        "matvec_iq1_m" => "matvec_iq1_m_ids",
        other => unreachable!("no expert variant of {other}"),
    }
}

/// `(shader, needs the IQ lookup tables)` of a weight type.
fn shader_of(ty: GgmlType) -> Option<(&'static str, bool)> {
    use GgmlType as T;
    Some(match ty {
        T::F32 => ("matvec_f32", false),
        T::F16 => ("matvec_f16", false),
        T::BF16 => ("matvec_bf16", false),
        T::Q8_0 => ("matvec_q8_0", false),
        T::Q4_K => ("matvec_q4_k", false),
        T::Q5_K => ("matvec_q5_k", false),
        T::Q6_K => ("matvec_q6_k", false),
        T::IQ4_XS => ("matvec_iq4_xs", false),
        T::IQ2_XXS => ("matvec_iq2_xxs", true),
        T::IQ2_XS => ("matvec_iq2_xs", true),
        T::IQ2_S => ("matvec_iq2_s", true),
        T::IQ3_XXS => ("matvec_iq3_xxs", true),
        T::IQ3_S => ("matvec_iq3_s", true),
        T::IQ1_S => ("matvec_iq1_s", true),
        T::IQ1_M => ("matvec_iq1_m", true),
        _ => return None,
    })
}

/// Pipelines by (shader, buffers, push-constant size).
type PipeCache = HashMap<(&'static str, usize, u32), Arc<Pipeline>>;

pub struct VulkanBackend {
    dev: VkDevice,
    cpu: CpuBackend,
    tables: Buffer,
    pipes: Mutex<PipeCache>,
    /// Scratch buffers by slot, grown on demand (dispatches are synchronous: no hazards).
    scratch: Mutex<Vec<Option<Arc<Buffer>>>>,
    /// Host-visible staging for the small uploads of a batch: (buffer, flush count at the last
    /// use, bump cursor). The region is reused only after a flush has completed.
    stage: (Buffer, Mutex<(u64, usize)>),
    /// Weight bytes placed on the device and the most that may be: what does not fit stays on
    /// the host (dense matrices through the CPU backend, whole MoE layers on the CPU).
    weights: (AtomicU64, u64),
    /// Bytes of Engram table rows cached in RAM.
    engram_cache: usize,
}

/// Default of [`VulkanBackend::with_engram_cache`] (as on CUDA).
const ENGRAM_CACHE: usize = 256 << 20;

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Batches of at least this many tokens use the tiled GEMM instead of one matvec per token.
pub(crate) const GEMM_MIN_TOKENS: usize = 16;
/// ... and only when they fill at least this many workgroups.
pub(crate) const GEMM_MIN_TILES: usize = 64;

/// The GEMM shader of a matvec shader, for the types that have one.
pub(crate) fn gemm_of(shader: &str) -> Option<&'static str> {
    Some(match shader {
        "matvec_f32" => "gemm_f32",
        "matvec_f16" => "gemm_f16",
        "matvec_bf16" => "gemm_bf16",
        "matvec_q8_0" => "gemm_q8_0",
        "matvec_q4_k" => "gemm_q4_k",
        "matvec_q5_k" => "gemm_q5_k",
        "matvec_q6_k" => "gemm_q6_k",
        "matvec_iq4_xs" => "gemm_iq4_xs",
        "matvec_iq2_xxs" => "gemm_iq2_xxs",
        "matvec_iq2_xs" => "gemm_iq2_xs",
        "matvec_iq2_s" => "gemm_iq2_s",
        "matvec_iq3_xxs" => "gemm_iq3_xxs",
        "matvec_iq3_s" => "gemm_iq3_s",
        "matvec_iq1_s" => "gemm_iq1_s",
        "matvec_iq1_m" => "gemm_iq1_m",
        _ => return None,
    })
}

/// The per-expert GEMM of a matvec shader (tokens grouped by expert, see `moe_sort`).
fn gemm_ids_of(shader: &str) -> Option<&'static str> {
    Some(match shader {
        "matvec_f32" => "gemm_f32_ids",
        "matvec_f16" => "gemm_f16_ids",
        "matvec_bf16" => "gemm_bf16_ids",
        "matvec_q8_0" => "gemm_q8_0_ids",
        "matvec_q4_k" => "gemm_q4_k_ids",
        "matvec_q5_k" => "gemm_q5_k_ids",
        "matvec_q6_k" => "gemm_q6_k_ids",
        "matvec_iq4_xs" => "gemm_iq4_xs_ids",
        "matvec_iq2_xxs" => "gemm_iq2_xxs_ids",
        "matvec_iq2_xs" => "gemm_iq2_xs_ids",
        "matvec_iq2_s" => "gemm_iq2_s_ids",
        "matvec_iq3_xxs" => "gemm_iq3_xxs_ids",
        "matvec_iq3_s" => "gemm_iq3_s_ids",
        "matvec_iq1_s" => "gemm_iq1_s_ids",
        "matvec_iq1_m" => "gemm_iq1_m_ids",
        _ => return None,
    })
}

const STAGE_BYTES: usize = 8 << 20;

impl VulkanBackend {
    pub fn new(device_index: usize) -> Result<Self> {
        let dev = VkDevice::open(device_index)?;
        dev.set_batching(true)?;
        let tables = dev.alloc_device(4 * WORDS as u64)?;
        dev.write(&tables, 0, &iq_tables())?;
        let dev2 = dev.clone();
        // VRAM left for weights: the heap minus room for the KV cache, activations and scratch
        // (`RUSTICO_VK_BUDGET_MB` overrides; the planner of CUDA has no Vulkan equivalent yet).
        let budget = std::env::var("RUSTICO_VK_BUDGET_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map(|mb| mb << 20)
            .unwrap_or_else(|| dev.info().vram_bytes.saturating_sub(3 << 29));
        Ok(Self {
            dev,
            cpu: CpuBackend::new(),
            tables,
            pipes: Mutex::new(HashMap::new()),
            scratch: Mutex::new(Vec::new()),
            stage: (dev2.alloc_host(STAGE_BYTES as u64)?, Mutex::new((0, 0))),
            weights: (AtomicU64::new(0), budget),
            engram_cache: ENGRAM_CACHE,
        })
    }

    /// Bytes of RAM for cached Engram table rows (0: every row is read from the mapping).
    pub fn with_engram_cache(mut self, bytes: usize) -> Self {
        self.engram_cache = bytes;
        self
    }

    pub fn device(&self) -> &VkDevice {
        &self.dev
    }

    fn pipe(&self, name: &'static str, buffers: usize, push: u32) -> Result<Arc<Pipeline>> {
        let mut m = self.pipes.lock().expect("pipeline cache");
        if let Some(p) = m.get(&(name, buffers, push)) {
            return Ok(p.clone());
        }
        // The kernels assume subgroups of 32 lanes (rows of matvec, state rows of DeltaNet).
        let p = Arc::new(self.dev.pipeline(name, buffers, push, Some(32))?);
        m.insert((name, buffers, push), p.clone());
        Ok(p)
    }

    /// Scratch buffer `slot` of at least `bytes`.
    fn scratch(&self, slot: usize, bytes: usize) -> Result<Arc<Buffer>> {
        let mut v = self.scratch.lock().expect("scratch");
        if v.len() <= slot {
            v.resize(slot + 1, None);
        }
        let bytes = bytes.max(16) as u64;
        match &v[slot] {
            Some(b) if b.size() >= bytes => Ok(b.clone()),
            _ => {
                let b = Arc::new(self.dev.alloc_device(bytes)?);
                v[slot] = Some(b.clone());
                Ok(b)
            }
        }
    }

    /// Reserves `bytes` of the weight budget; false when they do not fit.
    fn reserve(&self, bytes: u64) -> bool {
        let mut used = self.weights.0.load(Ordering::Relaxed);
        loop {
            if used + bytes > self.weights.1 {
                return false;
            }
            match self.weights.0.compare_exchange_weak(
                used,
                used + bytes,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(u) => used = u,
            }
        }
    }

    fn experts(&self, t: &QTensor<'_>) -> Result<Option<VkExperts>> {
        Ok(match shader_of(t.ty) {
            Some((shader, tabbed)) if t.cols % 32 == 0 && t.data().len() < (1usize << 32) => {
                let buf = self.dev.alloc_device(t.data().len() as u64)?;
                self.dev.write(&buf, 0, t.data())?;
                Some(VkExperts {
                    buf,
                    shader,
                    tabbed,
                    rows: t.rows,
                    cols: t.cols,
                })
            }
            _ => None,
        })
    }

    /// `slots` rows of the experts `ids[slot]` times x[slot / xdiv] into y[slot].
    fn matvec_ids(
        &self,
        w: &VkExperts,
        x: &Buffer,
        y: &Buffer,
        ids: &Buffer,
        slots: usize,
        xdiv: usize,
    ) -> Result<()> {
        let name = ids_variant(w.shader);
        let mut push = (w.rows as u32).to_le_bytes().to_vec();
        push.extend_from_slice(&(w.cols as u32).to_le_bytes());
        push.extend_from_slice(&(xdiv as u32).to_le_bytes());
        let groups = [w.rows as u32, slots as u32, 1];
        if w.tabbed {
            self.pipe(name, 5, 12)?
                .dispatch(&[&w.buf, x, y, &self.tables, ids], &push, groups)?;
        } else {
            self.pipe(name, 4, 12)?
                .dispatch(&[&w.buf, x, y, ids], &push, groups)?;
        }
        Ok(())
    }

    /// `y = W x` for `n` tokens on raw buffers.
    fn matmul_raw(&self, w: &VkMatrix<'_>, x: &Buffer, y: &Buffer, n: usize) -> Result<()> {
        match w {
            VkMatrix::Gpu {
                buf,
                shader,
                tabbed,
                rows,
                cols,
            } => {
                let mut push = (*rows as u32).to_le_bytes().to_vec();
                push.extend_from_slice(&(*cols as u32).to_le_bytes());
                // few tiles would leave the device idle: the matvec spreads rows x tokens instead
                let tiles = rows.div_ceil(64) * n.div_ceil(64);
                if n >= GEMM_MIN_TOKENS && tiles >= GEMM_MIN_TILES {
                    if let Some(g) = gemm_of(shader) {
                        push.extend_from_slice(&(n as u32).to_le_bytes());
                        let groups = [(*rows as u32).div_ceil(64), (n as u32).div_ceil(64), 1];
                        self.pipe(g, 4, 12)?
                            .dispatch(&[buf, x, y, &self.tables], &push, groups)?;
                        return Ok(());
                    }
                }
                let groups = [*rows as u32, n as u32, 1];
                if *tabbed {
                    self.pipe(shader, 4, 8)?
                        .dispatch(&[buf, x, y, &self.tables], &push, groups)?;
                } else {
                    self.pipe(shader, 3, 8)?
                        .dispatch(&[buf, x, y], &push, groups)?;
                }
                Ok(())
            }
            VkMatrix::Host(m) => {
                let xh = self.read_f32(x, n * m.cols)?;
                let mut yh = vec![0.0; n * m.rows];
                self.cpu.matmul(m, &xh, &mut yh, n)?;
                self.write_f32(&yh, y)
            }
        }
    }

    /// Makes room for `rows` positions in the cache.
    fn grow(&self, st: &mut VkAttnState, rows: usize) -> Result<()> {
        if rows <= st.cap {
            return Ok(());
        }
        let cap = rows.max(st.cap * 2).div_ceil(st.kpool) * st.kpool;
        let nb = cap / st.kpool;
        let mk = |old: &Buffer,
                  rows_used: usize,
                  row_floats: usize,
                  new_rows: usize|
         -> Result<Buffer> {
            let b = self
                .dev
                .alloc_device(4 * (new_rows * row_floats).max(4) as u64)?;
            if rows_used > 0 {
                self.dev
                    .copy(old, 0, &b, 0, 4 * (rows_used * row_floats) as u64)?;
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
        r: &rustico_backend::blocks::Rope,
        x: &Buffer,
        pos: &Buffer,
        tokens: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let theta_scale = r.freq_base.powf(-2.0 / r.n_dims as f32);
        let mut push: Vec<u8> = [
            tokens as u32,
            heads as u32,
            head_dim as u32,
            r.n_dims as u32,
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        push.extend_from_slice(&theta_scale.to_le_bytes());
        for v in r.sections {
            push.extend_from_slice(&v.to_le_bytes());
        }
        push.extend_from_slice(&u32::from(r.interleaved).to_le_bytes());
        let total = (tokens * heads * (r.n_dims / 2)) as u32;
        self.pipe("rope", 2, 40)?
            .dispatch(&[x, pos], &push, [total.div_ceil(256), 1, 1])?;
        Ok(())
    }

    /// Rows `from..to` (`width` f32 each) of a device buffer.
    fn rows(&self, b: &Buffer, from: usize, to: usize, width: usize) -> Result<Vec<f32>> {
        if to <= from {
            return Ok(Vec::new());
        }
        let mut bytes = vec![0u8; 4 * (to - from) * width];
        self.dev.read(b, 4 * (from * width) as u64, &mut bytes)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    fn read_f32(&self, b: &Buffer, n: usize) -> Result<Vec<f32>> {
        let mut bytes = vec![0u8; 4 * n];
        self.dev.read(b, 0, &mut bytes)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Uploads `data` to `dst` at `off` inside the current batch (no flush) when it is small.
    /// Submits what is recorded and waits for the device.
    pub fn synchronize(&self) -> Result<()> {
        self.dev.flush()?;
        Ok(())
    }

    fn write_bytes(&self, dst: &Buffer, off: u64, data: &[u8]) -> Result<()> {
        if data.len() > STAGE_BYTES / 4 {
            self.dev.write(dst, off, data)?;
            return Ok(());
        }
        let mut st = self.stage.1.lock().expect("stage");
        let gen_now = self.dev.stats().0;
        if st.0 != gen_now {
            *st = (gen_now, 0);
        }
        if st.1 + data.len() > STAGE_BYTES {
            self.dev.flush()?;
            *st = (self.dev.stats().0, 0);
        }
        let at = st.1;
        // the staging buffer is host-visible: this write only copies bytes
        self.dev.write_mapped(&self.stage.0, at as u64, data)?;
        self.dev
            .copy(&self.stage.0, at as u64, dst, off, data.len() as u64)?;
        st.1 = (at + data.len()).div_ceil(16) * 16;
        Ok(())
    }

    fn write_f32(&self, v: &[f32], b: &Buffer) -> Result<()> {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.write_bytes(b, 0, &bytes)?;
        Ok(())
    }

    fn vec_buf(&self, v: &[f32]) -> Result<Buffer> {
        let b = self.dev.alloc_device(4 * v.len().max(1) as u64)?;
        self.write_f32(v, &b)?;
        Ok(b)
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_op(
        &self,
        mode: u32,
        d: &HcDims,
        n: usize,
        low_rank: usize,
        down_rows: usize,
        x: &Buffer,
        y: &Buffer,
        o: &Buffer,
        o2: &Buffer,
    ) -> Result<()> {
        let push: Vec<u8> = [
            mode,
            n as u32,
            d.n_embd as u32,
            d.count as u32,
            low_rank as u32,
            down_rows as u32,
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        let items = match mode {
            0 | 4 => n * d.width(),
            1 => n * d.count * 2 * d.n_embd,
            2 => n * down_rows,
            _ => n * d.n_embd,
        };
        self.pipe("hc", 4, 24)?.dispatch(
            &[x, y, o, o2],
            &push,
            [(items as u32).div_ceil(256), 1, 1],
        )?;
        Ok(())
    }

    /// The recurrence of a DeltaNet layer over `n` tokens (`input`: qkvz, beta/alpha), from the
    /// state (convolution, matrices) `from` to `to`, which may be the same buffers.
    fn delta_rule(
        &self,
        w: &DeltaRule,
        input: [&Buffer; 2],
        from: [&Buffer; 2],
        to: [&Buffer; 2],
        o: &Buffer,
        n: usize,
    ) -> Result<()> {
        let d = &w.dims;
        let (ch, nv, hd) = (d.conv_channels(), d.n_v_heads, d.head_dim);
        let conv = self.scratch(22, 4 * n * ch)?;
        let u = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        self.pipe("dn_conv", 5, 16)?.dispatch(
            &[input[0], &w.conv1d, from[0], &conv, to[0]],
            &u(&[
                n as u32,
                ch as u32,
                (ch + d.v_dim()) as u32,
                d.conv_kernel as u32,
            ]),
            [(ch as u32).div_ceil(64), 1, 1],
        )?;
        let mut push = u(&[(2 * d.n_k_heads) as u32, hd as u32, ch as u32]);
        push.extend_from_slice(&d.eps.to_le_bytes());
        self.pipe("dn_l2", 1, 16)?.dispatch(
            &[&conv],
            &push,
            [(2 * d.n_k_heads) as u32, n as u32, 1],
        )?;
        self.pipe("dn_delta", 7, 24)?.dispatch(
            &[&conv, input[1], &w.dt_bias, &w.a, from[1], o, to[1]],
            &u(&[
                n as u32,
                nv as u32,
                d.n_k_heads as u32,
                hd as u32,
                ch as u32,
                d.qk_dim() as u32,
            ]),
            [(nv * hd / 4) as u32, 1, 1],
        )?;
        Ok(())
    }

    fn swiglu(&self, g: &Buffer, u: &Buffer, o: &Buffer, n: usize) -> Result<()> {
        self.pipe("swiglu", 3, 4)?.dispatch(
            &[g, u, o],
            &(n as u32).to_le_bytes(),
            [(n as u32).div_ceil(256), 1, 1],
        )?;
        Ok(())
    }

    /// The first `n` f32 of `b` on the host.
    fn host(&self, b: &VkBuf, n: usize) -> Result<Vec<f32>> {
        let mut bytes = vec![0u8; 4 * n.min(b.len)];
        self.dev.read(&b.buf, 0, &mut bytes)?;
        let mut v: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        v.resize(n, 0.0);
        Ok(v)
    }

    /// Writes `v` to the start of `b`.
    fn put(&self, v: &[f32], b: &VkBuf) -> Result<()> {
        if v.len() > b.len {
            return Err(VkBackendError::Other(format!(
                "{} f32 into a buffer of {}",
                v.len(),
                b.len
            )));
        }
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.write_bytes(&b.buf, 0, &bytes)?;
        Ok(())
    }

    /// Runs a host op over `inputs` (downloaded) and `outs` (downloaded, written back after).
    fn on_host<F>(
        &self,
        ins: &[(&VkBuf, usize)],
        outs: &mut [(&mut VkBuf, usize)],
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

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        if std::env::var_os("RUSTICO_VK_STATS").is_some() {
            let (s, c, w) = self.dev.stats();
            eprintln!("vulkan: {s} submissions, {c} commands, {w:.2} s waiting");
        }
        for (name, n, t) in self.dev.profile().iter().take(14) {
            eprintln!(
                "  {name:<18} {n:>7} dispatches {t:>8.3} s {:>8.1} us each",
                t / *n as f64 * 1e6
            );
        }
    }
}

impl Backend for VulkanBackend {
    type Error = VkBackendError;
    type Buffer = VkBuf;
    type Vector<'m> = VkVector;
    type Matrix<'m> = VkMatrix<'m>;
    type Embedding<'m> = Matrix<'m>;
    type HcMix<'m> = VkHcMix<'m>;
    type DeltaNet<'m> = VkDeltaNet<'m>;
    type Attention<'m> = VkAttention<'m>;
    type Moe<'m> = VkMoe<'m>;
    type Engram<'m> = VkEngram<'m>;
    type FusedMoe<'m> = ();
    type DeltaNetState = VkDeltaState;
    type AttentionState = VkAttnState;
    type EngramState = VkEngramState;

    fn name(&self) -> &str {
        "vulkan"
    }

    fn report(&self) -> DeviceReport {
        let (subs, cmds, wait) = self.dev.stats();
        DeviceReport {
            gauges: vec![
                ("submissions".into(), subs as f64),
                ("commands".into(), cmds as f64),
                ("gpu_wait_s".into(), wait),
            ],
            heatmap: None,
        }
    }

    fn alloc(&self, len: usize) -> Result<VkBuf> {
        let buf = self.dev.alloc_device(4 * len.max(1) as u64)?;
        let b = VkBuf { buf, len };
        self.put(&vec![0.0; len], &b)?;
        Ok(b)
    }

    fn upload(&self, src: &[f32], dst: &mut VkBuf) -> Result<()> {
        self.put(src, dst)
    }

    fn download(&self, src: &VkBuf, dst: &mut [f32]) -> Result<()> {
        dst.copy_from_slice(&self.host(src, dst.len())?);
        Ok(())
    }

    fn copy_rows(
        &self,
        src: &VkBuf,
        src_row: usize,
        dst: &mut VkBuf,
        dst_row: usize,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        if (src_row + rows) * width > src.len || (dst_row + rows) * width > dst.len {
            return Err(VkBackendError::Other("copy_rows out of range".into()));
        }
        self.dev.copy(
            &src.buf,
            4 * (src_row * width) as u64,
            &dst.buf,
            4 * (dst_row * width) as u64,
            4 * (rows * width) as u64,
        )?;
        Ok(())
    }

    fn prepare_vector<'m>(&self, t: &QTensor<'m>) -> Result<VkVector> {
        let host = self.cpu.prepare_vector(t)?;
        let gpu = self.dev.alloc_device(4 * host.len().max(1) as u64)?;
        let bytes: Vec<u8> = host.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.dev.write(&gpu, 0, &bytes)?;
        Ok(VkVector { host, gpu })
    }

    fn prepare_matrix<'m>(&self, t: &QTensor<'m>) -> Result<VkMatrix<'m>> {
        match shader_of(t.ty) {
            Some((shader, tabbed))
                if t.n == 1 && t.cols % 32 == 0 && self.reserve(t.data().len() as u64) =>
            {
                let data = t.data();
                let buf = self.dev.alloc_device(data.len() as u64)?;
                self.dev.write(&buf, 0, data)?;
                Ok(VkMatrix::Gpu {
                    buf,
                    shader,
                    tabbed,
                    rows: t.rows,
                    cols: t.cols,
                })
            }
            _ => Ok(VkMatrix::Host(self.cpu.prepare_matrix(t)?)),
        }
    }

    fn prepare_embedding<'m>(&self, t: &QTensor<'m>) -> Result<Matrix<'m>> {
        Ok(self.cpu.prepare_embedding(t)?)
    }

    fn prepare_hc_mix<'m>(&self, d: &HcDims, v: &HcMixViews<'m>) -> Result<VkHcMix<'m>> {
        let h = self.cpu.prepare_hc_mix(d, v)?;
        Ok(VkHcMix {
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
    ) -> Result<VkDeltaNet<'m>> {
        let h = self.cpu.prepare_delta_net(d, v)?;
        Ok(VkDeltaNet {
            qkvz: self.prepare_matrix(&v.qkvz)?,
            beta_alpha: self.prepare_matrix(&v.beta_alpha)?,
            out: self.prepare_matrix(&v.out)?,
            rule: Arc::new(DeltaRule {
                conv1d: self.vec_buf(&h.conv1d)?,
                dt_bias: self.vec_buf(&h.dt_bias)?,
                a: self.vec_buf(&h.a)?,
                dims: *d,
            }),
            norm: self.vec_buf(&h.norm)?,
        })
    }

    fn prepare_attention<'m>(&self, d: &QsaDims, v: &QsaViews<'m>) -> Result<VkAttention<'m>> {
        let h = self.cpu.prepare_attention(d, v)?;
        Ok(VkAttention {
            q: self.prepare_matrix(&v.q)?,
            k: self.prepare_matrix(&v.k)?,
            v: self.prepare_matrix(&v.v)?,
            o: self.prepare_matrix(&v.o)?,
            idx_q: self.prepare_matrix(&v.idx_q)?,
            idx_k: self.prepare_matrix(&v.idx_k)?,
            q_norm: self.vec_buf(&h.q_norm)?,
            k_norm: self.vec_buf(&h.k_norm)?,
            idx_q_norm: self.vec_buf(&h.idx_q_norm)?,
            idx_k_norm: self.vec_buf(&h.idx_k_norm)?,
        })
    }

    fn prepare_moe<'m>(&self, d: &MoeDims, v: &MoeViews<'m>) -> Result<VkMoe<'m>> {
        let host = self.cpu.prepare_moe(d, v)?;
        if std::env::var_os("RUSTICO_VK_STATS").is_some() {
            eprintln!(
                "moe: {d:?} up {}x{}x{} {:?} down {}x{}x{} {:?}",
                v.up.cols,
                v.up.rows,
                v.up.n,
                v.up.ty,
                v.down.cols,
                v.down.rows,
                v.down.n,
                v.down.ty
            );
        }
        let fits =
            self.reserve((v.up.data().len() + v.gate.data().len() + v.down.data().len()) as u64);
        let gpu = match if fits {
            (
                self.experts(&v.up)?,
                self.experts(&v.gate)?,
                self.experts(&v.down)?,
            )
        } else {
            (None, None, None)
        } {
            (Some(up), Some(gate), Some(down)) => {
                let router = self.prepare_matrix(&v.router)?;
                let shared = match &v.shared {
                    Some(s) => Some(VkShared {
                        up: self.prepare_matrix(&s.up)?,
                        gate: self.prepare_matrix(&s.gate)?,
                        down: self.prepare_matrix(&s.down)?,
                        gate_inp: self.prepare_matrix(&s.gate_inp)?,
                    }),
                    None => None,
                };
                let on_gpu = |m: &VkMatrix<'_>| matches!(m, VkMatrix::Gpu { .. });
                let ok = on_gpu(&router)
                    && d.n_expert <= 1024
                    && shared.as_ref().is_none_or(|s| {
                        on_gpu(&s.up) && on_gpu(&s.gate) && on_gpu(&s.down) && on_gpu(&s.gate_inp)
                    });
                ok.then_some(GpuMoe {
                    router,
                    up,
                    gate,
                    down,
                    shared,
                })
            }
            _ => None,
        };
        Ok(VkMoe { gpu, host })
    }

    fn prepare_engram<'m>(&self, p: &EngramParams, v: &EngramViews<'m>) -> Result<VkEngram<'m>> {
        let host = self.cpu.prepare_engram(p, v)?;
        let t = &v.table;
        Ok(VkEngram {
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

    fn new_delta_net_state(&self, d: &DeltaNetDims) -> Result<VkDeltaState> {
        let conv_len = d.conv_channels() * (d.conv_kernel - 1);
        let ssm_len = d.n_v_heads * d.head_dim * d.head_dim;
        let st = VkDeltaState {
            conv: self.vec_buf(&vec![0.0; conv_len])?,
            ssm: self.vec_buf(&vec![0.0; ssm_len])?,
            conv_len,
            ssm_len,
            capture: false,
            snap: None,
        };
        Ok(st)
    }

    fn new_attention_state(&self, d: &QsaDims) -> Result<VkAttnState> {
        let mut st = VkAttnState {
            k: self.dev.alloc_device(16)?,
            v: self.dev.alloc_device(16)?,
            raw: self.dev.alloc_device(16)?,
            pooled: self.dev.alloc_device(16)?,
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

    fn new_engram_state(&self, p: &EngramParams) -> Result<VkEngramState> {
        let conv_len = p.width() * p.history();
        Ok(VkEngramState {
            prev: vec![None; p.ngram_size - 1],
            conv: self.vec_buf(&vec![0.0; conv_len])?,
            conv_len,
            capture: false,
            snap: None,
        })
    }

    fn set_rope_positions(&self, st: &mut VkAttnState, pos: Option<Vec<i32>>) -> Result<()> {
        st.pos = pos;
        Ok(())
    }

    fn embed(&self, w: &Matrix<'_>, tokens: &[u32], out: &mut VkBuf) -> Result<()> {
        let mut rows = vec![0.0; tokens.len() * w.cols];
        self.cpu.embed(w, tokens, &mut rows)?;
        self.put(&rows, out)
    }

    fn matmul(&self, w: &VkMatrix<'_>, x: &VkBuf, y: &mut VkBuf, n: usize) -> Result<()> {
        match w {
            VkMatrix::Gpu {
                buf,
                shader,
                tabbed,
                rows,
                cols,
            } => {
                if x.len < n * cols || y.len < n * rows {
                    return Err(VkBackendError::Other(format!(
                        "matmul {n} × {cols} → {rows}: buffers of {} and {}",
                        x.len, y.len
                    )));
                }
                let mut push = (*rows as u32).to_le_bytes().to_vec();
                push.extend_from_slice(&(*cols as u32).to_le_bytes());
                let groups = [*rows as u32, n as u32, 1];
                if *tabbed {
                    self.pipe(shader, 4, 8)?.dispatch(
                        &[buf, &x.buf, &y.buf, &self.tables],
                        &push,
                        groups,
                    )?;
                } else {
                    self.pipe(shader, 3, 8)?
                        .dispatch(&[buf, &x.buf, &y.buf], &push, groups)?;
                }
                Ok(())
            }
            VkMatrix::Host(m) => {
                let xh = self.host(x, n * m.cols)?;
                let mut yh = vec![0.0; n * m.rows];
                self.cpu.matmul(m, &xh, &mut yh, n)?;
                self.put(&yh, y)
            }
        }
    }

    fn top_k_rows(
        &self,
        x: &VkBuf,
        rows: usize,
        cols: usize,
        k: usize,
        out: &mut [Vec<(u32, f32)>],
    ) -> Result<()> {
        if rows * cols > x.len {
            return Err(VkBackendError::Other("top_k_rows out of range".into()));
        }
        if k != 1 || rows == 0 || cols == 0 || cols >= 1 << 24 {
            let v = self.read_f32(&x.buf, rows * cols)?;
            for (o, row) in out.iter_mut().zip(v.chunks(cols.max(1))) {
                *o = rustico_backend::host::top_k(row, k);
            }
            return Ok(());
        }
        let best = self.scratch(100, 8 * rows)?;
        self.pipe("argmax", 2, 4)?.dispatch(
            &[&x.buf, &best],
            &(cols as u32).to_le_bytes(),
            [rows as u32, 1, 1],
        )?;
        let mut raw = vec![0u8; 8 * rows];
        self.dev.read(&best, 0, &mut raw)?;
        for (o, b) in out.iter_mut().zip(raw.chunks_exact(8)) {
            let id = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            *o = vec![(id, f32::from_le_bytes([b[4], b[5], b[6], b[7]]))];
        }
        Ok(())
    }

    fn rms_norm(
        &self,
        w: &VkVector,
        eps: f32,
        x: &VkBuf,
        y: &mut VkBuf,
        rows: usize,
    ) -> Result<()> {
        let k = w.host.len();
        if x.len < rows * k || y.len < rows * k {
            return Err(VkBackendError::Other("rms_norm buffers too small".into()));
        }
        let mut push = 1u32.to_le_bytes().to_vec();
        push.extend_from_slice(&(k as u32).to_le_bytes());
        push.extend_from_slice(&eps.to_le_bytes());
        self.pipe("rms_norm", 3, 12)?.dispatch(
            &[&x.buf, &w.gpu, &y.buf],
            &push,
            [rows as u32, 1, 1],
        )?;
        Ok(())
    }

    fn hc_init(&self, d: &HcDims, x: &VkBuf, res: &mut VkBuf, n: usize) -> Result<()> {
        self.hc_op(0, d, n, d.low_rank, 0, &x.buf, &x.buf, &res.buf, &res.buf)
    }

    fn hc_concat(&self, d: &HcDims, e: &VkBuf, h: &VkBuf, out: &mut VkBuf, n: usize) -> Result<()> {
        self.hc_op(1, d, n, d.low_rank, 0, &e.buf, &h.buf, &out.buf, &out.buf)
    }

    fn hc_mix(
        &self,
        d: &HcDims,
        w: &VkHcMix<'_>,
        res: &VkBuf,
        y: &mut VkBuf,
        inject: Option<&mut VkBuf>,
        n: usize,
    ) -> Result<()> {
        let b = |slot: usize, floats: usize| self.scratch(40 + slot, 4 * floats);
        let (xn, lo, lo2, inj, gate) = (
            b(0, n * d.width())?,
            b(1, n * w.down_rows)?,
            b(2, n * d.low_rank)?,
            b(3, n * d.count)?,
            b(4, n * d.width())?,
        );
        // rows of `ne` per stream; the weight is `count` rows: row % count = stream
        let mut p = (d.count as u32).to_le_bytes().to_vec();
        p.extend_from_slice(&(d.n_embd as u32).to_le_bytes());
        p.extend_from_slice(&d.eps.to_le_bytes());
        self.pipe("rms_norm", 3, 12)?.dispatch(
            &[&res.buf, &w.norm, &xn],
            &p,
            [(n * d.count) as u32, 1, 1],
        )?;
        self.matmul_raw(&w.down, &xn, &lo, n)?;
        self.hc_op(2, d, n, d.low_rank, w.down_rows, &lo, &lo, &lo2, &inj)?;
        self.matmul_raw(&w.up, &lo2, &gate, n)?;
        self.hc_op(3, d, n, d.low_rank, 0, &xn, &gate, &y.buf, &y.buf)?;
        if let Some(inject) = inject {
            if w.down_rows == d.low_rank + d.count {
                self.dev
                    .copy(&inj, 0, &inject.buf, 0, 4 * (n * d.count) as u64)?;
            }
        }
        Ok(())
    }

    fn hc_combine(
        &self,
        d: &HcDims,
        res: &mut VkBuf,
        out: &VkBuf,
        inject: &VkBuf,
        n: usize,
    ) -> Result<()> {
        self.hc_op(
            4,
            d,
            n,
            d.low_rank,
            0,
            &out.buf,
            &inject.buf,
            &res.buf,
            &res.buf,
        )
    }

    fn delta_net(
        &self,
        d: &DeltaNetDims,
        w: &VkDeltaNet<'_>,
        x: &VkBuf,
        state: &mut VkDeltaState,
        y: &mut VkBuf,
        n: usize,
    ) -> Result<()> {
        let (ch, vd, nv, hd) = (d.conv_channels(), d.v_dim(), d.n_v_heads, d.head_dim);
        let stride = ch + vd;
        if hd % 32 != 0 || hd > 256 || d.conv_kernel > 8 {
            return Err(VkBackendError::Other(format!(
                "DeltaNet head_dim {hd} / kernel {} unsupported",
                d.conv_kernel
            )));
        }
        let b = |slot: usize, floats: usize| self.scratch(20 + slot, 4 * floats);
        let (qkvz, ba, o, normed) = (
            b(0, n * stride)?,
            b(1, n * 2 * nv)?,
            b(3, n * vd)?,
            b(4, n * vd)?,
        );
        let u = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        if state.capture {
            // The pass reads the state before it and writes the other pair of buffers.
            if state.snap.as_ref().is_none_or(|s| s.cap < n) {
                let floats = |k: usize| self.dev.alloc_device(4 * k as u64);
                state.snap = Some(DeltaSnap {
                    cap: n,
                    n: 0,
                    qkvz: floats(n * stride)?,
                    ba: floats(n * 2 * nv)?,
                    conv: floats(state.conv_len)?,
                    ssm: floats(state.ssm_len)?,
                    rule: w.rule.clone(),
                });
            }
            let sn = state.snap.as_mut().expect("made above");
            std::mem::swap(&mut sn.conv, &mut state.conv);
            std::mem::swap(&mut sn.ssm, &mut state.ssm);
            sn.n = n;
            sn.rule = w.rule.clone();
        }
        let (qkvz, ba, conv0, ssm0) = match &state.snap {
            Some(sn) if state.capture => (&sn.qkvz, &sn.ba, &sn.conv, &sn.ssm),
            _ => (&*qkvz, &*ba, &state.conv, &state.ssm),
        };
        self.matmul_raw(&w.qkvz, &x.buf, qkvz, n)?;
        self.matmul_raw(&w.beta_alpha, &x.buf, ba, n)?;
        let from = [conv0, ssm0];
        self.delta_rule(&w.rule, [qkvz, ba], from, [&state.conv, &state.ssm], &o, n)?;
        let mut push = 1u32.to_le_bytes().to_vec();
        push.extend_from_slice(&(hd as u32).to_le_bytes());
        push.extend_from_slice(&d.eps.to_le_bytes());
        self.pipe("rms_norm", 3, 12)?.dispatch(
            &[&o, &w.norm, &normed],
            &push,
            [(n * nv) as u32, 1, 1],
        )?;
        self.pipe("dn_gate", 2, 16)?.dispatch(
            &[&normed, qkvz],
            &u(&[n as u32, vd as u32, stride as u32, ch as u32]),
            [((n * vd) as u32).div_ceil(256), 1, 1],
        )?;
        self.matmul_raw(&w.out, &normed, &y.buf, n)
    }

    fn sparse_attention(
        &self,
        d: &QsaDims,
        w: &VkAttention<'_>,
        x: &VkBuf,
        st: &mut VkAttnState,
        y: &mut VkBuf,
        n: usize,
    ) -> Result<()> {
        let (hd, ihd, kvd, qd) = (d.head_dim, d.idx_head_dim, d.kv_dim(), d.q_dim());
        let pos0 = st.len;
        if d.top_k + d.kpool > 4096 || hd > 256 || ihd > 256 || d.kpool > 256 {
            return Err(VkBackendError::Other(
                "sparse attention dims unsupported".into(),
            ));
        }
        self.grow(st, pos0 + n)?;
        let b = |slot: usize, floats: usize| self.scratch(60 + slot, 4 * floats);
        let u = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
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
                return Err(VkBackendError::Other(format!(
                    "{} rope positions for {n} tokens",
                    p.len()
                )));
            }
            None => (0..n)
                .flat_map(|t| {
                    let p = (pos0 + t) as i32;
                    [p, p, p, 0]
                })
                .collect(),
        };
        self.write_bytes(
            &pos_buf,
            0,
            &pos.iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )?;
        // projections
        self.matmul_raw(&w.q, &x.buf, &qg, n)?;
        let mut push = (d.n_head as u32).to_le_bytes().to_vec();
        push.extend_from_slice(&(hd as u32).to_le_bytes());
        push.extend_from_slice(&d.eps.to_le_bytes());
        self.pipe("qsa_split", 4, 12)?.dispatch(
            &[&qg, &w.q_norm, &q, &gate],
            &push,
            [d.n_head as u32, n as u32, 1],
        )?;
        self.rope(&d.rope, &q, &pos_buf, n, d.n_head, hd)?;
        self.matmul_raw(&w.k, &x.buf, &kr, n)?;
        let norm_push = |ncols: usize| {
            let mut p = 1u32.to_le_bytes().to_vec();
            p.extend_from_slice(&(ncols as u32).to_le_bytes());
            p.extend_from_slice(&d.eps.to_le_bytes());
            p
        };
        self.pipe("rms_norm", 3, 12)?.dispatch(
            &[&kr, &w.k_norm, &kr],
            &norm_push(hd),
            [(n * d.n_head_kv) as u32, 1, 1],
        )?;
        self.rope(&d.rope, &kr, &pos_buf, n, d.n_head_kv, hd)?;
        self.matmul_raw(&w.v, &x.buf, &vr, n)?;
        self.matmul_raw(&w.idx_k, &x.buf, &iraw, n)?;
        let row = |r: usize, f: usize| 4 * (r * f) as u64;
        self.dev.copy(&kr, 0, &st.k, row(pos0, kvd), row(n, kvd))?;
        self.dev.copy(&vr, 0, &st.v, row(pos0, kvd), row(n, kvd))?;
        self.dev
            .copy(&iraw, 0, &st.raw, row(pos0, ihd), row(n, ihd))?;
        st.len += n;
        // pooled keys of the blocks completed by these tokens
        let (nb_old, nb_new) = (pos0 / d.kpool, st.len / d.kpool);
        if nb_new > nb_old {
            let m = nb_new - nb_old;
            let pooled = b(9, m * ihd)?;
            let mut push = u(&[nb_old as u32, d.kpool as u32, ihd as u32]);
            push.extend_from_slice(&d.eps.to_le_bytes());
            self.pipe("qsa_pool", 3, 16)?.dispatch(
                &[&st.raw, &w.idx_k_norm, &pooled],
                &push,
                [m as u32, 1, 1],
            )?;
            let bpos = b(10, 4 * m)?;
            let p: Vec<u8> = (nb_old..nb_new)
                .flat_map(|bk| [(bk * d.kpool) as i32; 4])
                .flat_map(|v| v.to_le_bytes())
                .collect();
            self.write_bytes(&bpos, 0, &p)?;
            self.rope(&d.rope, &pooled, &bpos, m, 1, ihd)?;
            self.dev
                .copy(&pooled, 0, &st.pooled, row(nb_old, ihd), row(m, ihd))?;
        }
        // indexer query and block scores
        self.matmul_raw(&w.idx_q, &x.buf, &iq, n)?;
        self.pipe("rms_norm", 3, 12)?.dispatch(
            &[&iq, &w.idx_q_norm, &iq],
            &norm_push(ihd),
            [(n * d.idx_n_head) as u32, 1, 1],
        )?;
        self.rope(&d.rope, &iq, &pos_buf, n, d.idx_n_head, ihd)?;
        let nbmax = (pos0 + n) / d.kpool;
        let stride = d.top_k + d.kpool;
        let (cells, count) = (b(11, n * stride)?, b(12, n)?);
        if nbmax > 0 {
            let scores = b(13, n * nbmax)?;
            self.pipe("qsa_scores", 3, 20)?.dispatch(
                &[&iq, &st.pooled, &scores],
                &u(&[
                    pos0 as u32,
                    d.idx_n_head as u32,
                    ihd as u32,
                    d.kpool as u32,
                    nbmax as u32,
                ]),
                [nbmax as u32, n as u32, 1],
            )?;
            self.pipe("qsa_select", 3, 20)?.dispatch(
                &[&scores, &cells, &count],
                &u(&[
                    pos0 as u32,
                    d.kpool as u32,
                    d.top_k as u32,
                    nbmax as u32,
                    stride as u32,
                ]),
                [n as u32, 1, 1],
            )?;
        } else {
            // no complete block yet: every token attends its own incomplete block (the tail)
            let scores = b(13, n)?;
            self.pipe("qsa_select", 3, 20)?.dispatch(
                &[&scores, &cells, &count],
                &u(&[
                    pos0 as u32,
                    d.kpool as u32,
                    d.top_k as u32,
                    1,
                    stride as u32,
                ]),
                [n as u32, 1, 1],
            )?;
        }
        self.pipe("qsa_attend", 7, 16)?.dispatch(
            &[&q, &st.k, &st.v, &cells, &count, &gate, &o],
            &u(&[
                d.n_head as u32,
                d.n_head_kv as u32,
                hd as u32,
                stride as u32,
            ]),
            [d.n_head as u32, n as u32, 1],
        )?;
        self.matmul_raw(&w.o, &o, &y.buf, n)
    }

    fn moe_ffn(
        &self,
        d: &MoeDims,
        w: &VkMoe<'_>,
        x: &VkBuf,
        y: &mut VkBuf,
        n: usize,
    ) -> Result<()> {
        let Some(g) = &w.gpu else {
            let ne = w.host.router.cols;
            return self.on_host(&[(x, n * ne)], &mut [(y, n * ne)], |i, o| {
                self.cpu.moe_ffn(d, &w.host, &i[0], &mut o[0], n)
            });
        };
        let (VkMatrix::Gpu { cols: ne, .. }, nu) = (&g.router, d.n_used) else {
            unreachable!("checked in prepare_moe")
        };
        let (ne, ne_x) = (*ne, d.n_expert);
        let (ffn, slots) = (g.up.rows, n * nu);
        let b = |slot: usize, floats: usize| self.scratch(slot, 4 * floats);
        let (logits, ids, wts) = (b(0, n * ne_x)?, b(1, slots)?, b(2, slots)?);
        let (gt, up, h, out) = (
            b(3, slots * ffn)?,
            b(4, slots * ffn)?,
            b(5, slots * ffn)?,
            b(6, slots * ne)?,
        );
        self.matmul_raw(&g.router, &x.buf, &logits, n)?;
        let mut push = (ne_x as u32).to_le_bytes().to_vec();
        push.extend_from_slice(&(nu as u32).to_le_bytes());
        self.pipe("moe_route", 3, 8)?
            .dispatch(&[&logits, &ids, &wts], &push, [n as u32, 1, 1])?;
        // a batch: group the slots by expert and run one tiled GEMM per expert
        let sorted = if n >= GEMM_MIN_TOKENS
            && ne_x <= 1024
            && [&g.gate, &g.up, &g.down]
                .iter()
                .all(|e| gemm_ids_of(e.shader).is_some() && e.cols % 32 == 0)
        {
            let (perm, offs) = (b(12, slots)?, b(13, ne_x + 1)?);
            let mut p = (slots as u32).to_le_bytes().to_vec();
            p.extend_from_slice(&(ne_x as u32).to_le_bytes());
            self.pipe("moe_sort", 3, 8)?
                .dispatch(&[&ids, &perm, &offs], &p, [1, 1, 1])?;
            Some((perm, offs))
        } else {
            None
        };
        let run = |e: &VkExperts, xb: &Buffer, yb: &Buffer, xdiv: usize| -> Result<()> {
            let Some((perm, offs)) = &sorted else {
                return self.matvec_ids(e, xb, yb, &ids, slots, xdiv);
            };
            let name = gemm_ids_of(e.shader).expect("checked above");
            let mut push = (e.rows as u32).to_le_bytes().to_vec();
            for v in [e.cols as u32, n as u32, xdiv as u32] {
                push.extend_from_slice(&v.to_le_bytes());
            }
            let groups = [
                (e.rows as u32).div_ceil(64),
                (n as u32).div_ceil(64),
                ne_x as u32,
            ];
            self.pipe(name, 6, 16)?.dispatch(
                &[&e.buf, xb, yb, &self.tables, perm, offs],
                &push,
                groups,
            )?;
            Ok(())
        };
        run(&g.gate, &x.buf, &gt, nu)?;
        run(&g.up, &x.buf, &up, nu)?;
        self.swiglu(&gt, &up, &h, slots * ffn)?;
        run(&g.down, &h, &out, 1)?;
        let (sh, gl) = (b(7, n * ne)?, b(8, n)?);
        if let Some(s) = &g.shared {
            let sffn = match &s.up {
                VkMatrix::Gpu { rows, .. } => *rows,
                VkMatrix::Host(m) => m.rows,
            };
            let (sg, su, shh) = (b(9, n * sffn)?, b(10, n * sffn)?, b(11, n * sffn)?);
            self.matmul_raw(&s.gate, &x.buf, &sg, n)?;
            self.matmul_raw(&s.up, &x.buf, &su, n)?;
            self.swiglu(&sg, &su, &shh, n * sffn)?;
            self.matmul_raw(&s.down, &shh, &sh, n)?;
            self.matmul_raw(&s.gate_inp, &x.buf, &gl, n)?;
        }
        let mut push = (ne as u32).to_le_bytes().to_vec();
        for v in [nu as u32, u32::from(g.shared.is_some()), n as u32] {
            push.extend_from_slice(&v.to_le_bytes());
        }
        let total = (n * ne) as u32;
        self.pipe("moe_combine", 5, 16)?.dispatch(
            &[&out, &wts, &sh, &gl, &y.buf],
            &push,
            [total.div_ceil(256), 1, 1],
        )?;
        Ok(())
    }

    fn engram_prefetch(
        &self,
        p: &EngramParams,
        w: &VkEngram<'_>,
        tokens: &[u32],
        st: &VkEngramState,
    ) -> Result<()> {
        lock(&w.rows).prefetch(&rustico_backend::host::hash_rows_ahead(p, tokens, &st.prev));
        Ok(())
    }

    fn engram_hot_rows(&self, w: &VkEngram<'_>, n: usize) -> Vec<(u32, u32)> {
        lock(&w.rows).hot_rows(n)
    }

    fn engram_warm(&self, w: &VkEngram<'_>, prior: &[(u32, u32)]) -> usize {
        lock(&w.rows).warm(prior)
    }

    fn engram(
        &self,
        p: &EngramParams,
        w: &VkEngram<'_>,
        tokens: &[u32],
        st: &mut VkEngramState,
        res: &mut VkBuf,
    ) -> Result<()> {
        let n = tokens.len();
        let (ne, width, hist) = (p.n_embd, p.width(), p.history());
        if hist > 32 || p.conv_kernel > 8 {
            return Err(VkBackendError::Other("Engram conv dims unsupported".into()));
        }
        // hashing and the table rows on the host
        let emb_w = p.n_heads() * p.head_dim;
        let mut emb = vec![0.0; n * emb_w];
        let mut table = lock(&w.rows);
        let mut prevs = Vec::new();
        for (&tok, out) in tokens.iter().zip(emb.chunks_mut(emb_w)) {
            let rows = rustico_backend::host::hash_rows(p, tok, &st.prev);
            st.prev.rotate_right(1);
            if let Some(first) = st.prev.first_mut() {
                *first = Some(tok);
            }
            if st.capture {
                prevs.push(st.prev.clone());
            }
            for (&r, e) in rows.iter().zip(out.chunks_mut(p.head_dim)) {
                table.read(r, e).map_err(VkBackendError::Other)?;
            }
        }
        drop(table);
        let b = |slot: usize, floats: usize| self.scratch(80 + slot, 4 * floats);
        let (embb, key, value, gate, gated, normed) = (
            b(0, n * emb_w)?,
            b(1, n * width)?,
            b(2, n * ne)?,
            b(3, n * p.count)?,
            b(4, n * width)?,
            b(5, n * width)?,
        );
        self.write_f32(&emb, &embb)?;
        self.matmul_raw(&w.key, &embb, &key, n)?;
        self.matmul_raw(&w.value, &embb, &value, n)?;
        let u = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let mut push = u(&[ne as u32, p.count as u32]);
        push.extend_from_slice(&p.eps.to_le_bytes());
        self.pipe("eg_gate", 5, 12)?.dispatch(
            &[&key, &res.buf, &w.norm_key, &w.norm_query, &gate],
            &push,
            [p.count as u32, n as u32, 1],
        )?;
        let groups = ((n * width) as u32).div_ceil(256);
        self.pipe("eg_mul", 3, 12)?.dispatch(
            &[&value, &gate, &gated],
            &u(&[n as u32, ne as u32, p.count as u32]),
            [groups, 1, 1],
        )?;
        let mut push = (p.count as u32).to_le_bytes().to_vec();
        push.extend_from_slice(&(ne as u32).to_le_bytes());
        push.extend_from_slice(&p.eps.to_le_bytes());
        self.pipe("rms_norm", 3, 12)?.dispatch(
            &[&gated, &w.norm_conv, &normed],
            &push,
            [(n * p.count) as u32, 1, 1],
        )?;
        if st.capture {
            let floats = |k: usize| self.dev.alloc_device(4 * k.max(4) as u64);
            if st.snap.as_ref().is_none_or(|s| s.cap < n) {
                st.snap = Some(EngramSnap {
                    cap: n,
                    x: floats(n * width)?,
                    before: floats(st.conv_len)?,
                    prev: Vec::new(),
                    width,
                });
            }
            let sn = st.snap.as_mut().expect("made above");
            sn.prev = prevs;
            if st.conv_len > 0 {
                self.dev
                    .copy(&normed, 0, &sn.x, 0, 4 * (n * width) as u64)?;
                self.dev
                    .copy(&st.conv, 0, &sn.before, 0, 4 * st.conv_len as u64)?;
            }
        }
        self.pipe("eg_conv", 5, 20)?.dispatch(
            &[&normed, &gated, &w.conv1d, &st.conv, &res.buf],
            &u(&[
                n as u32,
                width as u32,
                p.conv_kernel as u32,
                hist as u32,
                p.ngram_size as u32,
            ]),
            [(width as u32).div_ceil(64), 1, 1],
        )?;
        Ok(())
    }

    fn snapshots_supported(&self) -> bool {
        true
    }

    fn delta_net_capture(&self, s: &mut VkDeltaState, on: bool) -> Result<()> {
        s.capture = on;
        Ok(())
    }

    fn delta_net_restore(&self, s: &mut VkDeltaState, j: usize) -> Result<bool> {
        let Some(sn) = s.snap.as_mut().filter(|sn| j < sn.n) else {
            return Ok(false);
        };
        if j + 1 < sn.n {
            let d = &sn.rule.dims;
            let o = self.scratch(23, 4 * (j + 1) * d.v_dim())?;
            let (input, from) = ([&sn.qkvz, &sn.ba], [&sn.conv, &sn.ssm]);
            self.delta_rule(&sn.rule, input, from, [&s.conv, &s.ssm], &o, j + 1)?;
        }
        sn.n = 0;
        Ok(true)
    }

    fn engram_capture(&self, s: &mut VkEngramState, on: bool) -> Result<()> {
        s.capture = on;
        Ok(())
    }

    fn engram_restore(&self, s: &mut VkEngramState, j: usize) -> Result<bool> {
        let Some(sn) = s.snap.as_mut().filter(|sn| j < sn.prev.len()) else {
            return Ok(false);
        };
        if s.conv_len > 0 && j + 1 < sn.prev.len() {
            let push = [j + 1, sn.width, s.conv_len / sn.width];
            let push: Vec<u8> = push
                .iter()
                .flat_map(|&v| (v as u32).to_le_bytes())
                .collect();
            self.pipe("hist_at", 3, 12)?.dispatch(
                &[&sn.x, &sn.before, &s.conv],
                &push,
                [(sn.width as u32).div_ceil(256), 1, 1],
            )?;
        }
        s.prev = sn.prev.swap_remove(j);
        sn.prev.clear();
        Ok(true)
    }

    /// The raw indexer keys of every position stay on the device: only the length changes.
    fn truncate_attention(&self, _d: &QsaDims, s: &mut VkAttnState, len: usize) -> Result<bool> {
        if len > s.len {
            return Ok(false);
        }
        s.len = len;
        Ok(true)
    }

    fn save_delta_net(&self, s: &VkDeltaState) -> Result<Vec<f32>> {
        let mut v = self.read_f32(&s.conv, s.conv_len)?;
        v.extend(self.read_f32(&s.ssm, s.ssm_len)?);
        Ok(v)
    }

    fn load_delta_net(&self, s: &mut VkDeltaState, data: &[f32]) -> Result<()> {
        if data.len() != s.conv_len + s.ssm_len {
            return Err(VkBackendError::Other(format!(
                "{} f32 for a DeltaNet state of {}",
                data.len(),
                s.conv_len + s.ssm_len
            )));
        }
        self.write_f32(&data[..s.conv_len], &s.conv)?;
        self.write_f32(&data[s.conv_len..], &s.ssm)
    }

    fn copy_delta_net(&self, dst: &mut VkDeltaState, src: &VkDeltaState) -> Result<()> {
        if dst.conv_len != src.conv_len || dst.ssm_len != src.ssm_len {
            return Err(VkBackendError::Other("states of other dims".into()));
        }
        self.dev
            .copy(&src.conv, 0, &dst.conv, 0, 4 * src.conv_len as u64)?;
        self.dev
            .copy(&src.ssm, 0, &dst.ssm, 0, 4 * src.ssm_len as u64)?;
        Ok(())
    }

    fn mark_attention(&self, d: &QsaDims, s: &VkAttnState) -> Result<AttentionMark> {
        let ihd = d.idx_head_dim;
        let start = s.len - s.len % d.kpool;
        Ok(AttentionMark {
            len: s.len,
            raw: self.rows(&s.raw, start, s.len, ihd)?,
        })
    }

    fn rewind_attention(&self, d: &QsaDims, s: &mut VkAttnState, m: &AttentionMark) -> Result<()> {
        let ihd = d.idx_head_dim;
        let start = m.len - m.len % d.kpool;
        if m.len > s.len || m.raw.len() != (m.len - start) * ihd {
            return Err(VkBackendError::Other(format!(
                "rewind to {} ({} raw f32) in a cache of {}",
                m.len,
                m.raw.len(),
                s.len
            )));
        }
        if !m.raw.is_empty() {
            let bytes: Vec<u8> = m.raw.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.dev.write(&s.raw, 4 * (start * ihd) as u64, &bytes)?;
        }
        s.len = m.len;
        Ok(())
    }

    fn export_attention(
        &self,
        d: &QsaDims,
        s: &VkAttnState,
        from: usize,
        to: usize,
    ) -> Result<Vec<u8>> {
        let (kvd, ihd, kp) = (d.kv_dim(), d.idx_head_dim, d.kpool);
        let aligned = to % kp == 0;
        if from > to || from % kp != 0 || to > s.len || !(aligned || to == s.len) {
            return Err(VkBackendError::Other(format!(
                "export rows {from}..{to} (kpool {kp}) of a cache of {}",
                s.len
            )));
        }
        let tail = to % kp;
        let parts = [
            self.rows(&s.k, from, to, kvd)?,
            self.rows(&s.v, from, to, kvd)?,
            self.rows(&s.pooled, from / kp, to / kp, ihd)?,
            self.rows(&s.raw, to - tail, to, ihd)?,
        ];
        let mut out = Vec::new();
        for p in parts {
            out.extend(p.iter().flat_map(|x| x.to_le_bytes()));
        }
        out.extend((tail as u32).to_le_bytes());
        Ok(out)
    }

    fn import_attention(
        &self,
        d: &QsaDims,
        s: &mut VkAttnState,
        from: usize,
        data: &[u8],
    ) -> Result<()> {
        let (kvd, ihd, kp) = (d.kv_dim(), d.idx_head_dim, d.kpool);
        let bad = || {
            VkBackendError::Other(format!(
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
        self.dev.write(&s.k, 4 * (from * kvd) as u64, kb)?;
        self.dev.write(&s.v, 4 * (from * kvd) as u64, vb)?;
        if !pb.is_empty() {
            self.dev
                .write(&s.pooled, 4 * (from / kp * ihd) as u64, pb)?;
        }
        // raw keys of the complete blocks are never read again; the tail's are real
        if !rb.is_empty() {
            self.dev
                .write(&s.raw, 4 * ((from + blocks * kp) * ihd) as u64, rb)?;
        }
        s.len = from + rows;
        Ok(())
    }

    fn save_engram(&self, s: &VkEngramState) -> Result<EngramMark> {
        Ok(EngramMark {
            prev: s.prev.clone(),
            conv: self.read_f32(&s.conv, s.conv_len)?,
        })
    }

    fn load_engram(&self, s: &mut VkEngramState, m: &EngramMark) -> Result<()> {
        if m.prev.len() != s.prev.len() || m.conv.len() != s.conv_len {
            return Err(VkBackendError::Other("mark of another Engram shape".into()));
        }
        s.prev.clone_from(&m.prev);
        self.write_f32(&m.conv, &s.conv)
    }
}
