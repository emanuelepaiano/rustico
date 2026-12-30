//! [`CudaBackend`]: the `Backend` trait (ADR-002) on one CUDA device and one stream.
//!
//! Every weight is uploaded to VRAM at `prepare_*` time through the memory pool (so the VRAM
//! budget applies), except the Engram table (≈160 M rows), which stays in the model's mmap: its
//! rows are gathered and dequantized on the host and uploaded per batch. The discrete choices
//! run on the host for every backend (`rustico_backend::host`): expert routing (the router logits
//! are downloaded), the sparse-attention block selection (the block scores are downloaded, and
//! only once the context has more blocks than are kept) and the Engram hash.
//!
//! Scratch buffers come from the pool's cache (no driver allocation once warm). Ops are enqueued
//! on the backend's stream; `download` waits for them.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};
use rustico_backend::blocks::{
    DeltaNetDims, DeltaNetViews, EngramParams, EngramViews, HcDims, HcMixViews, MoeDims, MoeViews,
    QsaDims, QsaViews,
};
use rustico_backend::{AttentionMark, Backend, EngramMark, QTensor, host};

use std::path::Path;

use rustico_cpu::kernels::experts::{CpuExperts, HostBytes, Pair};
use rustico_cpu::threads::{ThreadPool, physical_cores};
use rustico_gguf::GgmlType;
use rustico_moe::CacheStats;

use crate::device::{Device, MappedHost, Stream};
use crate::experts::{
    CudaOptions, ExpertCache, ExpertPlacement, HostExperts, HostTensor, PREFILL_RING_SLOTS,
};
use crate::hostio::{Readback, UploadRing};
use crate::kernels::Kernels;
use crate::ops;
use crate::paged::{PagedRows, PagedStats};
use crate::pool::{DeviceBuf, MemPool, PoolStats};
use crate::quant::{self, Blas, QMatrix, WeightArena};
use crate::{CudaError, Result};

/// The CUDA backend: device, stream, kernels, VRAM pool and cuBLAS.
pub struct CudaBackend {
    device: Device,
    /// Expert-cache slots lent to big passes so far (`prepare_rows`).
    lent_slots: std::sync::atomic::AtomicU64,
    /// (rows, pool `in_use` at its start) of the last big pass, and the pool bytes per row the
    /// last one took beyond that (initially `LEND_BYTES_PER_ROW`).
    pass_mark: Mutex<(usize, usize)>,
    /// Largest scratch a pass has taken, by rows (`reserve_bucket`): the pool room a pass of that
    /// size needs; bucket 0 (decode) is also what expert-cache admissions leave free.
    small_reserve: [std::sync::atomic::AtomicUsize; 4],
    row_bytes: std::sync::atomic::AtomicUsize,
    stream: Stream,
    k: Kernels,
    pool: MemPool,
    blas: Mutex<Blas>,
    /// Resident weights (D-025).
    arena: WeightArena,
    opts: CudaOptions,
    /// Hybrid MoE: the VRAM expert cache and the CPU workers for the missed experts.
    cache: Option<Mutex<ExpertCache>>,
    cpu: Option<CpuExperts>,
    /// Time counters of the MoE (ns): waiting for the router logits, CPU experts, the rest.
    prof: [std::sync::atomic::AtomicU64; 5],
    /// Engram row cache counters after the last Engram op.
    engram_stats: Mutex<Option<rustico_cpu::engram::EngramStats>>,
    /// With the K/V rows in RAM: the VRAM copy of one layer's K and V rows for a prefill batch,
    /// kept across layers and batches (allocated once for the context: no fragmentation).
    kv_window: Mutex<Option<(DeviceBuf, DeviceBuf)>>,
    /// Counters of the decode K/V block caches (u64: blocks served from the caches, copied).
    kv_block_stats: Mutex<Option<DeviceBuf>>,
    /// Page size of the paged K/V rows in VRAM (`None`: rows from the pool, grown by copy).
    kv_page: Option<usize>,
    kv_paged_stats: std::sync::Arc<Mutex<PagedStats>>,
    /// Small uploads through page-locked memory, asynchronous (D-020).
    upload_ring: Mutex<UploadRing>,
    /// Readback through mapped memory with a spin-wait (measured against blocking copies by
    /// [`Self::bench_readback`]; the router uses the copies, faster).
    readback: Mutex<Option<Readback>>,
}

/// Where the MoE time goes (seconds, summed over the calls).
#[derive(Clone, Copy, Debug, Default)]
pub struct MoeProfile {
    pub calls: u64,
    /// Waiting for the GPU to deliver the router logits (includes all GPU work queued before).
    pub router_wait: f64,
    /// CPU experts (the GPU runs the cached ones meanwhile).
    pub cpu_experts: f64,
    /// Everything else in `moe_ffn` on the host (routing, uploads, launches).
    pub other: f64,
    /// Experts uploaded ahead of their layer (`CudaOptions::prefetch_experts`).
    pub prefetched: u64,
}

pub struct HcMixWeights {
    norm: DeviceBuf,
    down: QMatrix,
    up: QMatrix,
    has_inject: bool,
}

pub struct DeltaNetWeights {
    qkvz: QMatrix,
    beta_alpha: QMatrix,
    conv1d: DeviceBuf,
    dt_bias: DeviceBuf,
    a: DeviceBuf,
    norm: DeviceBuf,
    out: QMatrix,
}

pub struct AttentionWeights {
    q: QMatrix,
    k: QMatrix,
    v: QMatrix,
    q_norm: DeviceBuf,
    k_norm: DeviceBuf,
    o: QMatrix,
    idx_q: QMatrix,
    idx_k: QMatrix,
    idx_q_norm: DeviceBuf,
    idx_k_norm: DeviceBuf,
}

pub struct SharedExpertWeights {
    up: QMatrix,
    gate: QMatrix,
    down: QMatrix,
    gate_inp: QMatrix,
}

pub struct MoeWeights<'m> {
    router: QMatrix,
    routed: Routed<'m>,
    ff: usize,
    shared: Option<SharedExpertWeights>,
}

enum Routed<'m> {
    /// All experts stacked in VRAM: expert `e` is rows `e·ff ..` (`e·n_embd ..` for `down`).
    Vram {
        up: QMatrix,
        gate: QMatrix,
        down: QMatrix,
    },
    /// In host memory (hybrid MoE).
    Host(HostExperts<'m>),
}

/// The matrices of one expert on the GPU: gate, up, down and the expert's first row in each.
struct GpuExpert<'a> {
    mats: [&'a QMatrix; 3],
    r0: [usize; 3],
}

/// Descriptor for one pre-packed chunk of `launch_scatter_chunks` (`K2.1`).
struct ScatterChunk {
    ptrs_off: usize,
    off_off: usize,
    tok_off: usize,
    wts_off: usize,
    ng: usize,
    nr: usize,
    max_group: usize,
    ty: [GgmlType; 3],
}

const SCATTER_MAX_ROWS: usize = 6144;

/// Appends pre-packed metadata for `segs` (split into sub-chunks of `<= SCATTER_MAX_ROWS` pairs)
/// into `pack` so the entire layer's MoE metadata uploads in ONE async H2D before the ring loop.
/// `pack[0..SCATTER_MAX_ROWS]` must be initialized with `0..SCATTER_MAX_ROWS as u32` (shared `rel`).
fn pack_scatter_chunks(
    pack: &mut Vec<u32>,
    segs: &[([u64; 3], [GgmlType; 3], usize, usize)],
    pair_toks: &[u32],
    pair_wts: &[f32],
) -> Vec<ScatterChunk> {
    // Expand any single hot expert with `cnt > SCATTER_MAX_ROWS` into sub-segments so
    // `c.nr <= SCATTER_MAX_ROWS` is an unconditional invariant (bounds scratch + `rel_v`).
    let mut flat: Vec<([u64; 3], [GgmlType; 3], usize, usize)> = Vec::with_capacity(segs.len());
    for &(ptrs, ty, start, cnt) in segs {
        let mut off = 0;
        while off < cnt {
            let take = (cnt - off).min(SCATTER_MAX_ROWS);
            flat.push((ptrs, ty, start + off, take));
            off += take;
        }
    }
    let mut out = Vec::new();
    let mut idx = 0;
    while idx < flat.len() {
        let mut end = idx;
        let mut nr = 0usize;
        while end < flat.len() {
            let cnt = flat[end].3;
            if nr > 0 && nr + cnt > SCATTER_MAX_ROWS {
                break;
            }
            nr += cnt;
            end += 1;
        }
        let chunk = &flat[idx..end];
        idx = end;
        if nr == 0 {
            continue;
        }
        debug_assert!(nr <= SCATTER_MAX_ROWS);
        let ng = chunk.len();
        let ty = chunk[0].1;
        let max_group = chunk.iter().map(|x| x.3).max().unwrap_or(0);
        // 8-byte align `ptrs_off` for `const unsigned long long*` loads on GPU.
        if pack.len() % 2 != 0 {
            pack.push(0);
        }
        let ptrs_off = pack.len();
        for z in [0, 1, 2] {
            for &(ptrs, _, _, _) in chunk {
                let p = ptrs[z];
                pack.extend([p as u32, (p >> 32) as u32]);
            }
        }
        let off_off = pack.len();
        let mut acc = 0u32;
        pack.push(0);
        for &(_, _, _, cnt) in chunk {
            acc += cnt as u32;
            pack.push(acc);
        }
        let tok_off = pack.len();
        for &(_, _, start, cnt) in chunk {
            pack.extend_from_slice(&pair_toks[start..start + cnt]);
        }
        let wts_off = pack.len();
        for &(_, _, start, cnt) in chunk {
            pack.extend(pair_wts[start..start + cnt].iter().map(|w| w.to_bits()));
        }
        out.push(ScatterChunk {
            ptrs_off,
            off_off,
            tok_off,
            wts_off,
            ng,
            nr,
            max_group,
            ty,
        });
    }
    out
}

impl CudaBackend {
    /// GPU softmax + top-`nu` routing (`K2`): returns `(expert_ids, weights)` of length `n * nu`.
    /// Matches `host::softmax` + `host::route`; requires `ne <= 256` and `nu <= 32`.
    pub fn route_logits_gpu(
        &self,
        logits: &DeviceBuf,
        n: usize,
        ne: usize,
        nu: usize,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let s = &self.stream;
        let out_u32 = n * nu;
        let mut out_dev = self.pool.alloc(2 * out_u32 * 4, s)?;
        let f = self.f("moe_route_f32")?;
        let (nu32, neu, nuu) = (u32_of(n)?, u32_of(ne)?, u32_of(nu)?);
        let cfg = LaunchConfig {
            grid_dim: (nu32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = s.inner.launch_builder(&f);
        b.arg(out_dev.raw_mut())
            .arg(logits.raw())
            .arg(&nu32)
            .arg(&neu)
            .arg(&nuu);
        // SAFETY: matches `moe_route_f32(uint*, const float*, uint, uint, uint)`; `logits` holds
        // `n × ne` f32, `out_dev` holds `2 × n × nu` u32, `ne <= 256`, `nu <= 32`.
        unsafe { b.launch(cfg) }?;
        let mut host = vec![0u32; 2 * out_u32];
        out_dev.download(&mut host, s)?;
        let ids = host[..out_u32].to_vec();
        let wts = host[out_u32..].iter().map(|&b| f32::from_bits(b)).collect();
        Ok((ids, wts))
    }
}

pub struct EngramWeights<'m> {
    /// Stays in the model's mmap (on disk), read through a budgeted row cache.
    rows: Mutex<rustico_cpu::engram::EngramRows<'m>>,
    key: QMatrix,
    value: QMatrix,
    norm_key: DeviceBuf,
    norm_query: DeviceBuf,
    norm_conv: DeviceBuf,
    conv1d: DeviceBuf,
}

/// Initial per-position snapshot capacity for speculative verification (grows on demand).
const SNAP_POSITIONS: usize = 8;
/// Minimum rolling raw-key tail kept per attention layer for O(1) `truncate_attention`.
const IDX_TAIL_MIN_ROWS: usize = 64;

struct DeltaSnaps {
    /// Per-position conv state snapshots (`cap × conv_len`).
    conv: DeviceBuf,
    /// Double-buffered post-L2-norm conv outputs (`cap × ch` each).
    log_conv: [DeviceBuf; 2],
    /// Double-buffered `g` (`cap × nv` each).
    log_g: [DeviceBuf; 2],
    /// Double-buffered `beta` (`cap × nv` each).
    log_beta: [DeviceBuf; 2],
    /// Active log slot (`0` or `1`) holding the last captured pass.
    cur: usize,
    dims: DeltaNetDims,
    cap: usize,
    /// Number of tokens in the last captured pass.
    n: AtomicUsize,
    /// True when `ssm` has not yet been advanced past the last captured pass.
    uncommitted: AtomicBool,
}

pub struct DeltaNetState {
    /// `conv_channels × (conv_kernel − 1)`, oldest first.
    conv: DeviceBuf,
    /// `n_v_heads` matrices `head_dim²`, ggml layout.
    ssm: DeviceBuf,
    conv_len: usize,
    capture: bool,
    /// Logged tokens in `snap.log_*[snap.cur]` waiting to be replayed onto `ssm`.
    pending: AtomicUsize,
    snap: Option<DeltaSnaps>,
}

/// KV cache and indexer keys of one sparse-attention layer, grown by doubling.
/// Rows of a KV cache: in VRAM, or in mapped pinned RAM (`CudaOptions::kv_host`). Replaced
/// RAM rows are dropped only after a stream synchronization (`grow_attention`); freeing page-
/// locked memory (`cuMemFreeHost`) also waits for the device, like `cuMemFree`.
enum KvRows {
    Device(DeviceBuf),
    Host(MappedHost),
    /// VRAM pages mapped on demand in a reserved range (`paged`, APP.md §6.1).
    Paged(PagedRows),
}

/// Where a small batch's experts are in the uploaded tables (u32 offsets): matrix pointers first,
/// then the group offsets, the pair indices and the pair tokens.
struct GroupedPack<'a> {
    pack: &'a DeviceBuf,
    o_off: usize,
    o_pidx: usize,
    o_ids: usize,
    /// Expert sub-groups (≤ 4 tokens each).
    ng: usize,
}

/// Page-locked ring of the small uploads (4 segments).
/// Passes of more rows than this lend VRAM from the expert cache when the pool lacks room
/// (`CudaBackend::prepare_rows`): with layer-major prefill and direct-indexed MMQ scatter
/// (`K2.1`), per-row scratch is ~51 KiB (`res + x + y + xq`), plus a ~224 MiB fixed margin for
/// sub-chunk mixer scratch, prefill ring, and group MMQ buffers.
const LEND_MIN_ROWS: usize = 600;
const LEND_BYTES_PER_ROW: usize = rustico_moe::PASS_BYTES_PER_ROW;
const LEND_MARGIN: usize = rustico_moe::PASS_MARGIN;
/// Size class of a small pass for its scratch reserve: ≤ 16, ≤ 64, ≤ 256, more rows.
fn reserve_bucket(rows: usize) -> usize {
    match rows {
        0..=16 => 0,
        17..=64 => 1,
        65..=256 => 2,
        _ => 3,
    }
}

/// Slack kept on top of the scratch of the small passes.
const LEND_SMALL_MARGIN: usize = 32 << 20;

use crate::pool::SHARED_MARGIN;

const UPLOAD_RING_BYTES: usize = 4 << 20;

/// Rows of address space a paged K/V cache reserves at first (more on demand, by copy).
const KV_RESERVE_ROWS: usize = 1 << 16;

/// A layer's decode cache of K/V blocks in VRAM (rows in RAM; `kvc_plan` keeps it on the GPU).
struct KvBlockCache {
    k: DeviceBuf,
    v: DeviceBuf,
    /// Per block of the context (`nblocks`): slot + 1, step last listed.
    slot_of: DeviceBuf,
    seen: DeviceBuf,
    /// Per slot: block + 1, rows copied, step last used.
    block_of: DeviceBuf,
    filled: DeviceBuf,
    last_use: DeviceBuf,
    /// Step, ring hand.
    ctrl: DeviceBuf,
    nblocks: usize,
    nslots: usize,
}

pub struct AttentionState {
    k: KvRows,
    v: KvRows,
    /// With the rows in RAM: the decode block cache, made at the first decode step.
    kvc: Option<KvBlockCache>,
    /// Raw indexer keys of the current incomplete block (`kpool` rows).
    idx_raw: DeviceBuf,
    /// Rolling ring of the last `idx_tail_cap` raw indexer keys (`idx_tail_cap` a multiple of
    /// `kpool`) for O(1) D2D `truncate_attention` without D2H.
    idx_tail: DeviceBuf,
    idx_tail_cap: usize,
    /// Lowest position whose raw indexer key is currently valid in `idx_tail`.
    idx_tail_lo: usize,
    /// One pooled key per complete block.
    pooled: DeviceBuf,
    cap: usize,
    len: usize,
    /// Explicit RoPE positions for the next attention call (see `set_rope_positions`).
    rope_ext: Option<Vec<i32>>,
}

struct EngramSnaps {
    prev: Vec<Vec<Option<u32>>>,
    conv: DeviceBuf,
    cap: usize,
}

pub struct EngramState {
    /// Predecessors, most recent first.
    prev: Vec<Option<u32>>,
    /// `width × history`, oldest first.
    conv: DeviceBuf,
    conv_len: usize,
    capture: bool,
    snap: Option<EngramSnaps>,
}

impl AttentionState {
    /// Positions in the cache.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The layer index in a tensor name `blk.N.…`.
/// Largest prefill batch in which the CPU helps with the uncached experts: selective gather +
/// download (`K2.2`) copies only the unique tokens touched by CPU experts instead of all `n`
/// rows, extending the break-even to 3072 tokens.
const PREFILL_CPU_SHARE_MAX_TOKENS: usize = 3072;

/// Prefill with CPU help: which of the uncached experts of a layer the CPU computes while the
/// GPU gets the others uploaded. `missing` is sorted by number of users, ascending; the first
/// `k` returned are the CPU's. The CPU costs `t_pair` seconds per (expert, token) pair, an upload
/// `t_up` seconds per expert; `k` minimises the later of the two sides (0 when the CPU does not
/// shorten it).
fn prefill_cpu_split(
    missing: &mut [usize],
    users: impl Fn(usize) -> usize,
    t_pair: f64,
    t_up: f64,
) -> usize {
    missing.sort_by_key(|&e| (users(e), e));
    let m = missing.len();
    let (mut best, mut best_t) = (0, t_up * m as f64);
    let mut pairs = 0usize;
    for (k, &e) in missing.iter().enumerate() {
        pairs += users(e);
        let t = (t_pair * pairs as f64).max(t_up * (m - k - 1) as f64);
        if t < best_t * (1.0 - 1e-9) {
            (best, best_t) = (k + 1, t);
        }
    }
    best
}

fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

fn invalid(msg: impl Into<String>) -> CudaError {
    CudaError::Kernel(msg.into())
}

fn u32_of(v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| invalid(format!("{v} does not fit a kernel argument")))
}

/// A launch with one block per `(x, y)` and `threads` threads.
fn grid2(x: usize, y: usize, threads: u32, smem: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (x as u32, y as u32, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: smem as u32,
    }
}

/// Per-row kernels: 128 threads for heads up to 128 wide, 256 above.
fn row_threads(width: usize) -> u32 {
    if width > 128 { 256 } else { 128 }
}

const NULL: u64 = 0;
/// `qsa_attend` keeps the query and the logits of all its cells in 48 KiB of shared memory.
const ATTEND_SMEM: usize = 48 << 10;
/// Decode attention splits the cells over blocks of this many (`qsa_attend_part_*`)...
const ATTEND_SPLIT: usize = 64;
/// ...for heads up to this dimension, this many tokens per launch.
const ATTEND_SPLIT_MAX_HD: usize = 256;
/// ...and up to this many query heads per KV head.
const ATTEND_SPLIT_MAX_GROUP: usize = 8;
const ATTEND_SPLIT_CHUNK: usize = 64;
/// With the KV rows in RAM, batches of at least this many tokens copy a layer's rows to VRAM
/// (prefill: every token reads its own 2048 cells); smaller ones read the cells over PCIe.
const KV_WINDOW_MIN_BATCH: usize = 16;
/// Expert products use the integer-dot kernels up to this many tokens per expert.
const EXPERT_MMVQ_MAX: usize = 32;

/// Tokens from which the DeltaNet recurrence runs in chunks (below: one token at a time).
const DN_CHUNK_MIN: usize = 16;

/// (tokens per chunk, state columns per block) of the chunked DeltaNet kernel
/// (`RUSTICO_DN_CHUNK=32x64` for the other compiled shape).
fn dn_chunk_cfg() -> (usize, usize) {
    match std::env::var("RUSTICO_DN_CHUNK").as_deref() {
        Ok("32x64") => (32, 64),
        _ => (16, 64),
    }
}

impl CudaBackend {
    /// The backend on device `ordinal`, allocating at most `vram_budget` bytes.
    /// Every weight in VRAM.
    pub fn new(ordinal: usize, vram_budget: usize) -> Result<Self> {
        Self::with_options(ordinal, CudaOptions::new(vram_budget))
    }

    pub fn with_options(ordinal: usize, opts: CudaOptions) -> Result<Self> {
        let device = Device::new(ordinal)?;
        // SAFETY: the backend has one compute stream; the only other one, the expert cache's
        // upload stream, is ordered by hand (`ExpertCache::start_upload` waits for the compute
        // stream before replacing a slot, the compute stream uses a slot only once its upload
        // event completed) and the pool synchronizes the device before freeing cached blocks.
        // Saves two driver calls per kernel argument.
        unsafe { device.disable_event_tracking() };
        let stream = device.new_stream()?;
        let k = Kernels::load(&device)?;
        let pool = MemPool::new(&device, opts.vram_budget);
        let mut blas = Blas::new(&pool, &stream)?;
        blas.exact = opts.exact_matvec;
        let blas = Mutex::new(blas);
        let (cache, cpu) = match opts.experts {
            ExpertPlacement::Vram => (None, None),
            ExpertPlacement::Hybrid { .. } => {
                let cores = physical_cores();
                let t = opts.cpu_threads.max(1);
                let pin = (t <= cores.len()).then_some(&cores[..]);
                (
                    Some(Mutex::new(ExpertCache::new(&device, opts.half_life)?)),
                    Some(CpuExperts::new(ThreadPool::new(t, pin))),
                )
            }
        };
        let kv_page = if opts.paged_kv && !opts.kv_host {
            crate::paged::page_size(&device)
        } else {
            None
        };
        Ok(Self {
            device: device.clone(),
            lent_slots: std::sync::atomic::AtomicU64::new(0),
            pass_mark: Mutex::new((0, 0)),
            small_reserve: std::array::from_fn(|_| std::sync::atomic::AtomicUsize::new(0)),
            row_bytes: std::sync::atomic::AtomicUsize::new(LEND_BYTES_PER_ROW),
            stream,
            k,
            pool,
            blas,
            arena: WeightArena::default(),
            opts,
            cache,
            cpu,
            prof: Default::default(),
            engram_stats: Mutex::new(None),
            kv_window: Mutex::new(None),
            kv_block_stats: Mutex::new(None),
            kv_page,
            kv_paged_stats: Default::default(),
            upload_ring: Mutex::new(UploadRing::new(&device, UPLOAD_RING_BYTES)?),
            readback: Mutex::new(None),
        })
    }

    /// The GPU block selection (`qsa_select`) on host scores (`n × nblk`), for tests: the cells
    /// of each token, as `host::select_positions` lists them but in block order.
    #[doc(hidden)]
    pub fn select_blocks(
        &self,
        d: &QsaDims,
        scores: &[f32],
        n: usize,
        pos0: usize,
    ) -> Result<Vec<Vec<i32>>> {
        let s = &self.stream;
        let nblk = scores.len() / n.max(1);
        let kp = d.kpool;
        let n_top = d.top_k / kp;
        let stride = n_top * kp + kp - 1;
        let sc = self.upload_new(scores)?;
        let mut cells = self.pool.alloc(n * stride * 4, s)?;
        let mut counts = self.pool.alloc(n * 4, s)?;
        let f = self.f("qsa_select")?;
        let (nbk, p0, kpu, ntu, stu) = (
            u32_of(nblk)?,
            u32_of(pos0)?,
            u32_of(kp)?,
            u32_of(n_top)?,
            u32_of(stride)?,
        );
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (1024, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = s.inner.launch_builder(&f);
        b.arg(cells.raw_mut()).arg(counts.raw_mut()).arg(sc.raw());
        b.arg(&nbk).arg(&p0).arg(&kpu).arg(&ntu).arg(&stu);
        // SAFETY: as in `sparse_attention`; every token sees at most nblk blocks (the caller
        // passes pos0 + n ≤ nblk · kp).
        unsafe { b.launch(cfg) }?;
        let (mut c, mut k) = (vec![0i32; n * stride], vec![0u32; n]);
        cells.download(&mut c, s)?;
        counts.download(&mut k, s)?;
        Ok((0..n)
            .map(|t| c[t * stride..t * stride + k[t] as usize].to_vec())
            .collect())
    }

    /// Starts or stops the CUDA profiler's capture (`nsys --capture-range=cudaProfilerApi`).
    pub fn profiler(&self, on: bool) -> Result<()> {
        use cudarc::driver::sys;
        // SAFETY: plain driver calls on the current context, no arguments.
        let r = unsafe {
            if on {
                sys::cuProfilerStart()
            } else {
                sys::cuProfilerStop()
            }
        };
        r.result()?;
        Ok(())
    }

    /// Engram row cache statistics (None without Engram weights prepared).
    pub fn engram_stats(&self) -> Option<rustico_cpu::engram::EngramStats> {
        lock(&self.engram_stats).as_ref().copied()
    }

    pub fn moe_profile(&self) -> MoeProfile {
        use std::sync::atomic::Ordering::Relaxed;
        let ns = |i: usize| self.prof[i].load(Relaxed) as f64 * 1e-9;
        MoeProfile {
            calls: self.prof[3].load(Relaxed),
            router_wait: ns(0),
            cpu_experts: ns(1),
            other: ns(2) - ns(0) - ns(1),
            prefetched: self.prof[4].load(Relaxed),
        }
    }

    pub fn options(&self) -> &CudaOptions {
        &self.opts
    }

    /// Gives back the coldest slots of the expert cache, one per layer at a time, until the pool
    /// has room for `need` bytes. How many.
    fn lend(&self, c: &mut ExpertCache, need: usize) -> Result<usize> {
        c.drain_uploads();
        // Nothing queued may still read them.
        self.device.synchronize()?;
        let mut lent = 0usize;
        'lend: loop {
            let before = lent;
            for l in 0..c.slots.len() {
                for s in c.policy.evict_coldest(l, 1) {
                    c.slots[l][s as usize] = None;
                    lent += 1;
                }
                if self.pool.stats().room() >= need {
                    break 'lend;
                }
            }
            if lent == before {
                break;
            }
        }
        self.lent_slots
            .fetch_add(lent as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(lent)
    }

    /// Hit and upload counters of the VRAM expert cache (hybrid MoE).
    pub fn expert_stats(&self) -> Option<CacheStats> {
        self.cache.as_ref().map(|c| lock(c).stats())
    }

    /// Saves the expert frequency scores (warm-up of later runs).
    pub fn save_expert_stats(&self, path: &Path) -> std::io::Result<()> {
        match &self.cache {
            Some(c) => lock(c).save(path),
            None => Ok(()),
        }
    }

    /// Loads saved scores and fills every layer's slots with its hottest experts (synchronous).
    /// Returns the experts uploaded, 0 if the file does not match this model.
    pub fn warm_up_experts<'a, 'm: 'a>(
        &self,
        path: &Path,
        layers: impl IntoIterator<Item = &'a MoeWeights<'m>>,
    ) -> Result<usize> {
        let Some(c) = &self.cache else { return Ok(0) };
        let mut c = lock(c);
        match c.policy.load(path) {
            Ok(true) => {}
            _ => return Ok(0),
        }
        let mut n = 0;
        for w in layers {
            let Routed::Host(h) = &w.routed else { continue };
            let hot = c.policy.hottest(h.layer, c.policy.slots(h.layer));
            for e in hot {
                // Leave the pool the room the passes' scratch needs (else the first big pass
                // would have to lend the slots just filled).
                let p = self.pool.stats();
                if p.cache_room() < LEND_MARGIN + (128 << 20) {
                    break;
                }
                if let Some(a) = c.policy.admit(h.layer, e, f32::NEG_INFINITY) {
                    c.start_upload(
                        &self.device,
                        &self.pool,
                        &self.stream,
                        h,
                        e as usize,
                        a.slot,
                    )?;
                    n += 1;
                }
            }
        }
        c.policy.stats = CacheStats::default();
        c.upload_stream.synchronize()?;
        Ok(n)
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Blocks served from the decode K/V block caches and blocks copied from RAM (rows in RAM).
    pub fn kv_block_stats(&self) -> Result<Option<(u64, u64)>> {
        let g = lock(&self.kv_block_stats);
        let Some(b) = g.as_ref() else { return Ok(None) };
        let mut v = [0u64; 2];
        b.download(&mut v, &self.stream)?;
        Ok(Some((v[0], v[1])))
    }

    /// Address space reserved, pages mapped and rows written of the paged K/V caches (`None`:
    /// not paged).
    pub fn kv_paged_stats(&self) -> Option<PagedStats> {
        self.kv_page?;
        Some(*lock(&self.kv_paged_stats))
    }

    /// Mean round trip (µs) of reading 256 f32 the GPU just wrote — with the spinning
    /// readback through mapped memory (the router path) and with a blocking copy — over
    /// `iters` tries: the synchronization cost per layer of the decode.
    pub fn bench_readback(&self, iters: usize) -> Result<(f64, f64)> {
        let s = &self.stream;
        let mut src = self.scratch(256)?;
        let mut lg = vec![0.0f32; 256];
        let mut time = |spin: bool| -> Result<f64> {
            let mut total = 0.0;
            for i in 0..iters {
                self.synchronize()?;
                ops::fill_f32(&self.k, &mut src, i as f32, 256, s)?;
                let t0 = std::time::Instant::now();
                if spin {
                    let mut rb = lock(&self.readback);
                    self.start_read(&mut rb, (&src, 256), None)?;
                    self.finish_read(&rb, &mut lg, None)?;
                } else {
                    src.download(&mut lg, s)?;
                }
                total += t0.elapsed().as_secs_f64();
                if lg[255] != i as f32 {
                    return Err(invalid(format!("readback: {} instead of {i}", lg[255])));
                }
            }
            Ok(total * 1e6 / iters as f64)
        };
        let spin = time(true)?;
        let copy = time(false)?;
        Ok((spin, copy))
    }

    pub fn pool_stats(&self) -> PoolStats {
        self.pool.stats()
    }

    /// Waits for every enqueued op.
    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize()
    }

    fn tick(&self, i: usize, since: std::time::Instant) {
        let ns = since.elapsed().as_nanos() as u64;
        self.prof[i].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    }

    fn f(&self, name: &'static str) -> Result<CudaFunction> {
        self.k.function("blocks", name)
    }

    /// Uninitialized scratch of `len` f32 (from the pool's cache).
    fn scratch(&self, len: usize) -> Result<DeviceBuf> {
        self.pool.alloc(len.max(1) * 4, &self.stream)
    }

    fn upload_new<T: crate::Scalar>(&self, v: &[T]) -> Result<DeviceBuf> {
        let mut b = self
            .pool
            .alloc((std::mem::size_of_val(v)).max(4), &self.stream)?;
        self.upload_into(&mut b, v)?;
        Ok(b)
    }

    /// Copies `v` to the start of `b`: small data through the page-locked ring (asynchronous),
    /// the rest from pageable memory.
    fn upload_into<T: crate::Scalar>(&self, b: &mut DeviceBuf, v: &[T]) -> Result<()> {
        let s = &self.stream;
        b.check_len::<T>(v.len())?;
        // SAFETY: `T: Scalar` is plain old data: its bytes can be read as u8.
        let bytes = unsafe {
            std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v))
        };
        // SAFETY: b holds at least `bytes.len()` bytes (checked) and lives in the pool, which
        // reuses a block only in stream order after it is dropped.
        if !bytes.is_empty() && unsafe { lock(&self.upload_ring).upload(bytes, b.dptr(s), s)? } {
            return Ok(());
        }
        b.upload(v, s)
    }

    /// Queues the copy to the host of the router logits (`logits`, n × ne) and, for the CPU
    /// experts, of the tokens (`x`, n × width). Work queued after it overlaps the host's wait
    /// (`finish_read`).
    fn start_read(
        &self,
        rb: &mut Option<Readback>,
        logits: (&DeviceBuf, usize),
        x: Option<(&DeviceBuf, usize)>,
    ) -> Result<()> {
        let s = &self.stream;
        let mut srcs = vec![(logits.0.dptr(s), 4 * logits.1)];
        srcs.extend(x.map(|(d, len)| (d.dptr(s), 4 * len)));
        let need = srcs.iter().map(|r| r.1 + 16).sum::<usize>();
        if rb.as_ref().is_none_or(|r| r.capacity() < need) {
            *rb = None;
            *rb = Some(Readback::new(&self.device, need.max(1 << 20))?);
        }
        let f = self.f("signal_flag")?;
        rb.as_mut().expect("made above").start(&srcs, s, |flag, v| {
            let mut b = s.inner.launch_builder(&f);
            b.arg(&flag).arg(&v);
            // SAFETY: matches `signal_flag(volatile uint*, uint)`; `flag` is the device address
            // of the readback's mapped memory (its first word).
            unsafe { b.launch(LaunchConfig::for_num_elems(1)) }?;
            Ok(())
        })
    }

    /// Waits for `start_read` and copies out what it read: the logits, then the tokens.
    fn finish_read(
        &self,
        rb: &Option<Readback>,
        lg: &mut [f32],
        x: Option<&mut [f32]>,
    ) -> Result<()> {
        let data = rb.as_ref().expect("started").wait(&self.stream)?;
        let as_f32 = |b: &[u8], out: &mut [f32]| {
            assert_eq!(b.len(), 4 * out.len());
            // SAFETY: f32 has no invalid bit patterns and the lengths match.
            unsafe {
                std::ptr::copy_nonoverlapping(b.as_ptr(), out.as_mut_ptr() as *mut u8, b.len())
            }
        };
        let lb = 4 * lg.len();
        as_f32(&data[..lb], lg);
        if let Some(xv) = x {
            let o = lb.next_multiple_of(16);
            as_f32(&data[o..o + 4 * xv.len()], xv);
        }
        Ok(())
    }

    /// The shared expert's output (n × width) and its gate logits (n); `xq`: `x` as q8_1.
    fn shared_expert(
        &self,
        sw: &SharedExpertWeights,
        x: &DeviceBuf,
        xq: Option<&DeviceBuf>,
        n: usize,
        width: usize,
    ) -> Result<(DeviceBuf, DeviceBuf)> {
        let s = &self.stream;
        let sff = sw.up.rows;
        let mut so = self.scratch(n * width)?;
        if !self.opts.exact_matvec
            && n < quant::SGEMM_MIN_BATCH
            && sff % 256 == 0
            && quant::has_mmvq(sw.down.ty)
        {
            let mut sgu = self.scratch(2 * n * sff)?;
            {
                let gm = sgu.raw_mut();
                let (mut sg_v, mut su_v) = gm.split_at_mut(n * sff * 4);
                let mut blas = self.blas.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(q) = xq {
                    quant::matmul_view_q8(
                        &self.k,
                        &mut blas,
                        &mut sg_v,
                        &sw.gate.view(),
                        &x.raw().slice(..),
                        &q.raw().slice(..),
                        n,
                        s,
                    )?;
                    quant::matmul_view_q8(
                        &self.k,
                        &mut blas,
                        &mut su_v,
                        &sw.up.view(),
                        &x.raw().slice(..),
                        &q.raw().slice(..),
                        n,
                        s,
                    )?;
                } else {
                    quant::matmul_view(
                        &self.k,
                        &mut blas,
                        &mut sg_v,
                        &sw.gate.view(),
                        &x.raw().slice(..),
                        n,
                        s,
                    )?;
                    quant::matmul_view(
                        &self.k,
                        &mut blas,
                        &mut su_v,
                        &sw.up.view(),
                        &x.raw().slice(..),
                        n,
                        s,
                    )?;
                }
            }
            let mut saq = self.pool.alloc(n * sff / 32 * quant::Q8_1_BYTES, s)?;
            quant::swiglu_q8_1(
                &self.k,
                &mut saq.raw_mut().slice_mut(..),
                &sgu.raw().slice(..),
                n * sff,
                s,
            )?;
            let mut blas = self.blas.lock().unwrap_or_else(|e| e.into_inner());
            quant::matmul_view_q8(
                &self.k,
                &mut blas,
                &mut so.raw_mut().slice_mut(..),
                &sw.down.view(),
                &sgu.raw().slice(..n * sff * 4),
                &saq.raw().slice(..),
                n,
                s,
            )?;
        } else {
            let (mut su, mut sg) = (self.scratch(n * sff)?, self.scratch(n * sff)?);
            self.mm_q8(&sw.up, x, xq, &mut su, n)?;
            self.mm_q8(&sw.gate, x, xq, &mut sg, n)?;
            let mut sa = self.scratch(n * sff)?;
            ops::swiglu_f32(&self.k, &mut sa, &sg, &su, n * sff, s)?;
            self.mm(&sw.down, &sa, &mut so, n)?;
        }
        let mut gl = self.scratch(n)?;
        self.mm(&sw.gate_inp, x, &mut gl, n)?;
        Ok((so, gl))
    }

    /// Queues the GPU experts of a small batch: gate and up in one launch, SwiGLU, then down,
    /// into the first `n_gpu` rows of `eo`. The matrices the pack points to stay in place until
    /// the end of the layer (`moe_ffn` holds the cache lock).
    #[allow(clippy::too_many_arguments)]
    fn queue_grouped(
        &self,
        g: &GroupedPack<'_>,
        t: [GgmlType; 3],
        xq_x: &DeviceBuf,
        n: usize,
        n_gpu: usize,
        (ff, width): (usize, usize),
        eo: &mut DeviceBuf,
    ) -> Result<()> {
        let s = &self.stream;
        let pv = g.pack.raw();
        let &GroupedPack {
            o_off,
            o_pidx,
            o_ids,
            ng,
            ..
        } = g;
        let mut gu = self.scratch(2 * n_gpu * ff)?;
        if n == 1 {
            // Low-register single-token path: broadcasts `xq_x` row 0 across all pairs.
            // SAFETY: pointers address the gate and up matrices of each pair (`ng
            // == n_gpu` when `n == 1`), held until the end of this call.
            unsafe {
                quant::mmvq_grouped_n1(
                    &self.k,
                    &mut gu.raw_mut().slice_mut(..),
                    t[0],
                    ff,
                    width,
                    &pv.slice(..2 * n_gpu * 8),
                    &xq_x.raw().slice(..),
                    n_gpu,
                    2,
                    true,
                    s,
                )?
            };
            let mut aq = self.pool.alloc(n_gpu * ff / 32 * quant::Q8_1_BYTES, s)?;
            quant::swiglu_q8_1(
                &self.k,
                &mut aq.raw_mut().slice_mut(..),
                &gu.raw().slice(..),
                n_gpu * ff,
                s,
            )?;
            // SAFETY: as above, down matrices (`width × ff`, type t[2]), per-pair `aq`.
            unsafe {
                quant::mmvq_grouped_n1(
                    &self.k,
                    &mut eo.raw_mut().slice_mut(..n_gpu * width * 4),
                    t[2],
                    width,
                    ff,
                    &pv.slice(2 * n_gpu * 8..3 * n_gpu * 8),
                    &aq.raw().slice(..),
                    n_gpu,
                    1,
                    false,
                    s,
                )?
            };
        } else {
            let off_v = pv.slice(o_off * 4..(o_off + ng + 1) * 4);
            let pidx_v = pv.slice(o_pidx * 4..(o_pidx + n_gpu) * 4);
            let gpu_ids_v = pv.slice(o_ids * 4..(o_ids + n_gpu) * 4);
            // SAFETY: pointers address the gate and up matrices of each expert sub-group
            // (`ff × width`, type t[0]); `gpu_ids_v` indexes `xq_x`, `pidx_v` is `0..n_gpu`.
            unsafe {
                quant::mmvq_grouped_multi(
                    &self.k,
                    &mut gu.raw_mut().slice_mut(..),
                    t[0],
                    ff,
                    width,
                    &pv.slice(..2 * ng * 8),
                    &xq_x.raw().slice(..),
                    &off_v,
                    &gpu_ids_v,
                    &pidx_v,
                    n_gpu,
                    ng,
                    2,
                    s,
                )?
            };
            let mut aq = self.pool.alloc(n_gpu * ff / 32 * quant::Q8_1_BYTES, s)?;
            quant::swiglu_q8_1(
                &self.k,
                &mut aq.raw_mut().slice_mut(..),
                &gu.raw().slice(..),
                n_gpu * ff,
                s,
            )?;
            // SAFETY: as above, down matrices (`width × ff`, type t[2]).
            unsafe {
                quant::mmvq_grouped_multi(
                    &self.k,
                    &mut eo.raw_mut().slice_mut(..n_gpu * width * 4),
                    t[2],
                    width,
                    ff,
                    &pv.slice(2 * ng * 8..3 * ng * 8),
                    &aq.raw().slice(..),
                    &off_v,
                    &pidx_v,
                    &pidx_v,
                    n_gpu,
                    ng,
                    1,
                    s,
                )?
            };
        }
        Ok(())
    }

    fn vector(&self, t: &QTensor<'_>) -> Result<DeviceBuf> {
        let mut v = vec![0.0f32; t.len()];
        rustico_quant::dequantize(t.ty, t.data(), &mut v)
            .map_err(|e| invalid(format!("{}: {e}", t.name)))?;
        self.upload_new(&v)
    }

    fn matrix(&self, t: &QTensor<'_>) -> Result<QMatrix> {
        QMatrix::upload_to(
            Some(&self.arena),
            &self.pool,
            &self.stream,
            t.ty,
            t.cols,
            t.rows * t.n,
            t.data(),
        )
        .map_err(|e| invalid(format!("{}: {e}", t.name)))
    }

    fn mm(&self, w: &QMatrix, x: &DeviceBuf, y: &mut DeviceBuf, n: usize) -> Result<()> {
        let mut blas = self.blas.lock().unwrap_or_else(|e| e.into_inner());
        quant::matmul(&self.k, &mut blas, y, w, x, n, &self.stream)
    }

    /// Quantizes `x` (`n × cols` f32) into a shared `q8_1` buffer for small decode/verify batches
    /// (`K4.3`) so multiple projections reading the same `x` skip repeated `quantize_q8_1` calls.
    fn maybe_quantize_q8(&self, x: &DeviceBuf, n: usize, cols: usize) -> Result<Option<DeviceBuf>> {
        if self.opts.exact_matvec || n == 0 || n >= quant::SGEMM_MIN_BATCH || cols % 256 != 0 {
            return Ok(None);
        }
        let s = &self.stream;
        let bytes = n * cols / 32 * quant::Q8_1_BYTES;
        let mut xq = self.pool.alloc(bytes, s)?;
        quant::quantize_q8_1(
            &self.k,
            &mut xq.raw_mut().slice_mut(..),
            &x.raw().slice(..n * cols * 4),
            n,
            cols,
            s,
        )?;
        Ok(Some(xq))
    }

    fn mm_q8(
        &self,
        w: &QMatrix,
        x: &DeviceBuf,
        xq: Option<&DeviceBuf>,
        y: &mut DeviceBuf,
        n: usize,
    ) -> Result<()> {
        if let Some(q) = xq {
            x.check_len::<f32>(n * w.cols)?;
            y.check_len::<f32>(n * w.rows)?;
            let mut blas = self.blas.lock().unwrap_or_else(|e| e.into_inner());
            quant::matmul_view_q8(
                &self.k,
                &mut blas,
                &mut y.raw_mut().slice_mut(..),
                &w.view(),
                &x.raw().slice(..),
                &q.raw().slice(..),
                n,
                &self.stream,
            )
        } else {
            self.mm(w, x, y, n)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mm_rows_q8(
        &self,
        w: &QMatrix,
        r0: usize,
        rows: usize,
        x: &DeviceBuf,
        xq: Option<&DeviceBuf>,
        y: &mut DeviceBuf,
        y_row: usize,
        n: usize,
    ) -> Result<()> {
        if let Some(q) = xq {
            if n == 0 {
                return Ok(());
            }
            x.check_len::<f32>(n * w.cols)?;
            y.check_len::<f32>((y_row + n) * rows)?;
            let ym = y.raw_mut();
            let mut yv = ym.slice_mut(y_row * rows * 4..(y_row + n) * rows * 4);
            let mut blas = self.blas.lock().unwrap_or_else(|e| e.into_inner());
            quant::matmul_view_q8(
                &self.k,
                &mut blas,
                &mut yv,
                &w.sub(r0, rows),
                &x.raw().slice(..n * w.cols * 4),
                &q.raw().slice(..),
                n,
                &self.stream,
            )
        } else {
            self.mm_rows(w, r0, rows, x, 0, y, y_row, n)
        }
    }

    /// Second half of `hc_mix` / `hc_combine_mix` starting from normalized residual `xn`.
    fn hc_mix_tail(
        &self,
        d: &HcDims,
        w: &HcMixWeights,
        xn: &DeviceBuf,
        y: &mut DeviceBuf,
        inject: Option<&mut DeviceBuf>,
        n: usize,
    ) -> Result<()> {
        let s = &self.stream;
        let rows = w.down.rows;
        let mut lo = self.scratch(n * rows)?;
        self.mm(&w.down, xn, &mut lo, n)?;
        let mut act = self.scratch(n * d.low_rank)?;
        {
            let f = self.f("hc_post_down")?;
            let (r, lr, c, nn) = (
                u32_of(rows)?,
                u32_of(d.low_rank)?,
                u32_of(d.count)?,
                u32_of(n)?,
            );
            let inv = 1.0 / d.count as f32;
            let mut b = s.inner.launch_builder(&f);
            b.arg(act.raw_mut());
            match inject {
                Some(inj) => {
                    inj.check_len::<f32>(n * d.count)?;
                    b.arg(inj.raw_mut());
                    b.arg(lo.raw()).arg(&r).arg(&lr).arg(&c).arg(&inv).arg(&nn);
                    // SAFETY: matches `hc_post_down(float*, float*, const float*, uint×3, float,
                    // uint)`; `act` holds n × low_rank, `inject` n × count, `lo` n × rows f32.
                    unsafe { b.launch(self.k.grid_1d(n * rows)) }?;
                }
                None => {
                    b.arg(&NULL);
                    b.arg(lo.raw()).arg(&r).arg(&lr).arg(&c).arg(&inv).arg(&nn);
                    // SAFETY: as above with a null `inject` (the kernel skips those rows).
                    unsafe { b.launch(self.k.grid_1d(n * rows)) }?;
                }
            }
        }
        let mut gate = self.scratch(n * d.width())?;
        self.mm(&w.up, &act, &mut gate, n)?;
        let total = n * d.n_embd;
        let f = self.f("hc_gated_mean")?;
        let (ne, c, tot) = (u32_of(d.n_embd)?, u32_of(d.count)?, total as u64);
        let mut b = s.inner.launch_builder(&f);
        b.arg(y.raw_mut()).arg(xn.raw()).arg(gate.raw());
        b.arg(&ne).arg(&c).arg(&tot);
        // SAFETY: matches `hc_gated_mean(float*, const float*, const float*, uint, uint, u64)`;
        // `y` holds n × n_embd, `xn` and `gate` n × count × n_embd f32.
        unsafe { b.launch(self.k.grid_1d(total)) }?;
        Ok(())
    }

    /// `y[y_row..] = W[r0 .. r0 + rows] · x[x_row..]` for `n` tokens (rows of the buffers in
    /// units of the matrix's input and output widths).
    #[allow(clippy::too_many_arguments)]
    fn mm_rows(
        &self,
        w: &QMatrix,
        r0: usize,
        rows: usize,
        x: &DeviceBuf,
        x_row: usize,
        y: &mut DeviceBuf,
        y_row: usize,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        x.check_len::<f32>((x_row + n) * w.cols)?;
        y.check_len::<f32>((y_row + n) * rows)?;
        let xv = x.raw().slice(x_row * w.cols * 4..(x_row + n) * w.cols * 4);
        let ym = y.raw_mut();
        let mut yv = ym.slice_mut(y_row * rows * 4..(y_row + n) * rows * 4);
        let mut blas = self.blas.lock().unwrap_or_else(|e| e.into_inner());
        quant::matmul_view(
            &self.k,
            &mut blas,
            &mut yv,
            &w.sub(r0, rows),
            &xv,
            n,
            &self.stream,
        )
    }

    /// [`Self::mm_rows`] for expert matrices: integer-dot products up to [`EXPERT_MMVQ_MAX`]
    /// tokens.
    #[allow(clippy::too_many_arguments)]
    fn mm_rows_expert(
        &self,
        w: &QMatrix,
        r0: usize,
        rows: usize,
        x: &DeviceBuf,
        x_row: usize,
        y: &mut DeviceBuf,
        y_row: usize,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        x.check_len::<f32>((x_row + n) * w.cols)?;
        y.check_len::<f32>((y_row + n) * rows)?;
        let xv = x.raw().slice(x_row * w.cols * 4..(x_row + n) * w.cols * 4);
        let ym = y.raw_mut();
        let mut yv = ym.slice_mut(y_row * rows * 4..(y_row + n) * rows * 4);
        let mut blas = self.blas.lock().unwrap_or_else(|e| e.into_inner());
        quant::matmul_view_upto(
            &self.k,
            &mut blas,
            &mut yv,
            &w.sub(r0, rows),
            &xv,
            n,
            &self.stream,
            EXPERT_MMVQ_MAX,
        )
    }

    /// The MMQ switch of the cuBLAS handle (off in exact mode or with `RUSTICO_NO_MMQ=1`).
    fn blas_mmq(&self) -> bool {
        let blas = self.blas.lock().unwrap_or_else(|e| e.into_inner());
        blas.mmq && !blas.exact
    }

    /// Whether the experts `segs` (all of one type per product) can run on the grouped MMQ
    /// kernels.
    fn experts_mmq_ok(
        &self,
        segs: &[(GpuExpert<'_>, usize, usize)],
        ff: usize,
        width: usize,
    ) -> bool {
        let Some((g0, _, _)) = segs.first() else {
            return false;
        };
        let t = g0.mats.map(|m| m.ty);
        let blas = self.blas.lock().unwrap_or_else(|e| e.into_inner());
        !blas.exact
            && blas.mmq
            && quant::has_mmq(&self.k, t[0], width)
            && quant::has_mmq(&self.k, t[1], width)
            && quant::has_mmq(&self.k, t[2], ff)
            && segs.iter().all(|(g, _, _)| g.mats.map(|m| m.ty) == t)
    }

    /// The experts `segs` (expert, first row, rows), covering a contiguous range of rows of the
    /// gathered tokens, with the grouped MMQ kernels: gate and up products in two launches, the
    /// SwiGLU with its q8_1 quantization, the down products in one more; outputs to the same
    /// rows of `eo`. `xq`: the gathered tokens in q8_1. Check [`Self::experts_mmq_ok`] first.
    fn experts_mmq(
        &self,
        segs: &[(GpuExpert<'_>, usize, usize)],
        xq: &DeviceBuf,
        ff: usize,
        width: usize,
        eo: &mut DeviceBuf,
    ) -> Result<()> {
        let s = &self.stream;
        let lo = segs.iter().map(|x| x.1).min().unwrap_or(0);
        let hi = segs.iter().map(|x| x.1 + x.2).max().unwrap_or(0);
        let (ng, nr) = (segs.len(), hi - lo);
        if nr == 0 {
            return Ok(());
        }
        let t = segs[0].0.mats.map(|m| m.ty);
        let max_group = segs.iter().map(|x| x.2).max().unwrap_or(0);
        // [gate | up | down pointers, u64] [offsets, ng + 1] [absolute rows] [relative rows]
        let mut pack: Vec<u32> = Vec::with_capacity(6 * ng + ng + 1 + 2 * nr);
        for z in [0, 1, 2] {
            for (g, _, _) in segs {
                let p = g.mats[z].device_ptr(g.r0[z], s);
                pack.extend([p as u32, (p >> 32) as u32]);
            }
        }
        let o_off = pack.len();
        let mut acc = 0u32;
        pack.push(0);
        for (_, start, cnt) in segs {
            debug_assert_eq!(
                *start,
                lo + acc as usize,
                "segments are contiguous and in order"
            );
            acc += *cnt as u32;
            pack.push(acc);
        }
        let o_abs = pack.len();
        pack.extend(lo as u32..hi as u32);
        let o_rel = pack.len();
        pack.extend(0..nr as u32);
        let packed = self.upload_new(&pack)?;
        let pv = packed.raw();
        let ptrs = |z: usize| pv.slice(z * ng * 8..(z + 1) * ng * 8);
        let off = pv.slice(o_off * 4..(o_off + ng + 1) * 4);
        let abs = pv.slice(o_abs * 4..(o_abs + nr) * 4);
        let rel = pv.slice(o_rel * 4..(o_rel + nr) * 4);
        let mut gu = self.scratch(2 * nr * ff)?;
        {
            let gm = gu.raw_mut();
            let (mut gate, mut up) = gm.split_at_mut(nr * ff * 4);
            // SAFETY: the pointers address the gate/up matrices of the segments' experts
            // (`ff × width` rows from r0, types t[0]/t[1]), alive until the kernels have run
            // (VRAM weights, cache slots under the caller's lock, or streamed groups the caller
            // keeps until the next group); `off` has ng + 1 entries bounding `abs`/`rel` (nr
            // each); abs rows are rows of xq, rel rows of the nr-row outputs.
            unsafe {
                quant::mmq_grouped(
                    &self.k,
                    &mut gate,
                    t[0],
                    ff,
                    width,
                    ff,
                    &ptrs(0),
                    &xq.raw().slice(..),
                    &off,
                    &abs,
                    &rel,
                    ng,
                    max_group,
                    s,
                )?;
                quant::mmq_grouped(
                    &self.k,
                    &mut up,
                    t[1],
                    ff,
                    width,
                    ff,
                    &ptrs(1),
                    &xq.raw().slice(..),
                    &off,
                    &abs,
                    &rel,
                    ng,
                    max_group,
                    s,
                )?;
            }
        }
        let mut aq = self.pool.alloc(nr * ff / 32 * quant::Q8_1_BYTES, s)?;
        quant::swiglu_q8_1(
            &self.k,
            &mut aq.raw_mut().slice_mut(..),
            &gu.raw().slice(..),
            nr * ff,
            s,
        )?;
        // SAFETY: as above for the down matrices (`width × ff`, type t[2]); rel rows are rows of
        // aq, abs rows of eo (which holds at least hi rows of width).
        unsafe {
            quant::mmq_grouped(
                &self.k,
                &mut eo.raw_mut().slice_mut(..),
                t[2],
                width,
                ff,
                width,
                &ptrs(2),
                &aq.raw().slice(..),
                &off,
                &rel,
                &abs,
                ng,
                max_group,
                s,
            )
        }
    }

    /// Launches pre-packed grouped MMQ + SwiGLU + scatter-add chunks (`K2.1`) with ZERO H2D
    /// copies on `self.stream`, so the single H2D copy engine stays 100% dedicated to
    /// `upload_stream`'s `PrefillRing` transfers.
    ///
    /// # Safety
    /// Every matrix pointer baked into `packed` for `chunks` must remain valid and unmodified
    /// until the kernels queued here on `self.stream` finish.
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_scatter_chunks(
        &self,
        packed: &DeviceBuf,
        chunks: &[ScatterChunk],
        xq: &DeviceBuf,
        ff: usize,
        width: usize,
        y: &mut DeviceBuf,
    ) -> Result<()> {
        let s = &self.stream;
        let pv = packed.raw();
        for c in chunks {
            let ptrs = |z: usize| {
                let base = c.ptrs_off * 4 + z * c.ng * 8;
                pv.slice(base..base + c.ng * 8)
            };
            let off = pv.slice(c.off_off * 4..(c.off_off + c.ng + 1) * 4);
            let tok_v = pv.slice(c.tok_off * 4..(c.tok_off + c.nr) * 4);
            let rel_v = pv.slice(0..c.nr * 4);
            let wts_v = pv.slice(c.wts_off * 4..(c.wts_off + c.nr) * 4);

            let mut gu = self.scratch(2 * c.nr * ff)?;
            {
                let gm = gu.raw_mut();
                let (mut gate, mut up) = gm.split_at_mut(c.nr * ff * 4);
                // SAFETY: caller guarantees pointers in `packed` stay valid on `s`; `tok_v` holds
                // token indices `< n` indexing `xq`, `rel_v` holds `0..c.nr` indexing `gate`/`up`.
                unsafe {
                    quant::mmq_grouped(
                        &self.k,
                        &mut gate,
                        c.ty[0],
                        ff,
                        width,
                        ff,
                        &ptrs(0),
                        &xq.raw().slice(..),
                        &off,
                        &tok_v,
                        &rel_v,
                        c.ng,
                        c.max_group,
                        s,
                    )?;
                    quant::mmq_grouped(
                        &self.k,
                        &mut up,
                        c.ty[1],
                        ff,
                        width,
                        ff,
                        &ptrs(1),
                        &xq.raw().slice(..),
                        &off,
                        &tok_v,
                        &rel_v,
                        c.ng,
                        c.max_group,
                        s,
                    )?;
                }
            }
            let mut aq = self.pool.alloc(c.nr * ff / 32 * quant::Q8_1_BYTES, s)?;
            quant::swiglu_q8_1(
                &self.k,
                &mut aq.raw_mut().slice_mut(..),
                &gu.raw().slice(..),
                c.nr * ff,
                s,
            )?;
            drop(gu);
            let mut eo_grp = self.scratch(c.nr * width)?;
            // SAFETY: `ptrs(2)` addresses down matrices (`width × ff`), `rel_v` indexes `aq` and
            // `eo_grp` (`c.nr` rows).
            unsafe {
                quant::mmq_grouped(
                    &self.k,
                    &mut eo_grp.raw_mut().slice_mut(..),
                    c.ty[2],
                    width,
                    ff,
                    width,
                    &ptrs(2),
                    &aq.raw().slice(..),
                    &off,
                    &rel_v,
                    &rel_v,
                    c.ng,
                    c.max_group,
                    s,
                )?;
            }
            drop(aq);
            let f = self.f("moe_scatter_add")?;
            let (wu, tot) = (u32_of(width)?, (c.nr * width) as u64);
            let mut b = s.inner.launch_builder(&f);
            b.arg(y.raw_mut())
                .arg(eo_grp.raw())
                .arg(&tok_v)
                .arg(&wts_v)
                .arg(&wu)
                .arg(&tot);
            // SAFETY: matches `moe_scatter_add(float*, const float*, const uint*, const float*,
            // uint, u64)`; `y` holds `n × width`, `eo_grp` holds `c.nr × width`, `tok_v` holds
            // token indices `< n`, `wts_v` holds `c.nr` f32.
            unsafe { b.launch(self.k.grid_1d(c.nr * width)) }?;
        }
        Ok(())
    }

    /// RoPE positions (t, h, w, e) for tokens at `pos0 ..`: text uses (p, p, p, 0).
    fn positions(&self, pos0: usize, n: usize) -> Result<DeviceBuf> {
        let p: Vec<i32> = (pos0..pos0 + n)
            .flat_map(|p| [p as i32, p as i32, p as i32, 0])
            .collect();
        self.upload_new(&p)
    }

    /// Device address of the first byte of a cache's rows.
    fn kv_rows_dptr(&self, r: &KvRows) -> u64 {
        match r {
            KvRows::Device(d) => d.dptr(&self.stream),
            KvRows::Host(h) => h.dptr(),
            KvRows::Paged(p) => p.dptr(),
        }
    }

    fn grow_attention(&self, d: &QsaDims, st: &mut AttentionState, need: usize) -> Result<()> {
        if need <= st.cap {
            return Ok(());
        }
        // Paged rows: the pages for `need` rows, on demand; otherwise a copy into a buffer at
        // least twice as large (the whole context when it is known).
        let paged = matches!(st.k, KvRows::Paged(_));
        let mut cap = if paged {
            need
        } else {
            need.max(2 * st.cap).max(256)
        };
        if !paged && self.opts.max_ctx >= need {
            cap = cap.max(self.opts.max_ctx);
        }
        let cap = cap.next_multiple_of(d.kpool);
        let (kvd, ihd) = (d.kv_dim(), d.idx_head_dim);
        let (krb, vrb) = (
            kv_row_bytes(self.opts.cache_k, kvd)?,
            kv_row_bytes(self.opts.cache_v, kvd)?,
        );
        let s = &self.stream;
        let grown = |old: &DeviceBuf, rb: usize, rows: usize, keep: usize| {
            let mut b = self.pool.alloc_zeros::<u8>((rows * rb).max(4), s)?;
            if keep > 0 {
                b.copy_from(old, keep * rb, s)?;
            }
            Ok::<_, CudaError>(b)
        };
        let grown_kv = |old: &KvRows, rb: usize, rows: usize, keep: usize| {
            Ok::<_, CudaError>(match old {
                KvRows::Device(o) => KvRows::Device(grown(o, rb, rows, keep)?),
                KvRows::Paged(_) => unreachable!("paged rows are grown in place"),
                KvRows::Host(o) => {
                    let mut b = self.device.alloc_mapped(rows * rb)?;
                    if keep > 0 {
                        // Host copy: the queued writes to the old rows finish first.
                        s.synchronize()?;
                        b.as_mut_slice()?[..keep * rb].copy_from_slice(&o.as_slice()?[..keep * rb]);
                    }
                    KvRows::Host(b)
                }
            })
        };
        let blocks = st.len / d.kpool;
        if paged {
            let page = self.kv_page.expect("paged rows need a page size");
            for (rows, rb) in [(&mut st.k, krb), (&mut st.v, vrb)] {
                let KvRows::Paged(p) = rows else {
                    unreachable!("K and V rows are of the same kind")
                };
                if cap * rb > p.reserved() {
                    // Past the reserved range: a larger one, the rows copied (rare: the range
                    // covers the context from the start).
                    let bytes = (cap * rb).max(2 * p.reserved());
                    let mut np = PagedRows::reserve(&self.pool, &self.kv_paged_stats, page, bytes)?;
                    np.ensure(cap * rb)?;
                    if st.len > 0 {
                        // SAFETY: both ranges are mapped for ≥ len · rb bytes; the copy is
                        // ordered on the stream before the old range is dropped (its drop
                        // synchronizes the context).
                        let r = unsafe {
                            cudarc::driver::sys::cuMemcpyDtoDAsync_v2(
                                np.dptr(),
                                p.dptr(),
                                st.len * rb,
                                s.inner.cu_stream(),
                            )
                        };
                        if r != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                            return Err(CudaError::Kernel(format!("KV copy: {r:?}")));
                        }
                    }
                    *rows = KvRows::Paged(np);
                } else {
                    p.ensure(cap * rb)?;
                }
            }
        } else {
            st.k = grown_kv(&st.k, krb, cap, st.len)?;
            st.v = grown_kv(&st.v, vrb, cap, st.len)?;
            st.kvc = None; // sized for the old context (the rows it holds are still valid, few)
        }
        // Pooled indexer keys: by doubling (small).
        let pcap = st.pooled.bytes() / (4 * ihd);
        if cap / d.kpool > pcap {
            let rows = (cap / d.kpool).max(2 * pcap).max(64);
            st.pooled = grown(&st.pooled, 4 * ihd, rows, blocks)?;
        }
        st.cap = cap;
        Ok(())
    }

    /// `act[off .. off + len] = silu(gate) · up` over the same range.
    fn swiglu_rows(
        &self,
        act: &mut DeviceBuf,
        gate: &DeviceBuf,
        up: &DeviceBuf,
        off: usize,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        for b in [&*act, gate, up] {
            b.check_len::<f32>(off + len)?;
        }
        let f = self.k.function("basic", "swiglu_f32")?;
        let r = off * 4..(off + len) * 4;
        let n64 = len as u64;
        let mut av = act.raw_mut().slice_mut(r.clone());
        let (gv, uv) = (gate.raw().slice(r.clone()), up.raw().slice(r));
        let mut b = self.stream.inner.launch_builder(&f);
        b.arg(&mut av).arg(&gv).arg(&uv).arg(&n64);
        // SAFETY: matches `swiglu_f32(float*, const float*, const float*, u64)`; the three
        // views hold `len` f32 (checked above).
        unsafe { b.launch(self.k.grid_1d(len)) }?;
        Ok(())
    }

    /// Writes `n` f32 rows of `src` (kv_dim wide) into cache `dst` (type `ty`) from row `row`;
    /// rows in RAM are converted in VRAM, then copied.
    fn kv_store(
        &self,
        ty: GgmlType,
        dst: &mut KvRows,
        row: usize,
        src: &DeviceBuf,
        n: usize,
        kvd: usize,
    ) -> Result<()> {
        match dst {
            KvRows::Device(d) => self.kv_store_device(ty, d, row, src, n, kvd),
            KvRows::Paged(p) => {
                let rb = kv_row_bytes(ty, kvd)?;
                if (row + n) * rb > p.mapped() {
                    return Err(CudaError::Size {
                        need: (row + n) * rb,
                        have: p.mapped(),
                    });
                }
                // SAFETY: rows row .. row + n of the range are mapped (checked above).
                unsafe { self.kv_store_ptr(ty, p.dptr() + (row * rb) as u64, src, n, kvd) }?;
                p.set_used((row + n) * rb);
                Ok(())
            }
            KvRows::Host(h) => {
                let rb = kv_row_bytes(ty, kvd)?;
                let mut tmp = self.pool.alloc(n * rb, &self.stream)?;
                self.kv_store_device(ty, &mut tmp, 0, src, n, kvd)?;
                h.copy_from_device(row * rb, tmp.dptr(&self.stream), n * rb, &self.stream)
            }
        }
    }

    /// Device addresses of the K and V rows for an attention over `len` positions: the caches
    /// themselves, or for a batch of rows in RAM of at least `KV_WINDOW_MIN_BATCH` tokens their
    /// copy in the backend's window (VRAM, sized for the context; reused in stream order, so a
    /// later copy waits for the attention that reads the previous one).
    fn kv_pointers(
        &self,
        st: &AttentionState,
        krb: usize,
        vrb: usize,
        n: usize,
    ) -> Result<(u64, u64)> {
        let s = &self.stream;
        let (KvRows::Host(hk), KvRows::Host(hv)) = (&st.k, &st.v) else {
            let ptr = |r: &KvRows| match r {
                KvRows::Device(d) => d.dptr(s),
                KvRows::Host(h) => h.dptr(),
                KvRows::Paged(p) => p.dptr(),
            };
            return Ok((ptr(&st.k), ptr(&st.v)));
        };
        if n < KV_WINDOW_MIN_BATCH {
            return Ok((hk.dptr(), hv.dptr()));
        }
        let mut win = self.kv_window.lock().expect("kv window lock");
        let rows = st.len.max(self.opts.max_ctx);
        if win
            .as_ref()
            .is_none_or(|(k, v)| k.bytes() < st.len * krb || v.bytes() < st.len * vrb)
        {
            *win = None; // back to the pool before the larger pair is taken
            *win = Some((
                self.pool.alloc(rows * krb, s)?,
                self.pool.alloc(rows * vrb, s)?,
            ));
        }
        let (wk, wv) = win.as_ref().expect("allocated above");
        let (pk, pv) = (wk.dptr(s), wv.dptr(s));
        hk.copy_to_device(0, pk, st.len * krb, s)?;
        hv.copy_to_device(0, pv, st.len * vrb, s)?;
        Ok((pk, pv))
    }

    /// With the K/V rows in RAM and the block cache on: brings the blocks of the `n` tokens'
    /// kept cells into the layer's cache (`kvc_plan`, `kvc_copy`: no host synchronization) and
    /// returns its K and V addresses and the cells remapped to its rows. `None` when the cache
    /// is off or too small for the step (the cells are then read from RAM).
    #[allow(clippy::too_many_arguments)]
    fn kv_block_cache(
        &self,
        st: &mut AttentionState,
        kp: usize,
        cells: &DeviceBuf,
        counts: &DeviceBuf,
        stride: usize,
        n: usize,
        krb: usize,
        vrb: usize,
    ) -> Result<Option<(u64, u64, DeviceBuf)>> {
        const THREADS: usize = 1024;
        let (KvRows::Host(hk), KvRows::Host(hv)) = (&st.k, &st.v) else {
            return Ok(None);
        };
        let nblocks = st.cap / kp;
        let nslots = self.opts.kv_cache_blocks.min(nblocks);
        // Blocks a step may list: the token's own lists, each n_top blocks plus the
        // incomplete one (stride = n_top · kp + kp − 1 cells).
        let max_need = (n * (stride.div_ceil(kp) + 1)).min(nblocks);
        if nslots < max_need.max(THREADS) {
            return Ok(None);
        }
        let s = &self.stream;
        if st.kvc.is_none() {
            let z = |n: usize| self.pool.alloc_zeros::<u32>(n, s);
            st.kvc = Some(KvBlockCache {
                k: self.pool.alloc(nslots * kp * krb, s)?,
                v: self.pool.alloc(nslots * kp * vrb, s)?,
                slot_of: z(nblocks)?,
                seen: z(nblocks)?,
                block_of: z(nslots)?,
                filled: z(nslots)?,
                last_use: z(nslots)?,
                ctrl: z(2)?,
                nblocks,
                nslots,
            });
        }
        let c = st.kvc.as_mut().expect("made above");
        debug_assert!(c.nblocks == nblocks && c.nslots == nslots);
        let stats = {
            let mut g = lock(&self.kv_block_stats);
            if g.is_none() {
                *g = Some(self.pool.alloc_zeros::<u64>(2, s)?);
            }
            g.as_ref().expect("made above").dptr(s)
        };
        let mut remap = self.pool.alloc(n * stride * 4, s)?;
        let mut need = self.pool.alloc(2 * max_need * 4, s)?;
        let mut copies = self.pool.alloc(2 * max_need * 4, s)?;
        let mut ncopy = self.pool.alloc(4, s)?;
        let (nu, su, kpu, pe, nsu, mnu) = (
            u32_of(n)?,
            u32_of(stride)?,
            u32_of(kp)?,
            u32_of(st.len)?,
            u32_of(nslots)?,
            u32_of(max_need)?,
        );
        {
            let f = self.f("kvc_plan")?;
            let mut b = s.inner.launch_builder(&f);
            b.arg(remap.raw_mut())
                .arg(copies.raw_mut())
                .arg(ncopy.raw_mut());
            b.arg(c.slot_of.raw_mut())
                .arg(c.block_of.raw_mut())
                .arg(c.filled.raw_mut())
                .arg(c.last_use.raw_mut())
                .arg(c.seen.raw_mut())
                .arg(c.ctrl.raw_mut());
            b.arg(&stats)
                .arg(need.raw_mut())
                .arg(cells.raw())
                .arg(counts.raw());
            b.arg(&nu).arg(&su).arg(&kpu).arg(&pe).arg(&nsu).arg(&mnu);
            // SAFETY: matches `kvc_plan(int*, uint*, uint*, uint*×6, u64*, uint*, const int*,
            // const uint*, uint×6)`; remap and cells hold n × stride i32, counts n u32 (each ≤
            // stride), copies and need 2 · max_need u32, slot_of and seen nblocks, block_of,
            // filled, last_use nslots, ctrl 2 u32, stats 2 u64 (alive: owned by the backend);
            // every cell is < len ≤ nblocks · kp; a step lists at most max_need ≤ nslots blocks
            // and nslots ≥ the 1024 threads (checked above), as the kernel requires.
            unsafe { b.launch(grid2(1, 1, THREADS as u32, 0)) }?;
        }
        let (ck, cv) = (c.k.dptr(s), c.v.dptr(s));
        let (hkp, hvp) = (hk.dptr(), hv.dptr());
        let (krb64, vrb64) = (krb as u64, vrb as u64);
        {
            let f = self.f("kvc_copy")?;
            let mut b = s.inner.launch_builder(&f);
            b.arg(&ck).arg(&cv).arg(&hkp).arg(&hvp);
            b.arg(copies.raw())
                .arg(ncopy.raw())
                .arg(&kpu)
                .arg(&krb64)
                .arg(&vrb64);
            // SAFETY: matches `kvc_copy(u8*, u8*, const u8*, const u8*, const uint*, const uint*,
            // uint, u64, u64)`; block i < ncopy ≤ max_need copies block copies[2i] < nblocks of
            // the mapped rows (cap = nblocks · kp rows of krb / vrb bytes, alive in `st`) to slot
            // copies[2i + 1] < nslots of the cache (nslots · kp rows).
            unsafe { b.launch(grid2(max_need, 1, 128, 0)) }?;
        }
        Ok(Some((ck, cv, remap)))
    }

    /// [`Self::kv_store`] into VRAM rows.
    fn kv_store_device(
        &self,
        ty: GgmlType,
        dst: &mut DeviceBuf,
        row: usize,
        src: &DeviceBuf,
        n: usize,
        kvd: usize,
    ) -> Result<()> {
        let s = &self.stream;
        if ty == GgmlType::F32 {
            return dst.copy_f32_range(row * kvd, src, 0, n * kvd, s);
        }
        let rb = kv_row_bytes(ty, kvd)?;
        dst.check_len::<u8>((row + n) * rb)?;
        // SAFETY: the buffer holds rows ..= row + n (checked above).
        unsafe { self.kv_store_ptr(ty, dst.dptr(s) + (row * rb) as u64, src, n, kvd) }
    }

    /// `n` f32 rows of `src` as rows of type `ty` at device address `dst`.
    ///
    /// # Safety
    /// `dst` must address `n` writable rows of `kv_row_bytes(ty, kvd)` bytes, alive until the
    /// stream reaches the copy.
    unsafe fn kv_store_ptr(
        &self,
        ty: GgmlType,
        dst: u64,
        src: &DeviceBuf,
        n: usize,
        kvd: usize,
    ) -> Result<()> {
        let s = &self.stream;
        let rb = kv_row_bytes(ty, kvd)?;
        let total = n * kvd;
        src.check_len::<f32>(total)?;
        if ty == GgmlType::F32 {
            // SAFETY: dst holds n rows of 4·kvd bytes (contract), src n · kvd f32.
            let r = unsafe {
                cudarc::driver::sys::cuMemcpyDtoDAsync_v2(
                    dst,
                    src.dptr(s),
                    n * rb,
                    s.inner.cu_stream(),
                )
            };
            if r != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                return Err(CudaError::Kernel(format!("KV copy: {r:?}")));
            }
            return Ok(());
        }
        let name = match ty {
            GgmlType::F16 => "kv_store_f16",
            GgmlType::Q4_0 => "kv_store_q4_0",
            _ => "kv_store_q8_0",
        };
        let f = self.f(name)?;
        let t = total as u64;
        let mut b = s.inner.launch_builder(&f);
        b.arg(&dst).arg(src.raw()).arg(&t);
        // SAFETY: matches `kv_store_*(u8*, const float*, u64)` (a device pointer by value);
        // src holds n × kvd f32, dst n rows of `rb` bytes (the contract; kvd a multiple of 32,
        // checked by `kv_row_bytes`), so the q8_0 / q4_0 warps cover whole blocks.
        unsafe { b.launch(self.k.grid_1d(total)) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_delta_replay(
        &self,
        d: &DeltaNetDims,
        ssm_ptr: u64,
        out_ptr: u64,
        conv_ptr: u64,
        g_ptr: u64,
        beta_ptr: u64,
        prev_conv_ptr: u64,
        prev_g_ptr: u64,
        prev_beta_ptr: u64,
        n_prev: usize,
        n: usize,
        write_ssm: bool,
    ) -> Result<()> {
        let s = &self.stream;
        let f = self.f("dn_delta_replay")?;
        let (nk, nvu, hdu, chu, npu, nn, ws) = (
            u32_of(d.n_k_heads)?,
            u32_of(d.n_v_heads)?,
            u32_of(d.head_dim)?,
            u32_of(d.conv_channels())?,
            u32_of(n_prev)?,
            u32_of(n)?,
            u32::from(write_ssm),
        );
        let cfg = LaunchConfig {
            grid_dim: (d.n_v_heads as u32, d.head_dim.div_ceil(4) as u32, 1),
            block_dim: (32, 4, 1),
            shared_mem_bytes: 0,
        };
        let mut b = s.inner.launch_builder(&f);
        b.arg(&out_ptr)
            .arg(&ssm_ptr)
            .arg(&conv_ptr)
            .arg(&g_ptr)
            .arg(&beta_ptr)
            .arg(&prev_conv_ptr)
            .arg(&prev_g_ptr)
            .arg(&prev_beta_ptr)
            .arg(&nk)
            .arg(&nvu)
            .arg(&hdu)
            .arg(&chu)
            .arg(&npu)
            .arg(&nn)
            .arg(&ws);
        // SAFETY: matches `dn_delta_replay(float*, float*, const float*×6, uint×7)`.
        // `ssm_ptr` addresses `nv × hd²` f32; when `n > 0`, `out_ptr`, `conv_ptr`, `g_ptr`,
        // `beta_ptr` address `n × nv·hd`, `n × ch`, `n × nv`, `n × nv`; when `n_prev > 0`,
        // `prev_*` address the logged `n_prev` tokens. `hd` is a multiple of 32 up to 256.
        unsafe { b.launch(cfg) }?;
        Ok(())
    }

    /// Commits any lazily logged tokens in `s.snap` onto `s.ssm` (needed before reading/copying
    /// `s.ssm`, running the chunked WY path, or reallocating `s.snap`).
    fn flush_delta_pending(&self, s: &DeltaNetState) -> Result<()> {
        let p = s.pending.swap(0, Ordering::Relaxed);
        let u = s
            .snap
            .as_ref()
            .is_some_and(|sn| sn.uncommitted.swap(false, Ordering::Relaxed));
        let count = if u {
            s.snap
                .as_ref()
                .map_or(0, |sn| sn.n.swap(0, Ordering::Relaxed))
        } else {
            p
        };
        if count == 0 {
            return Ok(());
        }
        if let Some(sn) = s.snap.as_ref() {
            let st = &self.stream;
            self.launch_delta_replay(
                &sn.dims,
                s.ssm.dptr(st),
                NULL,
                NULL,
                NULL,
                NULL,
                sn.log_conv[sn.cur].dptr(st),
                sn.log_g[sn.cur].dptr(st),
                sn.log_beta[sn.cur].dptr(st),
                count,
                0,
                true,
            )?;
        }
        Ok(())
    }
}

/// Bytes of one KV cache row of `kvd` values of type `ty`.
fn kv_row_bytes(ty: GgmlType, kvd: usize) -> Result<usize> {
    match ty {
        GgmlType::F32 => Ok(4 * kvd),
        GgmlType::F16 => Ok(2 * kvd),
        GgmlType::Q8_0 if kvd % 32 == 0 => Ok(kvd / 32 * 34),
        GgmlType::Q4_0 if kvd % 32 == 0 => Ok(kvd / 32 * 18),
        _ => Err(invalid(format!(
            "KV cache type {ty} (kv dim {kvd}) not supported"
        ))),
    }
}

/// The tensor-core prefill attention (`qsa_flash_*`) over caches of types `k` / `v`, if built.
fn flash_name(k: GgmlType, v: GgmlType) -> Option<&'static str> {
    use GgmlType::{F16, F32, Q4_0, Q8_0};
    Some(match (k, v) {
        (F32, F32) => "qsa_flash_f32_f32",
        (F16, F16) => "qsa_flash_f16_f16",
        (Q8_0, Q8_0) => "qsa_flash_q8_0_q8_0",
        (F16, Q8_0) => "qsa_flash_f16_q8_0",
        (Q8_0, F16) => "qsa_flash_q8_0_f16",
        (Q4_0, Q4_0) => "qsa_flash_q4_0_q4_0",
        (Q8_0, Q4_0) => "qsa_flash_q8_0_q4_0",
        (F16, Q4_0) => "qsa_flash_f16_q4_0",
        (Q4_0, Q8_0) => "qsa_flash_q4_0_q8_0",
        (Q4_0, F16) => "qsa_flash_q4_0_f16",
        _ => return None,
    })
}

/// Batches from which the attention runs on `qsa_flash_*` (prefill).
const FLASH_MIN_BATCH: usize = 16;
/// Dynamic shared memory of `qsa_flash_*` (its layout in blocks.cu).
const FLASH_SMEM: usize =
    32 * 264 * 2 + 256 * 72 * 2 + 32 * 72 * 2 + 32 * 65 * 4 + 3 * 32 * 4 + 64 * 8;

/// Kernels of the attention over caches of types `k` / `v`: whole (one block per head and
/// token) and split over the cells (decode).
fn attend_names(k: GgmlType, v: GgmlType) -> Result<(&'static str, &'static str)> {
    use GgmlType::{F16, F32, Q4_0, Q8_0};
    Ok(match (k, v) {
        (F32, F32) => ("qsa_attend_f32_f32", "qsa_attend_part_f32_f32"),
        (F32, F16) => ("qsa_attend_f32_f16", "qsa_attend_part_f32_f16"),
        (F32, Q8_0) => ("qsa_attend_f32_q8_0", "qsa_attend_part_f32_q8_0"),
        (F16, F32) => ("qsa_attend_f16_f32", "qsa_attend_part_f16_f32"),
        (F16, F16) => ("qsa_attend_f16_f16", "qsa_attend_part_f16_f16"),
        (F16, Q8_0) => ("qsa_attend_f16_q8_0", "qsa_attend_part_f16_q8_0"),
        (Q8_0, F32) => ("qsa_attend_q8_0_f32", "qsa_attend_part_q8_0_f32"),
        (Q8_0, F16) => ("qsa_attend_q8_0_f16", "qsa_attend_part_q8_0_f16"),
        (Q8_0, Q8_0) => ("qsa_attend_q8_0_q8_0", "qsa_attend_part_q8_0_q8_0"),
        (Q4_0, Q4_0) => ("qsa_attend_q4_0_q4_0", "qsa_attend_part_q4_0_q4_0"),
        (Q8_0, Q4_0) => ("qsa_attend_q8_0_q4_0", "qsa_attend_part_q8_0_q4_0"),
        (F16, Q4_0) => ("qsa_attend_f16_q4_0", "qsa_attend_part_f16_q4_0"),
        (Q4_0, Q8_0) => ("qsa_attend_q4_0_q8_0", "qsa_attend_part_q4_0_q8_0"),
        (Q4_0, F16) => ("qsa_attend_q4_0_f16", "qsa_attend_part_q4_0_f16"),
        _ => return Err(invalid(format!("KV cache types {k}/{v} not supported"))),
    })
}

impl Backend for CudaBackend {
    type Error = CudaError;
    type Buffer = DeviceBuf;

    type Vector<'m> = DeviceBuf;
    type Matrix<'m> = QMatrix;
    type Embedding<'m> = QTensor<'m>;
    type HcMix<'m> = HcMixWeights;
    type DeltaNet<'m> = DeltaNetWeights;
    type Attention<'m> = AttentionWeights;
    type Moe<'m> = MoeWeights<'m>;
    type Engram<'m> = EngramWeights<'m>;
    type FusedMoe<'m> = ();

    type DeltaNetState = DeltaNetState;
    type AttentionState = AttentionState;
    type EngramState = EngramState;

    fn prepare_rows(&self, rows: usize) -> Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(cache) = &self.cache else {
            return Ok(());
        };
        // What the previous pass took beyond what stayed in use (its scratch), per pass size.
        let mut st = self.pool.refresh_limit()?;
        let peak = self.pool.take_window_peak();
        let prev = std::mem::replace(
            &mut self.pass_mark.lock().unwrap_or_else(|e| e.into_inner()).0,
            rows,
        );
        let scratch = peak.saturating_sub(st.in_use);
        if prev > LEND_MIN_ROWS {
            // Subtract the fixed `LEND_MARGIN` before dividing by `prev` so `rows * row_bytes +
            // LEND_MARGIN` does not double-count the fixed overhead on subsequent big passes.
            let per_row = scratch
                .saturating_sub(LEND_MARGIN)
                .div_ceil(prev)
                .max(LEND_BYTES_PER_ROW);
            self.row_bytes.store(per_row + per_row / 16, Relaxed);
        } else if prev > 0 {
            self.small_reserve[reserve_bucket(prev)].fetch_max(scratch, Relaxed);
        }
        let need = if rows > LEND_MIN_ROWS {
            rows * self.row_bytes.load(Relaxed) + LEND_MARGIN
        } else {
            let seen = self.small_reserve[reserve_bucket(rows)].load(Relaxed);
            // Unseen sizes: the per-row estimate of the big passes plus room for `stream_group`
            // (two prefill expert groups in flight) when entering prefill batches (`rows > 16`).
            let est = if rows > 16 {
                rows * self.row_bytes.load(Relaxed) + (48 << 20)
            } else {
                0
            };
            seen.max(est) + LEND_SMALL_MARGIN
        };
        let need = match (st.shared(), rows) {
            (false, _) => need,
            (true, ..=16) => need + SHARED_MARGIN,
            // Any prompt batch may set up the prefill ring, part of the big passes' margin.
            (true, _) => {
                need.max(rows * self.row_bytes.load(Relaxed) + LEND_MARGIN) + SHARED_MARGIN
            }
        };
        if rows <= LEND_MIN_ROWS {
            // Small pass: no probing (it runs every token). The pool's own room must hold its
            // scratch; admissions stop 64 MiB above that, so this rarely has to lend.
            if st.room() < need {
                // Memory freed on a stream may not be back at the driver yet.
                self.device.synchronize()?;
                st = self.pool.refresh_limit()?;
            }
            if st.room() < need {
                self.lend(&mut lock(cache), need)?;
            }
            return Ok(());
        }
        // Does `need` more bytes fit, next to the expert cache? Ask the allocator itself (pool
        // budget and driver, including memory the driver keeps for stream-ordered frees).
        let fits = || -> bool {
            let ok = self.pool.alloc(need, &self.stream).is_ok();
            self.pool.trim();
            ok
        };
        if !fits() {
            // Lend the pass the coldest slots (they come back through admissions), a few at a
            // time. Nothing queued may still read them.
            let mut c = lock(cache);
            c.drain_uploads();
            self.device.synchronize()?;
            let layers: Vec<usize> = (0..c.slots.len())
                .filter(|&l| !c.slots[l].is_empty())
                .collect();
            let mut lent = 0usize;
            // Four coldest slots of every layer between two checks.
            loop {
                let mut freed = 0usize;
                for &l in &layers {
                    for s in c.policy.evict_coldest(l, 4) {
                        c.slots[l][s as usize] = None;
                        freed += 1;
                    }
                }
                lent += freed;
                if freed == 0 {
                    break;
                }
                self.pool.trim();
                if fits() {
                    break;
                }
            }
            drop(c);
            self.lent_slots
                .fetch_add(lent as u64, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(())
    }

    fn make_room(&self, bytes: usize) -> Result<bool> {
        // Some other failure: more memory would not help.
        if !self.pool.take_short() {
            return Ok(false);
        }
        self.pool.trim();
        self.device.synchronize()?;
        if self.pool.refresh_limit()?.room() >= bytes {
            // The cached blocks just released were what was missing.
            return Ok(true);
        }
        match &self.cache {
            Some(cache) => Ok(self.lend(&mut lock(cache), bytes)? > 0),
            None => Ok(false),
        }
    }

    fn report(&self) -> rustico_backend::DeviceReport {
        let mib = |b: usize| b as f64;
        let p = self.pool.stats();
        let mut g = vec![
            ("vram_pool_budget_bytes".to_string(), mib(p.budget)),
            ("vram_pool_limit_bytes".to_string(), mib(p.limit)),
            (
                "expert_cache_slots_lent".to_string(),
                self.lent_slots.load(std::sync::atomic::Ordering::Relaxed) as f64,
            ),
            ("vram_pool_in_use_bytes".to_string(), mib(p.in_use)),
            ("vram_pool_peak_bytes".to_string(), mib(p.peak_in_use)),
            ("vram_pool_cached_bytes".to_string(), mib(p.cached)),
        ];
        let (pin, pin_peak) = crate::device::pinned_bytes();
        g.push(("host_pinned_bytes".into(), pin as f64));
        g.push(("host_pinned_peak_bytes".into(), pin_peak as f64));
        let mut heatmap = None;
        if let Some(c) = &self.cache {
            let c = lock(c);
            let s = c.stats();
            g.push(("expert_cache_hits".into(), s.hits as f64));
            g.push(("expert_cache_misses".into(), s.misses as f64));
            g.push(("expert_cache_hit_bytes".into(), s.hit_bytes as f64));
            g.push(("expert_cache_miss_bytes".into(), s.miss_bytes as f64));
            g.push(("expert_cache_uploads".into(), s.uploads as f64));
            g.push(("expert_cache_upload_bytes".into(), s.upload_bytes as f64));
            let (layers, experts, resident, score) = c.policy.snapshot();
            heatmap = Some(rustico_backend::Heatmap {
                layers,
                experts,
                resident,
                score,
            });
        }
        if let Some(k) = self.kv_paged_stats() {
            g.push(("kv_paged_mapped_bytes".into(), mib(k.mapped)));
            g.push(("kv_paged_used_bytes".into(), mib(k.used)));
            g.push(("kv_paged_peak_bytes".into(), mib(k.peak_mapped)));
        }
        rustico_backend::DeviceReport { gauges: g, heatmap }
    }

    fn name(&self) -> &str {
        "cuda"
    }

    // ---- buffers -------------------------------------------------------------------------------

    fn alloc(&self, len: usize) -> Result<DeviceBuf> {
        self.pool.alloc_zeros::<f32>(len.max(1), &self.stream)
    }

    fn upload(&self, src: &[f32], dst: &mut DeviceBuf) -> Result<()> {
        dst.upload(src, &self.stream)
    }

    fn download(&self, src: &DeviceBuf, dst: &mut [f32]) -> Result<()> {
        src.download(dst, &self.stream)
    }

    fn copy_rows(
        &self,
        src: &DeviceBuf,
        src_row: usize,
        dst: &mut DeviceBuf,
        dst_row: usize,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        dst.copy_f32_range(
            dst_row * width,
            src,
            src_row * width,
            rows * width,
            &self.stream,
        )
    }

    // ---- weights ------------------------------------------------------------------------------

    fn prepare_vector<'m>(&self, t: &QTensor<'m>) -> Result<DeviceBuf> {
        self.vector(t)
    }

    fn prepare_matrix<'m>(&self, t: &QTensor<'m>) -> Result<QMatrix> {
        self.matrix(t)
    }

    /// The token embedding stays in host memory (the model's mmap): one row per token is
    /// dequantized on the host and uploaded (D-025).
    fn prepare_embedding<'m>(&self, t: &QTensor<'m>) -> Result<QTensor<'m>> {
        if !rustico_quant::is_supported(t.ty) || t.n != 1 {
            return Err(invalid(format!(
                "{}: unsupported embedding {:?}",
                t.name, t.ty
            )));
        }
        Ok(*t)
    }

    fn prepare_hc_mix<'m>(&self, d: &HcDims, v: &HcMixViews<'m>) -> Result<HcMixWeights> {
        Ok(HcMixWeights {
            norm: self.vector(&v.norm)?,
            down: self.matrix(&v.down)?,
            up: self.matrix(&v.up)?,
            has_inject: v.has_inject(d),
        })
    }

    fn prepare_delta_net<'m>(
        &self,
        d: &DeltaNetDims,
        v: &DeltaNetViews<'m>,
    ) -> Result<DeltaNetWeights> {
        if d.head_dim % 32 != 0 || d.head_dim > 256 || d.conv_kernel > 8 || d.conv_kernel == 0 {
            return Err(invalid(format!(
                "DeltaNet kernels need head_dim a multiple of 32 up to 256 and conv kernel 1..=8, \
                 got {} and {}",
                d.head_dim, d.conv_kernel
            )));
        }
        Ok(DeltaNetWeights {
            qkvz: self.matrix(&v.qkvz)?,
            beta_alpha: self.matrix(&v.beta_alpha)?,
            conv1d: self.vector(&v.conv1d)?,
            dt_bias: self.vector(&v.dt_bias)?,
            a: self.vector(&v.a)?,
            norm: self.vector(&v.norm)?,
            out: self.matrix(&v.out)?,
        })
    }

    fn prepare_attention<'m>(&self, d: &QsaDims, v: &QsaViews<'m>) -> Result<AttentionWeights> {
        if d.n_head_kv == 0 || d.n_head % d.n_head_kv != 0 || d.kpool == 0 {
            return Err(invalid(format!(
                "sparse attention: {} heads over {} KV heads, kpool {}",
                d.n_head, d.n_head_kv, d.kpool
            )));
        }
        Ok(AttentionWeights {
            q: self.matrix(&v.q)?,
            k: self.matrix(&v.k)?,
            v: self.matrix(&v.v)?,
            q_norm: self.vector(&v.q_norm)?,
            k_norm: self.vector(&v.k_norm)?,
            o: self.matrix(&v.o)?,
            idx_q: self.matrix(&v.idx_q)?,
            idx_k: self.matrix(&v.idx_k)?,
            idx_q_norm: self.vector(&v.idx_q_norm)?,
            idx_k_norm: self.vector(&v.idx_k_norm)?,
        })
    }

    fn prepare_moe<'m>(&self, d: &MoeDims, v: &MoeViews<'m>) -> Result<MoeWeights<'m>> {
        let shared = match &v.shared {
            Some(s) => Some(SharedExpertWeights {
                up: self.matrix(&s.up)?,
                gate: self.matrix(&s.gate)?,
                down: self.matrix(&s.down)?,
                gate_inp: self.matrix(&s.gate_inp)?,
            }),
            None => None,
        };
        let routed = match self.opts.experts {
            ExpertPlacement::Vram => Routed::Vram {
                up: self.matrix(&v.up)?,
                gate: self.matrix(&v.gate)?,
                down: self.matrix(&v.down)?,
            },
            ExpertPlacement::Hybrid { slots_per_layer } => {
                let layer = layer_of(v.up.name)
                    .ok_or_else(|| invalid(format!("{}: no layer index", v.up.name)))?;
                let host = |t: &QTensor<'m>| -> Result<HostTensor<'m>> {
                    Ok(HostTensor {
                        ty: t.ty,
                        rows: t.rows,
                        cols: t.cols,
                        bytes: HostBytes::new(t.data(), self.opts.host)
                            .map_err(|e| invalid(format!("{}: {e}", t.name)))?,
                    })
                };
                let c = self.cache.as_ref().expect("hybrid backend has a cache");
                let mut cache_guard = lock(c);
                let h = HostExperts {
                    layer,
                    gate: host(&v.gate)?,
                    up: host(&v.up)?,
                    down: host(&v.down)?,
                    upload_fence: Some(cache_guard.upload_fence()),
                };
                h.view()
                    .check()
                    .map_err(|e| invalid(format!("{}: {e}", v.up.name)))?;
                let slots = slots_per_layer.min(d.n_expert);
                cache_guard.add_layer(&h, d.n_expert, slots);
                Routed::Host(h)
            }
        };
        Ok(MoeWeights {
            router: self.matrix(&v.router)?,
            routed,
            ff: v.up.rows,
            shared,
        })
    }

    fn prepare_engram<'m>(
        &self,
        p: &EngramParams,
        v: &EngramViews<'m>,
    ) -> Result<EngramWeights<'m>> {
        if p.history() > 64 {
            return Err(invalid(format!("Engram conv history {} > 64", p.history())));
        }
        let t = &v.table;
        let data = t.data();
        Ok(EngramWeights {
            rows: Mutex::new(rustico_cpu::engram::EngramRows::new(
                t.ty,
                t.cols,
                &data[..t.rows * t.row_bytes()],
                self.opts.engram_cache,
            )),
            key: self.matrix(&v.key)?,
            value: self.matrix(&v.value)?,
            norm_key: self.vector(&v.norm_key)?,
            norm_query: self.vector(&v.norm_query)?,
            norm_conv: self.vector(&v.norm_conv)?,
            conv1d: self.vector(&v.conv1d)?,
        })
    }

    // ---- per-sequence state -------------------------------------------------------------------

    fn new_delta_net_state(&self, d: &DeltaNetDims) -> Result<DeltaNetState> {
        let s = &self.stream;
        let conv_len = d.conv_channels() * (d.conv_kernel - 1);
        Ok(DeltaNetState {
            conv: self.pool.alloc_zeros::<f32>(conv_len.max(1), s)?,
            ssm: self
                .pool
                .alloc_zeros::<f32>(d.n_v_heads * d.head_dim * d.head_dim, s)?,
            conv_len,
            capture: false,
            pending: AtomicUsize::new(0),
            snap: None,
        })
    }

    fn new_attention_state(&self, d: &QsaDims) -> Result<AttentionState> {
        let z = || self.pool.alloc_zeros::<f32>(1, &self.stream);
        // The context's rows when known (the slot's), else a first range grown on demand.
        let rows = if self.opts.max_ctx > 0 {
            self.opts.max_ctx
        } else {
            KV_RESERVE_ROWS
        };
        let kv = |ty: GgmlType| -> Result<KvRows> {
            Ok(if self.opts.kv_host {
                KvRows::Host(self.device.alloc_mapped(4)?)
            } else if let Some(page) = self.kv_page {
                let rb = kv_row_bytes(ty, d.kv_dim())?;
                KvRows::Paged(PagedRows::reserve(
                    &self.pool,
                    &self.kv_paged_stats,
                    page,
                    rows * rb,
                )?)
            } else {
                KvRows::Device(z()?)
            })
        };
        let tail_cap = IDX_TAIL_MIN_ROWS.max(2 * d.kpool).div_ceil(d.kpool) * d.kpool;
        Ok(AttentionState {
            k: kv(self.opts.cache_k)?,
            v: kv(self.opts.cache_v)?,
            idx_raw: self
                .pool
                .alloc_zeros::<f32>(d.kpool * d.idx_head_dim, &self.stream)?,
            idx_tail: self
                .pool
                .alloc_zeros::<f32>(tail_cap * d.idx_head_dim, &self.stream)?,
            idx_tail_cap: tail_cap,
            idx_tail_lo: 0,
            pooled: z()?,
            kvc: None,
            cap: 0,
            len: 0,
            rope_ext: None,
        })
    }

    fn set_rope_positions(&self, st: &mut AttentionState, pos: Option<Vec<i32>>) -> Result<()> {
        st.rope_ext = pos;
        Ok(())
    }

    fn new_engram_state(&self, p: &EngramParams) -> Result<EngramState> {
        let conv_len = p.width() * p.history();
        Ok(EngramState {
            prev: vec![None; p.ngram_size - 1],
            conv: self
                .pool
                .alloc_zeros::<f32>(conv_len.max(1), &self.stream)?,
            conv_len,
            capture: false,
            snap: None,
        })
    }

    fn save_delta_net(&self, s: &DeltaNetState) -> Result<Vec<f32>> {
        self.flush_delta_pending(s)?;
        let nc = s.conv.len_of::<f32>();
        let mut out = vec![0.0f32; nc + s.ssm.len_of::<f32>()];
        s.conv.download(&mut out[..nc], &self.stream)?;
        s.ssm.download(&mut out[nc..], &self.stream)?;
        Ok(out)
    }

    fn load_delta_net(&self, s: &mut DeltaNetState, data: &[f32]) -> Result<()> {
        let nc = s.conv.len_of::<f32>();
        let total = nc + s.ssm.len_of::<f32>();
        if data.len() != total {
            return Err(invalid(format!(
                "load_delta_net: {} f32 for a state of {total}",
                data.len()
            )));
        }
        s.pending.store(0, Ordering::Relaxed);
        if let Some(sn) = s.snap.as_ref() {
            sn.n.store(0, Ordering::Relaxed);
            sn.uncommitted.store(false, Ordering::Relaxed);
        }
        s.conv.upload(&data[..nc], &self.stream)?;
        s.ssm.upload(&data[nc..], &self.stream)
    }

    fn copy_delta_net(&self, dst: &mut DeltaNetState, src: &DeltaNetState) -> Result<()> {
        if dst.conv.bytes() != src.conv.bytes() || dst.ssm.bytes() != src.ssm.bytes() {
            return Err(invalid("copy_delta_net: states of other dims"));
        }
        self.flush_delta_pending(src)?;
        dst.pending.store(0, Ordering::Relaxed);
        if let Some(sn) = dst.snap.as_ref() {
            sn.n.store(0, Ordering::Relaxed);
            sn.uncommitted.store(false, Ordering::Relaxed);
        }
        dst.conv
            .copy_from(&src.conv, src.conv.bytes(), &self.stream)?;
        dst.ssm.copy_from(&src.ssm, src.ssm.bytes(), &self.stream)
    }

    fn snapshots_supported(&self) -> bool {
        true
    }

    fn delta_net_capture(&self, s: &mut DeltaNetState, on: bool) -> Result<()> {
        if !on
            && s.capture
            && let Some(sn) = s.snap.as_ref()
            && sn.uncommitted.swap(false, Ordering::Relaxed)
        {
            // Full accept (`spec_commit`): defer advancing `ssm` by `sn.n` tokens to the next pass.
            s.pending
                .store(sn.n.load(Ordering::Relaxed), Ordering::Relaxed);
        }
        s.capture = on;
        Ok(())
    }

    fn delta_net_restore(&self, s: &mut DeltaNetState, j: usize) -> Result<bool> {
        let Some(sn) = s
            .snap
            .as_ref()
            .filter(|sn| j < sn.n.load(Ordering::Relaxed))
        else {
            return Ok(false);
        };
        if s.conv_len > 0 {
            s.conv
                .copy_f32_range(0, &sn.conv, j * s.conv_len, s.conv_len, &self.stream)?;
        }
        // `s.ssm` is still at the pre-pass state; replay tokens `0..=j` lazily on the next step.
        s.pending.store(j + 1, Ordering::Relaxed);
        sn.uncommitted.store(false, Ordering::Relaxed);
        Ok(true)
    }

    fn engram_capture(&self, s: &mut EngramState, on: bool) -> Result<()> {
        s.capture = on;
        Ok(())
    }

    fn engram_restore(&self, s: &mut EngramState, j: usize) -> Result<bool> {
        let Some(sn) = s.snap.as_ref().filter(|sn| j < sn.prev.len()) else {
            return Ok(false);
        };
        if s.conv_len > 0 {
            s.conv
                .copy_f32_range(0, &sn.conv, j * s.conv_len, s.conv_len, &self.stream)?;
        }
        s.prev.clone_from(&sn.prev[j]);
        Ok(true)
    }

    fn truncate_attention(&self, d: &QsaDims, s: &mut AttentionState, len: usize) -> Result<bool> {
        if len > s.len {
            return Ok(false);
        }
        let kp = d.kpool;
        let tail = len % kp;
        let b_start = len - tail;
        if tail > 0 {
            if b_start < s.idx_tail_lo {
                return Ok(false);
            }
            let ihd = d.idx_head_dim;
            let slot = b_start % s.idx_tail_cap;
            s.idx_raw
                .copy_f32_range(0, &s.idx_tail, slot * ihd, tail * ihd, &self.stream)?;
        }
        s.len = len;
        if s.idx_tail_lo > len {
            s.idx_tail_lo = len;
        }
        s.kvc = None;
        Ok(true)
    }

    fn mark_attention(&self, d: &QsaDims, s: &AttentionState) -> Result<AttentionMark> {
        let mut raw = vec![0.0f32; (s.len % d.kpool) * d.idx_head_dim];
        if !raw.is_empty() {
            s.idx_raw.download(&mut raw, &self.stream)?;
        }
        Ok(AttentionMark { len: s.len, raw })
    }

    fn rewind_attention(
        &self,
        d: &QsaDims,
        s: &mut AttentionState,
        m: &AttentionMark,
    ) -> Result<()> {
        if m.len > s.len || m.raw.len() != (m.len % d.kpool) * d.idx_head_dim {
            return Err(invalid(format!(
                "rewind_attention: mark at {} ({} raw f32) for a cache of {}",
                m.len,
                m.raw.len(),
                s.len
            )));
        }
        let tail = m.len % d.kpool;
        let b_start = m.len - tail;
        if !m.raw.is_empty() {
            s.idx_raw.upload(&m.raw, &self.stream)?;
            let slot = b_start % s.idx_tail_cap;
            s.idx_tail.copy_f32_range(
                slot * d.idx_head_dim,
                &s.idx_raw,
                0,
                tail * d.idx_head_dim,
                &self.stream,
            )?;
        }
        s.len = m.len;
        if b_start < s.idx_tail_lo || s.idx_tail_lo > m.len {
            s.idx_tail_lo = b_start;
        }
        // The decode block cache may hold copies of rows that will be written again.
        s.kvc = None;
        Ok(())
    }

    fn export_attention(
        &self,
        d: &QsaDims,
        s: &AttentionState,
        from: usize,
        to: usize,
    ) -> Result<Vec<u8>> {
        let (kvd, ihd, kp) = (d.kv_dim(), d.idx_head_dim, d.kpool);
        if from > to || from % kp != 0 || to > s.len || (to % kp != 0 && to != s.len) {
            return Err(invalid(format!(
                "export_attention: rows {from}..{to} (kpool {kp}) of a cache of {}",
                s.len
            )));
        }
        let (krb, vrb) = (
            kv_row_bytes(self.opts.cache_k, kvd)?,
            kv_row_bytes(self.opts.cache_v, kvd)?,
        );
        let (rows, blocks, tail) = (to - from, to / kp - from / kp, to % kp);
        let (kn, vn, pn, rn) = (rows * krb, rows * vrb, blocks * ihd * 4, tail * ihd * 4);
        let mut out = vec![0u8; kn + vn + pn + rn + 4];
        let (ko, rest) = out.split_at_mut(kn);
        let (vo, rest) = rest.split_at_mut(vn);
        let (po, rest) = rest.split_at_mut(pn);
        let (ro, to_tail) = rest.split_at_mut(rn);
        to_tail.copy_from_slice(&(tail as u32).to_le_bytes());
        // Queued writes to the rows finish first; the copies below are ordered after them.
        for (dst, base, off) in [
            (ko, self.kv_rows_dptr(&s.k), from * krb),
            (vo, self.kv_rows_dptr(&s.v), from * vrb),
            (po, s.pooled.dptr(&self.stream), from / kp * ihd * 4),
            (ro, s.idx_raw.dptr(&self.stream), 0),
        ] {
            if dst.is_empty() {
                continue;
            }
            // SAFETY: the source range lies inside the cache (`to` ≤ len, rows allocated up to
            // `cap`; pooled keys exist for every complete block; `idx_raw` holds the tail's
            // raw keys); the destination is a host slice of the same length; the stream is
            // synchronized below before it is read.
            unsafe {
                cudarc::driver::result::memcpy_dtoh_async(
                    dst,
                    base + off as u64,
                    self.stream.inner.cu_stream(),
                )?
            };
        }
        self.stream.synchronize()?;
        Ok(out)
    }

    fn import_attention(
        &self,
        d: &QsaDims,
        s: &mut AttentionState,
        from: usize,
        data: &[u8],
    ) -> Result<()> {
        let (kvd, ihd, kp) = (d.kv_dim(), d.idx_head_dim, d.kpool);
        let (krb, vrb) = (
            kv_row_bytes(self.opts.cache_k, kvd)?,
            kv_row_bytes(self.opts.cache_v, kvd)?,
        );
        let bad = || {
            invalid(format!(
                "import_attention: {} bytes at {from} into a cache of {}",
                data.len(),
                s.len
            ))
        };
        let (body, t) = data.split_last_chunk::<4>().ok_or_else(bad)?;
        let tail = u32::from_le_bytes(*t) as usize;
        let block_bytes = kp * (krb + vrb) + ihd * 4;
        let tail_bytes = tail * (krb + vrb) + tail * ihd * 4;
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
        if rows == 0 {
            return Ok(());
        }
        self.grow_attention(d, s, from + rows)?;
        let (kb, rest) = body.split_at(rows * krb);
        let (vb, rest) = rest.split_at(rows * vrb);
        let (pb, rb) = rest.split_at(blocks * ihd * 4);
        let pooled = s.pooled.dptr(&self.stream);
        let raw = s.idx_raw.dptr(&self.stream);
        for (src, base, off) in [
            (kb, self.kv_rows_dptr(&s.k), from * krb),
            (vb, self.kv_rows_dptr(&s.v), from * vrb),
            (pb, pooled, from / kp * ihd * 4),
            (rb, raw, 0),
        ] {
            if src.is_empty() {
                continue;
            }
            // SAFETY: `grow_attention` made room for `from + rows` rows and the pooled keys of
            // `blocks` more blocks, so the destination range is allocated (`idx_raw` holds
            // `kpool` rows); `src` is pageable host memory, copied synchronously by the driver.
            unsafe {
                cudarc::driver::result::memcpy_htod_async(
                    base + off as u64,
                    src,
                    self.stream.inner.cu_stream(),
                )?
            };
        }
        if let KvRows::Paged(p) = &mut s.k {
            p.set_used((from + rows) * krb);
        }
        if let KvRows::Paged(p) = &mut s.v {
            p.set_used((from + rows) * vrb);
        }
        self.stream.synchronize()?;
        s.len = from + rows;
        let b_start = s.len - tail;
        if tail > 0 {
            let slot = b_start % s.idx_tail_cap;
            s.idx_tail
                .copy_f32_range(slot * ihd, &s.idx_raw, 0, tail * ihd, &self.stream)?;
        }
        s.idx_tail_lo = b_start;
        s.kvc = None;
        Ok(())
    }

    fn save_engram(&self, s: &EngramState) -> Result<EngramMark> {
        let mut conv = vec![0.0f32; s.conv.len_of::<f32>()];
        s.conv.download(&mut conv, &self.stream)?;
        Ok(EngramMark {
            prev: s.prev.clone(),
            conv,
        })
    }

    fn load_engram(&self, s: &mut EngramState, m: &EngramMark) -> Result<()> {
        if m.prev.len() != s.prev.len() || m.conv.len() != s.conv.len_of::<f32>() {
            return Err(invalid("load_engram: mark of another Engram shape"));
        }
        s.prev.clone_from(&m.prev);
        if let Some(sn) = s.snap.as_mut() {
            sn.prev.clear();
        }
        s.conv.upload(&m.conv, &self.stream)
    }

    fn steer_rows(
        &self,
        buf: &mut DeviceBuf,
        dir: &DeviceBuf,
        scale: f32,
        mode: u32,
        n_rows: usize,
        n_embd: usize,
    ) -> Result<()> {
        if scale == 0.0 || n_rows == 0 || n_embd == 0 {
            return Ok(());
        }
        let f = self.k.function("nemochonk", "nc_steer_rows")?;
        let buf_ptr = buf.dptr(&self.stream);
        let dir_ptr = dir.dptr(&self.stream);
        let scale_bits = scale.to_bits();
        let e = n_embd as u32;
        let mut launch = self.stream.inner.launch_builder(&f);
        launch
            .arg(&buf_ptr)
            .arg(&dir_ptr)
            .arg(&scale_bits)
            .arg(&mode)
            .arg(&e);
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (n_rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `buf` holds at least `n_rows * n_embd` f32s and `dir` holds `n_embd` f32s.
        unsafe { launch.launch(cfg) }
            .map_err(|err| CudaError::Kernel(format!("steer_rows: {err:?}")))?;
        Ok(())
    }

    // ---- ops ----------------------------------------------------------------------------------

    fn embed(&self, w: &QTensor<'_>, tokens: &[u32], out: &mut DeviceBuf) -> Result<()> {
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= w.rows) {
            return Err(invalid(format!("embed: token {t} ≥ {} rows", w.rows)));
        }
        if tokens.is_empty() {
            return Ok(());
        }
        let (rb, cols) = (w.row_bytes(), w.cols);
        let mut rows = vec![0.0f32; tokens.len() * cols];
        for (&t, row) in tokens.iter().zip(rows.chunks_mut(cols)) {
            let t = t as usize;
            rustico_quant::dequantize(w.ty, &w.data()[t * rb..(t + 1) * rb], row)
                .map_err(|e| invalid(format!("{}: {e}", w.name)))?;
        }
        out.check_len::<f32>(rows.len())?;
        out.upload(&rows, &self.stream)
    }

    fn matmul(&self, w: &QMatrix, x: &DeviceBuf, y: &mut DeviceBuf, n: usize) -> Result<()> {
        self.mm(w, x, y, n)
    }

    fn matmul_draft_top_k(
        &self,
        w: &QMatrix,
        x: &DeviceBuf,
        logits: &mut DeviceBuf,
        rows: usize,
        cols: usize,
        k: usize,
        special_base: Option<u32>,
        out: &mut [Vec<(u32, f32)>],
    ) -> Result<()> {
        let rows = rows.min(out.len());
        if rows == 0 || cols == 0 || k == 0 {
            for o in out.iter_mut().take(rows) {
                o.clear();
            }
            return Ok(());
        }
        // `RUSTICO_MTP_DRAFT_VOCAB`:
        //   - unset: default 65536 (first 65k BPE tokens + 128 special tokens around
        //     `special_base`; cuts Q6_K lm_head time ~3.8× with 0 extra VRAM while preserving
        //     70%+ MTP acceptance; target verify always scores the full vocab)
        //   - <= 0: disable sub-vocab restriction and fall back to exact full-vocab `matmul_top_k`
        static DRAFT_VOCAB: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
        let draft_vocab = *DRAFT_VOCAB.get_or_init(|| {
            std::env::var("RUSTICO_MTP_DRAFT_VOCAB")
                .ok()
                .and_then(|s| s.parse::<i64>().ok())
                .unwrap_or(65_536)
        });
        if draft_vocab > 0
            && rows == 1
            && w.rows == cols
            && (draft_vocab as usize) < cols
            && logits.bytes() >= cols * 4
        {
            let dt = (draft_vocab as usize).min(cols);
            let (s0, sn) = match special_base {
                Some(sb) => {
                    let sb = sb as usize;
                    let s0 = sb.max(dt);
                    let sn = (sb + 128).min(cols).saturating_sub(s0);
                    (s0, sn)
                }
                None => (0, 0),
            };
            let total = dt + sn;
            let xq = self.maybe_quantize_q8(x, 1, w.cols)?;
            {
                let mut blas = lock(&self.blas);
                let mut y0 = logits.raw_mut().slice_mut(0..dt * 4);
                let xv = x.raw().slice(0..w.cols * 4);
                match &xq {
                    Some(q) => quant::matmul_view_q8(
                        &self.k,
                        &mut blas,
                        &mut y0,
                        &w.sub(0, dt),
                        &xv,
                        &q.raw().slice(..),
                        1,
                        &self.stream,
                    )?,
                    None => quant::matmul_view(
                        &self.k,
                        &mut blas,
                        &mut y0,
                        &w.sub(0, dt),
                        &xv,
                        1,
                        &self.stream,
                    )?,
                }
                if sn > 0 {
                    let mut ys = logits.raw_mut().slice_mut(dt * 4..total * 4);
                    match &xq {
                        Some(q) => quant::matmul_view_q8(
                            &self.k,
                            &mut blas,
                            &mut ys,
                            &w.sub(s0, sn),
                            &xv,
                            &q.raw().slice(..),
                            1,
                            &self.stream,
                        )?,
                        None => quant::matmul_view(
                            &self.k,
                            &mut blas,
                            &mut ys,
                            &w.sub(s0, sn),
                            &xv,
                            1,
                            &self.stream,
                        )?,
                    }
                }
            }
            self.top_k_rows(logits, 1, total, k, out)?;
            if sn > 0 {
                let dt_u32 = dt as u32;
                let s0_u32 = s0 as u32;
                for (id, _) in &mut out[0] {
                    if *id >= dt_u32 {
                        *id = s0_u32 + (*id - dt_u32);
                    }
                }
            }
            return Ok(());
        }
        self.matmul_top_k(w, x, logits, rows, cols, k, out)
    }

    fn top_k_rows(
        &self,
        x: &DeviceBuf,
        rows: usize,
        cols: usize,
        k: usize,
        out: &mut [Vec<(u32, f32)>],
    ) -> Result<()> {
        let rows = rows.min(out.len());
        if rows == 0 || cols == 0 || k == 0 {
            for o in out.iter_mut().take(rows) {
                o.clear();
            }
            return Ok(());
        }
        let k_eff = k.min(cols);
        let s = &self.stream;
        if k_eff == 1 {
            let parts = cols.div_ceil(4096).clamp(1, 128);
            let mut part_idx = self.pool.alloc(rows * parts * 4, s)?;
            let mut part_val = self.pool.alloc(rows * parts * 4, s)?;
            let mut out_u32 = self.pool.alloc(2 * rows * 4, s)?;
            ops::argmax_rows(
                &self.k,
                x,
                rows,
                cols,
                &mut part_idx,
                &mut part_val,
                &mut out_u32,
                s,
            )?;
            let mut host = vec![0u32; 2 * rows];
            out_u32.download(&mut host, s)?;
            for (r, o) in out.iter_mut().take(rows).enumerate() {
                let idx = host[2 * r];
                let val = f32::from_bits(host[2 * r + 1]);
                o.clear();
                if idx != u32::MAX {
                    o.push((idx, val));
                }
            }
            return Ok(());
        }
        let parts = cols.div_ceil(4096).max(1);
        if k_eff <= 64 && parts * k_eff <= 4096 {
            let n_cand = parts * k_eff;
            let mut part_idx = self.pool.alloc(rows * n_cand * 4, s)?;
            let mut part_val = self.pool.alloc(rows * n_cand * 4, s)?;
            let mut out_u32 = self.pool.alloc(2 * rows * k_eff * 4, s)?;
            ops::topk_rows(
                &self.k,
                x,
                rows,
                cols,
                k_eff,
                &mut part_idx,
                &mut part_val,
                &mut out_u32,
                s,
            )?;
            let mut host = vec![0u32; 2 * rows * k_eff];
            out_u32.download(&mut host, s)?;
            for (r, o) in out.iter_mut().take(rows).enumerate() {
                o.clear();
                o.reserve(k_eff);
                let base = r * k_eff;
                for t in 0..k_eff {
                    let idx = host[2 * (base + t)];
                    if idx == u32::MAX {
                        break;
                    }
                    let val = f32::from_bits(host[2 * (base + t) + 1]);
                    o.push((idx, val));
                }
            }
            return Ok(());
        }
        let mut v = vec![0.0f32; rows * cols];
        self.download(x, &mut v)?;
        for (o, row) in out.iter_mut().zip(v.chunks(cols)).take(rows) {
            *o = host::top_k(row, k_eff);
        }
        Ok(())
    }

    fn rms_norm(
        &self,
        w: &DeviceBuf,
        eps: f32,
        x: &DeviceBuf,
        y: &mut DeviceBuf,
        rows: usize,
    ) -> Result<()> {
        let k = w.len_of::<f32>();
        ops::rms_norm_f32(&self.k, y, x, Some((w, 1)), k, rows, eps, &self.stream)
    }

    fn hc_init(&self, d: &HcDims, x: &DeviceBuf, res: &mut DeviceBuf, n: usize) -> Result<()> {
        let total = n * d.width();
        x.check_len::<f32>(n * d.n_embd)?;
        res.check_len::<f32>(total)?;
        if total == 0 {
            return Ok(());
        }
        let f = self.f("hc_repeat")?;
        let (ne, c, tot) = (u32_of(d.n_embd)?, u32_of(d.count)?, total as u64);
        let mut b = self.stream.inner.launch_builder(&f);
        b.arg(res.raw_mut()).arg(x.raw()).arg(&ne).arg(&c).arg(&tot);
        // SAFETY: matches `hc_repeat(float*, const float*, uint, uint, u64)`; `res` holds
        // `n × count × n_embd` f32 and `x` `n × n_embd` (checked).
        unsafe { b.launch(self.k.grid_1d(total)) }?;
        Ok(())
    }

    fn hc_concat(
        &self,
        d: &HcDims,
        e: &DeviceBuf,
        h: &DeviceBuf,
        out: &mut DeviceBuf,
        n: usize,
    ) -> Result<()> {
        let total = n * d.count * 2 * d.n_embd;
        e.check_len::<f32>(n * d.n_embd)?;
        h.check_len::<f32>(n * d.width())?;
        out.check_len::<f32>(total)?;
        if total == 0 {
            return Ok(());
        }
        let f = self.f("hc_concat")?;
        let (ne, c, tot) = (u32_of(d.n_embd)?, u32_of(d.count)?, total as u64);
        let mut b = self.stream.inner.launch_builder(&f);
        b.arg(out.raw_mut())
            .arg(e.raw())
            .arg(h.raw())
            .arg(&ne)
            .arg(&c)
            .arg(&tot);
        // SAFETY: matches `hc_concat(float*, const float*, const float*, uint, uint, u64)`;
        // `out` holds `n × count × 2·n_embd` f32, `e` `n × n_embd`, `h` `n × count × n_embd`
        // (checked).
        unsafe { b.launch(self.k.grid_1d(total)) }?;
        Ok(())
    }

    fn hc_mix(
        &self,
        d: &HcDims,
        w: &HcMixWeights,
        res: &DeviceBuf,
        y: &mut DeviceBuf,
        inject: Option<&mut DeviceBuf>,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let s = &self.stream;
        res.check_len::<f32>(n * d.width())?;
        y.check_len::<f32>(n * d.n_embd)?;
        if inject.is_some() && !w.has_inject {
            return Err(invalid("hc_mix: mixer has no inject rows"));
        }
        let mut xn = self.scratch(n * d.width())?;
        let norm = Some((&w.norm, d.count));
        ops::rms_norm_f32(&self.k, &mut xn, res, norm, d.n_embd, n * d.count, d.eps, s)?;
        self.hc_mix_tail(d, w, &xn, y, inject, n)
    }

    fn hc_combine_mix(
        &self,
        d: &HcDims,
        w: &HcMixWeights,
        res: &mut DeviceBuf,
        out: &DeviceBuf,
        inject: &mut DeviceBuf,
        y: &mut DeviceBuf,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let s = &self.stream;
        res.check_len::<f32>(n * d.width())?;
        out.check_len::<f32>(n * d.n_embd)?;
        inject.check_len::<f32>(n * d.count)?;
        y.check_len::<f32>(n * d.n_embd)?;
        if !w.has_inject {
            return Err(invalid("hc_combine_mix: mixer has no inject rows"));
        }
        let mut xn = self.scratch(n * d.width())?;
        {
            let f = self.f("hc_combine_rms_norm")?;
            let (neu, cu) = (u32_of(d.n_embd)?, u32_of(d.count)?);
            let mut b = s.inner.launch_builder(&f);
            b.arg(xn.raw_mut())
                .arg(res.raw_mut())
                .arg(out.raw())
                .arg(inject.raw())
                .arg(w.norm.raw())
                .arg(&neu)
                .arg(&cu)
                .arg(&d.eps);
            // SAFETY: matches `hc_combine_rms_norm(float*, float*, const float*×3, uint×2, float)`;
            // `res` and `xn` hold `n × count × n_embd`, `out` `n × n_embd`, `inject` `n × count`,
            // `w.norm` `count × n_embd` f32.
            unsafe { b.launch(grid2(d.count, n, row_threads(d.n_embd), 0)) }?;
        }
        self.hc_mix_tail(d, w, &xn, y, Some(inject), n)
    }

    fn hc_combine(
        &self,
        d: &HcDims,
        res: &mut DeviceBuf,
        out: &DeviceBuf,
        inject: &DeviceBuf,
        n: usize,
    ) -> Result<()> {
        let total = n * d.width();
        if total == 0 {
            return Ok(());
        }
        res.check_len::<f32>(total)?;
        out.check_len::<f32>(n * d.n_embd)?;
        inject.check_len::<f32>(n * d.count)?;
        let f = self.f("hc_combine")?;
        let (ne, c, tot) = (u32_of(d.n_embd)?, u32_of(d.count)?, total as u64);
        let mut b = self.stream.inner.launch_builder(&f);
        b.arg(res.raw_mut()).arg(out.raw()).arg(inject.raw());
        b.arg(&ne).arg(&c).arg(&tot);
        // SAFETY: matches `hc_combine(float*, const float*, const float*, uint, uint, u64)`;
        // sizes checked above.
        unsafe { b.launch(self.k.grid_1d(total)) }?;
        Ok(())
    }

    fn delta_net(
        &self,
        d: &DeltaNetDims,
        w: &DeltaNetWeights,
        x: &DeviceBuf,
        state: &mut DeltaNetState,
        y: &mut DeviceBuf,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let s = &self.stream;
        let (ch, vd, nv, hd) = (d.conv_channels(), d.v_dim(), d.n_v_heads, d.head_dim);
        let stride = w.qkvz.rows;
        if stride != ch + vd {
            return Err(invalid(format!(
                "delta_net: qkvz has {stride} rows, expected {}",
                ch + vd
            )));
        }
        let mut proj = self.scratch(n * stride)?;
        self.mm(&w.qkvz, x, &mut proj, n)?;
        let mut ba = self.scratch(n * 2 * nv)?;
        self.mm(&w.beta_alpha, x, &mut ba, n)?;

        // If a previous captured pass was never restored or committed (e.g. consecutive captured
        // calls), fold it into `pending` before running the new tokens.
        if let Some(sn) = state.snap.as_ref()
            && sn.uncommitted.swap(false, Ordering::Relaxed)
        {
            state
                .pending
                .store(sn.n.load(Ordering::Relaxed), Ordering::Relaxed);
        }
        if state.capture && state.snap.as_ref().is_none_or(|sn| sn.cap < n) {
            self.flush_delta_pending(state)?;
            let cap = n.max(SNAP_POSITIONS);
            state.snap = Some(DeltaSnaps {
                conv: self
                    .pool
                    .alloc_zeros::<f32>((cap * state.conv_len).max(1), s)?,
                log_conv: [
                    self.pool.alloc_zeros::<f32>(cap * ch, s)?,
                    self.pool.alloc_zeros::<f32>(cap * ch, s)?,
                ],
                log_g: [
                    self.pool.alloc_zeros::<f32>(cap * nv, s)?,
                    self.pool.alloc_zeros::<f32>(cap * nv, s)?,
                ],
                log_beta: [
                    self.pool.alloc_zeros::<f32>(cap * nv, s)?,
                    self.pool.alloc_zeros::<f32>(cap * nv, s)?,
                ],
                cur: 0,
                dims: *d,
                cap,
                n: AtomicUsize::new(0),
                uncommitted: AtomicBool::new(false),
            });
        }

        let mut o = self.scratch(n * vd)?;
        if state.capture {
            let pending = state.pending.load(Ordering::Relaxed);
            let sn = state.snap.as_mut().expect("capture allocates snap");
            let next_slot = sn.cur ^ 1;
            {
                let f = self.f("dn_gate_beta")?;
                let (nvu, nn) = (u32_of(nv)?, u32_of(n)?);
                let mut b = s.inner.launch_builder(&f);
                b.arg(sn.log_g[next_slot].raw_mut())
                    .arg(sn.log_beta[next_slot].raw_mut())
                    .arg(ba.raw())
                    .arg(w.dt_bias.raw())
                    .arg(w.a.raw())
                    .arg(&nvu)
                    .arg(&nn);
                // SAFETY: matches `dn_gate_beta(float*, float*, const float*×3, uint×2)`;
                // `log_g[next_slot]` and `log_beta[next_slot]` hold ≥ n × nv f32 (`cap >= n`).
                unsafe { b.launch(self.k.grid_1d(n * nv)) }?;
            }
            {
                let f = self.f("dn_conv")?;
                let (chu, st, kk, nn) = (
                    u32_of(ch)?,
                    u32_of(stride)?,
                    u32_of(d.conv_kernel)?,
                    u32_of(n)?,
                );
                let mut b = s.inner.launch_builder(&f);
                b.arg(sn.log_conv[next_slot].raw_mut())
                    .arg(state.conv.raw_mut())
                    .arg(sn.conv.raw_mut())
                    .arg(proj.raw())
                    .arg(w.conv1d.raw())
                    .arg(&chu)
                    .arg(&st)
                    .arg(&kk)
                    .arg(&nn);
                // SAFETY: matches `dn_conv(float*×3, const float*×2, uint×4)`; `log_conv` holds
                // ≥ n × ch, `state.conv` ch × (k−1), `sn.conv` ≥ n × ch × (k−1), `proj` n × stride.
                unsafe { b.launch(self.k.grid_1d(ch)) }?;
            }
            {
                let f = self.f("dn_l2_norm")?;
                let (hdu, chu) = (u32_of(hd)?, u32_of(ch)?);
                let mut b = s.inner.launch_builder(&f);
                b.arg(sn.log_conv[next_slot].raw_mut())
                    .arg(&hdu)
                    .arg(&chu)
                    .arg(&d.eps);
                // SAFETY: matches `dn_l2_norm(float*, uint, uint, float)`; `log_conv[next_slot]`
                // holds ≥ n × ch f32.
                unsafe { b.launch(grid2(2 * d.n_k_heads, n, row_threads(hd), 0)) }?;
            }
            let (pc, pg, pb) = if pending > 0 {
                (
                    sn.log_conv[sn.cur].dptr(s),
                    sn.log_g[sn.cur].dptr(s),
                    sn.log_beta[sn.cur].dptr(s),
                )
            } else {
                (NULL, NULL, NULL)
            };
            self.launch_delta_replay(
                d,
                state.ssm.dptr(s),
                o.dptr(s),
                sn.log_conv[next_slot].dptr(s),
                sn.log_g[next_slot].dptr(s),
                sn.log_beta[next_slot].dptr(s),
                pc,
                pg,
                pb,
                pending,
                n,
                false,
            )?;
            state.pending.store(0, Ordering::Relaxed);
            sn.cur = next_slot;
            sn.n.store(n, Ordering::Relaxed);
            sn.uncommitted.store(true, Ordering::Relaxed);
        } else {
            let (mut g, mut beta) = (self.scratch(n * nv)?, self.scratch(n * nv)?);
            {
                let f = self.f("dn_gate_beta")?;
                let (nvu, nn) = (u32_of(nv)?, u32_of(n)?);
                let mut b = s.inner.launch_builder(&f);
                b.arg(g.raw_mut()).arg(beta.raw_mut()).arg(ba.raw());
                b.arg(w.dt_bias.raw()).arg(w.a.raw()).arg(&nvu).arg(&nn);
                // SAFETY: matches `dn_gate_beta(float*, float*, const float*, const float*,
                // const float*, uint, uint)`; g, beta hold n × nv, ba n × 2nv, dt_bias and a nv f32.
                unsafe { b.launch(self.k.grid_1d(n * nv)) }?;
            }
            let mut conv = self.scratch(n * ch)?;
            {
                let f = self.f("dn_conv")?;
                let (chu, st, kk, nn) = (
                    u32_of(ch)?,
                    u32_of(stride)?,
                    u32_of(d.conv_kernel)?,
                    u32_of(n)?,
                );
                let mut b = s.inner.launch_builder(&f);
                b.arg(conv.raw_mut())
                    .arg(state.conv.raw_mut())
                    .arg(&NULL)
                    .arg(proj.raw());
                b.arg(w.conv1d.raw()).arg(&chu).arg(&st).arg(&kk).arg(&nn);
                // SAFETY: matches `dn_conv(float*×3, const float*×2, uint×4)` with null `conv_snap`;
                // conv holds n × ch, the state ch × (kernel − 1), proj n × stride (stride ≥ ch) and
                // conv1d ch × kernel f32; kernel ≤ 8 (checked at prepare).
                unsafe { b.launch(self.k.grid_1d(ch)) }?;
            }
            {
                let f = self.f("dn_l2_norm")?;
                let (hdu, chu) = (u32_of(hd)?, u32_of(ch)?);
                let mut b = s.inner.launch_builder(&f);
                b.arg(conv.raw_mut()).arg(&hdu).arg(&chu).arg(&d.eps);
                // SAFETY: matches `dn_l2_norm(float*, uint, uint, float)`; blocks (h, t) with
                // h < 2·n_k_heads touch the q and k heads of row t of conv (n × ch).
                unsafe { b.launch(grid2(2 * d.n_k_heads, n, row_threads(hd), 0)) }?;
            }
            let pending = state.pending.load(Ordering::Relaxed);
            if hd == 128 && n >= DN_CHUNK_MIN {
                if pending > 0 {
                    self.flush_delta_pending(state)?;
                }
                // Prefill: the chunked (WY) form, the state in registers across the chunks.
                let (c, cols) = dn_chunk_cfg();
                let name = if c == 32 {
                    "dn_delta_chunked_32_64"
                } else {
                    "dn_delta_chunked_16_64"
                };
                let f = self.f(name)?;
                let smem = ((2 * c * 132 + c * cols + 2 * c * c + 4 * c) * 4) as u32;
                f.set_attribute(
                    cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    smem as i32,
                )
                .map_err(|e| CudaError::Kernel(format!("{name}: shared memory {smem}: {e:?}")))?;
                let (nk, nvu, chu, nn) =
                    (u32_of(d.n_k_heads)?, u32_of(nv)?, u32_of(ch)?, u32_of(n)?);
                let cfg = LaunchConfig {
                    grid_dim: (nv as u32, (hd / cols) as u32, 1),
                    block_dim: (2 * cols as u32, 1, 1),
                    shared_mem_bytes: smem,
                };
                let mut b = s.inner.launch_builder(&f);
                b.arg(o.raw_mut()).arg(state.ssm.raw_mut()).arg(conv.raw());
                b.arg(g.raw()).arg(beta.raw());
                b.arg(&nk).arg(&nvu).arg(&chu).arg(&nn);
                // SAFETY: matches `dn_delta_chunked_*(float*, float*, const float*, const float*,
                // const float*, uint×4)`; o holds n × nv·128, the state nv × 128², conv n × ch, g and
                // beta n × nv; block (h, y) owns columns [y·cols, y·cols + cols) of head h's state;
                // the dynamic shared memory is the kernel's layout for (c, cols), allowed above.
                unsafe { b.launch(cfg) }?;
            } else if pending > 0 {
                let sn = state.snap.as_ref().expect("pending replay requires snap");
                self.launch_delta_replay(
                    d,
                    state.ssm.dptr(s),
                    o.dptr(s),
                    conv.dptr(s),
                    g.dptr(s),
                    beta.dptr(s),
                    sn.log_conv[sn.cur].dptr(s),
                    sn.log_g[sn.cur].dptr(s),
                    sn.log_beta[sn.cur].dptr(s),
                    pending,
                    n,
                    true,
                )?;
                state.pending.store(0, Ordering::Relaxed);
            } else {
                let f = self.f("dn_delta")?;
                let (nk, nvu, hdu, chu, nn) = (
                    u32_of(d.n_k_heads)?,
                    u32_of(nv)?,
                    u32_of(hd)?,
                    u32_of(ch)?,
                    u32_of(n)?,
                );
                let cfg = LaunchConfig {
                    grid_dim: (nv as u32, hd.div_ceil(4) as u32, 1),
                    block_dim: (32, 4, 1),
                    shared_mem_bytes: 0,
                };
                let mut b = s.inner.launch_builder(&f);
                b.arg(o.raw_mut()).arg(state.ssm.raw_mut()).arg(conv.raw());
                b.arg(g.raw()).arg(beta.raw());
                b.arg(&nk).arg(&nvu).arg(&hdu).arg(&chu).arg(&nn);
                // SAFETY: matches `dn_delta(float*, float*, const float*, const float*, const float*,
                // uint×5)`; o holds n × nv·hd, the state nv × hd², conv n × ch, g and beta n × nv;
                // hd is a multiple of 32 up to 256 (checked at prepare).
                unsafe { b.launch(cfg) }?;
            }
        }
        let mut gated = self.scratch(n * vd)?;
        {
            let f = self.f("dn_norm_gated")?;
            let (hdu, nvu, zo, st) = (u32_of(hd)?, u32_of(nv)?, u32_of(ch)?, u32_of(stride)?);
            let mut b = s.inner.launch_builder(&f);
            b.arg(gated.raw_mut())
                .arg(o.raw())
                .arg(proj.raw())
                .arg(w.norm.raw());
            b.arg(&hdu).arg(&nvu).arg(&zo).arg(&st).arg(&d.eps);
            // SAFETY: matches `dn_norm_gated(float*, const float*, const float*, const float*,
            // uint×4, float)`; gated and o hold n × nv·hd, proj n × stride with z at ch.
            unsafe { b.launch(grid2(nv, n, row_threads(hd), 0)) }?;
        }
        self.mm(&w.out, &gated, y, n)
    }

    fn sparse_attention(
        &self,
        d: &QsaDims,
        w: &AttentionWeights,
        x: &DeviceBuf,
        st: &mut AttentionState,
        y: &mut DeviceBuf,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let s = &self.stream;
        let (hd, nh, nkv, kvd) = (d.head_dim, d.n_head, d.n_head_kv, d.kv_dim());
        let (ihd, nih, kp) = (d.idx_head_dim, d.idx_n_head, d.kpool);
        let pos0 = st.len;
        self.grow_attention(d, st, pos0 + n)?;
        let pos = match st.rope_ext.take() {
            Some(p) if p.len() == 4 * n => self.upload_new(&p)?,
            Some(p) => {
                return Err(invalid(format!(
                    "sparse_attention: {} rope position values for {n} tokens",
                    p.len()
                )));
            }
            None => self.positions(pos0, n)?,
        };

        // Share a single `q8_1` quantization of `x` across Q, K, V, idx_k, and idx_q in decode/verify (K4.3).
        let xq_shared = self.maybe_quantize_q8(x, n, w.q.cols)?;

        // Query (normed, rotated) and output gate.
        let mut qg = self.scratch(n * 2 * d.q_dim())?;
        self.mm_q8(&w.q, x, xq_shared.as_ref(), &mut qg, n)?;
        let (mut q, mut gate) = (self.scratch(n * d.q_dim())?, self.scratch(n * d.q_dim())?);
        {
            let f = self.f("qsa_split_q")?;
            let (hdu, nhu) = (u32_of(hd)?, u32_of(nh)?);
            let mut b = s.inner.launch_builder(&f);
            b.arg(q.raw_mut())
                .arg(gate.raw_mut())
                .arg(qg.raw())
                .arg(w.q_norm.raw());
            b.arg(&hdu).arg(&nhu).arg(&d.eps);
            // SAFETY: matches `qsa_split_q(float*, float*, const float*, const float*, uint,
            // uint, float)`; q, gate hold n × nh·hd, qg n × nh·2hd, q_norm hd f32.
            unsafe { b.launch(grid2(nh, n, row_threads(hd), 0)) }?;
        }
        ops::rope_f32(&self.k, &mut q, &pos, &d.rope, nh, hd, n, s)?;

        // Keys (normed, rotated), values and raw indexer keys go to the cache.
        let mut kr = self.scratch(n * kvd)?;
        self.mm_q8(&w.k, x, xq_shared.as_ref(), &mut kr, n)?;
        let mut kn = self.scratch(n * kvd)?;
        ops::rms_norm_f32(
            &self.k,
            &mut kn,
            &kr,
            Some((&w.k_norm, 1)),
            hd,
            n * nkv,
            d.eps,
            s,
        )?;
        ops::rope_f32(&self.k, &mut kn, &pos, &d.rope, nkv, hd, n, s)?;
        self.kv_store(self.opts.cache_k, &mut st.k, pos0, &kn, n, kvd)?;
        if let (GgmlType::F32, KvRows::Device(v)) = (self.opts.cache_v, &mut st.v) {
            self.mm_rows_q8(&w.v, 0, kvd, x, xq_shared.as_ref(), v, pos0, n)?;
        } else {
            let mut vr = self.scratch(n * kvd)?;
            self.mm_q8(&w.v, x, xq_shared.as_ref(), &mut vr, n)?;
            self.kv_store(self.opts.cache_v, &mut st.v, pos0, &vr, n, kvd)?;
        }
        // Raw indexer keys of the incomplete block carried over, then of this batch.
        let carry = pos0 % kp;
        let mut raw = self.scratch((carry + n) * ihd)?;
        raw.copy_f32_range(0, &st.idx_raw, 0, carry * ihd, s)?;
        self.mm_rows_q8(&w.idx_k, 0, ihd, x, xq_shared.as_ref(), &mut raw, carry, n)?;
        st.len = pos0 + n;
        // Maintain the rolling raw-key tail for O(1) `truncate_attention`.
        let keep = n.min(st.idx_tail_cap);
        let p_start = st.len - keep;
        let raw_off = carry + n - keep;
        let slot = p_start % st.idx_tail_cap;
        let first = keep.min(st.idx_tail_cap - slot);
        st.idx_tail
            .copy_f32_range(slot * ihd, &raw, raw_off * ihd, first * ihd, s)?;
        if first < keep {
            st.idx_tail.copy_f32_range(
                0,
                &raw,
                (raw_off + first) * ihd,
                (keep - first) * ihd,
                s,
            )?;
        }
        st.idx_tail_lo = st.idx_tail_lo.max(st.len.saturating_sub(st.idx_tail_cap));

        // Pooled keys of the blocks completed by this batch (`raw` starts at block b_before).
        let (b_before, b_after) = (pos0 / kp, st.len / kp);
        let nb = b_after - b_before;
        st.idx_raw
            .copy_f32_range(0, &raw, nb * kp * ihd, (st.len % kp) * ihd, s)?;
        if nb > 0 {
            let mut pk = self.scratch(nb * ihd)?;
            let f = self.f("qsa_pool")?;
            let (ihu, kpu, b0) = (u32_of(ihd)?, u32_of(kp)?, 0u32);
            let mut b = s.inner.launch_builder(&f);
            b.arg(pk.raw_mut()).arg(raw.raw()).arg(w.idx_k_norm.raw());
            b.arg(&ihu).arg(&kpu).arg(&b0).arg(&d.eps);
            // SAFETY: matches `qsa_pool(float*, const float*, const float*, uint×3, float)`;
            // block i reads rows i·kpool .. (i + 1)·kpool ≤ carry + n of `raw` and writes row i
            // of pk (nb × ihd).
            unsafe { b.launch(grid2(nb, 1, row_threads(ihd), 0)) }?;
            let starts: Vec<i32> = (b_before..b_after)
                .flat_map(|b| [(b * kp) as i32; 4])
                .collect();
            let bpos = self.upload_new(&starts)?;
            ops::rope_f32(&self.k, &mut pk, &bpos, &d.rope, 1, ihd, nb, s)?;
            st.pooled
                .copy_f32_range(b_before * ihd, &pk, 0, nb * ihd, s)?;
        }

        // Block selection: dense while every visible block is kept.
        let n_top = d.top_k / kp;
        let mut iq = self.scratch(n * nih * ihd)?;
        let selection = if b_after > n_top {
            self.mm_q8(&w.idx_q, x, xq_shared.as_ref(), &mut iq, n)?;
            let mut iqn = self.scratch(n * nih * ihd)?;
            let norm = Some((&w.idx_q_norm, 1));
            ops::rms_norm_f32(&self.k, &mut iqn, &iq, norm, ihd, n * nih, d.eps, s)?;
            ops::rope_f32(&self.k, &mut iqn, &pos, &d.rope, nih, ihd, n, s)?;
            let mut scores = self.scratch(n * b_after)?;
            {
                let f = self.f("qsa_scores")?;
                let (nihu, ihu, nbk, p0, kpu) = (
                    u32_of(nih)?,
                    u32_of(ihd)?,
                    u32_of(b_after)?,
                    u32_of(pos0)?,
                    u32_of(kp)?,
                );
                let cfg = LaunchConfig {
                    grid_dim: (b_after.div_ceil(8) as u32, n as u32, 1),
                    block_dim: (32, 8, 1),
                    shared_mem_bytes: 0,
                };
                let mut b = s.inner.launch_builder(&f);
                b.arg(scores.raw_mut()).arg(iqn.raw()).arg(st.pooled.raw());
                b.arg(&nihu).arg(&ihu).arg(&nbk).arg(&p0).arg(&kpu);
                // SAFETY: matches `qsa_scores(float*, const float*, const float*, uint×5)`;
                // scores hold n × nblk, iqn n × nih·ihd, pooled ≥ nblk × ihd f32.
                unsafe { b.launch(cfg) }?;
            }
            let stride = n_top * kp + kp - 1;
            let mut cells = self.pool.alloc(n * stride * 4, s)?;
            let mut counts = self.pool.alloc(n * 4, s)?;
            {
                let f = self.f("qsa_select")?;
                let (nbk, p0, kpu, ntu, stu) = (
                    u32_of(b_after)?,
                    u32_of(pos0)?,
                    u32_of(kp)?,
                    u32_of(n_top)?,
                    u32_of(stride)?,
                );
                let cfg = LaunchConfig {
                    grid_dim: (n as u32, 1, 1),
                    block_dim: (1024, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut b = s.inner.launch_builder(&f);
                b.arg(cells.raw_mut())
                    .arg(counts.raw_mut())
                    .arg(scores.raw());
                b.arg(&nbk).arg(&p0).arg(&kpu).arg(&ntu).arg(&stu);
                // SAFETY: matches `qsa_select(int*, uint*, const float*, uint×5)`; scores hold
                // n × b_after, token t reads its (pos0 + t + 1) / kp ≤ b_after visible blocks and
                // writes at most n_top · kp + kp − 1 = stride cells of row t of `cells`
                // (n × stride i32) and counts[t] (n u32).
                unsafe { b.launch(cfg) }?;
            }
            Some((cells, counts, stride))
        } else {
            None
        };

        // Attention over the kept cells, times σ(gate).
        let max_cells = selection.as_ref().map_or(st.len, |s| s.2);
        let (whole, split) = attend_names(self.opts.cache_k, self.opts.cache_v)?;
        let (p0, nhu, nkvu, hdu) = (u32_of(pos0)?, u32_of(nh)?, u32_of(nkv)?, u32_of(hd)?);
        let krb = kv_row_bytes(self.opts.cache_k, kvd)? as u64;
        let vrb = kv_row_bytes(self.opts.cache_v, kvd)? as u64;
        let (kptr, vptr) = self.kv_pointers(st, krb as usize, vrb as usize, n)?;
        // Decode with the rows in RAM: the kept cells read from the block cache, remapped.
        let (kptr, vptr, selection) = match selection {
            Some((cells, counts, cs)) if n < KV_WINDOW_MIN_BATCH => {
                let (kb, vb) = (krb as usize, vrb as usize);
                match self.kv_block_cache(st, kp, &cells, &counts, cs, n, kb, vb)? {
                    Some((k, v, remap)) => (k, v, Some((remap, counts, cs))),
                    None => (kptr, vptr, Some((cells, counts, cs))),
                }
            }
            sel => (kptr, vptr, sel),
        };
        let (cells_arg, counts_arg, stride) = match &selection {
            Some((cells, counts, cs)) => (Some(cells), Some(counts), u32_of(*cs)?),
            None => (None, None, 0),
        };
        let mut o = self.scratch(n * d.q_dim())?;
        let flash = flash_name(self.opts.cache_k, self.opts.cache_v).filter(|_| {
            n >= FLASH_MIN_BATCH
                && hd == 256
                && nh % nkv == 0
                && 32 % (nh / nkv) == 0
                && 64 % kp == 0
                && self.k.device().info().compute_capability.0 >= 8
                && self.opts.flash_attention.unwrap_or(!self.opts.exact_matvec)
        });
        if let Some(fname) = flash {
            // Prefill: tiles of 32 / g tokens over the union of their cells (tensor cores).
            let qt = 32 / (nh / nkv);
            let ntiles = n.div_ceil(qt);
            let nblk_all = (pos0 + n - 1) / kp + 1;
            let union = match &selection {
                Some((cells, counts, cs)) => {
                    let nwords = nblk_all.div_ceil(32);
                    let ustride = nblk_all.min(qt * (d.top_k / kp + 1));
                    let planes = qt * nwords * 4;
                    if planes > 96 << 10 {
                        return Err(invalid(format!(
                            "flash attention: {nblk_all} blocks exceed the shared bit planes"
                        )));
                    }
                    let mut ub = self.pool.alloc(ntiles * ustride * 4, s)?;
                    let mut um = self.pool.alloc(ntiles * ustride * 4, s)?;
                    let mut uc = self.pool.alloc(ntiles * 4, s)?;
                    let f = self.f("qsa_tile_blocks")?;
                    if planes > 48 << 10 {
                        f.set_attribute(
                            cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            planes as i32,
                        )
                        .map_err(|e| CudaError::Kernel(format!("qsa_tile_blocks: {e:?}")))?;
                    }
                    let (stu, nu, qtu, kpu, nwu, usu) = (
                        u32_of(*cs)?,
                        u32_of(n)?,
                        u32_of(qt)?,
                        u32_of(kp)?,
                        u32_of(nwords)?,
                        u32_of(ustride)?,
                    );
                    let mut b = s.inner.launch_builder(&f);
                    b.arg(ub.raw_mut()).arg(um.raw_mut()).arg(uc.raw_mut());
                    b.arg(cells.raw()).arg(counts.raw());
                    b.arg(&stu).arg(&nu).arg(&qtu).arg(&kpu).arg(&nwu).arg(&usu);
                    let cfg = LaunchConfig {
                        grid_dim: (ntiles as u32, 1, 1),
                        block_dim: (512, 1, 1),
                        shared_mem_bytes: planes as u32,
                    };
                    // SAFETY: matches `qsa_tile_blocks(uint*, uint*, uint*, const int*, const
                    // uint*, uint×6)`; cells hold n × cs cells (each < pos0 + n, so its block <
                    // nblk_all ≤ 32·nwords) and counts n entries; ub / um hold ntiles × ustride,
                    // uc ntiles; the shared memory is qt bit planes of nwords words.
                    unsafe { b.launch(cfg) }?;
                    Some((ub, um, uc, ustride))
                }
                None => None,
            };
            let f = self.f(fname)?;
            f.set_attribute(
                cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                FLASH_SMEM as i32,
            )
            .map_err(|e| CudaError::Kernel(format!("{fname}: {e:?}")))?;
            let (nu, kpu) = (u32_of(n)?, u32_of(kp)?);
            let mut b = s.inner.launch_builder(&f);
            b.arg(o.raw_mut()).arg(q.raw()).arg(gate.raw());
            b.arg(&kptr).arg(&vptr);
            let usu;
            match &union {
                Some((ub, um, uc, us)) => {
                    usu = u32_of(*us)?;
                    b.arg(ub.raw()).arg(um.raw()).arg(uc.raw()).arg(&usu);
                }
                None => {
                    usu = 0;
                    b.arg(&NULL).arg(&NULL).arg(&NULL).arg(&usu);
                }
            }
            b.arg(&p0)
                .arg(&nu)
                .arg(&nhu)
                .arg(&nkvu)
                .arg(&krb)
                .arg(&vrb)
                .arg(&kpu);
            let cfg = LaunchConfig {
                grid_dim: (nkv as u32, ntiles as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: FLASH_SMEM as u32,
            };
            // SAFETY: matches `qsa_flash_*(float*, const float*, const float*, const u8*, const
            // u8*, const uint*, const uint*, const uint*, uint×5, u64, u64, uint)`; o, q, gate
            // hold n × nh·256 f32; kptr / vptr address ≥ pos0 + n rows of krb / vrb bytes (the
            // cells read are ≤ pos0 + n − 1); the union lists (if any) are those written above
            // for ntiles tiles of qt tokens; nh / nkv divides 32, kp divides 64; the shared
            // memory is the kernel's layout (FLASH_SMEM), allowed above.
            unsafe { b.launch(cfg) }?;
        } else if hd <= ATTEND_SPLIT_MAX_HD
            && hd % 32 == 0
            && nh % nkv == 0
            && nh / nkv <= ATTEND_SPLIT_MAX_GROUP
        {
            // The cells split over blocks of ATTEND_SPLIT, then merged; tokens in chunks so the
            // partial results stay small.
            let nsplit = max_cells.div_ceil(ATTEND_SPLIT).max(1);
            let chunk = ATTEND_SPLIT_CHUNK.min(n);
            let mut part = self.scratch(chunk * nh * nsplit * (hd + 2))?;
            let (fp, fc) = (self.f(split)?, self.f("qsa_attend_combine")?);
            let nsu = u32_of(nsplit)?;
            let qd = nh * hd;
            let mut t0 = 0;
            while t0 < n {
                let m = chunk.min(n - t0);
                let p0c = u32_of(pos0 + t0)?;
                let qv = q.raw().slice(t0 * qd * 4..(t0 + m) * qd * 4);
                let mut b = s.inner.launch_builder(&fp);
                b.arg(part.raw_mut()).arg(&qv);
                b.arg(&kptr).arg(&vptr);
                let (cv, kv);
                match (cells_arg, counts_arg) {
                    (Some(c), Some(k)) => {
                        let st = stride as usize;
                        cv = c.raw().slice(t0 * st * 4..(t0 + m) * st * 4);
                        kv = k.raw().slice(t0 * 4..(t0 + m) * 4);
                        b.arg(&cv).arg(&kv);
                    }
                    _ => {
                        b.arg(&NULL).arg(&NULL);
                    }
                }
                b.arg(&stride).arg(&p0c).arg(&nhu).arg(&nkvu).arg(&hdu);
                b.arg(&krb).arg(&vrb).arg(&nsu);
                let cfg = LaunchConfig {
                    grid_dim: (nkv as u32, m as u32, nsplit as u32),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                // SAFETY: matches `qsa_attend_part_*(float*, const float*, const u8*, const u8*,
                // const int*, const uint*, uint×5, u64, u64, uint)`; part holds chunk × nh ×
                // nsplit × (hd + 2) f32, the views tokens t0 .. t0 + m of q (nh·hd each), of
                // the cells (stride each) and counts; kptr / vptr address len rows of krb / vrb
                // bytes (VRAM caches, the backend's window, or mapped pinned RAM, all alive
                // until the launch completes: `st` and `self` outlive it) and every cell is < len
                // (or kptr / vptr are a layer's block cache and the cells remapped to its rows);
                // a token has at most max_cells ≤ nsplit ·
                // ATTEND_SPLIT cells; hd ≤ 256 and a multiple of 32, nh / nkv ≤ 8 (the kernel's
                // arrays).
                unsafe { b.launch(cfg) }?;
                let mut ov = o.raw_mut().slice_mut(t0 * qd * 4..(t0 + m) * qd * 4);
                let gv = gate.raw().slice(t0 * qd * 4..(t0 + m) * qd * 4);
                let mut b = s.inner.launch_builder(&fc);
                b.arg(&mut ov).arg(part.raw()).arg(&gv);
                b.arg(&nhu).arg(&hdu).arg(&nsu);
                // SAFETY: matches `qsa_attend_combine(float*, const float*, const float*,
                // uint×3)`; the views hold m × nh·hd f32, part the splits written above.
                unsafe { b.launch(grid2(nh, m, 128, 0)) }?;
                t0 += m;
            }
        } else {
            let smem = (hd + max_cells) * 4;
            if smem > ATTEND_SMEM {
                return Err(invalid(format!(
                    "sparse attention over {max_cells} cells exceeds the shared memory"
                )));
            }
            let f = self.f(whole)?;
            let mut b = s.inner.launch_builder(&f);
            b.arg(o.raw_mut()).arg(q.raw()).arg(gate.raw());
            b.arg(&kptr).arg(&vptr);
            match (cells_arg, counts_arg) {
                (Some(c), Some(k)) => {
                    b.arg(c.raw()).arg(k.raw());
                }
                _ => {
                    b.arg(&NULL).arg(&NULL);
                }
            }
            b.arg(&stride).arg(&p0).arg(&nhu).arg(&nkvu).arg(&hdu);
            b.arg(&krb).arg(&vrb);
            // SAFETY: matches `qsa_attend_*(float*, const float*, const float*, const u8*,
            // const u8*, const int*, const uint*, uint×5, u64, u64)`; kptr / vptr address len
            // rows of krb / vrb bytes of their types (VRAM, a VRAM copy or mapped pinned RAM,
            // alive until the launch completes); o, q, gate hold n × nh·hd; every cell (dense:
            // 0 ..= pos0 + t; sparse: selected positions ≤ pos0 + t) is < len rows of the
            // caches; the shared memory holds hd + the most cells (checked above).
            unsafe { b.launch(grid2(nh, n, 128, smem)) }?;
        }
        self.mm(&w.o, &o, y, n)
    }

    fn moe_prefetch(&self, d: &MoeDims, w: &MoeWeights<'_>, x: &DeviceBuf, n: usize) -> Result<()> {
        let max = self.opts.prefetch_experts;
        let (Routed::Host(h), Some(cache)) = (&w.routed, &self.cache) else {
            return Ok(());
        };
        if max == 0 || n >= self.opts.prefill_gpu_min_tokens {
            return Ok(());
        }
        let ne = d.n_expert;
        let mut logits = self.scratch(n * ne)?;
        self.mm(&w.router, x, &mut logits, n)?;
        let mut lg = vec![0.0f32; n * ne];
        logits.download(&mut lg, &self.stream)?;
        let mut c = lock(cache);
        let mut started = 0;
        'tokens: for t in 0..n {
            let (es, _) = host::route(d, &host::softmax(&lg[t * ne..(t + 1) * ne]));
            for e in es {
                if started == max || !c.has_free_staging() {
                    break 'tokens;
                }
                if c.policy.lookup(h.layer, e as u32).is_some() {
                    continue;
                }
                let cache_ref = &mut *c;
                let slots_ref = &cache_ref.slots[h.layer];
                if let Some(a) = cache_ref.policy.admit_where(
                    h.layer,
                    e as u32,
                    self.opts.admit_margin,
                    true,
                    |sl| {
                        slots_ref[sl as usize]
                            .as_ref()
                            .is_none_or(|x| x.is_idle_ref())
                    },
                ) {
                    match c.try_start_upload(&self.device, &self.pool, &self.stream, h, e, a.slot) {
                        Ok(true) => started += 1,
                        Ok(false) => c.policy.release(h.layer, a.slot),
                        Err(err) => {
                            c.policy.release(h.layer, a.slot);
                            return Err(err);
                        }
                    }
                }
            }
        }
        self.prof[4].fetch_add(started as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    fn moe_ffn(
        &self,
        d: &MoeDims,
        w: &MoeWeights<'_>,
        x: &DeviceBuf,
        y: &mut DeviceBuf,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let t_all = std::time::Instant::now();
        let s = &self.stream;
        let (ne, nu, ff, width) = (d.n_expert, d.n_used, w.ff, w.router.cols);
        let mut logits = self.scratch(n * ne)?;
        self.mm(&w.router, x, &mut logits, n)?;
        let hybrid = matches!(w.routed, Routed::Host(_));
        // GPU routing for prefill batches (n >= 16): eliminates ~27 ms/layer single-thread CPU
        // softmax+sort stall and shrinks router D2H 16× (4–7.5 MB → 260–470 KB).
        let (mut early, mut xq_shared) = (None, None);
        let (sel_flat, wts, mut xh) = if n >= 16 && ne <= 256 && nu <= 32 && nu <= ne {
            let t0 = std::time::Instant::now();
            let (ids_u32, wts) = self.route_logits_gpu(&logits, n, ne, nu)?;
            self.tick(0, t0);
            let xh = if hybrid && n < self.opts.prefill_gpu_min_tokens {
                let mut v = vec![0.0f32; n * width];
                x.download(&mut v, s)?;
                Some(v)
            } else {
                None
            };
            (ids_u32, wts, xh)
        } else {
            // The shared expert does not depend on the routing: queued behind the copies, it
            // keeps the GPU busy while the host waits, routes and builds the experts' tables.
            let mut lg = vec![0.0f32; n * ne];
            let mut xh =
                (hybrid && n < self.opts.prefill_gpu_min_tokens).then(|| vec![0.0f32; n * width]);
            let mut rb = lock(&self.readback);
            let xs = xh.as_ref().map(|v| (x, v.len()));
            self.start_read(&mut rb, (&logits, lg.len()), xs)?;
            xq_shared = self.maybe_quantize_q8(x, n, width)?;
            if let Some(sw) = &w.shared {
                early = Some(self.shared_expert(sw, x, xq_shared.as_ref(), n, width)?);
            }
            let t0 = std::time::Instant::now();
            self.finish_read(&rb, &mut lg, xh.as_deref_mut())?;
            drop(rb);
            self.tick(0, t0);
            let mut ids_u32 = Vec::with_capacity(n * nu);
            let mut wts = vec![0.0f32; n * nu];
            for t in 0..n {
                let (e, wt) = host::route(d, &host::softmax(&lg[t * ne..(t + 1) * ne]));
                wts[t * nu..(t + 1) * nu].copy_from_slice(&wt);
                ids_u32.extend(e.into_iter().map(|x| x as u32));
            }
            (ids_u32, wts, xh)
        };
        // Experts used, in order, with their (token, rank) pairs.
        let mut counts = vec![0usize; ne];
        for &e in &sel_flat {
            counts[e as usize] += 1;
        }
        let mut users: Vec<Vec<(usize, usize)>> =
            counts.into_iter().map(Vec::with_capacity).collect();
        for (t, es) in sel_flat.chunks_exact(nu).enumerate() {
            for (r, &e) in es.iter().enumerate() {
                users[e as usize].push((t, r));
            }
        }

        // Where each used expert runs.
        // Admissions leave the pool the room the small passes' scratch needs (else a later pass
        // finds the budget spent by the cache).
        let admit_room = || {
            let p = self.pool.stats();
            let reserve = self.small_reserve[0].load(std::sync::atomic::Ordering::Relaxed)
                + LEND_SMALL_MARGIN
                + (2 << 20);
            p.cache_room() >= reserve + (16 << 20)
        };
        let mut cache = self.cache.as_ref().map(lock);
        let mut streamed: Vec<usize> = Vec::new();
        let mut on_cpu: Vec<usize> = Vec::new();
        let mut missing: Vec<usize> = Vec::new();
        // Decode: missing experts copied to the GPU in this step (C3), and their matrices.
        let mut up_ids: Vec<usize> = Vec::new();
        let mut up_mats: Vec<[QMatrix; 3]> = Vec::new();
        let mut gpu: Vec<(usize, Option<u32>)> = Vec::new(); // (expert, cache slot)
        match &w.routed {
            Routed::Vram { .. } => {
                gpu.extend((0..ne).filter(|&e| !users[e].is_empty()).map(|e| (e, None)));
            }
            Routed::Host(h) => {
                let c = cache.as_mut().expect("hybrid backend has a cache");
                for es in sel_flat.chunks_exact(nu) {
                    c.policy.step(h.layer);
                    for &e in es {
                        c.policy.touch(h.layer, e);
                    }
                }
                for e in (0..ne).filter(|&e| !users[e].is_empty()) {
                    match c.ready(h.layer, e as u32) {
                        Some(slot) => gpu.push((e, Some(slot))),
                        // Prefill: streamed to the GPU in groups for this layer (some, below,
                        // may go to the CPU).
                        None if xh.is_none() => missing.push(e),
                        None => on_cpu.push(e),
                    }
                }
            }
        }

        if let (Routed::Host(h), Some(c), true) = (&w.routed, cache.as_mut(), xh.is_some()) {
            // Decode: part of the missing experts goes over PCIe instead of to the CPU.
            let k = (on_cpu.len() as f32 * self.opts.decode_pcie_share).round() as usize;
            let k = k.min(on_cpu.len());
            if k > 0 {
                let split = on_cpu.len() - k;
                up_ids.extend_from_slice(&on_cpu[split..]);
                on_cpu.truncate(split);
                let (_, mats, _) = c.stream_group(&self.device, &self.pool, s, h, &up_ids, 0)?;
                up_mats = mats;
            }
        }
        // Selective token download for prefill CPU share (`K2.2`): gather and download only the
        // unique tokens touched by CPU-assigned experts instead of all `n` rows.
        let mut cpu_tok_map: Option<Vec<u32>> = None;
        if let (Routed::Host(h), Some((t_pair, t_byte))) = (&w.routed, self.opts.prefill_cpu_share)
        {
            if self.cpu.is_some() && missing.len() > 1 && n <= PREFILL_CPU_SHARE_MAX_TOKENS {
                let n_cpu = prefill_cpu_split(
                    &mut missing,
                    |e| users[e].len(),
                    t_pair,
                    t_byte * h.view().expert_bytes() as f64,
                );
                if n_cpu > 0 {
                    let mut used_toks: Vec<u32> = Vec::new();
                    for &e in &missing[..n_cpu] {
                        for &(t, _) in &users[e] {
                            used_toks.push(t as u32);
                        }
                    }
                    used_toks.sort_unstable();
                    used_toks.dedup();
                    if used_toks.len() < n {
                        let m = used_toks.len();
                        let tid_buf = self.upload_new(&used_toks)?;
                        let mut x_sub = self.scratch(m * width)?;
                        let f = self.f("gather_rows_f32")?;
                        let (wu, tot) = (u32_of(width)?, (m * width) as u64);
                        let mut b = s.inner.launch_builder(&f);
                        b.arg(x_sub.raw_mut())
                            .arg(x.raw())
                            .arg(tid_buf.raw())
                            .arg(&wu)
                            .arg(&tot);
                        // SAFETY: matches `gather_rows_f32(float*, const float*, const uint*,
                        // uint, u64)`; `used_toks` are `< n` and `x_sub` holds `m × width`.
                        unsafe { b.launch(self.k.grid_1d(m * width)) }?;
                        let mut v = vec![0.0f32; m * width];
                        x_sub.download(&mut v, s)?;
                        let mut map = vec![0u32; n];
                        for (compact, &orig) in used_toks.iter().enumerate() {
                            map[orig as usize] = compact as u32;
                        }
                        cpu_tok_map = Some(map);
                        xh = Some(v);
                    } else {
                        let mut v = vec![0.0f32; n * width];
                        x.download(&mut v, s)?;
                        xh = Some(v);
                    }
                    on_cpu.extend_from_slice(&missing[..n_cpu]);
                    missing.drain(..n_cpu);
                }
            }
        }
        streamed.extend_from_slice(&missing);

        // Pair order: GPU experts (cached or VRAM), uploaded experts, then the CPU ones.
        let mut ids = Vec::with_capacity(n * nu);
        let mut pair_wts = Vec::with_capacity(n * nu);
        let mut slot_of = vec![0u32; n * nu];
        let mut segments: Vec<(GpuExpert<'_>, usize, usize)> = Vec::new();
        let mut push_users = |e: usize, ids: &mut Vec<u32>, pair_wts: &mut Vec<f32>| {
            let start = ids.len();
            for &(t, r) in &users[e] {
                slot_of[t * nu + r] = ids.len() as u32;
                ids.push(t as u32);
                pair_wts.push(wts[t * nu + r]);
            }
            (start, ids.len() - start)
        };
        for &(e, slot) in &gpu {
            let (start, cnt) = push_users(e, &mut ids, &mut pair_wts);
            let ge = match (&w.routed, slot) {
                (Routed::Vram { up, gate, down }, _) => GpuExpert {
                    mats: [gate, up, down],
                    r0: [e * ff, e * ff, e * width],
                },
                (Routed::Host(h), Some(sl)) => {
                    let c = cache.as_ref().expect("cache");
                    let m = &c.slots[h.layer][sl as usize]
                        .as_ref()
                        .expect("ready slot")
                        .mats;
                    // Borrows the slot while the cache lock is held (until the admissions).
                    GpuExpert {
                        mats: [&m[0], &m[1], &m[2]],
                        r0: [0, 0, 0],
                    }
                }
                _ => unreachable!("cached experts have a slot"),
            };
            segments.push((ge, start, cnt));
        }
        for (&e, m) in up_ids.iter().zip(&up_mats) {
            let (start, cnt) = push_users(e, &mut ids, &mut pair_wts);
            segments.push((
                GpuExpert {
                    mats: [&m[0], &m[1], &m[2]],
                    r0: [0, 0, 0],
                },
                start,
                cnt,
            ));
        }
        let n_cached = ids.len();
        let mut stream_segs = Vec::with_capacity(streamed.len());
        for &e in &streamed {
            let (start, cnt) = push_users(e, &mut ids, &mut pair_wts);
            stream_segs.push((e, start, cnt));
        }
        let n_gpu = ids.len();
        let mut cpu_pairs = Vec::new();
        for &e in &on_cpu {
            let (start, cnt) = push_users(e, &mut ids, &mut pair_wts);
            for (k, &(t, _)) in users[e].iter().enumerate() {
                let tok = match &cpu_tok_map {
                    Some(map) => map[t],
                    None => t as u32,
                };
                cpu_pairs.push(Pair {
                    expert: e as u32,
                    token: tok,
                    slot: (start + k - n_gpu) as u32,
                });
            }
            debug_assert_eq!(cnt, users[e].len());
        }
        let np = ids.len();
        // Decode batches: every GPU expert of the layer in one launch per product (integer dot
        // products on q8_1 activations), the matrices addressed through a pointer table.
        let tys = segments.first().map(|(g, _, _)| g.mats.map(|m| m.ty));
        let grouped = !self.opts.exact_matvec
            && streamed.is_empty()
            && n < quant::SGEMM_MIN_BATCH
            && width % 256 == 0
            && ff % 256 == 0
            && tys.is_some_and(|t| {
                t[0] == t[1]
                    && t.iter().all(|&ty| quant::has_mmvq(ty))
                    && segments.iter().all(|(g, _, _)| g.mats.map(|m| m.ty) == t)
            });

        // Fast direct-indexed MMQ prefill path (K2.1): quantizes `x` once (`n` rows, not `n * nu`),
        // streams uncached experts through the 3-slot `PrefillRing` with true DMA/compute overlap,
        // and scatter-adds directly into `y` without allocating `xg` or full `eo` (17× less VRAM).
        let use_mmq_scatter = !grouped
            && !self.opts.exact_matvec
            && self.blas_mmq()
            && n >= quant::SGEMM_MIN_BATCH
            && n_gpu > 0
            && match &w.routed {
                Routed::Vram { up, gate, down } => {
                    quant::has_mmq(&self.k, gate.ty, width)
                        && quant::has_mmq(&self.k, up.ty, width)
                        && quant::has_mmq(&self.k, down.ty, ff)
                }
                Routed::Host(h) => {
                    quant::has_mmq(&self.k, h.gate.ty, width)
                        && quant::has_mmq(&self.k, h.up.ty, width)
                        && quant::has_mmq(&self.k, h.down.ty, ff)
                }
            };

        if use_mmq_scatter {
            y.check_len::<f32>(n * width)?;
            y.zero(s)?;
            // Extract raw pointers for resident/uploaded segments so we can borrow `cache` mutably
            // to start the PrefillRing BEFORE computing `segments` (overlaps cached compute with
            // the first streamed groups' PCIe DMA).
            let seg_ptrs: Vec<([u64; 3], [GgmlType; 3], usize, usize)> = segments
                .iter()
                .map(|(g, start, cnt)| {
                    (
                        [
                            g.mats[0].device_ptr(g.r0[0], s),
                            g.mats[1].device_ptr(g.r0[1], s),
                            g.mats[2].device_ptr(g.r0[2], s),
                        ],
                        g.mats.map(|m| m.ty),
                        *start,
                        *cnt,
                    )
                })
                .collect();
            drop(segments);

            let mut xq = self.pool.alloc(n * width / 32 * quant::Q8_1_BYTES, s)?;
            quant::quantize_q8_1(
                &self.k,
                &mut xq.raw_mut().slice_mut(..),
                &x.raw().slice(..),
                n,
                width,
                s,
            )?;

            if !stream_segs.is_empty() {
                let (Routed::Host(h), Some(c)) = (&w.routed, cache.as_mut()) else {
                    unreachable!("streamed experts are host experts")
                };
                let gsz = self.opts.prefill_group.max(1);
                let groups: Vec<&[(usize, usize, usize)]> = stream_segs.chunks(gsz).collect();
                let ids_of =
                    |g: &[(usize, usize, usize)]| g.iter().map(|x| x.0).collect::<Vec<_>>();
                let n_ring = groups.len().min(PREFILL_RING_SLOTS);
                let (ring_vram, padded, per) =
                    c.begin_prefill_ring(&self.device, &self.pool, s, h, gsz, n_ring)?;
                let ring_base: Vec<u64> = ring_vram.iter().map(|b| b.dptr(s)).collect();
                let h_ty = [h.gate.ty, h.up.ty, h.down.ty];

                // Pre-pack ALL metadata (cached + every ring group) into ONE buffer uploaded once
                // before `upload_stream` starts so `main` issues ZERO H2D copies inside the ring
                // loop (eliminates single-H2D-engine serialization on consumer GPUs).
                let mut pack: Vec<u32> = Vec::with_capacity(SCATTER_MAX_ROWS + 2 * n_gpu + 2048);
                pack.extend(0..SCATTER_MAX_ROWS as u32);
                let cached_chunks = pack_scatter_chunks(&mut pack, &seg_ptrs, &ids, &pair_wts);
                let mut grp_chunks: Vec<Vec<ScatterChunk>> = Vec::with_capacity(groups.len());
                let mut grp_segs: Vec<([u64; 3], [GgmlType; 3], usize, usize)> =
                    Vec::with_capacity(gsz);
                for (k, g) in groups.iter().enumerate() {
                    let base = ring_base[k % n_ring];
                    grp_segs.clear();
                    for (idx, &(_, start, cnt)) in g.iter().enumerate() {
                        let e_base = base + (idx * per) as u64;
                        let p0 = e_base;
                        let p1 = p0 + padded[0] as u64;
                        let p2 = p1 + padded[1] as u64;
                        grp_segs.push(([p0, p1, p2], h_ty, start, cnt));
                    }
                    grp_chunks.push(pack_scatter_chunks(&mut pack, &grp_segs, &ids, &pair_wts));
                }
                let packed = self.upload_new(&pack)?;
                // Sync `upload_stream` after `packed` H2D + `quantize_q8_1`, BEFORE `cached_chunks`
                // so `H2D(0)` overlaps cached expert compute on `main`.
                c.sync_ring_start(s)?;

                // Only D2D-admit the top `n_slots` streamed experts by score (avoids intra-layer
                // cache thrashing and wasted D2D/pool work).
                let mut want_admit = vec![false; ne];
                let n_slots = c.slots[h.layer].len();
                if n_slots > 0 {
                    let mut ranked: Vec<(usize, f32)> = streamed
                        .iter()
                        .map(|&e| (e, c.policy.score(h.layer, e as u32)))
                        .collect();
                    ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    for &(e, _) in ranked.iter().take(n_slots) {
                        want_admit[e] = true;
                    }
                }

                if !cached_chunks.is_empty() {
                    // SAFETY: `cache` lock is held and no resident slot is modified until
                    // `admit_from_device` below (which runs after this kernel on `main`).
                    unsafe {
                        self.launch_scatter_chunks(&packed, &cached_chunks, &xq, ff, width, y)?;
                    }
                }
                // Prime group 0 immediately (`prime = 1`): lowest startup latency, and the loop
                // fills ring slots 1 and 2 while `H2D(0)` is in flight.
                c.enqueue_ring_group(&self.device, h, &ids_of(groups[0]), &ring_vram[0], 0)?;
                for k in 0..groups.len() {
                    let slot_k = k % n_ring;
                    c.wait_ring_upload(s, slot_k)?;
                    // SAFETY: `ring_vram[slot_k]` stays alive until the end of the layer and is
                    // not overwritten by `upload_stream` until `compute_done[slot_k]` fires.
                    unsafe {
                        self.launch_scatter_chunks(&packed, &grp_chunks[k], &xq, ff, width, y)?;
                    }
                    // Prefill cache warm-up (K1.5): copy top streamed experts D2D at 313 GB/s.
                    for (idx, &(e, _, _)) in groups[k].iter().enumerate() {
                        if !want_admit[e] || c.policy.lookup(h.layer, e as u32).is_some() {
                            continue;
                        }
                        let p = self.pool.stats();
                        // Keep ≥ 176 MiB free during prefill D2D warm-up for the next layer's
                        // `sub = 1024` QSA mixer scratch (~140 MiB) + shared FFN scratch.
                        let prefill_room = p.cache_room() >= per + (176 << 20);
                        if let Some(a) = c.policy.admit_where(
                            h.layer,
                            e as u32,
                            self.opts.admit_margin,
                            prefill_room,
                            |_| true,
                        ) {
                            if let Err(err) = c.admit_from_device(
                                &self.device,
                                &self.pool,
                                s,
                                h,
                                &ring_vram[slot_k],
                                idx * per,
                                a.slot,
                            ) {
                                c.policy.release(h.layer, a.slot);
                                return Err(err);
                            }
                        }
                    }
                    c.mark_ring_compute_done(s, slot_k)?;
                    let next_k = k + 1;
                    if next_k < groups.len() {
                        let next_slot = next_k % n_ring;
                        c.enqueue_ring_group(
                            &self.device,
                            h,
                            &ids_of(groups[next_k]),
                            &ring_vram[next_slot],
                            next_slot,
                        )?;
                    }
                }
            } else if !seg_ptrs.is_empty() {
                let mut pack: Vec<u32> = Vec::with_capacity(SCATTER_MAX_ROWS + 2 * n_gpu + 256);
                pack.extend(0..SCATTER_MAX_ROWS as u32);
                let cached_chunks = pack_scatter_chunks(&mut pack, &seg_ptrs, &ids, &pair_wts);
                let packed = self.upload_new(&pack)?;
                // SAFETY: all experts are resident in VRAM or locked cache slots for this call.
                unsafe {
                    self.launch_scatter_chunks(&packed, &cached_chunks, &xq, ff, width, y)?;
                }
            }
            drop(xq);

            // Shared expert: add in-place into `y`.
            if let Some(sw) = &w.shared {
                let sff = sw.up.rows;
                let (mut su, mut sg) = (self.scratch(n * sff)?, self.scratch(n * sff)?);
                self.mm(&sw.up, x, &mut su, n)?;
                self.mm(&sw.gate, x, &mut sg, n)?;
                let mut sa = self.scratch(n * sff)?;
                ops::swiglu_f32(&self.k, &mut sa, &sg, &su, n * sff, s)?;
                drop(su);
                drop(sg);
                let mut so = self.scratch(n * width)?;
                self.mm(&sw.down, &sa, &mut so, n)?;
                drop(sa);
                let mut gl = self.scratch(n)?;
                self.mm(&sw.gate_inp, x, &mut gl, n)?;
                let f = self.f("moe_add_shared")?;
                let (wu, tot) = (u32_of(width)?, (n * width) as u64);
                let mut b = s.inner.launch_builder(&f);
                b.arg(y.raw_mut())
                    .arg(so.raw())
                    .arg(gl.raw())
                    .arg(&wu)
                    .arg(&tot);
                // SAFETY: matches `moe_add_shared(float*, const float*, const float*, uint, u64)`;
                // `y` and `so` hold `n × width`, `gl` holds `n` f32.
                unsafe { b.launch(self.k.grid_1d(n * width)) }?;
            }

            // CPU experts (prefill CPU share), scattered directly into `y`.
            if let (Routed::Host(h), false) = (&w.routed, cpu_pairs.is_empty()) {
                let cpu = self.cpu.as_ref().expect("hybrid backend has CPU workers");
                let xh = xh.as_ref().expect("prefill CPU share downloaded x");
                let n_cpu_pairs = np - n_gpu;
                let mut out = vec![0.0f32; n_cpu_pairs * width];
                let t0 = std::time::Instant::now();
                cpu.run(&h.view(), xh, &cpu_pairs, &mut out);
                self.tick(1, t0);
                let mut co = self.scratch(out.len())?;
                self.upload_into(&mut co, &out)?;
                let mut meta: Vec<u32> = Vec::with_capacity(2 * n_cpu_pairs);
                meta.extend_from_slice(&ids[n_gpu..np]);
                meta.extend(pair_wts[n_gpu..np].iter().map(|w| w.to_bits()));
                let mb = self.upload_new(&meta)?;
                let mv = mb.raw();
                let tok_v = mv.slice(..n_cpu_pairs * 4);
                let wts_v = mv.slice(n_cpu_pairs * 4..2 * n_cpu_pairs * 4);
                let f = self.f("moe_scatter_add")?;
                let (wu, tot) = (u32_of(width)?, (n_cpu_pairs * width) as u64);
                let mut b = s.inner.launch_builder(&f);
                b.arg(y.raw_mut())
                    .arg(co.raw())
                    .arg(&tok_v)
                    .arg(&wts_v)
                    .arg(&wu)
                    .arg(&tot);
                // SAFETY: matches `moe_scatter_add(...)`; `co` holds `n_cpu_pairs × width`,
                // `tok_v` holds original token indices `< n`, `wts_v` holds `n_cpu_pairs` f32.
                unsafe { b.launch(self.k.grid_1d(n_cpu_pairs * width)) }?;
            }
            self.tick(2, t_all);
            self.prof[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(());
        }
        // One upload:
        // - grouped (K4.2): [gate | up | down pointers, u64 per expert sub-group (<= 4 tokens)]
        //   [group offsets (ng + 1)] [pair_idx 0..n_gpu] [pair tokens] [slot of (t, r)] [weights].
        // - ungrouped: [pair tokens] [slot of (t, r)] [weights].
        let mut multi_ng = 0usize;
        let mut pack: Vec<u32> = Vec::with_capacity(if grouped {
            6 * segments.len().max(n_gpu) + n_gpu + np + 2 * n * nu + 16
        } else {
            np + 2 * n * nu
        });
        let mut o_off = 0usize;
        let mut o_pidx = 0usize;
        if grouped {
            let mut m_ptrs: [Vec<u64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            let mut m_off: Vec<u32> = Vec::new();
            m_off.push(0);
            for (g, start, cnt) in &segments {
                let p0 = g.mats[0].device_ptr(g.r0[0], s);
                let p1 = g.mats[1].device_ptr(g.r0[1], s);
                let p2 = g.mats[2].device_ptr(g.r0[2], s);
                let mut done = 0usize;
                while done < *cnt {
                    let take = (*cnt - done).min(4);
                    m_ptrs[0].push(p0);
                    m_ptrs[1].push(p1);
                    m_ptrs[2].push(p2);
                    m_off.push((*start + done + take) as u32);
                    done += take;
                }
            }
            multi_ng = m_ptrs[0].len();
            for ptrs in &m_ptrs {
                pack.extend(ptrs.iter().flat_map(|&p| [p as u32, (p >> 32) as u32]));
            }
            o_off = pack.len();
            pack.extend_from_slice(&m_off);
            o_pidx = pack.len();
            pack.extend(0..n_gpu as u32);
        }
        let o_ids = pack.len();
        pack.extend_from_slice(&ids);
        let o_slot = pack.len();
        pack.extend_from_slice(&slot_of);
        let o_wts = pack.len();
        pack.extend(wts.iter().map(|w| w.to_bits()));
        let packed = self.upload_new(&pack)?;
        let pv = packed.raw();
        let ids_v = pv.slice(o_ids * 4..(o_ids + np) * 4);
        let slot_v = pv.slice(o_slot * 4..(o_slot + n * nu) * 4);
        let wts_v = pv.slice(o_wts * 4..(o_wts + n * nu) * 4);
        let mut eo = self.scratch(np * width)?;

        // Share a single `q8_1` quantization of `x` (`n` rows, not `n * nu`) across routed
        // `mmvq_grouped_multi` AND `shared.up` / `shared.gate` (K4.3, eliminates `gather_rows_f32`
        // + 2 redundant `quantize_q8_1` launches per layer).
        if xq_shared.is_none() {
            xq_shared = self.maybe_quantize_q8(x, n, width)?;
        }

        // Decode batches: the CPU workers start while this thread queues the GPU experts.
        let mut cpu_out: Option<Vec<f32>> = None;
        if grouped && n_gpu > 0 {
            let mut queue = || {
                let g = GroupedPack {
                    pack: &packed,
                    o_off,
                    o_pidx,
                    o_ids,
                    ng: multi_ng,
                };
                let xq = xq_shared
                    .as_ref()
                    .expect("grouped implies n < SGEMM_MIN_BATCH && width % 256 == 0");
                let t = tys.expect("grouped has segments");
                self.queue_grouped(&g, t, xq, n, n_gpu, (ff, width), &mut eo)
            };
            if let (Routed::Host(h), false) = (&w.routed, cpu_pairs.is_empty()) {
                let cpu = self.cpu.as_ref().expect("hybrid backend has CPU workers");
                let xh = xh.as_ref().expect("decode path downloaded x");
                let mut out = vec![0.0f32; (np - n_gpu) * width];
                let mut queued = Ok(());
                let t0 = std::time::Instant::now();
                cpu.run_beside(&h.view(), xh, &cpu_pairs, &mut out, &mut || {
                    queued = queue();
                });
                self.tick(1, t0);
                queued?;
                cpu_out = Some(out);
            } else {
                queue()?;
            }
        }
        // GPU experts (enqueued first, so they overlap the CPU ones).
        if n_gpu > 0 && !grouped {
            let mut xg = self.scratch(n_gpu * width)?;
            let f = self.f("gather_rows_f32")?;
            let (wu, tot) = (u32_of(width)?, (n_gpu * width) as u64);
            let mut b = s.inner.launch_builder(&f);
            b.arg(xg.raw_mut())
                .arg(x.raw())
                .arg(&ids_v)
                .arg(&wu)
                .arg(&tot);
            // SAFETY: matches `gather_rows_f32(float*, const float*, const uint*, uint, u64)`;
            // xg holds n_gpu × width, the first n_gpu ids are tokens < n of x (n × width).
            unsafe { b.launch(self.k.grid_1d(n_gpu * width)) }?;
            if self.experts_mmq_ok(&segments, ff, width)
                || !stream_segs.is_empty() && segments.is_empty() && self.blas_mmq()
            {
                // Prefill: the experts of the layer in three launches (int8 tensor cores).
                let mut xq = self.pool.alloc(n_gpu * width / 32 * quant::Q8_1_BYTES, s)?;
                quant::quantize_q8_1(
                    &self.k,
                    &mut xq.raw_mut().slice_mut(..),
                    &xg.raw().slice(..),
                    n_gpu,
                    width,
                    s,
                )?;
                if !segments.is_empty() {
                    self.experts_mmq(&segments, &xq, ff, width, &mut eo)?;
                }
                if !stream_segs.is_empty() {
                    let (Routed::Host(h), Some(c)) = (&w.routed, cache.as_mut()) else {
                        unreachable!("streamed experts are host experts")
                    };
                    let gsz = self.opts.prefill_group.max(1);
                    let groups: Vec<&[(usize, usize, usize)]> = stream_segs.chunks(gsz).collect();
                    let ids_of =
                        |g: &[(usize, usize, usize)]| g.iter().map(|x| x.0).collect::<Vec<_>>();
                    let mut cur =
                        c.stream_group(&self.device, &self.pool, s, h, &ids_of(groups[0]), 0)?;
                    for k in 0..groups.len() {
                        let next = match groups.get(k + 1) {
                            Some(g) => Some(c.stream_group(
                                &self.device,
                                &self.pool,
                                s,
                                h,
                                &ids_of(g),
                                (k + 1) % 2,
                            )?),
                            None => None,
                        };
                        let segs: Vec<(GpuExpert<'_>, usize, usize)> = cur
                            .1
                            .iter()
                            .zip(groups[k])
                            .map(|(m, &(_, start, cnt))| {
                                (
                                    GpuExpert {
                                        mats: [&m[0], &m[1], &m[2]],
                                        r0: [0, 0, 0],
                                    },
                                    start,
                                    cnt,
                                )
                            })
                            .collect();
                        if self.experts_mmq_ok(&segs, ff, width) {
                            self.experts_mmq(&segs, &xq, ff, width, &mut eo)?;
                        } else {
                            let (mut up, mut gate) =
                                (self.scratch(n_gpu * ff)?, self.scratch(n_gpu * ff)?);
                            let mut act = self.scratch(n_gpu * ff)?;
                            for (g, start, cnt) in &segs {
                                let (start, cnt) = (*start, *cnt);
                                self.mm_rows_expert(
                                    g.mats[1], g.r0[1], ff, &xg, start, &mut up, start, cnt,
                                )?;
                                self.mm_rows_expert(
                                    g.mats[0], g.r0[0], ff, &xg, start, &mut gate, start, cnt,
                                )?;
                                self.swiglu_rows(&mut act, &gate, &up, start * ff, cnt * ff)?;
                                self.mm_rows_expert(
                                    g.mats[2], g.r0[2], width, &act, start, &mut eo, start, cnt,
                                )?;
                            }
                        }
                        drop(segs);
                        // Prefill cache warm-up (K1.5): experts are already in VRAM (`cur.0`), so
                        // hot ones copy D2D into cache slots at 313 GB/s (zero PCIe traffic).
                        let per = cur.2;
                        for (idx, &(e, _, _)) in groups[k].iter().enumerate() {
                            if c.policy.lookup(h.layer, e as u32).is_some() {
                                continue;
                            }
                            let p = self.pool.stats();
                            let prefill_room = p.cache_room() >= per + (128 << 20);
                            if let Some(a) = c.policy.admit_where(
                                h.layer,
                                e as u32,
                                self.opts.admit_margin,
                                prefill_room,
                                |_| true,
                            ) {
                                if let Err(err) = c.admit_from_device(
                                    &self.device,
                                    &self.pool,
                                    s,
                                    h,
                                    &cur.0,
                                    idx * per,
                                    a.slot,
                                ) {
                                    c.policy.release(h.layer, a.slot);
                                    return Err(err);
                                }
                            }
                        }
                        match next {
                            Some(nx) => cur = nx,
                            None => break,
                        }
                    }
                }
            } else {
                let (mut up, mut gate) = (self.scratch(n_gpu * ff)?, self.scratch(n_gpu * ff)?);
                let mut act = self.scratch(n_gpu * ff)?;
                let mut ffn = |g: &GpuExpert<'_>, start: usize, cnt: usize| -> Result<()> {
                    self.mm_rows_expert(g.mats[1], g.r0[1], ff, &xg, start, &mut up, start, cnt)?;
                    self.mm_rows_expert(g.mats[0], g.r0[0], ff, &xg, start, &mut gate, start, cnt)?;
                    self.swiglu_rows(&mut act, &gate, &up, start * ff, cnt * ff)?;
                    self.mm_rows_expert(g.mats[2], g.r0[2], width, &act, start, &mut eo, start, cnt)
                };
                if stream_segs.is_empty() {
                    // All products of a kind back to back (fewer cuBLAS switches).
                    drop(ffn);
                    for (g, start, cnt) in &segments {
                        self.mm_rows_expert(
                            g.mats[1], g.r0[1], ff, &xg, *start, &mut up, *start, *cnt,
                        )?;
                        self.mm_rows_expert(
                            g.mats[0], g.r0[0], ff, &xg, *start, &mut gate, *start, *cnt,
                        )?;
                    }
                    ops::swiglu_f32(&self.k, &mut act, &gate, &up, n_gpu * ff, s)?;
                    for (g, start, cnt) in &segments {
                        self.mm_rows_expert(
                            g.mats[2], g.r0[2], width, &act, *start, &mut eo, *start, *cnt,
                        )?;
                    }
                } else {
                    debug_assert!(segments.iter().all(|(_, st, c)| st + c <= n_cached));
                    for (g, start, cnt) in &segments {
                        ffn(g, *start, *cnt)?;
                    }
                    // Uncached experts: group k + 1 is copied and uploaded while the GPU
                    // runs group k; at most two groups are in VRAM.
                    let (Routed::Host(h), Some(c)) = (&w.routed, cache.as_mut()) else {
                        unreachable!("streamed experts are host experts")
                    };
                    let gsz = self.opts.prefill_group.max(1);
                    let groups: Vec<&[(usize, usize, usize)]> = stream_segs.chunks(gsz).collect();
                    let ids_of =
                        |g: &[(usize, usize, usize)]| g.iter().map(|x| x.0).collect::<Vec<_>>();
                    let mut cur =
                        c.stream_group(&self.device, &self.pool, s, h, &ids_of(groups[0]), 0)?;
                    for k in 0..groups.len() {
                        let next = match groups.get(k + 1) {
                            Some(g) => Some(c.stream_group(
                                &self.device,
                                &self.pool,
                                s,
                                h,
                                &ids_of(g),
                                (k + 1) % 2,
                            )?),
                            None => None,
                        };
                        for (m, &(_, start, cnt)) in cur.1.iter().zip(groups[k]) {
                            let g = GpuExpert {
                                mats: [&m[0], &m[1], &m[2]],
                                r0: [0, 0, 0],
                            };
                            ffn(&g, start, cnt)?;
                        }
                        let per = cur.2;
                        for (idx, &(e, _, _)) in groups[k].iter().enumerate() {
                            if c.policy.lookup(h.layer, e as u32).is_some() {
                                continue;
                            }
                            let p = self.pool.stats();
                            let prefill_room = p.cache_room() >= per + (128 << 20);
                            if let Some(a) = c.policy.admit_where(
                                h.layer,
                                e as u32,
                                self.opts.admit_margin,
                                prefill_room,
                                |_| true,
                            ) {
                                if let Err(err) = c.admit_from_device(
                                    &self.device,
                                    &self.pool,
                                    s,
                                    h,
                                    &cur.0,
                                    idx * per,
                                    a.slot,
                                ) {
                                    c.policy.release(h.layer, a.slot);
                                    return Err(err);
                                }
                            }
                        }
                        match next {
                            Some(nx) => cur = nx,
                            None => break,
                        }
                    }
                }
            }
        }
        let shared = match (&w.shared, early) {
            (_, Some(done)) => Some(done),
            (Some(sw), None) => Some(self.shared_expert(sw, x, xq_shared.as_ref(), n, width)?),
            (None, None) => None,
        };

        // CPU experts, while the GPU works; their outputs go to the last rows of `eo`.
        if let (Routed::Host(h), false) = (&w.routed, cpu_pairs.is_empty()) {
            let out = cpu_out.unwrap_or_else(|| {
                let cpu = self.cpu.as_ref().expect("hybrid backend has CPU workers");
                let xh = xh.as_ref().expect("decode path downloaded x");
                let mut out = vec![0.0f32; (np - n_gpu) * width];
                let t0 = std::time::Instant::now();
                cpu.run(&h.view(), xh, &cpu_pairs, &mut out);
                self.tick(1, t0);
                out
            });
            let mut co = self.scratch(out.len())?;
            self.upload_into(&mut co, &out)?;
            eo.copy_f32_range(n_gpu * width, &co, 0, out.len(), s)?;
        }

        y.check_len::<f32>(n * width)?;
        let f = self.f("moe_combine")?;
        let (nuu, wu, tot) = (u32_of(nu)?, u32_of(width)?, (n * width) as u64);
        let mut b = s.inner.launch_builder(&f);
        b.arg(y.raw_mut()).arg(eo.raw()).arg(&slot_v).arg(&wts_v);
        b.arg(&nuu).arg(&wu);
        match &shared {
            Some((so, gl)) => {
                b.arg(so.raw()).arg(gl.raw());
            }
            None => {
                b.arg(&NULL).arg(&NULL);
            }
        }
        b.arg(&tot);
        // SAFETY: matches `moe_combine(float*, const float*, const uint*, const float*, uint,
        // uint, const float*, const float*, u64)`; y holds n × width, eo np × width with every
        // slot < np, wts n × n_used; the shared outputs (if any) n × width and n f32.
        unsafe { b.launch(self.k.grid_1d(n * width)) }?;
        // Cache admissions (decode): pick the highest-scoring missed experts first, non-blocking
        // on the upload staging ring so the host thread never stalls on PCIe (K1.5).
        if let (Routed::Host(h), Some(c), true) = (
            &w.routed,
            cache.as_mut(),
            streamed.is_empty() && self.opts.max_uploads_per_layer > 0,
        ) {
            let mut cands: Vec<(usize, f32)> = on_cpu
                .iter()
                .chain(&up_ids)
                .copied()
                .filter(|&e| c.policy.lookup(h.layer, e as u32).is_none())
                .map(|e| (e, c.policy.score(h.layer, e as u32)))
                .collect();
            cands.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let mut evictions = 0usize;
            for (e, _) in cands {
                if !c.has_free_staging() {
                    break;
                }
                let room_now = admit_room();
                let allow_evict = evictions < self.opts.max_uploads_per_layer;
                let cache_ref = &mut **c;
                let slots_ref = &cache_ref.slots[h.layer];
                let margin = if allow_evict {
                    self.opts.admit_margin
                } else {
                    f32::INFINITY
                };
                if let Some(a) =
                    cache_ref
                        .policy
                        .admit_where(h.layer, e as u32, margin, room_now, |sl| {
                            slots_ref[sl as usize]
                                .as_ref()
                                .is_none_or(|x| x.is_idle_ref())
                        })
                {
                    match c.try_start_upload(&self.device, &self.pool, s, h, e, a.slot) {
                        Ok(true) => {
                            if a.evicted.is_some() {
                                evictions += 1;
                            }
                        }
                        Ok(false) => c.policy.release(h.layer, a.slot),
                        Err(err) => {
                            c.policy.release(h.layer, a.slot);
                            return Err(err);
                        }
                    }
                }
            }
        }
        self.tick(2, t_all);
        self.prof[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    fn engram_prefetch(
        &self,
        p: &EngramParams,
        w: &EngramWeights<'_>,
        tokens: &[u32],
        state: &EngramState,
    ) -> Result<()> {
        lock(&w.rows).prefetch(&host::hash_rows_ahead(p, tokens, &state.prev));
        Ok(())
    }

    fn engram_hot_rows(&self, w: &EngramWeights<'_>, n: usize) -> Vec<(u32, u32)> {
        lock(&w.rows).hot_rows(n)
    }

    fn engram_warm(&self, w: &EngramWeights<'_>, prior: &[(u32, u32)]) -> usize {
        lock(&w.rows).warm(prior)
    }

    fn engram(
        &self,
        p: &EngramParams,
        w: &EngramWeights<'_>,
        tokens: &[u32],
        state: &mut EngramState,
        res: &mut DeviceBuf,
    ) -> Result<()> {
        let n = tokens.len();
        if n == 0 {
            return Ok(());
        }
        let s = &self.stream;
        let (ne, width, nh, hd) = (p.n_embd, p.width(), p.n_heads(), p.head_dim);
        res.check_len::<f32>(n * width)?;

        if state.capture && state.snap.as_ref().is_none_or(|sn| sn.cap < n) {
            let cap = n.max(SNAP_POSITIONS);
            state.snap = Some(EngramSnaps {
                prev: Vec::with_capacity(cap),
                conv: self
                    .pool
                    .alloc_zeros::<f32>((cap * state.conv_len).max(1), s)?,
                cap,
            });
        }
        if state.capture
            && let Some(sn) = state.snap.as_mut()
        {
            sn.prev.clear();
        }
        // Hash and table rows on the host.
        let mut emb = vec![0.0f32; n * nh * hd];
        let mut table = lock(&w.rows);
        for (&tok, e) in tokens.iter().zip(emb.chunks_mut(nh * hd)) {
            let rows = host::hash_rows(p, tok, &state.prev);
            state.prev.rotate_right(1);
            if let Some(first) = state.prev.first_mut() {
                *first = Some(tok);
            }
            if state.capture
                && let Some(sn) = state.snap.as_mut()
            {
                sn.prev.push(state.prev.clone());
            }
            for (&r, out) in rows.iter().zip(e.chunks_mut(hd)) {
                table.read(r, out).map_err(invalid)?;
            }
        }
        *lock(&self.engram_stats) = Some(table.stats);
        drop(table);
        let emb_d = self.upload_new(&emb)?;
        let mut key = self.scratch(n * width)?;
        self.mm(&w.key, &emb_d, &mut key, n)?;
        let mut value = self.scratch(n * ne)?;
        self.mm(&w.value, &emb_d, &mut value, n)?;

        let mut gates = self.scratch(n * p.count)?;
        {
            let f = self.f("engram_gate")?;
            let (neu, c) = (u32_of(ne)?, u32_of(p.count)?);
            let mut b = s.inner.launch_builder(&f);
            b.arg(gates.raw_mut()).arg(key.raw()).arg(res.raw());
            b.arg(w.norm_key.raw()).arg(w.norm_query.raw());
            b.arg(&neu).arg(&c).arg(&p.eps);
            // SAFETY: matches `engram_gate(float*, const float*, const float*, const float*,
            // const float*, uint, uint, float)`; gates hold n × count, key and res n × width,
            // the norms width f32.
            unsafe { b.launch(grid2(p.count, n, 256, 0)) }?;
        }
        let mut gated = self.scratch(n * width)?;
        {
            let f = self.f("engram_gated")?;
            let (neu, c, tot) = (u32_of(ne)?, u32_of(p.count)?, (n * width) as u64);
            let mut b = s.inner.launch_builder(&f);
            b.arg(gated.raw_mut()).arg(value.raw()).arg(gates.raw());
            b.arg(&neu).arg(&c).arg(&tot);
            // SAFETY: matches `engram_gated(float*, const float*, const float*, uint, uint,
            // u64)`; gated holds n × width, value n × n_embd, gates n × count.
            unsafe { b.launch(self.k.grid_1d(n * width)) }?;
        }
        let mut normed = self.scratch(n * width)?;
        let norm = Some((&w.norm_conv, p.count));
        ops::rms_norm_f32(
            &self.k,
            &mut normed,
            &gated,
            norm,
            ne,
            n * p.count,
            p.eps,
            s,
        )?;
        let f = self.f("engram_conv")?;
        let (wu, ku, dil, hl, nn) = (
            u32_of(width)?,
            u32_of(p.conv_kernel)?,
            u32_of(p.ngram_size)?,
            u32_of(p.history())?,
            u32_of(n)?,
        );
        let mut b = s.inner.launch_builder(&f);
        b.arg(res.raw_mut()).arg(state.conv.raw_mut());
        if state.capture
            && let Some(sn) = state.snap.as_mut()
        {
            b.arg(sn.conv.raw_mut());
            b.arg(normed.raw()).arg(gated.raw()).arg(w.conv1d.raw());
            b.arg(&wu).arg(&ku).arg(&dil).arg(&hl).arg(&nn);
            // SAFETY: matches `engram_conv(float*×3, const float*×3, uint×5)`; `sn.conv` holds
            // ≥ n × width × hlen f32 (`cap >= n`), other buffers checked above.
            unsafe { b.launch(self.k.grid_1d(width)) }?;
        } else {
            b.arg(&NULL);
            b.arg(normed.raw()).arg(gated.raw()).arg(w.conv1d.raw());
            b.arg(&wu).arg(&ku).arg(&dil).arg(&hl).arg(&nn);
            // SAFETY: matches `engram_conv(float*×3, const float*×3, uint×5)` with null
            // `hist_snap`; res, normed, gated hold n × width, the history width × hlen (hlen ≤ 64,
            // checked at prepare) and conv1d width × kernel f32.
            unsafe { b.launch(self.k.grid_1d(width)) }?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod split_tests {
    use super::prefill_cpu_split;

    #[test]
    fn the_cpu_takes_the_experts_few_tokens_use() {
        let users = [40usize, 1, 2, 30, 1, 3];
        let mut m: Vec<usize> = (0..users.len()).collect();
        // CPU 60 µs a pair, upload 170 µs an expert: the CPU takes 1, 1, 2 (4 pairs, 240 µs)
        // while 3 uploads take 510 µs; adding the 3-user expert (420 µs) still lowers the later side.
        let k = prefill_cpu_split(&mut m, |e| users[e], 60e-6, 170e-6);
        assert_eq!(k, 4);
        assert!(m[..k].iter().all(|&e| users[e] <= 3));
        // No gain when every expert has many users.
        let mut m: Vec<usize> = (0..users.len()).collect();
        assert_eq!(prefill_cpu_split(&mut m, |_| 100, 60e-6, 170e-6), 0);
        // One expert: nothing to balance.
        let mut m = vec![3usize];
        assert_eq!(prefill_cpu_split(&mut m, |_| 1, 60e-6, 170e-6), 1);
    }
}
