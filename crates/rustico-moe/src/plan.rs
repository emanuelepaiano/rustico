//! Memory placement plan (APP.md §5.1, §6.7): given a VRAM budget and a context length, decides
//! what lives in VRAM, in host RAM and on disk, and how much VRAM is left for the expert cache.
//!
//! - **VRAM**: every weight read for each token (attention / DeltaNet / indexer, norms, mixers,
//!   router, shared expert, `lm_head`), the KV cache and indexer keys of the sparse-attention
//!   layers, the recurrent states, the activation workspace, and a reserve for the CUDA context
//!   and fragmentation. The MTP block only when speculative decoding uses it.
//! - **RAM**: the routed experts (read by the CPU kernels, cached in VRAM by frequency) and the
//!   token embedding (one row per token).
//! - **Disk**: the Engram table (≈ 20 GB), read through the mmap with a RAM cache.
//! - **Expert cache**: what remains of the budget, optionally capped by `--expert-cache`.
//!
//! The workspace estimate follows the scratch the CUDA backend allocates per op (see
//! `rustico_cuda::CudaBackend`); `rustico-cuda/tests/golden_gpu.rs` checks it against the memory
//! pool's measured peak. The plan contains only sizes: the backends and the expert cache apply it.

use rustico_backend::blocks::QsaDims;
use rustico_gguf::{GgmlType, TensorInfo};
use rustico_model::LayerKind;
use rustico_model::qwen4exp::Dims;

const MIB: u64 = 1 << 20;

/// Where a part of the model lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Vram,
    Ram,
    Disk,
    /// Not loaded (the MTP block without speculative decoding, layers past a test truncation).
    Unused,
}

impl Place {
    pub fn name(self) -> &'static str {
        match self {
            Place::Vram => "VRAM",
            Place::Ram => "RAM",
            Place::Disk => "disco",
            Place::Unused => "non caricato",
        }
    }
}

#[derive(Clone, Debug)]
pub struct PlanOptions {
    /// Bytes of VRAM rustico may use (`--vram-budget`).
    pub vram_budget: u64,
    /// Context length per sequence (`--ctx`).
    pub ctx: usize,
    /// Sequences whose state and KV are kept at the same time.
    pub n_seq: usize,
    /// Largest batch of tokens per forward (prefill chunk).
    pub max_batch: usize,
    /// Uncached experts uploaded per prefill group (`CudaOptions::prefill_group`); two groups
    /// are in VRAM at once.
    pub prefill_group: usize,
    /// RAM for cached Engram table rows (`--engram-cache`); the table stays on disk.
    pub engram_cache: u64,
    /// Storage type of the K and V cache.
    pub cache_k: GgmlType,
    pub cache_v: GgmlType,
    /// K/V rows in pinned RAM (`--kv-offload ram`): only the indexer keys and one layer's rows
    /// (the prefill window) stay in VRAM.
    pub kv_ram: bool,
    /// With `kv_ram`: VRAM slots per attention layer of the decode block cache
    /// (`CudaOptions::kv_cache_blocks`; a slot holds `kpool` K and V rows; 0: off).
    pub kv_cache_blocks: usize,
    /// Load the MTP block (speculative decoding).
    pub mtp: bool,
    /// Most RAM rustico may keep resident (`--ram-budget`: the routed experts and embedding it
    /// maps, the pinned K/V rows, the Engram row cache); `None` = no limit. The Engram row cache
    /// is cut to what is left; if the rest does not fit the plan fails.
    pub ram_budget: Option<u64>,
    /// Upper bound of the expert cache (`--expert-cache`); `None` = everything left.
    pub expert_cache: Option<u64>,
    /// Every routed expert in VRAM (`rustico_cuda::ExpertPlacement::Vram`): no expert cache to
    /// size, and none to borrow room from, so the scratch of a pass of `max_batch` rows
    /// ([`pass_scratch`]) must fit next to the weights. Fails if the budget is too small.
    pub experts_vram: bool,
    /// CUDA context, cuBLAS handles and fragmentation, outside the pool.
    pub reserve: u64,
    /// Only the first `n` layers (truncated models in tests).
    pub layers: Option<usize>,
}

impl PlanOptions {
    /// Defaults for one sequence: prefill chunks of 512, f32 KV (what the CUDA backend stores
    /// today), 650 MiB reserve (CUDA context ~350 MiB + margin, `docs/budget-decode.md`).
    pub fn new(vram_budget: u64, ctx: usize) -> Self {
        Self {
            vram_budget,
            ctx,
            n_seq: 1,
            max_batch: 512,
            prefill_group: 16,
            engram_cache: 256 * MIB,
            cache_k: GgmlType::F32,
            cache_v: GgmlType::F32,
            kv_ram: false,
            kv_cache_blocks: 4096,
            mtp: false,
            ram_budget: None,
            expert_cache: None,
            experts_vram: false,
            reserve: 650 * MIB,
            layers: None,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum PlanError {
    #[error(
        "VRAM budget too small: {need_mib} MiB needed without expert cache, budget {budget_mib} MiB \
         (largest parts: {detail})"
    )]
    BudgetTooSmall {
        need_mib: u64,
        budget_mib: u64,
        detail: String,
    },
    #[error(
        "RAM budget too small: {need_mib} MiB needed without the Engram row cache, budget \
         {budget_mib} MiB (largest parts: {detail})"
    )]
    RamBudgetTooSmall {
        need_mib: u64,
        budget_mib: u64,
        detail: String,
    },
    #[error("expert cache of {want_mib} MiB requested, only {free_mib} MiB left in the budget")]
    ExpertCacheTooLarge { want_mib: u64, free_mib: u64 },
    #[error("{0}")]
    Invalid(String),
}

/// One part of the plan.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub what: String,
    pub place: Place,
    pub bytes: u64,
}

/// Routed experts.
#[derive(Clone, Debug, PartialEq)]
pub struct Experts {
    pub n_expert: usize,
    /// Bytes of one expert (up + gate + down) per layer.
    pub per_layer: Vec<u64>,
    pub total: u64,
}

impl Experts {
    pub fn mean(&self) -> f64 {
        self.total as f64 / (self.per_layer.len() * self.n_expert).max(1) as f64
    }
}

/// Dynamic VRAM besides the weights, split as the CUDA backend allocates it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dynamic {
    /// K, V and indexer keys of every sparse-attention layer (only the indexer keys with the
    /// K/V rows in RAM).
    pub kv: u64,
    /// With the K/V rows in RAM: one layer's rows copied to VRAM for a prefill batch.
    pub kv_window: u64,
    /// With the K/V rows in RAM: the decode block caches of the attention layers.
    pub kv_block_cache: u64,
    /// DeltaNet and Engram states.
    pub states: u64,
    /// Graph activations (`Model::workspace`), logits included.
    pub workspace: u64,
    /// Peak scratch of one block op.
    pub op_scratch: u64,
    /// Dequantized weight tile of the prefill SGEMM.
    pub gemm_tile: u64,
    /// Two groups of uncached experts streamed to the GPU during a prefill.
    pub expert_stream: u64,
    /// The pool may serve a request with a cached block up to twice as large, and small
    /// buffers (positions, ids) are not listed: 10% of the parts above (measured: +0.2%); with
    /// the K/V rows in RAM at least `POOL_SLACK_MIN_KV_RAM` (the parts above shrink, the
    /// unlisted buffers of the full model do not: 128k in RAM overran a 10% reserve by MiBs).
    pub pool_slack: u64,
}

impl Dynamic {
    pub fn total(&self) -> u64 {
        self.kv
            + self.kv_window
            + self.kv_block_cache
            + self.states
            + self.workspace
            + self.op_scratch
            + self.gemm_tile
            + self.expert_stream
            + self.pool_slack
    }
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub options: PlanOptions,
    pub lines: Vec<Line>,
    pub dynamic: Dynamic,
    pub experts: Experts,
    /// VRAM taken by everything but the expert cache.
    pub vram_fixed: u64,
    pub expert_cache: u64,
}

impl Plan {
    /// Experts the cache holds, at the mean expert size.
    pub fn expert_slots(&self) -> usize {
        (self.expert_cache as f64 / self.experts.mean().max(1.0)) as usize
    }

    /// Cache slots per layer when every layer gets the same number (the CUDA backend's
    /// per-layer slabs): the cache bytes over the bytes of one expert of every layer.
    pub fn slots_per_layer(&self) -> usize {
        if self.options.experts_vram {
            return self.experts.n_expert;
        }
        let one_each: u64 = self.experts.per_layer.iter().sum();
        if one_each == 0 {
            return 0;
        }
        ((self.expert_cache / one_each) as usize).min(self.experts.n_expert)
    }

    /// Share of the routed experts' bytes the cache holds.
    pub fn cached_fraction(&self) -> f64 {
        if self.options.experts_vram {
            return 1.0;
        }
        self.expert_cache as f64 / self.experts.total.max(1) as f64
    }

    pub fn bytes_in(&self, place: Place) -> u64 {
        self.lines
            .iter()
            .filter(|l| l.place == place)
            .map(|l| l.bytes)
            .sum()
    }

    /// The plan as a Markdown table.
    pub fn to_markdown(&self) -> String {
        let mib = |b: u64| format!("{:.1}", b as f64 / MIB as f64);
        let o = &self.options;
        let mut s = format!(
            "## Piano di memoria\n\nBudget VRAM {} MiB{}, contesto {} token × {} sequenze, batch {}, \
             KV {}/{}{}.\n\n",
            mib(o.vram_budget),
            o.ram_budget
                .map(|b| format!(", budget RAM {} MiB", mib(b)))
                .unwrap_or_default(),
            o.ctx,
            o.n_seq,
            o.max_batch,
            o.cache_k.name(),
            o.cache_v.name(),
            if o.mtp { ", MTP caricato" } else { "" }
        );
        let cuda_kv = |t: GgmlType| {
            matches!(
                t,
                GgmlType::F32 | GgmlType::F16 | GgmlType::Q8_0 | GgmlType::Q4_0
            )
        };
        if !cuda_kv(o.cache_k) || !cuda_kv(o.cache_v) {
            s += "Nota: il backend CUDA tiene la KV in f32, f16, q8_0 o q4_0; gli altri tipi sono una \
                  proiezione (voce M5 \"KV quantizzata\").\n\n";
        }
        s += "| Parte | Dove | MiB |\n|---|---|---:|\n";
        for l in &self.lines {
            s += &format!("| {} | {} | {} |\n", l.what, l.place.name(), mib(l.bytes));
        }
        if o.experts_vram {
            s += &format!(
                "\n- Tutti gli esperti in VRAM ({} MiB): decode e prefill solo su GPU.\n\
                 - VRAM: {} MiB; RAM: {} MiB; disco: {} MiB.\n",
                mib(self.experts.total),
                mib(self.vram_fixed),
                mib(self.bytes_in(Place::Ram)),
                mib(self.bytes_in(Place::Disk)),
            );
            return s;
        }
        s += &format!(
            "| **cache esperti** | VRAM | **{}** |\n\n- VRAM senza cache esperti: {} MiB; \
             RAM: {} MiB; disco: {} MiB.\n- Cache esperti: ~{} esperti su {} ({:.1}% dei byte \
             degli esperti, {} MiB in totale; esperto medio {:.2} MiB).\n",
            mib(self.expert_cache),
            mib(self.vram_fixed),
            mib(self.bytes_in(Place::Ram)),
            mib(self.bytes_in(Place::Disk)),
            self.expert_slots(),
            self.experts.per_layer.len() * self.experts.n_expert,
            100.0 * self.cached_fraction(),
            mib(self.experts.total),
            self.experts.mean() / MIB as f64,
        );
        s
    }
}

/// Placement-oriented role of a tensor, from its name (also used by `rustico inspect`).
pub fn role(name: &str) -> &'static str {
    let n = name.rsplit_once("blk.").map_or(name, |(_, rest)| rest);
    if n.contains("_exps") {
        "routed experts"
    } else if n.contains("_shexp") {
        "shared expert"
    } else if n.contains("ffn_gate_inp") {
        "router"
    } else if name.starts_with("token_embd") {
        "token embedding"
    } else if name.starts_with("output") && !name.starts_with("output_norm") {
        "lm head"
    } else if name.starts_with("per_layer_token_embd") || n.contains(".ple_") {
        // Engram n-gram embedding: llama.cpp calls it "ple" (per-layer embedding).
        "engram"
    } else if n.contains("norm") {
        "norms"
    } else if n.contains("attn") || n.contains("ssm") || n.contains("idx") || n.contains("indexer")
    {
        "attention / linear attention"
    } else {
        "other"
    }
}

fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

fn row_bytes(ty: GgmlType, n: usize) -> Result<u64, PlanError> {
    ty.row_bytes(n as u64)
        .ok_or_else(|| PlanError::Invalid(format!("{n} values do not fill {} blocks", ty.name())))
}

/// Bytes the CUDA memory pool takes for a request (`rustico_cuda::size_class`: multiples of
/// 512 B up to 1 MiB, of 64 KiB up to 4 MiB, of 2 MiB above).
fn pool_bytes(bytes: usize) -> u64 {
    let r = if bytes <= MIB as usize {
        512
    } else if bytes <= 4 * MIB as usize {
        64 << 10
    } else {
        2 * MIB as usize
    };
    (bytes.max(1).div_ceil(r) * r) as u64
}

/// Smallest pool reserve of a plan with the K/V rows in RAM.
const POOL_SLACK_MIN_KV_RAM: u64 = 192 * MIB;

/// Pool bytes of buffers of these f32 counts.
fn buffers(f32s: &[usize]) -> u64 {
    f32s.iter().map(|&n| pool_bytes(n * 4)).sum()
}

/// The CUDA backend's largest per-op scratch for a batch of `b` tokens: the buffers each op of
/// `rustico_cuda::CudaBackend` holds at the same time, rounded as the pool does.
fn op_scratch(d: &Dims, layers: &[LayerKind], ff: usize, sff: usize, o: &PlanOptions) -> u64 {
    let (b, ctx) = (o.max_batch, o.ctx);
    let (w, ne) = (d.hc.width(), d.n_embd);
    let (lr, cnt) = (d.hc.low_rank, d.hc.count);
    let hc = buffers(&[b * w, b * (lr + cnt), b * lr, b * w]);
    let dl = &d.delta;
    let (ch, vd, nv) = (dl.conv_channels(), dl.v_dim(), dl.n_v_heads);
    let delta = buffers(&[
        b * (ch + vd),
        b * 2 * nv,
        b * nv,
        b * nv,
        b * ch,
        b * vd,
        b * vd,
    ]);
    let attn = |a: &QsaDims| {
        let nblk = ctx.div_ceil(a.kpool);
        let stride = a.top_k + a.kpool;
        let idx = a.idx_n_head * a.idx_head_dim;
        let qd = a.q_dim();
        // Partial results of the split attention (64 tokens per launch, 64 cells per split).
        let part = 64.min(b) * a.n_head * stride.div_ceil(64) * (a.head_dim + 2);
        // Rows in RAM are converted in VRAM first (`kv_store`).
        let kv_tmp = if o.kv_ram {
            let rb = |t| row_bytes(t, a.kv_dim()).map_or(4 * a.kv_dim(), |r| r as usize);
            pool_bytes(b * rb(o.cache_k).max(rb(o.cache_v)))
        } else {
            0
        };
        kv_tmp
            + buffers(&[
                part,
                b * a.kv_dim(),
                4 * b,
                b * 2 * qd,
                b * qd,
                b * qd,
                b * a.kv_dim(),
                b * a.kv_dim(),
                (a.kpool + b) * a.idx_head_dim,
                nblk.min(b / a.kpool + 1) * a.idx_head_dim,
                4 * (b / a.kpool + 1),
                b * idx,
                b * idx,
                b * nblk,
                b * stride,
                b,
                b * qd,
            ])
    };
    let sparse = layers
        .iter()
        .filter_map(|l| match *l {
            LayerKind::SparseAttention { compress_ratio } => Some(attn(&QsaDims {
                kpool: compress_ratio as usize,
                ..d.attn
            })),
            LayerKind::Recurrent => None,
        })
        .max()
        .unwrap_or(0);
    let np = b * d.moe.n_used;
    let moe = buffers(&[
        b * d.moe.n_expert,
        np,
        np,
        np,
        np * ne,
        np * ff,
        np * ff,
        np * ff,
        np * ne,
        b * sff,
        b * sff,
        b * sff,
        b * ne,
        b,
    ]);
    let engram = d.engram.as_ref().map_or(0, |(_, p)| {
        buffers(&[
            b * p.n_heads() * p.head_dim,
            b * p.width(),
            b * ne,
            b * p.count,
            b * p.width(),
            b * p.width(),
        ])
    });
    [hc, delta, sparse, moe, engram]
        .into_iter()
        .max()
        .unwrap_or(0)
}

/// The weight arena of `rustico_cuda::WeightArena`: alignment, chunk size, and the size from
/// which a tensor gets its own pool buffer.
const ARENA_ALIGN: u64 = 256;
const ARENA_CHUNK: u64 = 64 * MIB;
const ARENA_OWN_MIN: u64 = 16 * MIB;

/// Bytes the SGEMM path dequantizes at once (`rustico_cuda::quant`, allocated lazily on prefill).
pub const GEMM_TILE: u64 = 16 * MIB;

/// Scratch of a prefill pass per row, and its fixed part: with layer-major prefill and
/// direct-indexed MMQ scatter ~51 KiB per row (`res + x + y + xq`), plus ~224 MiB for the
/// sub-chunk mixer scratch, the prefill ring and the group MMQ buffers.
pub const PASS_BYTES_PER_ROW: usize = 68 << 10;
pub const PASS_MARGIN: usize = 288 << 20;

/// VRAM a prefill pass of `rows` rows may take beyond the weights, states and activations.
pub fn pass_scratch(rows: usize) -> u64 {
    (rows * PASS_BYTES_PER_ROW + PASS_MARGIN) as u64
}

/// The plan for the model whose tensors are `tensors`.
pub fn plan<'a>(
    tensors: impl IntoIterator<Item = &'a TensorInfo>,
    d: &Dims,
    o: &PlanOptions,
) -> Result<Plan, PlanError> {
    if o.ctx == 0 || o.max_batch == 0 || o.n_seq == 0 {
        return Err(PlanError::Invalid(
            "ctx, max_batch and n_seq must be at least 1".into(),
        ));
    }
    let n_layer = o.layers.map_or(d.layers.len(), |l| l.min(d.layers.len()));
    let layers = &d.layers[..n_layer];
    let n_expert = d.moe.n_expert;

    // Weights, grouped by (role, place).
    let mut groups: Vec<(String, Place, u64)> = Vec::new();
    let mut add = |what: String, place: Place, bytes: u64| match groups
        .iter_mut()
        .find(|g| g.0 == what && g.1 == place)
    {
        Some(g) => g.2 += bytes,
        None => groups.push((what, place, bytes)),
    };
    let mut per_layer = vec![0u64; n_layer + usize::from(o.mtp)];
    let (mut ff, mut sff) = (0usize, 0usize);
    let mut arena_used = 0u64;
    for t in tensors {
        let r = role(&t.name);
        let layer = layer_of(&t.name);
        let mtp = layer.is_some_and(|l| l >= d.layers.len());
        let cut = layer.is_some_and(|l| l >= n_layer && l < d.layers.len());
        let place = if cut || (mtp && !o.mtp) {
            Place::Unused
        } else {
            match r {
                "routed experts" if o.experts_vram => Place::Vram,
                "routed experts" => Place::Ram,
                "token embedding" => Place::Ram,
                "engram" if t.name.starts_with("per_layer_token_embd") => Place::Disk,
                _ => Place::Vram,
            }
        };
        if place != Place::Unused && r == "routed experts" {
            let l = if mtp {
                n_layer
            } else {
                layer.expect("expert tensors are per layer")
            };
            per_layer[l] += t.n_bytes() / n_expert as u64;
            if !mtp && t.name.contains("ffn_up_exps") {
                ff = t.dims[1] as usize;
            }
        }
        if t.name.contains("ffn_up_shexp") {
            sff = t.dims[1] as usize;
        }
        let what = if mtp {
            format!("MTP ({r})")
        } else {
            r.to_string()
        };
        // Tensors in VRAM: large ones get a pool buffer each, the others are packed into the
        // weight arena (`rustico_cuda::WeightArena`).
        let bytes = match place {
            Place::Vram if t.n_bytes() >= ARENA_OWN_MIN => pool_bytes(t.n_bytes() as usize),
            Place::Vram => {
                let b = t.n_bytes().max(1).next_multiple_of(ARENA_ALIGN);
                arena_used += b;
                b
            }
            _ => t.n_bytes(),
        };
        add(what, place, bytes);
    }
    // Unused tail of the arena chunks.
    let arena_free = arena_used.div_ceil(ARENA_CHUNK) * ARENA_CHUNK - arena_used;
    if arena_free > 0 {
        groups.push((
            "arena pesi (spazio libero)".to_string(),
            Place::Vram,
            arena_free,
        ));
    }
    let experts = Experts {
        n_expert,
        total: per_layer.iter().sum::<u64>() * n_expert as u64,
        per_layer,
    };

    // KV cache and indexer keys (as the CUDA backend stores them: K and V per position, one
    // pooled key per block, the raw keys of the incomplete block).
    let (mut kv, mut kv_window, mut kv_host, mut kv_block_cache) = (0u64, 0u64, 0u64, 0u64);
    for l in layers {
        if let LayerKind::SparseAttention { compress_ratio } = *l {
            let a = QsaDims {
                kpool: compress_ratio as usize,
                ..d.attn
            };
            let ih = a.idx_head_dim;
            let k = row_bytes(o.cache_k, a.kv_dim())? as usize * o.ctx;
            let v = row_bytes(o.cache_v, a.kv_dim())? as usize * o.ctx;
            kv += buffers(&[o.ctx.div_ceil(a.kpool) * ih, a.kpool * ih]);
            if o.kv_ram {
                kv_host += (k + v) as u64;
                kv_window = kv_window.max(pool_bytes(k) + pool_bytes(v));
                // As `CudaBackend::kv_block_cache`: slots (at most one per block of the
                // context), their K and V rows and maps, made only when slots ≥ 1024.
                let nb = o.ctx.div_ceil(a.kpool);
                let slots = o.kv_cache_blocks.min(nb);
                if slots >= 1024 {
                    let rows = |t| row_bytes(t, a.kv_dim()).map(|r| r as usize * slots * a.kpool);
                    kv_block_cache += pool_bytes(rows(o.cache_k)?)
                        + pool_bytes(rows(o.cache_v)?)
                        + 2 * pool_bytes(4 * nb)
                        + 3 * pool_bytes(4 * slots)
                        + pool_bytes(8);
                }
            } else {
                kv += pool_bytes(k) + pool_bytes(v);
            }
        }
    }
    kv *= o.n_seq as u64;
    kv_host *= o.n_seq as u64;
    kv_block_cache *= o.n_seq as u64;
    let dl = &d.delta;
    let delta_state = buffers(&[
        dl.n_v_heads * dl.head_dim * dl.head_dim,
        dl.conv_channels() * (dl.conv_kernel - 1),
    ]);
    let n_rec = layers
        .iter()
        .filter(|l| **l == LayerKind::Recurrent)
        .count() as u64;
    let engram_state = match &d.engram {
        Some((il, p)) if *il < n_layer => buffers(&[p.width() * p.history()]),
        _ => 0,
    };
    let states = (n_rec * delta_state + engram_state) * o.n_seq as u64;
    let b = o.max_batch;
    let workspace = buffers(&[
        b * d.n_embd,
        b * d.n_embd,
        b * d.hc.width(),
        b * d.hc.count,
        d.hc.width(),
        b.min(rustico_model::qwen4exp::LOGIT_ROWS) * d.n_vocab,
    ]);
    let mut op_scratch = op_scratch(d, layers, ff, sff, o);
    if o.experts_vram {
        op_scratch = op_scratch.max(pass_scratch(o.max_batch));
    }
    // The largest expert of any layer, one pool buffer per matrix (gate, up, down).
    let one_expert = experts.per_layer.iter().max().copied().unwrap_or(0) / 3;
    let expert_stream = if o.experts_vram {
        0
    } else {
        2 * o.prefill_group as u64 * 3 * pool_bytes(one_expert as usize)
    };
    let dynamic = Dynamic {
        kv,
        kv_window,
        kv_block_cache,
        states,
        workspace,
        op_scratch,
        gemm_tile: GEMM_TILE,
        expert_stream,
        pool_slack: {
            let s = (kv + kv_window + kv_block_cache + states + workspace + op_scratch) / 10;
            if o.kv_ram {
                s.max(POOL_SLACK_MIN_KV_RAM)
            } else {
                s
            }
        },
    };

    let mut lines: Vec<Line> = groups
        .into_iter()
        .map(|(what, place, bytes)| Line { what, place, bytes })
        .collect();
    let order = |p: Place| match p {
        Place::Vram => 0,
        Place::Ram => 1,
        Place::Disk => 2,
        Place::Unused => 3,
    };
    lines.sort_by(|a, b| {
        order(a.place)
            .cmp(&order(b.place))
            .then(b.bytes.cmp(&a.bytes))
    });
    let kv_what = if o.kv_ram {
        format!("chiavi indexer ({} token; K/V in RAM)", o.ctx)
    } else {
        format!("KV + chiavi indexer ({} token)", o.ctx)
    };
    let dyn_lines = [
        (kv_what, dynamic.kv),
        (
            "finestra K/V di un layer (prefill)".to_string(),
            dynamic.kv_window,
        ),
        (
            format!(
                "cache blocchi K/V del decode ({} slot/layer)",
                o.kv_cache_blocks
            ),
            dynamic.kv_block_cache,
        ),
        ("stati DeltaNet + Engram".to_string(), dynamic.states),
        (
            format!("attivazioni (batch {b})"),
            dynamic.workspace + dynamic.op_scratch,
        ),
        ("riserva del pool (10%)".to_string(), dynamic.pool_slack),
        ("tile SGEMM prefill".to_string(), dynamic.gemm_tile),
        (
            format!("esperti in streaming (prefill, 2 × {})", o.prefill_group),
            dynamic.expert_stream,
        ),
        ("contesto CUDA + margine".to_string(), o.reserve),
    ];
    let at = lines
        .iter()
        .position(|l| l.place != Place::Vram)
        .unwrap_or(lines.len());
    let dyn_lines = dyn_lines.into_iter().filter(|(_, b)| *b > 0);
    for (i, (what, bytes)) in dyn_lines.enumerate() {
        lines.insert(
            at + i,
            Line {
                what,
                place: Place::Vram,
                bytes,
            },
        );
    }
    if kv_host > 0 {
        let at = lines
            .iter()
            .position(|l| matches!(l.place, Place::Disk | Place::Unused))
            .unwrap_or(lines.len());
        lines.insert(
            at,
            Line {
                what: format!("K/V in RAM pinned ({} token)", o.ctx),
                place: Place::Ram,
                bytes: kv_host,
            },
        );
    }
    let mut engram_cache = o.engram_cache;
    if let Some(budget) = o.ram_budget {
        let ram_fixed: u64 = lines
            .iter()
            .filter(|l| l.place == Place::Ram)
            .map(|l| l.bytes)
            .sum();
        if ram_fixed > budget {
            let mut big: Vec<&Line> = lines.iter().filter(|l| l.place == Place::Ram).collect();
            big.sort_by_key(|l| std::cmp::Reverse(l.bytes));
            let detail = big
                .iter()
                .take(3)
                .map(|l| format!("{} {} MiB", l.what, l.bytes / MIB))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(PlanError::RamBudgetTooSmall {
                need_mib: ram_fixed.div_ceil(MIB),
                budget_mib: budget / MIB,
                detail,
            });
        }
        engram_cache = engram_cache.min(budget - ram_fixed);
    }
    if d.engram.is_some() && engram_cache > 0 {
        let at = lines
            .iter()
            .position(|l| matches!(l.place, Place::Disk | Place::Unused))
            .unwrap_or(lines.len());
        lines.insert(
            at,
            Line {
                what: "cache righe Engram".to_string(),
                place: Place::Ram,
                bytes: engram_cache,
            },
        );
    }
    let vram_fixed: u64 = lines
        .iter()
        .filter(|l| l.place == Place::Vram)
        .map(|l| l.bytes)
        .sum();

    if vram_fixed > o.vram_budget {
        let mut big: Vec<&Line> = lines.iter().filter(|l| l.place == Place::Vram).collect();
        big.sort_by_key(|l| std::cmp::Reverse(l.bytes));
        let detail = big
            .iter()
            .take(3)
            .map(|l| format!("{} {} MiB", l.what, l.bytes / MIB))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(PlanError::BudgetTooSmall {
            need_mib: vram_fixed.div_ceil(MIB),
            budget_mib: o.vram_budget / MIB,
            detail,
        });
    }
    let free = o.vram_budget - vram_fixed;
    let expert_cache = match o.expert_cache {
        _ if o.experts_vram => 0,
        Some(want) if want > free => {
            return Err(PlanError::ExpertCacheTooLarge {
                want_mib: want.div_ceil(MIB),
                free_mib: free / MIB,
            });
        }
        Some(want) => want,
        None => free.min(experts.total),
    };
    let mut options = o.clone();
    options.engram_cache = engram_cache;
    Ok(Plan {
        options,
        lines,
        dynamic,
        experts,
        vram_fixed,
        expert_cache,
    })
}

/// A budget flag: `auto` (also `none`, `unlimited`) means no limit, otherwise a size as in
/// [`parse_size`].
pub fn parse_budget(s: &str) -> Result<Option<u64>, PlanError> {
    match s.trim().to_ascii_lowercase().as_str() {
        "auto" | "none" | "unlimited" => Ok(None),
        _ => parse_size(s).map(Some),
    }
}

/// Parses a size like `5.5G`, `512M`, `2048K` or a plain number of bytes (binary units).
pub fn parse_size(s: &str) -> Result<u64, PlanError> {
    let s = s.trim();
    let (num, mul) = match s.char_indices().last() {
        Some((i, c)) if c.is_ascii_alphabetic() => {
            let unit = &s[i..];
            let m = match unit.to_ascii_uppercase().as_str() {
                "K" => 1u64 << 10,
                "M" => 1 << 20,
                "G" => 1 << 30,
                "T" => 1 << 40,
                _ => return Err(PlanError::Invalid(format!("unit of size {s:?}"))),
            };
            (&s[..i], m)
        }
        _ => (s, 1),
    };
    let v: f64 = num
        .trim()
        .parse()
        .map_err(|_| PlanError::Invalid(format!("size {s:?}")))?;
    if !(v.is_finite() && v >= 0.0) {
        return Err(PlanError::Invalid(format!("size {s:?}")));
    }
    Ok((v * mul as f64) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustico_backend::blocks::{DeltaNetDims, HcDims, MoeDims, Rope};

    fn dims() -> Dims {
        Dims {
            n_embd: 64,
            n_vocab: 1000,
            hc: HcDims {
                n_embd: 64,
                count: 2,
                low_rank: 32,
                eps: 1e-6,
            },
            delta: DeltaNetDims {
                n_k_heads: 1,
                n_v_heads: 2,
                head_dim: 32,
                conv_kernel: 4,
                eps: 1e-6,
            },
            attn: QsaDims {
                n_head: 2,
                n_head_kv: 1,
                head_dim: 32,
                eps: 1e-6,
                rope: Rope {
                    n_dims: 32,
                    freq_base: 1e4,
                    sections: [0; 4],
                    interleaved: false,
                },
                idx_n_head: 1,
                idx_head_dim: 32,
                kpool: 4,
                top_k: 16,
            },
            moe: MoeDims {
                n_expert: 4,
                n_used: 2,
            },
            engram: None,
            layers: vec![
                LayerKind::Recurrent,
                LayerKind::SparseAttention { compress_ratio: 4 },
            ],
        }
    }

    fn t(name: &str, dims: &[u64]) -> TensorInfo {
        TensorInfo {
            name: name.into(),
            dims: dims.to_vec(),
            ty: GgmlType::F32,
            offset: 0,
        }
    }

    fn tensors() -> Vec<TensorInfo> {
        vec![
            t("token_embd.weight", &[64, 1000]),
            t("output.weight", &[64, 1000]),
            t("blk.0.attn_qkv.weight", &[64, 128]),
            t("blk.0.ffn_up_exps.weight", &[64, 32, 4]),
            t("blk.0.ffn_down_exps.weight", &[32, 64, 4]),
            t("blk.1.attn_q.weight", &[64, 128]),
            t("blk.1.ffn_up_exps.weight", &[64, 32, 4]),
            t("blk.1.ffn_up_shexp.weight", &[64, 48]),
            t("blk.2.attn_q.weight", &[64, 128]), // MTP
            t("per_layer_token_embd.weight", &[32, 5000]),
        ]
    }

    const BUDGET: u64 = 800 * MIB;

    #[test]
    fn places_and_sizes() {
        let d = dims();
        let p = plan(&tensors(), &d, &PlanOptions::new(BUDGET, 100)).unwrap();
        let find = |w: &str| p.lines.iter().find(|l| l.what == w).unwrap().clone();
        assert_eq!(find("token embedding").place, Place::Ram);
        assert_eq!(find("lm head").place, Place::Vram);
        assert_eq!(find("engram").place, Place::Disk);
        assert_eq!(
            find("MTP (attention / linear attention)").place,
            Place::Unused
        );
        let ex = find("routed experts");
        assert_eq!((ex.place, ex.bytes), (Place::Ram, 4 * 64 * 32 * 4 * 3));
        assert_eq!(p.experts.per_layer, [64 * 32 * 4 * 2, 64 * 32 * 4]);
        assert_eq!(p.experts.total, ex.bytes);
        // One sparse layer: K + V f32 (32 values each) per position, one pooled key per 4
        // positions, the 4 raw keys of the incomplete block.
        // (each buffer rounded to the pool's 512-byte classes)
        assert_eq!(
            p.dynamic.kv,
            pool_bytes(100 * 32 * 4) * 2 + pool_bytes(25 * 32 * 4) + pool_bytes(4 * 32 * 4)
        );
        assert_eq!(
            p.dynamic.states,
            pool_bytes(2 * 32 * 32 * 4) + pool_bytes(128 * 3 * 4)
        );
        // all experts fit: the cache takes only what it can use
        assert_eq!(p.expert_cache, p.experts.total);
        assert!((p.cached_fraction() - 1.0).abs() < 1e-12);
        assert_eq!(
            p.vram_fixed + p.expert_cache + (BUDGET - p.vram_fixed - p.expert_cache),
            BUDGET
        );
        assert!(p.to_markdown().contains("| lm head | VRAM |"));

        // MTP loaded on demand; q8_0 KV is smaller
        let mut o = PlanOptions::new(1 << 30, 100);
        o.mtp = true;
        o.cache_k = GgmlType::Q8_0;
        o.cache_v = GgmlType::Q8_0;
        let q = plan(&tensors(), &d, &o).unwrap();
        assert_eq!(
            q.lines
                .iter()
                .find(|l| l.what.starts_with("MTP"))
                .unwrap()
                .place,
            Place::Vram
        );
        assert_eq!(
            q.dynamic.kv,
            pool_bytes(100 * 34) * 2 + pool_bytes(25 * 32 * 4) + pool_bytes(4 * 32 * 4)
        );
    }

    #[test]
    fn all_experts_in_vram() {
        let d = dims();
        let mut o = PlanOptions::new(2 << 30, 100);
        let hybrid = plan(&tensors(), &d, &o).unwrap();
        o.experts_vram = true;
        let p = plan(&tensors(), &d, &o).unwrap();
        let ex = p.lines.iter().find(|l| l.what == "routed experts").unwrap();
        assert_eq!(ex.place, Place::Vram);
        // Counted once: with the weights, not as a cache too.
        assert_eq!((p.expert_cache, p.dynamic.expert_stream), (0, 0));
        assert_eq!(p.experts, hybrid.experts);
        assert_eq!(p.slots_per_layer(), p.experts.n_expert);
        assert_eq!(p.cached_fraction(), 1.0);
        assert!(p.bytes_in(Place::Ram) + ex.bytes <= hybrid.bytes_in(Place::Ram));
        assert!(p.dynamic.op_scratch >= pass_scratch(o.max_batch));
        assert!(p.to_markdown().contains("Tutti gli esperti in VRAM"));
        // Exactly enough, then one byte less.
        o.vram_budget = p.vram_fixed;
        assert!(plan(&tensors(), &d, &o).is_ok());
        o.vram_budget -= 1;
        assert!(matches!(
            plan(&tensors(), &d, &o),
            Err(PlanError::BudgetTooSmall { .. })
        ));
    }

    #[test]
    fn budget_errors_and_cap() {
        let d = dims();
        let e = plan(&tensors(), &d, &PlanOptions::new(100 * MIB, 100)).unwrap_err();
        assert!(
            matches!(
                e,
                PlanError::BudgetTooSmall {
                    budget_mib: 100,
                    ..
                }
            ),
            "{e}"
        );
        let mut o = PlanOptions::new(1 << 30, 100);
        o.expert_cache = Some(10 << 30);
        assert!(matches!(
            plan(&tensors(), &d, &o).unwrap_err(),
            PlanError::ExpertCacheTooLarge { .. }
        ));
        o.expert_cache = Some(1000);
        assert_eq!(plan(&tensors(), &d, &o).unwrap().expert_cache, 1000);
        // a truncated plan drops later layers
        o.layers = Some(1);
        o.expert_cache = None;
        let p = plan(&tensors(), &d, &o).unwrap();
        assert_eq!(p.experts.per_layer.len(), 1);
        assert_eq!(p.dynamic.kv, 0);
    }

    #[test]
    fn the_ram_budget_cuts_the_engram_cache_and_can_fail() {
        let mut d = dims();
        d.engram = Some((
            1,
            rustico_backend::blocks::EngramParams {
                n_embd: 64,
                count: 2,
                eps: 1e-6,
                ngram_size: 2,
                heads_per_ngram: 1,
                head_dim: 8,
                conv_kernel: 4,
                eos: 0,
                multipliers: vec![1],
                offsets: vec![0],
                vocab_sizes: vec![10],
            },
        ));
        let engram = |p: &Plan| {
            p.lines
                .iter()
                .find(|l| l.what == "cache righe Engram")
                .map(|l| l.bytes)
        };
        let free = plan(&tensors(), &d, &PlanOptions::new(BUDGET, 100)).unwrap();
        assert_eq!(engram(&free), Some(256 * MIB));
        let fixed = free.bytes_in(Place::Ram) - 256 * MIB;
        // 10 MiB over what the mapped weights need: the row cache gets exactly that
        let mut o = PlanOptions::new(BUDGET, 100);
        o.ram_budget = Some(fixed + 10 * MIB);
        let p = plan(&tensors(), &d, &o).unwrap();
        assert_eq!(engram(&p), Some(10 * MIB));
        assert_eq!(p.options.engram_cache, 10 * MIB);
        assert_eq!(p.bytes_in(Place::Ram), fixed + 10 * MIB);
        // exactly the fixed part: no row cache line at all
        o.ram_budget = Some(fixed);
        assert_eq!(engram(&plan(&tensors(), &d, &o).unwrap()), None);
        // less than the fixed part: the plan fails and names the biggest parts
        o.ram_budget = Some(fixed - 1);
        match plan(&tensors(), &d, &o).unwrap_err() {
            PlanError::RamBudgetTooSmall { detail, .. } => {
                assert!(detail.contains("routed experts"), "{detail}")
            }
            e => panic!("{e}"),
        }
    }

    #[test]
    fn budgets_parse_auto_as_no_limit() {
        for s in ["auto", "AUTO", " unlimited ", "none"] {
            assert_eq!(parse_budget(s).unwrap(), None, "{s}");
        }
        assert_eq!(parse_budget("8G").unwrap(), Some(8 << 30));
        assert!(parse_budget("lots").is_err());
    }

    #[test]
    fn sizes_parse() {
        assert_eq!(
            parse_size("5.5G").unwrap(),
            (5.5 * (1u64 << 30) as f64) as u64
        );
        assert_eq!(parse_size("512m").unwrap(), 512 << 20);
        assert_eq!(parse_size("4096").unwrap(), 4096);
        assert!(parse_size("5X").is_err());
        assert!(parse_size("-1G").is_err());
    }
}
