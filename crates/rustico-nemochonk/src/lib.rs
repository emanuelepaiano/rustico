//! NemoChonk on a device: dense matrices, norms, GDP, sparse attention and the resident
//! experts of every MoE layer run there; the router's choice, the indexer's cell selection and
//! the other experts run on the host; which ones are resident follows the text
//! ([`NemoChonk::adapt`]). A call takes up to `chunk` tokens of one sequence, which
//! go through each layer together. A sequence is a [`State`]. The backend is a [`NemoDevice`].

mod adapt;
mod device;
mod mtp;

pub use device::{GdpBuffers, NemoDevice, gdp_scratch_len};
pub use rustico_cpu::reference::nemochonk::GdpDims;

use adapt::{Adaptive, Swap};
use rustico_cpu::kernels::experts::{ExpertTensor, Pair};
use rustico_cpu::kernels::mxfp4::LatentExperts;
use rustico_cpu::pager::Pager;
use rustico_cpu::reference::Matrix;
use rustico_cpu::reference::nemochonk::top_cells;
use rustico_cpu::threads::ThreadPool;
use rustico_gguf::{GgmlType, GgufModel};
use rustico_model::nemochonk::{Ffn, Mixer, NemoChonkConfig};

/// Below this the sum of the chosen experts' probabilities is not divided by (as the reference).
const MIN_WEIGHT_SUM: f32 = 6.103_515_6e-5;
/// Tokens whose indexer scores are fetched in one device pass during sparse prefill (`> top_k`).
const INDEX_BATCH: usize = 16;

enum WeightData<B> {
    Raw(B),
    Packed(B, B),
}

/// A weight matrix (or vector) on the device.
struct Weight<B> {
    data: WeightData<B>,
    ty: GgmlType,
    rows: usize,
    cols: usize,
}

impl<B> Weight<B> {
    fn raw(&self) -> &B {
        match &self.data {
            WeightData::Raw(b) => b,
            WeightData::Packed(_, _) => panic!("expected raw 1D/small weight buffer"),
        }
    }
}

struct Norm<B> {
    w: Weight<B>,
    b: Weight<B>,
}

struct Streams<B> {
    read: Weight<B>,
    mix: Weight<B>,
    write: Weight<B>,
    norm: Weight<B>,
}

struct Gdp<B> {
    q: Weight<B>,
    k: Weight<B>,
    v: Weight<B>,
    alpha: Weight<B>,
    beta: Weight<B>,
    gate: Weight<B>,
    out: Weight<B>,
    conv: Weight<B>,
    dt: Weight<B>,
    a: Weight<B>,
    norm: Weight<B>,
}

struct Attention<B> {
    q: Weight<B>,
    k: Weight<B>,
    v: Weight<B>,
    out: Weight<B>,
    index_k: Weight<B>,
    index_norm: Norm<B>,
    q_b: Weight<B>,
    q_norm: Norm<B>,
    proj: Weight<B>,
}

enum MixerWeights<B> {
    Gdp(Box<Gdp<B>>),
    Attention(Box<Attention<B>>),
}

struct Moe<B> {
    read: Weight<B>,
    pre_norm: Weight<B>,
    gate: Weight<B>,
    bias: Vec<f32>,
    latent_down: Weight<B>,
    latent_up: Weight<B>,
    routed_norm: Weight<B>,
    /// The resident experts on the device (none: no buffers), one after the other.
    experts: Option<(B, B)>,
    /// Where expert `e` is among the resident ones, if it is one.
    slot: Vec<Option<u32>>,
    hidden: usize,
    up_name: String,
    down_name: String,
}

struct FeedForward<B> {
    io: Streams<B>,
    up: Weight<B>,
    down: Weight<B>,
    moe: Option<Moe<B>>,
}

struct Layer<B> {
    attn: Streams<B>,
    mixer: MixerWeights<B>,
    ffn: Option<FeedForward<B>>,
}

/// Activations of one token, reused by every layer.
struct Work<B> {
    embd: B,
    streams: B,
    sum: B,
    x: B,
    routed: B,
    mixed: B,
    hidden: B,
    y: B,
    shared: B,
    // GDP
    q: B,
    k: B,
    v: B,
    alpha: B,
    beta: B,
    gate: B,
    gdp_scratch: B,
    gdp_out: B,
    // attention
    q_one: B,
    out_one: B,
    iq_one: B,
    weights_one: B,
    aq: B,
    ak: B,
    av: B,
    index_raw: B,
    index_key: B,
    normed: B,
    iq: B,
    weights: B,
    score: B,
    ids: B,
    attn_scratch: B,
    attn_out: B,
    // MoE
    logits: B,
    latent: B,
    route_buf: B,
    experts_out: B,
    experts_pairs: B,
    experts_scratch: B,
    combine_meta: B,
    routed_sum: B,
    routed_out: B,
    out: B,
    last: B,
    argmax_scratch: B,
}

/// Sees an activation: name, layer, values.
pub type Trace<'a> = &'a mut dyn FnMut(&str, usize, &[f32]);
/// May replace the streams a layer leaves: layer, streams.
pub type AfterLayer<'a> = &'a mut dyn FnMut(usize, &mut [f32]);

/// What a layer remembers of a sequence.
enum LayerState<B> {
    Gdp {
        conv: B,
        ssm: B,
    },
    /// Keys, values and indexer keys of every past token.
    Attention {
        keys: B,
        values: B,
        index: B,
    },
}

/// One sequence.
pub struct State<B> {
    layers: Vec<LayerState<B>>,
    pos: usize,
    mtp: Option<mtp::MtpState<B>>,
    /// Attached image embeddings for multimodal prefill: `(start_pos, n_tokens, embeds)`.
    media: Vec<(usize, usize, std::sync::Arc<Vec<f32>>)>,
}

impl<B> State<B> {
    /// Tokens seen.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Registers pre-encoded image embeddings on this state for multimodal prefill.
    pub fn attach_media(&mut self, media: Vec<(usize, usize, std::sync::Arc<Vec<f32>>)>) {
        self.media = media;
    }

    /// Convolution history and SSM of every GDP layer.
    fn recurrent(&self) -> impl Iterator<Item = (&B, &B)> {
        self.layers.iter().filter_map(|l| match l {
            LayerState::Gdp { conv, ssm } => Some((conv, ssm)),
            LayerState::Attention { .. } => None,
        })
    }
}

/// What takes a sequence back into the middle of its last [`NemoChonk::verify`] call: the
/// recurrent states from before it and, per layer, what the recurrence read during it. The rest of
/// a layer keeps nothing, so going back runs the recurrences alone.
struct Undo<B> {
    layers: Vec<UndoGdp<B>>,
    /// The logits of every token.
    logits: B,
    /// Scratch for device-side `argmax_rows` across `max_tokens` rows.
    argmax_scratch: B,
    max_tokens: usize,
    /// Position before the call, and its tokens.
    pos: usize,
    tokens: usize,
}

struct UndoGdp<B> {
    conv: B,
    ssm: B,
    q: B,
    k: B,
    v: B,
    alpha: B,
    beta: B,
    gate: B,
}

/// Whose logits a call returns.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Logits {
    None,
    Last,
    /// Of every token, in a call that can be undone.
    All,
    /// Like `All`, keeping logits on the device (caller runs `argmax_rows`).
    AllDevice,
}

/// A sequence at one position: the recurrent states, copied to the host. The attention caches
/// are append-only, so their rows below `pos` are still in the [`State`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Checkpoint {
    pub pos: usize,
    /// Convolution history and SSM of every GDP layer.
    gdp: Vec<(Vec<u8>, Vec<u8>)>,
}

impl Checkpoint {
    pub fn bytes(&self) -> usize {
        self.gdp.iter().map(|(a, b)| a.len() + b.len()).sum()
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + self.bytes() + 16 * self.gdp.len());
        out.extend((self.pos as u64).to_le_bytes());
        out.extend((self.gdp.len() as u64).to_le_bytes());
        for part in self.gdp.iter().flat_map(|(a, b)| [a, b]) {
            out.extend((part.len() as u64).to_le_bytes());
            out.extend_from_slice(part);
        }
        out
    }

    pub fn decode(mut bytes: &[u8]) -> Option<Self> {
        fn number(b: &mut &[u8]) -> Option<usize> {
            let (head, rest) = b.split_at_checked(8)?;
            *b = rest;
            usize::try_from(u64::from_le_bytes(head.try_into().ok()?)).ok()
        }
        fn part(b: &mut &[u8]) -> Option<Vec<u8>> {
            let n = number(b)?;
            let (head, rest) = b.split_at_checked(n)?;
            *b = rest;
            Some(head.to_vec())
        }
        let pos = number(&mut bytes)?;
        let n = number(&mut bytes)?;
        let mut gdp = Vec::new();
        for _ in 0..n {
            gdp.push((part(&mut bytes)?, part(&mut bytes)?));
        }
        bytes.is_empty().then_some(Self { pos, gdp })
    }
}

/// Where the time of the MoE layers went.
#[derive(Clone, Copy, Debug, Default)]
pub struct MoeStats {
    pub device_experts: u64,
    pub host_experts: u64,
    /// Includes what the host enqueues for the device meanwhile.
    pub host_seconds: f64,
    /// Experts brought to the device in place of others.
    pub swaps: u64,
}

#[derive(Default)]
struct PhaseProfile {
    enabled: bool,
    decode_calls: u64,
    prefill_calls: u64,
    prefill_tokens: u64,
    route_s: f64,
    enqueue_s: f64,
    host_s: f64,
    combine_s: f64,
    combine_d2h_s: f64,
    head_s: f64,
    follow_s: f64,
    total_s: f64,
}

impl PhaseProfile {
    fn from_env() -> Self {
        let enabled =
            std::env::var("RUSTICO_NEMO_PROFILE").is_ok_and(|v| !v.is_empty() && v != "0");
        Self {
            enabled,
            ..Default::default()
        }
    }

    fn report(&self) {
        if !self.enabled || (self.decode_calls == 0 && self.prefill_calls == 0) {
            return;
        }
        let d = (self.decode_calls + self.prefill_calls).max(1) as f64;
        eprintln!(
            "nemochonk profile: {} decode calls, {} prefill calls ({} tok) | total {:.1} ms ({:.2} ms/call)\n  \
             route {:.1} ms ({:.2}) | host+enq {:.1} ms ({:.2}, enq {:.1} ms / {:.2}) | \
             combine {:.1} ms ({:.2}, d2h {:.1} ms / {:.2}) | head {:.1} ms ({:.2}) | follow {:.1} ms ({:.2})",
            self.decode_calls,
            self.prefill_calls,
            self.prefill_tokens,
            self.total_s * 1e3,
            self.total_s * 1e3 / d,
            self.route_s * 1e3,
            self.route_s * 1e3 / d,
            self.host_s * 1e3,
            self.host_s * 1e3 / d,
            self.enqueue_s * 1e3,
            self.enqueue_s * 1e3 / d,
            self.combine_s * 1e3,
            self.combine_s * 1e3 / d,
            self.combine_d2h_s * 1e3,
            self.combine_d2h_s * 1e3 / d,
            self.head_s * 1e3,
            self.head_s * 1e3 / d,
            self.follow_s * 1e3,
            self.follow_s * 1e3 / d,
        );
    }
}

/// How often the router chose every expert of every layer (empty for layers without experts).
pub type Usage = Vec<Vec<u64>>;

/// The first `n` experts of every layer, the resident set without usage statistics.
pub fn first_experts(counts: &[usize]) -> Vec<Vec<u32>> {
    counts.iter().map(|&n| (0..n as u32).collect()).collect()
}

/// As many experts as `counts` holds, chosen over all its layers together: those used most, so
/// that a layer whose router spreads its choices keeps more of them than one that repeats a few.
/// Ties, and layers without statistics, go evenly over the layers.
pub fn most_used_experts(usage: &Usage, counts: &[usize], n_expert: usize) -> Vec<Vec<u32>> {
    let mut all = Vec::new();
    for il in (0..counts.len()).filter(|&il| counts[il] > 0) {
        let used = |e: u32| {
            let layer = usage.get(il).and_then(|l| l.get(e as usize));
            layer.copied().unwrap_or(0)
        };
        let mut ids: Vec<u32> = (0..n_expert as u32).collect();
        ids.sort_by_key(|&e| std::cmp::Reverse(used(e)));
        let ranked = ids.into_iter().enumerate();
        all.extend(ranked.map(|(rank, e)| (std::cmp::Reverse(used(e)), rank, il, e)));
    }
    all.sort_unstable();
    let mut kept = vec![Vec::new(); counts.len()];
    for &(_, _, il, e) in all.iter().take(counts.iter().sum()) {
        kept[il].push(e);
    }
    kept.iter_mut().for_each(|ids| ids.sort_unstable());
    kept
}

pub struct NemoChonk<'m, D: NemoDevice> {
    dev: D,
    pub cfg: NemoChonkConfig,
    model: &'m GgufModel,
    layers: Vec<Layer<D::Buf>>,
    head_read: Weight<D::Buf>,
    output_norm: Weight<D::Buf>,
    output: Weight<D::Buf>,
    w: Work<D::Buf>,
    experts: LatentExperts,
    dims: GdpDims,
    ctx: usize,
    chunk: usize,
    cache_k: GgmlType,
    cache_v: GgmlType,
    index_ty: GgmlType,
    undo: Option<Undo<D::Buf>>,
    pub stats: MoeStats,
    /// Filled by every call.
    pub usage: Usage,
    /// Ask the disk for the host's experts of a layer as soon as the router has chosen them, all
    /// together: for experts that do not all fit in RAM (a wasted system call per expert
    /// otherwise).
    pub read_ahead: bool,
    adaptive: Option<Adaptive>,
    /// With all the host's experts in RAM: keeps it so as they change.
    pager: Option<Pager>,
    /// The swaps the last call was worth.
    pending: Vec<Swap>,
    prof: PhaseProfile,
    steer_dirs: Vec<Option<D::Buf>>,
    steer_scale: f32,
    steer_mode: u32,
    capture_last: Option<Vec<Vec<f32>>>,
    adaptive_topk: Option<AdaptiveTopK>,
    mtp: Option<mtp::NemoMtp<D::Buf>>,
}

impl<D: NemoDevice> Drop for NemoChonk<'_, D> {
    fn drop(&mut self) {
        self.prof.report();
    }
}

/// What the router chose in one layer.
struct Route<'a, B> {
    moe: &'a Moe<B>,
    /// Every use, in the router's order: token, expert, weight.
    uses: Vec<(usize, usize, f32)>,
    /// `(slot, token)` of the uses of resident experts, in that order.
    device_pairs: Vec<(u32, u32)>,
    host_pairs: Vec<Pair>,
    /// The experts' input, `tokens × latent`.
    latent: Vec<f32>,
}

/// The incoming experts of `swaps` are where the outgoing ones were.
fn swap_slots<B>(layers: &mut [Layer<B>], swaps: &[Swap]) {
    for s in swaps {
        let moe = layers[s.layer].ffn.as_mut();
        if let Some(moe) = moe.and_then(|f| f.moe.as_mut()) {
            moe.slot[s.incoming] = moe.slot[s.outgoing].take();
        }
    }
}

/// Adaptive top-k expert pruning (ported from Mistral5-Nano-Lean-NVFP4-DGX-Spark / 0x666c6f):
/// keeps at least `min_k` experts per token and stops once cumulative normalized router weight
/// reaches `cum_mass`, excluding sensitive layers (default: `0, 1, 27`).
#[derive(Clone, Debug)]
pub struct AdaptiveTopK {
    pub min_k: usize,
    pub cum_mass: f32,
    pub exclude_layers: Vec<usize>,
}

impl Default for AdaptiveTopK {
    fn default() -> Self {
        Self {
            min_k: 5,
            cum_mass: 0.87,
            exclude_layers: vec![0, 1, 27],
        }
    }
}

/// Prunes `(top, weights)` in-place according to [`AdaptiveTopK`].
///
/// When a layer has a mix of resident (VRAM, `slot[e].is_some()`) and offloaded (RAM,
/// `slot[e].is_none()`) experts, resident experts are kept for free (the GPU runs them in parallel
/// behind CPU host experts), contributing their full routing mass first; host experts are then
/// added in descending weight order only until both `min_k` and `cum_mass` are satisfied.
/// When all selected experts are on the same tier (e.g. 100% VRAM on 2x B60 / DGX Spark), standard
/// weight-ordered pruning applies.
fn prune_adaptive_topk(
    top: &mut Vec<usize>,
    weights: &mut Vec<f32>,
    cfg: &AdaptiveTopK,
    slot: &[Option<u32>],
) {
    let k = top.len();
    if k <= cfg.min_k {
        return;
    }
    let total = weights.iter().sum::<f32>();
    if total <= MIN_WEIGHT_SUM {
        return;
    }
    let n_res = top
        .iter()
        .filter(|&&e| slot.get(e).is_some_and(Option::is_some))
        .count();
    let inv = 1.0 / total;
    if n_res > 0 && n_res < k {
        // Hybrid VRAM/RAM layer: keep every resident expert for free, then add the heaviest host
        // experts only until we reach both `min_k` total experts and `cum_mass` router mass.
        let mut kept_top = Vec::with_capacity(k);
        let mut kept_w = Vec::with_capacity(k);
        let mut host_idx = Vec::with_capacity(k - n_res);
        let mut cum = 0.0f32;
        for i in 0..k {
            if slot.get(top[i]).is_some_and(Option::is_some) {
                kept_top.push(top[i]);
                kept_w.push(weights[i]);
                cum += weights[i] * inv;
            } else {
                host_idx.push(i);
            }
        }
        host_idx.sort_by(|&a, &b| weights[b].total_cmp(&weights[a]).then(a.cmp(&b)));
        for idx in host_idx {
            if kept_top.len() < cfg.min_k || cum < cfg.cum_mass {
                kept_top.push(top[idx]);
                kept_w.push(weights[idx]);
                cum += weights[idx] * inv;
            }
        }
        // Keep deterministic descending weight order.
        let mut order: Vec<usize> = (0..kept_top.len()).collect();
        order.sort_by(|&a, &b| kept_w[b].total_cmp(&kept_w[a]).then(a.cmp(&b)));
        *top = order.iter().map(|&i| kept_top[i]).collect();
        *weights = order.iter().map(|&i| kept_w[i]).collect();
        return;
    }
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| weights[b].total_cmp(&weights[a]).then(a.cmp(&b)));
    let mut kept_top = Vec::with_capacity(k);
    let mut kept_w = Vec::with_capacity(k);
    let mut cum = 0.0f32;
    for (rank, &idx) in order.iter().enumerate() {
        if rank < cfg.min_k || cum < cfg.cum_mass {
            kept_top.push(top[idx]);
            kept_w.push(weights[idx]);
            cum += weights[idx] * inv;
        }
    }
    *top = kept_top;
    *weights = kept_w;
}

/// The `k` best scores, best first (ties to the lower index).
fn top_experts(score: &[f32], k: usize) -> Vec<usize> {
    let best = |&a: &usize, &b: &usize| score[b].total_cmp(&score[a]).then(a.cmp(&b));
    let mut top: Vec<usize> = (0..score.len()).collect();
    if (1..top.len()).contains(&k) {
        top.select_nth_unstable_by(k - 1, best);
    }
    top.truncate(k);
    top.sort_unstable_by(best);
    top
}

fn bytes_of(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn read_floats<D: NemoDevice>(dev: &D, b: &D::Buf, n: usize) -> Result<Vec<f32>, D::Error> {
    let mut raw = vec![0u8; 4 * n];
    dev.buf_read_at(b, 0, &mut raw)?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn weight_error<D: NemoDevice>(name: &str, what: impl std::fmt::Display) -> D::Error {
    D::shape_error(format!("{name}: {what}"))
}

/// A tensor of the file: dimensions, type and data.
type Tensor<'m> = (&'m [u64], GgmlType, &'m [u8]);

struct Loader<'a, 'm, D: NemoDevice> {
    dev: &'a D,
    model: &'m GgufModel,
}

impl<'m, D: NemoDevice> Loader<'_, 'm, D> {
    fn tensor(&self, name: &str) -> Result<Tensor<'m>, D::Error> {
        let model: &'m GgufModel = self.model;
        model
            .tensor(name)
            .zip(model.tensor_data(name))
            .map(|(t, data)| (t.dims.as_slice(), t.ty, data))
            .ok_or_else(|| weight_error::<D>(name, "missing"))
    }

    fn upload(&self, data: &[u8]) -> Result<D::Buf, D::Error> {
        let buf = self.dev.alloc(data.len())?;
        self.dev.buf_write_at(&buf, 0, data)?;
        Ok(buf)
    }

    fn weight(&self, name: &str) -> Result<Weight<D::Buf>, D::Error> {
        let (dims, ty, data) = self.tensor(name)?;
        if !self.dev.weight_type_supported(ty) {
            return Err(weight_error::<D>(name, format!("type {ty:?} not handled")));
        }
        let cols = dims[0] as usize;
        let rows = dims.get(1).map_or(1, |&r| r as usize);
        let raw = self.upload(data)?;
        let wdata = if rows >= 16 && cols >= 128 {
            match self.dev.repack_matrix(ty, &raw, rows, cols)? {
                Some((w, scale)) => WeightData::Packed(w, scale),
                None => WeightData::Raw(raw),
            }
        } else {
            WeightData::Raw(raw)
        };
        Ok(Weight {
            data: wdata,
            ty,
            cols,
            rows,
        })
    }

    fn norm(&self, name: &str) -> Result<Norm<D::Buf>, D::Error> {
        Ok(Norm {
            w: self.weight(&format!("{name}.weight"))?,
            b: self.weight(&format!("{name}.bias"))?,
        })
    }

    fn vector(&self, name: &str) -> Result<Vec<f32>, D::Error> {
        let (dims, ty, data) = self.tensor(name)?;
        let rows = dims.get(1).map_or(1, |&r| r as usize);
        Matrix::new(ty, dims[0] as usize, rows, data)
            .and_then(|m| m.to_f32())
            .map_err(|e| weight_error::<D>(name, e))
    }

    /// The experts `ids` of a stacked MXFP4 tensor, in that order.
    fn experts(&self, name: &str, ids: &[u32]) -> Result<D::Buf, D::Error> {
        let (dims, ty, data) = self.tensor(name)?;
        if ty != GgmlType::MXFP4 {
            return Err(weight_error::<D>(
                name,
                format!("{ty:?} experts, need MXFP4"),
            ));
        }
        let size = data.len() / dims[2] as usize;
        let buf = self.dev.alloc(ids.len() * size)?;
        // contiguous runs go in one copy
        let mut i = 0;
        while i < ids.len() {
            let mut n = 1;
            while i + n < ids.len() && ids[i + n] == ids[i] + n as u32 {
                n += 1;
            }
            let from = ids[i] as usize * size;
            let bytes = data
                .get(from..from + n * size)
                .ok_or_else(|| weight_error::<D>(name, format!("no expert {}", ids[i])))?;
            self.dev.buf_write_at(&buf, i * size, bytes)?;
            i += n;
        }
        Ok(buf)
    }

    fn streams(&self, il: usize, part: &str, norm: &str) -> Result<Streams<D::Buf>, D::Error> {
        let p = |s: &str| format!("blk.{il}.{s}");
        Ok(Streams {
            read: self.weight(&p(&format!("hc_{part}_read.weight")))?,
            mix: self.weight(&p(&format!("hc_{part}_mix.weight")))?,
            write: self.weight(&p(&format!("hc_{part}_write.weight")))?,
            norm: self.weight(&p(norm))?,
        })
    }
}

/// Bytes per row of `dim` elements in KV cache type `ty` (`F32`, `F16`, or `Q8_0`).
pub fn kv_row_bytes(dim: usize, ty: GgmlType) -> Option<usize> {
    match ty {
        GgmlType::F32 => Some(4 * dim),
        GgmlType::F16 => Some(2 * dim),
        GgmlType::Q8_0 if dim % 32 == 0 => Some((dim / 32) * 34),
        _ => None,
    }
}

impl<'m, D: NemoDevice> NemoChonk<'m, D> {
    /// Loads the weights with f32 KV cache: the experts `resident[il]` of layer `il` go to the
    /// device (MXFP4 only), the rest are read from the mapping by `pool`. `ctx` is the longest
    /// sequence, `chunk` the most tokens of one call.
    pub fn new(
        dev: D,
        cfg: NemoChonkConfig,
        model: &'m GgufModel,
        resident: &[Vec<u32>],
        ctx: usize,
        chunk: usize,
        pool: ThreadPool,
    ) -> Result<Self, D::Error> {
        Self::new_with_kv(
            dev,
            cfg,
            model,
            resident,
            ctx,
            chunk,
            GgmlType::F32,
            GgmlType::F32,
            pool,
        )
    }

    /// Like [`Self::new`], storing the MQA K/V cache in `cache_k`/`cache_v` (`F32`, `F16`, `Q8_0`)
    /// and the indexer keys in `F32` (when `cache_k == F32`) or `F16`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_kv(
        dev: D,
        cfg: NemoChonkConfig,
        model: &'m GgufModel,
        resident: &[Vec<u32>],
        ctx: usize,
        chunk: usize,
        cache_k: GgmlType,
        cache_v: GgmlType,
        pool: ThreadPool,
    ) -> Result<Self, D::Error> {
        let index_ty = if cache_k == GgmlType::F32 {
            GgmlType::F32
        } else {
            GgmlType::F16
        };
        for (what, ty, dim) in [
            ("K", cache_k, cfg.head_dim as usize),
            ("V", cache_v, cfg.head_dim as usize),
            ("index", index_ty, cfg.indexer_head_dim as usize),
        ] {
            if !dev.kv_type_supported(ty) || kv_row_bytes(dim, ty).is_none() {
                return Err(D::shape_error(format!(
                    "{what} cache type {ty:?} (dim {dim}) not supported"
                )));
            }
        }
        let n_layers = cfg.layers.len();
        if resident.len() != n_layers || ctx == 0 || chunk == 0 {
            return Err(D::shape_error(format!(
                "{} resident lists for {n_layers} layers, ctx {ctx}, chunk {chunk}",
                resident.len()
            )));
        }
        let dims = GdpDims {
            groups: cfg.ssm_groups as usize,
            state: cfg.ssm_state as usize,
            value: (cfg.ssm_inner / cfg.ssm_groups) as usize,
            steps: cfg.householder as usize,
            kernel: cfg.conv_kernel as usize,
            decay_min: cfg.ssm_decay_min,
            rms_eps: cfg.rms_eps,
        };
        let l = Loader { dev: &dev, model };
        let zeros = |values: usize| -> Result<D::Buf, D::Error> {
            let b = dev.alloc(4 * values.max(1))?;
            dev.zero(&b)?;
            Ok(b)
        };
        let (heads, dim) = (cfg.n_head as usize, cfg.head_dim as usize);
        let index_dim = cfg.indexer_head_dim as usize;
        let n_expert = cfg.n_expert as usize;
        let mut layers = Vec::with_capacity(n_layers);
        let mut usage = Vec::with_capacity(n_layers);
        let mut hidden = 0;
        for (il, layer) in cfg.layers.iter().enumerate() {
            let p = |s: &str| format!("blk.{il}.{s}");
            let w = |s: &str| l.weight(&p(s));
            let mixer = match layer.mixer {
                Mixer::Gdp => MixerWeights::Gdp(Box::new(Gdp {
                    q: w("attn_q.weight")?,
                    k: w("attn_k.weight")?,
                    v: w("attn_v.weight")?,
                    alpha: w("ssm_alpha.weight")?,
                    beta: w("ssm_beta.weight")?,
                    gate: w("attn_gate.weight")?,
                    out: w("attn_output.weight")?,
                    conv: w("ssm_conv1d.weight")?,
                    dt: w("ssm_dt.bias")?,
                    a: w("ssm_a.weight")?,
                    norm: w("ssm_norm.weight")?,
                })),
                Mixer::Attention => MixerWeights::Attention(Box::new(Attention {
                    q: w("attn_q.weight")?,
                    k: w("attn_k.weight")?,
                    v: w("attn_v.weight")?,
                    out: w("attn_output.weight")?,
                    index_k: w("indexer.attn_k.weight")?,
                    index_norm: l.norm(&p("indexer.k_norm"))?,
                    q_b: w("indexer.attn_q_b.weight")?,
                    q_norm: l.norm(&p("indexer.q_norm"))?,
                    proj: w("indexer.proj.weight")?,
                })),
            };
            usage.push(if matches!(layer.ffn, Ffn::Moe { .. }) {
                vec![0; n_expert]
            } else {
                Vec::new()
            });
            let ffn = match layer.ffn {
                Ffn::None => None,
                kind => {
                    let io = l.streams(il, "ffn", "ffn_norm.weight")?;
                    let (up, down, moe) = if let Ffn::Moe { width } = kind {
                        let ids = &resident[il];
                        let (up_name, down_name) =
                            (p("ffn_up_exps.weight"), p("ffn_down_exps.weight"));
                        let mut slot = vec![None; n_expert];
                        for (i, &e) in ids.iter().enumerate() {
                            *slot.get_mut(e as usize).ok_or_else(|| {
                                weight_error::<D>(&up_name, format!("no expert {e}"))
                            })? = Some(i as u32);
                        }
                        let experts = if ids.is_empty() {
                            None
                        } else {
                            Some((l.experts(&up_name, ids)?, l.experts(&down_name, ids)?))
                        };
                        let moe = Moe {
                            read: w("hc_moe_read.weight")?,
                            pre_norm: w("ffn_pre_exp_norm.weight")?,
                            gate: w("ffn_gate_inp.weight")?,
                            bias: l.vector(&p("exp_probs_b.bias"))?,
                            latent_down: w("ffn_latent_down.weight")?,
                            latent_up: w("ffn_latent_up.weight")?,
                            routed_norm: w("ffn_routed_norm.weight")?,
                            experts,
                            slot,
                            hidden: width as usize,
                            up_name,
                            down_name,
                        };
                        (
                            w("ffn_up_shexp.weight")?,
                            w("ffn_down_shexp.weight")?,
                            Some(moe),
                        )
                    } else {
                        (w("ffn_up.weight")?, w("ffn_down.weight")?, None)
                    };
                    hidden = hidden.max(up.rows);
                    Some(FeedForward { io, up, down, moe })
                }
            };
            layers.push(Layer {
                attn: l.streams(il, "attn", "attn_norm.weight")?,
                mixer,
                ffn,
            });
        }
        let head_read = l.weight("hc_head_read.weight")?;
        let output_norm = l.weight("output_norm.weight")?;
        let output = l.weight("output.weight")?;

        let t = chunk;
        let n_embd = cfg.n_embd as usize;
        let (latent, n_used) = (cfg.latent_dim as usize, cfg.n_expert_used as usize);
        let expert_hidden = cfg
            .layers
            .iter()
            .filter_map(|l| match l.ffn {
                Ffn::Moe { width } => Some(width as usize),
                _ => None,
            })
            .max()
            .unwrap_or(32);
        let z = |n: usize| zeros(n);
        let index_heads = cfg.indexer_heads as usize;
        let attended = ctx.min(cfg.indexer_top_k as usize);
        let work = Work {
            embd: z(t * n_embd)?,
            streams: z(t * n_embd * cfg.streams as usize)?,
            sum: z(t * n_embd)?,
            x: z(t * n_embd)?,
            routed: z(t * n_embd)?,
            mixed: z(t * n_embd)?,
            hidden: z(t * hidden)?,
            y: z(t * n_embd)?,
            shared: z(t * n_embd)?,
            q: z(t * dims.groups * dims.state)?,
            k: z(t * dims.groups * dims.steps * dims.state)?,
            v: z(t * dims.groups * dims.steps * dims.value)?,
            alpha: z(t * dims.groups)?,
            beta: z(t * dims.groups * dims.steps)?,
            gate: z(t * dims.groups * dims.value)?,
            gdp_scratch: z(gdp_scratch_len(&dims, t))?,
            gdp_out: z(t * dims.groups * dims.value)?,
            q_one: z(heads * dim)?,
            out_one: z(heads * dim)?,
            iq_one: z(index_heads * index_dim)?,
            weights_one: z(index_heads)?,
            aq: z(t * heads * dim)?,
            ak: z(t * dim)?,
            av: z(t * dim)?,
            index_raw: z(t * index_dim)?,
            index_key: z(t * index_dim)?,
            normed: z(t * n_embd)?,
            iq: z(t * index_heads * index_dim)?,
            weights: z(t * index_heads)?,
            score: z(t.min(INDEX_BATCH) * ctx)?,
            ids: z(t.min(INDEX_BATCH) * attended)?,
            attn_scratch: z(t.min(INDEX_BATCH) * heads * attended)?,
            attn_out: z(t * heads * dim)?,
            logits: z(t * n_expert)?,
            latent: z(t * latent)?,
            route_buf: z(t * (n_expert + latent))?,
            experts_out: z(t * n_used * latent)?,
            experts_pairs: z(2 * t * n_used)?,
            experts_scratch: z(dev
                .mxfp4_scratch_bytes(latent, expert_hidden, t * n_used, t)
                .div_ceil(4))?,
            combine_meta: z(t + 1 + t * n_used)?,
            routed_sum: z(t * latent)?,
            routed_out: z(t * n_embd)?,
            out: z(cfg.n_vocab as usize)?,
            last: z(n_embd)?,
            argmax_scratch: z(2 * (cfg.n_vocab as usize).div_ceil(16384) + 2)?,
        };
        dev.wait()?;
        Ok(Self {
            dev,
            cfg,
            model,
            layers,
            head_read,
            output_norm,
            output,
            w: work,
            experts: LatentExperts::new(pool),
            dims,
            ctx,
            chunk,
            cache_k,
            cache_v,
            index_ty,
            undo: None,
            stats: MoeStats::default(),
            usage,
            read_ahead: false,
            adaptive: None,
            pager: None,
            pending: Vec::new(),
            prof: PhaseProfile::from_env(),
            steer_dirs: Vec::new(),
            steer_scale: 0.0,
            steer_mode: 0,
            capture_last: None,
            adaptive_topk: None,
            mtp: None,
        })
    }

    /// Enables adaptive top-k expert pruning (fewer experts per token when router mass concentrates).
    pub fn set_adaptive_topk(&mut self, cfg: AdaptiveTopK) {
        self.adaptive_topk = Some(cfg);
    }

    /// Uploads a [`rustico_model::ControlVector`] to device memory for inference-time steering.
    pub fn set_control_vector(
        &mut self,
        cv: &rustico_model::ControlVector,
    ) -> Result<(), D::Error> {
        let mut dirs = Vec::with_capacity(cv.layers.len());
        for layer in &cv.layers {
            if let Some(v) = layer {
                let buf = self.dev.alloc(4 * v.len())?;
                self.dev.buf_write_at(&buf, 0, &bytes_of(v))?;
                dirs.push(Some(buf));
            } else {
                dirs.push(None);
            }
        }
        self.steer_dirs = dirs;
        self.steer_scale = cv.scale;
        self.steer_mode = match cv.mode {
            rustico_model::SteeringMode::Add => 0,
            rustico_model::SteeringMode::Project => 1,
        };
        Ok(())
    }

    pub fn begin_capture(&mut self) {
        self.capture_last = Some(Vec::with_capacity(self.layers.len()));
    }

    pub fn take_capture(&mut self) -> Vec<Vec<f32>> {
        self.capture_last.take().unwrap_or_default()
    }

    /// From now on the resident experts follow the text, starting from what [`Self::usage`] says:
    /// after a call, some that the host ran replace others on the device. Host and device round
    /// differently, so the logits then depend a little on what was run before.
    pub fn adapt(&mut self) {
        let used = self.cfg.n_expert_used as usize;
        self.adaptive = Some(Adaptive::new(&self.usage, used));
        // without the thread, as when they do not fit
        self.pager = (!self.read_ahead).then(|| Pager::new().ok()).flatten();
    }

    /// Counts the experts a call of `tokens` tokens used (layer, expert, whether the host ran it)
    /// and leaves the swaps they are worth to the next call.
    fn follow(&mut self, used: &[(usize, usize, bool)], tokens: usize) {
        let Some(a) = &mut self.adaptive else {
            return;
        };
        a.fade(tokens);
        used.iter().for_each(|&(il, e, _)| a.used(il, e));
        let moe = |il: usize| self.layers[il].ffn.as_ref().and_then(|f| f.moe.as_ref());
        let host = used.iter().filter(|u| u.2).map(|u| (u.0, u.1)).collect();
        let mut swaps = a.swaps(host, tokens, |il, e| {
            moe(il).is_some_and(|m| m.slot[e].is_some())
        });
        if let Some(pager) = &self.pager {
            // The host may run the outgoing expert next, and its weights need not be in RAM: it
            // leaves when they are. Until then the swap is off, to be found again if it is still
            // worth it.
            let l = Loader {
                dev: &self.dev,
                model: self.model,
            };
            swaps.retain(|s| {
                moe(s.layer).is_some_and(|m| {
                    [&m.up_name, &m.down_name].iter().fold(true, |ready, name| {
                        let Ok((dims, _, data)) = l.tensor(name) else {
                            return false;
                        };
                        let size = data.len() / dims[2] as usize;
                        let gone = &data[s.outgoing * size..(s.outgoing + 1) * size];
                        let here = rustico_cpu::engram::in_ram(gone);
                        if !here {
                            pager.read(gone);
                        }
                        ready && here
                    })
                })
            });
        }
        self.pending = swaps;
    }

    /// Enqueues the weights of the incoming experts of `swaps` over those of the outgoing ones.
    /// What is enqueued already still reads the old ones; the slots change in [`swap_slots`].
    fn send(&self, swaps: &[Swap]) -> Result<(), D::Error> {
        let l = Loader {
            dev: &self.dev,
            model: self.model,
        };
        for s in swaps {
            let moe = self.layers[s.layer].ffn.as_ref();
            let Some(moe) = moe.and_then(|f| f.moe.as_ref()) else {
                continue;
            };
            let (Some((up, down)), Some(slot)) = (&moe.experts, moe.slot[s.outgoing]) else {
                continue;
            };
            for (name, buf) in [(&moe.up_name, up), (&moe.down_name, down)] {
                let (dims, _, data) = l.tensor(name)?;
                let size = data.len() / dims[2] as usize;
                let expert = |e: usize| &data[e * size..(e + 1) * size];
                self.dev
                    .buf_write_at_async(buf, slot as usize * size, expert(s.incoming))?;
                // its RAM goes to the next expert to leave
                if let Some(pager) = &self.pager {
                    pager.let_go(expert(s.incoming));
                }
            }
        }
        Ok(())
    }

    pub fn ctx(&self) -> usize {
        self.ctx
    }

    pub fn chunk(&self) -> usize {
        self.chunk
    }

    /// An empty sequence.
    pub fn new_state(&self) -> Result<State<D::Buf>, D::Error> {
        let zeros_bytes = |bytes: usize| -> Result<D::Buf, D::Error> {
            let b = self.dev.alloc(bytes)?;
            self.dev.zero(&b)?;
            Ok(b)
        };
        let d = &self.dims;
        let [k_row, v_row, i_row] = self.row_bytes();
        let layers = self
            .layers
            .iter()
            .map(|l| {
                Ok(match l.mixer {
                    MixerWeights::Gdp(_) => LayerState::Gdp {
                        conv: zeros_bytes(4 * d.channels() * (d.kernel - 1))?,
                        ssm: zeros_bytes(4 * d.groups * d.state * d.state)?,
                    },
                    MixerWeights::Attention(_) => LayerState::Attention {
                        keys: zeros_bytes(self.ctx * k_row)?,
                        values: zeros_bytes(self.ctx * v_row)?,
                        index: zeros_bytes(self.ctx * i_row)?,
                    },
                })
            })
            .collect::<Result<Vec<_>, D::Error>>()?;
        Ok(State {
            layers,
            pos: 0,
            mtp: None,
            media: Vec::new(),
        })
    }

    /// Forgets the sequence.
    pub fn reset(&self, st: &mut State<D::Buf>) -> Result<(), D::Error> {
        for layer in &st.layers {
            if let LayerState::Gdp { conv, ssm } = layer {
                self.dev.zero(conv)?;
                self.dev.zero(ssm)?;
            }
        }
        st.pos = 0;
        if let Some(m) = &mut st.mtp {
            m.truncate(0, self.cfg.n_embd as usize);
        }
        Ok(())
    }

    pub fn checkpoint(&self, st: &State<D::Buf>) -> Result<Checkpoint, D::Error> {
        let bytes = |b: &D::Buf| -> Result<Vec<u8>, D::Error> {
            let mut v = vec![0; self.dev.buf_len(b)];
            self.dev.buf_read_at(b, 0, &mut v)?;
            Ok(v)
        };
        let gdp = st
            .layers
            .iter()
            .filter_map(|l| match l {
                LayerState::Gdp { conv, ssm } => Some((bytes(conv), bytes(ssm))),
                LayerState::Attention { .. } => None,
            })
            .map(|(c, s)| Ok((c?, s?)))
            .collect::<Result<Vec<_>, D::Error>>()?;
        Ok(Checkpoint { pos: st.pos, gdp })
    }

    /// Back to `cp`. The attention rows below `cp.pos` must be in `st` (from the same sequence,
    /// or from [`Self::import_rows`]).
    pub fn restore(&self, st: &mut State<D::Buf>, cp: &Checkpoint) -> Result<(), D::Error> {
        let mut gdp = cp.gdp.iter();
        for layer in &st.layers {
            if let LayerState::Gdp { conv, ssm } = layer {
                let fits = gdp.next().filter(|(c, s)| {
                    c.len() == self.dev.buf_len(conv) && s.len() == self.dev.buf_len(ssm)
                });
                let Some((c, s)) = fits else {
                    return Err(D::shape_error("checkpoint of another model".into()));
                };
                self.dev.buf_write_at(conv, 0, c)?;
                self.dev.buf_write_at(ssm, 0, s)?;
            }
        }
        if gdp.next().is_some() || cp.pos > self.ctx {
            return Err(D::shape_error("checkpoint of another model".into()));
        }
        st.pos = cp.pos;
        if let Some(m) = &mut st.mtp {
            m.truncate(st.pos, self.cfg.n_embd as usize);
        }
        Ok(())
    }

    /// Bytes of one attention row of one layer in [`Self::export_rows`], per table.
    fn row_bytes(&self) -> [usize; 3] {
        let dim = self.cfg.head_dim as usize;
        let idim = self.cfg.indexer_head_dim as usize;
        [
            kv_row_bytes(dim, self.cache_k).unwrap_or(4 * dim),
            kv_row_bytes(dim, self.cache_v).unwrap_or(4 * dim),
            kv_row_bytes(idim, self.index_ty).unwrap_or(4 * idim),
        ]
    }

    /// The attention rows `from..to` of every layer.
    pub fn export_rows(
        &self,
        st: &State<D::Buf>,
        from: usize,
        to: usize,
    ) -> Result<Vec<u8>, D::Error> {
        if from > to || to > st.pos {
            return Err(D::shape_error(format!("rows {from}..{to} of {}", st.pos)));
        }
        let mut out = Vec::new();
        for layer in &st.layers {
            if let LayerState::Attention {
                keys,
                values,
                index,
            } = layer
            {
                for (buf, row) in [keys, values, index].into_iter().zip(self.row_bytes()) {
                    let at = out.len();
                    out.resize(at + (to - from) * row, 0);
                    self.dev.buf_read_at(buf, from * row, &mut out[at..])?;
                }
            }
        }
        Ok(out)
    }

    /// Writes rows from [`Self::export_rows`] at position `from`.
    pub fn import_rows(
        &self,
        st: &mut State<D::Buf>,
        from: usize,
        data: &[u8],
    ) -> Result<(), D::Error> {
        let per_layer: usize = self.row_bytes().iter().sum();
        let attention = st
            .layers
            .iter()
            .filter(|l| matches!(l, LayerState::Attention { .. }))
            .count();
        let rows = data.len() / (per_layer * attention).max(1);
        if rows * per_layer * attention != data.len() || from + rows > self.ctx {
            return Err(D::shape_error("rows of another model".into()));
        }
        let mut at = 0;
        for layer in &st.layers {
            if let LayerState::Attention {
                keys,
                values,
                index,
            } = layer
            {
                for (buf, row) in [keys, values, index].into_iter().zip(self.row_bytes()) {
                    self.dev
                        .buf_write_at(buf, from * row, &data[at..at + rows * row])?;
                    at += rows * row;
                }
            }
        }
        st.pos = from + rows;
        Ok(())
    }

    /// Runs `tokens`, the next of `st` (at most [`Self::chunk`]), and returns the logits after
    /// the last one if `logits`. `trace(name, layer, values)` sees the tensors the CPU
    /// reference traces (not the indexer's scores), of every token one after the other, and
    /// `after_layer` may replace the streams each layer leaves; both read the device back, so
    /// pass `None` outside tests.
    pub fn forward(
        &mut self,
        st: &mut State<D::Buf>,
        tokens: &[u32],
        logits: bool,
        trace: Option<Trace<'_>>,
        after_layer: Option<AfterLayer<'_>>,
    ) -> Result<Option<Vec<f32>>, D::Error> {
        let logits = if logits { Logits::Last } else { Logits::None };
        self.run(st, tokens, logits, trace, after_layer)
    }

    /// True continuous batching: runs multiple sequences in **one forward pass** so every MoE
    /// expert read (VRAM and host RAM), router, shared FFN, and stream projection is shared across
    /// all sequences of the batch.
    ///
    /// When `items.len() == 1`, delegates directly to [`Self::forward`] with zero overhead.
    pub fn forward_batch(
        &mut self,
        items: &mut [(&mut State<D::Buf>, &[u32])],
        logits: &mut [f32],
    ) -> Result<(), D::Error> {
        let n_vocab = self.cfg.n_vocab as usize;
        if items.is_empty() {
            return Ok(());
        }
        if let [(st, tokens)] = items {
            if let Some(out) = self.forward(st, tokens, true, None, None)? {
                logits[..n_vocab].copy_from_slice(&out);
            }
            return Ok(());
        }
        let total_t: usize = items.iter().map(|(_, toks)| toks.len()).sum();
        if total_t == 0 || total_t > self.chunk || items.iter().any(|(_, toks)| toks.is_empty()) {
            // Fallback for oversized or empty-item batches.
            for ((st, tokens), out) in items.iter_mut().zip(logits.chunks_mut(n_vocab)) {
                if let Some(v) = self.forward(st, tokens, true, None, None)? {
                    out.copy_from_slice(&v);
                }
            }
            return Ok(());
        }
        for (st, tokens) in items.iter() {
            if st.pos + tokens.len() > self.ctx {
                return Err(D::shape_error(format!(
                    "{} tokens at {} exceeds context {}",
                    tokens.len(),
                    st.pos,
                    self.ctx
                )));
            }
        }

        let t0 = self.prof.enabled.then(std::time::Instant::now);
        let n_embd = self.cfg.n_embd as usize;
        let ns = self.cfg.streams as usize;
        let n = total_t * n_embd;

        // Gather token embeddings (with per-sequence multimodal overrides) into one flat buffer.
        let name = "token_embd.weight";
        let l = Loader {
            dev: &self.dev,
            model: self.model,
        };
        let (dims, ty, data) = l.tensor(name)?;
        let embd = Matrix::new(ty, dims[0] as usize, dims[1] as usize, data)
            .map_err(|e| weight_error::<D>(name, e))?;
        let mut e = vec![0.0f32; n];
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(items.len());
        let mut off = 0usize;
        for (st, tokens) in items.iter() {
            let ts = tokens.len();
            spans.push((off, ts));
            for (i, &token) in tokens.iter().enumerate() {
                let row = &mut e[(off + i) * n_embd..(off + i + 1) * n_embd];
                let pos = st.pos + i;
                let mut from_media = false;
                for (start, count, embeds) in &st.media {
                    if pos >= *start && pos < *start + *count {
                        let moff = (pos - *start) * n_embd;
                        if moff + n_embd <= embeds.len() {
                            row.copy_from_slice(&embeds[moff..moff + n_embd]);
                            from_media = true;
                            break;
                        }
                    }
                }
                if !from_media {
                    embd.row(token as usize, row)
                        .map_err(|err| weight_error::<D>(name, err))?;
                }
            }
            off += ts;
        }
        self.dev.buf_write_async(&self.w.embd, &bytes_of(&e))?;
        self.dev.stream_init(&self.w.embd, &self.w.streams, n, ns)?;

        let mut uses = Vec::new();
        let mut pending = std::mem::take(&mut self.pending);
        let n_layers = self.layers.len();
        for il in 0..n_layers {
            let (here, mut swaps): (Vec<_>, Vec<_>) =
                pending.into_iter().partition(|s| s.layer == il);
            pending = swaps.split_off(swaps.len().div_ceil(n_layers - il));
            pending.extend(here);
            let layer = &self.layers[il];
            self.read(&layer.attn.read, &layer.attn.norm, &self.w.x, total_t)?;

            let tr = self.prof.enabled.then(std::time::Instant::now);
            let route = match layer.ffn.as_ref().and_then(|f| f.moe.as_ref()) {
                Some(moe) => Some(self.route(il, moe, total_t)?),
                None => None,
            };
            if let Some(tr) = tr {
                self.prof.route_s += tr.elapsed().as_secs_f64();
            }

            let prof_on = self.prof.enabled;
            let mut enq_s = 0.0f64;
            let mut enqueue = || -> Result<(), D::Error> {
                let te = prof_on.then(std::time::Instant::now);
                if let Some(r) = &route {
                    self.device_experts(r, total_t)?;
                }
                // `w.y` and `w.shared` are idle during the mixer; stage `w.x` in `w.y` and
                // collect each sequence's mixer output into `w.shared`.
                self.dev.copy(&self.w.x, 0, &self.w.y, 0, 4 * n)?;
                for ((st, _), &(seq_off, ts)) in items.iter().zip(&spans) {
                    let b_off = 4 * seq_off * n_embd;
                    let b_len = 4 * ts * n_embd;
                    self.dev.copy(&self.w.y, b_off, &self.w.x, 0, b_len)?;
                    match (&layer.mixer, &st.layers[il]) {
                        (MixerWeights::Gdp(g), LayerState::Gdp { conv, ssm }) => {
                            self.gdp(g, conv, ssm, None, ts)?;
                        }
                        (
                            MixerWeights::Attention(a),
                            LayerState::Attention {
                                keys,
                                values,
                                index,
                            },
                        ) => {
                            self.attention(a, [keys, values, index], st.pos, ts)?;
                        }
                        _ => return Err(D::shape_error("state of another model".into())),
                    }
                    self.dev
                        .copy(&self.w.mixed, 0, &self.w.shared, b_off, b_len)?;
                }
                self.write(&layer.attn, &self.w.shared, total_t)?;
                if let Some(f) = &layer.ffn {
                    self.read(&f.io.read, &f.io.norm, &self.w.x, total_t)?;
                    self.mul(&f.up, &self.w.x, &self.w.hidden, total_t)?;
                    self.dev
                        .relu_sqr(&self.w.hidden, total_t * f.up.rows, self.cfg.relu_clamp)?;
                    let down = if route.is_some() {
                        &self.w.shared
                    } else {
                        &self.w.y
                    };
                    self.mul(&f.down, &self.w.hidden, down, total_t)?;
                }
                self.dev.kick()?;
                if !swaps.is_empty() {
                    self.send(&swaps)?;
                    self.dev.kick()?;
                }
                if let Some(te) = te {
                    enq_s += te.elapsed().as_secs_f64();
                }
                Ok(())
            };

            let mut stats = MoeStats::default();
            let th = self.prof.enabled.then(std::time::Instant::now);
            let host = match &route {
                Some(r) => {
                    let mut enqueued = Ok(());
                    let host = self.host_experts(r, &mut stats, &mut || enqueued = enqueue())?;
                    enqueued?;
                    host
                }
                None => {
                    enqueue()?;
                    Vec::new()
                }
            };
            if let Some(th) = th {
                self.prof.host_s += th.elapsed().as_secs_f64();
                self.prof.enqueue_s += enq_s;
            }
            if let Some(f) = &layer.ffn {
                if let Some(r) = &route {
                    let tc = self.prof.enabled.then(std::time::Instant::now);
                    let mut d2h_s = 0.0;
                    let _ = self.combine(r, &host, total_t, false, &mut d2h_s)?;
                    self.dev.add_stream_write(
                        &self.w.streams,
                        f.io.mix.raw(),
                        f.io.write.raw(),
                        &self.w.shared,
                        &self.w.routed_out,
                        &self.w.y,
                        n,
                        ns,
                    )?;
                    if let Some(tc) = tc {
                        self.prof.combine_s += tc.elapsed().as_secs_f64();
                        self.prof.combine_d2h_s += d2h_s;
                    }
                } else {
                    self.write(&f.io, &self.w.y, total_t)?;
                }
            }
            self.stats.device_experts += stats.device_experts;
            self.stats.host_experts += stats.host_experts;
            self.stats.host_seconds += stats.host_seconds;
            for (_, exp, _) in route.iter().flat_map(|r| &r.uses) {
                self.usage[il][*exp] += 1;
            }
            if let (Some(r), true) = (&route, self.adaptive.is_some()) {
                let used = r
                    .uses
                    .iter()
                    .map(|&(_, exp, _)| (il, exp, r.moe.slot[exp].is_none()));
                uses.extend(used);
            }
            if let Some(Some(dir)) = self.steer_dirs.get(il) {
                self.dev.steer_streams(
                    &self.w.streams,
                    dir,
                    self.steer_scale,
                    self.steer_mode,
                    total_t,
                    n_embd,
                    ns,
                )?;
            }
            swap_slots(&mut self.layers, &swaps);
            self.stats.swaps += swaps.len() as u64;
        }

        for (st, tokens) in items.iter_mut() {
            st.pos += tokens.len();
        }

        let th = self.prof.enabled.then(std::time::Instant::now);
        self.read(&self.head_read, &self.output_norm, &self.w.x, total_t)?;
        for (i, &(seq_off, ts)) in spans.iter().enumerate() {
            let last_row = seq_off + ts - 1;
            self.dev.copy(
                &self.w.x,
                4 * last_row * n_embd,
                &self.w.last,
                0,
                4 * n_embd,
            )?;
            self.mul(&self.output, &self.w.last, &self.w.out, 1)?;
            let row_logits = read_floats(&self.dev, &self.w.out, n_vocab)?;
            logits[i * n_vocab..(i + 1) * n_vocab].copy_from_slice(&row_logits);
        }
        if let Some(th) = th {
            self.prof.head_s += th.elapsed().as_secs_f64();
        }

        let tf = self.prof.enabled.then(std::time::Instant::now);
        self.follow(&uses, total_t);
        if let (Some(t0), Some(tf)) = (t0, tf) {
            self.prof.prefill_calls += 1;
            self.prof.prefill_tokens += total_t as u64;
            self.prof.follow_s += tf.elapsed().as_secs_f64();
            self.prof.total_s += t0.elapsed().as_secs_f64();
        }
        Ok(())
    }

    /// Like [`Self::forward`] with `logits = true`, returning only the argmax token id selected
    /// on the device (no full-vocabulary logits download). Returns `Ok(None)` when the backend
    /// does not support device-side argmax (caller should call [`Self::forward`]).
    pub fn forward_argmax(
        &mut self,
        st: &mut State<D::Buf>,
        tokens: &[u32],
    ) -> Result<Option<u32>, D::Error> {
        let t0 = self.prof.enabled.then(std::time::Instant::now);
        let mut uses = Vec::new();
        let out = self.run_layers_argmax(st, tokens, &mut uses)?;
        let tf = self.prof.enabled.then(std::time::Instant::now);
        if out.is_some() {
            self.follow(&uses, tokens.len());
            if let (Some(t0), Some(tf)) = (t0, tf) {
                if tokens.len() == 1 {
                    self.prof.decode_calls += 1;
                } else {
                    self.prof.prefill_calls += 1;
                    self.prof.prefill_tokens += tokens.len() as u64;
                }
                self.prof.follow_s += tf.elapsed().as_secs_f64();
                self.prof.total_s += t0.elapsed().as_secs_f64();
            }
        }
        Ok(out)
    }

    /// Makes room for [`Self::verify`] calls of up to `max_tokens` tokens.
    pub fn enable_verify(&mut self, max_tokens: usize) -> Result<(), D::Error> {
        let max_tokens = max_tokens.min(self.chunk);
        let floats = |n: usize| self.dev.alloc(4 * n);
        let d = &self.dims;
        let layers = self
            .layers
            .iter()
            .filter_map(|l| match &l.mixer {
                MixerWeights::Gdp(g) => Some(g),
                MixerWeights::Attention(_) => None,
            })
            .map(|g| {
                Ok(UndoGdp {
                    conv: floats(d.channels() * (d.kernel - 1))?,
                    ssm: floats(d.groups * d.state * d.state)?,
                    q: floats(max_tokens * g.q.rows)?,
                    k: floats(max_tokens * g.k.rows)?,
                    v: floats(max_tokens * g.v.rows)?,
                    alpha: floats(max_tokens * g.alpha.rows)?,
                    beta: floats(max_tokens * g.beta.rows)?,
                    gate: floats(max_tokens * g.gate.rows)?,
                })
            })
            .collect::<Result<Vec<_>, D::Error>>()?;
        let parts = (self.cfg.n_vocab as usize).div_ceil(16384);
        self.undo = Some(Undo {
            layers,
            logits: floats(max_tokens * self.cfg.n_vocab as usize)?,
            argmax_scratch: floats(max_tokens * (2 * parts + 2))?,
            max_tokens,
            pos: 0,
            tokens: 0,
        });
        Ok(())
    }

    /// Like [`Self::forward`], with the logits after every token and a way back
    /// ([`Self::keep`]). Needs [`Self::enable_verify`].
    pub fn verify(&mut self, st: &mut State<D::Buf>, tokens: &[u32]) -> Result<Vec<f32>, D::Error> {
        let copy = |from: &D::Buf, to: &D::Buf| {
            let bytes = self.dev.buf_len(from);
            self.dev.copy(from, 0, to, 0, bytes)
        };
        let Some(undo) = self.undo.as_ref().filter(|u| tokens.len() <= u.max_tokens) else {
            return Err(D::shape_error(format!(
                "no room to verify {}",
                tokens.len()
            )));
        };
        for (saved, (conv, ssm)) in undo.layers.iter().zip(st.recurrent()) {
            copy(conv, &saved.conv)?;
            copy(ssm, &saved.ssm)?;
        }
        if let Some(undo) = &mut self.undo {
            (undo.pos, undo.tokens) = (st.pos, tokens.len());
        }
        let logits = self.run(st, tokens, Logits::All, None, None)?;
        Ok(logits.unwrap_or_default())
    }

    /// Like [`Self::verify`], returning only the argmax token id of every position selected on the
    /// device (zero logits D2H, batched `output` matvec). Returns `Ok(false)` if the backend does
    /// not support device-side `argmax_rows`.
    pub fn verify_argmax(
        &mut self,
        st: &mut State<D::Buf>,
        tokens: &[u32],
        ids: &mut [u32],
    ) -> Result<bool, D::Error> {
        let copy = |from: &D::Buf, to: &D::Buf| {
            let bytes = self.dev.buf_len(from);
            self.dev.copy(from, 0, to, 0, bytes)
        };
        let Some(undo) = self.undo.as_ref().filter(|u| tokens.len() <= u.max_tokens) else {
            return Err(D::shape_error(format!(
                "no room to verify {}",
                tokens.len()
            )));
        };
        for (saved, (conv, ssm)) in undo.layers.iter().zip(st.recurrent()) {
            copy(conv, &saved.conv)?;
            copy(ssm, &saved.ssm)?;
        }
        if let Some(undo) = &mut self.undo {
            (undo.pos, undo.tokens) = (st.pos, tokens.len());
        }
        let t0 = self.prof.enabled.then(std::time::Instant::now);
        let mut uses = Vec::new();
        self.run_layers(st, tokens, Logits::AllDevice, None, None, &mut uses)?;
        let n_vocab = self.cfg.n_vocab as usize;
        let t = tokens.len();
        let ok = if let Some(undo) = &self.undo {
            let th = self.prof.enabled.then(std::time::Instant::now);
            let done = self.dev.argmax_rows(
                &undo.logits,
                n_vocab,
                t,
                &undo.argmax_scratch,
                &mut ids[..t],
            )?;
            if !done {
                let logits = read_floats(&self.dev, &undo.logits, t * n_vocab)?;
                for (row, dst) in logits.chunks_exact(n_vocab).zip(ids.iter_mut().take(t)) {
                    *dst = (0..row.len())
                        .max_by(|&a, &b| row[a].total_cmp(&row[b]).then(b.cmp(&a)))
                        .unwrap_or(0) as u32;
                }
            }
            if let Some(th) = th {
                self.prof.head_s += th.elapsed().as_secs_f64();
            }
            true
        } else {
            false
        };
        let tf = self.prof.enabled.then(std::time::Instant::now);
        self.follow(&uses, t);
        if let (Some(t0), Some(tf)) = (t0, tf) {
            if t == 1 {
                self.prof.decode_calls += 1;
            } else {
                self.prof.prefill_calls += 1;
                self.prof.prefill_tokens += t as u64;
            }
            self.prof.follow_s += tf.elapsed().as_secs_f64();
            self.prof.total_s += t0.elapsed().as_secs_f64();
        }
        Ok(ok)
    }

    /// Takes `st` back to where it was after the first `kept` tokens of the last
    /// [`Self::verify`] call, which was on `st` with nothing run since: the same state, bit by
    /// bit, as if only those had been run.
    pub fn keep(&self, st: &mut State<D::Buf>, kept: usize) -> Result<(), D::Error> {
        let fits = |u: &&Undo<D::Buf>| kept <= u.tokens && st.pos == u.pos + u.tokens;
        let Some(undo) = self.undo.as_ref().filter(fits) else {
            return Err(D::shape_error(format!("no call to keep {kept} tokens of")));
        };
        let gdp = self.layers.iter().filter_map(|l| match &l.mixer {
            MixerWeights::Gdp(g) => Some(g),
            MixerWeights::Attention(_) => None,
        });
        let w = &self.w;
        for ((u, (conv, ssm)), g) in undo.layers.iter().zip(st.recurrent()).zip(gdp) {
            self.dev.copy(&u.conv, 0, conv, 0, self.dev.buf_len(conv))?;
            self.dev.copy(&u.ssm, 0, ssm, 0, self.dev.buf_len(ssm))?;
            if kept == 0 {
                continue;
            }
            let b = GdpBuffers {
                q: &u.q,
                k: &u.k,
                v: &u.v,
                alpha: &u.alpha,
                beta: &u.beta,
                gate: &u.gate,
                conv: g.conv.raw(),
                dt: g.dt.raw(),
                a: g.a.raw(),
                norm: g.norm.raw(),
                conv_state: conv,
                ssm,
                scratch: &w.gdp_scratch,
                out: &w.gdp_out,
            };
            self.dev.gdp(&self.dims, &b, kept)?;
        }
        st.pos = undo.pos + kept;
        if let Some(m) = &mut st.mtp {
            m.truncate(st.pos, self.cfg.n_embd as usize);
        }
        self.dev.kick()
    }

    fn run(
        &mut self,
        st: &mut State<D::Buf>,
        tokens: &[u32],
        logits: Logits,
        trace: Option<Trace<'_>>,
        after_layer: Option<AfterLayer<'_>>,
    ) -> Result<Option<Vec<f32>>, D::Error> {
        let t0 = self.prof.enabled.then(std::time::Instant::now);
        let mut uses = Vec::new();
        let out = self.run_layers(st, tokens, logits, trace, after_layer, &mut uses)?;
        let tf = self.prof.enabled.then(std::time::Instant::now);
        self.follow(&uses, tokens.len());
        if let (Some(t0), Some(tf)) = (t0, tf) {
            if tokens.len() == 1 {
                self.prof.decode_calls += 1;
            } else {
                self.prof.prefill_calls += 1;
                self.prof.prefill_tokens += tokens.len() as u64;
            }
            self.prof.follow_s += tf.elapsed().as_secs_f64();
            self.prof.total_s += t0.elapsed().as_secs_f64();
        }
        Ok(out)
    }

    /// [`Self::run`] without the swaps; leaves the experts used in `uses`, as [`Self::follow`]
    /// takes them, if they are wanted.
    fn run_layers(
        &mut self,
        st: &mut State<D::Buf>,
        tokens: &[u32],
        logits: Logits,
        mut trace: Option<Trace<'_>>,
        mut after_layer: Option<AfterLayer<'_>>,
        uses: &mut Vec<(usize, usize, bool)>,
    ) -> Result<Option<Vec<f32>>, D::Error> {
        let t = tokens.len();
        if t == 0 || t > self.chunk || st.pos + t > self.ctx {
            return Err(D::shape_error(format!(
                "{t} tokens at {} (chunk {}, context {})",
                st.pos, self.chunk, self.ctx
            )));
        }
        let n_embd = self.cfg.n_embd as usize;
        let ns = self.cfg.streams as usize;
        let n = t * n_embd;
        let name = "token_embd.weight";
        let l = Loader {
            dev: &self.dev,
            model: self.model,
        };
        let (dims, ty, data) = l.tensor(name)?;
        let embd = Matrix::new(ty, dims[0] as usize, dims[1] as usize, data)
            .map_err(|e| weight_error::<D>(name, e))?;
        let mut e = vec![0.0; n];
        for (i, (&token, row)) in tokens.iter().zip(e.chunks_mut(n_embd)).enumerate() {
            let pos = st.pos + i;
            let mut from_media = false;
            for (start, count, embeds) in &st.media {
                if pos >= *start && pos < *start + *count {
                    let off = (pos - *start) * n_embd;
                    if off + n_embd <= embeds.len() {
                        row.copy_from_slice(&embeds[off..off + n_embd]);
                        from_media = true;
                        break;
                    }
                }
            }
            if !from_media {
                embd.row(token as usize, row)
                    .map_err(|e| weight_error::<D>(name, e))?;
            }
        }
        self.dev.buf_write_async(&self.w.embd, &bytes_of(&e))?;
        self.dev.stream_init(&self.w.embd, &self.w.streams, n, ns)?;

        // where the recurrent layers leave their inputs
        let undo = self
            .undo
            .as_ref()
            .filter(|_| matches!(logits, Logits::All | Logits::AllDevice));
        let mut saved = undo.iter().flat_map(|u| &u.layers);
        let mut pending = std::mem::take(&mut self.pending);
        let n_layers = self.layers.len();
        for il in 0..n_layers {
            // some of the swaps of the last call, not in this layer: their transfer goes behind
            // the layer's work, while the host is on its experts. Shared out over the layers
            // left; what remains after the last one (its own) is dropped.
            let (here, mut swaps): (Vec<_>, Vec<_>) =
                pending.into_iter().partition(|s| s.layer == il);
            pending = swaps.split_off(swaps.len().div_ceil(n_layers - il));
            pending.extend(here);
            let layer = &self.layers[il];
            self.read(&layer.attn.read, &layer.attn.norm, &self.w.x, t)?;
            // The router and the experts see the layer's input, not what the mixer leaves: they
            // are read back first. Then this thread sends the device through the resident
            // experts, the mixer and the shared feed-forward, while the pool starts on the
            // experts of the host: enqueueing takes the thread longer than the device keeps it
            // waiting.
            let tr = self.prof.enabled.then(std::time::Instant::now);
            let route = match layer.ffn.as_ref().and_then(|f| f.moe.as_ref()) {
                Some(moe) => Some(self.route(il, moe, t)?),
                None => None,
            };
            if let Some(tr) = tr {
                self.prof.route_s += tr.elapsed().as_secs_f64();
            }
            let prof_on = self.prof.enabled;
            let mut enq_s = 0.0f64;
            let mut enqueue = || -> Result<(), D::Error> {
                let te = prof_on.then(std::time::Instant::now);
                if let Some(r) = &route {
                    self.device_experts(r, t)?;
                }
                if let Some(f) = &mut trace {
                    f("attn_norm", il, &read_floats(&self.dev, &self.w.x, n)?);
                }
                match (&layer.mixer, &st.layers[il]) {
                    (MixerWeights::Gdp(g), LayerState::Gdp { conv, ssm }) => {
                        self.gdp(g, conv, ssm, saved.next(), t)?
                    }
                    (
                        MixerWeights::Attention(a),
                        LayerState::Attention {
                            keys,
                            values,
                            index,
                        },
                    ) => {
                        self.attention(a, [keys, values, index], st.pos, t)?;
                        if let Some(f) = &mut trace {
                            let width = self.cfg.n_head as usize * self.cfg.head_dim as usize;
                            f(
                                "kqv_out",
                                il,
                                &read_floats(&self.dev, &self.w.attn_out, t * width)?,
                            );
                        }
                    }
                    _ => return Err(D::shape_error("state of another model".into())),
                }
                self.write(&layer.attn, &self.w.mixed, t)?;
                if let Some(f) = &layer.ffn {
                    self.read(&f.io.read, &f.io.norm, &self.w.x, t)?;
                    self.mul(&f.up, &self.w.x, &self.w.hidden, t)?;
                    self.dev
                        .relu_sqr(&self.w.hidden, t * f.up.rows, self.cfg.relu_clamp)?;
                    let down = if route.is_some() {
                        &self.w.shared
                    } else {
                        &self.w.y
                    };
                    self.mul(&f.down, &self.w.hidden, down, t)?;
                }
                self.dev.kick()?;
                if !swaps.is_empty() {
                    self.send(&swaps)?;
                    self.dev.kick()?;
                }
                if let Some(te) = te {
                    enq_s += te.elapsed().as_secs_f64();
                }
                Ok(())
            };
            let mut stats = MoeStats::default();
            let th = self.prof.enabled.then(std::time::Instant::now);
            let host = match &route {
                Some(r) => {
                    let mut enqueued = Ok(());
                    let host = self.host_experts(r, &mut stats, &mut || enqueued = enqueue())?;
                    enqueued?;
                    host
                }
                None => {
                    enqueue()?;
                    Vec::new()
                }
            };
            if let Some(th) = th {
                self.prof.host_s += th.elapsed().as_secs_f64();
                self.prof.enqueue_s += enq_s;
            }
            if let Some(f) = &layer.ffn {
                if let Some(r) = &route {
                    let tc = self.prof.enabled.then(std::time::Instant::now);
                    let mut d2h_s = 0.0;
                    let sum = self.combine(r, &host, t, trace.is_some(), &mut d2h_s)?;
                    if let Some(f) = &mut trace {
                        f("ffn_moe_out", il, &sum);
                    }
                    self.dev.add_stream_write(
                        &self.w.streams,
                        f.io.mix.raw(),
                        f.io.write.raw(),
                        &self.w.shared,
                        &self.w.routed_out,
                        &self.w.y,
                        n,
                        self.cfg.streams as usize,
                    )?;
                    if let Some(tc) = tc {
                        self.prof.combine_s += tc.elapsed().as_secs_f64();
                        self.prof.combine_d2h_s += d2h_s;
                    }
                } else {
                    self.write(&f.io, &self.w.y, t)?;
                }
            }
            self.stats.device_experts += stats.device_experts;
            self.stats.host_experts += stats.host_experts;
            self.stats.host_seconds += stats.host_seconds;
            for (_, e, _) in route.iter().flat_map(|r| &r.uses) {
                self.usage[il][*e] += 1;
            }
            if let (Some(r), true) = (&route, self.adaptive.is_some()) {
                let used = r
                    .uses
                    .iter()
                    .map(|&(_, e, _)| (il, e, r.moe.slot[e].is_none()));
                uses.extend(used);
            }
            if let Some(Some(dir)) = self.steer_dirs.get(il) {
                self.dev.steer_streams(
                    &self.w.streams,
                    dir,
                    self.steer_scale,
                    self.steer_mode,
                    t,
                    self.cfg.n_embd as usize,
                    ns,
                )?;
            }
            if let Some(cap) = &mut self.capture_last {
                let e = self.cfg.n_embd as usize;
                let row_floats = e * ns;
                let mut raw = vec![0u8; 4 * row_floats];
                self.dev
                    .buf_read_at(&self.w.streams, 4 * (t - 1) * row_floats, &mut raw)?;
                let inv = 1.0 / ns as f32;
                let mut mean = vec![0f32; e];
                for (dim, m) in mean.iter_mut().enumerate() {
                    let mut sum = 0.0f32;
                    for s in 0..ns {
                        let off = 4 * (dim * ns + s);
                        sum += f32::from_le_bytes([
                            raw[off],
                            raw[off + 1],
                            raw[off + 2],
                            raw[off + 3],
                        ]);
                    }
                    *m = sum * inv;
                }
                cap.push(mean);
            }
            if let Some(f) = &mut trace {
                f(
                    "l_out",
                    il,
                    &read_floats(&self.dev, &self.w.streams, n * ns)?,
                );
            }
            if let Some(after) = &mut after_layer {
                let mut s = read_floats(&self.dev, &self.w.streams, n * ns)?;
                after(il, &mut s);
                self.dev.buf_write_at(&self.w.streams, 0, &bytes_of(&s))?;
            }
            swap_slots(&mut self.layers, &swaps);
            self.stats.swaps += swaps.len() as u64;
        }
        st.pos += t;
        if logits == Logits::None && trace.is_none() && self.mtp.is_none() {
            return Ok(None);
        }
        let th = self.prof.enabled.then(std::time::Instant::now);
        self.read(&self.head_read, &self.output_norm, &self.w.x, t)?;
        if self.mtp.is_some() {
            if st.mtp.is_none() {
                st.mtp = Some(self.alloc_mtp_state()?);
            }
            if let Some(m) = &mut st.mtp {
                let h = read_floats(&self.dev, &self.w.x, n)?;
                m.hist_tok.extend_from_slice(tokens);
                m.hist_h.extend_from_slice(&h);
            }
        }
        if let Some(f) = &mut trace {
            f("result_norm", 0, &read_floats(&self.dev, &self.w.x, n)?);
        }
        if logits == Logits::None {
            return Ok(None);
        }
        let n_vocab = self.cfg.n_vocab as usize;
        // a row at a time, as in a call of one token
        let head = |row: usize| {
            let from = 4 * row * n_embd;
            self.dev
                .copy(&self.w.x, from, &self.w.last, 0, 4 * n_embd)?;
            self.mul(&self.output, &self.w.last, &self.w.out, 1)
        };
        let res = if let Some(undo) = undo {
            // Batched multi-token `output` matvec: reads `output.weight` ONCE for all `t` tokens
            // (bit-identical per row on SYCL for `t <= 15`).
            self.mul(&self.output, &self.w.x, &undo.logits, t)?;
            if logits == Logits::AllDevice {
                Ok(None)
            } else {
                read_floats(&self.dev, &undo.logits, t * n_vocab).map(Some)
            }
        } else {
            head(t - 1)?;
            read_floats(&self.dev, &self.w.out, n_vocab).map(Some)
        };
        if let Some(th) = th {
            self.prof.head_s += th.elapsed().as_secs_f64();
        }
        res
    }

    /// Runs the layers and selects the argmax of the last token's logits on the device.
    /// If the backend does not support `argmax_row`, returns `Ok(None)` before touching `st`.
    fn run_layers_argmax(
        &mut self,
        st: &mut State<D::Buf>,
        tokens: &[u32],
        uses: &mut Vec<(usize, usize, bool)>,
    ) -> Result<Option<u32>, D::Error> {
        let t = tokens.len();
        self.run_layers(st, tokens, Logits::None, None, None, uses)?;
        let th = self.prof.enabled.then(std::time::Instant::now);
        let n_embd = self.cfg.n_embd as usize;
        let n_vocab = self.cfg.n_vocab as usize;
        self.read(&self.head_read, &self.output_norm, &self.w.x, t)?;
        let from = 4 * (t - 1) * n_embd;
        self.dev
            .copy(&self.w.x, from, &self.w.last, 0, 4 * n_embd)?;
        self.mul(&self.output, &self.w.last, &self.w.out, 1)?;
        let id = self
            .dev
            .argmax_row(&self.w.out, n_vocab, &self.w.argmax_scratch)?;
        let id = match id {
            Some(id) => Some(id),
            None => {
                // Backend without device argmax: download logits from `w.out` we already computed.
                let logits = read_floats(&self.dev, &self.w.out, n_vocab)?;
                let best = (0..logits.len())
                    .max_by(|&a, &b| logits[a].total_cmp(&logits[b]).then(b.cmp(&a)))
                    .unwrap_or(0) as u32;
                Some(best)
            }
        };
        if let Some(th) = th {
            self.prof.head_s += th.elapsed().as_secs_f64();
        }
        Ok(id)
    }

    fn mul(&self, w: &Weight<D::Buf>, x: &D::Buf, y: &D::Buf, t: usize) -> Result<(), D::Error> {
        match &w.data {
            WeightData::Raw(buf) => self.dev.matvec(w.ty, buf, x, y, w.rows, w.cols, t),
            WeightData::Packed(wv, sc) => self.dev.matvec_repacked(wv, sc, x, y, w.rows, w.cols, t),
        }
    }

    /// One value per dimension out of the streams, then RMS norm.
    fn read(
        &self,
        weights: &Weight<D::Buf>,
        norm: &Weight<D::Buf>,
        x: &D::Buf,
        t: usize,
    ) -> Result<(), D::Error> {
        let n = self.cfg.n_embd as usize;
        self.dev.stream_read_rms_norm(
            &self.w.streams,
            weights.raw(),
            norm.raw(),
            &self.w.sum,
            x,
            t,
            n,
            self.cfg.streams as usize,
            self.cfg.rms_eps,
        )
    }

    fn write(&self, io: &Streams<D::Buf>, update: &D::Buf, t: usize) -> Result<(), D::Error> {
        self.dev.stream_write(
            &self.w.streams,
            io.mix.raw(),
            io.write.raw(),
            update,
            t * self.cfg.n_embd as usize,
            self.cfg.streams as usize,
        )
    }

    fn layer_norm(
        &self,
        x: &D::Buf,
        n: &Norm<D::Buf>,
        y: &D::Buf,
        rows: usize,
    ) -> Result<(), D::Error> {
        self.dev.layer_norm(
            x,
            n.w.raw(),
            n.b.raw(),
            y,
            n.w.cols,
            rows,
            self.cfg.norm_eps,
        )
    }

    fn gdp(
        &self,
        g: &Gdp<D::Buf>,
        conv_state: &D::Buf,
        ssm: &D::Buf,
        save: Option<&UndoGdp<D::Buf>>,
        t: usize,
    ) -> Result<(), D::Error> {
        let w = &self.w;
        self.dev.keep_input(&w.x, t, self.cfg.n_embd as usize);
        let r = (|| {
            self.mul(&g.q, &w.x, &w.q, t)?;
            self.mul(&g.k, &w.x, &w.k, t)?;
            self.mul(&g.v, &w.x, &w.v, t)?;
            self.mul(&g.alpha, &w.x, &w.alpha, t)?;
            self.mul(&g.beta, &w.x, &w.beta, t)?;
            self.mul(&g.gate, &w.x, &w.gate, t)
        })();
        self.dev.release_input();
        r?;
        if let Some(u) = save {
            for (from, to, rows) in [
                (&w.q, &u.q, g.q.rows),
                (&w.k, &u.k, g.k.rows),
                (&w.v, &u.v, g.v.rows),
                (&w.alpha, &u.alpha, g.alpha.rows),
                (&w.beta, &u.beta, g.beta.rows),
                (&w.gate, &u.gate, g.gate.rows),
            ] {
                self.dev.copy(from, 0, to, 0, 4 * t * rows)?;
            }
        }
        let b = GdpBuffers {
            q: &w.q,
            k: &w.k,
            v: &w.v,
            alpha: &w.alpha,
            beta: &w.beta,
            gate: &w.gate,
            conv: g.conv.raw(),
            dt: g.dt.raw(),
            a: g.a.raw(),
            norm: g.norm.raw(),
            conv_state,
            ssm,
            scratch: &w.gdp_scratch,
            out: &w.gdp_out,
        };
        self.dev.gdp(&self.dims, &b, t)?;
        self.mul(&g.out, &w.gdp_out, &w.mixed, t)
    }

    /// `[keys, values, index]` are the layer's caches, `pos` the position of the first token.
    fn attention(
        &self,
        a: &Attention<D::Buf>,
        [keys, values, index]: [&D::Buf; 3],
        pos: usize,
        t: usize,
    ) -> Result<(), D::Error> {
        let w = &self.w;
        let (heads, dim) = (self.cfg.n_head as usize, self.cfg.head_dim as usize);
        let index_dim = self.cfg.indexer_head_dim as usize;
        let top_k = self.cfg.indexer_top_k as usize;
        let index_heads = self.cfg.indexer_heads as usize;
        self.dev.keep_input(&w.x, t, self.cfg.n_embd as usize);
        let r = (|| {
            self.mul(&a.q, &w.x, &w.aq, t)?;
            self.mul(&a.k, &w.x, &w.ak, t)?;
            self.mul(&a.v, &w.x, &w.av, t)?;
            self.mul(&a.index_k, &w.x, &w.index_raw, t)?;
            if pos + t > top_k {
                self.mul(&a.proj, &w.x, &w.weights, t)?;
            }
            Ok(())
        })();
        self.dev.release_input();
        r?;
        self.layer_norm(&w.index_raw, &a.index_norm, &w.index_key, t)?;
        self.dev.kv_store(&w.ak, keys, pos, t, dim, self.cache_k)?;
        self.dev
            .kv_store(&w.av, values, pos, t, dim, self.cache_v)?;
        self.dev
            .kv_store(&w.index_key, index, pos, t, index_dim, self.index_ty)?;
        if pos + t > top_k {
            self.layer_norm(&w.x, &a.q_norm, &w.normed, t)?;
            self.mul(&a.q_b, &w.normed, &w.iq, t)?;
        }
        // Pre-compute sparse top-k cell lists in batches of `INDEX_BATCH` tokens when `pos + t > top_k`
        // (cuts synchronous D2H round-trips by up to 16× during long-context prefill).
        let mut batched_chosen: Vec<Option<Vec<u32>>> = Vec::new();
        if t > 1 && pos + t > top_k {
            batched_chosen.resize(t, None);
            let mut b0 = 0;
            while b0 < t {
                // Skip dense prefix tokens (`pos + i + 1 <= top_k`).
                if pos + b0 < top_k {
                    b0 += 1;
                    continue;
                }
                let blen = (t - b0).min(INDEX_BATCH);
                let bpos = pos + b0;
                if self.dev.indexer_scores_kv_batch(
                    &w.iq,
                    &w.weights,
                    b0,
                    index,
                    &w.score,
                    index_heads,
                    index_dim,
                    bpos,
                    blen,
                    self.index_ty,
                )? {
                    let max_cells = bpos + blen;
                    let all_scores = read_floats(&self.dev, &w.score, blen * max_cells)?;
                    for j in 0..blen {
                        let cells = bpos + j + 1;
                        let row = &all_scores[j * max_cells..j * max_cells + cells];
                        batched_chosen[b0 + j] =
                            Some(top_cells(row, top_k).iter().map(|&c| c as u32).collect());
                    }
                    b0 += blen;
                } else {
                    batched_chosen.clear();
                    break;
                }
            }
        }
        // Fast batched prefill path (`t > 1`): processes sub-batches of up to `INDEX_BATCH` tokens
        // in one batched kernel launch (dense causal when `pos + i + 1 <= top_k`, sparse otherwise),
        // eliminating per-token copies and thousands of kernel launches per chunk.
        let mut batched_ok = false;
        if t > 1 {
            batched_ok = true;
            let mut i = 0;
            while i < t {
                let dense = pos + i < top_k;
                let max_len = if dense {
                    (top_k - (pos + i)).min(t - i)
                } else {
                    t - i
                };
                let blen = max_len.min(INDEX_BATCH);
                let bpos = pos + i;
                let ok = if dense {
                    self.dev.mqa_attend_prefill_kv(
                        &w.aq,
                        i,
                        keys,
                        values,
                        None,
                        bpos,
                        blen,
                        bpos + blen,
                        &w.ids,
                        &w.attn_scratch,
                        &w.attn_out,
                        heads,
                        dim,
                        self.cache_k,
                        self.cache_v,
                    )?
                } else if !batched_chosen.is_empty() {
                    let mut flat = Vec::with_capacity(blen * top_k);
                    for j in 0..blen {
                        if let Some(c) = &batched_chosen[i + j] {
                            flat.extend_from_slice(c);
                        }
                    }
                    self.dev.mqa_attend_prefill_kv(
                        &w.aq,
                        i,
                        keys,
                        values,
                        Some(&flat),
                        bpos,
                        blen,
                        top_k,
                        &w.ids,
                        &w.attn_scratch,
                        &w.attn_out,
                        heads,
                        dim,
                        self.cache_k,
                        self.cache_v,
                    )?
                } else {
                    false
                };
                if !ok {
                    batched_ok = false;
                    break;
                }
                i += blen;
            }
        }
        // Fallback / single-token path: every token sees the cells up to its own
        for i in if batched_ok { t..t } else { 0..t } {
            let cells = pos + i + 1;
            let chosen: Option<Vec<u32>> = if cells <= top_k {
                None
            } else if !batched_chosen.is_empty() {
                batched_chosen[i].take()
            } else {
                let (iq, wt) = if t == 1 {
                    (&w.iq, &w.weights)
                } else {
                    let q = 4 * index_heads * index_dim;
                    self.dev.copy(&w.iq, i * q, &w.iq_one, 0, q)?;
                    let p = 4 * index_heads;
                    self.dev.copy(&w.weights, i * p, &w.weights_one, 0, p)?;
                    (&w.iq_one, &w.weights_one)
                };
                self.dev.indexer_scores_kv(
                    iq,
                    wt,
                    index,
                    &w.score,
                    index_heads,
                    index_dim,
                    cells,
                    self.index_ty,
                )?;
                Some(
                    top_cells(&read_floats(&self.dev, &w.score, cells)?, top_k)
                        .iter()
                        .map(|&c| c as u32)
                        .collect(),
                )
            };
            let n_cells = chosen.as_ref().map_or(cells, Vec::len);
            if t == 1 {
                self.dev.mqa_attend_kv(
                    &w.aq,
                    keys,
                    values,
                    chosen.as_deref(),
                    n_cells,
                    &w.ids,
                    &w.attn_scratch,
                    &w.attn_out,
                    heads,
                    dim,
                    self.cache_k,
                    self.cache_v,
                )?;
            } else {
                let width = 4 * heads * dim;
                self.dev.copy(&w.aq, i * width, &w.q_one, 0, width)?;
                self.dev.mqa_attend_kv(
                    &w.q_one,
                    keys,
                    values,
                    chosen.as_deref(),
                    n_cells,
                    &w.ids,
                    &w.attn_scratch,
                    &w.out_one,
                    heads,
                    dim,
                    self.cache_k,
                    self.cache_v,
                )?;
                self.dev
                    .copy(&w.out_one, 0, &w.attn_out, i * width, width)?;
            }
        }
        self.mul(&a.out, &w.attn_out, &w.mixed, t)
    }

    /// The router's choices for `t` tokens, from the streams as they are.
    fn route<'a>(
        &self,
        il: usize,
        moe: &'a Moe<D::Buf>,
        t: usize,
    ) -> Result<Route<'a, D::Buf>, D::Error> {
        let w = &self.w;
        let c = &self.cfg;
        let n_expert = c.n_expert as usize;
        self.read(&moe.read, &moe.pre_norm, &w.routed, t)?;
        self.dev.keep_input(&w.routed, t, c.n_embd as usize);
        let r = (|| {
            self.mul(&moe.gate, &w.routed, &w.logits, t)?;
            self.mul(&moe.latent_down, &w.routed, &w.latent, t)
        })();
        self.dev.release_input();
        r?;
        let lat = c.latent_dim as usize;
        let l_bytes = 4 * t * n_expert;
        let z_bytes = 4 * t * lat;
        self.dev.copy(&w.logits, 0, &w.route_buf, 0, l_bytes)?;
        self.dev
            .copy(&w.latent, 0, &w.route_buf, l_bytes, z_bytes)?;
        let both = read_floats(&self.dev, &w.route_buf, t * (n_expert + lat))?;
        let (logits, latent) = both.split_at(t * n_expert);
        let latent = latent.to_vec();

        // router, as in the reference: per use (token, expert, weight)
        let mut uses: Vec<(usize, usize, f32)> = Vec::with_capacity(t * c.n_expert_used as usize);
        for (token, logits) in logits.chunks(n_expert).enumerate() {
            let prob = |v: f32| 1.0 / (1.0 + (-v).exp());
            let score: Vec<f32> = logits
                .iter()
                .zip(&moe.bias)
                .map(|(&v, b)| if c.router_bias_on_logits { v } else { prob(v) } + b)
                .collect();
            let mut top = top_experts(&score, c.n_expert_used as usize);
            let mut weights: Vec<f32> = top.iter().map(|&e| prob(logits[e])).collect();
            if let Some(ak) = &self.adaptive_topk
                && !ak.exclude_layers.contains(&il)
            {
                prune_adaptive_topk(&mut top, &mut weights, ak, &moe.slot);
            }
            if c.expert_norm {
                let sum = weights.iter().sum::<f32>().max(MIN_WEIGHT_SUM);
                weights.iter_mut().for_each(|w| *w /= sum);
            }
            if c.expert_scale != 0.0 {
                weights.iter_mut().for_each(|w| *w *= c.expert_scale);
            }
            uses.extend(top.iter().zip(weights).map(|(&e, w)| (token, e, w)));
        }
        let mut device_pairs = Vec::new();
        let mut host_pairs = Vec::new();
        for &(token, e, _) in &uses {
            match moe.slot[e] {
                Some(s) => device_pairs.push((s, token as u32)),
                None => host_pairs.push(Pair {
                    expert: e as u32,
                    token: token as u32,
                    slot: host_pairs.len() as u32,
                }),
            }
        }
        Ok(Route {
            moe,
            uses,
            device_pairs,
            host_pairs,
            latent,
        })
    }

    /// Enqueues the resident experts of `r`; their results stay in `experts_out`.
    fn device_experts(&self, r: &Route<'_, D::Buf>, t: usize) -> Result<(), D::Error> {
        let w = &self.w;
        let experts = r.moe.experts.as_ref();
        if let Some((up, down)) = experts.filter(|_| !r.device_pairs.is_empty()) {
            self.dev.mxfp4_experts(
                up,
                down,
                self.cfg.latent_dim as usize,
                r.moe.hidden,
                &r.device_pairs,
                t,
                &w.latent,
                &w.experts_out,
                &w.experts_pairs,
                &w.experts_scratch,
                self.cfg.relu_clamp,
            )?;
            self.dev.kick()?;
        }
        Ok(())
    }

    /// Runs the host's experts of `r`, with this thread going through `beside` (once) first.
    /// Returns their results, one after the other.
    fn host_experts(
        &self,
        r: &Route<'_, D::Buf>,
        stats: &mut MoeStats,
        beside: &mut dyn FnMut(),
    ) -> Result<Vec<f32>, D::Error> {
        stats.device_experts = r.device_pairs.len() as u64;
        stats.host_experts = r.host_pairs.len() as u64;
        if r.host_pairs.is_empty() {
            beside();
            return Ok(Vec::new());
        }
        let l = Loader {
            dev: &self.dev,
            model: self.model,
        };
        let tensor = |name: &str| -> Result<ExpertTensor<'m>, D::Error> {
            let (dims, ty, data) = l.tensor(name)?;
            Ok(ExpertTensor {
                ty,
                rows: dims[1] as usize,
                cols: dims[0] as usize,
                data,
            })
        };
        let start = std::time::Instant::now();
        let (up, down) = (tensor(&r.moe.up_name)?, tensor(&r.moe.down_name)?);
        if self.read_ahead {
            let mut ids: Vec<usize> = r.host_pairs.iter().map(|p| p.expert as usize).collect();
            ids.sort_unstable();
            ids.dedup();
            let n_expert = self.cfg.n_expert as usize;
            for t in [&up, &down] {
                let size = t.data.len() / n_expert;
                for &e in &ids {
                    rustico_cpu::engram::read_ahead(&t.data[e * size..(e + 1) * size]);
                }
            }
        }
        let mut out = vec![0.0; r.host_pairs.len() * self.cfg.latent_dim as usize];
        self.experts.run_beside(
            &up,
            &down,
            self.cfg.relu_clamp,
            &r.latent,
            &r.host_pairs,
            &mut out,
            beside,
        );
        stats.host_seconds = start.elapsed().as_secs_f64();
        Ok(out)
    }

    /// Leaves the routed half of a MoE layer in `routed_out` from the results of its experts, and
    /// returns their weighted sums, in the latent space (empty when combined on the device and
    /// `need_sum` is false).
    fn combine(
        &self,
        r: &Route<'_, D::Buf>,
        host: &[f32],
        t: usize,
        need_sum: bool,
        d2h_s: &mut f64,
    ) -> Result<Vec<f32>, D::Error> {
        let w = &self.w;
        let moe = r.moe;
        let latent = self.cfg.latent_dim as usize;

        if !need_sum {
            // Fast path: sum only host experts on CPU, upload async, and let the device add its
            // own resident experts in-place without any D2H sync of `experts_out`.
            let mut sum = vec![0.0; t * latent];
            let mut starts = vec![0u32; t + 1];
            let mut weights = Vec::with_capacity(r.device_pairs.len());
            let mut h = host.chunks(latent);
            for &(token, e, weight) in &r.uses {
                if moe.slot[e].is_some() {
                    weights.push(weight);
                    starts[token + 1] += 1;
                } else {
                    let into = &mut sum[token * latent..(token + 1) * latent];
                    for (s, y) in into.iter_mut().zip(h.next().unwrap_or_default()) {
                        *s += weight * y;
                    }
                }
            }
            for tok in 0..t {
                starts[tok + 1] += starts[tok];
            }
            self.dev.buf_write_async(&w.latent, &bytes_of(&sum))?;
            let done_on_device = if weights.is_empty() {
                true
            } else {
                self.dev.combine_experts(
                    &w.experts_out,
                    &starts,
                    &weights,
                    &w.combine_meta,
                    &w.latent,
                    t,
                    latent,
                )?
            };
            if done_on_device {
                self.dev.rms_norm(
                    &w.latent,
                    moe.routed_norm.raw(),
                    &w.routed_sum,
                    t,
                    latent,
                    self.cfg.rms_eps,
                )?;
                self.mul(&moe.latent_up, &w.routed_sum, &w.routed_out, t)?;
                return Ok(Vec::new());
            }
        }

        let td = self.prof.enabled.then(std::time::Instant::now);
        let device = if r.device_pairs.is_empty() {
            Vec::new()
        } else {
            read_floats(&self.dev, &w.experts_out, r.device_pairs.len() * latent)?
        };
        if let Some(td) = td {
            *d2h_s += td.elapsed().as_secs_f64();
        }

        // summed in the router's order, as the reference
        let mut sum = vec![0.0; t * latent];
        let (mut d, mut h) = (device.chunks(latent), host.chunks(latent));
        for &(token, e, weight) in &r.uses {
            let y = if moe.slot[e].is_some() {
                d.next()
            } else {
                h.next()
            };
            let into = &mut sum[token * latent..(token + 1) * latent];
            for (s, y) in into.iter_mut().zip(y.unwrap_or_default()) {
                *s += weight * y;
            }
        }
        self.dev.buf_write_async(&w.latent, &bytes_of(&sum))?;
        self.dev.rms_norm(
            &w.latent,
            moe.routed_norm.raw(),
            &w.routed_sum,
            t,
            latent,
            self.cfg.rms_eps,
        )?;
        self.mul(&moe.latent_up, &w.routed_sum, &w.routed_out, t)?;
        Ok(sum)
    }
}

#[cfg(test)]
mod tests {
    use super::{first_experts, most_used_experts, top_experts};

    #[test]
    fn residents_go_where_the_uses_are() {
        // three layers of four experts, the second without a mixture
        let usage = vec![vec![9, 0, 8, 7], vec![], vec![0, 30, 0, 1]];
        let kept = most_used_experts(&usage, &[2, 0, 2], 4);
        assert_eq!(kept, [vec![0, 2, 3], vec![], vec![1]]);
        // the ties of the unused ones are shared out
        let kept = most_used_experts(&usage, &[3, 0, 3], 4);
        assert_eq!(kept, [vec![0, 2, 3], vec![], vec![0, 1, 3]]);
        // without statistics: the first ones, evenly
        let counts = [3, 0, 2];
        assert_eq!(
            most_used_experts(&Vec::new(), &counts, 4),
            first_experts(&counts)
        );
    }

    #[test]
    fn top_experts_is_the_head_of_the_stable_sort() {
        // few distinct values: plenty of ties
        let score: Vec<f32> = (0..512u32).map(|i| ((i * 7919) % 23) as f32).collect();
        let mut want: Vec<usize> = (0..score.len()).collect();
        want.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
        for k in [0, 1, 10, 511, 512, 600] {
            assert_eq!(top_experts(&score, k), want[..k.min(512)]);
        }
    }

    #[test]
    fn adaptive_topk_pruning_respects_floor_and_mass() {
        let all_host = vec![None; 10];
        let mut top = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        // Strongly peaked distribution: top 5 hold >95% of mass.
        let mut w = vec![0.40, 0.25, 0.15, 0.10, 0.06, 0.01, 0.01, 0.01, 0.005, 0.005];
        super::prune_adaptive_topk(&mut top, &mut w, &super::AdaptiveTopK::default(), &all_host);
        assert_eq!(top.len(), 5);
        assert_eq!(top, vec![0, 1, 2, 3, 4]);

        // Uniform distribution: needs 9 experts to reach 0.87 cumulative mass.
        let mut top2: Vec<usize> = (0..10).collect();
        let mut w2 = vec![0.1f32; 10];
        super::prune_adaptive_topk(
            &mut top2,
            &mut w2,
            &super::AdaptiveTopK::default(),
            &all_host,
        );
        assert_eq!(top2.len(), 9);

        // Hybrid VRAM/RAM: 6 resident experts hold 0.68 mass, 4 host hold 0.12, 0.09, 0.06, 0.05.
        // Keeping all 6 resident experts + top 2 host reaches 0.89 >= 0.87 (dropping 2 host experts).
        let mut slots = vec![None; 10];
        for i in [0, 1, 2, 4, 6, 8] {
            slots[i] = Some(i as u32);
        }
        let mut top3: Vec<usize> = (0..10).collect();
        let mut w3 = vec![0.20, 0.15, 0.12, 0.12, 0.09, 0.09, 0.07, 0.06, 0.05, 0.05];
        super::prune_adaptive_topk(&mut top3, &mut w3, &super::AdaptiveTopK::default(), &slots);
        // Kept: all 6 resident (0,1,2,4,6,8) + top 2 host (3 with 0.12, 5 with 0.09) = 8 experts, only 2 host.
        assert_eq!(top3.len(), 8);
        assert_eq!(top3.iter().filter(|&&e| slots[e].is_none()).count(), 2);
    }
}
