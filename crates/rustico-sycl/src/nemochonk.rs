//! NemoChonk on the device: dense matrices, norms, GDP, sparse attention and the resident
//! experts of every MoE layer run there; the router's choice, the indexer's cell selection and
//! the other experts run on the host. A call takes up to `chunk` tokens of one sequence, which
//! go through each layer together. A sequence is a [`State`].

use std::ffi::c_int;

use rustico_cpu::kernels::experts::{ExpertTensor, Pair};
use rustico_cpu::kernels::mxfp4::LatentExperts;
use rustico_cpu::reference::Matrix;
use rustico_cpu::reference::nemochonk::{GdpDims, top_cells};
use rustico_cpu::threads::ThreadPool;
use rustico_gguf::{GgmlType, GgufModel};
use rustico_model::nemochonk::{Ffn, Mixer, NemoChonkConfig};

use crate::{
    DeviceBuf, GdpBuffers, QuantType, RawCtx, Result, SyclDevice, SyclError, chk, gdp_scratch_len,
    mxfp4_scratch_bytes,
};

/// Below this the sum of the chosen experts' probabilities is not divided by (as the reference).
const MIN_WEIGHT_SUM: f32 = 6.103_515_6e-5;

unsafe extern "C" {
    fn rsycl_nc_stream_init(
        c: *mut RawCtx,
        x: *const f32,
        streams: *mut f32,
        n: c_int,
        ns: c_int,
    ) -> c_int;
    fn rsycl_nc_stream_read(
        c: *mut RawCtx,
        streams: *const f32,
        w: *const f32,
        x: *mut f32,
        n: c_int,
        ns: c_int,
    ) -> c_int;
    fn rsycl_nc_stream_write(
        c: *mut RawCtx,
        streams: *mut f32,
        mix: *const f32,
        write: *const f32,
        u: *const f32,
        n: c_int,
        ns: c_int,
    ) -> c_int;
    fn rsycl_nc_relu_sqr(c: *mut RawCtx, x: *mut f32, n: c_int, limit: f32) -> c_int;
    fn rsycl_nc_layer_norm(
        c: *mut RawCtx,
        x: *const f32,
        w: *const f32,
        b: *const f32,
        y: *mut f32,
        n: c_int,
        rows: c_int,
        eps: f32,
    ) -> c_int;
    fn rsycl_nc_add(c: *mut RawCtx, a: *const f32, b: *const f32, y: *mut f32, n: c_int) -> c_int;
}

/// A weight matrix (or vector) on the device.
struct Weight {
    buf: DeviceBuf,
    ty: QuantType,
    rows: usize,
    cols: usize,
}

struct Norm {
    w: Weight,
    b: Weight,
}

struct Streams {
    read: Weight,
    mix: Weight,
    write: Weight,
    norm: Weight,
}

struct Gdp {
    q: Weight,
    k: Weight,
    v: Weight,
    alpha: Weight,
    beta: Weight,
    gate: Weight,
    out: Weight,
    conv: Weight,
    dt: Weight,
    a: Weight,
    norm: Weight,
}

struct Attention {
    q: Weight,
    k: Weight,
    v: Weight,
    out: Weight,
    index_k: Weight,
    index_norm: Norm,
    q_b: Weight,
    q_norm: Norm,
    proj: Weight,
}

enum MixerWeights {
    Gdp(Box<Gdp>),
    Attention(Box<Attention>),
}

struct Moe {
    read: Weight,
    pre_norm: Weight,
    gate: Weight,
    bias: Vec<f32>,
    latent_down: Weight,
    latent_up: Weight,
    routed_norm: Weight,
    /// The resident experts on the device (none: no buffers), one after the other.
    experts: Option<(DeviceBuf, DeviceBuf)>,
    /// Where expert `e` is among the resident ones, if it is one.
    slot: Vec<Option<u32>>,
    hidden: usize,
    up_name: String,
    down_name: String,
}

struct FeedForward {
    io: Streams,
    up: Weight,
    down: Weight,
    moe: Option<Moe>,
}

struct Layer {
    attn: Streams,
    mixer: MixerWeights,
    ffn: Option<FeedForward>,
}

/// Activations of one token, reused by every layer.
struct Work {
    embd: DeviceBuf,
    streams: DeviceBuf,
    sum: DeviceBuf,
    x: DeviceBuf,
    routed: DeviceBuf,
    mixed: DeviceBuf,
    hidden: DeviceBuf,
    y: DeviceBuf,
    shared: DeviceBuf,
    // GDP
    q: DeviceBuf,
    k: DeviceBuf,
    v: DeviceBuf,
    alpha: DeviceBuf,
    beta: DeviceBuf,
    gate: DeviceBuf,
    gdp_scratch: DeviceBuf,
    gdp_out: DeviceBuf,
    // attention
    q_one: DeviceBuf,
    out_one: DeviceBuf,
    iq_one: DeviceBuf,
    weights_one: DeviceBuf,
    aq: DeviceBuf,
    ak: DeviceBuf,
    av: DeviceBuf,
    index_raw: DeviceBuf,
    index_key: DeviceBuf,
    normed: DeviceBuf,
    iq: DeviceBuf,
    weights: DeviceBuf,
    score: DeviceBuf,
    ids: DeviceBuf,
    attn_scratch: DeviceBuf,
    attn_out: DeviceBuf,
    // MoE
    logits: DeviceBuf,
    latent: DeviceBuf,
    experts_out: DeviceBuf,
    experts_pairs: DeviceBuf,
    experts_scratch: DeviceBuf,
    routed_sum: DeviceBuf,
    routed_out: DeviceBuf,
    out: DeviceBuf,
    last: DeviceBuf,
}

/// Sees an activation: name, layer, values.
pub type Trace<'a> = &'a mut dyn FnMut(&str, usize, &[f32]);
/// May replace the streams a layer leaves: layer, streams.
pub type AfterLayer<'a> = &'a mut dyn FnMut(usize, &mut [f32]);

/// What a layer remembers of a sequence.
enum LayerState {
    Gdp {
        conv: DeviceBuf,
        ssm: DeviceBuf,
    },
    /// Keys, values and indexer keys of every past token.
    Attention {
        keys: DeviceBuf,
        values: DeviceBuf,
        index: DeviceBuf,
    },
}

/// One sequence.
pub struct State {
    layers: Vec<LayerState>,
    pos: usize,
}

impl State {
    /// Tokens seen.
    pub fn pos(&self) -> usize {
        self.pos
    }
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
    pub host_seconds: f64,
}

/// How often the router chose every expert of every layer (empty for layers without experts).
pub type Usage = Vec<Vec<u64>>;

/// The first `n` experts of every layer, the resident set without usage statistics.
pub fn first_experts(counts: &[usize]) -> Vec<Vec<u32>> {
    counts.iter().map(|&n| (0..n as u32).collect()).collect()
}

/// The `counts[il]` most used experts of every layer (ties to the lower id).
pub fn most_used_experts(usage: &Usage, counts: &[usize]) -> Vec<Vec<u32>> {
    counts
        .iter()
        .enumerate()
        .map(|(il, &n)| {
            let used = usage.get(il).map_or(&[][..], Vec::as_slice);
            let mut ids: Vec<u32> = (0..used.len() as u32).collect();
            ids.sort_by_key(|&e| std::cmp::Reverse(used[e as usize]));
            ids.truncate(n);
            ids.sort_unstable();
            // no statistics for the layer: its first experts
            if used.is_empty() {
                (0..n as u32).collect()
            } else {
                ids
            }
        })
        .collect()
}

pub struct NemoChonkSycl<'m> {
    dev: SyclDevice,
    pub cfg: NemoChonkConfig,
    model: &'m GgufModel,
    layers: Vec<Layer>,
    head_read: Weight,
    output_norm: Weight,
    output: Weight,
    w: Work,
    experts: LatentExperts,
    dims: GdpDims,
    ctx: usize,
    chunk: usize,
    pub stats: MoeStats,
    /// Filled by every call.
    pub usage: Usage,
}

fn bytes_of(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn read_floats(b: &DeviceBuf, n: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0u8; 4 * n];
    b.read(&mut raw)?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn ptr(b: &DeviceBuf) -> *const f32 {
    b.ptr as *const f32
}

fn ptr_mut(b: &DeviceBuf) -> *mut f32 {
    b.ptr as *mut f32
}

fn weight_error(name: &str, what: impl std::fmt::Display) -> SyclError {
    SyclError::Shape(format!("{name}: {what}"))
}

struct Loader<'a, 'm> {
    dev: &'a SyclDevice,
    model: &'m GgufModel,
}

impl<'m> Loader<'_, 'm> {
    fn tensor(&self, name: &str) -> Result<(&'m [u64], GgmlType, &'m [u8])> {
        let model: &'m GgufModel = self.model;
        model
            .tensor(name)
            .zip(model.tensor_data(name))
            .map(|(t, data)| (t.dims.as_slice(), t.ty, data))
            .ok_or_else(|| weight_error(name, "missing"))
    }

    fn upload(&self, data: &[u8]) -> Result<DeviceBuf> {
        let buf = self.dev.alloc(data.len())?;
        buf.write(data)?;
        Ok(buf)
    }

    fn weight(&self, name: &str) -> Result<Weight> {
        let (dims, ty, data) = self.tensor(name)?;
        let ty = match ty {
            GgmlType::F32 => QuantType::F32,
            GgmlType::BF16 => QuantType::Bf16,
            GgmlType::Q8_0 => QuantType::Q8_0,
            GgmlType::Q5_K => QuantType::Q5K,
            GgmlType::Q6_K => QuantType::Q6K,
            GgmlType::Q4_K => QuantType::Q4K,
            other => return Err(weight_error(name, format!("type {other:?} not handled"))),
        };
        Ok(Weight {
            buf: self.upload(data)?,
            ty,
            cols: dims[0] as usize,
            rows: dims.get(1).map_or(1, |&r| r as usize),
        })
    }

    fn norm(&self, name: &str) -> Result<Norm> {
        Ok(Norm {
            w: self.weight(&format!("{name}.weight"))?,
            b: self.weight(&format!("{name}.bias"))?,
        })
    }

    fn vector(&self, name: &str) -> Result<Vec<f32>> {
        let (dims, ty, data) = self.tensor(name)?;
        let rows = dims.get(1).map_or(1, |&r| r as usize);
        Matrix::new(ty, dims[0] as usize, rows, data)
            .and_then(|m| m.to_f32())
            .map_err(|e| weight_error(name, e))
    }

    /// The experts `ids` of a stacked MXFP4 tensor, in that order.
    fn experts(&self, name: &str, ids: &[u32]) -> Result<DeviceBuf> {
        let (dims, ty, data) = self.tensor(name)?;
        if ty != GgmlType::MXFP4 {
            return Err(weight_error(name, format!("{ty:?} experts, need MXFP4")));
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
                .ok_or_else(|| weight_error(name, format!("no expert {}", ids[i])))?;
            buf.write_at(i * size, bytes)?;
            i += n;
        }
        Ok(buf)
    }

    fn streams(&self, il: usize, part: &str, norm: &str) -> Result<Streams> {
        let p = |s: &str| format!("blk.{il}.{s}");
        Ok(Streams {
            read: self.weight(&p(&format!("hc_{part}_read.weight")))?,
            mix: self.weight(&p(&format!("hc_{part}_mix.weight")))?,
            write: self.weight(&p(&format!("hc_{part}_write.weight")))?,
            norm: self.weight(&p(norm))?,
        })
    }
}

impl<'m> NemoChonkSycl<'m> {
    /// Loads the weights: the experts `resident[il]` of layer `il` go to the device (MXFP4
    /// only), the rest are read from the mapping by `pool`. `ctx` is the longest sequence,
    /// `chunk` the most tokens of one call.
    pub fn new(
        dev: SyclDevice,
        cfg: NemoChonkConfig,
        model: &'m GgufModel,
        resident: &[Vec<u32>],
        ctx: usize,
        chunk: usize,
        pool: ThreadPool,
    ) -> Result<Self> {
        let n_layers = cfg.layers.len();
        if resident.len() != n_layers || ctx == 0 || chunk == 0 {
            return Err(SyclError::Shape(format!(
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
        let zeros = |values: usize| -> Result<DeviceBuf> {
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
                                weight_error(&up_name, format!("no expert {e}"))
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
            score: z(ctx)?,
            ids: z(attended)?,
            attn_scratch: z(heads * attended)?,
            attn_out: z(t * heads * dim)?,
            logits: z(t * n_expert)?,
            latent: z(t * latent)?,
            experts_out: z(t * n_used * latent)?,
            experts_pairs: z(2 * t * n_used)?,
            experts_scratch: z(
                mxfp4_scratch_bytes(latent, expert_hidden, t * n_used, t).div_ceil(4)
            )?,
            routed_sum: z(t * latent)?,
            routed_out: z(t * n_embd)?,
            out: z(cfg.n_vocab as usize)?,
            last: z(n_embd)?,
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
            stats: MoeStats::default(),
            usage,
        })
    }

    pub fn ctx(&self) -> usize {
        self.ctx
    }

    pub fn chunk(&self) -> usize {
        self.chunk
    }

    /// An empty sequence.
    pub fn new_state(&self) -> Result<State> {
        let zeros = |values: usize| -> Result<DeviceBuf> {
            let b = self.dev.alloc(4 * values)?;
            self.dev.zero(&b)?;
            Ok(b)
        };
        let d = &self.dims;
        let (dim, index_dim) = (
            self.cfg.head_dim as usize,
            self.cfg.indexer_head_dim as usize,
        );
        let layers = self
            .layers
            .iter()
            .map(|l| {
                Ok(match l.mixer {
                    MixerWeights::Gdp(_) => LayerState::Gdp {
                        conv: zeros(d.channels() * (d.kernel - 1))?,
                        ssm: zeros(d.groups * d.state * d.state)?,
                    },
                    MixerWeights::Attention(_) => LayerState::Attention {
                        keys: zeros(self.ctx * dim)?,
                        values: zeros(self.ctx * dim)?,
                        index: zeros(self.ctx * index_dim)?,
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(State { layers, pos: 0 })
    }

    /// Forgets the sequence.
    pub fn reset(&self, st: &mut State) -> Result<()> {
        for layer in &st.layers {
            if let LayerState::Gdp { conv, ssm } = layer {
                self.dev.zero(conv)?;
                self.dev.zero(ssm)?;
            }
        }
        st.pos = 0;
        Ok(())
    }

    pub fn checkpoint(&self, st: &State) -> Result<Checkpoint> {
        let bytes = |b: &DeviceBuf| -> Result<Vec<u8>> {
            let mut v = vec![0; b.len()];
            b.read(&mut v)?;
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
            .collect::<Result<Vec<_>>>()?;
        Ok(Checkpoint { pos: st.pos, gdp })
    }

    /// Back to `cp`. The attention rows below `cp.pos` must be in `st` (from the same sequence,
    /// or from [`Self::import_rows`]).
    pub fn restore(&self, st: &mut State, cp: &Checkpoint) -> Result<()> {
        let mut gdp = cp.gdp.iter();
        for layer in &st.layers {
            if let LayerState::Gdp { conv, ssm } = layer {
                let fits = gdp
                    .next()
                    .filter(|(c, s)| c.len() == conv.len() && s.len() == ssm.len());
                let Some((c, s)) = fits else {
                    return Err(SyclError::Shape("checkpoint of another model".into()));
                };
                conv.write(c)?;
                ssm.write(s)?;
            }
        }
        if gdp.next().is_some() || cp.pos > self.ctx {
            return Err(SyclError::Shape("checkpoint of another model".into()));
        }
        st.pos = cp.pos;
        Ok(())
    }

    /// Bytes of one attention row of one layer in [`Self::export_rows`], per table.
    fn row_bytes(&self) -> [usize; 3] {
        let dim = 4 * self.cfg.head_dim as usize;
        [dim, dim, 4 * self.cfg.indexer_head_dim as usize]
    }

    /// The attention rows `from..to` of every layer.
    pub fn export_rows(&self, st: &State, from: usize, to: usize) -> Result<Vec<u8>> {
        if from > to || to > st.pos {
            return Err(SyclError::Shape(format!("rows {from}..{to} of {}", st.pos)));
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
                    buf.read_at(from * row, &mut out[at..])?;
                }
            }
        }
        Ok(out)
    }

    /// Writes rows from [`Self::export_rows`] at position `from`.
    pub fn import_rows(&self, st: &mut State, from: usize, data: &[u8]) -> Result<()> {
        let per_layer: usize = self.row_bytes().iter().sum();
        let attention = st
            .layers
            .iter()
            .filter(|l| matches!(l, LayerState::Attention { .. }))
            .count();
        let rows = data.len() / (per_layer * attention).max(1);
        if rows * per_layer * attention != data.len() || from + rows > self.ctx {
            return Err(SyclError::Shape("rows of another model".into()));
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
                    buf.write_at(from * row, &data[at..at + rows * row])?;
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
        st: &mut State,
        tokens: &[u32],
        logits: bool,
        mut trace: Option<Trace<'_>>,
        mut after_layer: Option<AfterLayer<'_>>,
    ) -> Result<Option<Vec<f32>>> {
        let t = tokens.len();
        if t == 0 || t > self.chunk || st.pos + t > self.ctx {
            return Err(SyclError::Shape(format!(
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
            .map_err(|e| weight_error(name, e))?;
        let mut e = vec![0.0; n];
        for (&token, row) in tokens.iter().zip(e.chunks_mut(n_embd)) {
            embd.row(token as usize, row)
                .map_err(|e| weight_error(name, e))?;
        }
        self.w.embd.write_async(&bytes_of(&e))?;
        // SAFETY (here and in the helpers below): every buffer was allocated in `new` for
        // `chunk` tokens of these sizes and belongs to the device's context.
        chk("stream_init", unsafe {
            rsycl_nc_stream_init(
                self.dev.ctx.0,
                ptr(&self.w.embd),
                ptr_mut(&self.w.streams),
                n as c_int,
                ns as c_int,
            )
        })?;

        for il in 0..self.layers.len() {
            let layer = &self.layers[il];
            self.read(&layer.attn.read, &layer.attn.norm, &self.w.x, t)?;
            // read before the mixer writes: the router and the experts see the layer's input
            if let Some(moe) = layer.ffn.as_ref().and_then(|f| f.moe.as_ref()) {
                self.read(&moe.read, &moe.pre_norm, &self.w.routed, t)?;
            }
            if let Some(f) = &mut trace {
                f("attn_norm", il, &read_floats(&self.w.x, n)?);
            }
            match (&layer.mixer, &st.layers[il]) {
                (MixerWeights::Gdp(g), LayerState::Gdp { conv, ssm }) => {
                    self.gdp(g, conv, ssm, t)?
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
                        f("kqv_out", il, &read_floats(&self.w.attn_out, t * width)?);
                    }
                }
                _ => return Err(SyclError::Shape("state of another model".into())),
            }
            self.write(&layer.attn, &self.w.mixed, t)?;
            let mut stats = MoeStats::default();
            let mut chosen = Vec::new();
            if let Some(f) = &layer.ffn {
                self.read(&f.io.read, &f.io.norm, &self.w.x, t)?;
                if let Some(moe) = &f.moe {
                    let sum = self.routed(moe, t, &mut stats, &mut chosen)?;
                    if let Some(f) = &mut trace {
                        f("ffn_moe_out", il, &sum);
                    }
                }
                self.mul(&f.up, &self.w.x, &self.w.hidden, t)?;
                chk("relu_sqr", unsafe {
                    rsycl_nc_relu_sqr(
                        self.dev.ctx.0,
                        ptr_mut(&self.w.hidden),
                        (t * f.up.rows) as c_int,
                        self.cfg.relu_clamp,
                    )
                })?;
                if f.moe.is_some() {
                    self.mul(&f.down, &self.w.hidden, &self.w.shared, t)?;
                    chk("add", unsafe {
                        rsycl_nc_add(
                            self.dev.ctx.0,
                            ptr(&self.w.shared),
                            ptr(&self.w.routed_out),
                            ptr_mut(&self.w.y),
                            n as c_int,
                        )
                    })?;
                } else {
                    self.mul(&f.down, &self.w.hidden, &self.w.y, t)?;
                }
                self.write(&f.io, &self.w.y, t)?;
            }
            self.stats.device_experts += stats.device_experts;
            self.stats.host_experts += stats.host_experts;
            self.stats.host_seconds += stats.host_seconds;
            for e in chosen {
                self.usage[il][e] += 1;
            }
            if let Some(f) = &mut trace {
                f("l_out", il, &read_floats(&self.w.streams, n * ns)?);
            }
            if let Some(after) = &mut after_layer {
                let mut s = read_floats(&self.w.streams, n * ns)?;
                after(il, &mut s);
                self.w.streams.write(&bytes_of(&s))?;
            }
        }
        st.pos += t;
        if !logits && trace.is_none() {
            return Ok(None);
        }
        self.read(&self.head_read, &self.output_norm, &self.w.x, t)?;
        if let Some(f) = &mut trace {
            f("result_norm", 0, &read_floats(&self.w.x, n)?);
        }
        if !logits {
            return Ok(None);
        }
        self.dev
            .copy(&self.w.x, 4 * (n - n_embd), &self.w.last, 0, 4 * n_embd)?;
        self.mul(&self.output, &self.w.last, &self.w.out, 1)?;
        read_floats(&self.w.out, self.cfg.n_vocab as usize).map(Some)
    }

    fn mul(&self, w: &Weight, x: &DeviceBuf, y: &DeviceBuf, t: usize) -> Result<()> {
        self.dev.matvec(w.ty, &w.buf, x, y, w.rows, w.cols, t, None)
    }

    /// One value per dimension out of the streams, then RMS norm.
    fn read(&self, weights: &Weight, norm: &Weight, x: &DeviceBuf, t: usize) -> Result<()> {
        let n = self.cfg.n_embd as usize;
        chk("stream_read", unsafe {
            rsycl_nc_stream_read(
                self.dev.ctx.0,
                ptr(&self.w.streams),
                ptr(&weights.buf),
                ptr_mut(&self.w.sum),
                (t * n) as c_int,
                self.cfg.streams as c_int,
            )
        })?;
        self.dev
            .rms_norm(&self.w.sum, Some((&norm.buf, 1)), x, t, n, self.cfg.rms_eps)
    }

    fn write(&self, io: &Streams, update: &DeviceBuf, t: usize) -> Result<()> {
        chk("stream_write", unsafe {
            rsycl_nc_stream_write(
                self.dev.ctx.0,
                ptr_mut(&self.w.streams),
                ptr(&io.mix.buf),
                ptr(&io.write.buf),
                ptr(update),
                (t * self.cfg.n_embd as usize) as c_int,
                self.cfg.streams as c_int,
            )
        })
    }

    fn layer_norm(&self, x: &DeviceBuf, n: &Norm, y: &DeviceBuf, rows: usize) -> Result<()> {
        chk("layer_norm", unsafe {
            rsycl_nc_layer_norm(
                self.dev.ctx.0,
                ptr(x),
                ptr(&n.w.buf),
                ptr(&n.b.buf),
                ptr_mut(y),
                n.w.cols as c_int,
                rows as c_int,
                self.cfg.norm_eps,
            )
        })
    }

    fn gdp(&self, g: &Gdp, conv_state: &DeviceBuf, ssm: &DeviceBuf, t: usize) -> Result<()> {
        let w = &self.w;
        self.mul(&g.q, &w.x, &w.q, t)?;
        self.mul(&g.k, &w.x, &w.k, t)?;
        self.mul(&g.v, &w.x, &w.v, t)?;
        self.mul(&g.alpha, &w.x, &w.alpha, t)?;
        self.mul(&g.beta, &w.x, &w.beta, t)?;
        self.mul(&g.gate, &w.x, &w.gate, t)?;
        let b = GdpBuffers {
            q: &w.q,
            k: &w.k,
            v: &w.v,
            alpha: &w.alpha,
            beta: &w.beta,
            gate: &w.gate,
            conv: &g.conv.buf,
            dt: &g.dt.buf,
            a: &g.a.buf,
            norm: &g.norm.buf,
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
        a: &Attention,
        [keys, values, index]: [&DeviceBuf; 3],
        pos: usize,
        t: usize,
    ) -> Result<()> {
        let w = &self.w;
        let (heads, dim) = (self.cfg.n_head as usize, self.cfg.head_dim as usize);
        let index_dim = self.cfg.indexer_head_dim as usize;
        let top_k = self.cfg.indexer_top_k as usize;
        let index_heads = self.cfg.indexer_heads as usize;
        self.mul(&a.q, &w.x, &w.aq, t)?;
        self.mul(&a.k, &w.x, &w.ak, t)?;
        self.mul(&a.v, &w.x, &w.av, t)?;
        self.mul(&a.index_k, &w.x, &w.index_raw, t)?;
        self.layer_norm(&w.index_raw, &a.index_norm, &w.index_key, t)?;
        self.dev.copy(&w.ak, 0, keys, 4 * pos * dim, 4 * t * dim)?;
        self.dev
            .copy(&w.av, 0, values, 4 * pos * dim, 4 * t * dim)?;
        self.dev.copy(
            &w.index_key,
            0,
            index,
            4 * pos * index_dim,
            4 * t * index_dim,
        )?;
        if pos + t > top_k {
            self.layer_norm(&w.x, &a.q_norm, &w.normed, t)?;
            self.mul(&a.q_b, &w.normed, &w.iq, t)?;
            self.mul(&a.proj, &w.x, &w.weights, t)?;
        }
        // every token sees the cells up to its own
        for i in 0..t {
            let cells = pos + i + 1;
            let chosen: Vec<u32> = if cells <= top_k {
                (0..cells as u32).collect()
            } else {
                let q = 4 * index_heads * index_dim;
                self.dev.copy(&w.iq, i * q, &w.iq_one, 0, q)?;
                let p = 4 * index_heads;
                self.dev.copy(&w.weights, i * p, &w.weights_one, 0, p)?;
                self.dev.indexer_scores(
                    &w.iq_one,
                    &w.weights_one,
                    index,
                    &w.score,
                    index_heads,
                    index_dim,
                    cells,
                )?;
                top_cells(&read_floats(&w.score, cells)?, top_k)
                    .iter()
                    .map(|&c| c as u32)
                    .collect()
            };
            let width = 4 * heads * dim;
            self.dev.copy(&w.aq, i * width, &w.q_one, 0, width)?;
            self.dev.mqa_attend(
                &w.q_one,
                keys,
                values,
                &chosen,
                &w.ids,
                &w.attn_scratch,
                &w.out_one,
                heads,
                dim,
            )?;
            self.dev
                .copy(&w.out_one, 0, &w.attn_out, i * width, width)?;
        }
        self.mul(&a.out, &w.attn_out, &w.mixed, t)
    }

    /// The routed half of a MoE layer for `t` tokens: leaves its contribution in `routed_out`,
    /// adds the experts the router chose to `chosen` and returns their weighted sums, in the
    /// latent space.
    fn routed(
        &self,
        moe: &Moe,
        t: usize,
        stats: &mut MoeStats,
        chosen: &mut Vec<usize>,
    ) -> Result<Vec<f32>> {
        let w = &self.w;
        let c = &self.cfg;
        let (latent, n_expert) = (c.latent_dim as usize, c.n_expert as usize);
        self.mul(&moe.gate, &w.routed, &w.logits, t)?;
        self.mul(&moe.latent_down, &w.routed, &w.latent, t)?;
        let logits = read_floats(&w.logits, t * n_expert)?;

        // router, as in the reference: per use (token, expert, weight)
        let mut uses: Vec<(usize, usize, f32)> = Vec::with_capacity(t * c.n_expert_used as usize);
        for (token, logits) in logits.chunks(n_expert).enumerate() {
            let probs: Vec<f32> = logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
            let base = if c.router_bias_on_logits {
                logits
            } else {
                &probs[..]
            };
            let score: Vec<f32> = base.iter().zip(&moe.bias).map(|(a, b)| a + b).collect();
            let mut top: Vec<usize> = (0..score.len()).collect();
            top.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
            top.truncate(c.n_expert_used as usize);
            let mut weights: Vec<f32> = top.iter().map(|&e| probs[e]).collect();
            if c.expert_norm {
                let sum = weights.iter().sum::<f32>().max(MIN_WEIGHT_SUM);
                weights.iter_mut().for_each(|w| *w /= sum);
            }
            if c.expert_scale != 0.0 {
                weights.iter_mut().for_each(|w| *w *= c.expert_scale);
            }
            uses.extend(top.iter().zip(weights).map(|(&e, w)| (token, e, w)));
        }
        chosen.extend(uses.iter().map(|u| u.1));

        // resident experts on the device (enqueued), the others on the host meanwhile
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
        // read before the device starts: the queue runs in order, so a later read would wait
        // for its experts and the two halves would not overlap
        let x = if host_pairs.is_empty() {
            Vec::new()
        } else {
            read_floats(&w.latent, t * latent)?
        };
        if let Some((up, down)) = moe.experts.as_ref().filter(|_| !device_pairs.is_empty()) {
            self.dev.mxfp4_experts(
                up,
                down,
                latent,
                moe.hidden,
                &device_pairs,
                t,
                &w.latent,
                &w.experts_out,
                &w.experts_pairs,
                &w.experts_scratch,
                c.relu_clamp,
            )?;
        }
        let mut host = vec![0.0; host_pairs.len() * latent];
        if !host_pairs.is_empty() {
            let l = Loader {
                dev: &self.dev,
                model: self.model,
            };
            let tensor = |name: &str| -> Result<ExpertTensor<'m>> {
                let (dims, ty, data) = l.tensor(name)?;
                Ok(ExpertTensor {
                    ty,
                    rows: dims[1] as usize,
                    cols: dims[0] as usize,
                    data,
                })
            };
            let start = std::time::Instant::now();
            self.experts.run(
                &tensor(&moe.up_name)?,
                &tensor(&moe.down_name)?,
                c.relu_clamp,
                &x,
                &host_pairs,
                &mut host,
            );
            stats.host_seconds += start.elapsed().as_secs_f64();
        }
        let device = if device_pairs.is_empty() {
            Vec::new()
        } else {
            read_floats(&w.experts_out, device_pairs.len() * latent)?
        };
        stats.device_experts += device_pairs.len() as u64;
        stats.host_experts += host_pairs.len() as u64;

        // summed in the router's order, as the reference
        let mut sum = vec![0.0; t * latent];
        let (mut d, mut h) = (device.chunks(latent), host.chunks(latent));
        for &(token, e, weight) in &uses {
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
        w.latent.write_async(&bytes_of(&sum))?;
        self.dev.rms_norm(
            &w.latent,
            Some((&moe.routed_norm.buf, 1)),
            &w.routed_sum,
            t,
            latent,
            c.rms_eps,
        )?;
        self.mul(&moe.latent_up, &w.routed_sum, &w.routed_out, t)?;
        Ok(sum)
    }
}
