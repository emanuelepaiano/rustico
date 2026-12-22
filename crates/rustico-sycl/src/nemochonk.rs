//! NemoChonk on the device, one token at a time: dense matrices, norms, GDP, sparse attention and
//! the resident experts of every MoE layer run there; the router's choice, the indexer's cell
//! selection and the other experts run on the host.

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
    conv_state: DeviceBuf,
    ssm: DeviceBuf,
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
    keys: DeviceBuf,
    values: DeviceBuf,
    index: DeviceBuf,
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
    /// Experts `0..resident` of the layer, on the device (none: no buffers).
    experts: Option<(DeviceBuf, DeviceBuf)>,
    resident: usize,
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
    experts_scratch: DeviceBuf,
    routed_sum: DeviceBuf,
    routed_out: DeviceBuf,
    out: DeviceBuf,
}

/// Where the time of the MoE layers went since the last [`NemoChonkSycl::reset`].
#[derive(Clone, Copy, Debug, Default)]
pub struct MoeStats {
    pub device_experts: u64,
    pub host_experts: u64,
    pub host_seconds: f64,
}

/// Sees an activation: name, layer, values.
pub type Trace<'a> = &'a mut dyn FnMut(&str, usize, &[f32]);
/// May replace the streams a layer leaves: layer, streams.
pub type AfterLayer<'a> = &'a mut dyn FnMut(usize, &mut [f32]);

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
    pos: usize,
    pub stats: MoeStats,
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

    /// The first `n` experts of a stacked MXFP4 tensor.
    fn experts(&self, name: &str, n: usize) -> Result<DeviceBuf> {
        let (dims, ty, data) = self.tensor(name)?;
        if ty != GgmlType::MXFP4 {
            return Err(weight_error(name, format!("{ty:?} experts, need MXFP4")));
        }
        self.upload(&data[..n * (data.len() / dims[2] as usize)])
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
    /// Loads the model: `resident[il]` experts of layer `il` go to the device (MXFP4 only), the
    /// rest are read from the mapping by `pool`. `ctx` is the longest sequence.
    pub fn new(
        dev: SyclDevice,
        cfg: NemoChonkConfig,
        model: &'m GgufModel,
        resident: &[usize],
        ctx: usize,
        pool: ThreadPool,
    ) -> Result<Self> {
        let n_layers = cfg.layers.len();
        if resident.len() != n_layers || ctx == 0 {
            return Err(SyclError::Shape(format!(
                "{} resident counts for {n_layers} layers, ctx {ctx}",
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
        let mut layers = Vec::with_capacity(n_layers);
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
                    conv_state: zeros(dims.channels() * (dims.kernel - 1))?,
                    ssm: zeros(dims.groups * dims.state * dims.state)?,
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
                    keys: zeros(ctx * dim)?,
                    values: zeros(ctx * dim)?,
                    index: zeros(ctx * index_dim)?,
                })),
            };
            let ffn = match layer.ffn {
                Ffn::None => None,
                kind => {
                    let io = l.streams(il, "ffn", "ffn_norm.weight")?;
                    let (up, down, moe) = if matches!(kind, Ffn::Moe { .. }) {
                        let n = resident[il].min(cfg.n_expert as usize);
                        let (up_name, down_name) =
                            (p("ffn_up_exps.weight"), p("ffn_down_exps.weight"));
                        let experts = if n > 0 {
                            Some((l.experts(&up_name, n)?, l.experts(&down_name, n)?))
                        } else {
                            None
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
                            resident: n,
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
        let work = Work {
            embd: z(n_embd)?,
            streams: z(n_embd * cfg.streams as usize)?,
            sum: z(n_embd)?,
            x: z(n_embd)?,
            routed: z(n_embd)?,
            mixed: z(n_embd)?,
            hidden: z(hidden)?,
            y: z(n_embd)?,
            shared: z(n_embd)?,
            q: z(dims.groups * dims.state)?,
            k: z(dims.groups * dims.steps * dims.state)?,
            v: z(dims.groups * dims.steps * dims.value)?,
            alpha: z(dims.groups)?,
            beta: z(dims.groups * dims.steps)?,
            gate: z(dims.groups * dims.value)?,
            gdp_scratch: z(gdp_scratch_len(&dims, 1))?,
            gdp_out: z(dims.groups * dims.value)?,
            aq: z(heads * dim)?,
            ak: z(dim)?,
            av: z(dim)?,
            index_raw: z(index_dim)?,
            index_key: z(index_dim)?,
            normed: z(n_embd)?,
            iq: z(index_heads * index_dim)?,
            weights: z(index_heads)?,
            score: z(ctx)?,
            ids: z(ctx.min(cfg.indexer_top_k as usize))?,
            attn_scratch: z(heads * ctx.min(cfg.indexer_top_k as usize))?,
            attn_out: z(heads * dim)?,
            logits: z(cfg.n_expert as usize)?,
            latent: z(latent)?,
            experts_out: z(n_used * latent)?,
            experts_scratch: z(mxfp4_scratch_bytes(latent, expert_hidden, n_used).div_ceil(4))?,
            routed_sum: z(latent)?,
            routed_out: z(n_embd)?,
            out: z(cfg.n_vocab as usize)?,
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
            pos: 0,
            stats: MoeStats::default(),
        })
    }

    /// Forgets the sequence.
    pub fn reset(&mut self) -> Result<()> {
        for layer in &self.layers {
            if let MixerWeights::Gdp(g) = &layer.mixer {
                self.dev.zero(&g.conv_state)?;
                self.dev.zero(&g.ssm)?;
            }
        }
        self.pos = 0;
        self.stats = MoeStats::default();
        Ok(())
    }

    /// Runs one token and returns its logits. `trace(name, layer, values)` sees the tensors the
    /// CPU reference traces (not the indexer's scores) and `after_layer` may replace the streams
    /// each layer leaves; both read the device back, so pass `None` outside tests.
    pub fn forward(
        &mut self,
        token: u32,
        mut trace: Option<Trace<'_>>,
        mut after_layer: Option<AfterLayer<'_>>,
    ) -> Result<Vec<f32>> {
        if self.pos >= self.ctx {
            return Err(SyclError::Shape(format!("context of {} is full", self.ctx)));
        }
        let n_embd = self.cfg.n_embd as usize;
        let ns = self.cfg.streams as usize;
        let name = "token_embd.weight";
        let l = Loader {
            dev: &self.dev,
            model: self.model,
        };
        let (dims, ty, data) = l.tensor(name)?;
        let embd = Matrix::new(ty, dims[0] as usize, dims[1] as usize, data)
            .map_err(|e| weight_error(name, e))?;
        let mut e = vec![0.0; n_embd];
        embd.row(token as usize, &mut e)
            .map_err(|e| weight_error(name, e))?;
        self.w.embd.write_async(&bytes_of(&e))?;
        // SAFETY (here and in the helpers below): every buffer was allocated for these sizes in
        // `new` and belongs to the device's context.
        chk("stream_init", unsafe {
            rsycl_nc_stream_init(
                self.dev.ctx.0,
                ptr(&self.w.embd),
                ptr_mut(&self.w.streams),
                n_embd as c_int,
                ns as c_int,
            )
        })?;

        for il in 0..self.layers.len() {
            let layer = &self.layers[il];
            self.read(&layer.attn.read, &layer.attn.norm, &self.w.x)?;
            // read before the mixer writes: the router and the experts see the layer's input
            if let Some(moe) = layer.ffn.as_ref().and_then(|f| f.moe.as_ref()) {
                self.read(&moe.read, &moe.pre_norm, &self.w.routed)?;
            }
            if let Some(t) = &mut trace {
                t("attn_norm", il, &read_floats(&self.w.x, n_embd)?);
            }
            match &layer.mixer {
                MixerWeights::Gdp(g) => self.gdp(g)?,
                MixerWeights::Attention(a) => {
                    self.attention(a)?;
                    if let Some(t) = &mut trace {
                        let n = self.cfg.n_head as usize * self.cfg.head_dim as usize;
                        t("kqv_out", il, &read_floats(&self.w.attn_out, n)?);
                    }
                }
            }
            self.write(&layer.attn, &self.w.mixed)?;
            let mut moe_stats = MoeStats::default();
            if let Some(f) = &layer.ffn {
                self.read(&f.io.read, &f.io.norm, &self.w.x)?;
                if let Some(moe) = &f.moe {
                    let sum = self.routed(moe, &mut moe_stats)?;
                    if let Some(t) = &mut trace {
                        t("ffn_moe_out", il, &sum);
                    }
                }
                self.mul(&f.up, &self.w.x, &self.w.hidden)?;
                chk("relu_sqr", unsafe {
                    rsycl_nc_relu_sqr(
                        self.dev.ctx.0,
                        ptr_mut(&self.w.hidden),
                        f.up.rows as c_int,
                        self.cfg.relu_clamp,
                    )
                })?;
                if f.moe.is_some() {
                    self.mul(&f.down, &self.w.hidden, &self.w.shared)?;
                    chk("add", unsafe {
                        rsycl_nc_add(
                            self.dev.ctx.0,
                            ptr(&self.w.shared),
                            ptr(&self.w.routed_out),
                            ptr_mut(&self.w.y),
                            n_embd as c_int,
                        )
                    })?;
                } else {
                    self.mul(&f.down, &self.w.hidden, &self.w.y)?;
                }
                self.write(&f.io, &self.w.y)?;
            }
            self.stats.device_experts += moe_stats.device_experts;
            self.stats.host_experts += moe_stats.host_experts;
            self.stats.host_seconds += moe_stats.host_seconds;
            if let Some(t) = &mut trace {
                t("l_out", il, &read_floats(&self.w.streams, n_embd * ns)?);
            }
            if let Some(after) = &mut after_layer {
                let mut s = read_floats(&self.w.streams, n_embd * ns)?;
                after(il, &mut s);
                self.w.streams.write(&bytes_of(&s))?;
            }
        }
        self.read(&self.head_read, &self.output_norm, &self.w.x)?;
        if let Some(t) = &mut trace {
            t("result_norm", 0, &read_floats(&self.w.x, n_embd)?);
        }
        self.mul(&self.output, &self.w.x, &self.w.out)?;
        self.pos += 1;
        read_floats(&self.w.out, self.cfg.n_vocab as usize)
    }

    fn mul(&self, w: &Weight, x: &DeviceBuf, y: &DeviceBuf) -> Result<()> {
        self.dev.matvec(w.ty, &w.buf, x, y, w.rows, w.cols, 1, None)
    }

    /// One value per dimension out of the streams, then RMS norm.
    fn read(&self, weights: &Weight, norm: &Weight, x: &DeviceBuf) -> Result<()> {
        let n = self.cfg.n_embd as usize;
        chk("stream_read", unsafe {
            rsycl_nc_stream_read(
                self.dev.ctx.0,
                ptr(&self.w.streams),
                ptr(&weights.buf),
                ptr_mut(&self.w.sum),
                n as c_int,
                self.cfg.streams as c_int,
            )
        })?;
        self.dev
            .rms_norm(&self.w.sum, Some((&norm.buf, 1)), x, 1, n, self.cfg.rms_eps)
    }

    fn write(&self, io: &Streams, update: &DeviceBuf) -> Result<()> {
        chk("stream_write", unsafe {
            rsycl_nc_stream_write(
                self.dev.ctx.0,
                ptr_mut(&self.w.streams),
                ptr(&io.mix.buf),
                ptr(&io.write.buf),
                ptr(update),
                self.cfg.n_embd as c_int,
                self.cfg.streams as c_int,
            )
        })
    }

    fn layer_norm(&self, x: &DeviceBuf, n: &Norm, y: &DeviceBuf) -> Result<()> {
        chk("layer_norm", unsafe {
            rsycl_nc_layer_norm(
                self.dev.ctx.0,
                ptr(x),
                ptr(&n.w.buf),
                ptr(&n.b.buf),
                ptr_mut(y),
                n.w.cols as c_int,
                self.cfg.norm_eps,
            )
        })
    }

    fn gdp(&self, g: &Gdp) -> Result<()> {
        let w = &self.w;
        self.mul(&g.q, &w.x, &w.q)?;
        self.mul(&g.k, &w.x, &w.k)?;
        self.mul(&g.v, &w.x, &w.v)?;
        self.mul(&g.alpha, &w.x, &w.alpha)?;
        self.mul(&g.beta, &w.x, &w.beta)?;
        self.mul(&g.gate, &w.x, &w.gate)?;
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
            conv_state: &g.conv_state,
            ssm: &g.ssm,
            scratch: &w.gdp_scratch,
            out: &w.gdp_out,
        };
        self.dev.gdp(&self.dims, &b, 1)?;
        self.mul(&g.out, &w.gdp_out, &w.mixed)
    }

    fn attention(&self, a: &Attention) -> Result<()> {
        let w = &self.w;
        let (heads, dim) = (self.cfg.n_head as usize, self.cfg.head_dim as usize);
        let index_dim = self.cfg.indexer_head_dim as usize;
        self.mul(&a.q, &w.x, &w.aq)?;
        self.mul(&a.k, &w.x, &w.ak)?;
        self.mul(&a.v, &w.x, &w.av)?;
        self.mul(&a.index_k, &w.x, &w.index_raw)?;
        self.layer_norm(&w.index_raw, &a.index_norm, &w.index_key)?;
        let at = 4 * self.pos * dim;
        self.dev.copy(&w.ak, 0, &a.keys, at, 4 * dim)?;
        self.dev.copy(&w.av, 0, &a.values, at, 4 * dim)?;
        self.dev.copy(
            &w.index_key,
            0,
            &a.index,
            4 * self.pos * index_dim,
            4 * index_dim,
        )?;

        let cells = self.pos + 1;
        let top_k = self.cfg.indexer_top_k as usize;
        let chosen: Vec<u32> = if cells <= top_k {
            (0..cells as u32).collect()
        } else {
            let index_heads = self.cfg.indexer_heads as usize;
            self.layer_norm(&w.x, &a.q_norm, &w.normed)?;
            self.mul(&a.q_b, &w.normed, &w.iq)?;
            self.mul(&a.proj, &w.x, &w.weights)?;
            self.dev.indexer_scores(
                &w.iq,
                &w.weights,
                &a.index,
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
        self.dev.mqa_attend(
            &w.aq,
            &a.keys,
            &a.values,
            &chosen,
            &w.ids,
            &w.attn_scratch,
            &w.attn_out,
            heads,
            dim,
        )?;
        self.mul(&a.out, &w.attn_out, &w.mixed)
    }

    /// The routed half of a MoE layer: leaves its contribution in `routed_out` and returns the
    /// weighted sum of the experts, in the latent space.
    fn routed(&self, moe: &Moe, stats: &mut MoeStats) -> Result<Vec<f32>> {
        let w = &self.w;
        let c = &self.cfg;
        let latent = c.latent_dim as usize;
        self.mul(&moe.gate, &w.routed, &w.logits)?;
        self.mul(&moe.latent_down, &w.routed, &w.latent)?;
        let logits = read_floats(&w.logits, c.n_expert as usize)?;

        // router, as in the reference
        let probs: Vec<f32> = logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
        let base = if c.router_bias_on_logits {
            &logits
        } else {
            &probs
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

        // resident experts on the device (enqueued), the others on the host meanwhile
        let (on_device, on_host): (Vec<usize>, Vec<usize>) =
            (0..top.len()).partition(|&i| top[i] < moe.resident);
        if let Some((up, down)) = moe.experts.as_ref().filter(|_| !on_device.is_empty()) {
            let ids: Vec<u32> = on_device.iter().map(|&i| top[i] as u32).collect();
            let hidden = up.bytes / moe.resident / (latent / 32 * 17);
            self.dev.mxfp4_experts(
                up,
                down,
                latent,
                hidden,
                &ids,
                &w.latent,
                &w.experts_out,
                &w.experts_scratch,
                c.relu_clamp,
            )?;
        }
        let mut host = vec![0.0; on_host.len() * latent];
        if !on_host.is_empty() {
            let x = read_floats(&w.latent, latent)?;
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
            let pairs: Vec<Pair> = on_host
                .iter()
                .enumerate()
                .map(|(slot, &i)| Pair {
                    expert: top[i] as u32,
                    token: 0,
                    slot: slot as u32,
                })
                .collect();
            let start = std::time::Instant::now();
            self.experts.run(
                &tensor(&moe.up_name)?,
                &tensor(&moe.down_name)?,
                c.relu_clamp,
                &x,
                &pairs,
                &mut host,
            );
            stats.host_seconds += start.elapsed().as_secs_f64();
        }
        let device = if on_device.is_empty() {
            Vec::new()
        } else {
            read_floats(&w.experts_out, on_device.len() * latent)?
        };
        stats.device_experts += on_device.len() as u64;
        stats.host_experts += on_host.len() as u64;

        // summed in the router's order, as the reference
        let mut sum = vec![0.0; latent];
        let (mut d, mut h) = (device.chunks(latent), host.chunks(latent));
        for (i, &weight) in weights.iter().enumerate() {
            let y = if top[i] < moe.resident {
                d.next()
            } else {
                h.next()
            };
            for (s, y) in sum.iter_mut().zip(y.unwrap_or_default()) {
                *s += weight * y;
            }
        }
        w.latent.write_async(&bytes_of(&sum))?;
        self.dev.rms_norm(
            &w.latent,
            Some((&moe.routed_norm.buf, 1)),
            &w.routed_sum,
            1,
            latent,
            c.rms_eps,
        )?;
        self.mul(&moe.latent_up, &w.routed_sum, &w.routed_out)?;
        Ok(sum)
    }
}
