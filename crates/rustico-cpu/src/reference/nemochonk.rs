//! f32 reference of NemoChonk (`nemochonk`), one token at a time.
//!
//! Follows `src/models/nemochonk.cpp` of llama.cpp and the ggml CPU ops it uses (MIT, commit
//! 71cc0a444). Slow on purpose: the optimized kernels are tested against it, and it is tested
//! against llama.cpp (`tests/golden_nemochonk.rs`).

use rustico_gguf::GgufModel;
use rustico_model::nemochonk::{Ffn, Mixer, NemoChonkConfig};

use super::deltanet::{conv_step, l2_norm, softplus};
use super::{Matrix, WeightError, rms_norm, sigmoid, silu};

/// Smallest router-weight sum llama.cpp divides by.
const MIN_WEIGHT_SUM: f32 = 6.103_515_6e-5;
/// Epsilon of the q/k normalization in GDP layers.
const QK_EPS: f32 = 1e-6;

/// Receives intermediate values: name (as llama.cpp's `cb`), layer, data.
pub type Trace<'t> = dyn FnMut(&str, usize, &[f32]) + 't;

/// Sizes of a GDP layer.
#[derive(Clone, Copy, Debug)]
pub struct GdpDims {
    pub groups: usize,
    /// Side of the recurrent state, also the width of a query and of a key.
    pub state: usize,
    /// Width of a value per group, at most `state`.
    pub value: usize,
    /// Delta-rule updates per token.
    pub steps: usize,
    pub kernel: usize,
    pub decay_min: Option<f32>,
    pub rms_eps: f32,
}

impl GdpDims {
    /// Channels of the convolution: q, then k and v of every step.
    pub fn channels(&self) -> usize {
        self.groups * (self.state + self.steps * (self.state + self.value))
    }
}

/// The projections of one token.
pub struct GdpInputs<'a> {
    /// q `[group][state]`, then k `[step][group][state]` and v `[step][group][value]`.
    pub qkv: &'a [f32],
    /// Decay per group, before softplus.
    pub alpha: &'a [f32],
    /// Step size `[step][group]`, before the sigmoid.
    pub beta: &'a [f32],
    /// Output gate `[group][value]`, before SiLU.
    pub gate: &'a [f32],
}

pub struct GdpWeights<'a> {
    pub conv: &'a [f32],
    pub dt: &'a [f32],
    pub a: &'a [f32],
    pub norm: &'a [f32],
}

/// One token of a GDP layer up to the output projection: `[group][value]`. Updates the
/// convolution history and the recurrent state (`groups × state × state`).
pub fn gdp_token(
    d: &GdpDims,
    inp: &GdpInputs,
    w: &GdpWeights,
    conv_state: &mut [f32],
    ssm: &mut [f32],
) -> Vec<f32> {
    let (groups, n, v) = (d.groups, d.state, d.value);
    let beta: Vec<f32> = inp.beta.iter().copied().map(sigmoid).collect();
    let decay: Vec<f32> = (0..groups)
        .map(|h| {
            let mut g = softplus(inp.alpha[h] + w.dt[h]) * w.a[h];
            if let Some(min) = d.decay_min.filter(|&m| m < 0.0) {
                g = g.clamp(min, 0.0);
            }
            g.exp()
        })
        .collect();

    let mut mixed = vec![0.0; inp.qkv.len()];
    conv_step(inp.qkv, w.conv, d.kernel, conv_state, &mut mixed);
    for m in &mut mixed {
        *m = silu(*m);
    }

    // q: [group][state]; k and v: [step][group][width]
    let (q_all, rest) = mixed.split_at(groups * n);
    let (k_all, v_all) = rest.split_at(groups * n * d.steps);
    let scale = 1.0 / (n as f32).sqrt();
    let mut out = vec![0.0; groups * v];
    let mut delta = vec![0.0; n];
    for h in 0..groups {
        let mut q = q_all[h * n..(h + 1) * n].to_vec();
        l2_norm(&mut q, QK_EPS);
        // `s[j * n + i]` is row `i`, column `j` of the recurrent state.
        let s = &mut ssm[h * n * n..(h + 1) * n * n];
        // the token decays the state once, then applies `steps` delta-rule updates
        for x in s.iter_mut() {
            *x *= decay[h];
        }
        for step in 0..d.steps {
            let at = step * groups + h;
            let mut k = k_all[at * n..(at + 1) * n].to_vec();
            l2_norm(&mut k, QK_EPS);
            // narrower than the state: the rest of the value is zero
            let value = &v_all[at * v..(at + 1) * v];
            for (j, dj) in delta.iter_mut().enumerate() {
                let row = &s[j * n..(j + 1) * n];
                let dot: f32 = row.iter().zip(&k).map(|(a, b)| a * b).sum();
                *dj = (value.get(j).copied().unwrap_or(0.0) - dot) * beta[at];
            }
            for (row, &dj) in s.chunks_mut(n).zip(&delta) {
                for (x, &kk) in row.iter_mut().zip(&k) {
                    *x += kk * dj;
                }
            }
        }
        for (j, o) in out[h * v..(h + 1) * v].iter_mut().enumerate() {
            let dot: f32 = s[j * n..(j + 1) * n]
                .iter()
                .zip(&q)
                .map(|(a, b)| a * b)
                .sum();
            *o = dot * scale;
        }
    }

    for (o, &g) in out.iter_mut().zip(inp.gate) {
        *o *= silu(g);
    }
    let mut y = vec![0.0; out.len()];
    for ((o, y), w) in out.chunks(v).zip(y.chunks_mut(v)).zip(w.norm.chunks(v)) {
        rms_norm(o, Some(w), d.rms_eps, y);
    }
    y
}

/// Score of every cell of the index: `q` is `[head][dim]`, `weights` one per head, `index`
/// `[cell][dim]`.
pub fn indexer_scores(q: &[f32], weights: &[f32], index: &[f32], dim: usize) -> Vec<f32> {
    let scale = 1.0 / ((dim * weights.len()) as f32).sqrt();
    index
        .chunks(dim)
        .map(|k| {
            q.chunks(dim)
                .zip(weights)
                .map(|(q, w)| {
                    let dot: f32 = q.iter().zip(k).map(|(a, b)| a * b).sum();
                    dot.max(0.0) * (w * scale)
                })
                .sum()
        })
        .collect()
}

/// The `top_k` best scored cells, in cell order. Ties (keys no head likes score zero) go to the
/// older cell; llama.cpp leaves them open.
pub fn top_cells(scores: &[f32], top_k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    if top_k == 0 {
        order.clear();
    } else if top_k < order.len() {
        order.select_nth_unstable_by(top_k - 1, |&a, &b| {
            scores[b].total_cmp(&scores[a]).then(a.cmp(&b))
        });
        order.truncate(top_k);
        order.sort_unstable();
    }
    order
}

/// Attention of every query head over the `cells` of the single key/value head: `[head][dim]`.
/// `keys` and `values` are `[cell][dim]`.
pub fn mqa_attend(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    cells: &[usize],
    dim: usize,
) -> Vec<f32> {
    let scale = 1.0 / (dim as f32).sqrt();
    let mut out = vec![0.0; q.len()];
    for (q, o) in q.chunks(dim).zip(out.chunks_mut(dim)) {
        let logits: Vec<f32> = cells
            .iter()
            .map(|&c| {
                let k = &keys[c * dim..(c + 1) * dim];
                q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale
            })
            .collect();
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
        let sum: f32 = exp.iter().sum();
        for (&c, e) in cells.iter().zip(&exp) {
            for (o, v) in o.iter_mut().zip(&values[c * dim..(c + 1) * dim]) {
                *o += e / sum * v;
            }
        }
    }
    out
}

#[derive(Default)]
struct LayerState {
    /// GDP: the last `conv_kernel - 1` inputs of every channel.
    conv: Vec<f32>,
    /// GDP: one `state × state` matrix per group.
    ssm: Vec<f32>,
    /// Attention: keys, values and indexer keys of every past token.
    keys: Vec<f32>,
    values: Vec<f32>,
    index: Vec<f32>,
}

pub struct NemoChonk<'m> {
    pub cfg: NemoChonkConfig,
    model: &'m GgufModel,
    state: Vec<LayerState>,
}

impl<'m> NemoChonk<'m> {
    pub fn new(cfg: NemoChonkConfig, model: &'m GgufModel) -> Self {
        let state = cfg.layers.iter().map(|_| LayerState::default()).collect();
        Self { cfg, model, state }
    }

    fn tensor(
        &self,
        name: &str,
    ) -> Result<(&'m [u64], rustico_gguf::GgmlType, &'m [u8]), WeightError> {
        let model: &'m GgufModel = self.model;
        model
            .tensor(name)
            .zip(model.tensor_data(name))
            .map(|(t, data)| (t.dims.as_slice(), t.ty, data))
            .ok_or_else(|| WeightError::Missing(name.into()))
    }

    fn matrix(&self, name: &str) -> Result<Matrix<'m>, WeightError> {
        let (dims, ty, data) = self.tensor(name)?;
        let rows = dims.get(1).map_or(1, |&r| r as usize);
        Matrix::new(ty, dims[0] as usize, rows, data)
    }

    fn vector(&self, name: &str) -> Result<Vec<f32>, WeightError> {
        self.matrix(name)?.to_f32()
    }

    fn mul(&self, name: &str, x: &[f32]) -> Result<Vec<f32>, WeightError> {
        let w = self.matrix(name)?;
        let mut y = vec![0.0; w.rows];
        w.matvec(x, &mut y)?;
        Ok(y)
    }

    /// Matrix `e` of a stacked `[cols, rows, n_expert]` tensor.
    fn expert(&self, name: &str, e: usize, x: &[f32]) -> Result<Vec<f32>, WeightError> {
        let (dims, ty, data) = self.tensor(name)?;
        let size = data.len() / dims[2] as usize;
        let rows = dims[1] as usize;
        let w = Matrix::new(ty, dims[0] as usize, rows, &data[e * size..(e + 1) * size])?;
        let mut y = vec![0.0; rows];
        w.matvec(x, &mut y)?;
        Ok(y)
    }

    fn rms(&self, x: &[f32], weight: &str) -> Result<Vec<f32>, WeightError> {
        let mut y = vec![0.0; x.len()];
        rms_norm(x, Some(&self.vector(weight)?), self.cfg.rms_eps, &mut y);
        Ok(y)
    }

    /// `ggml_norm` with a weight and a bias (the indexer's LayerNorms).
    fn layer_norm(&self, x: &[f32], name: &str) -> Result<Vec<f32>, WeightError> {
        let w = self.vector(&format!("{name}.weight"))?;
        let b = self.vector(&format!("{name}.bias"))?;
        let n = x.len() as f64;
        let mean = (x.iter().map(|&v| v as f64).sum::<f64>() / n) as f32;
        let squares = x.iter().map(|&v| ((v - mean) * (v - mean)) as f64);
        let scale = 1.0 / ((squares.sum::<f64>() / n) as f32 + self.cfg.norm_eps).sqrt();
        Ok(x.iter()
            .zip(w.iter().zip(&b))
            .map(|(&v, (&w, &b))| (v - mean) * scale * w + b)
            .collect())
    }

    /// One value per dimension out of the streams, weighted by `weights`, then normalized.
    fn read(&self, streams: &[f32], weights: &str, norm: &str) -> Result<Vec<f32>, WeightError> {
        let w = self.vector(weights)?;
        let sum: Vec<f32> = streams
            .chunks(w.len())
            .map(|s| s.iter().zip(&w).map(|(a, b)| a * b).sum())
            .collect();
        self.rms(&sum, norm)
    }

    /// `streams = mix · streams + write ⊗ update`.
    fn write(
        &self,
        streams: &mut [f32],
        il: usize,
        part: &str,
        update: &[f32],
    ) -> Result<(), WeightError> {
        let mix = self.vector(&format!("blk.{il}.hc_{part}_mix.weight"))?;
        let write = self.vector(&format!("blk.{il}.hc_{part}_write.weight"))?;
        let n = write.len();
        for (s, &u) in streams.chunks_mut(n).zip(update) {
            let old = s.to_vec();
            for ((v, row), w) in s.iter_mut().zip(mix.chunks(n)).zip(&write) {
                let mixed: f32 = row.iter().zip(&old).map(|(a, b)| a * b).sum();
                *v = mixed + w * u;
            }
        }
        Ok(())
    }

    /// Squared ReLU, soft-clamped at `relu_clamp`.
    fn relu_sqr(&self, x: &mut [f32]) {
        let limit = self.cfg.relu_clamp;
        for v in x {
            let clamped = if limit > 0.0 {
                limit * (*v / limit).tanh()
            } else {
                *v
            };
            *v = clamped.max(0.0).powi(2);
        }
    }

    fn gdp(&mut self, il: usize, x: &[f32]) -> Result<Vec<f32>, WeightError> {
        let p = |s: &str| format!("blk.{il}.{s}");
        let c = &self.cfg;
        let d = GdpDims {
            groups: c.ssm_groups as usize,
            state: c.ssm_state as usize,
            value: (c.ssm_inner / c.ssm_groups) as usize,
            steps: c.householder as usize,
            kernel: c.conv_kernel as usize,
            decay_min: c.ssm_decay_min,
            rms_eps: c.rms_eps,
        };
        let mut qkv = self.mul(&p("attn_q.weight"), x)?;
        qkv.extend(self.mul(&p("attn_k.weight"), x)?);
        qkv.extend(self.mul(&p("attn_v.weight"), x)?);
        let inputs = GdpInputs {
            qkv: &qkv,
            alpha: &self.mul(&p("ssm_alpha.weight"), x)?,
            beta: &self.mul(&p("ssm_beta.weight"), x)?,
            gate: &self.mul(&p("attn_gate.weight"), x)?,
        };
        let weights = GdpWeights {
            conv: &self.vector(&p("ssm_conv1d.weight"))?,
            dt: &self.vector(&p("ssm_dt.bias"))?,
            a: &self.vector(&p("ssm_a.weight"))?,
            norm: &self.vector(&p("ssm_norm.weight"))?,
        };
        let st = &mut self.state[il];
        st.conv.resize(d.channels() * (d.kernel - 1), 0.0);
        st.ssm.resize(d.groups * d.state * d.state, 0.0);
        let y = gdp_token(&d, &inputs, &weights, &mut st.conv, &mut st.ssm);
        self.mul(&p("attn_output.weight"), &y)
    }

    /// Cells the query attends to, in cell order.
    fn select_cells(
        &self,
        il: usize,
        x: &[f32],
        trace: &mut Trace,
    ) -> Result<Vec<usize>, WeightError> {
        let p = |s: &str| format!("blk.{il}.indexer.{s}");
        let (dim, top_k) = (
            self.cfg.indexer_head_dim as usize,
            self.cfg.indexer_top_k as usize,
        );
        let index = &self.state[il].index;
        let cells = index.len() / dim;
        if cells <= top_k {
            return Ok((0..cells).collect());
        }
        let q = self.mul(&p("attn_q_b.weight"), &self.layer_norm(x, &p("q_norm"))?)?;
        let weights = self.mul(&p("proj.weight"), x)?;
        let scores = indexer_scores(&q, &weights, index, dim);
        trace("indexer_score", il, &scores);
        Ok(top_cells(&scores, top_k))
    }

    fn attention(
        &mut self,
        il: usize,
        x: &[f32],
        trace: &mut Trace,
    ) -> Result<Vec<f32>, WeightError> {
        let p = |s: &str| format!("blk.{il}.{s}");
        let dim = self.cfg.head_dim as usize;
        let q = self.mul(&p("attn_q.weight"), x)?;
        let k = self.mul(&p("attn_k.weight"), x)?;
        let v = self.mul(&p("attn_v.weight"), x)?;
        let index_key = self.mul(&p("indexer.attn_k.weight"), x)?;
        let index_key = self.layer_norm(&index_key, &p("indexer.k_norm"))?;
        let st = &mut self.state[il];
        st.keys.extend(k);
        st.values.extend(v);
        st.index.extend(index_key);

        let cells = self.select_cells(il, x, trace)?;
        let st = &self.state[il];
        let out = mqa_attend(&q, &st.keys, &st.values, &cells, dim);
        trace("kqv_out", il, &out);
        self.mul(&p("attn_output.weight"), &out)
    }

    /// Latent-space MoE: `routed` picks the experts and feeds them, `x` feeds the shared one.
    fn moe(
        &self,
        il: usize,
        x: &[f32],
        routed: &[f32],
        trace: &mut Trace,
    ) -> Result<Vec<f32>, WeightError> {
        let p = |s: &str| format!("blk.{il}.{s}");
        let c = &self.cfg;
        let logits = self.mul(&p("ffn_gate_inp.weight"), routed)?;
        let probs: Vec<f32> = logits.iter().copied().map(sigmoid).collect();
        let bias = self.vector(&p("exp_probs_b.bias"))?;
        let base = if c.router_bias_on_logits {
            &logits
        } else {
            &probs
        };
        let score: Vec<f32> = base.iter().zip(&bias).map(|(a, b)| a + b).collect();
        let mut top: Vec<usize> = (0..score.len()).collect();
        top.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
        top.truncate(c.n_expert_used as usize);

        // the bias only selects: the weights are the unbiased probabilities
        let mut weights: Vec<f32> = top.iter().map(|&e| probs[e]).collect();
        if c.expert_norm {
            let sum = weights.iter().sum::<f32>().max(MIN_WEIGHT_SUM);
            for w in &mut weights {
                *w /= sum;
            }
        }
        if c.expert_scale != 0.0 {
            for w in &mut weights {
                *w *= c.expert_scale;
            }
        }

        let latent = self.mul(&p("ffn_latent_down.weight"), routed)?;
        let mut sum = vec![0.0; latent.len()];
        for (&e, &w) in top.iter().zip(&weights) {
            let mut h = self.expert(&p("ffn_up_exps.weight"), e, &latent)?;
            self.relu_sqr(&mut h);
            let y = self.expert(&p("ffn_down_exps.weight"), e, &h)?;
            for (s, y) in sum.iter_mut().zip(y) {
                *s += w * y;
            }
        }
        trace("ffn_moe_out", il, &sum);
        let sum = self.rms(&sum, &p("ffn_routed_norm.weight"))?;
        let routed_out = self.mul(&p("ffn_latent_up.weight"), &sum)?;
        let mut h = self.mul(&p("ffn_up_shexp.weight"), x)?;
        self.relu_sqr(&mut h);
        let shared = self.mul(&p("ffn_down_shexp.weight"), &h)?;
        Ok(shared.iter().zip(routed_out).map(|(a, b)| a + b).collect())
    }

    /// Runs one token and returns its logits.
    pub fn forward(&mut self, token: u32, trace: &mut Trace) -> Result<Vec<f32>, WeightError> {
        self.forward_with(token, trace, &mut |_, _| {})
    }

    /// Like [`Self::forward`], with `after_layer` allowed to replace the streams each layer
    /// leaves behind, so that a layer can be checked alone on another engine's input.
    pub fn forward_with(
        &mut self,
        token: u32,
        trace: &mut Trace,
        after_layer: &mut dyn FnMut(usize, &mut [f32]),
    ) -> Result<Vec<f32>, WeightError> {
        let embd = self.matrix("token_embd.weight")?;
        let mut e = vec![0.0; embd.cols];
        embd.row(token as usize, &mut e)?;
        let n = self.cfg.streams as usize;
        let mut streams: Vec<f32> = e.iter().flat_map(|&v| std::iter::repeat_n(v, n)).collect();

        for il in 0..self.cfg.layers.len() {
            let layer = self.cfg.layers[il];
            let p = |s: &str| format!("blk.{il}.{s}");
            let x = self.read(&streams, &p("hc_attn_read.weight"), &p("attn_norm.weight"))?;
            // read before the mixer writes: the router and the experts see the layer's input
            let routed = match layer.ffn {
                Ffn::Moe { .. } => Some(self.read(
                    &streams,
                    &p("hc_moe_read.weight"),
                    &p("ffn_pre_exp_norm.weight"),
                )?),
                _ => None,
            };
            trace("attn_norm", il, &x);
            let mixed = match layer.mixer {
                Mixer::Gdp => self.gdp(il, &x)?,
                Mixer::Attention => self.attention(il, &x, trace)?,
            };
            self.write(&mut streams, il, "attn", &mixed)?;
            if layer.ffn != Ffn::None {
                let x = self.read(&streams, &p("hc_ffn_read.weight"), &p("ffn_norm.weight"))?;
                let y = match &routed {
                    Some(r) => self.moe(il, &x, r, trace)?,
                    None => {
                        let mut h = self.mul(&p("ffn_up.weight"), &x)?;
                        self.relu_sqr(&mut h);
                        self.mul(&p("ffn_down.weight"), &h)?
                    }
                };
                self.write(&mut streams, il, "ffn", &y)?;
            }
            trace("l_out", il, &streams);
            after_layer(il, &mut streams);
        }
        let x = self.read(&streams, "hc_head_read.weight", "output_norm.weight")?;
        trace("result_norm", 0, &x);
        self.mul("output.weight", &x)
    }
}
