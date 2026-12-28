//! `rustico quantize`: BF16 safetensors checkpoint → GGUF, quantized for a chosen backend.
//!
//! The GGUF of an existing model (the *template*) says which tensors the file has, their names,
//! shapes and order, and carries the metadata (tokenizer, hyper-parameters). Each tensor is
//! rebuilt from the checkpoint by a recipe (renames, concatenations of fused projections, the
//! per-expert split of `gate_up_proj`), then quantized with the type chosen by the preset and the
//! `--type` rules. `--verify` compares every recipe with the template's own values, which is how
//! the recipes were checked: tensors stored exactly (BF16, F32) must match bit for bit, the
//! quantized ones to within the template's quantization error.

use crate::safetensors::StDir;
use anyhow::{Context, Result, bail};
use rustico_gguf::{GgmlType, GgufFile, TensorInfo, Value, ValueType, writer::StreamWriter};
use rustico_quant::{dequantize, encode};
use std::path::{Path, PathBuf};

#[derive(clap::Args)]
pub struct Args {
    /// Folder of the BF16 checkpoint (config.json, model-*.safetensors).
    #[arg(long)]
    src: PathBuf,
    /// First GGUF file of an existing quantization of the same model: names, shapes, metadata.
    /// Optional when only `--mmproj-out` is requested.
    #[arg(long)]
    template: Option<PathBuf>,
    /// Output .gguf (the first split; the second one of the template is used as is).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Also (or only) export the Qwen4 vision tower & merger as a standalone `mmproj-BF16.gguf`.
    #[arg(long)]
    mmproj_out: Option<PathBuf>,
    /// Which types to use: `b60` (Q4_K experts, Q5_K trunk, Q6_K output: the types the Intel Arc
    /// Pro B60 reads fastest), `keep` (the template's types where the quantizer supports them).
    #[arg(long, default_value = "b60")]
    preset: String,
    /// Overrides, first match wins: `NAME_PART=TYPE`, e.g. `ffn_down_exps=q5_k` or `blk.0.=q6_k`.
    #[arg(long = "type")]
    rules: Vec<String>,
    /// Do not write anything: compare each recipe with the template's values and report.
    #[arg(long)]
    verify: bool,
    /// Only the tensors whose name contains this text (with --verify, for a quick look).
    #[arg(long)]
    only: Option<String>,
    /// Where the MTP head (`blk.40`) comes from: `template` (copied unchanged: its weights differ
    /// from the checkpoint's, so the recipes cannot be checked) or `checkpoint` (unverified).
    #[arg(long, default_value = "template")]
    mtp: String,
    /// Where the routed experts come from: `bf16` (the checkpoint's fused `gate_up_proj` /
    /// `down_proj`, quantized by the preset) or `autoround` (a W4A16 checkpoint: per-expert GPTQ
    /// `qweight`/`qzeros`/`scales`, int4 group 128 symmetric, written as Q4_0 with each group's
    /// scale repeated on its four 32-value blocks: the same values, no re-quantization).
    #[arg(long, default_value = "bf16")]
    experts: String,
    /// Worker threads (default: all).
    #[arg(long)]
    threads: Option<usize>,
}

// ---- recipes ----------------------------------------------------------------------------------

/// A tensor as an array of f32 values and its HF shape.
struct Arr {
    data: Vec<f32>,
    shape: Vec<usize>,
}

/// How a GGUF tensor is built from the checkpoint.
#[derive(Debug, Clone)]
enum Op {
    /// One tensor, unchanged.
    Whole(String),
    /// Rows `[a, b)` of the outermost dimension of a 2-D tensor.
    Rows(String, usize, usize),
    /// Several tensors one after the other along the outermost dimension.
    CatRows(Vec<Op>),
    /// Several 2-D tensors side by side (along the innermost dimension).
    CatCols(Vec<Op>),
    /// `[experts, 2·m, k]` → the `which`-th half of the `2·m` rows of every expert (0 gate, 1 up).
    ExpertHalf(String, usize),
    /// The `n_expert` GPTQ int4 matrices `{prefix}{e}.{proj}.{qweight,qzeros,scales}` stacked
    /// (written as Q4_0 blocks; as f32 only for `--verify`).
    Gptq {
        prefix: String,
        proj: &'static str,
        n_expert: usize,
    },
    /// `-exp(x)`, the form in which the GGUF stores the state decay `A_log`.
    NegExp(String),
    /// `x + 1`: the GGUF stores RMS-norm weights as `1 + w`.
    AddOne(Box<Op>),
    /// Reorders the 32 value heads of `unit` rows each, starting at row `start`: the checkpoint
    /// groups them by key head (`i·2 + j`), the GGUF as `j·16 + i` (llama.cpp's `_reorder_v_heads`).
    HeadRows {
        inner: Box<Op>,
        start: usize,
        unit: usize,
    },
    /// The same reordering applied to the columns (`out_proj`: heads along the input side).
    HeadCols { inner: Box<Op>, unit: usize },
}

/// Index in the checkpoint's head order of head `new` of the GGUF order (16 key heads × 2).
fn old_head(new: usize) -> usize {
    (new % 16) * 2 + new / 16
}

impl Op {
    fn eval(&self, st: &StDir) -> Result<Arr> {
        Ok(match self {
            Op::Whole(n) => {
                let t = st
                    .get(n)
                    .with_context(|| format!("{n} is not in the checkpoint"))?;
                Arr {
                    data: st.f32(n)?,
                    shape: t.shape.iter().map(|&d| d as usize).collect(),
                }
            }
            Op::Rows(n, a, b) => {
                let w = Op::Whole(n.clone()).eval(st)?;
                let cols: usize = w.shape[1..].iter().product();
                Arr {
                    data: w.data[a * cols..b * cols].to_vec(),
                    shape: [vec![b - a], w.shape[1..].to_vec()].concat(),
                }
            }
            Op::CatRows(ops) => {
                let mut data = Vec::new();
                let mut rows = 0;
                let mut rest = Vec::new();
                for o in ops {
                    let a = o.eval(st)?;
                    rows += a.shape[0];
                    rest = a.shape[1..].to_vec();
                    data.extend(a.data);
                }
                Arr {
                    data,
                    shape: [vec![rows], rest].concat(),
                }
            }
            Op::CatCols(ops) => {
                let parts: Vec<Arr> = ops.iter().map(|o| o.eval(st)).collect::<Result<_>>()?;
                let rows = parts[0].shape[0];
                let widths: Vec<usize> = parts.iter().map(|p| p.shape[1]).collect();
                if parts
                    .iter()
                    .any(|p| p.shape.len() != 2 || p.shape[0] != rows)
                {
                    bail!("CatCols: parts are not 2-D with the same number of rows");
                }
                let mut data = Vec::with_capacity(rows * widths.iter().sum::<usize>());
                for r in 0..rows {
                    for (p, &w) in parts.iter().zip(&widths) {
                        data.extend_from_slice(&p.data[r * w..(r + 1) * w]);
                    }
                }
                Arr {
                    data,
                    shape: vec![rows, widths.iter().sum()],
                }
            }
            Op::ExpertHalf(n, which) => {
                let w = Op::Whole(n.clone()).eval(st)?;
                let (e, m2, k) = (w.shape[0], w.shape[1], w.shape[2]);
                let m = m2 / 2;
                let mut data = Vec::with_capacity(e * m * k);
                for x in 0..e {
                    let base = (x * m2 + which * m) * k;
                    data.extend_from_slice(&w.data[base..base + m * k]);
                }
                Arr {
                    data,
                    shape: vec![e, m, k],
                }
            }
            Op::AddOne(inner) => {
                let mut a = inner.eval(st)?;
                for v in &mut a.data {
                    *v += 1.0;
                }
                a
            }
            Op::HeadRows { inner, start, unit } => {
                let a = inner.eval(st)?;
                let cols: usize = a.shape[1..].iter().product();
                let mut data = a.data.clone();
                for new in 0..32 {
                    let (dst, src) = (
                        (start + new * unit) * cols,
                        (start + old_head(new) * unit) * cols,
                    );
                    data[dst..dst + unit * cols].copy_from_slice(&a.data[src..src + unit * cols]);
                }
                Arr {
                    data,
                    shape: a.shape,
                }
            }
            Op::HeadCols { inner, unit } => {
                let a = inner.eval(st)?;
                let (rows, cols) = (a.shape[0], a.shape[1]);
                let mut data = a.data.clone();
                for r in 0..rows {
                    for new in 0..32 {
                        let (dst, src) = (r * cols + new * unit, r * cols + old_head(new) * unit);
                        data[dst..dst + unit].copy_from_slice(&a.data[src..src + unit]);
                    }
                }
                Arr {
                    data,
                    shape: a.shape,
                }
            }
            Op::Gptq { .. } => bail!("GPTQ experts are written as Q4_0 blocks, not as f32"),
            Op::NegExp(n) => {
                let mut w = Op::Whole(n.clone()).eval(st)?;
                for v in &mut w.data {
                    *v = -(*v as f64).exp() as f32;
                }
                w
            }
        })
    }
}

fn whole(s: String) -> Op {
    Op::Whole(s)
}

fn head_rows(inner: Op, start: usize, unit: usize) -> Op {
    Op::HeadRows {
        inner: Box::new(inner),
        start,
        unit,
    }
}

/// The recipe of a GGUF tensor, or `None` for the ones that are copied from the template.
fn recipe(name: &str, mtp: bool, gptq: bool) -> Option<Op> {
    if !mtp && name.starts_with("blk.40.") {
        return None;
    }
    let op = recipe_plain(name, gptq)?;
    // The GGUF stores RMS-norm weights as 1 + w: the `_norm` tensors, and the MTP block's `enorm` /
    // `hnorm` (their names have no underscore; checked against the template with --verify).
    let plus_one = (name.contains("_norm") && !name.contains("ssm_norm"))
        || name.ends_with(".enorm.weight")
        || name.ends_with(".hnorm.weight");
    Some(if plus_one {
        Op::AddOne(Box::new(op))
    } else {
        op
    })
}

fn recipe_plain(name: &str, gptq: bool) -> Option<Op> {
    const LM: &str = "model.language_model.";
    match name {
        "token_embd.weight" => return Some(whole(format!("{LM}embed_tokens.weight"))),
        "output.weight" => return Some(whole("lm_head.weight".into())),
        "output_hc_down.weight" => {
            return Some(whole(format!(
                "{LM}hyper_connection_mixer.input_mix_weight_down.weight"
            )));
        }
        "output_hc_up.weight" => {
            return Some(whole(format!(
                "{LM}hyper_connection_mixer.input_mix_weight_up.weight"
            )));
        }
        "output_hc_norm.weight" => {
            return Some(whole(format!("{LM}hyper_connection_mixer.hc_norm.weight")));
        }
        _ => {}
    }
    let rest = name.strip_prefix("blk.")?;
    let (n, tail) = rest.split_once('.')?;
    let n: usize = n.parse().ok()?;
    let mtp = n == 40;
    let p = if mtp {
        "mtp.layers.0.".to_string()
    } else {
        format!("{LM}layers.{n}.")
    };
    let w = |s: &str| whole(format!("{p}{s}"));
    Some(match tail {
        "attn_q.weight" => w("self_attn.q_proj.weight"),
        "attn_k.weight" => w("self_attn.k_proj.weight"),
        "attn_v.weight" => w("self_attn.v_proj.weight"),
        "attn_output.weight" => w("self_attn.o_proj.weight"),
        "attn_q_norm.weight" => w("self_attn.q_norm.weight"),
        "attn_k_norm.weight" => w("self_attn.k_norm.weight"),
        "indexer.q_proj.weight" => {
            Op::Rows(format!("{p}self_attn.indexer.index_qk_proj.weight"), 0, 512)
        }
        "indexer.k_proj.weight" => Op::Rows(
            format!("{p}self_attn.indexer.index_qk_proj.weight"),
            512,
            640,
        ),
        "indexer.q_norm.weight" => w("self_attn.indexer.q_layernorm.weight"),
        "indexer.k_norm.weight" => w("self_attn.indexer.k_layernorm.weight"),
        "attn_qkv_gate.weight" => Op::CatRows(vec![
            head_rows(w("linear_attn.in_proj_qkv.weight"), 4096, 128),
            head_rows(w("linear_attn.in_proj_z.weight"), 0, 128),
        ]),
        "ssm_beta_alpha.weight" => Op::CatRows(vec![
            head_rows(w("linear_attn.in_proj_b.weight"), 0, 1),
            head_rows(w("linear_attn.in_proj_a.weight"), 0, 1),
        ]),
        "ssm_conv1d.weight" => head_rows(w("linear_attn.conv1d.weight"), 4096, 128),
        "ssm_a" => head_rows(Op::NegExp(format!("{p}linear_attn.A_log")), 0, 1),
        "ssm_dt.bias" => head_rows(w("linear_attn.dt_bias"), 0, 1),
        "ssm_norm.weight" => w("linear_attn.norm.weight"),
        "ssm_out.weight" => Op::HeadCols {
            inner: Box::new(w("linear_attn.out_proj.weight")),
            unit: 128,
        },
        "ffn_gate_inp.weight" => w("mlp.gate.weight"),
        "ffn_gate_inp_shexp.weight" => w("mlp.shared_expert_gate.weight"),
        "ffn_gate_shexp.weight" => w("mlp.shared_expert.gate_proj.weight"),
        "ffn_up_shexp.weight" => w("mlp.shared_expert.up_proj.weight"),
        "ffn_down_shexp.weight" => w("mlp.shared_expert.down_proj.weight"),
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight" if gptq => {
            Op::Gptq {
                prefix: format!("{p}mlp.experts."),
                proj: match tail {
                    "ffn_gate_exps.weight" => "gate_proj",
                    "ffn_up_exps.weight" => "up_proj",
                    _ => "down_proj",
                },
                n_expert: 256,
            }
        }
        "ffn_gate_exps.weight" => Op::ExpertHalf(format!("{p}mlp.experts.gate_up_proj"), 0),
        "ffn_up_exps.weight" => Op::ExpertHalf(format!("{p}mlp.experts.gate_up_proj"), 1),
        "ffn_down_exps.weight" => w("mlp.experts.down_proj"),
        "hc_attn_down_inject.weight" => Op::CatRows(vec![
            w("attn_hyper_connection.input_mix_weight_down.weight"),
            w("attn_hyper_connection.block_inject_weight.weight"),
        ]),
        "hc_attn_up.weight" => w("attn_hyper_connection.input_mix_weight_up.weight"),
        "hc_attn_norm.weight" => w("attn_hyper_connection.hc_norm.weight"),
        "hc_ffn_down_inject.weight" => Op::CatRows(vec![
            w("mlp_hyper_connection.input_mix_weight_down.weight"),
            w("mlp_hyper_connection.block_inject_weight.weight"),
        ]),
        "hc_ffn_up.weight" => w("mlp_hyper_connection.input_mix_weight_up.weight"),
        "hc_ffn_norm.weight" => w("mlp_hyper_connection.hc_norm.weight"),
        "ple_key.weight" => w("ple.key_proj.weight"),
        "ple_value.weight" => w("ple.value_proj.weight"),
        "ple_conv1d.weight" => w("ple.conv1d.weight"),
        "ple_norm_conv.weight" => w("ple.norm_conv.weight"),
        "ple_norm_key.weight" => w("ple.norm_key.weight"),
        "ple_norm_query.weight" => w("ple.norm_query.weight"),
        "nextn.eh_proj.weight" if mtp => Op::CatCols(vec![
            whole("mtp.fc_embedding.weight".into()),
            whole("mtp.fc_hidden.weight".into()),
        ]),
        "nextn.enorm.weight" if mtp => whole("mtp.pre_fc_norm_embedding.weight".into()),
        "nextn.hnorm.weight" if mtp => whole("mtp.pre_fc_norm_hidden.weight".into()),
        "nextn.hc_head_down.weight" if mtp => {
            whole("mtp.hyper_connection_mixer.input_mix_weight_down.weight".into())
        }
        "nextn.hc_head_up.weight" if mtp => {
            whole("mtp.hyper_connection_mixer.input_mix_weight_up.weight".into())
        }
        "nextn.hc_head_norm.weight" if mtp => {
            whole("mtp.hyper_connection_mixer.hc_norm.weight".into())
        }
        _ => return None,
    })
}

// ---- GPTQ int4 → Q4_0 --------------------------------------------------------------------------

/// One GPTQ matrix (AutoGPTQ packing: `qweight` `[in/8, out]` holds 8 input rows per int32, 4 bits
/// each, low nibble first; `qzeros` `[in/128, out/8]` holds zero-point − 1 per output, 8 per int32;
/// `scales` `[in/128, out]` f16) as the Q4_0 blocks of an `out × in` row-major matrix. Symmetric
/// quantization only (zero point 8): a block is `(q − 8)·scale` exactly as Q4_0 dequantizes it, the
/// group's scale repeated on its four blocks of 32.
fn gptq_to_q4_0(
    qweight: &[u8],
    qzeros: &[u8],
    scales: &[u8],
    in_dim: usize,
    out_dim: usize,
) -> Result<Vec<u8>> {
    const G: usize = 128;
    if in_dim % G != 0 || out_dim % 8 != 0 {
        bail!("GPTQ {in_dim}×{out_dim}: input must be a multiple of {G}, output of 8");
    }
    let groups = in_dim / G;
    if qweight.len() != in_dim / 8 * out_dim * 4
        || qzeros.len() != groups * (out_dim / 8) * 4
        || scales.len() != groups * out_dim * 2
    {
        bail!("GPTQ {in_dim}×{out_dim}: tensor sizes do not match");
    }
    for z in qzeros.chunks_exact(4) {
        // AutoGPTQ stores the zero point minus one: 7 in every nibble is the symmetric 8
        if u32::from_le_bytes([z[0], z[1], z[2], z[3]]) != 0x7777_7777 {
            bail!("GPTQ zero points are not all 8: not a symmetric checkpoint");
        }
    }
    let qw = |i: usize, o: usize| -> u8 {
        let w = (i / 8) * out_dim + o;
        let word = u32::from_le_bytes(qweight[4 * w..4 * w + 4].try_into().expect("4 bytes"));
        ((word >> (4 * (i % 8))) & 15) as u8
    };
    let mut out = Vec::with_capacity(out_dim * in_dim / 32 * 18);
    for o in 0..out_dim {
        for b in 0..in_dim / 32 {
            let g = b * 32 / G;
            let s = (g * out_dim + o) * 2;
            out.extend_from_slice(&scales[s..s + 2]);
            for j in 0..16 {
                out.push(qw(b * 32 + j, o) | (qw(b * 32 + j + 16, o) << 4));
            }
        }
    }
    Ok(out)
}

/// The stacked experts of a `Gptq` op as Q4_0 blocks: `n_expert` matrices of `rows × cols`.
fn gptq_experts(
    st: &StDir,
    prefix: &str,
    proj: &str,
    n_expert: usize,
    rows: usize,
    cols: usize,
    threads: usize,
) -> Result<Vec<u8>> {
    let one = |e: usize| -> Result<Vec<u8>> {
        let get = |what: &str| -> Result<&[u8]> {
            let n = format!("{prefix}{e}.{proj}.{what}");
            let t = st
                .get(&n)
                .with_context(|| format!("{n} is not in the checkpoint"))?;
            Ok(st.bytes(t))
        };
        gptq_to_q4_0(get("qweight")?, get("qzeros")?, get("scales")?, cols, rows)
            .with_context(|| format!("{prefix}{e}.{proj}"))
    };
    let per = n_expert.div_ceil(threads.max(1)).max(1);
    let parts: Vec<Result<Vec<Vec<u8>>>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..n_expert)
            .step_by(per)
            .map(|a| {
                let one = &one;
                s.spawn(move || (a..(a + per).min(n_expert)).map(one).collect())
            })
            .collect();
        hs.into_iter()
            .map(|h| h.join().expect("GPTQ thread"))
            .collect()
    });
    let mut out = Vec::new();
    for p in parts {
        for e in p? {
            out.extend(e);
        }
    }
    Ok(out)
}

// ---- types ------------------------------------------------------------------------------------

fn parse_type(s: &str) -> Result<GgmlType> {
    let t = match s.to_ascii_lowercase().as_str() {
        "q8_0" => GgmlType::Q8_0,
        "q4_0" => GgmlType::Q4_0,
        "q4_k" => GgmlType::Q4_K,
        "q5_k" => GgmlType::Q5_K,
        "q6_k" => GgmlType::Q6_K,
        "bf16" => GgmlType::BF16,
        "f16" => GgmlType::F16,
        "f32" => GgmlType::F32,
        o => bail!("type {o}: q4_0, q8_0, q4_k, q5_k, q6_k, bf16, f16 or f32"),
    };
    Ok(t)
}

struct Policy {
    preset: String,
    rules: Vec<(String, GgmlType)>,
}

impl Policy {
    fn new(preset: &str, rules: &[String]) -> Result<Self> {
        if !matches!(preset, "b60" | "keep") {
            bail!("--preset {preset}: b60 or keep");
        }
        let rules = rules
            .iter()
            .map(|r| {
                let (k, t) = r
                    .split_once('=')
                    .with_context(|| format!("--type {r}: NAME_PART=TYPE"))?;
                Ok((k.to_string(), parse_type(t)?))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            preset: preset.into(),
            rules,
        })
    }

    /// The type to write for a tensor the template stores as `from`.
    fn choose(&self, name: &str, dims: &[u64], from: GgmlType) -> GgmlType {
        let row = dims[0];
        let fits = |t: GgmlType| row % t.block_size() == 0;
        if let Some((_, t)) = self.rules.iter().find(|(k, _)| name.contains(k.as_str())) {
            if fits(*t) {
                return *t;
            }
        }
        // Tensors kept in full precision stay so: norms, router, state parameters, small tables.
        if matches!(from, GgmlType::F32 | GgmlType::BF16 | GgmlType::F16) {
            return from;
        }
        let want = if self.preset == "keep" {
            if encode::can_quantize(from) {
                from
            } else {
                GgmlType::Q5_K
            }
        } else if name.contains("_exps") {
            GgmlType::Q4_K
        } else if name == "output.weight" {
            GgmlType::Q6_K
        } else {
            GgmlType::Q5_K
        };
        if fits(want) {
            want
        } else if fits(GgmlType::Q8_0) {
            GgmlType::Q8_0
        } else {
            GgmlType::BF16
        }
    }
}

// ---- encoding ---------------------------------------------------------------------------------

fn to_bf16(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() * 2);
    for &v in x {
        let u = v.to_bits();
        let b = if v.is_nan() {
            (u >> 16) | 0x40
        } else {
            (u + (0x7fff + ((u >> 16) & 1))) >> 16
        };
        out.extend_from_slice(&(b as u16).to_le_bytes());
    }
    out
}

pub(crate) fn encode_tensor(ty: GgmlType, x: &[f32], threads: usize) -> Result<Vec<u8>> {
    match ty {
        GgmlType::F32 => Ok(x.iter().flat_map(|v| v.to_le_bytes()).collect()),
        GgmlType::BF16 => Ok(to_bf16(x)),
        GgmlType::F16 => Ok(x
            .iter()
            .flat_map(|&v| encode::f32_to_f16(v).to_le_bytes())
            .collect()),
        t if encode::can_quantize(t) => {
            let bs = t.block_size() as usize;
            let blocks = x.len() / bs;
            let per = blocks.div_ceil(threads).max(1);
            let parts: Vec<Result<Vec<u8>>> = std::thread::scope(|s| {
                let hs: Vec<_> = x
                    .chunks(per * bs)
                    .map(|c| s.spawn(move || encode::quantize(t, c).map_err(anyhow::Error::from)))
                    .collect();
                hs.into_iter()
                    .map(|h| h.join().expect("quantizer thread"))
                    .collect()
            });
            let mut out = Vec::new();
            for p in parts {
                out.extend(p?);
            }
            Ok(out)
        }
        t => bail!("cannot write {t}"),
    }
}

/// A tensor of the template as f32 (every type rustico can read).
fn template_f32(f: &GgufFile, t: &TensorInfo) -> Result<Vec<f32>> {
    let raw = f.tensor_data(t);
    let n = t.n_elements() as usize;
    Ok(match t.ty {
        GgmlType::F32 => raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        GgmlType::BF16 => raw
            .chunks_exact(2)
            .map(|c| rustico_quant::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        GgmlType::F16 => raw
            .chunks_exact(2)
            .map(|c| rustico_quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        ty => {
            let mut y = vec![0f32; n];
            dequantize(ty, raw, &mut y).map_err(|e| anyhow::anyhow!("{}: {e}", t.name))?;
            y
        }
    })
}

// ---- the command ------------------------------------------------------------------------------

pub fn run(a: &Args) -> Result<()> {
    let threads = a
        .threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let do_llm = a.verify || a.out.is_some();
    if !do_llm && a.mmproj_out.is_none() {
        bail!("pass --out, --mmproj-out, or --verify");
    }
    let st = StDir::open(&a.src, a.verify)?;
    if let Some(mm_out) = &a.mmproj_out {
        export_mmproj(&a.src, &st, mm_out)?;
    }
    if !do_llm {
        return Ok(());
    }
    let tpl_path = a
        .template
        .as_ref()
        .context("--template is required with --out or --verify")?;
    let tpl = GgufFile::open(tpl_path)?;
    let policy = Policy::new(&a.preset, &a.rules)?;
    let mtp = match a.mtp.as_str() {
        "template" => false,
        "checkpoint" => true,
        o => bail!("--mtp {o}: template or checkpoint"),
    };
    let gptq = match a.experts.as_str() {
        "bf16" => false,
        "autoround" => true,
        o => bail!("--experts {o}: bf16 or autoround"),
    };
    let infos: Vec<&TensorInfo> = tpl
        .header
        .tensors()
        .iter()
        .filter(|t| a.only.as_ref().is_none_or(|o| t.name.contains(o.as_str())))
        .collect();
    if a.verify {
        return verify(&tpl, &st, &infos, mtp, gptq);
    }
    let out = a.out.as_ref().expect("--out");
    let plan: Vec<(String, Vec<u64>, GgmlType)> = infos
        .iter()
        .map(|t| {
            (
                t.name.clone(),
                t.dims.clone(),
                if gptq && t.name.contains("_exps.") && recipe(&t.name, mtp, gptq).is_some() {
                    GgmlType::Q4_0
                } else if recipe(&t.name, mtp, gptq).is_some() {
                    policy.choose(&t.name, &t.dims, t.ty)
                } else {
                    t.ty
                },
            )
        })
        .collect();
    let mut kv: Vec<(String, Value)> = tpl
        .header
        .metadata()
        .iter()
        .filter(|(k, _)| !k.starts_with("quantize.imatrix."))
        .cloned()
        .collect();
    for (k, v) in &mut kv {
        if k == "general.file_type" {
            *v = Value::U32(if a.preset == "b60" { 15 } else { 7 });
        }
    }
    let file = std::io::BufWriter::with_capacity(
        8 << 20,
        std::fs::File::create(out).with_context(|| out.display().to_string())?,
    );
    let mut w = StreamWriter::new(file, &kv, &plan)?;
    let t0 = std::time::Instant::now();
    let (mut bytes, mut copied) = (0u64, 0usize);
    for (i, (t, (name, dims, ty))) in infos.iter().zip(&plan).enumerate() {
        let data = match recipe(name, mtp, gptq) {
            Some(Op::Gptq {
                prefix,
                proj,
                n_expert,
            }) => {
                let (cols, rows) = (dims[0] as usize, dims[1] as usize);
                if dims.get(2).copied() != Some(n_expert as u64) {
                    bail!("{name}: the template has {dims:?}, the checkpoint {n_expert} experts");
                }
                gptq_experts(&st, &prefix, proj, n_expert, rows, cols, threads)?
            }
            Some(op) => {
                let arr = op.eval(&st)?;
                let want: Vec<usize> = dims.iter().rev().map(|&d| d as usize).collect();
                let got: Vec<usize> = arr.shape.iter().copied().filter(|&d| d != 1).collect();
                let want_f: Vec<usize> = want.iter().copied().filter(|&d| d != 1).collect();
                if got != want_f {
                    bail!(
                        "{name}: the recipe gives shape {:?}, the template has {:?}",
                        arr.shape,
                        want
                    );
                }
                encode_tensor(*ty, &arr.data, threads)?
            }
            None => {
                copied += 1;
                tpl.tensor_data(t).to_vec()
            }
        };
        bytes += data.len() as u64;
        w.write_tensor(&data)?;
        if data_is_big(dims) || i % 25 == 0 || i + 1 == plan.len() {
            eprintln!(
                "[{:>3}%] {}/{} {name} → {ty}  ({:.1} GB written, {:.0}s)",
                (i + 1) * 100 / plan.len(),
                i + 1,
                plan.len(),
                bytes as f64 / 1e9,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    w.finish()?;
    println!(
        "wrote {} ({:.2} GB, {} tensors copied from the template)",
        out.display(),
        bytes as f64 / 1e9,
        copied
    );
    Ok(())
}

// ---- mmproj export (Qwen4 / Qwen3-VL vision tower) --------------------------------------------

/// Export `model.visual.*` from a Qwen4 safetensors checkpoint as a standalone `mmproj-BF16.gguf`
/// compatible with `rustico-vision` and `llama.cpp` (`clip.projector_type = "qwen3vl_merger"`).
fn export_mmproj(src_dir: &Path, st: &StDir, out: &Path) -> Result<()> {
    let cfg_text = std::fs::read_to_string(src_dir.join("config.json"))
        .with_context(|| format!("read {}/config.json", src_dir.display()))?;
    let cfg_json: serde_json::Value =
        serde_json::from_str(&cfg_text).context("parse config.json")?;
    let vc = cfg_json
        .get("vision_config")
        .context("config.json has no vision_config")?;
    let u = |k: &str| -> Result<usize> {
        vc.get(k)
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .with_context(|| format!("vision_config.{k} missing"))
    };
    let n_embd = u("hidden_size")?;
    let n_ff = u("intermediate_size")?;
    let n_layer = u("depth")?;
    let n_head = u("num_heads")?;
    let patch_size = u("patch_size")?;
    let merge = u("spatial_merge_size")?;
    let temporal = vc
        .get("temporal_patch_size")
        .and_then(|v| v.as_u64())
        .unwrap_or(2) as usize;
    if temporal != 2 {
        bail!("unsupported temporal_patch_size {temporal} (expected 2)");
    }
    let n_pos = u("num_position_embeddings")?;
    let proj_dim = u("out_hidden_size")?;
    let in_ch = vc.get("in_channels").and_then(|v| v.as_u64()).unwrap_or(3) as usize;
    if in_ch != 3 {
        bail!("unsupported in_channels {in_ch} (expected 3)");
    }
    if let Some(ds) = vc
        .get("deepstack_visual_indexes")
        .and_then(|v| v.as_array())
        && !ds.is_empty()
    {
        bail!("deepstack_visual_indexes is not supported");
    }

    let (mean, std_v) = read_preprocessor_norm(src_dir);
    let model_name = src_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("Qwen4-35B-A3B")
        .to_string();

    let kv: Vec<(String, Value)> = vec![
        ("general.type".into(), Value::String("mmproj".into())),
        ("general.architecture".into(), Value::String("clip".into())),
        ("general.name".into(), Value::String(model_name)),
        ("general.license".into(), Value::String("apache-2.0".into())),
        ("clip.has_vision_encoder".into(), Value::Bool(true)),
        ("clip.use_gelu".into(), Value::Bool(true)),
        (
            "clip.projector_type".into(),
            Value::String("qwen3vl_merger".into()),
        ),
        (
            "clip.vision.embedding_length".into(),
            Value::U32(n_embd as u32),
        ),
        (
            "clip.vision.feed_forward_length".into(),
            Value::U32(n_ff as u32),
        ),
        ("clip.vision.block_count".into(), Value::U32(n_layer as u32)),
        (
            "clip.vision.attention.head_count".into(),
            Value::U32(n_head as u32),
        ),
        (
            "clip.vision.patch_size".into(),
            Value::U32(patch_size as u32),
        ),
        (
            "clip.vision.spatial_merge_size".into(),
            Value::U32(merge as u32),
        ),
        (
            "clip.vision.projection_dim".into(),
            Value::U32(proj_dim as u32),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            Value::F32(1e-6),
        ),
        (
            "clip.vision.image_mean".into(),
            Value::Array(
                ValueType::F32,
                mean.iter().map(|&x| Value::F32(x)).collect(),
            ),
        ),
        (
            "clip.vision.image_std".into(),
            Value::Array(
                ValueType::F32,
                std_v.iter().map(|&x| Value::F32(x)).collect(),
            ),
        ),
    ];

    // Build tensor plan: 2D/4D matrices in BF16 (lossless from BF16 checkpoint), 1D biases/norms in F32.
    enum VisSrc {
        PatchTemporal(usize),
        Direct(String),
    }
    let m_dim = (merge * merge * n_embd) as u64;
    let p = patch_size as u64;
    let e = n_embd as u64;
    let ff = n_ff as u64;
    let mut entries: Vec<(String, Vec<u64>, GgmlType, VisSrc)> = vec![
        (
            "v.patch_embd.weight".into(),
            vec![p, p, 3, e],
            GgmlType::BF16,
            VisSrc::PatchTemporal(0),
        ),
        (
            "v.patch_embd.weight.1".into(),
            vec![p, p, 3, e],
            GgmlType::BF16,
            VisSrc::PatchTemporal(1),
        ),
        (
            "v.patch_embd.bias".into(),
            vec![e],
            GgmlType::F32,
            VisSrc::Direct("model.visual.patch_embed.proj.bias".into()),
        ),
        (
            "v.position_embd.weight".into(),
            vec![e, n_pos as u64],
            GgmlType::BF16,
            VisSrc::Direct("model.visual.pos_embed.weight".into()),
        ),
    ];
    for i in 0..n_layer {
        let hp = format!("model.visual.blocks.{i}");
        let gp = format!("v.blk.{i}");
        for (g_sub, dims, ty, h_sub) in [
            ("ln1.weight", vec![e], GgmlType::F32, "norm1.weight"),
            ("ln1.bias", vec![e], GgmlType::F32, "norm1.bias"),
            ("ln2.weight", vec![e], GgmlType::F32, "norm2.weight"),
            ("ln2.bias", vec![e], GgmlType::F32, "norm2.bias"),
            (
                "attn_qkv.weight",
                vec![e, 3 * e],
                GgmlType::BF16,
                "attn.qkv.weight",
            ),
            ("attn_qkv.bias", vec![3 * e], GgmlType::F32, "attn.qkv.bias"),
            (
                "attn_out.weight",
                vec![e, e],
                GgmlType::BF16,
                "attn.proj.weight",
            ),
            ("attn_out.bias", vec![e], GgmlType::F32, "attn.proj.bias"),
            (
                "ffn_up.weight",
                vec![e, ff],
                GgmlType::BF16,
                "mlp.linear_fc1.weight",
            ),
            (
                "ffn_up.bias",
                vec![ff],
                GgmlType::F32,
                "mlp.linear_fc1.bias",
            ),
            (
                "ffn_down.weight",
                vec![ff, e],
                GgmlType::BF16,
                "mlp.linear_fc2.weight",
            ),
            (
                "ffn_down.bias",
                vec![e],
                GgmlType::F32,
                "mlp.linear_fc2.bias",
            ),
        ] {
            entries.push((
                format!("{gp}.{g_sub}"),
                dims,
                ty,
                VisSrc::Direct(format!("{hp}.{h_sub}")),
            ));
        }
    }
    for (g_name, dims, ty, h_name) in [
        (
            "v.post_ln.weight",
            vec![e],
            GgmlType::F32,
            "model.visual.merger.norm.weight",
        ),
        (
            "v.post_ln.bias",
            vec![e],
            GgmlType::F32,
            "model.visual.merger.norm.bias",
        ),
        (
            "mm.0.weight",
            vec![m_dim, m_dim],
            GgmlType::BF16,
            "model.visual.merger.linear_fc1.weight",
        ),
        (
            "mm.0.bias",
            vec![m_dim],
            GgmlType::F32,
            "model.visual.merger.linear_fc1.bias",
        ),
        (
            "mm.2.weight",
            vec![m_dim, proj_dim as u64],
            GgmlType::BF16,
            "model.visual.merger.linear_fc2.weight",
        ),
        (
            "mm.2.bias",
            vec![proj_dim as u64],
            GgmlType::F32,
            "model.visual.merger.linear_fc2.bias",
        ),
    ] {
        entries.push((g_name.into(), dims, ty, VisSrc::Direct(h_name.into())));
    }

    let plan: Vec<(String, Vec<u64>, GgmlType)> = entries
        .iter()
        .map(|(n, d, ty, _)| (n.clone(), d.clone(), *ty))
        .collect();
    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file = std::io::BufWriter::with_capacity(
        8 << 20,
        std::fs::File::create(out).with_context(|| out.display().to_string())?,
    );
    let mut w = StreamWriter::new(file, &kv, &plan)?;

    // Decode patch_embed.proj.weight once and split along temporal axis `t in {0, 1}`.
    let patch_src = "model.visual.patch_embed.proj.weight";
    let patch_info = st
        .get(patch_src)
        .with_context(|| format!("{patch_src} not in checkpoint"))?;
    let want_patch_shape = [n_embd as u64, 3, 2, patch_size as u64, patch_size as u64];
    if patch_info.shape != want_patch_shape {
        bail!(
            "{patch_src}: expected shape {:?}, got {:?}",
            want_patch_shape,
            patch_info.shape
        );
    }
    let patch_f32 = st.f32(patch_src)?;
    let spatial = patch_size * patch_size;
    let slice_temporal = |t_idx: usize| -> Vec<f32> {
        let mut out_v = Vec::with_capacity(n_embd * 3 * spatial);
        for o in 0..n_embd {
            for ch in 0..3 {
                let base = ((o * 3 + ch) * 2 + t_idx) * spatial;
                out_v.extend_from_slice(&patch_f32[base..base + spatial]);
            }
        }
        out_v
    };

    let mut total_bytes = 0u64;
    for (g_name, dims, ty, src) in &entries {
        let data = match src {
            VisSrc::PatchTemporal(t_idx) => {
                let vals = slice_temporal(*t_idx);
                encode_tensor(*ty, &vals, 1)?
            }
            VisSrc::Direct(h_name) => {
                let info = st
                    .get(h_name)
                    .with_context(|| format!("{h_name} not in checkpoint"))?;
                let want: Vec<u64> = dims.iter().rev().copied().collect();
                if info.shape != want {
                    bail!(
                        "{g_name} ({h_name}): expected shape {:?}, got {:?}",
                        want,
                        info.shape
                    );
                }
                if *ty == GgmlType::BF16 && info.dtype == "BF16" {
                    st.bytes(info).to_vec()
                } else {
                    let vals = st.f32(h_name)?;
                    encode_tensor(*ty, &vals, 1)?
                }
            }
        };
        total_bytes += data.len() as u64;
        w.write_tensor(&data)?;
    }
    w.finish()?;
    println!(
        "wrote mmproj {} ({:.1} MB, {} tensors)",
        out.display(),
        total_bytes as f64 / 1e6,
        entries.len()
    );
    Ok(())
}

fn read_preprocessor_norm(src_dir: &Path) -> ([f32; 3], [f32; 3]) {
    let default = ([0.5f32; 3], [0.5f32; 3]);
    let Ok(text) = std::fs::read_to_string(src_dir.join("preprocessor_config.json")) else {
        return default;
    };
    let Ok(json) = serde_json::from_str::<serde_json::Value>(&text) else {
        return default;
    };
    let triple = |k: &str| -> Option<[f32; 3]> {
        let arr = json.get(k)?.as_array()?;
        let v: Vec<f32> = arr
            .iter()
            .filter_map(|x| x.as_f64())
            .map(|x| x as f32)
            .collect();
        v.try_into().ok()
    };
    (
        triple("image_mean").unwrap_or(default.0),
        triple("image_std").unwrap_or(default.1),
    )
}

/// Relative error the template's own quantization may have, per type (a wrong recipe gives ≥ 1).
fn tolerance(ty: GgmlType) -> f64 {
    match ty {
        GgmlType::Q8_0 => 0.02,
        GgmlType::Q6_K => 0.06,
        GgmlType::Q5_K => 0.12,
        GgmlType::Q4_K | GgmlType::IQ4_XS => 0.2,
        GgmlType::IQ3_S | GgmlType::IQ3_XXS => 0.3,
        GgmlType::IQ2_S | GgmlType::IQ2_XS | GgmlType::IQ2_XXS => 0.5,
        _ => 0.65,
    }
}

/// Tensors worth a progress line of their own (the routed experts).
fn data_is_big(dims: &[u64]) -> bool {
    dims.iter().product::<u64>() > 100_000_000
}

fn verify(tpl: &GgufFile, st: &StDir, infos: &[&TensorInfo], mtp: bool, gptq: bool) -> Result<()> {
    let (mut exact, mut close, mut bad, mut missing, mut norecipe) = (0, 0, 0, 0, Vec::new());
    for t in infos {
        let Some(op) = recipe(&t.name, mtp, gptq) else {
            norecipe.push(t.name.clone());
            continue;
        };
        let arr = match op.eval(st) {
            Ok(a) => a,
            Err(_) => {
                missing += 1;
                continue;
            }
        };
        let want = template_f32(tpl, t)?;
        if arr.data.len() != want.len() {
            println!(
                "SHAPE  {:<44} recipe {:?} ({}) vs template {:?} ({})",
                t.name,
                arr.shape,
                arr.data.len(),
                t.dims,
                want.len()
            );
            bad += 1;
            continue;
        }
        let (mut se, mut sw, mut mx) = (0f64, 0f64, 0f32);
        for (&a, &b) in arr.data.iter().zip(&want) {
            let d = a - b;
            se += (d as f64).powi(2);
            sw += (b as f64).powi(2);
            mx = mx.max(d.abs());
        }
        let rel = (se / sw.max(1e-30)).sqrt();
        let stored_exactly = matches!(t.ty, GgmlType::F32 | GgmlType::BF16 | GgmlType::F16);
        let verdict = if mx == 0.0 {
            exact += 1;
            "exact"
        } else if !stored_exactly && rel < tolerance(t.ty) {
            close += 1;
            "close"
        } else {
            bad += 1;
            "DIFFERS"
        };
        if verdict != "exact" || t.name.starts_with("blk.0.") || !t.name.starts_with("blk.") {
            println!(
                "{verdict:<8} {:<44} {:<8} rel-rmse {rel:.4}  max|Δ| {mx:.3e}",
                t.name,
                t.ty.name()
            );
            if verdict == "DIFFERS" {
                let head = |v: &[f32]| {
                    v.iter()
                        .take(6)
                        .map(|x| format!("{x:.4}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                println!(
                    "           source   {}\n           template {}",
                    head(&arr.data),
                    head(&want)
                );
            }
        }
    }
    println!(
        "\nexact {exact}, close {close}, DIFFER/SHAPE {bad}, source not available {missing}, no recipe {}",
        norecipe.len()
    );
    for n in norecipe.iter().take(40) {
        println!("  no recipe: {n}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A checkpoint folder with one safetensors file of F32 tensors counting 0, 1, 2…
    fn checkpoint(tensors: &[(&str, &[usize])]) -> (std::path::PathBuf, StDir) {
        let dir = std::env::temp_dir().join(format!(
            "rustico-quantize-{}-{}",
            std::process::id(),
            tensors.len()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut head = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape) in tensors {
            let n: usize = shape.iter().product();
            let a = data.len();
            for i in 0..n {
                data.extend_from_slice(&(i as f32).to_le_bytes());
            }
            head.insert(
                name.to_string(),
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [a, data.len()]}),
            );
        }
        let h = serde_json::to_vec(&head).unwrap();
        let mut f = (h.len() as u64).to_le_bytes().to_vec();
        f.extend(h);
        f.extend(data);
        std::fs::write(dir.join("model.safetensors"), f).unwrap();
        let st = StDir::open(&dir, false).unwrap();
        (dir, st)
    }

    #[test]
    fn head_order_is_a_permutation_with_the_expected_ends() {
        let mut seen: Vec<usize> = (0..32).map(old_head).collect();
        assert_eq!(
            (old_head(0), old_head(1), old_head(16), old_head(31)),
            (0, 2, 1, 31)
        );
        seen.sort();
        assert_eq!(seen, (0..32).collect::<Vec<_>>());
    }

    #[test]
    fn ops_build_fused_tensors() {
        let (dir, st) = checkpoint(&[
            ("a", &[2, 3]),
            ("b", &[1, 3]),
            ("c", &[2, 2]),
            ("e", &[2, 4, 2]),
        ]);
        let rows = Op::CatRows(vec![Op::Whole("a".into()), Op::Whole("b".into())])
            .eval(&st)
            .unwrap();
        assert_eq!(rows.shape, vec![3, 3]);
        assert_eq!(rows.data, [0., 1., 2., 3., 4., 5., 0., 1., 2.]);
        let cols = Op::CatCols(vec![Op::Whole("a".into()), Op::Whole("c".into())])
            .eval(&st)
            .unwrap();
        assert_eq!(cols.shape, vec![2, 5]);
        assert_eq!(cols.data, [0., 1., 2., 0., 1., 3., 4., 5., 2., 3.]);
        let up = Op::ExpertHalf("e".into(), 1).eval(&st).unwrap();
        assert_eq!(up.shape, vec![2, 2, 2]);
        assert_eq!(up.data, [4., 5., 6., 7., 12., 13., 14., 15.]);
        let one = Op::AddOne(Box::new(Op::Whole("b".into())))
            .eval(&st)
            .unwrap();
        assert_eq!(one.data, [1., 2., 3.]);
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn value_heads_are_regrouped() {
        // 32 heads of one row each, value = head index in the checkpoint's order.
        let (dir, st) = checkpoint(&[("h", &[32])]);
        let r = head_rows(Op::Whole("h".into()), 0, 1).eval(&st).unwrap();
        assert_eq!(&r.data[..4], &[0., 2., 4., 6.]);
        assert_eq!(&r.data[16..20], &[1., 3., 5., 7.]);
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn types_follow_the_preset_and_the_rules() {
        let p = Policy::new("b60", &[]).unwrap();
        assert_eq!(
            p.choose(
                "blk.3.ffn_down_exps.weight",
                &[512, 2048, 256],
                GgmlType::IQ3_S
            ),
            GgmlType::Q4_K
        );
        assert_eq!(
            p.choose("output.weight", &[2048, 248320], GgmlType::Q6_K),
            GgmlType::Q6_K
        );
        assert_eq!(
            p.choose("blk.3.attn_q.weight", &[2048, 8192], GgmlType::IQ4_XS),
            GgmlType::Q5_K
        );
        // full precision stays, and so does anything the template keeps in F32/BF16
        assert_eq!(
            p.choose("blk.3.attn_q_norm.weight", &[256], GgmlType::F32),
            GgmlType::F32
        );
        assert_eq!(
            p.choose("blk.1.ple_key.weight", &[2048, 8192], GgmlType::BF16),
            GgmlType::BF16
        );
        // a row that is not a whole number of blocks falls back
        assert_eq!(
            p.choose("x.weight", &[96, 4], GgmlType::Q4_K),
            GgmlType::Q8_0
        );
        assert_eq!(
            p.choose("x.weight", &[10, 4], GgmlType::Q4_K),
            GgmlType::BF16
        );
        let r = Policy::new("b60", &["ffn_down_exps=q5_k".into(), "blk.0.=q6_k".into()]).unwrap();
        assert_eq!(
            r.choose(
                "blk.3.ffn_down_exps.weight",
                &[512, 2048, 256],
                GgmlType::IQ3_S
            ),
            GgmlType::Q5_K
        );
        assert_eq!(
            r.choose("blk.0.attn_qkv_gate.weight", &[2048, 12288], GgmlType::Q4_K),
            GgmlType::Q6_K
        );
        assert!(Policy::new("fast", &[]).is_err());
        assert!(Policy::new("b60", &["nope".into()]).is_err());
    }

    #[test]
    fn recipes_cover_the_names_of_the_model() {
        for n in [
            "token_embd.weight",
            "output.weight",
            "blk.0.attn_qkv_gate.weight",
            "blk.3.attn_q.weight",
            "blk.7.ffn_gate_exps.weight",
            "blk.39.ssm_out.weight",
            "blk.2.hc_ffn_down_inject.weight",
        ] {
            assert!(recipe(n, false, false).is_some(), "{n}");
        }
        assert!(
            recipe("blk.40.attn_q.weight", false, false).is_none(),
            "the MTP head is copied by default"
        );
        assert!(recipe("blk.40.attn_q.weight", true, false).is_some());
        // the MTP block's two input norms carry the +1 like the other norms
        for n in [
            "blk.40.nextn.enorm.weight",
            "blk.40.nextn.hnorm.weight",
            "blk.40.hc_ffn_norm.weight",
        ] {
            assert!(matches!(recipe(n, true, false), Some(Op::AddOne(_))), "{n}");
        }
        assert!(!matches!(
            recipe("blk.40.attn_q.weight", true, false),
            Some(Op::AddOne(_))
        ));
        assert!(recipe("blk.3.unknown.weight", true, false).is_none());
    }

    #[test]
    fn bf16_rounds_to_nearest_even() {
        // 1.0 + 2^-8 is a tie between two bf16 values: the even one (1.0) wins
        assert_eq!(to_bf16(&[1.0 + 2f32.powi(-8)]), 0x3f80u16.to_le_bytes());
        assert_eq!(
            to_bf16(&[1.0 + 3.0 * 2f32.powi(-9)]),
            0x3f81u16.to_le_bytes()
        );
    }

    /// GPTQ int4 g128 symmetric → Q4_0: every value equals `(q − 8)·scale` of the checkpoint.
    #[test]
    fn gptq_becomes_q4_0_exactly() {
        let (in_dim, out_dim) = (256usize, 16usize);
        let mut x = 0x1234_5678u32;
        let mut rnd = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let q: Vec<u8> = (0..in_dim * out_dim).map(|_| (rnd() & 15) as u8).collect(); // q[i * out + o]
        let sc: Vec<u16> = (0..in_dim / 128 * out_dim)
            .map(|_| encode::f32_to_f16((rnd() % 1000) as f32 / 4000.0 + 0.01))
            .collect();
        let mut qweight = vec![0u8; in_dim / 8 * out_dim * 4];
        for r in 0..in_dim / 8 {
            for o in 0..out_dim {
                let mut w = 0u32;
                for k in 0..8 {
                    w |= (q[(r * 8 + k) * out_dim + o] as u32) << (4 * k);
                }
                qweight[4 * (r * out_dim + o)..][..4].copy_from_slice(&w.to_le_bytes());
            }
        }
        let qzeros = vec![0x77u8; in_dim / 128 * (out_dim / 8) * 4];
        let scales: Vec<u8> = sc.iter().flat_map(|v| v.to_le_bytes()).collect();
        let blocks = gptq_to_q4_0(&qweight, &qzeros, &scales, in_dim, out_dim).unwrap();
        let mut y = vec![0f32; in_dim * out_dim];
        dequantize(GgmlType::Q4_0, &blocks, &mut y).unwrap();
        for o in 0..out_dim {
            for i in 0..in_dim {
                let s = rustico_quant::f16_to_f32(sc[(i / 128) * out_dim + o]);
                let want = (q[i * out_dim + o] as i32 - 8) as f32 * s;
                assert_eq!(y[o * in_dim + i], want, "o {o} i {i}");
            }
        }
        // an asymmetric zero point is refused
        let mut z = qzeros.clone();
        z[0] = 0x78;
        assert!(gptq_to_q4_0(&qweight, &z, &scales, in_dim, out_dim).is_err());
    }

    #[test]
    fn mmproj_export_loads_and_encodes() {
        // Tiny 1-layer Qwen3-VL/Qwen4-VL vision checkpoint: e=8, ff=16, heads=2 (hd=4), patch=2,
        // merge=2, pos_side=2 (4 pos embeddings), proj_dim=6.
        let (e, ff, p, merge, n_pos, proj_dim) = (8usize, 16usize, 2usize, 2usize, 4usize, 6usize);
        let m = merge * merge * e;
        let shapes: Vec<(&str, Vec<usize>)> = vec![
            ("model.visual.patch_embed.proj.weight", vec![e, 3, 2, p, p]),
            ("model.visual.patch_embed.proj.bias", vec![e]),
            ("model.visual.pos_embed.weight", vec![n_pos, e]),
            ("model.visual.blocks.0.norm1.weight", vec![e]),
            ("model.visual.blocks.0.norm1.bias", vec![e]),
            ("model.visual.blocks.0.norm2.weight", vec![e]),
            ("model.visual.blocks.0.norm2.bias", vec![e]),
            ("model.visual.blocks.0.attn.qkv.weight", vec![3 * e, e]),
            ("model.visual.blocks.0.attn.qkv.bias", vec![3 * e]),
            ("model.visual.blocks.0.attn.proj.weight", vec![e, e]),
            ("model.visual.blocks.0.attn.proj.bias", vec![e]),
            ("model.visual.blocks.0.mlp.linear_fc1.weight", vec![ff, e]),
            ("model.visual.blocks.0.mlp.linear_fc1.bias", vec![ff]),
            ("model.visual.blocks.0.mlp.linear_fc2.weight", vec![e, ff]),
            ("model.visual.blocks.0.mlp.linear_fc2.bias", vec![e]),
            ("model.visual.merger.norm.weight", vec![e]),
            ("model.visual.merger.norm.bias", vec![e]),
            ("model.visual.merger.linear_fc1.weight", vec![m, m]),
            ("model.visual.merger.linear_fc1.bias", vec![m]),
            ("model.visual.merger.linear_fc2.weight", vec![proj_dim, m]),
            ("model.visual.merger.linear_fc2.bias", vec![proj_dim]),
        ];
        let refs: Vec<(&str, &[usize])> = shapes.iter().map(|(n, s)| (*n, s.as_slice())).collect();
        let (dir, st) = checkpoint(&refs);
        std::fs::write(
            dir.join("config.json"),
            format!(
                r#"{{"vision_config":{{"hidden_size":{e},"intermediate_size":{ff},"depth":1,"num_heads":2,"patch_size":{p},"spatial_merge_size":{merge},"temporal_patch_size":2,"num_position_embeddings":{n_pos},"out_hidden_size":{proj_dim},"in_channels":3,"deepstack_visual_indexes":[]}}}}"#
            ),
        )
        .unwrap();
        std::fs::write(
            dir.join("preprocessor_config.json"),
            r#"{"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}"#,
        )
        .unwrap();
        let mm_out = dir.join("mmproj-BF16.gguf");
        export_mmproj(&dir, &st, &mm_out).unwrap();

        let gf = GgufFile::open(&mm_out).unwrap();
        let cfg = rustico_vision::VisionConfig::from_header(&gf.header).unwrap();
        assert_eq!(
            (cfg.n_embd, cfg.n_ff, cfg.n_layer, cfg.n_head),
            (e, ff, 1, 2)
        );
        assert_eq!(
            (cfg.patch_size, cfg.merge, cfg.n_pos_side, cfg.proj_dim),
            (p, merge, 2, proj_dim)
        );
        let enc = rustico_vision::VisionEncoder::load(&gf, &cfg).unwrap();
        let img = rustico_vision::PreprocessedImage {
            w: p * merge,
            h: p * merge,
            data: vec![0.25f32; 3 * (p * merge) * (p * merge)],
        };
        let emb = enc.encode(&img).unwrap();
        assert_eq!(emb.len(), proj_dim);
        assert!(emb.iter().all(|v| v.is_finite()));
        std::fs::remove_dir_all(dir).ok();
    }
}
