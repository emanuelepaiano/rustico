//! `rustico convert-nemochonk`: Mistral's NemoChonk release (`consolidated-*.safetensors`,
//! `params.json`, `tekken.json`) → GGUF, without a template file.
//!
//! Tensor names, transforms, metadata and tokenizer follow llama.cpp's `conversion/nemochonk.py`
//! and `gguf-py/gguf/vocab.py` (MIT, commit 71cc0a444). The routed experts are already MXFP4 and
//! are only re-laid out; the dense weights are BF16 in the release.

use crate::quantize::encode_tensor;
use crate::safetensors::StDir;
use anyhow::{Context, Result, bail, ensure};
use rustico_gguf::writer::{GgufWriter, StreamWriter};
use rustico_gguf::{GgmlType, GgufHeader, Value, ValueType};
use rustico_model::nemochonk::NemoChonkConfig;
use serde_json::Value as Json;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

const CHAT_TEMPLATE: &str = include_str!("../assets/nemochonk.jinja");

#[derive(clap::Args)]
pub struct Args {
    /// Folder of the release (params.json, tekken.json, consolidated-*.safetensors).
    #[arg(long)]
    src: PathBuf,
    /// Output .gguf; it must not exist.
    #[arg(long)]
    out: PathBuf,
    /// Dense weights: `balanced` (Q5_K attention, Q6_K embeddings, output and feed-forward, BF16
    /// state projections) or `bf16` (nothing re-quantized).
    #[arg(long, default_value = "balanced")]
    dense: String,
    /// Worker threads (default: all).
    #[arg(long)]
    threads: Option<usize>,
    /// Extract only the MTP draft block (`mtp_layers.0.*`, ~1.7 GB) into a standalone drafter
    /// GGUF without re-converting the 50 GB base model.
    #[arg(long)]
    mtp_only: bool,
    /// Extract only the Pixtral vision encoder (`vision_encoder.*`, `patch_merger.*`,
    /// `vision_language_adapter.*`) into a standalone `mmproj` GGUF for `--mmproj`.
    #[arg(long, conflicts_with = "mtp_only")]
    vision_only: bool,
}

// ---- params.json ------------------------------------------------------------------------------

fn at<'a>(j: &'a Json, path: &str) -> Result<&'a Json> {
    path.split('.').try_fold(j, |j, k| {
        j.get(k).with_context(|| format!("params.json: no {path}"))
    })
}

fn int(j: &Json, path: &str) -> Result<u32> {
    at(j, path)?
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())
        .with_context(|| format!("params.json: {path} is not a u32"))
}

fn float(j: &Json, path: &str) -> Result<f32> {
    Ok(at(j, path)?
        .as_f64()
        .with_context(|| format!("params.json: {path} is not a number"))? as f32)
}

fn text<'a>(j: &'a Json, path: &str) -> Result<&'a str> {
    at(j, path)?
        .as_str()
        .with_context(|| format!("params.json: {path} is not a string"))
}

/// One GGUF block: a mixer and, optionally, the feed-forward that follows it. The values are the
/// indices of the two sublayers in the checkpoint.
#[derive(Debug, PartialEq)]
struct Block {
    mixer: usize,
    attention: bool,
    ffn: Option<(usize, bool)>,
}

/// `[M*][-E]?` repeated: `M` linear attention, `*` sparse attention, `-` dense FFN, `E` experts.
fn blocks(pattern: &str) -> Result<Vec<Block>> {
    let mut out: Vec<Block> = Vec::new();
    for (i, c) in pattern.chars().enumerate() {
        match c {
            'M' | '*' => out.push(Block {
                mixer: i,
                attention: c == '*',
                ffn: None,
            }),
            '-' | 'E' => match out.last_mut() {
                Some(b) if b.ffn.is_none() => b.ffn = Some((i, c == 'E')),
                _ => bail!("layer pattern {pattern}: {c} at {i} follows no mixer"),
            },
            _ => bail!("layer pattern {pattern}: unknown layer {c}"),
        }
    }
    Ok(out)
}

fn i32s(v: impl Iterator<Item = u32>) -> Value {
    Value::Array(ValueType::I32, v.map(|x| Value::I32(x as i32)).collect())
}

/// The `nemochonk.*` and `general.*` metadata.
fn hparams(p: &Json, blocks: &[Block]) -> Result<Vec<(String, Value)>> {
    ensure!(
        int(p, "gdp.num_householder")? == 3,
        "gdp.num_householder is not 3"
    );
    ensure!(
        float(p, "squared_relu_tanh_clamp_scale")? == 16.0,
        "squared_relu_tanh_clamp_scale is not 16"
    );
    let norm = match text(p, "moe.renorm_strategy")? {
        "NORMALIZED_SIGMOID" => true,
        "SIGMOID" => false,
        s => bail!("unsupported routing strategy {s}"),
    };
    let s = |v: &str| Value::String(v.into());
    let u = Value::U32;
    let (kv, ff, moe_ff) = (
        int(p, "n_kv_heads")?,
        int(p, "hidden_dim")?,
        int(p, "moe.expert_hidden_dim")?,
    );
    let mut out: Vec<(String, Value)> = vec![
        ("general.architecture".into(), s("nemochonk")),
        ("general.type".into(), s("model")),
        ("general.name".into(), s("NemoChonk-Nano-95B-A7B-Preview")),
        ("general.license".into(), s("other")),
        (
            "general.license.name".into(),
            s("mistral-5-ecosystem-open-weight-license"),
        ),
        ("general.license.link".into(), s("LICENSE.md")),
        ("general.quantization_version".into(), u(2)),
    ];
    let mut add = |k: &str, v: Value| out.push((format!("nemochonk.{k}"), v));
    add("block_count", u(blocks.len() as u32));
    add("context_length", u(int(p, "max_position_embeddings")?));
    add("embedding_length", u(int(p, "dim")?));
    add("vocab_size", u(int(p, "vocab_size")?));
    add(
        "feed_forward_length",
        i32s(blocks.iter().map(|b| {
            if matches!(b.ffn, Some((_, false))) {
                ff
            } else {
                0
            }
        })),
    );
    add("attention.head_count", u(int(p, "n_heads")?));
    add(
        "attention.head_count_kv",
        i32s(blocks.iter().map(|b| if b.attention { kv } else { 0 })),
    );
    add("rope.freq_base", Value::F32(float(p, "rope_theta")?));
    add(
        "attention.layer_norm_rms_epsilon",
        Value::F32(float(p, "norm_eps")?),
    );
    add("attention.key_length", u(int(p, "head_dim")?));
    add("attention.value_length", u(int(p, "head_dim")?));
    add("expert_count", u(int(p, "moe.num_experts")?));
    add("expert_used_count", u(int(p, "moe.num_experts_per_tok")?));
    add("expert_shared_count", u(int(p, "moe.num_shared_experts")?));
    add(
        "expert_feed_forward_length",
        i32s(blocks.iter().map(|b| {
            if matches!(b.ffn, Some((_, true))) {
                moe_ff
            } else {
                0
            }
        })),
    );
    add(
        "expert_weights_scale",
        Value::F32(float(p, "moe.routed_scale")?),
    );
    add("expert_weights_norm", Value::Bool(norm));
    add("expert_gating_func", u(2));
    add("moe_latent_size", u(int(p, "moe.expert_latent_dim")?));
    add("attention.indexer.head_count", u(int(p, "dsa.n_heads")?));
    add("attention.indexer.key_length", u(int(p, "dsa.head_dim")?));
    add("attention.indexer.top_k", u(int(p, "dsa.topk")?));
    add(
        "attention.layer_norm_epsilon",
        Value::F32(float(p, "dsa.norm_eps")?),
    );
    add("ssm.conv_kernel", u(int(p, "gdp.conv_kernel_size")?));
    add("ssm.group_count", u(int(p, "gdp.n_qk_heads")?));
    add("ssm.state_size", u(int(p, "gdp.qk_head_dim")?));
    add("ssm.time_step_rank", u(int(p, "gdp.n_v_heads")?));
    add(
        "ssm.inner_size",
        u(int(p, "gdp.n_v_heads")? * int(p, "gdp.v_head_dim")?),
    );
    add("router_bias_space", s(text(p, "moe.router_bias_space")?));
    if !at(p, "gdp.decay.lower_bound")?.is_null() {
        add(
            "ssm.decay_min",
            Value::F32(float(p, "gdp.decay.lower_bound")?),
        );
    }
    add(
        "hyper_connection.count",
        u(int(p, "residual.wide_residual.num_residuals")?),
    );
    Ok(out)
}

// ---- tekken.json ------------------------------------------------------------------------------

/// The GPT-2 byte → printable character table.
fn byte_chars() -> [char; 256] {
    let printable = |b: u32| matches!(b, 33..=126 | 161..=172 | 174..=255);
    let mut next = 256;
    std::array::from_fn(|b| {
        let b = b as u32;
        let c = if printable(b) {
            b
        } else {
            next += 1;
            next - 1
        };
        char::from_u32(c).expect("below U+0300")
    })
}

fn base64(s: &str) -> Result<Vec<u8>> {
    let (mut acc, mut bits) = (0u32, 0);
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    for c in s.bytes().take_while(|&c| c != b'=') {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => bail!("not base64: {s}"),
        };
        acc = (acc << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Ok(out)
}

/// The `tokenizer.*` metadata: byte-level BPE with the merges rebuilt from the ranks.
fn tokenizer(tekken: &Json) -> Result<Vec<(String, Value)>> {
    let chars = byte_chars();
    let show = |b: &[u8]| -> String { b.iter().map(|&b| chars[b as usize]).collect() };
    let size = at(tekken, "config.default_vocab_size")?
        .as_u64()
        .context("tekken.json: default_vocab_size")? as usize;
    let special = at(tekken, "special_tokens")?
        .as_array()
        .context("tekken.json: special_tokens")?;
    let n_plain = size
        .checked_sub(special.len())
        .context("tekken.json: more special tokens than the vocabulary")?;
    let vocab = at(tekken, "vocab")?
        .as_array()
        .context("tekken.json: vocab")?;
    ensure!(vocab.len() >= n_plain, "tekken.json: vocabulary too short");
    let bytes: Vec<Vec<u8>> = vocab[..n_plain]
        .iter()
        .enumerate()
        .map(|(i, v)| {
            ensure!(
                v["rank"].as_u64() == Some(i as u64),
                "tekken.json: rank {i}"
            );
            base64(v["token_bytes"].as_str().context("token_bytes")?)
        })
        .collect::<Result<_>>()?;

    let mut tokens = Vec::with_capacity(size);
    let mut ids = HashMap::new();
    for (i, t) in special.iter().enumerate() {
        ensure!(
            t["rank"].as_u64() == Some(i as u64),
            "tekken.json: special {i}"
        );
        let s = t["token_str"].as_str().context("token_str")?;
        ids.insert(s, i as u32);
        tokens.push(Value::String(s.into()));
    }
    tokens.extend(bytes.iter().map(|b| Value::String(show(b))));

    let ranks: HashMap<&[u8], u32> = bytes
        .iter()
        .enumerate()
        .map(|(i, b)| (b.as_slice(), i as u32))
        .collect();
    let mut merges = Vec::new();
    for t in bytes.iter().skip(256) {
        let mut pairs: Vec<(u32, u32, usize)> = (1..t.len())
            .filter_map(|j| Some((*ranks.get(&t[..j])?, *ranks.get(&t[j..])?, j)))
            .collect();
        ensure!(
            !pairs.is_empty(),
            "tekken.json: no merge builds {}",
            show(t)
        );
        pairs.sort_unstable();
        merges.extend(
            pairs
                .iter()
                .map(|&(_, _, j)| Value::String(format!("{} {}", show(&t[..j]), show(&t[j..])))),
        );
    }

    let pattern = at(tekken, "config.pattern")?
        .as_str()
        .context("tekken.json: pattern")?;
    let pre = if pattern.contains(r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))") {
        "tekken-num3"
    } else {
        "tekken"
    };
    let id = |name: &str| -> Result<u32> {
        ids.get(name)
            .copied()
            .with_context(|| format!("tekken.json: no {name}"))
    };
    let kind = |i: usize| Value::I32(if i < special.len() { 3 } else { 1 });
    let s = |v: &str| Value::String(v.into());
    Ok([
        ("tokenizer.ggml.model", s("gpt2")),
        ("tokenizer.ggml.pre", s(pre)),
        (
            "tokenizer.ggml.merges",
            Value::Array(ValueType::String, merges),
        ),
        ("tokenizer.ggml.bos_token_id", Value::U32(id("<s>")?)),
        ("tokenizer.ggml.eos_token_id", Value::U32(id("</s>")?)),
        ("tokenizer.ggml.unknown_token_id", Value::U32(id("<unk>")?)),
        ("tokenizer.ggml.padding_token_id", Value::U32(id("<pad>")?)),
        (
            "tokenizer.ggml.token_type",
            Value::Array(ValueType::I32, (0..tokens.len()).map(kind).collect()),
        ),
        (
            "tokenizer.ggml.scores",
            Value::Array(ValueType::I32, vec![Value::I32(0); tokens.len()]),
        ),
        (
            "tokenizer.ggml.tokens",
            Value::Array(ValueType::String, tokens),
        ),
        ("tokenizer.ggml.add_bos_token", Value::Bool(true)),
        ("tokenizer.ggml.add_eos_token", Value::Bool(false)),
        ("tokenizer.chat_template", s(CHAT_TEMPLATE)),
    ]
    .map(|(k, v)| (k.to_string(), v))
    .into())
}

// ---- tensors ----------------------------------------------------------------------------------

/// How a GGUF tensor is built from the checkpoint.
enum Source {
    Copy(String),
    /// `sigmoid(x) * scale`.
    Sigmoid(String, f32),
    /// `diag(1 - max_forget * sigmoid(-x))`.
    Retention(String),
    NegExp(String),
    /// Rows stored head by head, reordered to update by update.
    Updates(String),
    /// `q`, then `k` and `v` reordered by update.
    Conv(String),
    /// Every expert's `w1` or `w2`, re-laid out as ggml MXFP4 blocks.
    Experts(String, &'static str),
}

fn source(name: &str, blocks: &[Block]) -> Result<Source> {
    use Source::*;
    let plain = |s: &str| Ok(Copy(s.to_string()));
    match name {
        "token_embd.weight" => return plain("tok_embeddings.weight"),
        "output.weight" => return plain("output.weight"),
        "output_norm.weight" => return plain("norm.weight"),
        "hc_head_read.weight" => {
            return Ok(Sigmoid("wide_residual_readout.read_logit".into(), 1.0));
        }
        _ => {}
    }
    let unknown = || format!("no source for {name}");
    let (il, rest) = name
        .strip_prefix("blk.")
        .and_then(|r| r.split_once('.'))
        .with_context(unknown)?;
    let b = blocks.get(il.parse::<usize>()?).with_context(unknown)?;
    let mixer = |s: &str| format!("layers.{}.{s}", b.mixer);
    let ffn = |s: &str| -> Result<String> {
        // The release stores an expert feed-forward under its mixer's sublayer (the `E` index is
        // empty) and a dense one under its own.
        let (i, moe) = b.ffn.with_context(unknown)?;
        Ok(format!("layers.{}.{s}", if moe { b.mixer } else { i }))
    };
    let gdp = !b.attention;
    let att = |s: &str| mixer(&format!("attention.{s}"));
    Ok(match rest {
        "attn_norm.weight" => Copy(mixer("attention_norm.weight")),
        "hc_attn_read.weight" => Sigmoid(mixer("attention_connection.reader.read_logit"), 1.0),
        "hc_attn_write.weight" => Sigmoid(mixer("attention_connection.writer.write_logit"), 2.0),
        "hc_attn_mix.weight" => Retention(mixer(
            "attention_connection.writer.discount.retention_logit",
        )),
        "attn_q.weight" => Copy(att("wq.weight")),
        "attn_k.weight" if gdp => Updates(att("wk.weight")),
        "attn_k.weight" => Copy(att("wk.weight")),
        "attn_v.weight" if gdp => Updates(att("wv.weight")),
        "attn_v.weight" => Copy(att("wv.weight")),
        "attn_output.weight" => Copy(att("wo.weight")),
        "attn_gate.weight" => Copy(att("wo_gate.weight")),
        "ssm_conv1d.weight" => Conv(att("")),
        "ssm_alpha.weight" => Copy(att("w_decay.weight")),
        "ssm_beta.weight" => Updates(att("w_beta.weight")),
        "ssm_a.weight" => NegExp(att("decay.A_log")),
        "ssm_dt.bias" => Copy(att("decay.dt_bias")),
        "ssm_norm.weight" => Copy(att("o_norm.weight")),
        "indexer.attn_k.weight" => Copy(att("indexer.wk.weight")),
        "indexer.k_norm.weight" => Copy(att("indexer.k_norm.weight")),
        "indexer.k_norm.bias" => Copy(att("indexer.k_norm.bias")),
        "indexer.attn_q_b.weight" => Copy(att("indexer.wq_b.weight")),
        "indexer.q_norm.weight" => Copy(att("indexer.q_input_norm.weight")),
        "indexer.q_norm.bias" => Copy(att("indexer.q_input_norm.bias")),
        "indexer.proj.weight" => Copy(att("indexer.weights_proj.weight")),
        "ffn_norm.weight" => Copy(ffn("ffn_norm.weight")?),
        "hc_ffn_read.weight" => Sigmoid(ffn("ffn_connection.reader.read_logit")?, 1.0),
        "hc_ffn_write.weight" => Sigmoid(ffn("ffn_connection.writer.write_logit")?, 2.0),
        "hc_ffn_mix.weight" => Retention(ffn("ffn_connection.writer.discount.retention_logit")?),
        "hc_moe_read.weight" => Sigmoid(ffn("shortcut_moe_reader.read_logit")?, 1.0),
        "ffn_pre_exp_norm.weight" => Copy(ffn("shortcut_moe_pre_norm.weight")?),
        "ffn_routed_norm.weight" => Copy(ffn("routed_expert_norm.weight")?),
        "ffn_gate_inp.weight" => Copy(ffn("gate.weight")?),
        "exp_probs_b.bias" => Copy(ffn("router_biases")?),
        "ffn_latent_down.weight" => Copy(ffn("routed_expert_down_proj.weight")?),
        "ffn_latent_up.weight" => Copy(ffn("routed_expert_up_proj.weight")?),
        "ffn_up.weight" => Copy(ffn("ffn.ffn.w1.weight")?),
        "ffn_down.weight" => Copy(ffn("ffn.ffn.w2.weight")?),
        "ffn_up_shexp.weight" => Copy(ffn("shared_experts.w1.weight")?),
        "ffn_down_shexp.weight" => Copy(ffn("shared_experts.w2.weight")?),
        "ffn_up_exps.weight" => Experts(ffn("experts")?, "w1"),
        "ffn_down_exps.weight" => Experts(ffn("experts")?, "w2"),
        _ => bail!(unknown()),
    })
}

/// The type of a tensor in the output.
fn dense_type(name: &str, dims: &[u64], balanced: bool) -> GgmlType {
    let has = |s: &str| name.contains(s);
    if name.ends_with("_exps.weight") {
        GgmlType::MXFP4
    } else if dims.len() == 1
        || has(".hc_")
        || has("ffn_gate_inp")
        || has("ssm_conv1d")
        || has("indexer.proj")
    {
        GgmlType::F32
    } else if !balanced || has(".ssm_") || has(".indexer.") {
        GgmlType::BF16
    } else if has(".attn_") {
        GgmlType::Q5_K
    } else {
        GgmlType::Q6_K
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `rows` stored as `[head][update]` blocks → `[update][head]`.
fn by_update(x: &[f32], heads: usize, updates: usize) -> Result<Vec<f32>> {
    ensure!(
        x.len() % (heads * updates) == 0,
        "cannot split into updates"
    );
    let block = x.len() / (heads * updates);
    let mut out = Vec::with_capacity(x.len());
    for u in 0..updates {
        for h in 0..heads {
            out.extend_from_slice(&x[(h * updates + u) * block..][..block]);
        }
    }
    Ok(out)
}

/// One row group of MXFP4: the release packs values `2i` and `2i+1` in the low and high nibble of
/// byte `i`; ggml wants values `j` and `j+16` in byte `j`, after the block's scale byte.
fn mxfp4_block(packed: &[u8], scale: u8, out: &mut Vec<u8>) {
    let value = |i: usize| (packed[i / 2] >> (4 * (i % 2))) & 0x0f;
    out.push(scale);
    out.extend((0..16).map(|j| value(j) | (value(j + 16) << 4)));
}

/// The stacked expert tensor: `dims` is `[cols, rows, n_expert]`.
fn experts(st: &StDir, prefix: &str, proj: &str, dims: &[u64]) -> Result<Vec<u8>> {
    let (cols, rows, n) = (dims[0] as usize, dims[1] as usize, dims[2] as usize);
    ensure!(cols % 32 == 0, "expert rows of {cols} values");
    let blocks = rows * (cols / 32);
    let mut out = Vec::with_capacity(n * blocks * 17);
    for e in 0..n {
        let get = |suffix: &str, width: usize| -> Result<&[u8]> {
            let name = format!("{prefix}.{e}.{proj}.{suffix}");
            let t = st.get(&name).with_context(|| format!("missing {name}"))?;
            ensure!(
                t.dtype == "U8" && t.shape == [rows as u64, width as u64],
                "{name}: {} {:?}, expected U8 [{rows}, {width}]",
                t.dtype,
                t.shape
            );
            Ok(st.bytes(t))
        };
        let packed = get("weight", cols / 2)?;
        let scale = get("weight_scale", cols / 32)?;
        for (p, &s) in packed.chunks_exact(16).zip(scale) {
            mxfp4_block(p, s, &mut out);
        }
    }
    Ok(out)
}

/// A dense tensor as f32 with the shape of the GGUF one.
fn values(st: &StDir, src: &Source, dims: &[u64], p: &Json) -> Result<Vec<f32>> {
    let heads = int(p, "gdp.n_qk_heads")? as usize;
    let updates = int(p, "gdp.num_householder")? as usize;
    let out = match src {
        Source::Copy(n) => st.f32(n)?,
        Source::Sigmoid(n, k) => st.f32(n)?.iter().map(|&x| sigmoid(x) * k).collect(),
        Source::Retention(n) => {
            let forget = float(p, "residual.wide_residual.retention.max_forget")?;
            let x = st.f32(n)?;
            let mut m = vec![0.0; x.len() * x.len()];
            for (i, &v) in x.iter().enumerate() {
                m[i * x.len() + i] = 1.0 - forget * sigmoid(-v);
            }
            m
        }
        Source::NegExp(n) => st.f32(n)?.iter().map(|&x| -x.exp()).collect(),
        Source::Updates(n) => by_update(&st.f32(n)?, heads, updates)?,
        Source::Conv(prefix) => {
            let mut x = st.f32(&format!("{prefix}q_conv1d.weight"))?;
            for part in ["k", "v"] {
                let y = st.f32(&format!("{prefix}{part}_conv1d.weight"))?;
                x.extend(by_update(&y, heads, updates)?);
            }
            x
        }
        Source::Experts(..) => bail!("experts are not dense"),
    };
    let want: u64 = dims.iter().product();
    ensure!(
        out.len() as u64 == want,
        "{} values, expected {dims:?}",
        out.len()
    );
    Ok(out)
}

fn json(path: &Path) -> Result<Json> {
    let text = std::fs::read(path).with_context(|| path.display().to_string())?;
    serde_json::from_slice(&text).with_context(|| path.display().to_string())
}

pub fn run(a: &Args) -> Result<()> {
    let balanced = match a.dense.as_str() {
        "balanced" => true,
        "bf16" => false,
        o => bail!("--dense {o}: balanced or bf16"),
    };
    let threads = a
        .threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    ensure!(!a.out.exists(), "{} already exists", a.out.display());
    if a.mtp_only {
        return run_mtp_only(a, balanced, threads);
    }
    if a.vision_only {
        return run_vision_only(a, threads);
    }
    let p = json(&a.src.join("params.json"))?;
    let blocks = blocks(text(&p, "hybrid_layer_pattern")?)?;
    let mut kv = hparams(&p, &blocks)?;
    kv.push((
        "general.file_type".into(),
        Value::U32(if balanced { 17 } else { 32 }),
    ));
    kv.extend(tokenizer(&json(&a.src.join("tekken.json"))?)?);

    // Building the configuration from the metadata just written checks it and yields every
    // tensor of the file.
    let mut probe = GgufWriter::new();
    for (k, v) in kv.iter().filter(|(k, _)| !k.starts_with("tokenizer.")) {
        probe.add_kv(k.clone(), v.clone());
    }
    let bytes = probe.to_bytes();
    let cfg = NemoChonkConfig::from_header(&GgufHeader::parse(&bytes, bytes.len() as u64)?)?;
    let plan: Vec<(String, Vec<u64>, GgmlType)> = cfg
        .tensor_shapes()
        .into_iter()
        .map(|(name, dims)| {
            let ty = dense_type(&name, &dims, balanced);
            (name, dims, ty)
        })
        .collect();

    let st = StDir::open(&a.src, false)?;
    let file = std::io::BufWriter::with_capacity(
        8 << 20,
        std::fs::File::create_new(&a.out).with_context(|| a.out.display().to_string())?,
    );
    let mut w = StreamWriter::new(file, &kv, &plan)?;
    let t0 = std::time::Instant::now();
    let mut written = 0u64;
    for (i, (name, dims, ty)) in plan.iter().enumerate() {
        let data = match source(name, &blocks)? {
            Source::Experts(prefix, proj) => experts(&st, &prefix, proj, dims)?,
            src => encode_tensor(
                *ty,
                &values(&st, &src, dims, &p).with_context(|| name.clone())?,
                threads,
            )?,
        };
        written += data.len() as u64;
        w.write_tensor(&data)?;
        if *ty == GgmlType::MXFP4 || i % 50 == 0 || i + 1 == plan.len() {
            eprintln!(
                "{}/{} {name} → {ty}  ({:.1} GB, {:.0}s)",
                i + 1,
                plan.len(),
                written as f64 / 1e9,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    w.finish()?;
    println!(
        "wrote {} ({:.2} GB, {} tensors)",
        a.out.display(),
        written as f64 / 1e9,
        plan.len()
    );
    Ok(())
}

fn run_vision_only(a: &Args, threads: usize) -> Result<()> {
    let p = json(&a.src.join("params.json"))?;
    let proj_dim = int(&p, "dim")? as u64;
    let ve = int(&p, "vision_encoder.hidden_size")? as u64;
    let vff = int(&p, "vision_encoder.intermediate_size")? as u64;
    let nl = int(&p, "vision_encoder.num_hidden_layers")? as u64;
    let nh = int(&p, "vision_encoder.num_attention_heads")? as u64;
    let ps = int(&p, "vision_encoder.patch_size")? as u64;
    let merge = int(&p, "vision_encoder.spatial_merge_size")? as u64;
    let m = merge * merge * ve;

    let mut specs: Vec<(String, Source, Vec<u64>, GgmlType)> = Vec::with_capacity(280);
    specs.push((
        "v.patch_embd.weight".into(),
        Source::Copy("vision_encoder.patch_conv.weight".into()),
        vec![ps, ps, 3, ve],
        GgmlType::BF16,
    ));
    specs.push((
        "v.pre_ln.weight".into(),
        Source::Copy("vision_encoder.ln_pre.weight".into()),
        vec![ve],
        GgmlType::F32,
    ));
    for i in 0..nl {
        let pre = format!("vision_encoder.transformer.layers.{i}");
        specs.push((
            format!("v.blk.{i}.ln1.weight"),
            Source::Copy(format!("{pre}.attention_norm.weight")),
            vec![ve],
            GgmlType::F32,
        ));
        for (gguf, hf) in [
            ("attn_q", "wq"),
            ("attn_k", "wk"),
            ("attn_v", "wv"),
            ("attn_out", "wo"),
        ] {
            specs.push((
                format!("v.blk.{i}.{gguf}.weight"),
                Source::Copy(format!("{pre}.attention.{hf}.weight")),
                vec![ve, ve],
                GgmlType::BF16,
            ));
        }
        specs.push((
            format!("v.blk.{i}.ln2.weight"),
            Source::Copy(format!("{pre}.ffn_norm.weight")),
            vec![ve],
            GgmlType::F32,
        ));
        specs.push((
            format!("v.blk.{i}.ffn_gate.weight"),
            Source::Copy(format!("{pre}.feed_forward.w1.weight")),
            vec![ve, vff],
            GgmlType::BF16,
        ));
        specs.push((
            format!("v.blk.{i}.ffn_down.weight"),
            Source::Copy(format!("{pre}.feed_forward.w2.weight")),
            vec![vff, ve],
            GgmlType::BF16,
        ));
        specs.push((
            format!("v.blk.{i}.ffn_up.weight"),
            Source::Copy(format!("{pre}.feed_forward.w3.weight")),
            vec![ve, vff],
            GgmlType::BF16,
        ));
    }
    specs.push((
        "mm.input_norm.weight".into(),
        Source::Copy("pre_mm_projector_norm.weight".into()),
        vec![ve],
        GgmlType::F32,
    ));
    specs.push((
        "mm.patch_merger.weight".into(),
        Source::Copy("patch_merger.merging_layer.weight".into()),
        vec![m, ve],
        GgmlType::BF16,
    ));
    specs.push((
        "mm.1.weight".into(),
        Source::Copy("vision_language_adapter.w_in.weight".into()),
        vec![ve, proj_dim],
        GgmlType::BF16,
    ));
    specs.push((
        "mm.2.weight".into(),
        Source::Copy("vision_language_adapter.w_out.weight".into()),
        vec![proj_dim, proj_dim],
        GgmlType::BF16,
    ));

    let kv: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("clip".into())),
        ("general.type".into(), Value::String("mmproj".into())),
        (
            "clip.projector_type".into(),
            Value::String("pixtral".into()),
        ),
        ("clip.vision.embedding_length".into(), Value::U32(ve as u32)),
        (
            "clip.vision.feed_forward_length".into(),
            Value::U32(vff as u32),
        ),
        ("clip.vision.block_count".into(), Value::U32(nl as u32)),
        (
            "clip.vision.attention.head_count".into(),
            Value::U32(nh as u32),
        ),
        ("clip.vision.patch_size".into(), Value::U32(ps as u32)),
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
            Value::F32(1e-5),
        ),
        (
            "clip.vision.image_mean".into(),
            Value::Array(
                rustico_gguf::ValueType::F32,
                vec![
                    Value::F32(0.481_454_66),
                    Value::F32(0.457_827_5),
                    Value::F32(0.408_210_73),
                ],
            ),
        ),
        (
            "clip.vision.image_std".into(),
            Value::Array(
                rustico_gguf::ValueType::F32,
                vec![
                    Value::F32(0.268_629_54),
                    Value::F32(0.261_302_6),
                    Value::F32(0.275_777_1),
                ],
            ),
        ),
    ];

    let plan: Vec<(String, Vec<u64>, GgmlType)> = specs
        .iter()
        .map(|(name, _, dims, ty)| (name.clone(), dims.clone(), *ty))
        .collect();

    let st = StDir::open(&a.src, false)?;
    let file = std::io::BufWriter::with_capacity(
        8 << 20,
        std::fs::File::create_new(&a.out).with_context(|| a.out.display().to_string())?,
    );
    let mut w = StreamWriter::new(file, &kv, &plan)?;
    let t0 = std::time::Instant::now();
    let mut written = 0u64;
    for (i, (name, src, dims, ty)) in specs.iter().enumerate() {
        let mut vals = values(&st, src, dims, &p).with_context(|| name.clone())?;
        if name == "mm.patch_merger.weight" {
            // PyTorch Pixtral `nn.Unfold(kernel=merge, stride=merge)` produces channel-major
            // `[c * m2 + s]` columns; `rustico-vision` (and llama.cpp mmproj) feeds patch-major
            // `[s * ve + c]` columns. Permute each output row of length `m2 * ve`.
            let m2 = (merge * merge) as usize;
            let ve_u = ve as usize;
            let cols = m2 * ve_u;
            let mut perm = vec![0.0f32; vals.len()];
            for (src_row, dst_row) in vals.chunks_exact(cols).zip(perm.chunks_exact_mut(cols)) {
                for s in 0..m2 {
                    for c in 0..ve_u {
                        dst_row[s * ve_u + c] = src_row[c * m2 + s];
                    }
                }
            }
            vals = perm;
        }
        let data = encode_tensor(*ty, &vals, threads)?;
        written += data.len() as u64;
        w.write_tensor(&data)?;
        if (i + 1) % 30 == 0 || i + 1 == plan.len() {
            eprintln!(
                "{}/{} {name} → {ty}  ({:.2} GB, {:.1}s)",
                i + 1,
                plan.len(),
                written as f64 / 1e9,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    w.finish()?;
    println!(
        "wrote {} ({:.2} GB, {} tensors)",
        a.out.display(),
        written as f64 / 1e9,
        plan.len()
    );
    Ok(())
}

fn run_mtp_only(a: &Args, balanced: bool, threads: usize) -> Result<()> {
    let p = json(&a.src.join("params.json"))?;
    let e = int(&p, "dim")? as u64;
    let hd = int(&p, "head_dim")? as u64;
    let nh = int(&p, "n_heads")? as u64;
    let nkv = int(&p, "n_kv_heads")? as u64;
    let ih = int(&p, "dsa.n_heads")? as u64;
    let id = int(&p, "dsa.head_dim")? as u64;
    let ne = int(&p, "moe.num_experts")? as u64;
    let lat = int(&p, "moe.expert_latent_dim")? as u64;
    let mff = int(&p, "moe.expert_hidden_dim")? as u64;

    let specs: Vec<(&str, Source, Vec<u64>)> = vec![
        (
            "mtp.norm_e.weight",
            Source::Copy("mtp_norm_e.weight".into()),
            vec![e],
        ),
        (
            "mtp.norm_h.weight",
            Source::Copy("mtp_norm_h.weight".into()),
            vec![e],
        ),
        (
            "mtp.linear.weight",
            Source::Copy("mtp_linear.weight".into()),
            vec![2 * e, e],
        ),
        (
            "mtp.norm.weight",
            Source::Copy("mtp_norm.weight".into()),
            vec![e],
        ),
        (
            "mtp.attn_norm.weight",
            Source::Copy("mtp_layers.0.attention_norm.weight".into()),
            vec![e],
        ),
        (
            "mtp.attn_q.weight",
            Source::Copy("mtp_layers.0.attention.wq.weight".into()),
            vec![e, nh * hd],
        ),
        (
            "mtp.attn_k.weight",
            Source::Copy("mtp_layers.0.attention.wk.weight".into()),
            vec![e, nkv * hd],
        ),
        (
            "mtp.attn_v.weight",
            Source::Copy("mtp_layers.0.attention.wv.weight".into()),
            vec![e, nkv * hd],
        ),
        (
            "mtp.attn_output.weight",
            Source::Copy("mtp_layers.0.attention.wo.weight".into()),
            vec![nh * hd, e],
        ),
        (
            "mtp.indexer.attn_k.weight",
            Source::Copy("mtp_layers.0.attention.indexer.wk.weight".into()),
            vec![e, id],
        ),
        (
            "mtp.indexer.k_norm.weight",
            Source::Copy("mtp_layers.0.attention.indexer.k_norm.weight".into()),
            vec![id],
        ),
        (
            "mtp.indexer.k_norm.bias",
            Source::Copy("mtp_layers.0.attention.indexer.k_norm.bias".into()),
            vec![id],
        ),
        (
            "mtp.indexer.attn_q_b.weight",
            Source::Copy("mtp_layers.0.attention.indexer.wq_b.weight".into()),
            vec![e, ih * id],
        ),
        (
            "mtp.indexer.q_norm.weight",
            Source::Copy("mtp_layers.0.attention.indexer.q_input_norm.weight".into()),
            vec![e],
        ),
        (
            "mtp.indexer.q_norm.bias",
            Source::Copy("mtp_layers.0.attention.indexer.q_input_norm.bias".into()),
            vec![e],
        ),
        (
            "mtp.indexer.proj.weight",
            Source::Copy("mtp_layers.0.attention.indexer.weights_proj.weight".into()),
            vec![e, ih],
        ),
        (
            "mtp.ffn_norm.weight",
            Source::Copy("mtp_layers.0.ffn_norm.weight".into()),
            vec![e],
        ),
        (
            "mtp.ffn_pre_exp_norm.weight",
            Source::Copy("mtp_layers.0.shortcut_moe_pre_norm.weight".into()),
            vec![e],
        ),
        (
            "mtp.ffn_routed_norm.weight",
            Source::Copy("mtp_layers.0.routed_expert_norm.weight".into()),
            vec![lat],
        ),
        (
            "mtp.ffn_gate_inp.weight",
            Source::Copy("mtp_layers.0.gate.weight".into()),
            vec![e, ne],
        ),
        (
            "mtp.exp_probs_b.bias",
            Source::Copy("mtp_layers.0.router_biases".into()),
            vec![ne],
        ),
        (
            "mtp.ffn_latent_down.weight",
            Source::Copy("mtp_layers.0.routed_expert_down_proj.weight".into()),
            vec![e, lat],
        ),
        (
            "mtp.ffn_latent_up.weight",
            Source::Copy("mtp_layers.0.routed_expert_up_proj.weight".into()),
            vec![lat, e],
        ),
        (
            "mtp.ffn_up_shexp.weight",
            Source::Copy("mtp_layers.0.shared_experts.w1.weight".into()),
            vec![e, mff],
        ),
        (
            "mtp.ffn_down_shexp.weight",
            Source::Copy("mtp_layers.0.shared_experts.w2.weight".into()),
            vec![mff, e],
        ),
        (
            "mtp.ffn_up_exps.weight",
            Source::Experts("mtp_layers.0.experts".into(), "w1"),
            vec![lat, mff, ne],
        ),
        (
            "mtp.ffn_down_exps.weight",
            Source::Experts("mtp_layers.0.experts".into(), "w2"),
            vec![mff, lat, ne],
        ),
    ];

    let kv: Vec<(String, Value)> = vec![
        (
            "general.architecture".into(),
            Value::String("nemochonk_mtp".into()),
        ),
        (
            "general.file_type".into(),
            Value::U32(if balanced { 17 } else { 32 }),
        ),
        ("nemochonk.embedding_length".into(), Value::U32(e as u32)),
        ("nemochonk.expert_count".into(), Value::U32(ne as u32)),
    ];
    let plan: Vec<(String, Vec<u64>, GgmlType)> = specs
        .iter()
        .map(|(name, _, dims)| {
            (
                (*name).to_owned(),
                dims.clone(),
                dense_type(name, dims, balanced),
            )
        })
        .collect();

    let st = StDir::open(&a.src, false)?;
    let file = std::io::BufWriter::with_capacity(
        8 << 20,
        std::fs::File::create_new(&a.out).with_context(|| a.out.display().to_string())?,
    );
    let mut w = StreamWriter::new(file, &kv, &plan)?;
    let t0 = std::time::Instant::now();
    let mut written = 0u64;
    for (i, ((name, src, dims), (_, _, ty))) in specs.iter().zip(&plan).enumerate() {
        let data = match src {
            Source::Experts(prefix, proj) => experts(&st, prefix, proj, dims)?,
            src => encode_tensor(
                *ty,
                &values(&st, src, dims, &p).with_context(|| (*name).to_owned())?,
                threads,
            )?,
        };
        written += data.len() as u64;
        w.write_tensor(&data)?;
        eprintln!(
            "{}/{} {name} → {ty}  ({:.2} GB, {:.1}s)",
            i + 1,
            plan.len(),
            written as f64 / 1e9,
            t0.elapsed().as_secs_f64()
        );
    }
    w.finish()?;
    println!(
        "wrote {} ({:.2} GB, {} tensors)",
        a.out.display(),
        written as f64 / 1e9,
        plan.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pattern_splits_into_blocks() {
        let b = blocks("M-M*E").unwrap();
        assert_eq!(b.len(), 3);
        assert_eq!((b[1].mixer, b[1].ffn), (2, None));
        assert_eq!((b[2].attention, b[2].ffn), (true, Some((4, true))));
        assert!(blocks("EM").is_err());
        assert!(blocks("MEE").is_err());
    }

    /// Re-laid out blocks must dequantize to the values the release's packing describes.
    #[test]
    fn mxfp4_keeps_every_value_in_place() {
        // value i = i % 8, stored as (2i, 2i+1) pairs.
        let packed: Vec<u8> = (0..16u8)
            .map(|k| (2 * k % 8) | (((2 * k + 1) % 8) << 4))
            .collect();
        let mut block = Vec::new();
        mxfp4_block(&packed, 128, &mut block);
        let mut y = [0.0; 32];
        rustico_quant::dequantize(GgmlType::MXFP4, &block, &mut y).unwrap();
        let table = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0];
        for (i, v) in y.iter().enumerate() {
            assert_eq!(*v, table[i % 8], "value {i}");
        }
    }

    #[test]
    fn base64_and_byte_table() {
        assert_eq!(base64("AA==").unwrap(), [0]);
        assert_eq!(base64("5aKX5Yqg").unwrap(), "増加".as_bytes());
        let c = byte_chars();
        assert_eq!((c[b' ' as usize], c[b'a' as usize]), ('Ġ', 'a'));
    }

    #[test]
    fn updates_are_moved_outermost() {
        // 2 heads × 3 updates, one row each.
        let x = [0.0, 1.0, 2.0, 10.0, 11.0, 12.0];
        assert_eq!(
            by_update(&x, 2, 3).unwrap(),
            [0.0, 10.0, 1.0, 11.0, 2.0, 12.0]
        );
    }
}
