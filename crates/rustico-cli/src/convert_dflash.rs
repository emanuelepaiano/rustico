//! `rustico convert-dflash`: a DFlash 2 block drafter (Hugging Face folder: `config.json` and
//! `model.safetensors`, or shards with `model.safetensors.index.json`) to one GGUF file
//! (D-046, `docs/piano-b-line.md` F2). The engine reads only GGUF, so the drafter is converted once.
//!
//! - The config is checked as B-Line's loader checks it (`src/arch/common/dflash.cpp`,
//!   `DFlashConfig::load`): only `DFlash2DraftModel`, and every key that would change the
//!   arithmetic (sink bias, Gemma norm, softcapping, …) must be at its neutral value, so a future
//!   config cannot change the maths unnoticed.
//! - Every tensor of the file must be a known one (names from B-Line's `tools/probe/qwen35_dflash.cpp`),
//!   with the shape the config implies; an unknown tensor is an error.
//! - `--type bf16` copies the weights as stored; `--type q8_0` quantizes the 2-D projections to Q8_0
//!   (ggml's `quantize_row_q8_0`: f16 scale `amax / 127`, values rounded half to even) and keeps norms,
//!   conv base kernels and the selector's codebooks as stored.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use rustico_gguf::writer::GgufWriter;
use rustico_gguf::{GgmlType, Value};
use serde_json::Value as Json;

#[derive(clap::Args)]
pub struct Args {
    /// The drafter's folder (config.json + model.safetensors or shards).
    #[arg(long)]
    src: PathBuf,
    /// Output .gguf file.
    #[arg(long)]
    out: PathBuf,
    /// Type of the 2-D projections: bf16 (as stored) or q8_0.
    #[arg(long = "type", default_value = "bf16")]
    ty: String,
}

/// What the converter needs from `config.json`, after the checks.
#[derive(Debug, Clone, PartialEq)]
pub struct DflashConfig {
    pub hidden: usize,
    pub layers: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub vocab: usize,
    pub max_positions: u64,
    pub eps: f64,
    pub window: usize,
    pub causal: bool,
    pub rope_theta: f64,
    pub block: usize,
    pub target_layers: Vec<i64>,
    pub mask_token: u64,
    pub conv_taps: usize,
    pub conv_group: usize,
    pub sel_rank: usize,
    pub sel_topk: usize,
}

fn int(v: &Json, k: &str) -> Result<i64> {
    v.get(k)
        .and_then(Json::as_i64)
        .with_context(|| format!("config: `{k}` missing or not an integer"))
}

fn uint(v: &Json, k: &str) -> Result<usize> {
    let x = int(v, k)?;
    ensure!(x > 0, "config: `{k}` = {x}, expected > 0");
    Ok(x as usize)
}

fn num(v: &Json, k: &str) -> Result<f64> {
    v.get(k)
        .and_then(Json::as_f64)
        .with_context(|| format!("config: `{k}` missing or not a number"))
}

/// `k` absent, null, or equal to its neutral value (`ok`).
fn neutral(v: &Json, k: &str, ok: impl Fn(&Json) -> bool, what: &str) -> Result<()> {
    match v.get(k) {
        None | Some(Json::Null) => Ok(()),
        Some(x) if ok(x) => Ok(()),
        Some(x) => bail!("config: `{k}` = {x}: {what} is not implemented"),
    }
}

/// Parses and checks `config.json` (B-Line's `DFlashConfig::load`, DFlash 2 kind).
pub fn parse_config(t: &Json) -> Result<DflashConfig> {
    let archs: Vec<&str> = t
        .get("architectures")
        .and_then(Json::as_array)
        .map(|a| a.iter().filter_map(Json::as_str).collect())
        .unwrap_or_default();
    ensure!(
        archs.contains(&"DFlash2DraftModel"),
        "config: architectures {archs:?} do not name DFlash2DraftModel (other drafters are not supported)"
    );
    let f = |x: &Json| x.as_bool() == Some(false);
    let one = |x: &Json| x.as_f64() == Some(1.0);
    let rope = t
        .get("rope_parameters")
        .context("config: `rope_parameters` missing")?;
    ensure!(
        rope.get("rope_type")
            .and_then(Json::as_str)
            .unwrap_or("default")
            == "default",
        "config: rope_type other than default is not implemented"
    );
    neutral(t, "partial_rotary_factor", one, "partial rotary")?;
    neutral(rope, "partial_rotary_factor", one, "partial rotary")?;
    neutral(rope, "use_fope", f, "use_fope")?;
    for k in ["rope_is_neox_style", "is_neox_style"] {
        neutral(t, k, |x| x.as_bool() == Some(true), "interleaved rotary")?;
    }
    neutral(t, "attention_bias", f, "attention bias")?;
    ensure!(
        t.get("hidden_act").and_then(Json::as_str).unwrap_or("silu") == "silu",
        "config: hidden_act other than silu"
    );
    let types = t
        .get("layer_types")
        .and_then(Json::as_array)
        .context("config: `layer_types` missing")?;
    ensure!(
        types
            .iter()
            .all(|x| x.as_str() == Some("sliding_attention")),
        "config: every layer_types entry must be sliding_attention"
    );
    let d = t
        .get("dflash_config")
        .context("config: `dflash_config` missing")?;
    neutral(d, "attention_sink_bias", f, "attention_sink_bias")?;
    neutral(t, "attention_sink_bias", f, "attention_sink_bias")?;
    neutral(t, "use_gemma_norm", f, "use_gemma_norm")?;
    neutral(
        d,
        "attention_mode",
        |x| x.as_str() == Some("gqa"),
        "attention_mode other than gqa",
    )?;
    neutral(d, "projector_type", |_| false, "projector_type")?;
    neutral(d, "attention_value_scale", one, "attention_value_scale")?;
    neutral(d, "output_multiplier", one, "output_multiplier != 1")?;
    neutral(t, "output_multiplier", one, "output_multiplier != 1")?;
    neutral(
        d,
        "final_logit_softcapping",
        |x| x.as_f64().is_some_and(|v| v <= 0.0),
        "final_logit_softcapping",
    )?;
    neutral(
        d,
        "input_embedding_scale",
        one,
        "input_embedding_scale != 1",
    )?;
    let block = uint(d, "block_size")?;
    if let Some(b) = t.get("block_size").filter(|b| !b.is_null()) {
        ensure!(
            b.as_u64() == Some(block as u64),
            "config: block_size and dflash_config.block_size differ"
        );
    }
    let c = DflashConfig {
        hidden: uint(t, "hidden_size")?,
        layers: uint(t, "num_hidden_layers")?,
        q_heads: uint(t, "num_attention_heads")?,
        kv_heads: uint(t, "num_key_value_heads")?,
        head_dim: uint(t, "head_dim")?,
        inter: uint(t, "intermediate_size")?,
        vocab: uint(t, "vocab_size")?,
        max_positions: uint(t, "max_position_embeddings")? as u64,
        eps: num(t, "rms_norm_eps")?,
        window: uint(t, "sliding_window")?,
        causal: t
            .get("is_causal")
            .and_then(Json::as_bool)
            .context("config: `is_causal` missing")?,
        rope_theta: num(rope, "rope_theta")?,
        block,
        target_layers: d
            .get("target_layer_ids")
            .and_then(Json::as_array)
            .context("config: `dflash_config.target_layer_ids` missing")?
            .iter()
            .map(|x| {
                x.as_i64()
                    .context("config: a target layer id is not an integer")
            })
            .collect::<Result<_>>()?,
        mask_token: uint(d, "mask_token_id")? as u64,
        conv_taps: uint(d, "conv_kernel_size")?,
        conv_group: uint(d, "conv_group_size")?,
        sel_rank: uint(d, "selector_rank")?,
        sel_topk: uint(d, "selector_top_k")?,
    };
    ensure!(
        types.len() == c.layers,
        "config: {} layer_types for {} layers",
        types.len(),
        c.layers
    );
    ensure!(!c.target_layers.is_empty(), "config: no target layers");
    ensure!(c.conv_taps == 2, "config: conv_kernel_size 2 expected");
    ensure!(
        c.sel_rank % 16 == 0,
        "config: selector_rank a multiple of 16"
    );
    ensure!(
        c.hidden % c.conv_group == 0,
        "config: hidden a multiple of conv_group_size"
    );
    ensure!(
        c.q_heads % c.kv_heads == 0,
        "config: q heads a multiple of kv heads"
    );
    Ok(c)
}

/// One tensor of a safetensors file: dtype, shape (row-major, outermost first) and bytes.
pub struct StTensor<'a> {
    pub dtype: String,
    pub shape: Vec<u64>,
    pub data: &'a [u8],
}

/// Parses a safetensors file held in memory (8-byte header length, JSON header, data).
pub fn parse_safetensors(bytes: &[u8]) -> Result<BTreeMap<String, StTensor<'_>>> {
    ensure!(bytes.len() >= 8, "safetensors: file too short");
    let n = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes")) as usize;
    ensure!(8 + n <= bytes.len(), "safetensors: header past the end");
    let head: Json = serde_json::from_slice(&bytes[8..8 + n]).context("safetensors: header")?;
    let data = &bytes[8 + n..];
    let mut out = BTreeMap::new();
    for (name, v) in head
        .as_object()
        .context("safetensors: header not an object")?
    {
        if name == "__metadata__" {
            continue;
        }
        let dtype = v
            .get("dtype")
            .and_then(Json::as_str)
            .with_context(|| format!("safetensors: {name} dtype"))?
            .to_string();
        let shape: Vec<u64> = v
            .get("shape")
            .and_then(Json::as_array)
            .with_context(|| format!("safetensors: {name} shape"))?
            .iter()
            .map(|x| x.as_u64().context("safetensors: shape entry"))
            .collect::<Result<_>>()?;
        let off = v
            .get("data_offsets")
            .and_then(Json::as_array)
            .with_context(|| format!("safetensors: {name} data_offsets"))?;
        let (a, b) = (
            off.first().and_then(Json::as_u64).unwrap_or(u64::MAX) as usize,
            off.get(1).and_then(Json::as_u64).unwrap_or(0) as usize,
        );
        ensure!(
            a <= b && b <= data.len(),
            "safetensors: {name} offsets out of range"
        );
        let elem = match dtype.as_str() {
            "BF16" | "F16" => 2,
            "F32" => 4,
            d => bail!("safetensors: {name} has dtype {d} (BF16, F16 or F32 expected)"),
        };
        let count: u64 = shape.iter().product();
        ensure!(
            (b - a) as u64 == count * elem,
            "safetensors: {name} holds {} bytes for shape {shape:?}",
            b - a
        );
        out.insert(
            name.clone(),
            StTensor {
                dtype,
                shape,
                data: &data[a..b],
            },
        );
    }
    Ok(out)
}

/// How a known source tensor is stored in the GGUF file.
struct Known {
    gguf: String,
    shape: Option<Vec<u64>>, // expected source shape (None: not checked, e.g. conv base kernels)
    project: bool,           // a 2-D projection (quantized by --type q8_0)
}

/// Every tensor the drafter has, with its GGUF name and expected shape.
fn known(c: &DflashConfig) -> BTreeMap<String, Known> {
    let (h, d) = (c.hidden as u64, c.head_dim as u64);
    let (q, kv, i) = (c.q_heads as u64 * d, c.kv_heads as u64 * d, c.inter as u64);
    let conv = (2 * c.conv_taps * c.hidden / c.conv_group) as u64;
    let mut m = BTreeMap::new();
    let mut add = |src: String, gguf: String, shape: Option<Vec<u64>>, project: bool| {
        m.insert(
            src,
            Known {
                gguf,
                shape,
                project,
            },
        );
    };
    let t = c.target_layers.len() as u64;
    add(
        "fc.weight".into(),
        "fc.weight".into(),
        Some(vec![h, t * h]),
        true,
    );
    add(
        "hidden_norm.weight".into(),
        "hidden_norm.weight".into(),
        Some(vec![h]),
        false,
    );
    add(
        "norm.weight".into(),
        "output_norm.weight".into(),
        Some(vec![h]),
        false,
    );
    let r = c.sel_rank as u64;
    add(
        "candidate_selector.hidden_projection.weight".into(),
        "selector.proj.weight".into(),
        Some(vec![r, h]),
        true,
    );
    let v = c.vocab as u64;
    for (s, g) in [
        ("predecessor_codebook", "selector.pred_codebook"),
        ("successor_codebook", "selector.succ_codebook"),
    ] {
        add(
            format!("candidate_selector.{s}"),
            g.into(),
            Some(vec![v, r]),
            false,
        );
    }
    for l in 0..c.layers {
        let (p, b) = (format!("layers.{l}."), format!("blk.{l}."));
        let mut lay = |s: &str, g: &str, shape: Option<Vec<u64>>, project: bool| {
            add(format!("{p}{s}"), format!("{b}{g}"), shape, project)
        };
        lay(
            "input_layernorm.weight",
            "attn_norm.weight",
            Some(vec![h]),
            false,
        );
        lay(
            "post_attention_layernorm.weight",
            "ffn_norm.weight",
            Some(vec![h]),
            false,
        );
        lay(
            "self_attn.q_norm.weight",
            "attn_q_norm.weight",
            Some(vec![d]),
            false,
        );
        lay(
            "self_attn.k_norm.weight",
            "attn_k_norm.weight",
            Some(vec![d]),
            false,
        );
        lay(
            "self_attn.q_proj.weight",
            "attn_q.weight",
            Some(vec![q, h]),
            true,
        );
        lay(
            "self_attn.k_proj.weight",
            "attn_k.weight",
            Some(vec![kv, h]),
            true,
        );
        lay(
            "self_attn.v_proj.weight",
            "attn_v.weight",
            Some(vec![kv, h]),
            true,
        );
        lay(
            "self_attn.o_proj.weight",
            "attn_output.weight",
            Some(vec![h, q]),
            true,
        );
        lay(
            "mlp.gate_proj.weight",
            "ffn_gate.weight",
            Some(vec![i, h]),
            true,
        );
        lay(
            "mlp.up_proj.weight",
            "ffn_up.weight",
            Some(vec![i, h]),
            true,
        );
        lay(
            "mlp.down_proj.weight",
            "ffn_down.weight",
            Some(vec![h, i]),
            true,
        );
        lay(
            "attention_conv.kernel_projection.weight",
            "attn_conv_proj.weight",
            Some(vec![conv, h]),
            true,
        );
        lay("attention_conv.base_kernel", "attn_conv_base", None, false);
        lay(
            "mlp_conv.kernel_projection.weight",
            "ffn_conv_proj.weight",
            Some(vec![conv, h]),
            true,
        );
        lay("mlp_conv.base_kernel", "ffn_conv_base", None, false);
    }
    m
}

/// Q8_0 blocks of 32 values of `x` (ggml's `quantize_row_q8_0`, the AVX path's rounding).
pub fn quantize_q8_0(x: &[f32]) -> Vec<u8> {
    use rustico_cpu::reference::ggml_round::f32_to_f16;
    let mut out = Vec::with_capacity(x.len() / 32 * 34);
    for b in x.chunks(32) {
        let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        out.extend(b.iter().map(|&v| (v * id).round_ties_even() as i8 as u8));
    }
    out
}

fn to_f32(t: &StTensor<'_>) -> Vec<f32> {
    match t.dtype.as_str() {
        "BF16" => t
            .data
            .chunks_exact(2)
            .map(|b| rustico_quant::bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect(),
        "F16" => t
            .data
            .chunks_exact(2)
            .map(|b| rustico_quant::f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect(),
        _ => t
            .data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
    }
}

/// The GGUF metadata of a checked config.
fn metadata(w: &mut GgufWriter, c: &DflashConfig, name: &str) {
    let a = "dflash2";
    let u = |x: usize| Value::U32(x as u32);
    w.add_kv("general.architecture", Value::String(a.into()))
        .add_kv("general.name", Value::String(name.into()))
        .add_kv(format!("{a}.block_count"), u(c.layers))
        .add_kv(format!("{a}.embedding_length"), u(c.hidden))
        .add_kv(format!("{a}.feed_forward_length"), u(c.inter))
        .add_kv(format!("{a}.attention.head_count"), u(c.q_heads))
        .add_kv(format!("{a}.attention.head_count_kv"), u(c.kv_heads))
        .add_kv(format!("{a}.attention.key_length"), u(c.head_dim))
        .add_kv(format!("{a}.attention.value_length"), u(c.head_dim))
        .add_kv(
            format!("{a}.attention.layer_norm_rms_epsilon"),
            Value::F32(c.eps as f32),
        )
        .add_kv(format!("{a}.attention.sliding_window"), u(c.window))
        .add_kv(format!("{a}.attention.causal"), Value::Bool(c.causal))
        .add_kv(format!("{a}.context_length"), Value::U64(c.max_positions))
        .add_kv(
            format!("{a}.rope.freq_base"),
            Value::F32(c.rope_theta as f32),
        )
        .add_kv(format!("{a}.vocab_size"), u(c.vocab))
        .add_kv(format!("{a}.block_size"), u(c.block))
        .add_kv(
            format!("{a}.target_layers"),
            Value::Array(
                rustico_gguf::ValueType::I32,
                c.target_layers
                    .iter()
                    .map(|&l| Value::I32(l as i32))
                    .collect(),
            ),
        )
        .add_kv(
            format!("{a}.mask_token_id"),
            Value::U32(c.mask_token as u32),
        )
        .add_kv(format!("{a}.conv_kernel_size"), u(c.conv_taps))
        .add_kv(format!("{a}.conv_group_size"), u(c.conv_group))
        .add_kv(format!("{a}.selector_rank"), u(c.sel_rank))
        .add_kv(format!("{a}.selector_top_k"), u(c.sel_topk));
}

/// The converted GGUF file of a drafter folder (config + one or more safetensors files).
pub fn convert(src: &Path, q8: bool) -> Result<(Vec<u8>, String)> {
    let cfg_text = std::fs::read_to_string(src.join("config.json"))
        .with_context(|| format!("{}/config.json", src.display()))?;
    let c = parse_config(&serde_json::from_str(&cfg_text).context("config.json")?)?;
    let mut files: Vec<PathBuf> = Vec::new();
    let index = src.join("model.safetensors.index.json");
    if index.exists() {
        let j: Json = serde_json::from_str(&std::fs::read_to_string(&index)?)?;
        let mut names: Vec<String> = j
            .get("weight_map")
            .and_then(Json::as_object)
            .context("index: weight_map")?
            .values()
            .filter_map(|v| v.as_str().map(String::from))
            .collect();
        names.sort();
        names.dedup();
        files.extend(names.into_iter().map(|n| src.join(n)));
    } else {
        files.push(src.join("model.safetensors"));
    }
    let maps: Vec<memmap2::Mmap> = files
        .iter()
        .map(|p| {
            let f = std::fs::File::open(p).with_context(|| p.display().to_string())?;
            // SAFETY: the file is only read, and not expected to change while converting.
            Ok(unsafe { memmap2::Mmap::map(&f)? })
        })
        .collect::<Result<_>>()?;
    let mut tensors = BTreeMap::new();
    for m in &maps {
        for (k, v) in parse_safetensors(m)? {
            let k = k.strip_prefix("model.").map(String::from).unwrap_or(k);
            ensure!(tensors.insert(k.clone(), v).is_none(), "tensor {k} twice");
        }
    }
    let want = known(&c);
    let unknown: Vec<&String> = tensors.keys().filter(|k| !want.contains_key(*k)).collect();
    ensure!(
        unknown.is_empty(),
        "unknown tensors (not converted, the drafter would be incomplete): {unknown:?}"
    );
    let missing: Vec<&String> = want.keys().filter(|k| !tensors.contains_key(*k)).collect();
    ensure!(missing.is_empty(), "missing tensors: {missing:?}");

    let name = src
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "dflash2".into());
    let mut w = GgufWriter::new();
    metadata(&mut w, &c, &name);
    let mut summary = String::new();
    for (src_name, k) in &want {
        let t = &tensors[src_name];
        if let Some(s) = &k.shape {
            ensure!(
                &t.shape == s,
                "{src_name}: shape {:?}, expected {s:?} from the config",
                t.shape
            );
        }
        // GGUF dims are innermost first
        let dims: Vec<u64> = t.shape.iter().rev().copied().collect();
        let quantize = q8 && k.project && dims.len() == 2 && dims[0] % 32 == 0;
        let (ty, data) = if quantize {
            (GgmlType::Q8_0, quantize_q8_0(&to_f32(t)))
        } else {
            let ty = match t.dtype.as_str() {
                "BF16" => GgmlType::BF16,
                "F16" => GgmlType::F16,
                _ => GgmlType::F32,
            };
            (ty, t.data.to_vec())
        };
        w.add_tensor(k.gguf.clone(), &dims, ty, data)?;
        summary += &format!(
            "  {src_name} {:?} {} -> {} {ty:?}\n",
            t.shape, t.dtype, k.gguf
        );
    }
    Ok((w.to_bytes(), summary))
}

pub fn run(a: &Args) -> Result<()> {
    let q8 = match a.ty.as_str() {
        "bf16" => false,
        "q8_0" => true,
        t => bail!("--type {t}: bf16 or q8_0"),
    };
    let (bytes, summary) = convert(&a.src, q8)?;
    eprint!("{summary}");
    std::fs::write(&a.out, &bytes).with_context(|| a.out.display().to_string())?;
    println!(
        "wrote {} ({:.1} MB)",
        a.out.display(),
        bytes.len() as f64 / 1e6
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A config with the shape of RadixArk's drafter, scaled down.
    fn config() -> Json {
        json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 32, "intermediate_size": 96,
            "vocab_size": 50, "max_position_embeddings": 4096, "rms_norm_eps": 1e-6,
            "hidden_act": "silu", "sliding_window": 128,
            "layer_types": ["sliding_attention", "sliding_attention"],
            "is_causal": true, "num_target_layers": null, "block_size": 8,
            "attention_bias": false, "attention_sink_bias": false, "use_gemma_norm": false,
            "rope_is_neox_style": true,
            "rope_parameters": {"rope_theta": 10000000, "rope_type": "default",
                                "partial_rotary_factor": 1.0, "use_fope": false},
            "dflash_config": {
                "block_size": 8, "target_layer_ids": [1, 3], "num_target_layers": null,
                "mask_token_id": 49, "conv_kernel_size": 2, "conv_group_size": 16,
                "selector_rank": 16, "selector_top_k": 4, "attention_mode": "gqa",
                "projector_type": null, "attention_value_scale": null,
                "output_multiplier": 1.0, "final_logit_softcapping": null,
                "attention_sink_bias": false
            }
        })
    }

    /// A safetensors file with every tensor of `c` (BF16, values from a counter), plus `extra`.
    fn safetensors(c: &DflashConfig, extra: &[&str]) -> Vec<u8> {
        let mut head = serde_json::Map::new();
        let mut data = Vec::new();
        let mut put = |name: &str, shape: Vec<u64>, data: &mut Vec<u8>| {
            let n: u64 = shape.iter().product();
            let a = data.len();
            for i in 0..n {
                let v = ((i % 97) as f32 - 48.0) / 64.0;
                data.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
            }
            head.insert(
                name.into(),
                json!({"dtype": "BF16", "shape": shape, "data_offsets": [a, data.len()]}),
            );
        };
        for (src, k) in known(c) {
            put(&src, k.shape.unwrap_or(vec![2, 64]), &mut data);
        }
        for e in extra {
            put(e, vec![4], &mut data);
        }
        let h = serde_json::to_vec(&Json::Object(head)).unwrap();
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend(h);
        out.extend(data);
        out
    }

    fn folder(cfg: &Json, extra: &[&str]) -> tempdir::Dir {
        let c = parse_config(&config()).unwrap();
        let d = tempdir::Dir::new();
        std::fs::write(d.0.join("config.json"), cfg.to_string()).unwrap();
        std::fs::write(d.0.join("model.safetensors"), safetensors(&c, extra)).unwrap();
        d
    }

    /// A scratch directory removed on drop (no extra dependency).
    mod tempdir {
        pub struct Dir(pub std::path::PathBuf);
        impl Dir {
            pub fn new() -> Self {
                use std::sync::atomic::{AtomicU32, Ordering};
                static N: AtomicU32 = AtomicU32::new(0);
                let p = std::env::temp_dir().join(format!(
                    "rustico-dflash-{}-{}",
                    std::process::id(),
                    N.fetch_add(1, Ordering::Relaxed)
                ));
                std::fs::create_dir_all(&p).unwrap();
                Self(p)
            }
        }
        impl Drop for Dir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
    }

    #[test]
    fn the_config_is_read_and_checked() {
        let c = parse_config(&config()).unwrap();
        assert_eq!((c.hidden, c.layers, c.block, c.mask_token), (64, 2, 8, 49));
        assert_eq!(c.target_layers, vec![1, 3]);
        for (path, bad) in [
            ("/use_gemma_norm", json!(true)),
            ("/dflash_config/final_logit_softcapping", json!(30.0)),
            ("/dflash_config/output_multiplier", json!(2.0)),
            ("/dflash_config/attention_mode", json!("mla")),
            ("/rope_parameters/use_fope", json!(true)),
            ("/architectures", json!(["DSpineDraftModel"])),
        ] {
            let mut j = config();
            *j.pointer_mut(path).unwrap() = bad;
            assert!(parse_config(&j).is_err(), "{path} accepted");
        }
    }

    #[test]
    fn a_folder_converts_to_a_gguf_with_the_same_values() {
        let d = folder(&config(), &[]);
        for q8 in [false, true] {
            let (bytes, _) = convert(&d.0, q8).unwrap();
            let h = rustico_gguf::GgufHeader::parse(&bytes, bytes.len() as u64).unwrap();
            assert_eq!(h.architecture(), Some("dflash2"));
            assert_eq!(h.get_u64("dflash2.block_size"), Some(8));
            assert_eq!(h.get_u64("dflash2.mask_token_id"), Some(49));
            let q = h.tensor("blk.1.attn_q.weight").unwrap();
            assert_eq!(q.dims, vec![64, 128]);
            assert_eq!(q.ty, if q8 { GgmlType::Q8_0 } else { GgmlType::BF16 });
            // norms and codebooks stay as stored
            assert_eq!(h.tensor("output_norm.weight").unwrap().ty, GgmlType::BF16);
            assert_eq!(
                h.tensor("selector.pred_codebook").unwrap().dims,
                vec![16, 50]
            );
            // the values: BF16 copied bit for bit, Q8_0 within half a step of the block's scale plus
            // the f16 rounding of the scale (up to 127 steps × 2^-11 relative)
            let at = (h.data_offset + q.offset) as usize;
            let src: Vec<f32> = (0..64 * 128)
                .map(|i| ((i % 97) as f32 - 48.0) / 64.0)
                .collect();
            if q8 {
                for (b, xs) in bytes[at..at + 128 * 2 * 34].chunks(34).zip(src.chunks(32)) {
                    let s = rustico_quant::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                    for (k, &x) in xs.iter().enumerate() {
                        let y = b[2 + k] as i8 as f32 * s;
                        assert!((x - y).abs() <= s * 0.5 + x.abs() / 1024.0, "{x} vs {y}");
                    }
                }
            } else {
                let got = &bytes[at..at + 64 * 128 * 2];
                for (i, x) in src.iter().enumerate() {
                    let b = u16::from_le_bytes([got[2 * i], got[2 * i + 1]]);
                    assert_eq!(rustico_quant::bf16_to_f32(b), *x);
                }
            }
        }
    }

    #[test]
    fn unknown_or_missing_tensors_are_refused() {
        let d = folder(&config(), &["layers.0.self_attn.sinks"]);
        let e = convert(&d.0, false).err().unwrap().to_string();
        assert!(e.contains("unknown tensors"), "{e}");
        // a config with a third layer: its tensors are missing from the file
        let mut j = config();
        j["num_hidden_layers"] = json!(3);
        j["layer_types"] = json!([
            "sliding_attention",
            "sliding_attention",
            "sliding_attention"
        ]);
        let d = folder(&j, &[]);
        let e = convert(&d.0, false).err().unwrap().to_string();
        assert!(e.contains("missing tensors"), "{e}");
    }
}
