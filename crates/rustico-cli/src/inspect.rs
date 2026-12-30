//! `rustico inspect`: print GGUF metadata, tensor layout and memory breakdown as Markdown.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result};
use rustico_gguf::{GgmlType, GgufFile, GgufModel, TensorInfo, Value};
use rustico_model::{LayerKind, ModelConfig};
use rustico_moe::plan::{PlanOptions, parse_size, role};

pub struct Options {
    pub max_array: usize,
    pub max_str: usize,
    pub all_tensors: bool,
}

const GIB: f64 = (1u64 << 30) as f64;
const MIB: f64 = (1u64 << 20) as f64;

pub fn run(path: &Path, o: &Options) -> Result<()> {
    let f = GgufFile::open(path).with_context(|| format!("opening {}", path.display()))?;
    let h = &f.header;

    println!(
        "# {}\n",
        path.file_name().unwrap_or_default().to_string_lossy()
    );
    println!("| field | value |\n|---|---|");
    println!(
        "| file size | {} ({:.2} GiB) |",
        f.file_len(),
        f.file_len() as f64 / GIB
    );
    println!("| GGUF version | {} |", h.version);
    println!("| alignment | {} |", h.alignment);
    println!(
        "| data offset | {} ({:.1} MiB header) |",
        h.data_offset,
        h.data_offset as f64 / MIB
    );
    println!("| metadata keys | {} |", h.metadata().len());
    println!("| tensors | {} |", h.tensors().len());
    println!(
        "| parameters | {} ({:.2} B) |",
        h.tensors().iter().map(TensorInfo::n_elements).sum::<u64>(),
        h.tensors().iter().map(TensorInfo::n_elements).sum::<u64>() as f64 / 1e9
    );
    println!(
        "| tensor data | {:.2} GiB |",
        h.tensor_data_bytes() as f64 / GIB
    );

    println!("\n## Metadata\n");
    println!("| key | type | value |\n|---|---|---|");
    for (k, v) in h.metadata() {
        let ty = match v {
            Value::Array(et, items) => format!("arr[{}; {}]", et.name(), items.len()),
            _ => v.value_type().name().to_string(),
        };
        println!(
            "| `{k}` | {ty} | {} |",
            md_cell(&clip(&v.display(o.max_array), o.max_str))
        );
    }

    println!("\n## Tensors by type\n");
    let mut by_type: BTreeMap<GgmlType, (usize, u64, u64)> = BTreeMap::new();
    for t in h.tensors() {
        let e = by_type.entry(t.ty).or_default();
        e.0 += 1;
        e.1 += t.n_elements();
        e.2 += t.n_bytes();
    }
    println!("| type | bpw | tensors | params (M) | GiB |\n|---|---:|---:|---:|---:|");
    for (ty, (n, p, b)) in &by_type {
        println!(
            "| {ty} | {:.2} | {n} | {:.1} | {:.3} |",
            ty.bits_per_weight(),
            *p as f64 / 1e6,
            *b as f64 / GIB
        );
    }

    println!("\n## Tensors by role\n");
    println!("| role | tensors | params (M) | GiB |\n|---|---:|---:|---:|");
    let mut by_role: BTreeMap<&str, (usize, u64, u64)> = BTreeMap::new();
    for t in h.tensors() {
        let e = by_role.entry(role(&t.name)).or_default();
        e.0 += 1;
        e.1 += t.n_elements();
        e.2 += t.n_bytes();
    }
    for (r, (n, p, b)) in &by_role {
        println!(
            "| {r} | {n} | {:.1} | {:.3} |",
            *p as f64 / 1e6,
            *b as f64 / GIB
        );
    }

    println!("\n## Tensor patterns (`blk.N.` collapsed)\n");
    println!(
        "| pattern | layers | shape (ggml order) | types | MiB/layer (max) | GiB total |\n|---|---|---|---|---:|---:|"
    );
    // pattern -> (layers, shapes, types, max bytes, total bytes)
    type Pat = (Vec<u64>, Vec<Vec<u64>>, Vec<GgmlType>, u64, u64);
    let mut pats: BTreeMap<String, Pat> = BTreeMap::new();
    let mut order: Vec<String> = Vec::new();
    for t in h.tensors() {
        let (pat, layer) = collapse(&t.name);
        let e = pats.entry(pat.clone()).or_insert_with(|| {
            order.push(pat.clone());
            Default::default()
        });
        if let Some(l) = layer {
            e.0.push(l);
        }
        if !e.1.contains(&t.dims) {
            e.1.push(t.dims.clone());
        }
        if !e.2.contains(&t.ty) {
            e.2.push(t.ty);
        }
        e.3 = e.3.max(t.n_bytes());
        e.4 += t.n_bytes();
    }
    for p in &order {
        let (layers, shapes, types, max_b, tot_b) = &pats[p];
        let shapes: Vec<String> = shapes.iter().map(|s| fmt_dims(s)).collect();
        let types: Vec<&str> = types.iter().map(|t| t.name()).collect();
        println!(
            "| `{p}` | {} | {} | {} | {:.2} | {:.3} |",
            ranges(layers),
            shapes.join(" / "),
            types.join(", "),
            *max_b as f64 / MIB,
            *tot_b as f64 / GIB
        );
    }

    if o.all_tensors {
        println!("\n## All tensors\n");
        println!("| # | name | shape | type | offset | bytes |\n|---:|---|---|---|---:|---:|");
        for (i, t) in h.tensors().iter().enumerate() {
            println!(
                "| {i} | `{}` | {} | {} | {} | {} |",
                t.name,
                fmt_dims(&t.dims),
                t.ty,
                t.offset,
                t.n_bytes()
            );
        }
    }
    Ok(())
}

/// `rustico inspect --config`: load all splits, build ModelConfig, check tensor shapes.
pub fn config(path: &Path, extra: &[std::path::PathBuf]) -> Result<()> {
    let m = if extra.is_empty() {
        GgufModel::open(path)
    } else {
        let mut all = vec![path.to_path_buf()];
        all.extend_from_slice(extra);
        GgufModel::open_files(&all)
    }
    .with_context(|| format!("opening {}", path.display()))?;
    let c = ModelConfig::from_header(m.header())?;
    c.validate_tensors(&m)?;

    let files: Vec<String> = m
        .files()
        .iter()
        .map(|f| f.path.display().to_string())
        .collect();
    println!(
        "# ModelConfig — {}
",
        c.name.as_deref().unwrap_or(&c.arch)
    );
    println!(
        "files: {} ({} tensors, shapes ok)
",
        files.join(", "),
        m.n_tensors()
    );
    println!("| field | value |\n|---|---|");
    let row = |k: &str, v: String| println!("| {k} | {v} |");
    row("arch", c.arch.clone());
    row(
        "layers (main + MTP)",
        format!("{} + {}", c.n_layer(), c.n_nextn),
    );
    row(
        "n_embd / hyper-conn. stream",
        format!(
            "{} / {} ({} × low rank {})",
            c.n_embd,
            c.n_embd_hc(),
            c.hyper_conn.count,
            c.hyper_conn.low_rank
        ),
    );
    row(
        "vocab / train ctx",
        format!("{} / {}", c.n_vocab, c.n_ctx_train),
    );
    row(
        "heads q / kv, dim k / v",
        format!(
            "{} / {}, {} / {}",
            c.n_head, c.n_head_kv, c.head_dim_k, c.head_dim_v
        ),
    );
    row("rms eps", format!("{:e}", c.rms_eps));
    row(
        "rope",
        format!(
            "θ {}, {} dims, sections {:?}",
            c.rope.freq_base, c.rope.n_dims, c.rope.sections
        ),
    );
    let ff: std::collections::BTreeSet<u32> = c.moe.ff_expert.iter().copied().collect();
    row(
        "MoE",
        format!(
            "{} experts, {} used, ff {:?}, shared ff {}",
            c.moe.n_expert, c.moe.n_expert_used, ff, c.moe.ff_shared
        ),
    );
    row(
        "DeltaNet",
        format!(
            "conv {}, inner {}, state {}, dt rank {}, groups {}",
            c.ssm.conv_kernel,
            c.ssm.inner_size,
            c.ssm.state_size,
            c.ssm.time_step_rank,
            c.ssm.group_count
        ),
    );
    row(
        "indexer",
        format!(
            "{} heads × {}, top {}, compress {}",
            c.indexer.n_head, c.indexer.head_dim, c.indexer.top_k, c.indexer.kpool
        ),
    );
    let attn: Vec<String> = c
        .layers
        .iter()
        .enumerate()
        .filter(|(_, l)| matches!(l, LayerKind::SparseAttention { .. }))
        .map(|(i, _)| i.to_string())
        .collect();
    row("sparse-attention layers", attn.join(", "));
    match &c.engram {
        Some(e) => row(
            "Engram",
            format!(
                "layer {}, {}-gram, {} heads × {} dim, {} rows, conv {}, pad token {}",
                e.layer,
                e.ngram_size,
                e.n_heads,
                e.head_dim,
                e.n_rows(),
                e.conv_kernel,
                e.embd_token()
            ),
        ),
        None => row("Engram", "—".into()),
    }
    Ok(())
}

fn collapse(name: &str) -> (String, Option<u64>) {
    let mut parts: Vec<&str> = name.split('.').collect();
    if parts.len() > 2
        && parts[0] == "blk"
        && let Ok(l) = parts[1].parse::<u64>()
    {
        parts[1] = "*";
        return (parts.join("."), Some(l));
    }
    (name.to_string(), None)
}

/// `[0,1,2,5,6]` -> `0-2, 5-6`.
fn ranges(v: &[u64]) -> String {
    if v.is_empty() {
        return "—".into();
    }
    let mut v = v.to_vec();
    v.sort_unstable();
    v.dedup();
    let mut out = Vec::new();
    let mut start = v[0];
    let mut prev = v[0];
    for &x in &v[1..] {
        if x != prev + 1 {
            out.push(span(start, prev));
            start = x;
        }
        prev = x;
    }
    out.push(span(start, prev));
    out.join(", ")
}

fn span(a: u64, b: u64) -> String {
    if a == b {
        a.to_string()
    } else {
        format!("{a}-{b}")
    }
}

fn fmt_dims(d: &[u64]) -> String {
    let s: Vec<String> = d.iter().map(u64::to_string).collect();
    s.join("×")
}

fn clip(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut c: String = s.chars().take(max).collect();
        c.push('…');
        c
    }
}

fn md_cell(s: &str) -> String {
    s.replace('|', "\\|").replace('\n', "⏎").replace('\r', "")
}

/// Options of the memory plan (`--vram-budget` and friends).
pub struct PlanArgs {
    pub vram_budget: String,
    pub ram_budget: String,
    pub ctx: usize,
    pub expert_cache: Option<String>,
    pub cache_type_k: String,
    pub cache_type_v: String,
    pub kv_offload: String,
    pub batch: usize,
    pub seqs: usize,
    pub mtp: bool,
    pub mmproj: Option<std::path::PathBuf>,
}

pub(crate) fn cache_type(s: &str) -> Result<GgmlType> {
    let t = match s.to_ascii_lowercase().as_str() {
        "f32" => GgmlType::F32,
        "f16" => GgmlType::F16,
        "q8_0" => GgmlType::Q8_0,
        "q4_0" => GgmlType::Q4_0,
        _ => anyhow::bail!("cache type {s:?}: expected f32, f16, q8_0 or q4_0"),
    };
    Ok(t)
}

/// `--kv-offload`: K/V rows in RAM (`ram`), VRAM (`vram`), or VRAM unless they do not fit
/// (`auto`: decode reads the kept cells over PCIe from RAM, slower while VRAM has room).
pub(crate) fn plan_kv(
    s: &str,
    m: &rustico_gguf::GgufModel,
    d: &rustico_model::qwen4exp::Dims,
    o: &mut PlanOptions,
) -> Result<rustico_moe::Plan> {
    let ram = match s.to_ascii_lowercase().as_str() {
        "vram" => Some(false),
        "ram" => Some(true),
        "auto" => None,
        _ => anyhow::bail!("--kv-offload {s:?}: expected auto, vram or ram"),
    };
    o.kv_ram = ram.unwrap_or(false);
    match rustico_moe::plan(m.tensors(), d, o) {
        Err(rustico_moe::PlanError::BudgetTooSmall { .. }) if ram.is_none() => {
            o.kv_ram = true;
            Ok(rustico_moe::plan(m.tensors(), d, o)?)
        }
        r => Ok(r?),
    }
}

/// Prompt batches tried for the plan with every expert in VRAM, largest first: more rows per
/// pass read faster, but nothing can be evicted to make room for them.
pub(crate) const RESIDENT_BATCHES: [usize; 5] = [8192, 4096, 2048, 1024, 512];

/// The plan with every routed expert in VRAM, for the first of `rows` (prompt tokens per pass)
/// that fits; `None`: the experts need the hybrid cache. An explicit `--expert-cache` or K/V rows
/// in RAM ask for that cache. On success `o` holds the options of the plan.
pub(crate) fn resident_plan(
    kv: &str,
    m: &rustico_gguf::GgufModel,
    d: &rustico_model::qwen4exp::Dims,
    o: &mut PlanOptions,
    rows: &[usize],
) -> Option<rustico_moe::Plan> {
    if o.expert_cache.is_some() || kv.eq_ignore_ascii_case("ram") {
        return None;
    }
    rows.iter().find_map(|&max_batch| {
        let t = PlanOptions {
            max_batch,
            experts_vram: true,
            kv_ram: false,
            ..o.clone()
        };
        let p = rustico_moe::plan(m.tensors(), d, &t).ok()?;
        *o = t;
        Some(p)
    })
}

/// Prints the memory placement plan (APP.md §5.1) for `path` (all splits).
pub fn plan(path: &Path, a: &PlanArgs) -> Result<()> {
    let m = GgufModel::open(path).with_context(|| format!("opening {}", path.display()))?;
    if m.header().architecture() == Some("nemochonk") {
        return plan_nemochonk(&m, a);
    }
    let cfg = ModelConfig::from_header(m.header())?;
    let dims = rustico_model::qwen4exp::Dims::from_config(&cfg);
    let mut o = PlanOptions::new(crate::gpu::resolve_vram(&a.vram_budget)?, a.ctx);
    o.ram_budget = rustico_moe::parse_budget(&a.ram_budget)?;
    o.expert_cache = a.expert_cache.as_deref().map(parse_size).transpose()?;
    o.cache_k = cache_type(&a.cache_type_k)?;
    o.cache_v = cache_type(&a.cache_type_v)?;
    o.max_batch = a.batch;
    o.n_seq = a.seqs;
    o.mtp = a.mtp;
    let rows: Vec<usize> = RESIDENT_BATCHES
        .into_iter()
        .filter(|&r| r > a.batch)
        .chain([a.batch])
        .collect();
    let p = match resident_plan(&a.kv_offload, &m, &dims, &mut o, &rows) {
        Some(p) => p,
        None => plan_kv(&a.kv_offload, &m, &dims, &mut o)?,
    };
    print!("{}", p.to_markdown());
    if let Some(mmproj) = &a.mmproj {
        let used = p.vram_fixed.saturating_add(p.expert_cache);
        let free_after = o.vram_budget.saturating_sub(used);
        print!("{}", format_vision_plan(mmproj, free_after)?);
    }
    Ok(())
}

/// Threshold above which the SYCL vision encoder stays resident on the device (`vision.rs`).
const VISION_RESIDENT_MARGIN: u64 = 4 << 30;

fn format_vision_plan_parts(
    name: &str,
    cfg: &rustico_vision::VisionConfig,
    weights: u64,
    free_vram: u64,
) -> String {
    // Working activations peak ~4 * n_embd floats per patch (QKV + FFN + attention tile).
    let act_1k = 1024u64 * 4 * cfg.n_embd as u64 * 4;
    let act_4k = 4096u64 * 4 * cfg.n_embd as u64 * 4;
    let mode = if free_vram >= weights + VISION_RESIDENT_MARGIN {
        "GPU resident (free VRAM >= weights + 4 GiB)"
    } else if free_vram >= weights + act_1k {
        "GPU transient (loaded per image, released after)"
    } else {
        "CPU fallback (preserves LLM expert cache)"
    };
    format!(
        "\n## Vision encoder (`{name}`)\n\n\
         | item | value |\n\
         |---|---|\n\
         | architecture | {} blocks, embd {}, {} heads, ff {}, patch {}, merge {}×{} → {} |\n\
         | weights (transient) | {:.2} MiB ({:.2} GiB) |\n\
         | activations (1k / 4k patches) | {:.1} / {:.1} MiB |\n\
         | placement (free VRAM {:.2} GiB) | {} |\n\
         | expert cache impact | 0 B (never subtracted from MoE cache) |\n",
        cfg.n_layer,
        cfg.n_embd,
        cfg.n_head,
        cfg.n_ff,
        cfg.patch_size,
        cfg.merge,
        cfg.merge,
        cfg.proj_dim,
        weights as f64 / MIB,
        weights as f64 / GIB,
        act_1k as f64 / MIB,
        act_4k as f64 / MIB,
        free_vram as f64 / GIB,
        mode,
    )
}

/// Transient memory report for a multimodal projector (`mmproj-*.gguf`). The encoder is never
/// subtracted from the expert cache budget: it stays resident only when free VRAM after the LLM
/// plan exceeds `VISION_RESIDENT_MARGIN`, otherwise loads transiently on demand or runs on CPU.
fn format_vision_plan(mmproj: &Path, free_vram: u64) -> Result<String> {
    let f = GgufFile::open(mmproj).with_context(|| format!("opening {}", mmproj.display()))?;
    let cfg = rustico_vision::VisionConfig::from_header(&f.header)?;
    let weights = f.header.tensor_data_bytes();
    let name = mmproj.file_name().unwrap_or_default().to_string_lossy();
    Ok(format_vision_plan_parts(&name, &cfg, weights, free_vram))
}

/// Context and work buffers of the device runtime that will run NemoChonk (no backend yet).
const NEMOCHONK_RESERVE: u64 = 1 << 30;

fn plan_nemochonk(m: &GgufModel, a: &PlanArgs) -> Result<()> {
    let cfg = rustico_model::nemochonk::NemoChonkConfig::from_header(m.header())?;
    cfg.validate_tensors(m)?;
    let o = rustico_moe::nemochonk::Options {
        vram_budget: crate::gpu::resolve_vram(&a.vram_budget)?,
        ram_budget: rustico_moe::parse_budget(&a.ram_budget)?,
        ctx: a.ctx,
        n_seq: a.seqs,
        reserve: NEMOCHONK_RESERVE,
        cache_k: cache_type(&a.cache_type_k)?,
        cache_v: cache_type(&a.cache_type_v)?,
    };
    let split = rustico_moe::nemochonk::split(m.tensors(), &cfg, &o)?;
    print!("{}", split.to_markdown(&cfg, &o));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collapse_and_ranges() {
        assert_eq!(
            collapse("blk.12.attn_q.weight"),
            ("blk.*.attn_q.weight".into(), Some(12))
        );
        assert_eq!(collapse("output.weight"), ("output.weight".into(), None));
        assert_eq!(ranges(&[0, 1, 2, 5, 6, 9]), "0-2, 5-6, 9");
        assert_eq!(ranges(&[]), "—");
    }

    #[test]
    fn roles() {
        assert_eq!(role("blk.3.ffn_down_exps.weight"), "routed experts");
        assert_eq!(role("blk.3.ffn_up_shexp.weight"), "shared expert");
        assert_eq!(role("blk.3.ffn_gate_inp.weight"), "router");
        assert_eq!(role("output.weight"), "lm head");
        assert_eq!(role("output_norm.weight"), "norms");
        assert_eq!(role("per_layer_token_embd.weight"), "engram");
        assert_eq!(role("blk.1.ple_norm_key.weight"), "engram");
    }

    #[test]
    fn vision_plan_placement_modes() {
        let cfg = rustico_vision::VisionConfig {
            projector: rustico_vision::Projector::Qwen3Vl,
            n_embd: 1152,
            n_head: 16,
            n_ff: 4304,
            n_layer: 27,
            patch_size: 16,
            merge: 2,
            proj_dim: 2048,
            eps: 1e-6,
            n_pos_side: 48,
            min_pixels: 256 * 256,
            max_pixels: 1024 * 1024,
            mean: [0.5; 3],
            std: [0.5; 3],
            n_wa_pattern: 0,
        };
        let weights = 900 << 20;
        let res = format_vision_plan_parts("mmproj.gguf", &cfg, weights, 6 << 30);
        assert!(res.contains("GPU resident"));
        assert!(res.contains("0 B (never subtracted from MoE cache)"));
        let tr = format_vision_plan_parts("mmproj.gguf", &cfg, weights, 2 << 30);
        assert!(tr.contains("GPU transient"));
        let cpu = format_vision_plan_parts("mmproj.gguf", &cfg, weights, 256 << 20);
        assert!(cpu.contains("CPU fallback"));
    }
}
