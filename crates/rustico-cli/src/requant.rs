//! `rustico requant`: universal streaming GGUF → GGUF re-quantizer for any architecture
//! (Inkling 2, Qwen3.6, Qwen3-Coder, LFM2.5, MiniCPM, Qwen4, NemoChonk, …).
//!
//! Useful to convert BF16 / Q8_0 / mixed UD-* GGUFs into clean `Q4_0` or `Q4_K`/`Q6_K` layouts
//! that run at peak bandwidth on Intel Arc Pro B60 (SYCL), CUDA, Vulkan, and CPU.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rustico_gguf::{GgmlType, GgufModel, TensorInfo, Value, writer::StreamWriter};
use rustico_quant::{dequantize, encode};

#[derive(clap::Args)]
pub struct Args {
    /// Input GGUF file (first split if multi-file).
    #[arg(long)]
    pub model: PathBuf,
    /// Extra split files with non-standard names.
    #[arg(long = "split", value_name = "FILE")]
    pub splits: Vec<PathBuf>,
    /// Output GGUF path.
    #[arg(long)]
    pub out: PathBuf,
    /// Quantization preset:
    /// - `b60-q4_0` (default): Q4_0 for trunk & experts (fastest on Intel Arc B60 & CPU),
    ///   Q6_K for `output.weight`, Q8_0 for small routers/gates, 1-D tensors unchanged.
    /// - `b60`: Q4_K for trunk & experts (fallback Q4_0 if cols % 256 != 0), Q6_K for output.
    /// - `q4_0`: Q4_0 for all eligible 2-D/3-D matrices.
    /// - `q8_0`: Q8_0 for all eligible 2-D/3-D matrices.
    #[arg(long, default_value = "b60-q4_0")]
    pub preset: String,
    /// Per-tensor overrides, first match wins: `NAME_PART=TYPE`, e.g. `output.weight=q8_0`.
    #[arg(long = "type")]
    pub rules: Vec<String>,
    /// Worker threads (default: all available).
    #[arg(long)]
    pub threads: Option<usize>,
}

fn parse_type(s: &str) -> Result<GgmlType> {
    match s.to_ascii_lowercase().as_str() {
        "f32" => Ok(GgmlType::F32),
        "f16" => Ok(GgmlType::F16),
        "bf16" => Ok(GgmlType::BF16),
        "q4_0" => Ok(GgmlType::Q4_0),
        "q8_0" => Ok(GgmlType::Q8_0),
        "q4_k" => Ok(GgmlType::Q4_K),
        "q5_k" => Ok(GgmlType::Q5_K),
        "q6_k" => Ok(GgmlType::Q6_K),
        other => bail!(
            "unsupported target type {other:?} (supported: f32, f16, bf16, q4_0, q8_0, q4_k, q5_k, q6_k)"
        ),
    }
}

fn parse_rules(rules: &[String]) -> Result<Vec<(String, GgmlType)>> {
    let mut out = Vec::with_capacity(rules.len());
    for r in rules {
        let Some((pat, ty)) = r.split_once('=') else {
            bail!("invalid --type rule {r:?}, expected NAME_PART=TYPE");
        };
        out.push((pat.to_owned(), parse_type(ty)?));
    }
    Ok(out)
}

fn is_sensitive_keep_type(name: &str, dims: &[u64]) -> bool {
    if dims.len() <= 1 {
        return true;
    }
    let cols = dims[0];
    if cols % 32 != 0 {
        return true;
    }
    name.contains("norm")
        || name.ends_with(".bias")
        || name.contains("conv")
        || name.contains("res_query")
        || name.contains("msg_query")
        || name.contains("rel_bias")
        || name.contains("_clip")
        || name.contains("ssm_a")
        || name.contains("ssm_dt")
        || name.contains("rope_factors")
}

fn is_small_router_or_gate(name: &str, dims: &[u64]) -> bool {
    name.contains("ffn_gate_inp")
        || name.contains("attn_sink_proj")
        || name.contains("attn_rel")
        || name.contains("loop_")
        || name.contains("ssm_beta")
        || name.contains("ssm_alpha")
        || dims.get(1).copied().unwrap_or(0) <= 64
}

fn pick_target_type(
    t: &TensorInfo,
    preset: &str,
    rules: &[(String, GgmlType)],
) -> Result<GgmlType> {
    let cols = t.dims.first().copied().unwrap_or(0);
    for (pat, ty) in rules {
        if t.name.contains(pat) {
            if encode::can_quantize(*ty) && cols % block_size(*ty) as u64 == 0 {
                return Ok(*ty);
            }
            if matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
                return Ok(*ty);
            }
        }
    }
    if is_sensitive_keep_type(&t.name, &t.dims) {
        return Ok(t.ty);
    }
    let want = match preset {
        "b60-q4_0" => {
            if t.name == "output.weight" {
                if cols % 256 == 0 {
                    GgmlType::Q6_K
                } else {
                    GgmlType::Q8_0
                }
            } else if is_small_router_or_gate(&t.name, &t.dims) {
                GgmlType::Q8_0
            } else {
                GgmlType::Q4_0
            }
        }
        "b60" => {
            if t.name == "output.weight" {
                if cols % 256 == 0 {
                    GgmlType::Q6_K
                } else {
                    GgmlType::Q8_0
                }
            } else if is_small_router_or_gate(&t.name, &t.dims) {
                GgmlType::Q8_0
            } else if cols % 256 == 0 {
                GgmlType::Q4_K
            } else {
                GgmlType::Q4_0
            }
        }
        "q4_0" => GgmlType::Q4_0,
        "q8_0" => GgmlType::Q8_0,
        other => bail!("unknown preset {other:?} (supported: b60-q4_0, b60, q4_0, q8_0)"),
    };
    if encode::can_quantize(want) && cols % block_size(want) as u64 == 0 {
        Ok(want)
    } else if cols % 32 == 0 {
        Ok(GgmlType::Q8_0)
    } else {
        Ok(t.ty)
    }
}

fn block_size(ty: GgmlType) -> usize {
    match ty {
        GgmlType::Q4_0 | GgmlType::Q8_0 => 32,
        GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K => 256,
        _ => 1,
    }
}

fn dequant_row(ty: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    match ty {
        GgmlType::F32 => {
            for (d, c) in dst.iter_mut().zip(src.chunks_exact(4)) {
                *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            Ok(())
        }
        GgmlType::BF16 => {
            for (d, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *d = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
            }
            Ok(())
        }
        GgmlType::F16 => {
            for (d, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *d = rustico_quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
            Ok(())
        }
        other => {
            dequantize(other, src, dst)?;
            Ok(())
        }
    }
}

fn encode_row(ty: GgmlType, src: &[f32]) -> Result<Vec<u8>> {
    match ty {
        GgmlType::F32 => {
            let mut out = Vec::with_capacity(src.len() * 4);
            for &v in src {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        GgmlType::F16 => {
            let mut out = Vec::with_capacity(src.len() * 2);
            for &v in src {
                out.extend_from_slice(&encode::f32_to_f16(v).to_le_bytes());
            }
            Ok(out)
        }
        GgmlType::BF16 => {
            let mut out = Vec::with_capacity(src.len() * 2);
            for &v in src {
                let b = (v.to_bits() >> 16) as u16;
                out.extend_from_slice(&b.to_le_bytes());
            }
            Ok(out)
        }
        other => Ok(encode::quantize(other, src)?),
    }
}

fn convert_tensor_parallel(
    src_ty: GgmlType,
    dst_ty: GgmlType,
    cols: usize,
    n_rows: usize,
    src_bytes: &[u8],
    n_threads: usize,
) -> Result<Vec<u8>> {
    let src_row_b = src_ty
        .row_bytes(cols as u64)
        .with_context(|| format!("invalid src row_bytes for {} cols={cols}", src_ty.name()))?
        as usize;
    let dst_row_b = dst_ty
        .row_bytes(cols as u64)
        .with_context(|| format!("invalid dst row_bytes for {} cols={cols}", dst_ty.name()))?
        as usize;

    let mut out = vec![0u8; n_rows * dst_row_b];
    let workers = n_threads.max(1).min(n_rows.max(1));
    let chunk_rows = n_rows.div_ceil(workers);

    std::thread::scope(|s| -> Result<()> {
        let mut handles = Vec::with_capacity(workers);
        for (wi, dst_chunk) in out.chunks_mut(chunk_rows * dst_row_b).enumerate() {
            let r0 = wi * chunk_rows;
            let nr = dst_chunk.len() / dst_row_b;
            let src_chunk = &src_bytes[r0 * src_row_b..(r0 + nr) * src_row_b];
            handles.push(s.spawn(move || -> Result<()> {
                let mut fbuf = vec![0f32; cols];
                for r in 0..nr {
                    dequant_row(
                        src_ty,
                        &src_chunk[r * src_row_b..(r + 1) * src_row_b],
                        &mut fbuf,
                    )?;
                    let enc = encode_row(dst_ty, &fbuf)?;
                    dst_chunk[r * dst_row_b..(r + 1) * dst_row_b].copy_from_slice(&enc);
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join().map_err(|_| anyhow::anyhow!("worker panicked"))??;
        }
        Ok(())
    })?;
    Ok(out)
}

pub fn run(a: &Args) -> Result<()> {
    let rules = parse_rules(&a.rules)?;
    let n_threads = a.threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
    });

    let m = if a.splits.is_empty() {
        GgufModel::open(&a.model)
    } else {
        let mut all = vec![a.model.clone()];
        all.extend_from_slice(&a.splits);
        GgufModel::open_files(&all)
    }
    .with_context(|| format!("opening {}", a.model.display()))?;

    let mut kv: Vec<(String, Value)> = m
        .header()
        .metadata()
        .iter()
        .filter(|(k, _)| !k.starts_with("split.") && !k.starts_with("quantize.imatrix."))
        .cloned()
        .collect();
    let ftype = match a.preset.as_str() {
        "b60-q4_0" | "q4_0" => 2u32, // MOSTLY_Q4_0
        "b60" => 15u32,              // MOSTLY_Q4_K_M
        "q8_0" => 7u32,              // MOSTLY_Q8_0
        _ => 2u32,
    };
    if let Some((_, v)) = kv.iter_mut().find(|(k, _)| k == "general.file_type") {
        *v = Value::U32(ftype);
    }

    let infos: Vec<&TensorInfo> = m.tensors().collect();
    let mut plan: Vec<(String, Vec<u64>, GgmlType)> = Vec::with_capacity(infos.len());
    let mut est_bytes = 0u64;
    for t in &infos {
        let dst_ty = pick_target_type(t, &a.preset, &rules)?;
        let cols = t.dims.first().copied().unwrap_or(1);
        let rows: u64 = t.dims.iter().skip(1).product::<u64>().max(1);
        est_bytes += dst_ty.row_bytes(cols).unwrap_or(0) * rows;
        plan.push((t.name.clone(), t.dims.clone(), dst_ty));
    }

    if let Some(parent) = a.out.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    eprintln!(
        "requant: {} tensors, preset={}, threads={}, estimated output {:.2} GiB → {}",
        infos.len(),
        a.preset,
        n_threads,
        est_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        a.out.display()
    );

    let file = std::io::BufWriter::with_capacity(
        8 << 20,
        std::fs::File::create(&a.out).with_context(|| a.out.display().to_string())?,
    );
    let mut w = StreamWriter::new(file, &kv, &plan)?;
    let t0 = Instant::now();
    let mut written = 0u64;
    let mut copied = 0usize;
    let mut converted = 0usize;

    for (i, (t, (name, dims, dst_ty))) in infos.iter().zip(&plan).enumerate() {
        let src = m
            .tensor_data(name)
            .with_context(|| format!("missing tensor data for {name}"))?;
        if t.ty == *dst_ty {
            w.write_tensor(src)?;
            written += src.len() as u64;
            copied += 1;
        } else {
            let cols = dims[0] as usize;
            let n_rows: usize = dims
                .iter()
                .skip(1)
                .map(|&d| d as usize)
                .product::<usize>()
                .max(1);
            let data = convert_tensor_parallel(t.ty, *dst_ty, cols, n_rows, src, n_threads)?;
            w.write_tensor(&data)?;
            written += data.len() as u64;
            converted += 1;
        }
        if (i + 1) % 50 == 0 || i + 1 == infos.len() {
            let dt = t0.elapsed().as_secs_f64().max(1e-6);
            eprintln!(
                "  [{:>4}/{}] {:.2} GiB ({:.0} MB/s) — {name} ({} → {})",
                i + 1,
                infos.len(),
                written as f64 / (1024.0 * 1024.0 * 1024.0),
                written as f64 / (1024.0 * 1024.0) / dt,
                t.ty.name(),
                dst_ty.name()
            );
        }
    }
    w.finish()?;
    eprintln!(
        "done in {:.1} s: {:.2} GiB written ({converted} re-quantized, {copied} copied unchanged)",
        t0.elapsed().as_secs_f64(),
        written as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustico_gguf::writer::GgufWriter;

    #[test]
    fn requant_b60_q4_0_roundtrip() {
        let mut w = GgufWriter::new();
        w.add_kv("general.architecture", Value::String("llama".into()))
            .add_kv("general.file_type", Value::U32(0));
        let cols = 256usize;
        let rows = 128usize;
        let mut mat = Vec::with_capacity(cols * rows * 4);
        for i in 0..(cols * rows) {
            let v = ((i % 31) as f32 - 15.0) * 0.05;
            mat.extend_from_slice(&v.to_le_bytes());
        }
        let norm: Vec<u8> = (0..cols).flat_map(|_| 1.0f32.to_le_bytes()).collect();
        w.add_tensor(
            "blk.0.attn_norm.weight",
            &[cols as u64],
            GgmlType::F32,
            norm,
        )
        .unwrap();
        w.add_tensor(
            "blk.0.attn_q.weight",
            &[cols as u64, rows as u64],
            GgmlType::F32,
            mat.clone(),
        )
        .unwrap();
        w.add_tensor(
            "output.weight",
            &[cols as u64, rows as u64],
            GgmlType::F32,
            mat,
        )
        .unwrap();

        let pid = std::process::id();
        let src_path = std::env::temp_dir().join(format!("rustico-req-src-{pid}.gguf"));
        let dst_path = std::env::temp_dir().join(format!("rustico-req-dst-{pid}.gguf"));
        std::fs::write(&src_path, w.to_bytes()).unwrap();

        run(&Args {
            model: src_path.clone(),
            splits: vec![],
            out: dst_path.clone(),
            preset: "b60-q4_0".into(),
            rules: vec![],
            threads: Some(2),
        })
        .unwrap();

        let out_m = GgufModel::open(&dst_path).unwrap();
        assert_eq!(
            out_m.tensor("blk.0.attn_norm.weight").unwrap().ty,
            GgmlType::F32
        );
        assert_eq!(
            out_m.tensor("blk.0.attn_q.weight").unwrap().ty,
            GgmlType::Q4_0
        );
        assert_eq!(out_m.tensor("output.weight").unwrap().ty, GgmlType::Q6_K);

        let _ = std::fs::remove_file(&src_path);
        let _ = std::fs::remove_file(&dst_path);
    }
}
