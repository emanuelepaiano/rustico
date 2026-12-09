//! `rustico bench-experts`: bandwidth of the CPU expert kernels on the model's real experts.
//!
//! Emulates decode with every expert a cache miss: per token and per layer, `n_used` experts
//! drawn at random (one token, the `CpuExperts` path). Reports GB/s of expert bytes read and the
//! time per token, for each thread count and page kind.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rustico_cpu::hwbench::{HostBuffer, Pages};
use rustico_cpu::kernels::experts::{CpuExperts, ExpertLayer, ExpertTensor, Pair};
use rustico_cpu::kernels::implementation;
use rustico_cpu::threads::{ThreadPool, physical_cores};
use rustico_gguf::GgufModel;

#[derive(clap::Args)]
pub struct Args {
    #[arg(long)]
    model: PathBuf,
    /// Thread counts to try (comma separated).
    #[arg(long, default_value = "1,2,4,6,8")]
    threads: String,
    /// Layers used (each copy for hugepages costs their expert bytes in RAM).
    #[arg(long, default_value_t = 20)]
    layers: usize,
    /// First layer used.
    #[arg(long, default_value_t = 0)]
    skip: usize,
    /// Tokens per measurement.
    #[arg(long, default_value_t = 32)]
    tokens: usize,
    /// Page kinds: mmap (the model file), huge (anonymous copy with THP), small (anonymous copy,
    /// 4 KiB pages).
    #[arg(long, default_value = "mmap,huge")]
    pages: String,
    /// Always the same experts (they stay in the CPU caches): measures compute, not RAM.
    #[arg(long)]
    hot: bool,
    /// Do not pin the threads (one logical CPU per physical core otherwise; needed above the
    /// number of physical cores).
    #[arg(long)]
    no_pin: bool,
}

struct Layer<'m> {
    gate: (rustico_gguf::GgmlType, usize, usize, &'m [u8]),
    up: (rustico_gguf::GgmlType, usize, usize, &'m [u8]),
    down: (rustico_gguf::GgmlType, usize, usize, &'m [u8]),
}

fn tensor<'m>(
    m: &'m GgufModel,
    name: &str,
) -> Result<(rustico_gguf::GgmlType, usize, usize, &'m [u8])> {
    let t = m.tensor(name).with_context(|| format!("missing {name}"))?;
    Ok((
        t.ty,
        t.dims[1] as usize,
        t.dims[0] as usize,
        m.tensor_data(name).context("tensor data")?,
    ))
}

type Raw<'m> = (rustico_gguf::GgmlType, usize, usize, &'m [u8]);

fn et<'a>(t: &Raw<'_>, data: &'a [u8]) -> ExpertTensor<'a> {
    ExpertTensor {
        ty: t.0,
        rows: t.1,
        cols: t.2,
        data,
    }
}

fn rng(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

pub fn run(a: &Args) -> Result<()> {
    let m = GgufModel::open(&a.model).with_context(|| format!("opening {}", a.model.display()))?;
    let cfg = rustico_model::ModelConfig::from_header(m.header())?;
    let (n_expert, n_used) = (cfg.moe.n_expert as usize, cfg.moe.n_expert_used as usize);
    let first = a.skip.min(cfg.n_layer() as usize - 1);
    let n_layers = a.layers.min(cfg.n_layer() as usize - first);
    let mut layers = Vec::new();
    for l in first..first + n_layers {
        layers.push(Layer {
            gate: tensor(&m, &format!("blk.{l}.ffn_gate_exps.weight"))?,
            up: tensor(&m, &format!("blk.{l}.ffn_up_exps.weight"))?,
            down: tensor(&m, &format!("blk.{l}.ffn_down_exps.weight"))?,
        });
    }
    let threads: Vec<usize> = a
        .threads
        .split(',')
        .map(|t| t.trim().parse())
        .collect::<Result<_, _>>()?;
    let cores = physical_cores();
    let ne = cfg.n_embd as usize;
    let x: Vec<f32> = (0..ne)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
        .collect();

    println!(
        "## CPU experts: {n_layers} layers, {n_used} random experts of {n_expert} per layer, \
         {} tokens\n",
        a.tokens
    );
    let tys: std::collections::BTreeSet<String> = layers
        .iter()
        .flat_map(|l| [l.gate.0, l.up.0, l.down.0])
        .map(|t| format!("{t:?} {}", implementation(t)))
        .collect();
    println!(
        "Kernels: {}.\n",
        tys.into_iter().collect::<Vec<_>>().join(", ")
    );
    println!("| pages | threads | GB/s | ms/token ({n_layers} layers) |");
    println!("|---|---:|---:|---:|");

    for kind in a.pages.split(',').map(str::trim) {
        // Copies for the anonymous kinds; `bufs` keeps them alive.
        let mut bufs: Vec<HostBuffer> = Vec::new();
        let pages = match kind {
            "mmap" => None,
            "huge" => Some(Pages::Huge),
            "small" => Some(Pages::Small),
            k => bail!("unknown page kind {k}"),
        };
        if let Some(p) = pages {
            for l in &layers {
                for t in [&l.gate, &l.up, &l.down] {
                    bufs.push(HostBuffer::copy_of(t.3, p)?);
                }
            }
        }
        let el: Vec<ExpertLayer<'_>> = layers
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let src = |k: usize, t: &[u8]| -> (*const u8, usize) {
                    match bufs.get(3 * i + k) {
                        Some(b) => (b.as_bytes().as_ptr(), t.len()),
                        None => (t.as_ptr(), t.len()),
                    }
                };
                let mk = |k: usize, t: &Raw<'_>| {
                    let (p, n) = src(k, t.3);
                    // SAFETY: `p` points at `n` bytes of the model mmap or of a copy in `bufs`,
                    // both alive (and unchanged) until the end of this page kind.
                    et(t, unsafe { std::slice::from_raw_parts(p, n) })
                };
                ExpertLayer {
                    gate: mk(0, &l.gate),
                    up: mk(1, &l.up),
                    down: mk(2, &l.down),
                }
            })
            .collect();
        for l in &el {
            l.check()?;
        }
        let expert_bytes: Vec<usize> = el.iter().map(|l| l.expert_bytes()).collect();
        for &t in &threads {
            let pool = ThreadPool::new(t, if !a.no_pin { Some(&cores[..]) } else { None });
            let cpu = CpuExperts::new(pool);
            let mut out = vec![0f32; n_used * ne];
            let mut seed = 0x1234_5678u64;
            let mut step = |bytes: &mut usize| {
                for (li, l) in el.iter().enumerate() {
                    let mut pairs = Vec::with_capacity(n_used);
                    while pairs.len() < n_used {
                        let e = if a.hot {
                            pairs.len() as u32
                        } else {
                            (rng(&mut seed) % n_expert as u64) as u32
                        };
                        if pairs.iter().all(|p: &Pair| p.expert != e) {
                            pairs.push(Pair {
                                expert: e,
                                token: 0,
                                slot: pairs.len() as u32,
                            });
                        }
                    }
                    cpu.run(l, &x, &pairs, &mut out);
                    *bytes += n_used * expert_bytes[li];
                }
            };
            let mut warm = 0;
            for _ in 0..4 {
                step(&mut warm);
            }
            let mut bytes = 0;
            let t0 = Instant::now();
            for _ in 0..a.tokens {
                step(&mut bytes);
            }
            let dt = t0.elapsed().as_secs_f64();
            println!(
                "| {kind} | {t} | {:.1} | {:.2} |",
                bytes as f64 / dt / 1e9,
                dt * 1e3 / a.tokens as f64
            );
        }
    }
    Ok(())
}
