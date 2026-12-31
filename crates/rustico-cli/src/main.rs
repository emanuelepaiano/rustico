// The CPU-only build compiles out the GPU paths and the code only they call.
#![cfg_attr(
    not(any(feature = "cuda", feature = "sycl", feature = "vulkan")),
    allow(dead_code)
)]
mod bench;
mod bench_experts;
mod chatopts;
mod config_yaml;
mod convert_dflash;
mod convert_nemochonk;
mod cpu;
mod cvector;
mod deepseek41;
mod describe;
mod drafter;
mod gpu;
mod hardware;
mod inspect;
mod load;
mod log;
mod minicpm;
mod moe_arch;
#[cfg(any(feature = "cuda", feature = "sycl", feature = "vulkan"))]
mod nemochonk;
mod ngram_build;
mod perplexity;
mod profile;
mod quantize;
mod requant;
mod run;
mod safetensors;
mod serve;
mod tune;
mod universal;
mod vision;

use std::path::PathBuf;

use anyhow::Result;
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "rustico",
    version,
    about = "MoE-offloading LLM inference engine"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum ConfigCmd {
    /// Validate a `models.yaml`: references, names, files, and the memory each model needs.
    Check {
        #[arg(long, value_name = "FILE")]
        config: PathBuf,
        /// Do not look for the model files (check the structure only).
        #[arg(long)]
        no_files: bool,
    },
}

#[derive(Subcommand)]
enum Cmd {
    /// Hardware micro-benchmarks: RAM read bandwidth, PCIe and VRAM bandwidth.
    Hw {
        /// RAM buffer size in GiB.
        #[arg(long, default_value_t = 4)]
        ram_gib: usize,
        /// Transfer size in MiB for PCIe tests.
        #[arg(long, default_value_t = 512)]
        xfer_mib: usize,
        /// Repetitions (best is reported).
        #[arg(long, default_value_t = 5)]
        iters: usize,
        /// Skip GPU tests.
        #[arg(long)]
        no_gpu: bool,
        /// Instead of the normal run, allocate N GiB and report bandwidth per 1 GiB slice
        /// (detects asymmetric "flex mode" DIMM configurations).
        #[arg(long)]
        scan_gib: Option<usize>,
        /// Threads used by --scan-gib.
        #[arg(long, default_value_t = 8)]
        threads: usize,
    },
    /// Prompt processing and generation speed at context depths (like llama-bench).
    Bench(bench::Args),
    /// Bandwidth of the CPU expert kernels on the model's experts (decode, all cache misses).
    BenchExperts(bench_experts::Args),
    /// Tokenize text with the model's tokenizer and print ids and pieces.
    Tokenize {
        #[arg(long)]
        model: PathBuf,
        /// Parse control tokens written in the text (e.g. `<|im_start|>`).
        #[arg(long)]
        special: bool,
        /// Only print the ids.
        #[arg(long)]
        ids: bool,
        /// Wrap the text as a user message with the model's chat template (implies --special).
        #[arg(long)]
        chat: bool,
        #[command(flatten)]
        chat_opts: chatopts::ChatArgs,
        /// Text to tokenize; `@path` reads a file.
        text: String,
    },
    /// Generate text from one or more prompts (GPU with the hybrid MoE; --cpu: reference).
    Run(Box<run::Args>),
    /// Describe an image with the vision tower and the model (M15, experimental).
    Describe(describe::Args),
    /// HTTP server: OpenAI-compatible API (/v1/chat/completions, /v1/completions, /v1/models)
    /// and /health, /props, /tokenize, /detokenize.
    Serve(Box<serve::Args>),
    /// Pick the serving flags for a usage profile by measuring candidate configurations.
    Tune(tune::Args),
    /// List the usage profiles of `serve --profile` and the values they set.
    Profiles,
    /// `models.yaml`: several models for one server (see docs/config.example.yaml).
    #[command(subcommand)]
    Config(ConfigCmd),
    /// Router alone: forwards OpenAI-style requests to the upstream engines of a router.toml
    /// (no model is loaded).
    Router {
        #[arg(long)]
        config: PathBuf,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Required as `Authorization: Bearer …` on every endpoint but /health.
        #[arg(long)]
        api_key: Option<String>,
    },
    /// Convert a DFlash 2 block drafter (safetensors folder) to GGUF.
    ConvertDflash(convert_dflash::Args),
    /// Convert Mistral's NemoChonk safetensors release into a GGUF.
    ConvertNemochonk(convert_nemochonk::Args),
    /// Quantize a BF16 safetensors checkpoint to GGUF for a chosen backend.
    Quantize(quantize::Args),
    /// Re-quantize any GGUF into a B60-friendly Q4_0 / Q4_K / Q8_0 GGUF (streaming, multi-threaded).
    Requant(requant::Args),
    /// Build a `llama.cpp`-compatible control vector GGUF from contrastive `--pos` / `--neg` prompt files.
    ControlVector(cvector::Args),
    /// Build a static n-gram cache (for speculative drafts) from a text corpus.
    NgramBuild(ngram_build::Args),
    /// Perplexity of a text file, computed as llama-perplexity does (CPU reference graph).
    Perplexity(perplexity::Args),
    /// Print GGUF metadata, tensor layout and memory breakdown (Markdown).
    Inspect {
        /// Path to a .gguf file.
        #[arg(long)]
        model: PathBuf,
        /// Array elements shown per metadata value.
        #[arg(long, default_value_t = 8)]
        max_array: usize,
        /// Maximum characters shown per metadata value.
        #[arg(long, default_value_t = 160)]
        max_str: usize,
        /// Also list every tensor.
        #[arg(long)]
        tensors: bool,
        /// Print the parsed ModelConfig instead, loading all splits and checking tensor shapes.
        #[arg(long)]
        config: bool,
        /// Extra split files with non-standard names (with --config).
        #[arg(long = "split", value_name = "FILE")]
        splits: Vec<PathBuf>,
        /// Print the raw `tokenizer.chat_template` and exit.
        #[arg(long)]
        chat_template: bool,
        /// Print the memory placement plan for this VRAM budget (e.g. 5.5G, or `auto`: the memory
        /// free on the device) instead.
        #[arg(long, value_name = "SIZE")]
        vram_budget: Option<String>,
        /// RAM budget of the plan (e.g. 24G); `auto`: no limit.
        #[arg(long, value_name = "SIZE", default_value = "auto")]
        ram_budget: String,
        /// Context length of the plan.
        #[arg(long, default_value_t = 65536)]
        ctx: usize,
        /// Cap of the VRAM expert cache (default: all that is left).
        #[arg(long, value_name = "SIZE")]
        expert_cache: Option<String>,
        /// K cache type of the plan: f32, f16, q8_0, q4_0 (default as `rustico run`).
        #[arg(long, default_value = "q8_0")]
        cache_type_k: String,
        /// V cache type of the plan.
        #[arg(long, default_value = "q8_0")]
        cache_type_v: String,
        /// K/V rows in vram, ram (pinned), or auto (vram while they fit).
        #[arg(long, default_value = "auto")]
        kv_offload: String,
        /// Largest batch (prefill chunk) of the plan.
        #[arg(long, default_value_t = 512)]
        batch: usize,
        /// Sequences kept at once.
        #[arg(long, default_value_t = 1)]
        seqs: usize,
        /// Load the MTP block (speculative decoding).
        #[arg(long)]
        mtp: bool,
        /// Multimodal projector (`mmproj-*.gguf`): include transient encoder memory in the plan.
        #[arg(long)]
        mmproj: Option<PathBuf>,
    },
}

fn main() -> Result<()> {
    log::init();
    let matches = Cli::command().get_matches();
    let cli = Cli::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());
    match cli.cmd {
        Cmd::Tune(a) => tune::run(&a),
        Cmd::Config(ConfigCmd::Check { config, no_files }) => {
            config_yaml::check(&config, !no_files)
        }
        Cmd::Profiles => {
            print!("{}\n{}", profile::table(), hardware::table());
            Ok(())
        }
        Cmd::Hw {
            scan_gib: Some(n),
            threads,
            iters,
            ..
        } => scan(n, threads, iters),
        Cmd::Hw {
            ram_gib,
            xfer_mib,
            iters,
            no_gpu,
            ..
        } => hw(ram_gib, xfer_mib, iters, no_gpu),
        Cmd::Bench(a) => bench::run(&a),
        Cmd::BenchExperts(a) => bench_experts::run(&a),
        Cmd::Tokenize {
            model,
            special,
            ids,
            chat,
            chat_opts,
            text,
        } => tokenize(
            &model,
            &load::text_arg(&text)?,
            special,
            ids,
            chat,
            &chat_opts,
        ),
        Cmd::Run(a) => run::run(*a, matches.subcommand_matches("run").expect("run matches")),
        Cmd::Describe(a) => describe::run(&a),
        Cmd::Serve(a) => serve::run(
            *a,
            matches.subcommand_matches("serve").expect("serve matches"),
        ),
        Cmd::Router {
            config,
            host,
            port,
            api_key,
        } => {
            let text = std::fs::read_to_string(&config)?;
            let cfg = rustico_server::router::RouterConfig::parse(&text)?;
            let addr: std::net::SocketAddr = format!("{host}:{port}").parse()?;
            eprintln!(
                "router: {} upstream(s), {} alias(es); listening on http://{addr}",
                cfg.upstreams.len(),
                cfg.aliases.len()
            );
            rustico_server::router::serve_standalone(cfg, addr, api_key)?;
            Ok(())
        }
        Cmd::ConvertDflash(a) => convert_dflash::run(&a),
        Cmd::ConvertNemochonk(a) => convert_nemochonk::run(&a),
        Cmd::Quantize(a) => quantize::run(&a),
        Cmd::Requant(a) => requant::run(&a),
        Cmd::ControlVector(a) => cvector::run(&a),
        Cmd::NgramBuild(a) => ngram_build::run(&a),
        Cmd::Perplexity(a) => perplexity::run(&a),
        Cmd::Inspect {
            model,
            chat_template: true,
            ..
        } => {
            let f = rustico_gguf::GgufFile::open(&model)?;
            let t = f
                .header
                .get_str("tokenizer.chat_template")
                .ok_or_else(|| anyhow::anyhow!("no tokenizer.chat_template"))?;
            print!("{t}");
            Ok(())
        }
        Cmd::Inspect {
            model,
            config: true,
            splits,
            ..
        } => inspect::config(&model, &splits),
        Cmd::Inspect {
            model,
            vram_budget: Some(vram_budget),
            ram_budget,
            ctx,
            expert_cache,
            cache_type_k,
            cache_type_v,
            kv_offload,
            batch,
            seqs,
            mtp,
            mmproj,
            ..
        } => inspect::plan(
            &model,
            &inspect::PlanArgs {
                vram_budget,
                ram_budget,
                ctx,
                expert_cache,
                cache_type_k,
                cache_type_v,
                kv_offload,
                batch,
                seqs,
                mtp,
                mmproj,
            },
        ),
        Cmd::Inspect {
            model,
            max_array,
            max_str,
            tensors,
            ..
        } => inspect::run(
            &model,
            &inspect::Options {
                max_array,
                max_str,
                all_tensors: tensors,
            },
        ),
    }
}

fn scan(gib: usize, threads: usize, iters: usize) -> Result<()> {
    use rustico_cpu::hwbench::{HostBuffer, Pages, read_bandwidth_range};
    let buf = HostBuffer::new(gib << 30, Pages::Small)?;
    println!("| slice (GiB) | GB/s ({threads} threads) |");
    println!("|---:|---:|");
    for i in 0..gib {
        let bw = read_bandwidth_range(&buf, i << 30, 1 << 30, threads, iters);
        println!("| {i} | {bw:.1} |");
    }
    Ok(())
}

fn hw(ram_gib: usize, xfer_mib: usize, iters: usize, no_gpu: bool) -> Result<()> {
    use rustico_cpu::hwbench::{HostBuffer, Pages, read_bandwidth};

    let ncpu = std::thread::available_parallelism()?.get();
    println!("## RAM read bandwidth ({ram_gib} GiB buffer, best of {iters})\n");
    println!("| threads | 4 KiB pages (GB/s) | THP (GB/s) |");
    println!("|---:|---:|---:|");
    let small = HostBuffer::new(ram_gib << 30, Pages::Small)?;
    let huge = HostBuffer::new(ram_gib << 30, Pages::Huge)?;
    let mut t = 1;
    while t <= ncpu {
        let a = read_bandwidth(&small, t, iters);
        let b = read_bandwidth(&huge, t, iters);
        println!("| {t} | {a:.1} | {b:.1} |");
        t = if t < 8 { t + 1 } else { t + 4 };
    }
    drop((small, huge));

    #[cfg(feature = "sycl")]
    if !no_gpu {
        println!("\n## SYCL devices\n");
        const GIB: f64 = (1u64 << 30) as f64;
        if rustico_sycl::is_stub() {
            println!("(host stub: built without oneAPI, nothing runs on a GPU)");
        }
        for (i, n) in rustico_sycl::devices().iter().enumerate() {
            let backend = rustico_sycl::device_backend(i).unwrap_or_default();
            let mem = match rustico_sycl::device_memory(i) {
                Some((t, 0)) => format!(", {:.1} GiB", t as f64 / GIB),
                Some((t, f)) => format!(
                    ", {:.1} GiB ({:.1} GiB free)",
                    t as f64 / GIB,
                    f as f64 / GIB
                ),
                None => String::new(),
            };
            println!("- [{i}] {n} — {backend}{mem}");
        }
        println!(
            "\nThe same card is listed once per runtime backend; pick it with `--sycl <index>`. \
             On the Arc Pro B60, OpenCL decodes ~5% faster and Level Zero prefills ~2% faster \
             (docs/sycl-setup.md)."
        );
    }
    #[cfg(feature = "vulkan")]
    if !no_gpu {
        println!("\n## Vulkan devices\n");
        for d in rustico_vulkan::enumerate()? {
            println!(
                "- [{}] {} ({}), {:.1} GiB, subgroup {}{}, fp16 {} int8 {} dot {}, coop matrix: {}",
                d.index,
                d.name,
                if d.discrete {
                    "discrete"
                } else {
                    "integrated/other"
                },
                d.vram_bytes as f64 / (1u64 << 30) as f64,
                d.subgroup_size,
                d.subgroup_size_range
                    .map_or(String::new(), |(a, b)| format!(" ({a}..{b})")),
                d.fp16,
                d.int8,
                d.int_dot,
                if d.coop_matrix.is_empty() {
                    "none".to_owned()
                } else {
                    format!("{} shapes", d.coop_matrix.len())
                }
            );
        }
    }
    #[cfg(feature = "cuda")]
    if !no_gpu {
        use rustico_cuda::hwbench::{device_summary, transfer_bandwidth};
        let d = device_summary(0)?;
        println!(
            "\n## GPU: {} — {:.2} GiB total, {:.2} GiB free\n",
            d.name,
            d.total_mem as f64 / (1u64 << 30) as f64,
            d.free_mem as f64 / (1u64 << 30) as f64
        );
        let r = transfer_bandwidth(0, xfer_mib << 20, iters)?;
        println!("| transfer ({xfer_mib} MiB) | GB/s |");
        println!("|---|---:|");
        println!("| H2D pinned | {:.1} |", r.h2d_pinned);
        println!("| D2H pinned | {:.1} |", r.d2h_pinned);
        println!("| H2D pageable | {:.1} |", r.h2d_pageable);
        println!("| D2D copy (read+write) | {:.1} |", r.d2d);
    }
    #[cfg(not(feature = "cuda"))]
    let _ = (xfer_mib, no_gpu);
    Ok(())
}

fn tokenize(
    model: &std::path::Path,
    text: &str,
    special: bool,
    ids_only: bool,
    chat: bool,
    chat_opts: &chatopts::ChatArgs,
) -> Result<()> {
    let f = rustico_gguf::GgufFile::open(model)?;
    let t = rustico_tokenizer::Tokenizer::from_gguf(&f.header)?;
    let ids = if chat {
        let ct = chat_opts
            .template(&f.header, &t)?
            .ok_or_else(|| anyhow::anyhow!("model has no chat template"))?;
        let vars = chat_opts.render_vars(serde_json::json!([{"role": "user", "content": text}]))?;
        let prompt = ct.render(&vars)?;
        if !ids_only {
            println!("{prompt}\n---");
        }
        t.encode(&prompt, true, true)
    } else {
        t.encode(text, true, special)
    };
    if ids_only {
        let s: Vec<String> = ids.iter().map(u32::to_string).collect();
        println!("{}", s.join(" "));
        return Ok(());
    }
    for id in &ids {
        let piece = String::from_utf8_lossy(&t.token_bytes(*id, true)).into_owned();
        println!("{id:>7} {piece:?}");
    }
    println!("{} tokens", ids.len());
    Ok(())
}
