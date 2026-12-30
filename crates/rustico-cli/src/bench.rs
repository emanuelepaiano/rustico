//! `rustico bench`: prompt processing and generation speed at given context depths, measured like
//! `llama-bench` (random tokens, no sampling) so the numbers compare with the llama.cpp baseline
//! (`docs/bench/baseline-llamacpp.md`).
//!
//! For each depth `d`: a fresh context, `d` tokens prefilled in batches of `--batch`, then
//! `--tg` single-token steps (tg at depth d), then `--pp` tokens in batches (pp at depth d + tg).

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde_json::json;

use crate::gpu::GpuArgs;

#[derive(clap::Args)]
pub struct Args {
    /// First (or only) .gguf file of the model.
    #[arg(long)]
    model: PathBuf,
    /// Extra split files with non-standard names.
    #[arg(long = "split", value_name = "FILE")]
    splits: Vec<PathBuf>,
    /// Prompt tokens of the pp test (0 = skip).
    #[arg(long, default_value_t = 512)]
    pp: usize,
    /// Generated tokens of the tg test (0 = skip).
    #[arg(long, default_value_t = 128)]
    tg: usize,
    /// Context depths, comma separated (e.g. 0,4096,65536).
    #[arg(long, default_value = "0", value_delimiter = ',')]
    depth: Vec<usize>,
    /// Tokens per forward pass for the prefills.
    #[arg(long, default_value_t = 512)]
    batch: usize,
    /// Seed of the random tokens.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Step sizes of the verify-cost curve, comma separated (e.g. 1,2,4,8,16): at each depth, the
    /// time of one forward pass over k tokens with every token's logits, as a speculative
    /// verification does (`--verify-reps` passes each, after one warm-up).
    #[arg(long, value_delimiter = ',')]
    verify: Vec<usize>,
    /// Timed passes per step size of `--verify`.
    #[arg(long, default_value_t = 8)]
    verify_reps: usize,
    /// Feed the `--verify` passes with this text's tokens, in order, instead of random ones: the
    /// experts consecutive tokens of real text choose overlap, random ones almost never do.
    #[arg(long, value_name = "FILE")]
    verify_text: Option<PathBuf>,
    /// Print one JSON object per depth instead of the markdown table.
    #[arg(long)]
    json: bool,
    /// Run on the CPU alone, without a GPU.
    #[arg(long, conflicts_with_all = ["vulkan", "sycl"])]
    cpu: bool,
    /// Run on the Vulkan device with this index (see `rustico hw`); needs the `vulkan` feature.
    #[arg(long, value_name = "INDEX")]
    vulkan: Option<usize>,
    /// Run on the SYCL device with this index (see `rustico hw`); needs the `sycl` feature.
    #[arg(long, value_name = "INDEX")]
    sycl: Option<usize>,
    #[command(flatten)]
    gpu: GpuArgs,
}

/// Uniform token ids below `n_vocab` (xorshift64*).
struct Tokens(u64, u32);

/// The token ids of `--verify-text`, when given (enough for every pass, checked).
fn verify_tokens(a: &Args, m: &rustico_gguf::GgufModel) -> Result<Option<Vec<u32>>> {
    let Some(p) = &a.verify_text else {
        return Ok(None);
    };
    let text = std::fs::read_to_string(p).with_context(|| p.display().to_string())?;
    let ids = rustico_tokenizer::Tokenizer::from_gguf(m.header())?.encode(&text, false, false);
    let need: usize = a.verify.iter().map(|k| k * (a.verify_reps + 1)).sum();
    if ids.len() < need {
        bail!(
            "--verify-text has {} tokens, the passes need {need}",
            ids.len()
        );
    }
    Ok(Some(ids))
}

impl Tokens {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32 % self.1
    }

    fn take(&mut self, n: usize) -> Vec<u32> {
        (0..n).map(|_| self.next()).collect()
    }
}

pub fn run(a: &Args) -> Result<()> {
    if !crate::universal::wants_gpu(a.cpu, a.vulkan, a.sycl) {
        if crate::minicpm::is_minicpm(&a.model) {
            return bench_minicpm(a);
        }
        if crate::moe_arch::is_general_moe(&a.model) {
            return bench_general_moe(a);
        }
    }
    if crate::universal::detect_arch(&a.model).is_some() {
        return bench_universal(a);
    }
    #[cfg(any(feature = "cuda", feature = "sycl", feature = "vulkan"))]
    if crate::nemochonk::is_nemochonk(&a.model) {
        return bench_nemochonk(a);
    }
    if a.cpu {
        check(a)?;
        let (m, cfg) = crate::load::open(&a.model, &a.splits)?;
        let backend = crate::cpu::backend(&a.gpu, None)?;
        let model = rustico_model::qwen4exp::Model::load(backend, &m, &cfg)?;
        return measure(
            a,
            &model,
            verify_tokens(a, &m)?,
            |_| None,
            Hooks {
                sync: |_| Ok(()),
                profiler: |_, _, _, _| Ok(()),
            },
        );
    }
    if let Some(idx) = a.vulkan {
        #[cfg(feature = "vulkan")]
        {
            check(a)?;
            let (m, cfg) = crate::load::open(&a.model, &a.splits)?;
            let model = rustico_model::qwen4exp::Model::load(
                rustico_vulkan::VulkanBackend::new(idx)?
                    .with_engram_cache(rustico_moe::parse_size(&a.gpu.engram_cache)? as usize),
                &m,
                &cfg,
            )?;
            return measure(
                a,
                &model,
                verify_tokens(a, &m)?,
                |_| None,
                Hooks {
                    sync: |b| Ok(b.synchronize()?),
                    profiler: |_, _, _, _| Ok(()),
                },
            );
        }
        #[cfg(not(feature = "vulkan"))]
        bail!("built without the `vulkan` feature (device {idx})");
    }
    if let Some(idx) = a.sycl {
        #[cfg(feature = "sycl")]
        {
            check(a)?;
            let (m, cfg) = crate::load::open(&a.model, &a.splits)?;
            let model = rustico_model::qwen4exp::Model::load(
                rustico_sycl::SyclBackend::new(idx)?
                    .with_engram_cache(rustico_moe::parse_size(&a.gpu.engram_cache)? as usize),
                &m,
                &cfg,
            )?;
            return measure(
                a,
                &model,
                verify_tokens(a, &m)?,
                |_| None,
                Hooks {
                    sync: |b| Ok(b.synchronize()?),
                    // `RUSTICO_SYCL_PROFILE` with `RUSTICO_PROFILE_TG=1`: the generation alone
                    profiler: |b, on, title, tokens| {
                        b.synchronize()?;
                        if on {
                            rustico_sycl::profile_reset();
                        } else {
                            rustico_sycl::profile_tokens(tokens);
                            rustico_sycl::profile_window(title);
                        }
                        Ok(())
                    },
                },
            );
        }
        #[cfg(not(feature = "sycl"))]
        bail!("built without the `sycl` feature (device {idx})");
    }
    #[cfg(not(feature = "cuda"))]
    bail!("built without CUDA: use --cpu");
    #[cfg(feature = "cuda")]
    {
        check(a)?;
        let (m, cfg) = crate::load::open(&a.model, &a.splits)?;
        let (model, _plan) = crate::gpu::load(&a.gpu, &m, &cfg, a.batch)?;
        measure(
            a,
            &model,
            verify_tokens(a, &m)?,
            |model| {
                let pool = model.backend().pool_stats();
                let (free, total) = model.backend().device().mem_info().ok()?;
                Some((pool.peak_in_use, pool.reserved, (total - free) as u64))
            },
            Hooks {
                sync: |b| Ok(b.synchronize()?),
                profiler: |b, on, _, _| Ok(b.profiler(on)?),
            },
        )?;
        crate::gpu::finish(&a.gpu, &model, &m)?;
        Ok(())
    }
}

fn check(a: &Args) -> Result<()> {
    let verify: usize = a.verify.iter().map(|k| k * (a.verify_reps + 1)).sum();
    let deepest = a.depth.iter().max().copied().unwrap_or(0) + a.tg + a.pp + verify;
    if a.gpu.ctx < deepest {
        bail!(
            "--ctx {} is below the deepest test ({deepest} tokens)",
            a.gpu.ctx
        );
    }
    if a.batch == 0 {
        bail!("--batch must be at least 1");
    }
    if a.verify.iter().any(|&k| k == 0 || k > a.batch) {
        bail!("--verify step sizes must be between 1 and --batch");
    }
    Ok(())
}

/// Memory figures of a backend, when it has them: (pool peak, pool reserved, device used) bytes.
type MemInfo = Option<(usize, usize, u64)>;

/// Backend-specific hooks of the bench: wait for the device, toggle the profiler.
struct Hooks<B> {
    sync: fn(&B) -> Result<()>,
    /// Start (true) or stop (false) the profile; on stop, the window's title and token count.
    profiler: fn(&B, bool, &str, usize) -> Result<()>,
}

fn measure<B: rustico_backend::Backend>(
    a: &Args,
    model: &rustico_model::qwen4exp::Model<'_, B>,
    text: Option<Vec<u32>>,
    mem: impl Fn(&rustico_model::qwen4exp::Model<'_, B>) -> MemInfo,
    hooks: Hooks<B>,
) -> Result<()>
where
    B::Error: std::error::Error + Send + Sync + 'static,
{
    use rustico_model::qwen4exp::Logits;

    let n_vocab = model.dims.n_vocab as u32;
    let mut ws = model.workspace(a.batch)?;
    let mut logits = vec![0.0f32; model.dims.n_vocab];
    if !a.json {
        println!(
            "| depth | pp | pp tok/s | tg | tg tok/s | depth fill s | pool peak GB | device used GB |"
        );
        println!("|--:|--:|--:|--:|--:|--:|--:|--:|");
    }
    for &d in &a.depth {
        let mut toks = Tokens(a.seed.wrapping_add(d as u64) | 1, n_vocab);
        let mut st = model.new_state()?;
        let prefill = |st: &mut _, ws: &mut _, n: usize, toks: &mut Tokens| -> Result<f64> {
            let t = Instant::now();
            let mut left = n;
            while left > 0 {
                let b = toks.take(left.min(a.batch));
                model.forward(st, ws, &b, Logits::None, &mut [])?;
                left -= b.len();
            }
            (hooks.sync)(model.backend())?;
            Ok(t.elapsed().as_secs_f64())
        };
        let fill = prefill(&mut st, &mut ws, d, &mut toks)?;
        let mut tg = f64::NAN;
        // `RUSTICO_PROFILE_TG=1`: capture only the generation (nsys --capture-range=cudaProfilerApi).
        let profile = std::env::var("RUSTICO_PROFILE_TG").is_ok_and(|v| v == "1");
        if profile {
            (hooks.profiler)(model.backend(), true, "", 0)?;
        }
        if a.tg > 0 {
            let t = Instant::now();
            for _ in 0..a.tg {
                let tok = [toks.next()];
                model.forward(&mut st, &mut ws, &tok, Logits::Last, &mut logits)?;
            }
            tg = a.tg as f64 / t.elapsed().as_secs_f64();
        }
        if profile {
            (hooks.profiler)(model.backend(), false, "tg", a.tg)?;
        }
        let pp = if a.pp > 0 {
            a.pp as f64 / prefill(&mut st, &mut ws, a.pp, &mut toks)?
        } else {
            f64::NAN
        };
        // the verify-cost curve, after pp (which it would slow down): ms per pass of k tokens with
        // all logits, like a speculative check
        let mut curve = Vec::new();
        let mut at = 0usize; // next --verify-text token
        for &k in &a.verify {
            let mut all = vec![0.0f32; k * model.dims.n_vocab];
            let mut pass = |st: &mut _, ws: &mut _| -> Result<()> {
                let b = match &text {
                    Some(t) => {
                        at += k;
                        t[at - k..at].to_vec()
                    }
                    None => toks.take(k),
                };
                model.forward(st, ws, &b, Logits::All, &mut all)?;
                Ok(())
            };
            pass(&mut st, &mut ws)?; // warm-up
            (hooks.sync)(model.backend())?;
            // with `RUSTICO_PROFILE_TG=1`, one profile window per step size (k tokens per pass)
            if profile {
                (hooks.profiler)(model.backend(), true, "", 0)?;
            }
            let t = Instant::now();
            for _ in 0..a.verify_reps {
                pass(&mut st, &mut ws)?;
            }
            (hooks.sync)(model.backend())?;
            if profile {
                let title = format!("verify k={k}, per pass");
                (hooks.profiler)(model.backend(), false, &title, a.verify_reps)?;
            }
            curve.push((
                k,
                t.elapsed().as_secs_f64() * 1e3 / a.verify_reps.max(1) as f64,
            ));
        }
        let (peak_b, reserved_b, used_b) = mem(model).unwrap_or_default();
        let used = used_b as f64 / 1e9;
        let peak = peak_b as f64 / 1e9;
        if a.json {
            println!(
                "{}",
                json!({
                    "depth": d, "pp": a.pp, "pp_tok_s": pp, "tg": a.tg, "tg_tok_s": tg,
                    "depth_fill_s": fill, "pool_peak_bytes": peak_b,
                    "pool_reserved_bytes": reserved_b, "device_used_bytes": used_b,
                    "verify_ms": curve.iter().map(|&(k, ms)| json!({"k": k, "ms": ms})).collect::<Vec<_>>(),
                })
            );
        } else {
            println!(
                "| {d} | {} | {pp:.1} | {} | {tg:.2} | {fill:.1} | {peak:.2} | {used:.2} |",
                a.pp, a.tg
            );
            if let Some(&(_, one)) = curve.iter().find(|x| x.0 == 1).or(curve.first()) {
                for &(k, ms) in &curve {
                    println!(
                        "|   verify k={k} | {ms:.2} ms per pass | {:.2}× the first | {:.2} ms per token |",
                        ms / one,
                        ms / k as f64
                    );
                }
            }
        }
        drop(st);
    }
    Ok(())
}

fn bench_minicpm(a: &Args) -> Result<()> {
    check(a)?;
    let m = if a.splits.is_empty() {
        rustico_gguf::GgufModel::open(&a.model)
    } else {
        let mut all = vec![a.model.clone()];
        all.extend_from_slice(&a.splits);
        rustico_gguf::GgufModel::open_files(&all)
    }
    .with_context(|| format!("opening {}", a.model.display()))?;
    let mut runner = crate::minicpm::Runner::load(&m, a.gpu.slot_ctx(), a.gpu.cpu_threads)?;
    let n_vocab = runner.net.config().n_vocab as u32;
    let chunk = a.batch.clamp(1, crate::minicpm::MAX_CHUNK);
    let mut st = runner.net.new_state();
    if !a.json {
        println!("| depth | pp | pp tok/s | tg | tg tok/s | depth fill s |");
        println!("|--:|--:|--:|--:|--:|--:|");
    }
    for &depth in &a.depth {
        let mut toks = Tokens(a.seed.wrapping_add(depth as u64) | 1, n_vocab);
        st.reset();
        let t_fill = Instant::now();
        if depth > 0 {
            let fill = toks.take(depth);
            for part in fill.chunks(chunk) {
                runner.net.forward(&mut st, part, false)?;
            }
        }
        let fill = if depth > 0 {
            t_fill.elapsed().as_secs_f64()
        } else {
            0.0
        };
        let tg = if a.tg > 0 {
            let t0 = Instant::now();
            for _ in 0..a.tg {
                let tok = [toks.next()];
                runner.net.forward(&mut st, &tok, true)?;
            }
            a.tg as f64 / t0.elapsed().as_secs_f64()
        } else {
            f64::NAN
        };
        let pp = if a.pp > 0 {
            st.truncate(depth);
            let prompt = toks.take(a.pp);
            let t0 = Instant::now();
            for (i, part) in prompt.chunks(chunk).enumerate() {
                let last = (i + 1) * chunk >= prompt.len();
                runner.net.forward(&mut st, part, last)?;
            }
            a.pp as f64 / t0.elapsed().as_secs_f64()
        } else {
            f64::NAN
        };
        if a.json {
            println!(
                r#"{{"depth":{depth},"pp":{},"pp_tok_s":{pp:.2},"tg":{},"tg_tok_s":{tg:.2},"depth_fill_s":{fill:.3}}}"#,
                a.pp, a.tg
            );
        } else {
            println!(
                "| {depth} | {} | {pp:.1} | {} | {tg:.2} | {fill:.1} |",
                a.pp, a.tg
            );
        }
    }
    Ok(())
}

fn bench_general_moe(a: &Args) -> Result<()> {
    check(a)?;
    let m = if a.splits.is_empty() {
        rustico_gguf::GgufModel::open(&a.model)
    } else {
        let mut all = vec![a.model.clone()];
        all.extend_from_slice(&a.splits);
        rustico_gguf::GgufModel::open_files(&all)
    }
    .with_context(|| format!("opening {}", a.model.display()))?;
    let mut runner = crate::moe_arch::Runner::load(&m, a.gpu.slot_ctx(), a.gpu.cpu_threads)?;
    let n_vocab = runner.net.config().n_vocab as u32;
    let chunk = a.batch.clamp(1, crate::moe_arch::MAX_CHUNK);
    let mut st = runner.net.new_state();
    if !a.json {
        println!("| depth | pp | pp tok/s | tg | tg tok/s | depth fill s |");
        println!("|--:|--:|--:|--:|--:|--:|");
    }
    for &depth in &a.depth {
        let mut toks = Tokens(a.seed.wrapping_add(depth as u64) | 1, n_vocab);
        st.reset();
        let t_fill = Instant::now();
        if depth > 0 {
            let fill = toks.take(depth);
            for part in fill.chunks(chunk) {
                runner.net.forward(&mut st, part, false)?;
            }
        }
        let fill = if depth > 0 {
            t_fill.elapsed().as_secs_f64()
        } else {
            0.0
        };
        let tg = if a.tg > 0 {
            let t0 = Instant::now();
            for _ in 0..a.tg {
                let tok = [toks.next()];
                runner.net.forward(&mut st, &tok, true)?;
            }
            a.tg as f64 / t0.elapsed().as_secs_f64()
        } else {
            f64::NAN
        };
        let pp = if a.pp > 0 {
            st.truncate(depth);
            let prompt = toks.take(a.pp);
            let t0 = Instant::now();
            for (i, part) in prompt.chunks(chunk).enumerate() {
                let last = (i + 1) * chunk >= prompt.len();
                runner.net.forward(&mut st, part, last)?;
            }
            a.pp as f64 / t0.elapsed().as_secs_f64()
        } else {
            f64::NAN
        };
        if a.json {
            println!(
                r#"{{"depth":{depth},"pp":{},"pp_tok_s":{pp:.2},"tg":{},"tg_tok_s":{tg:.2},"depth_fill_s":{fill:.3}}}"#,
                a.pp, a.tg
            );
        } else {
            println!(
                "| {depth} | {} | {pp:.1} | {} | {tg:.2} | {fill:.1} |",
                a.pp, a.tg
            );
        }
    }
    Ok(())
}

fn bench_universal(a: &Args) -> Result<()> {
    check(a)?;
    let m = if a.splits.is_empty() {
        rustico_gguf::GgufModel::open(&a.model)
    } else {
        let mut all = vec![a.model.clone()];
        all.extend_from_slice(&a.splits);
        rustico_gguf::GgufModel::open_files(&all)
    }
    .with_context(|| format!("opening {}", a.model.display()))?;
    if a.cpu {
        return bench_universal_on(a, &m, rustico_cpu::CpuBackend::new());
    }
    if let Some(idx) = a.vulkan {
        #[cfg(feature = "vulkan")]
        return bench_universal_on(a, &m, rustico_vulkan::VulkanBackend::new(idx)?);
        #[cfg(not(feature = "vulkan"))]
        bail!("built without the `vulkan` feature (device {idx})");
    }
    if let Some(idx) = a.sycl {
        #[cfg(feature = "sycl")]
        {
            if !rustico_sycl::is_stub()
                && rustico_model::Arch::from_header(m.header())
                    .is_some_and(rustico_model::Arch::is_inkling2)
            {
                return bench_sycl_inkling2(a, &m, idx);
            }
            return bench_universal_on(a, &m, rustico_sycl::SyclBackend::new(idx)?);
        }
        #[cfg(not(feature = "sycl"))]
        bail!("built without the `sycl` feature (device {idx})");
    }
    #[cfg(feature = "cuda")]
    {
        bench_universal_on(
            a,
            &m,
            rustico_cuda::CudaBackend::new(0, a.gpu.vram_bytes()? as usize)?,
        )
    }
    #[cfg(not(feature = "cuda"))]
    bench_universal_on(a, &m, rustico_cpu::CpuBackend::new())
}

fn bench_universal_on<B: rustico_backend::Backend>(
    a: &Args,
    m: &rustico_gguf::GgufModel,
    backend: B,
) -> Result<()> {
    let mut runner = crate::universal::UniversalRunner::load(backend, m, a.gpu.slot_ctx())?;
    let n_vocab = runner.n_vocab as u32;
    let chunk = a.batch.clamp(1, crate::universal::MAX_CHUNK);
    let mut st = runner.new_state_inner();
    if !a.json {
        println!("| depth | pp | pp tok/s | tg | tg tok/s | depth fill s |");
        println!("|--:|--:|--:|--:|--:|--:|");
    }
    for &depth in &a.depth {
        let mut toks = Tokens(a.seed.wrapping_add(depth as u64) | 1, n_vocab);
        st.reset();
        let t_fill = Instant::now();
        if depth > 0 {
            let fill = toks.take(depth);
            for part in fill.chunks(chunk) {
                runner.forward_inner(&mut st, part, false)?;
            }
        }
        let fill = if depth > 0 {
            t_fill.elapsed().as_secs_f64()
        } else {
            0.0
        };
        let cp = rustico_engine::Forward::checkpoint(&mut runner, &st)?;
        let tg = if a.tg > 0 {
            let t0 = Instant::now();
            for _ in 0..a.tg {
                let tok = [toks.next()];
                runner.forward_inner(&mut st, &tok, true)?;
            }
            a.tg as f64 / t0.elapsed().as_secs_f64()
        } else {
            f64::NAN
        };
        let pp = if a.pp > 0 {
            rustico_engine::Forward::rewind(&mut runner, &mut st, &cp)?;
            let prompt = toks.take(a.pp);
            let t0 = Instant::now();
            for (i, part) in prompt.chunks(chunk).enumerate() {
                let last = (i + 1) * chunk >= prompt.len();
                runner.forward_inner(&mut st, part, last)?;
            }
            a.pp as f64 / t0.elapsed().as_secs_f64()
        } else {
            f64::NAN
        };
        if a.json {
            println!(
                r#"{{"depth":{depth},"pp":{},"pp_tok_s":{pp:.2},"tg":{},"tg_tok_s":{tg:.2},"depth_fill_s":{fill:.3}}}"#,
                a.pp, a.tg
            );
        } else {
            println!(
                "| {depth} | {} | {pp:.1} | {} | {tg:.2} | {fill:.1} |",
                a.pp, a.tg
            );
        }
    }
    Ok(())
}

#[cfg(feature = "sycl")]
fn bench_sycl_inkling2(a: &Args, m: &rustico_gguf::GgufModel, device_idx: usize) -> Result<()> {
    let mut runner = crate::universal::SyclInklingRunner::load(device_idx, m, a.gpu.slot_ctx())?;
    let n_vocab = runner.n_vocab as u32;
    let chunk = a.batch.clamp(1, crate::universal::MAX_CHUNK);
    let mut st = runner.net.new_state()?;
    if !a.json {
        println!("| depth | pp | pp tok/s | tg | tg tok/s | depth fill s |");
        println!("|--:|--:|--:|--:|--:|--:|");
    }
    for &depth in &a.depth {
        let mut toks = Tokens(a.seed.wrapping_add(depth as u64) | 1, n_vocab);
        runner.net.reset_state(&mut st)?;
        let t_fill = Instant::now();
        if depth > 0 {
            let fill = toks.take(depth);
            for part in fill.chunks(chunk) {
                runner.net.forward(&mut st, part, false)?;
            }
        }
        let fill = if depth > 0 {
            t_fill.elapsed().as_secs_f64()
        } else {
            0.0
        };
        let cp = runner.net.checkpoint(&st)?;
        let tg = if a.tg > 0 {
            let t0 = Instant::now();
            for _ in 0..a.tg {
                let tok = [toks.next()];
                runner.net.forward(&mut st, &tok, true)?;
            }
            a.tg as f64 / t0.elapsed().as_secs_f64()
        } else {
            f64::NAN
        };
        let pp = if a.pp > 0 {
            runner.net.rewind(&mut st, &cp)?;
            let prompt = toks.take(a.pp);
            let t0 = Instant::now();
            for (i, part) in prompt.chunks(chunk).enumerate() {
                let last = (i + 1) * chunk >= prompt.len();
                runner.net.forward(&mut st, part, last)?;
            }
            a.pp as f64 / t0.elapsed().as_secs_f64()
        } else {
            f64::NAN
        };
        if a.json {
            println!(
                r#"{{"depth":{depth},"pp":{},"pp_tok_s":{pp:.2},"tg":{},"tg_tok_s":{tg:.2},"depth_fill_s":{fill:.3}}}"#,
                a.pp, a.tg
            );
        } else {
            println!(
                "| {depth} | {} | {pp:.1} | {} | {tg:.2} | {fill:.1} |",
                a.pp, a.tg
            );
        }
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "sycl", feature = "vulkan"))]
fn bench_nemochonk(a: &Args) -> Result<()> {
    crate::nemochonk::refuse(&[(a.cpu, "--cpu")])?;
    check(a)?;
    if let Some(idx) = a.vulkan {
        #[cfg(feature = "vulkan")]
        {
            let dev = rustico_vulkan::nemochonk::VulkanNemo::new(idx)?;
            let memory = crate::gpu::device_memory(false, Some(idx), None);
            return bench_nemochonk_on(a, dev, memory);
        }
        #[cfg(not(feature = "vulkan"))]
        bail!("built without the `vulkan` feature (device {idx})");
    }
    if let Some(idx) = a.sycl {
        #[cfg(feature = "sycl")]
        {
            let dev = rustico_sycl::SyclDevice::new(idx)?;
            let memory = crate::gpu::device_memory(false, None, Some(idx));
            return bench_nemochonk_on(a, dev, memory);
        }
        #[cfg(not(feature = "sycl"))]
        bail!("built without the `sycl` feature (device {idx})");
    }
    #[cfg(feature = "cuda")]
    {
        let dev = rustico_cuda::nemochonk::CudaNemo::new(0)?;
        let memory = crate::gpu::device_memory(false, None, None);
        bench_nemochonk_on(a, dev, memory)
    }
    #[cfg(not(feature = "cuda"))]
    bail!("built without CUDA: add --sycl N or --vulkan N")
}

#[cfg(any(feature = "cuda", feature = "sycl", feature = "vulkan"))]
fn bench_nemochonk_on<D: rustico_nemochonk::NemoDevice>(
    a: &Args,
    dev: D,
    memory: Option<(u64, u64)>,
) -> Result<()> {
    use rustico_engine::scheduler::Forward;

    let m = if a.splits.is_empty() {
        rustico_gguf::GgufModel::open(&a.model)
    } else {
        let mut all = vec![a.model.clone()];
        all.extend_from_slice(&a.splits);
        rustico_gguf::GgufModel::open_files(&all)
    }
    .with_context(|| format!("opening {}", a.model.display()))?;
    let threads = a
        .gpu
        .cpu_threads
        .unwrap_or_else(|| rustico_cpu::threads::physical_cores().len().max(1));
    let chunk = a.batch.clamp(1, crate::nemochonk::MAX_CHUNK);
    let max_draft = a
        .verify
        .iter()
        .copied()
        .max()
        .unwrap_or(0)
        .saturating_sub(1);
    let text = verify_tokens(a, &m)?;
    let mut runner = crate::nemochonk::load(
        &m,
        &crate::nemochonk::LoadOptions {
            memory,
            vram_budget: rustico_moe::parse_budget(&a.gpu.vram_budget)?,
            ram_budget: a.gpu.ram_bytes()?,
            ctx: a.gpu.ctx,
            n_seq: 1,
            chunk,
            threads,
            max_draft,
            usage: Some(crate::nemochonk::usage_path(&a.model)),
            adapt: crate::nemochonk::adapts(a.gpu.expert_cache.as_deref())?,
            cache_k: crate::inspect::cache_type(&a.gpu.cache_type_k)?,
            cache_v: crate::inspect::cache_type(&a.gpu.cache_type_v)?,
            adaptive_topk: None,
            mtp_file: None,
            draft_vocab: None,
        },
        dev,
    )?;
    let n_vocab = runner.n_vocab() as u32;
    let mut logits = vec![0.0f32; runner.n_vocab()];
    if !a.json {
        println!(
            "| depth | pp | pp tok/s | tg | tg tok/s | depth fill s | pool peak GB | device used GB |"
        );
        println!("|--:|--:|--:|--:|--:|--:|--:|--:|");
    }
    for &d in &a.depth {
        let mut toks = Tokens(a.seed.wrapping_add(d as u64) | 1, n_vocab);
        let mut st = runner.new_state()?;
        let fill_t = Instant::now();
        if d > 0 {
            let b = toks.take(d);
            runner.forward(&mut st, &b, None)?;
        }
        let fill = fill_t.elapsed().as_secs_f64();
        let tg = if a.tg > 0 {
            let t = Instant::now();
            for _ in 0..a.tg {
                let tok = [toks.next()];
                if runner.forward_argmax(&mut st, &tok)?.is_none() {
                    runner.forward(&mut st, &tok, Some(&mut logits))?;
                }
            }
            a.tg as f64 / t.elapsed().as_secs_f64()
        } else {
            f64::NAN
        };
        let pp = if a.pp > 0 {
            let t = Instant::now();
            let b = toks.take(a.pp);
            runner.forward(&mut st, &b, None)?;
            a.pp as f64 / t.elapsed().as_secs_f64()
        } else {
            f64::NAN
        };
        let mut curve = Vec::new();
        let mut at = 0usize;
        for &k in &a.verify {
            let mut ids = vec![0u32; k];
            let mut all = vec![0.0f32; k * runner.n_vocab()];
            let mut pass = |st: &mut _| -> Result<()> {
                let b = match &text {
                    Some(t) => {
                        at += k;
                        t[at - k..at].to_vec()
                    }
                    None => toks.take(k),
                };
                if !runner.verify_argmax(st, &b, &mut ids)? {
                    runner.verify(st, &b, &mut all)?;
                }
                Ok(())
            };
            pass(&mut st)?; // warm-up
            let t = Instant::now();
            for _ in 0..a.verify_reps {
                pass(&mut st)?;
            }
            curve.push((
                k,
                t.elapsed().as_secs_f64() * 1e3 / a.verify_reps.max(1) as f64,
            ));
        }
        if a.json {
            println!(
                "{}",
                json!({
                    "depth": d, "pp": a.pp, "pp_tok_s": pp, "tg": a.tg, "tg_tok_s": tg,
                    "depth_fill_s": fill, "pool_peak_bytes": 0,
                    "pool_reserved_bytes": 0, "device_used_bytes": 0,
                    "verify_ms": curve.iter().map(|&(k, ms)| json!({"k": k, "ms": ms})).collect::<Vec<_>>(),
                })
            );
        } else {
            println!(
                "| {d} | {} | {pp:.1} | {} | {tg:.2} | {fill:.1} | 0.00 | 0.00 |",
                a.pp, a.tg
            );
            if let Some(&(_, one)) = curve.iter().find(|x| x.0 == 1).or(curve.first()) {
                for &(k, ms) in &curve {
                    println!(
                        "|   verify k={k} | {ms:.2} ms per pass | {:.2}× the first | {:.2} ms per token |",
                        ms / one,
                        ms / k as f64
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::Tokens;

    #[test]
    fn tokens_are_in_range_and_reproducible() {
        let a = Tokens(43, 1000).take(500);
        assert!(a.iter().all(|&t| t < 1000));
        assert_eq!(a, Tokens(43, 1000).take(500));
        assert_ne!(a[..10], Tokens(45, 1000).take(10)[..]);
    }
}
