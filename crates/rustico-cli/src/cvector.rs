//! Inference-time activation steering (`--control-vector`) and contrastive control-vector
//! generator (`rustico control-vector`).
//!
//! Produces and consumes `llama.cpp`-compatible GGUF files (`direction.1` .. `direction.N`, F32).

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rustico_backend::Backend;
use rustico_cpu::CpuBackend;
use rustico_gguf::GgufModel;
use rustico_model::{ControlVector, SteeringMode};
use rustico_tokenizer::Tokenizer;

/// CLI value enum for `--steering-mode`.
#[derive(clap::ValueEnum, Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CliSteeringMode {
    /// Additive steering: `x += scale * direction`.
    #[default]
    Add,
    /// Directional projection / orthogonalization: `x -= scale * (x · v_hat) * v_hat`.
    Project,
}

impl From<CliSteeringMode> for SteeringMode {
    fn from(m: CliSteeringMode) -> Self {
        match m {
            CliSteeringMode::Add => SteeringMode::Add,
            CliSteeringMode::Project => SteeringMode::Project,
        }
    }
}

/// Shared CLI flags flattened into `rustico run` and `rustico serve`.
#[derive(clap::Args, Clone, Debug, Default)]
pub struct SteeringArgs {
    /// Control vector GGUF (`direction.1`..`direction.N`, llama.cpp compatible) for activation
    /// steering at inference time.
    #[arg(long, value_name = "FILE")]
    pub control_vector: Option<PathBuf>,
    /// Multiplier for `--control-vector` (in `add` mode: step size; in `project` mode: `1.0`
    /// removes the full projection onto the direction, `0.0` disables steering).
    #[arg(
        long,
        default_value_t = 1.0,
        requires = "control_vector",
        allow_hyphen_values = true
    )]
    pub control_vector_scale: f32,
    /// 1-indexed inclusive layer range `START..END` where `--control-vector` is applied
    /// (default: all layers present in the GGUF).
    #[arg(long, value_name = "START..END", requires = "control_vector")]
    pub control_vector_layers: Option<String>,
    /// How `--control-vector` modifies each layer's residual stream: `add` (CAA) or `project`
    /// (directional orthogonalization).
    #[arg(long, value_enum, default_value = "add", requires = "control_vector")]
    pub steering_mode: CliSteeringMode,
}

impl SteeringArgs {
    /// Loads the configured control vector for a model with `(n_layers, n_embd)`, or returns
    /// `Ok(None)` when `--control-vector` was not passed.
    pub fn load(&self, n_layers: usize, n_embd: usize) -> Result<Option<ControlVector>> {
        let Some(path) = &self.control_vector else {
            return Ok(None);
        };
        let range = match &self.control_vector_layers {
            Some(s) => Some(ControlVector::parse_layer_range(s)?),
            None => None,
        };
        let mode: SteeringMode = self.steering_mode.into();
        let cv = ControlVector::load(
            path,
            n_layers,
            n_embd,
            self.control_vector_scale,
            mode,
            range,
        )
        .with_context(|| format!("loading control vector {}", path.display()))?;
        eprintln!(
            "control-vector: {}/{} layers, mode={:?}, scale={:.2} ({})",
            cv.active_layers(),
            n_layers,
            cv.mode,
            cv.scale,
            path.display()
        );
        Ok(Some(cv))
    }
}

/// Arguments for `rustico control-vector`.
#[derive(clap::Args)]
pub struct Args {
    /// Model GGUF file (first split if multi-file).
    #[arg(long)]
    pub model: PathBuf,
    /// Extra split files with non-standard names.
    #[arg(long = "split", value_name = "FILE")]
    pub splits: Vec<PathBuf>,
    /// Text file with positive-class prompts (one per non-empty line; lines starting with `#` are
    /// ignored). The resulting direction points from `--neg` toward `--pos`.
    #[arg(long, value_name = "FILE")]
    pub pos: PathBuf,
    /// Text file with negative-class prompts (one per non-empty line).
    #[arg(long, value_name = "FILE")]
    pub neg: PathBuf,
    /// Output control-vector GGUF path.
    #[arg(long, value_name = "FILE")]
    pub out: PathBuf,
    /// Wrap each prompt with the model's chat template as a user turn.
    #[arg(long)]
    pub chat: bool,
    #[command(flatten)]
    pub chat_opts: crate::chatopts::ChatArgs,
    /// Context length allocated for prompt evaluation.
    #[arg(long, default_value_t = 2048)]
    pub ctx: usize,
    /// Run on CPU alone.
    #[arg(long)]
    pub cpu: bool,
    /// Run on Vulkan device index.
    #[arg(long, value_name = "INDEX")]
    pub vulkan: Option<usize>,
    /// Run on SYCL device index.
    #[arg(long, value_name = "INDEX")]
    pub sycl: Option<usize>,
    /// CPU threads (default: physical cores).
    #[arg(short, long)]
    pub threads: Option<usize>,
}

fn read_prompt_lines(path: &Path) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading prompt list {}", path.display()))?;
    let lines: Vec<String> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(ToOwned::to_owned)
        .collect();
    if lines.is_empty() {
        bail!("prompt file {} has no non-empty lines", path.display());
    }
    Ok(lines)
}

fn tokenize_prompts(
    a: &Args,
    m: &GgufModel,
    tok: &Tokenizer,
    lines: &[String],
) -> Result<Vec<Vec<u32>>> {
    let ct = if a.chat {
        Some(
            a.chat_opts
                .template(m.header(), tok)?
                .context("model has no chat template")?,
        )
    } else {
        None
    };
    let mut out = Vec::with_capacity(lines.len());
    for line in lines {
        let text = match &ct {
            Some(ct) => {
                let vars = a
                    .chat_opts
                    .render_vars(serde_json::json!([{"role": "user", "content": line}]))?;
                ct.render(&vars)?
            }
            None => line.clone(),
        };
        let mut ids = tok.encode(&text, true, a.chat);
        if let [x, y, ..] = ids[..]
            && x == y
            && tok.bos == Some(x)
        {
            ids.remove(0);
        }
        if ids.is_empty() {
            bail!("prompt {line:?} tokenized to 0 tokens");
        }
        out.push(ids);
    }
    Ok(out)
}

fn mean_hiddens(
    prompts: &[Vec<u32>],
    mut run_one: impl FnMut(&[u32]) -> Result<Vec<Vec<f32>>>,
) -> Result<Vec<Vec<f32>>> {
    let mut acc: Vec<Vec<f64>> = Vec::new();
    for (idx, ids) in prompts.iter().enumerate() {
        let hiddens = run_one(ids).with_context(|| format!("evaluating prompt #{}", idx + 1))?;
        if acc.is_empty() {
            acc = hiddens.iter().map(|v| vec![0.0f64; v.len()]).collect();
        }
        if hiddens.len() != acc.len() {
            bail!(
                "inconsistent layer count across prompts: got {}, expected {}",
                hiddens.len(),
                acc.len()
            );
        }
        for (dst, src) in acc.iter_mut().zip(&hiddens) {
            for (a, &b) in dst.iter_mut().zip(src) {
                *a += b as f64;
            }
        }
    }
    let inv = 1.0 / prompts.len() as f64;
    Ok(acc
        .into_iter()
        .map(|row| row.into_iter().map(|v| (v * inv) as f32).collect())
        .collect())
}

pub fn run(a: &Args) -> Result<()> {
    let t0 = Instant::now();
    let pos_lines = read_prompt_lines(&a.pos)?;
    let neg_lines = read_prompt_lines(&a.neg)?;

    let m = if a.splits.is_empty() {
        GgufModel::open(&a.model)
    } else {
        let mut all = vec![a.model.clone()];
        all.extend_from_slice(&a.splits);
        GgufModel::open_files(&all)
    }
    .with_context(|| format!("opening {}", a.model.display()))?;

    let arch = m.header().architecture().unwrap_or("unknown").to_owned();
    let tok = Tokenizer::from_gguf(m.header())?;
    let pos_ids = tokenize_prompts(a, &m, &tok, &pos_lines)?;
    let neg_ids = tokenize_prompts(a, &m, &tok, &neg_lines)?;
    eprintln!(
        "control-vector: capturing {} pos + {} neg prompts on {arch}...",
        pos_ids.len(),
        neg_ids.len()
    );

    let (pos_means, neg_means) = capture_all(a, &m, &pos_ids, &neg_ids)?;
    let dirs = ControlVector::from_contrastive(&pos_means, &neg_means);
    ControlVector::save_gguf(&a.out, &arch, &dirs)?;
    let e = dirs.first().map_or(0, Vec::len);
    eprintln!(
        "wrote {} ({} layers × {} embd, F32) in {:.1} s",
        a.out.display(),
        dirs.len(),
        e,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

type ContrastiveMeans = (Vec<Vec<f32>>, Vec<Vec<f32>>);

fn capture_universal<B: Backend>(
    m: &GgufModel,
    backend: B,
    ctx: usize,
    pos_ids: &[Vec<u32>],
    neg_ids: &[Vec<u32>],
) -> Result<ContrastiveMeans> {
    let mut runner = crate::universal::UniversalRunner::load(backend, m, ctx)?;
    let mut st = runner.new_state_inner();
    let mut run_one = |ids: &[u32]| -> Result<Vec<Vec<f32>>> {
        st.reset();
        runner.capture_last_hiddens(&mut st, ids)
    };
    let pos = mean_hiddens(pos_ids, &mut run_one)?;
    let neg = mean_hiddens(neg_ids, &mut run_one)?;
    Ok((pos, neg))
}

fn capture_qwen4<B: Backend>(
    m: &GgufModel,
    cfg: &rustico_model::ModelConfig,
    backend: B,
    pos_ids: &[Vec<u32>],
    neg_ids: &[Vec<u32>],
) -> Result<ContrastiveMeans>
where
    B::Error: std::error::Error + Send + Sync + 'static,
{
    let model = rustico_model::qwen4exp::Model::load(backend, m, cfg)?;
    let max_len = pos_ids
        .iter()
        .chain(neg_ids)
        .map(Vec::len)
        .max()
        .unwrap_or(1)
        .max(1);
    let mut ws = model.workspace(max_len)?;
    let mut run_one = |ids: &[u32]| -> Result<Vec<Vec<f32>>> {
        let mut st = model.new_state()?;
        model.begin_capture();
        model.forward(
            &mut st,
            &mut ws,
            ids,
            rustico_model::qwen4exp::Logits::None,
            &mut [],
        )?;
        Ok(model.take_capture())
    };
    let pos = mean_hiddens(pos_ids, &mut run_one)?;
    let neg = mean_hiddens(neg_ids, &mut run_one)?;
    Ok((pos, neg))
}

#[cfg(any(feature = "cuda", feature = "sycl", feature = "vulkan"))]
fn capture_nemochonk_on<D: rustico_nemochonk::NemoDevice>(
    a: &Args,
    m: &GgufModel,
    dev: D,
    memory: Option<(u64, u64)>,
    pos_ids: &[Vec<u32>],
    neg_ids: &[Vec<u32>],
) -> Result<ContrastiveMeans> {
    let threads = a
        .threads
        .unwrap_or_else(|| rustico_cpu::threads::physical_cores().len().max(1));
    let mut runner = crate::nemochonk::load(
        m,
        &crate::nemochonk::LoadOptions {
            memory,
            vram_budget: rustico_moe::parse_budget("auto")?,
            ram_budget: None,
            ctx: a.ctx,
            n_seq: 1,
            chunk: crate::nemochonk::MAX_CHUNK,
            threads,
            max_draft: 0,
            usage: Some(crate::nemochonk::usage_path(&a.model)),
            adapt: false,
            cache_k: rustico_gguf::GgmlType::Q8_0,
            cache_v: rustico_gguf::GgmlType::Q8_0,
            adaptive_topk: None,
            mtp_file: None,
            draft_vocab: None,
        },
        dev,
    )?;
    let mut run_one = |ids: &[u32]| -> Result<Vec<Vec<f32>>> { runner.capture_last_hiddens(ids) };
    let pos = mean_hiddens(pos_ids, &mut run_one)?;
    let neg = mean_hiddens(neg_ids, &mut run_one)?;
    Ok((pos, neg))
}

fn capture_all(
    a: &Args,
    m: &GgufModel,
    pos_ids: &[Vec<u32>],
    neg_ids: &[Vec<u32>],
) -> Result<ContrastiveMeans> {
    #[cfg(any(feature = "cuda", feature = "sycl", feature = "vulkan"))]
    if crate::nemochonk::is_nemochonk(&a.model) {
        if let Some(idx) = a.vulkan {
            #[cfg(feature = "vulkan")]
            return capture_nemochonk_on(
                a,
                m,
                rustico_vulkan::nemochonk::VulkanNemo::new(idx)?,
                crate::gpu::device_memory(false, Some(idx), None),
                pos_ids,
                neg_ids,
            );
            #[cfg(not(feature = "vulkan"))]
            bail!("built without the `vulkan` feature (device {idx})");
        }
        if let Some(idx) = a.sycl {
            #[cfg(feature = "sycl")]
            return capture_nemochonk_on(
                a,
                m,
                rustico_sycl::SyclDevice::new(idx)?,
                crate::gpu::device_memory(false, None, Some(idx)),
                pos_ids,
                neg_ids,
            );
            #[cfg(not(feature = "sycl"))]
            bail!("built without the `sycl` feature (device {idx})");
        }
        #[cfg(feature = "cuda")]
        return capture_nemochonk_on(
            a,
            m,
            rustico_cuda::nemochonk::CudaNemo::new(0)?,
            crate::gpu::device_memory(false, None, None),
            pos_ids,
            neg_ids,
        );
        #[cfg(not(feature = "cuda"))]
        bail!("nemochonk control-vector requires --sycl N or --vulkan N");
    }

    if crate::universal::detect_arch(&a.model).is_none()
        && !crate::minicpm::is_minicpm(&a.model)
        && !crate::moe_arch::is_general_moe(&a.model)
    {
        let cfg = rustico_model::ModelConfig::from_header(m.header())?;
        if a.cpu {
            return capture_qwen4(m, &cfg, CpuBackend::new(), pos_ids, neg_ids);
        }
        if let Some(idx) = a.vulkan {
            #[cfg(feature = "vulkan")]
            return capture_qwen4(
                m,
                &cfg,
                rustico_vulkan::VulkanBackend::new(idx)?,
                pos_ids,
                neg_ids,
            );
            #[cfg(not(feature = "vulkan"))]
            bail!("built without the `vulkan` feature (device {idx})");
        }
        if let Some(idx) = a.sycl {
            #[cfg(feature = "sycl")]
            return capture_qwen4(
                m,
                &cfg,
                rustico_sycl::SyclBackend::new(idx)?,
                pos_ids,
                neg_ids,
            );
            #[cfg(not(feature = "sycl"))]
            bail!("built without the `sycl` feature (device {idx})");
        }
        #[cfg(feature = "cuda")]
        return capture_qwen4(
            m,
            &cfg,
            rustico_cuda::CudaBackend::new(0, 0)?,
            pos_ids,
            neg_ids,
        );
        #[cfg(not(feature = "cuda"))]
        return capture_qwen4(m, &cfg, CpuBackend::new(), pos_ids, neg_ids);
    }

    if !crate::universal::wants_gpu(a.cpu, a.vulkan, a.sycl) {
        if crate::minicpm::is_minicpm(&a.model) {
            let mut runner = crate::minicpm::Runner::load(m, a.ctx, a.threads)?;
            let mut st = runner.net.new_state();
            let mut run_one = |ids: &[u32]| -> Result<Vec<Vec<f32>>> {
                st.reset();
                runner.net.begin_capture();
                runner.net.forward(&mut st, ids, false)?;
                Ok(runner.net.take_capture())
            };
            let pos = mean_hiddens(pos_ids, &mut run_one)?;
            let neg = mean_hiddens(neg_ids, &mut run_one)?;
            return Ok((pos, neg));
        }
        if crate::moe_arch::is_general_moe(&a.model) {
            let mut runner = crate::moe_arch::Runner::load(m, a.ctx, a.threads)?;
            let mut st = runner.net.new_state();
            let mut run_one = |ids: &[u32]| -> Result<Vec<Vec<f32>>> {
                st.reset();
                runner.net.begin_capture();
                runner.net.forward(&mut st, ids, false)?;
                Ok(runner.net.take_capture())
            };
            let pos = mean_hiddens(pos_ids, &mut run_one)?;
            let neg = mean_hiddens(neg_ids, &mut run_one)?;
            return Ok((pos, neg));
        }
    }
    if a.cpu {
        return capture_universal(m, CpuBackend::new(), a.ctx, pos_ids, neg_ids);
    }
    if let Some(idx) = a.vulkan {
        #[cfg(feature = "vulkan")]
        return capture_universal(
            m,
            rustico_vulkan::VulkanBackend::new(idx)?,
            a.ctx,
            pos_ids,
            neg_ids,
        );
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
                let mut runner = crate::universal::SyclInklingRunner::load(idx, m, a.ctx)?;
                let mut st = runner.net.new_state()?;
                let mut run_one = |ids: &[u32]| -> Result<Vec<Vec<f32>>> {
                    runner.net.reset_state(&mut st)?;
                    runner.net.begin_capture();
                    runner.net.forward(&mut st, ids, false)?;
                    Ok(runner.net.take_capture())
                };
                let pos = mean_hiddens(pos_ids, &mut run_one)?;
                let neg = mean_hiddens(neg_ids, &mut run_one)?;
                return Ok((pos, neg));
            }
            return capture_universal(
                m,
                rustico_sycl::SyclBackend::new(idx)?,
                a.ctx,
                pos_ids,
                neg_ids,
            );
        }
        #[cfg(not(feature = "sycl"))]
        bail!("built without the `sycl` feature (device {idx})");
    }
    #[cfg(feature = "cuda")]
    {
        capture_universal(
            m,
            rustico_cuda::CudaBackend::new(0, 0)?,
            a.ctx,
            pos_ids,
            neg_ids,
        )
    }
    #[cfg(not(feature = "cuda"))]
    capture_universal(m, CpuBackend::new(), a.ctx, pos_ids, neg_ids)
}
