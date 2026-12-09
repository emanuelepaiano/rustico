//! GPU options shared by the commands that run the model: the memory plan under
//! `--vram-budget` decides the expert cache, the CPU threads run the missed experts.

use std::path::PathBuf;

#[derive(clap::Args, Clone, Debug)]
pub struct GpuArgs {
    /// VRAM budget (e.g. 5.8G); the plan keeps the expert cache inside it.
    #[arg(long, default_value = "5.8G")]
    pub vram_budget: String,
    /// Context length the plan reserves the KV cache for.
    #[arg(long, default_value_t = 8192)]
    pub ctx: usize,
    /// Cap of the VRAM expert cache (default: all that the plan leaves).
    #[arg(long, value_name = "SIZE")]
    pub expert_cache: Option<String>,
    /// CPU threads for the missed experts (default: calibrated at start-up).
    #[arg(long)]
    pub cpu_threads: Option<usize>,
    /// Expert frequency statistics: loaded to warm the cache up, saved at exit.
    #[arg(long, value_name = "FILE")]
    pub expert_stats: Option<PathBuf>,
    /// Copy the experts into hugepage memory instead of reading the mmap.
    #[arg(long)]
    pub hugepages: bool,
    /// Lock the experts in RAM.
    #[arg(long)]
    pub mlock: bool,
    /// Batch size from which a layer's experts are uploaded and run on the GPU.
    #[arg(long, default_value_t = 32)]
    pub prefill_gpu_min_tokens: usize,
}

#[cfg(feature = "cuda")]
pub use imp::*;

#[cfg(feature = "cuda")]
mod imp {
    use anyhow::{Context, Result};
    use rustico_cpu::kernels::experts::{
        ExpertLayer, ExpertTensor, HostOptions, calibrate_threads,
    };
    use rustico_cuda::{CudaBackend, CudaOptions, ExpertPlacement};
    use rustico_gguf::GgufModel;
    use rustico_model::ModelConfig;
    use rustico_model::qwen4exp::{Dims, Model};
    use rustico_moe::{Plan, PlanOptions, parse_size};

    use super::GpuArgs;

    /// The plan, then the model on the hybrid CUDA backend, warmed up from the statistics.
    pub fn load<'m>(
        a: &GpuArgs,
        m: &'m GgufModel,
        cfg: &ModelConfig,
    ) -> Result<(Model<'m, CudaBackend>, Plan)> {
        let d = Dims::from_config(cfg);
        let mut po = PlanOptions::new(parse_size(&a.vram_budget)?, a.ctx);
        po.expert_cache = a.expert_cache.as_deref().map(parse_size).transpose()?;
        let plan = rustico_moe::plan(m.tensors(), &d, &po)?;
        let slots = plan.slots_per_layer();
        let threads = match a.cpu_threads {
            Some(t) => t,
            None => calibrate(m, cfg)?,
        };
        let mut o = CudaOptions::new((po.vram_budget - po.reserve) as usize);
        o.experts = ExpertPlacement::Hybrid {
            slots_per_layer: slots,
        };
        o.cpu_threads = threads;
        o.host = HostOptions {
            hugepages: a.hugepages,
            mlock: a.mlock,
        };
        o.prefill_gpu_min_tokens = a.prefill_gpu_min_tokens;
        let model = Model::load(CudaBackend::with_options(0, o)?, m, cfg)?;
        let warm = match &a.expert_stats {
            Some(p) if p.exists() => model.backend().warm_up_experts(p, model.moe_layers())?,
            _ => 0,
        };
        eprintln!(
            "plan: {} expert slots per layer ({:.0} MiB, {:.1}% of the expert bytes), \
             {threads} CPU threads, {warm} experts warmed up; {:.2} GB in the VRAM pool",
            slots,
            plan.expert_cache as f64 / (1 << 20) as f64,
            100.0 * plan.cached_fraction(),
            model.backend().pool_stats().in_use as f64 / 1e9
        );
        Ok((model, plan))
    }

    /// Cache statistics and their persistence.
    pub fn finish(a: &GpuArgs, model: &Model<'_, CudaBackend>, _m: &GgufModel) -> Result<()> {
        if let Some(st) = model.backend().expert_stats() {
            eprintln!(
                "expert cache: byte hit rate {:.1}% ({} hits, {} misses), {} uploads ({:.0} MiB)",
                100.0 * st.byte_hit_rate(),
                st.hits,
                st.misses,
                st.uploads,
                st.upload_bytes as f64 / (1 << 20) as f64
            );
        }
        let pr = model.backend().moe_profile();
        eprintln!(
            "MoE host time: router wait {:.2} s, CPU experts {:.2} s, other {:.2} s over {} calls",
            pr.router_wait, pr.cpu_experts, pr.other, pr.calls
        );
        if let Some(p) = &a.expert_stats {
            model
                .backend()
                .save_expert_stats(p)
                .with_context(|| format!("saving {}", p.display()))?;
        }
        Ok(())
    }

    /// Thread count for the CPU experts: 4 to 8 workers timed on 4 layers of the model.
    fn calibrate(m: &GgufModel, cfg: &ModelConfig) -> Result<usize> {
        let cores = rustico_cpu::threads::physical_cores().len();
        let mut layers = Vec::new();
        for l in 4..8.min(cfg.n_layer() as usize) {
            let t = |k: &str| -> Result<ExpertTensor<'_>> {
                let name = format!("blk.{l}.ffn_{k}_exps.weight");
                let ti = m.tensor(&name).with_context(|| format!("missing {name}"))?;
                Ok(ExpertTensor {
                    ty: ti.ty,
                    rows: ti.dims[1] as usize,
                    cols: ti.dims[0] as usize,
                    data: m.tensor_data(&name).context("tensor data")?,
                })
            };
            layers.push(ExpertLayer {
                gate: t("gate")?,
                up: t("up")?,
                down: t("down")?,
            });
        }
        let cand: Vec<usize> = [4, 6, 7, 8].into_iter().filter(|&t| t <= cores).collect();
        if cand.is_empty() || layers.is_empty() {
            return Ok(cores.max(1));
        }
        let (pick, _) = calibrate_threads(&layers, cfg.moe.n_expert_used as usize, &cand, 0.05);
        Ok(pick)
    }
}
