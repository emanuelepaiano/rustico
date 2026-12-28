//! GPU options shared by the commands that run the model: the memory plan under
//! `--vram-budget` decides the expert cache, the CPU threads run the missed experts.

use std::path::PathBuf;

#[derive(clap::Args, Clone, Debug)]
pub struct GpuArgs {
    /// VRAM budget (e.g. 5.8G); the plan keeps the expert cache inside it. `auto`: no limit, the
    /// plan uses the memory the device has free at start-up.
    #[arg(long, default_value = "auto")]
    pub vram_budget: String,
    /// RAM budget (e.g. 24G): most RAM rustico keeps resident (mapped experts and embedding,
    /// pinned K/V, Engram rows, prefix cache). The Engram and prefix caches are cut to fit;
    /// start-up fails if the rest does not. `auto`: no limit.
    #[arg(long, default_value = "auto")]
    pub ram_budget: String,
    /// Context length the plan reserves the KV cache for.
    #[arg(long, default_value_t = 8192)]
    pub ctx: usize,
    /// Sequences served at the same time; they share `--ctx` (each gets ctx / parallel).
    #[arg(long, default_value_t = 1)]
    pub parallel: usize,
    /// Cap of the VRAM expert cache (default: every expert stays in VRAM if the plan has room
    /// for all of them, otherwise the cache takes all that the plan leaves).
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
    /// Pre-fault the mapped experts into RAM sequentially at load time (eliminates cold NVMe
    /// page-fault stalls on the first tokens at the cost of a few seconds of load time).
    #[arg(long)]
    pub pre_fault: bool,
    /// Batch size from which a layer's uncached experts are uploaded and run on the GPU
    /// (default: calibrated at start-up from the CPU expert speed and the PCIe bandwidth).
    #[arg(long)]
    pub prefill_gpu_min_tokens: Option<usize>,
    /// Do not let the CPU compute the uncached experts that few prompt tokens use while the
    /// others are uploaded (the default on CUDA; it changes the last bits of those experts).
    #[arg(long)]
    pub no_prefill_cpu_share: bool,
    /// Decode: fraction (0–1) of the missing experts of a layer copied over PCIe and computed on
    /// the GPU instead of on the CPU.
    #[arg(long, default_value_t = 0.0)]
    pub decode_pcie_share: f32,
    /// RAM for cached Engram table rows (the table is read from disk on demand).
    #[arg(long, default_value = "256M")]
    pub engram_cache: String,
    /// Experimental: upload up to N experts of the next layer predicted by its router.
    #[arg(long, default_value_t = 0)]
    pub prefetch_experts: usize,
    /// K cache type: f32, f16, q8_0 or q4_0.
    #[arg(long, default_value = "q8_0")]
    pub cache_type_k: String,
    /// V cache type: f32, f16, q8_0 or q4_0.
    #[arg(long, default_value = "q8_0")]
    pub cache_type_v: String,
    /// Where the K/V rows of the attention layers live: vram; ram (pinned; decode reads the
    /// selected cells over PCIe, the context is bounded by RAM); auto: vram while they fit.
    #[arg(long, default_value = "auto")]
    pub kv_offload: String,
    /// With the K/V rows in RAM: VRAM slots per attention layer of the decode block cache
    /// (4 K and V rows each; ≥ 1024 to be used; 0: off, decode reads every kept cell from RAM).
    #[arg(long, default_value_t = 4096)]
    pub kv_cache_blocks: usize,
    /// K/V rows in VRAM grown by doubling and copy instead of paged (address space reserved
    /// for the context, 2 MiB pages mapped on demand).
    #[arg(long)]
    pub no_paged_kv: bool,
}

/// VRAM to plan for: the given size, or for `auto` what the device has free now.
pub fn resolve_vram(s: &str) -> anyhow::Result<u64> {
    match rustico_moe::parse_budget(s)? {
        Some(n) => Ok(n),
        None => free_vram(),
    }
}

#[cfg(not(feature = "cuda"))]
fn free_vram() -> anyhow::Result<u64> {
    anyhow::bail!("--vram-budget auto needs the CUDA build: give a size (e.g. 5.8G)")
}

impl GpuArgs {
    /// VRAM the plan may use (`--vram-budget`).
    #[allow(dead_code)]
    pub fn vram_bytes(&self) -> anyhow::Result<u64> {
        resolve_vram(&self.vram_budget)
    }

    /// RAM rustico may keep resident (`--ram-budget`); `None`: no limit.
    pub fn ram_bytes(&self) -> anyhow::Result<Option<u64>> {
        Ok(rustico_moe::parse_budget(&self.ram_budget)?)
    }

    /// Positions of one sequence.
    pub fn slot_ctx(&self) -> usize {
        self.ctx / self.parallel.max(1)
    }
}

/// `(total, free)` memory in bytes of the device the model runs on; `free` is 0 when the driver
/// does not report it. `None` on the CPU or when the device cannot be queried.
pub fn device_memory(cpu: bool, vulkan: Option<usize>, sycl: Option<usize>) -> Option<(u64, u64)> {
    if cpu {
        return None;
    }
    if let Some(idx) = vulkan {
        #[cfg(feature = "vulkan")]
        {
            return rustico_vulkan::enumerate()
                .ok()?
                .get(idx)
                .map(|d| (d.vram_bytes, 0));
        }
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = idx;
            return None;
        }
    }
    if let Some(idx) = sycl {
        #[cfg(feature = "sycl")]
        {
            return rustico_sycl::device_memory(idx);
        }
        #[cfg(not(feature = "sycl"))]
        {
            let _ = idx;
            return None;
        }
    }
    #[cfg(feature = "cuda")]
    {
        rustico_cuda::hwbench::device_summary(0)
            .ok()
            .map(|d| (d.total_mem as u64, d.free_mem as u64))
    }
    #[cfg(not(feature = "cuda"))]
    None
}

impl GpuArgs {
    /// Sets the flag a profile chose if it is one of these; false for any other flag.
    pub fn set_flag(&mut self, flag: &str, value: &str) -> anyhow::Result<bool> {
        match flag {
            "ctx" => self.ctx = value.parse()?,
            "parallel" => self.parallel = value.parse()?,
            "expert-stats" => self.expert_stats = Some(PathBuf::from(value)),
            "vram-budget" => self.vram_budget = value.into(),
            "ram-budget" => self.ram_budget = value.into(),
            "cache-type-k" => self.cache_type_k = value.into(),
            "cache-type-v" => self.cache_type_v = value.into(),
            "kv-offload" => self.kv_offload = value.into(),
            _ => return Ok(false),
        }
        Ok(true)
    }
}

/// What a model needs on a backend that keeps every weight on the device (SYCL, Vulkan).
#[cfg_attr(not(any(feature = "sycl", feature = "vulkan")), allow(dead_code))]
#[derive(Debug)]
pub struct DeviceNeed {
    /// Device bytes: the non-expert parts, K/V, activations, and all the routed experts.
    pub bytes: u64,
    /// Host RAM the model keeps resident besides the mapped experts (embedding, Engram rows).
    pub ram: u64,
    /// The biggest device parts, for the error message.
    pub parts: String,
}

/// Estimates [`DeviceNeed`] from the memory plan with no VRAM limit (the plan then caches every
/// expert), so the numbers match `rustico inspect --vram-budget`.
#[cfg_attr(not(any(feature = "sycl", feature = "vulkan")), allow(dead_code))]
pub fn device_need(
    a: &GpuArgs,
    m: &rustico_gguf::GgufModel,
    cfg: &rustico_model::ModelConfig,
    mtp: bool,
) -> anyhow::Result<DeviceNeed> {
    use rustico_moe::{Place, PlanOptions};
    let d = rustico_model::qwen4exp::Dims::from_config(cfg);
    let mut o = PlanOptions::new(u64::MAX / 4, a.slot_ctx());
    o.n_seq = a.parallel.max(1);
    o.engram_cache = rustico_moe::parse_size(&a.engram_cache)?;
    o.cache_k = crate::inspect::cache_type(&a.cache_type_k)?;
    o.cache_v = crate::inspect::cache_type(&a.cache_type_v)?;
    o.mtp = mtp;
    let p = rustico_moe::plan(m.tensors(), &d, &o)?;
    let mut big: Vec<(String, u64)> = p
        .lines
        .iter()
        .filter(|l| l.place == Place::Vram)
        .map(|l| (l.what.clone(), l.bytes))
        .collect();
    big.push(("routed experts".into(), p.experts.total));
    big.sort_by_key(|b| std::cmp::Reverse(b.1));
    let parts = big
        .iter()
        .take(3)
        .map(|(w, b)| format!("{w} {} MiB", b >> 20))
        .collect::<Vec<_>>()
        .join(", ");
    let ram = p
        .lines
        .iter()
        .filter(|l| l.place == Place::Ram && l.what != "routed experts")
        .map(|l| l.bytes)
        .sum();
    Ok(DeviceNeed {
        bytes: p.vram_fixed + p.experts.total,
        ram,
        parts,
    })
}

/// The limit for a device that holds everything: `--vram-budget` if given, else the free memory
/// (the total when the driver does not report the free one); `None` when nothing is known.
#[cfg_attr(not(any(feature = "sycl", feature = "vulkan")), allow(dead_code))]
pub fn device_limit(budget: Option<u64>, mem: Option<(u64, u64)>) -> Option<u64> {
    budget.or_else(|| mem.map(|(total, free)| if free > 0 { free } else { total }))
}

/// Refuses to load a model that does not fit the device, before anything is allocated. Returns
/// the RAM left under `--ram-budget` (`None`: no budget).
#[cfg_attr(not(any(feature = "sycl", feature = "vulkan")), allow(dead_code))]
pub fn check_device(
    a: &GpuArgs,
    need: &DeviceNeed,
    mem: Option<(u64, u64)>,
) -> anyhow::Result<Option<u64>> {
    let budget = rustico_moe::parse_budget(&a.vram_budget)?;
    let mib = |b: u64| b >> 20;
    match device_limit(budget, mem) {
        Some(limit) if need.bytes > limit => anyhow::bail!(
            "the model needs about {} MiB on the device, the limit is {} MiB ({}; largest parts: \
             {}). Lower --ctx, use q4_0 for --cache-type-v, a smaller quant, or raise --vram-budget",
            mib(need.bytes),
            mib(limit),
            if budget.is_some() {
                "--vram-budget"
            } else {
                "memory free on the device"
            },
            need.parts
        ),
        Some(limit) => eprintln!(
            "device memory: about {} MiB needed of {} MiB",
            mib(need.bytes),
            mib(limit)
        ),
        None => eprintln!(
            "device memory: about {} MiB needed (the device did not report its memory)",
            mib(need.bytes)
        ),
    }
    Ok(a.ram_bytes()?.map(|b| b.saturating_sub(need.ram)))
}

#[cfg(test)]
mod budget_tests {
    use super::*;

    fn args(vram: &str, ram: &str) -> GpuArgs {
        use clap::Parser;
        #[derive(Parser)]
        struct W {
            #[command(flatten)]
            g: GpuArgs,
        }
        W::parse_from(["x", "--vram-budget", vram, "--ram-budget", ram]).g
    }

    fn need(bytes: u64) -> DeviceNeed {
        DeviceNeed {
            bytes,
            ram: 1 << 30,
            parts: "routed experts 1 MiB".into(),
        }
    }

    const G: u64 = 1 << 30;

    #[test]
    fn the_limit_is_the_budget_then_the_free_then_the_total_memory() {
        assert_eq!(device_limit(Some(5), Some((24, 10))), Some(5));
        assert_eq!(device_limit(None, Some((24, 10))), Some(10));
        assert_eq!(device_limit(None, Some((24, 0))), Some(24));
        assert_eq!(device_limit(None, None), None);
    }

    #[test]
    fn a_model_that_does_not_fit_is_refused_with_the_biggest_parts() {
        let e = check_device(&args("auto", "auto"), &need(20 * G), Some((16 * G, 0)))
            .unwrap_err()
            .to_string();
        assert!(e.contains("20480 MiB") && e.contains("16384 MiB"), "{e}");
        assert!(e.contains("routed experts"), "{e}");
        let e = check_device(&args("8G", "auto"), &need(10 * G), Some((24 * G, 24 * G)))
            .unwrap_err()
            .to_string();
        assert!(e.contains("--vram-budget"), "{e}");
    }

    #[test]
    fn a_model_that_fits_or_an_unknown_device_is_accepted() {
        assert_eq!(
            check_device(&args("auto", "auto"), &need(10 * G), Some((24 * G, 0))).unwrap(),
            None
        );
        assert!(check_device(&args("auto", "auto"), &need(99 * G), None).is_ok());
    }

    #[test]
    fn the_ram_budget_loses_what_the_model_keeps_in_ram() {
        let left = check_device(&args("auto", "10G"), &need(G), None).unwrap();
        assert_eq!(left, Some(9 * G));
        let left = check_device(&args("auto", "512M"), &need(G), None).unwrap();
        assert_eq!(left, Some(0));
    }
}

#[cfg(feature = "cuda")]
pub use imp::*;

#[cfg(feature = "cuda")]
mod imp {
    use anyhow::{Context, Result};
    use rustico_cpu::kernels::experts::{
        ExpertLayer, ExpertTensor, HostOptions, calibrate_threads, time_decode,
    };
    use rustico_cuda::{CudaBackend, CudaOptions, ExpertPlacement};
    use rustico_gguf::GgufModel;
    use rustico_model::ModelConfig;
    use rustico_model::qwen4exp::{Dims, Model};
    use rustico_moe::{Plan, PlanOptions, parse_size};

    use super::GpuArgs;

    /// Free device memory, after the CUDA context exists (`--vram-budget auto`).
    pub(super) fn free_vram() -> Result<u64> {
        let d = rustico_cuda::hwbench::device_summary(0).context("querying the CUDA device")?;
        eprintln!(
            "vram budget: auto, {:.0} MiB free of {:.0} MiB on {}",
            d.free_mem as f64 / (1 << 20) as f64,
            d.total_mem as f64 / (1 << 20) as f64,
            d.name
        );
        Ok(d.free_mem as u64)
    }

    /// The plan, then the model on the CUDA backend: every expert in VRAM if they fit, else the
    /// hybrid cache warmed up from the statistics. `rows`: the largest batch of tokens.
    pub fn load<'m>(
        a: &GpuArgs,
        m: &'m GgufModel,
        cfg: &ModelConfig,
        rows: usize,
    ) -> Result<(Model<'m, CudaBackend>, Plan)> {
        load_with_mtp(a, m, cfg, false, &[rows])
    }

    /// Like [`load`], budgeting and loading the optional MTP block (`blk.{n_layer}`) before
    /// warming up the expert cache so MTP experts get VRAM slots too. `rows`: batch sizes tried,
    /// in order, for the plan with every expert in VRAM (`plan.options.max_batch`: the one taken).
    pub fn load_with_mtp<'m>(
        a: &GpuArgs,
        m: &'m GgufModel,
        cfg: &ModelConfig,
        mtp: bool,
        rows: &[usize],
    ) -> Result<(Model<'m, CudaBackend>, Plan)> {
        let d = Dims::from_config(cfg);
        let mut po = PlanOptions::new(a.vram_bytes()?, a.slot_ctx());
        po.ram_budget = a.ram_bytes()?;
        po.n_seq = a.parallel.max(1);
        po.expert_cache = a.expert_cache.as_deref().map(parse_size).transpose()?;
        po.engram_cache = parse_size(&a.engram_cache)?;
        po.cache_k = crate::inspect::cache_type(&a.cache_type_k)?;
        po.cache_v = crate::inspect::cache_type(&a.cache_type_v)?;
        po.kv_cache_blocks = a.kv_cache_blocks;
        po.mtp = mtp;
        if let Some(plan) = crate::inspect::resident_plan(&a.kv_offload, m, &d, &mut po, rows) {
            let mut o = CudaOptions::new((po.vram_budget - po.reserve) as usize);
            o.experts = ExpertPlacement::Vram;
            (o.cache_k, o.cache_v, o.max_ctx) = (po.cache_k, po.cache_v, a.slot_ctx());
            o.engram_cache = plan.options.engram_cache as usize;
            o.paged_kv = !a.no_paged_kv;
            let mut model = Model::load(CudaBackend::with_options(0, o)?, m, cfg)?;
            if mtp {
                model.load_mtp(m)?;
            }
            eprintln!(
                "plan: every expert in VRAM ({:.0} MiB), prompt batches up to {}; {:.2} GB in the \
                 VRAM pool",
                plan.experts.total as f64 / (1 << 20) as f64,
                po.max_batch,
                model.backend().pool_stats().in_use as f64 / 1e9
            );
            return Ok((model, plan));
        }
        let plan = crate::inspect::plan_kv(&a.kv_offload, m, &d, &mut po)?;
        let slots = plan.slots_per_layer();
        let layers = sample_layers(m, cfg)?;
        let n_used = cfg.moe.n_expert_used as usize;
        let threads = match a.cpu_threads {
            Some(t) => t,
            None => calibrate(&layers, n_used),
        };
        let (cal_min, share) = prefill_threshold(&layers, n_used, threads)?;
        let min_tokens = a.prefill_gpu_min_tokens.unwrap_or(cal_min);
        let mut o = CudaOptions::new((po.vram_budget - po.reserve) as usize);
        o.experts = ExpertPlacement::Hybrid {
            slots_per_layer: slots,
        };
        o.cpu_threads = threads;
        o.host = HostOptions {
            hugepages: a.hugepages,
            mlock: a.mlock,
            prefault: a.pre_fault,
        };
        o.prefill_gpu_min_tokens = min_tokens;
        o.decode_pcie_share = a.decode_pcie_share;
        o.prefill_cpu_share = share.filter(|_| !a.no_prefill_cpu_share);
        (o.cache_k, o.cache_v, o.max_ctx) = (po.cache_k, po.cache_v, a.slot_ctx());
        o.prefill_group = po.prefill_group;
        o.engram_cache = plan.options.engram_cache as usize;
        o.prefetch_experts = a.prefetch_experts;
        o.kv_host = po.kv_ram;
        o.paged_kv = !a.no_paged_kv;
        o.kv_cache_blocks = if po.kv_ram { a.kv_cache_blocks } else { 0 };
        let mut model = Model::load(CudaBackend::with_options(0, o)?, m, cfg)?;
        if mtp {
            model.load_mtp(m)?;
        }
        let warm = match &a.expert_stats {
            Some(p) if p.exists() => model.backend().warm_up_experts(p, model.moe_layers())?,
            _ => 0,
        };
        eprintln!(
            "plan: {} expert slots per layer ({:.0} MiB, {:.1}% of the expert bytes), \
             {threads} CPU threads, experts on the GPU from {min_tokens}-token batches, \
             {warm} experts warmed up, K/V in {}; {:.2} GB in the VRAM pool",
            slots,
            plan.expert_cache as f64 / (1 << 20) as f64,
            100.0 * plan.cached_fraction(),
            if po.kv_ram { "RAM" } else { "VRAM" },
            model.backend().pool_stats().in_use as f64 / 1e9
        );
        Ok((model, plan))
    }

    /// Cache statistics and their persistence.
    pub fn finish(a: &GpuArgs, model: &Model<'_, CudaBackend>, _m: &GgufModel) -> Result<()> {
        let ps = model.backend().pool_stats();
        eprintln!(
            "pool: {} hits, {} misses (driver allocations), peak {:.2} GB",
            ps.hits,
            ps.misses,
            ps.peak_in_use as f64 / 1e9
        );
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
        if let Some((served, copied)) = model.backend().kv_block_stats()? {
            eprintln!(
                "K/V block cache: {:.1}% of the decode blocks served from VRAM ({served} served, \
                 {copied} copied from RAM)",
                100.0 * served as f64 / (served + copied).max(1) as f64
            );
        }
        if let Some(p) = model.backend().kv_paged_stats() {
            let mib = |b: usize| b as f64 / (1 << 20) as f64;
            eprintln!(
                "paged K/V: peak {:.1} MiB of pages, {} pages mapped; now {:.1} MiB of rows in \
                 {:.1} MiB of pages",
                mib(p.peak_mapped),
                p.pages_mapped,
                mib(p.used),
                mib(p.mapped)
            );
        }
        if let Some(e) = model.backend().engram_stats() {
            eprintln!(
                "engram rows: {:.1}% hits ({} hits, {} misses, {} prefetched)",
                100.0 * e.hits as f64 / (e.hits + e.misses).max(1) as f64,
                e.hits,
                e.misses,
                e.prefetched
            );
        }
        let pr = model.backend().moe_profile();
        eprintln!(
            "MoE host time: router wait {:.2} s, CPU experts {:.2} s, other {:.2} s over {} calls; \
             {} experts prefetched",
            pr.router_wait, pr.cpu_experts, pr.other, pr.calls, pr.prefetched
        );
        if let Some(p) = &a.expert_stats {
            model
                .backend()
                .save_expert_stats(p)
                .with_context(|| format!("saving {}", p.display()))?;
        }
        Ok(())
    }

    /// Layers 4..8 of the routed experts, for the start-up measurements.
    fn sample_layers<'m>(m: &'m GgufModel, cfg: &ModelConfig) -> Result<Vec<ExpertLayer<'m>>> {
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
            let layer = ExpertLayer {
                gate: t("gate")?,
                up: t("up")?,
                down: t("down")?,
            };
            // Without this the first run of the kernels panics on a type they lack.
            layer
                .check()
                .with_context(|| format!("expert tensors of layer {l}"))?;
            layers.push(layer);
        }
        // Fault the pages in first: decode reads experts from RAM, the timings must too.
        let mut sum = 0u8;
        for l in &layers {
            for t in [&l.gate, &l.up, &l.down] {
                sum ^= t.data.iter().step_by(4096).fold(0, |a, &b| a ^ b);
            }
        }
        std::hint::black_box(sum);
        Ok(layers)
    }

    /// Thread count for the CPU experts: 4 to 8 workers timed on the sample layers.
    fn calibrate(layers: &[ExpertLayer<'_>], n_used: usize) -> usize {
        let cores = rustico_cpu::threads::physical_cores().len();
        let cand: Vec<usize> = [4, 6, 7, 8].into_iter().filter(|&t| t <= cores).collect();
        if cand.is_empty() || layers.is_empty() {
            return cores.max(1);
        }
        // Host participates as worker 0 (K3.2), so using all physical cores has zero
        // oversubscription and scales compute-bound multi-token verify (`k=2..4`) far better than
        // a 5%-tolerant single-token DDR4 probe.
        calibrate_threads(layers, n_used, &cand, 0.01).0
    }

    /// `prefill_gpu_min_tokens` from the CPU time per expert-token pair (sample layers) and
    /// the pinned host-to-device bandwidth (`rustico_moe::threshold`).
    fn prefill_threshold(
        layers: &[ExpertLayer<'_>],
        n_used: usize,
        threads: usize,
    ) -> Result<(usize, Option<(f64, f64)>)> {
        let Some(l0) = layers.first() else {
            return Ok((32, None));
        };
        let t = time_decode(layers, n_used, threads, 2);
        let t_pair = t / (layers.len() * n_used) as f64;
        let bw = rustico_cuda::hwbench::transfer_bandwidth(0, 64 << 20, 3)?.h2d_pinned * 1e9;
        let bytes = (l0.gate.expert_bytes() + l0.up.expert_bytes() + l0.down.expert_bytes()) as f64;
        let n_expert = l0.up.data.len() / l0.up.expert_bytes();
        eprintln!(
            "calibration: {:.1} µs per expert-token pair on the CPU, {:.2} GB/s pinned upload, \
             {:.2} MiB per expert",
            t_pair * 1e6,
            bw / 1e9,
            bytes / (1 << 20) as f64
        );
        // Decode (n = 1) and speculative verification batches (n <= 15) stay on the expert cache +
        // CPU path: streaming every missing expert over PCIe on small batches bypasses the cache
        // and regresses verify latency when startup calibration sees transient thermal load (K1.3).
        let min =
            rustico_moe::prefill_gpu_threshold(n_expert, n_used, bytes, t_pair, bw, 512).max(16);
        Ok((min, Some((t_pair, 1.0 / bw))))
    }
}
