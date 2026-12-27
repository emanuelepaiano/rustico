//! Placement of NemoChonk on a small accelerator: every weight that is not a routed expert stays
//! on the device, the experts fill what is left, the rest stay in RAM. No expert is kept twice.
//!
//! The plan says how many experts of each layer are resident, not which ones: that needs usage
//! statistics of the running model.

use std::fmt::Write as _;

use rustico_gguf::{GgmlType, TensorInfo};
use rustico_model::nemochonk::{Ffn, Mixer, NemoChonkConfig};

use crate::plan::PlanError;

const GIB: f64 = (1u64 << 30) as f64;

/// Bytes of one `dim`-element row stored in KV type `ty` (`F32`, `F16`, `Q8_0`).
pub fn kv_row_bytes(dim: usize, ty: GgmlType) -> Option<usize> {
    match ty {
        GgmlType::F32 => Some(4 * dim),
        GgmlType::F16 => Some(2 * dim),
        GgmlType::Q8_0 if dim % 32 == 0 => Some((dim / 32) * 34),
        _ => None,
    }
}

/// Type used for the indexer keys given the K cache type: `F32` when K is `F32`, else `F16`.
pub fn index_kv_type(cache_k: GgmlType) -> GgmlType {
    if cache_k == GgmlType::F32 {
        GgmlType::F32
    } else {
        GgmlType::F16
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Device memory rustico may use.
    pub vram_budget: u64,
    /// RAM for the experts left on the host and the embedding; `None`: no limit.
    pub ram_budget: Option<u64>,
    pub ctx: usize,
    pub n_seq: usize,
    /// Runtime context and work buffers, outside the weights and the state.
    pub reserve: u64,
    /// KV cache types (`F32`, `F16`, `Q8_0`).
    pub cache_k: GgmlType,
    pub cache_v: GgmlType,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Split {
    /// Device bytes of the weights that are not routed experts.
    pub weights: u64,
    /// Device bytes of the recurrent, KV and indexer state, all f32.
    pub state: u64,
    pub reserve: u64,
    /// Up and down matrices of one expert.
    pub expert_bytes: u64,
    pub n_expert: u32,
    /// Resident experts of every layer (0 for layers without MoE).
    pub resident: Vec<u32>,
    pub device_experts: u64,
    pub host_experts: u64,
    pub host_embedding: u64,
}

impl Split {
    fn moe_layers(&self, cfg: &NemoChonkConfig) -> u64 {
        cfg.layers
            .iter()
            .filter(|l| matches!(l.ffn, Ffn::Moe { .. }))
            .count() as u64
    }

    /// Share of the experts that are on the device.
    pub fn resident_share(&self) -> f64 {
        self.device_experts as f64 / (self.device_experts + self.host_experts).max(1) as f64
    }

    /// Expert bytes read in RAM per token if the router picked experts uniformly.
    pub fn host_bytes_per_token(&self, cfg: &NemoChonkConfig) -> u64 {
        let per_token = self.moe_layers(cfg) * cfg.n_expert_used as u64 * self.expert_bytes;
        (per_token as f64 * (1.0 - self.resident_share())) as u64
    }

    pub fn to_markdown(&self, cfg: &NemoChonkConfig, o: &Options) -> String {
        let g = |b: u64| b as f64 / GIB;
        let mut s = String::new();
        let resident: u64 = self.resident.iter().map(|&r| r as u64).sum();
        let total = self.moe_layers(cfg) * self.n_expert as u64;
        let _ = writeln!(
            s,
            "## NemoChonk: device {:.2} GiB, context {}, {} sequence(s)\n",
            g(o.vram_budget),
            o.ctx,
            o.n_seq
        );
        let _ = writeln!(s, "| where | what | GiB |\n|---|---|---:|");
        let kv_label = format!(
            "recurrent (f32), KV ({:?}/{:?}) and indexer ({:?}) state",
            o.cache_k,
            o.cache_v,
            index_kv_type(o.cache_k)
        );
        for (place, what, bytes) in [
            ("device", "weights other than routed experts", self.weights),
            ("device", kv_label.as_str(), self.state),
            ("device", "reserve (runtime, work buffers)", self.reserve),
            ("device", "resident experts", self.device_experts),
            ("RAM", "other experts", self.host_experts),
            ("RAM", "token embedding", self.host_embedding),
        ] {
            let _ = writeln!(s, "| {place} | {what} | {:.2} |", g(bytes));
        }
        let _ = writeln!(
            s,
            "\nResident experts: {resident} of {total} ({:.1} %), {:.2} MiB each.",
            self.resident_share() * 100.0,
            self.expert_bytes as f64 / (1 << 20) as f64
        );
        let _ = writeln!(
            s,
            "Expert bytes read in RAM per token, if routing were uniform: {:.0} MB.",
            self.host_bytes_per_token(cfg) as f64 / 1e6
        );
        s
    }
}

/// Device bytes of the state one sequence keeps over `ctx` tokens (f32 KV).
pub fn state_bytes(cfg: &NemoChonkConfig, ctx: usize) -> u64 {
    state_bytes_kv(cfg, ctx, GgmlType::F32, GgmlType::F32).expect("F32 KV is always valid")
}

/// Device bytes of the state one sequence keeps over `ctx` tokens with KV types `cache_k`/`cache_v`.
pub fn state_bytes_kv(
    cfg: &NemoChonkConfig,
    ctx: usize,
    cache_k: GgmlType,
    cache_v: GgmlType,
) -> Result<u64, PlanError> {
    let groups = cfg.ssm_groups as u64;
    let state = cfg.ssm_state as u64;
    let inner = cfg.ssm_inner as u64;
    // q, then k and v for every householder step
    let channels = groups * state + cfg.householder as u64 * (groups * state + inner);
    let gdp = 4 * (channels * (cfg.conv_kernel as u64 - 1) + groups * state * state);
    // one key/value head and the indexer key of every token
    let dim = cfg.head_dim as usize;
    let idim = cfg.indexer_head_dim as usize;
    let k_row = kv_row_bytes(dim, cache_k).ok_or_else(|| {
        PlanError::Invalid(format!("unsupported NemoChonk K cache type {cache_k:?}"))
    })?;
    let v_row = kv_row_bytes(dim, cache_v).ok_or_else(|| {
        PlanError::Invalid(format!("unsupported NemoChonk V cache type {cache_v:?}"))
    })?;
    let i_row = kv_row_bytes(idim, index_kv_type(cache_k))
        .ok_or_else(|| PlanError::Invalid("unsupported NemoChonk indexer cache type".into()))?;
    let cell = (k_row + v_row + i_row) as u64;
    Ok(cfg
        .layers
        .iter()
        .map(|l| match l.mixer {
            Mixer::Gdp => gdp,
            Mixer::Attention => cell * ctx as u64,
        })
        .sum())
}

/// The split for the model whose tensors are `tensors`.
pub fn split<'a>(
    tensors: impl IntoIterator<Item = &'a TensorInfo>,
    cfg: &NemoChonkConfig,
    o: &Options,
) -> Result<Split, PlanError> {
    if o.ctx == 0 || o.n_seq == 0 {
        return Err(PlanError::Invalid(
            "ctx and n_seq must be at least 1".into(),
        ));
    }
    let (mut weights, mut experts, mut host_embedding) = (0u64, 0u64, 0u64);
    for t in tensors {
        match crate::plan::role(&t.name) {
            "routed experts" => experts += t.n_bytes(),
            "token embedding" => host_embedding += t.n_bytes(),
            _ => weights += t.n_bytes(),
        }
    }
    let n_moe = cfg
        .layers
        .iter()
        .filter(|l| matches!(l.ffn, Ffn::Moe { .. }))
        .count() as u64;
    let n_expert = cfg.n_expert as u64;
    if n_moe == 0 || experts == 0 || experts % (n_moe * n_expert) != 0 {
        return Err(PlanError::Invalid(format!(
            "{experts} bytes of routed experts for {n_moe} layers of {n_expert}"
        )));
    }
    let expert_bytes = experts / (n_moe * n_expert);
    let state = state_bytes_kv(cfg, o.ctx, o.cache_k, o.cache_v)? * o.n_seq as u64;
    let fixed = weights + state + o.reserve;
    let Some(left) = o.vram_budget.checked_sub(fixed) else {
        return Err(PlanError::Invalid(format!(
            "{:.2} GiB of device memory needed before any expert, {:.2} GiB given",
            fixed as f64 / GIB,
            o.vram_budget as f64 / GIB
        )));
    };
    let count = (left / expert_bytes).min(n_moe * n_expert);
    // evenly over the layers; the first ones take the remainder
    let mut at = 0;
    let resident: Vec<u32> = cfg
        .layers
        .iter()
        .map(|l| {
            if !matches!(l.ffn, Ffn::Moe { .. }) {
                return 0;
            }
            let extra = u64::from(at < count % n_moe);
            at += 1;
            (count / n_moe + extra) as u32
        })
        .collect();
    let device_experts = count * expert_bytes;
    let host_experts = experts - device_experts;
    if let Some(ram) = o.ram_budget
        && host_experts + host_embedding > ram
    {
        return Err(PlanError::Invalid(format!(
            "{:.2} GiB of experts and embedding left for RAM, {:.2} GiB given",
            (host_experts + host_embedding) as f64 / GIB,
            ram as f64 / GIB
        )));
    }
    Ok(Split {
        weights,
        state,
        reserve: o.reserve,
        expert_bytes,
        n_expert: cfg.n_expert,
        resident,
        device_experts,
        host_experts,
        host_embedding,
    })
}

#[cfg(test)]
mod tests {
    use rustico_gguf::GgmlType;
    use rustico_model::nemochonk::NcLayer;

    use super::*;

    fn config() -> NemoChonkConfig {
        let moe = NcLayer {
            mixer: Mixer::Gdp,
            ffn: Ffn::Moe { width: 4096 },
        };
        let attention = NcLayer {
            mixer: Mixer::Attention,
            ffn: Ffn::None,
        };
        NemoChonkConfig {
            n_embd: 3072,
            n_vocab: 262_144,
            n_ctx_train: 1 << 20,
            n_head: 16,
            head_dim: 256,
            rms_eps: 1e-5,
            norm_eps: 1e-6,
            layers: vec![moe, attention, moe, moe],
            n_expert: 8,
            n_expert_used: 2,
            latent_dim: 768,
            expert_scale: 3.16,
            expert_norm: true,
            router_bias_on_logits: true,
            indexer_heads: 4,
            indexer_head_dim: 128,
            indexer_top_k: 2048,
            conv_kernel: 4,
            ssm_groups: 24,
            ssm_state: 128,
            ssm_inner: 1536,
            ssm_decay_min: None,
            householder: 3,
            relu_clamp: 16.0,
            streams: 3,
        }
    }

    fn tensor(name: &str, bytes: u64) -> TensorInfo {
        TensorInfo {
            name: name.into(),
            dims: vec![bytes / 4],
            ty: GgmlType::F32,
            offset: 0,
        }
    }

    /// 3 MoE layers of 8 experts of 1 MiB, 100 MiB of other weights, 10 MiB of embedding.
    fn tensors() -> Vec<TensorInfo> {
        let mib = 1u64 << 20;
        let mut t = vec![
            tensor("token_embd.weight", 10 * mib),
            tensor("output.weight", 100 * mib),
        ];
        for il in [0, 2, 3] {
            t.push(tensor(&format!("blk.{il}.ffn_up_exps.weight"), 4 * mib));
            t.push(tensor(&format!("blk.{il}.ffn_down_exps.weight"), 4 * mib));
        }
        t
    }

    fn options(experts: u64) -> Options {
        let state = state_bytes(&config(), 1000);
        Options {
            vram_budget: (100 << 20) + state + (50 << 20) + (experts << 20),
            ram_budget: None,
            ctx: 1000,
            n_seq: 1,
            reserve: 50 << 20,
            cache_k: GgmlType::F32,
            cache_v: GgmlType::F32,
        }
    }

    #[test]
    fn experts_fill_what_is_left_and_are_never_counted_twice() {
        let t = tensors();
        let s = split(&t, &config(), &options(10)).unwrap();
        assert_eq!(s.expert_bytes, 1 << 20);
        assert_eq!(s.resident, [4, 0, 3, 3]);
        assert_eq!(s.device_experts + s.host_experts, 24 << 20);
        assert_eq!(s.host_embedding, 10 << 20);
        // more room than experts: all resident, none on the host
        let s = split(&t, &config(), &options(100)).unwrap();
        assert_eq!(s.resident, [8, 0, 8, 8]);
        assert_eq!(s.host_experts, 0);
        assert_eq!(s.host_bytes_per_token(&config()), 0);
    }

    #[test]
    fn budgets_that_do_not_fit_are_refused() {
        let t = tensors();
        let mut o = options(0);
        o.vram_budget -= 1;
        assert!(split(&t, &config(), &o).is_err());
        let mut o = options(10);
        o.ram_budget = Some(23 << 20);
        assert!(split(&t, &config(), &o).is_err());
        o.ram_budget = Some(24 << 20);
        assert!(split(&t, &config(), &o).is_ok());
    }

    #[test]
    fn state_grows_with_the_context_only_through_attention() {
        let c = config();
        let cell = 4 * (2 * 256 + 128);
        assert_eq!(state_bytes(&c, 2000) - state_bytes(&c, 1000), 1000 * cell);
        let q8 = state_bytes_kv(&c, 2000, GgmlType::Q8_0, GgmlType::Q8_0).unwrap()
            - state_bytes_kv(&c, 1000, GgmlType::Q8_0, GgmlType::Q8_0).unwrap();
        // 256 in Q8_0 = 8 * 34 = 272 B each for K and V, plus 128 in F16 = 256 B for index
        assert_eq!(q8, 1000 * (272 + 272 + 256));
    }
}
