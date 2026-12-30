//! Unified GPU/CPU CLI & server runner for all universal architectures:
//! - Dense (`minicpm`, `llama`, `qwen2`, `qwen3`)
//! - General MoE (`qwen3moe`, `mixtral`/`gpt-oss`, `deepseek2`)
//! - Liquid AI (`lfm2`, `lfm2moe` — LFM2 / LFM2.5)
//! - Thinking Machines Lab (`inkling2`, `inkling2_loop`)
//!
//! Runs on **SYCL (Intel Arc B60)**, **CUDA (RTX 3060)**, **Vulkan**, and **CPU** via
//! [`rustico_backend::Backend`], without touching the `qwen4exp` or `nemochonk` hot paths.

use std::path::Path;

use anyhow::{Result, bail};
use rustico_backend::Backend;
use rustico_engine::Forward;
use rustico_gguf::{GgufFile, GgufModel};
use rustico_model::Arch;
use rustico_model::inkling2::Inkling2Config;
use rustico_model::lfm2::Lfm2Config;
use rustico_model::minicpm::MiniCpmConfig;
use rustico_model::moe_arch::GeneralMoeConfig;
use rustico_model::qwen35moe::Qwen35MoeConfig;
use rustico_model::universal::UniversalError;
use rustico_model::universal::dense::{DenseGpu, DenseState};
use rustico_model::universal::inkling2::{Inkling2Gpu, Inkling2State};
use rustico_model::universal::lfm2::{Lfm2Gpu, Lfm2State};
use rustico_model::universal::moe::{GeneralMoeGpu, GeneralMoeGpuState};
use rustico_model::universal::qwen35moe::{Qwen35MoeGpu, Qwen35MoeState};

pub const MAX_CHUNK: usize = 256;

/// Returns `Some(Arch)` when `path` is handled by the universal GPU/CPU engine.
pub fn detect_arch(path: &Path) -> Option<Arch> {
    GgufFile::open(path)
        .ok()
        .and_then(|f| Arch::from_header(&f.header))
        .filter(|a| a.is_universal())
}

/// True when the CLI flags target a GPU backend (SYCL, Vulkan, or default CUDA).
pub fn wants_gpu(cpu: bool, vulkan: Option<usize>, sycl: Option<usize>) -> bool {
    if cpu {
        return false;
    }
    vulkan.is_some() || sycl.is_some() || cfg!(feature = "cuda")
}

pub enum UniversalNet<'m, B: Backend + 'm> {
    Dense(Box<DenseGpu<'m, B>>),
    Moe(Box<GeneralMoeGpu<'m, B>>),
    Qwen35Moe(Box<Qwen35MoeGpu<'m, B>>),
    Lfm2(Box<Lfm2Gpu<'m, B>>),
    Inkling2(Box<Inkling2Gpu<'m, B>>),
}

#[derive(Clone)]
pub enum UniversalState {
    Dense {
        inner: DenseState,
        media: Vec<rustico_engine::scheduler::Media>,
    },
    Moe {
        inner: GeneralMoeGpuState,
        media: Vec<rustico_engine::scheduler::Media>,
    },
    Qwen35Moe {
        inner: Qwen35MoeState,
        media: Vec<rustico_engine::scheduler::Media>,
    },
    Lfm2 {
        inner: Lfm2State,
        media: Vec<rustico_engine::scheduler::Media>,
    },
    Inkling2 {
        inner: Inkling2State,
        media: Vec<rustico_engine::scheduler::Media>,
    },
}

impl UniversalState {
    pub fn reset(&mut self) {
        match self {
            Self::Dense { inner, media } => {
                inner.reset();
                media.clear();
            }
            Self::Moe { inner, media } => {
                inner.reset();
                media.clear();
            }
            Self::Qwen35Moe { inner, media } => {
                inner.reset();
                media.clear();
            }
            Self::Lfm2 { inner, media } => {
                inner.reset();
                media.clear();
            }
            Self::Inkling2 { inner, media } => {
                inner.reset();
                media.clear();
            }
        }
    }
}

pub struct UniversalRunner<'m, B: Backend + 'm> {
    pub net: UniversalNet<'m, B>,
    pub n_ctx: usize,
    pub n_vocab: usize,
    pub device_name: String,
    spec_cp: Option<UniversalCheckpoint>,
}

impl<'m, B: Backend + 'm> UniversalRunner<'m, B> {
    pub fn load(backend: B, m: &'m GgufModel, req_ctx: usize) -> Result<Self> {
        let arch = Arch::from_header(m.header())
            .ok_or_else(|| anyhow::anyhow!("unsupported architecture"))?;
        let device_name = backend.name().to_owned();
        match arch {
            a if a.is_dense() => {
                let cfg = MiniCpmConfig::from_header(m.header())?;
                let ctx = req_ctx.min(cfg.n_ctx);
                let n_vocab = cfg.n_vocab;
                eprintln!(
                    "universal/{} ({}): {} layers, {} embd, ctx {}, on {}",
                    cfg.arch,
                    arch.as_str(),
                    cfg.n_layer,
                    cfg.n_embd,
                    ctx,
                    device_name
                );
                let net = DenseGpu::new(backend, cfg, m, ctx)?;
                Ok(Self {
                    net: UniversalNet::Dense(Box::new(net)),
                    n_ctx: ctx,
                    n_vocab,
                    device_name,
                    spec_cp: None,
                })
            }
            a if a.is_general_moe() => {
                let cfg = GeneralMoeConfig::from_header(m.header())?;
                cfg.validate_tensors(m)?;
                let ctx = req_ctx.min(cfg.n_ctx);
                let n_vocab = cfg.n_vocab;
                eprintln!(
                    "universal/{} ({}): {} layers, {} embd, {} experts ({} used), ctx {}, on {}",
                    cfg.arch_prefix,
                    arch.as_str(),
                    cfg.n_layer,
                    cfg.n_embd,
                    cfg.n_expert,
                    cfg.n_expert_used,
                    ctx,
                    device_name
                );
                let net = GeneralMoeGpu::new(backend, cfg, m, ctx)?;
                Ok(Self {
                    net: UniversalNet::Moe(Box::new(net)),
                    n_ctx: ctx,
                    n_vocab,
                    device_name,
                    spec_cp: None,
                })
            }
            a if a.is_qwen35moe() => {
                let cfg = Qwen35MoeConfig::from_header(m.header())?;
                cfg.validate_tensors(m)?;
                let ctx = req_ctx.min(cfg.n_ctx_train);
                let n_vocab = cfg.n_vocab;
                let n_dn = cfg.is_recr.iter().filter(|&&r| r).count();
                eprintln!(
                    "universal/qwen35moe: {} layers ({} DeltaNet + {} GQA), {} embd, {} experts ({} used), ctx {}, on {}",
                    cfg.n_layer,
                    n_dn,
                    cfg.n_layer - n_dn,
                    cfg.n_embd,
                    cfg.n_expert,
                    cfg.n_expert_used,
                    ctx,
                    device_name
                );
                let net = Qwen35MoeGpu::new(backend, cfg, m, ctx)?;
                Ok(Self {
                    net: UniversalNet::Qwen35Moe(Box::new(net)),
                    n_ctx: ctx,
                    n_vocab,
                    device_name,
                    spec_cp: None,
                })
            }
            a if a.is_lfm2() => {
                let cfg = Lfm2Config::from_header(m.header())?;
                cfg.validate_tensors(m)?;
                let ctx = req_ctx.min(cfg.n_ctx_train);
                let n_vocab = cfg.n_vocab;
                let n_sc = (0..cfg.n_layer).filter(|&i| cfg.is_shortconv(i)).count();
                eprintln!(
                    "universal/{}: {} layers ({} shortconv + {} GQA), {} embd, ctx {}, on {}",
                    cfg.arch,
                    cfg.n_layer,
                    n_sc,
                    cfg.n_layer - n_sc,
                    cfg.n_embd,
                    ctx,
                    device_name
                );
                let net = Lfm2Gpu::new(backend, cfg, m, ctx)?;
                Ok(Self {
                    net: UniversalNet::Lfm2(Box::new(net)),
                    n_ctx: ctx,
                    n_vocab,
                    device_name,
                    spec_cp: None,
                })
            }
            a if a.is_inkling2() => {
                let cfg = Inkling2Config::from_header(m.header())?;
                cfg.validate_tensors(m)?;
                let ctx = req_ctx.min(cfg.n_ctx_train);
                let n_vocab = cfg.n_vocab_unpadded;
                eprintln!(
                    "universal/{}: {} phys layers ({} slots, passes={}), {} embd, {} experts, ctx {}, on {}",
                    cfg.arch,
                    cfg.n_phys,
                    cfg.n_slots,
                    cfg.n_passes,
                    cfg.n_embd,
                    cfg.n_expert,
                    ctx,
                    device_name
                );
                let net = Inkling2Gpu::new(backend, cfg, m, ctx)?;
                Ok(Self {
                    net: UniversalNet::Inkling2(Box::new(net)),
                    n_ctx: ctx,
                    n_vocab,
                    device_name,
                    spec_cp: None,
                })
            }
            other => bail!("architecture {} is not universal", other.as_str()),
        }
    }

    pub fn layer_dims(&self) -> (usize, usize) {
        match &self.net {
            UniversalNet::Dense(n) => (n.cfg().n_layer, n.cfg().n_embd),
            UniversalNet::Moe(n) => (n.cfg().n_layer, n.cfg().n_embd),
            UniversalNet::Qwen35Moe(n) => (n.cfg().n_layer, n.cfg().n_embd),
            UniversalNet::Lfm2(n) => (n.cfg().n_layer, n.cfg().n_embd),
            UniversalNet::Inkling2(n) => (n.cfg().n_slots, n.cfg().n_embd),
        }
    }

    pub fn set_control_vector(&mut self, cv: rustico_model::ControlVector) {
        match &mut self.net {
            UniversalNet::Dense(n) => n.set_control_vector(cv),
            UniversalNet::Moe(n) => n.set_control_vector(cv),
            UniversalNet::Qwen35Moe(n) => n.set_control_vector(cv),
            UniversalNet::Lfm2(n) => n.set_control_vector(cv),
            UniversalNet::Inkling2(n) => n.set_control_vector(cv),
        }
    }

    pub fn capture_last_hiddens(
        &mut self,
        st: &mut UniversalState,
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        match (&mut self.net, st) {
            (UniversalNet::Dense(n), UniversalState::Dense { inner, .. }) => {
                n.begin_capture();
                n.forward(inner, tokens, false)?;
                Ok(n.take_capture())
            }
            (UniversalNet::Moe(n), UniversalState::Moe { inner, .. }) => {
                n.begin_capture();
                n.forward(inner, tokens, false)?;
                Ok(n.take_capture())
            }
            (UniversalNet::Qwen35Moe(n), UniversalState::Qwen35Moe { inner, .. }) => {
                n.begin_capture();
                n.forward(inner, tokens, false)?;
                Ok(n.take_capture())
            }
            (UniversalNet::Lfm2(n), UniversalState::Lfm2 { inner, .. }) => {
                n.begin_capture();
                n.forward(inner, tokens, false)?;
                Ok(n.take_capture())
            }
            (UniversalNet::Inkling2(n), UniversalState::Inkling2 { inner, .. }) => {
                n.begin_capture();
                n.forward(inner, tokens, false)?;
                Ok(n.take_capture())
            }
            _ => bail!("state/model architecture mismatch"),
        }
    }

    pub fn new_state_inner(&self) -> UniversalState {
        match &self.net {
            UniversalNet::Dense(n) => UniversalState::Dense {
                inner: n.new_state(),
                media: Vec::new(),
            },
            UniversalNet::Moe(n) => UniversalState::Moe {
                inner: n.new_state(),
                media: Vec::new(),
            },
            UniversalNet::Qwen35Moe(n) => UniversalState::Qwen35Moe {
                inner: n.new_state(),
                media: Vec::new(),
            },
            UniversalNet::Lfm2(n) => UniversalState::Lfm2 {
                inner: n.new_state(),
                media: Vec::new(),
            },
            UniversalNet::Inkling2(n) => UniversalState::Inkling2 {
                inner: n.new_state(),
                media: Vec::new(),
            },
        }
    }

    pub fn forward_inner(
        &mut self,
        st: &mut UniversalState,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, UniversalError<B::Error>> {
        match (&mut self.net, st) {
            (UniversalNet::Dense(n), UniversalState::Dense { inner, media }) => {
                n.forward_with_media(inner, tokens, media, want_logits)
            }
            (UniversalNet::Moe(n), UniversalState::Moe { inner, media }) => {
                n.forward_with_media(inner, tokens, media, want_logits)
            }
            (UniversalNet::Qwen35Moe(n), UniversalState::Qwen35Moe { inner, media }) => {
                n.forward_with_media(inner, tokens, media, want_logits)
            }
            (UniversalNet::Lfm2(n), UniversalState::Lfm2 { inner, media }) => {
                n.forward_with_media(inner, tokens, media, want_logits)
            }
            (UniversalNet::Inkling2(n), UniversalState::Inkling2 { inner, media }) => {
                let t = tokens.len();
                let pos0 = inner.pos;
                let pos1 = pos0 + t;
                let has_overlap = media.iter().any(|m| {
                    let m_end = m.start + m.gh * m.gw;
                    m.start < pos1 && pos0 < m_end
                });
                if !has_overlap {
                    return n.forward(inner, tokens, want_logits);
                }
                let e = n.cfg().n_embd;
                let mut cur = 0usize;
                let mut final_out = None;
                while cur < t {
                    let abs = pos0 + cur;
                    if let Some(m) = media
                        .iter()
                        .find(|m| abs >= m.start && abs < m.start + m.gh * m.gw)
                    {
                        let m_end = m.start + m.gh * m.gw;
                        let take = (m_end - abs).min(t - cur);
                        let emb_off = (abs - m.start) * e;
                        let is_last = cur + take == t;
                        final_out = n.forward_embeddings(
                            inner,
                            &m.embeds[emb_off..emb_off + take * e],
                            false,
                            is_last && want_logits,
                        )?;
                        cur += take;
                    } else {
                        let next_m = media
                            .iter()
                            .filter(|m| m.start > abs)
                            .map(|m| m.start)
                            .min()
                            .unwrap_or(pos1);
                        let take = (next_m - abs).min(t - cur);
                        let is_last = cur + take == t;
                        final_out =
                            n.forward(inner, &tokens[cur..cur + take], is_last && want_logits)?;
                        cur += take;
                    }
                }
                Ok(final_out)
            }
            _ => unreachable!("state variant matches net variant"),
        }
    }

    pub fn verify_inner(
        &mut self,
        st: &mut UniversalState,
        tokens: &[u32],
    ) -> Result<Vec<f32>, UniversalError<B::Error>> {
        match (&mut self.net, st) {
            (UniversalNet::Dense(n), UniversalState::Dense { inner, .. }) => {
                n.verify(inner, tokens)
            }
            (UniversalNet::Moe(n), UniversalState::Moe { inner, .. }) => n.verify(inner, tokens),
            (UniversalNet::Qwen35Moe(n), UniversalState::Qwen35Moe { inner, .. }) => {
                n.verify(inner, tokens)
            }
            (UniversalNet::Lfm2(n), UniversalState::Lfm2 { inner, .. }) => n.verify(inner, tokens),
            (UniversalNet::Inkling2(n), UniversalState::Inkling2 { inner, .. }) => {
                n.verify(inner, tokens)
            }
            _ => unreachable!("state variant matches net variant"),
        }
    }
}

/// Checkpoint for [`UniversalRunner`]: O(1) position for pure-KV models, cloned state for
/// recurrent/shortconv models (`lfm2`, `inkling2`).
pub enum UniversalCheckpoint {
    Pos(usize),
    Full(Box<UniversalState>),
}

impl<B: Backend> Forward for UniversalRunner<'_, B> {
    type State = UniversalState;
    type Checkpoint = UniversalCheckpoint;
    type Error = UniversalError<B::Error>;

    fn n_vocab(&self) -> usize {
        self.n_vocab
    }

    fn max_batch(&self) -> usize {
        MAX_CHUNK
    }

    fn new_state(&mut self) -> Result<Self::State, Self::Error> {
        Ok(self.new_state_inner())
    }

    fn checkpoint(&mut self, st: &Self::State) -> Result<Self::Checkpoint, Self::Error> {
        match st {
            UniversalState::Dense { inner, .. } => Ok(UniversalCheckpoint::Pos(inner.pos())),
            UniversalState::Moe { inner, .. } => Ok(UniversalCheckpoint::Pos(inner.pos())),
            UniversalState::Qwen35Moe { .. }
            | UniversalState::Lfm2 { .. }
            | UniversalState::Inkling2 { .. } => {
                Ok(UniversalCheckpoint::Full(Box::new(st.clone())))
            }
        }
    }

    fn rewind(&mut self, st: &mut Self::State, cp: &Self::Checkpoint) -> Result<(), Self::Error> {
        match (st, cp) {
            (UniversalState::Dense { inner, .. }, UniversalCheckpoint::Pos(p)) => inner.rewind(*p),
            (UniversalState::Moe { inner, .. }, UniversalCheckpoint::Pos(p)) => inner.rewind(*p),
            (s, UniversalCheckpoint::Full(saved)) => *s = (**saved).clone(),
            _ => {}
        }
        Ok(())
    }

    fn forward(
        &mut self,
        st: &mut Self::State,
        tokens: &[u32],
        logits: Option<&mut [f32]>,
    ) -> Result<(), Self::Error> {
        let out = self.forward_inner(st, tokens, logits.is_some())?;
        if let (Some(dst), Some(src)) = (logits, out) {
            dst[..src.len()].copy_from_slice(&src);
        }
        Ok(())
    }

    fn spec_supported(&self) -> bool {
        true
    }

    fn spec_begin(&mut self, st: &mut Self::State) -> Result<(), Self::Error> {
        self.spec_cp = Some(self.checkpoint(st)?);
        Ok(())
    }

    fn spec_rollback(&mut self, st: &mut Self::State) -> Result<(), Self::Error> {
        if let Some(cp) = self.spec_cp.take() {
            self.rewind(st, &cp)?;
        }
        Ok(())
    }

    fn spec_commit(&mut self, _st: &mut Self::State) {
        self.spec_cp = None;
    }

    fn spec_restore(
        &mut self,
        st: &mut Self::State,
        _tokens: &[u32],
        m: usize,
    ) -> Result<bool, Self::Error> {
        match (st, &self.spec_cp) {
            (UniversalState::Dense { inner, .. }, Some(UniversalCheckpoint::Pos(p0))) => {
                inner.rewind(p0 + m + 1);
                self.spec_cp = None;
                Ok(true)
            }
            (UniversalState::Moe { inner, .. }, Some(UniversalCheckpoint::Pos(p0))) => {
                inner.rewind(p0 + m + 1);
                self.spec_cp = None;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn media_supported(&self) -> bool {
        true
    }

    fn attach_media(
        &mut self,
        st: &mut Self::State,
        media: &[rustico_engine::scheduler::Media],
    ) -> Result<(), Self::Error> {
        match st {
            UniversalState::Dense { media: dst, .. }
            | UniversalState::Moe { media: dst, .. }
            | UniversalState::Qwen35Moe { media: dst, .. }
            | UniversalState::Lfm2 { media: dst, .. }
            | UniversalState::Inkling2 { media: dst, .. } => *dst = media.to_vec(),
        }
        Ok(())
    }

    fn verify(
        &mut self,
        st: &mut Self::State,
        tokens: &[u32],
        logits: &mut [f32],
    ) -> Result<(), Self::Error> {
        let out = self.verify_inner(st, tokens)?;
        logits[..out.len()].copy_from_slice(&out);
        Ok(())
    }

    fn mtp_supported(&self) -> bool {
        match &self.net {
            UniversalNet::Moe(n) => n.mtp_supported(),
            UniversalNet::Qwen35Moe(n) => n.mtp_supported(),
            _ => false,
        }
    }

    fn mtp_draft(
        &mut self,
        st: &mut Self::State,
        last: u32,
        k: usize,
        _min_p: f32,
        out: &mut Vec<u32>,
    ) -> Result<(), Self::Error> {
        match (&mut self.net, st) {
            (UniversalNet::Moe(n), UniversalState::Moe { inner, .. }) => {
                n.mtp_draft(inner, last, k, out)
            }
            (UniversalNet::Qwen35Moe(n), UniversalState::Qwen35Moe { inner, .. }) => {
                n.mtp_draft(inner, last, k, out)
            }
            _ => {
                out.clear();
                Ok(())
            }
        }
    }
}

/// 100% GPU-resident SYCL fast path for `inkling2` / `inkling2_loop` (zero host↔GPU round-trips
/// between layers).
#[cfg(feature = "sycl")]
pub struct SyclInklingRunner<'m> {
    pub net: rustico_sycl::inkling2::SyclInkling2<'m>,
    pub n_ctx: usize,
    pub n_vocab: usize,
    pub device_name: String,
}

#[cfg(feature = "sycl")]
impl<'m> SyclInklingRunner<'m> {
    pub fn load(device_idx: usize, m: &'m GgufModel, req_ctx: usize) -> Result<Self> {
        let cfg = Inkling2Config::from_header(m.header())?;
        cfg.validate_tensors(m)?;
        let ctx = req_ctx.min(cfg.n_ctx_train);
        let n_vocab = cfg.n_vocab_unpadded;
        let net = rustico_sycl::inkling2::SyclInkling2::load(device_idx, cfg, m, ctx)?;
        let device_name = net.device_name();
        let c = net.cfg();
        eprintln!(
            "sycl/{} (native GPU): {} phys layers ({} slots, passes={}), {} embd, {} experts, ctx {}, on {}",
            c.arch, c.n_phys, c.n_slots, c.n_passes, c.n_embd, c.n_expert, ctx, device_name
        );
        Ok(Self {
            net,
            n_ctx: ctx,
            n_vocab,
            device_name,
        })
    }

    pub fn layer_dims(&self) -> (usize, usize) {
        let c = self.net.cfg();
        (c.n_slots, c.n_embd)
    }

    pub fn set_control_vector(&mut self, cv: &rustico_model::ControlVector) -> Result<()> {
        self.net.set_control_vector(cv)?;
        Ok(())
    }
}

#[cfg(feature = "sycl")]
pub struct SyclInklingRunnerState {
    inner: rustico_sycl::inkling2::SyclInkling2State,
    media: Vec<rustico_engine::scheduler::Media>,
}

#[cfg(feature = "sycl")]
impl Forward for SyclInklingRunner<'_> {
    type State = SyclInklingRunnerState;
    type Checkpoint = rustico_sycl::inkling2::SyclInkling2Checkpoint;
    type Error = rustico_sycl::SyclError;

    fn n_vocab(&self) -> usize {
        self.n_vocab
    }

    fn max_batch(&self) -> usize {
        MAX_CHUNK
    }

    fn new_state(&mut self) -> Result<Self::State, Self::Error> {
        Ok(SyclInklingRunnerState {
            inner: self.net.new_state()?,
            media: Vec::new(),
        })
    }

    fn checkpoint(&mut self, st: &Self::State) -> Result<Self::Checkpoint, Self::Error> {
        self.net.checkpoint(&st.inner)
    }

    fn rewind(&mut self, st: &mut Self::State, cp: &Self::Checkpoint) -> Result<(), Self::Error> {
        self.net.rewind(&mut st.inner, cp)
    }

    fn spec_supported(&self) -> bool {
        true
    }

    fn spec_begin(&mut self, st: &mut Self::State) -> Result<(), Self::Error> {
        self.net.spec_begin(&mut st.inner)
    }

    fn spec_rollback(&mut self, st: &mut Self::State) -> Result<(), Self::Error> {
        self.net.spec_rollback(&mut st.inner)
    }

    fn verify(
        &mut self,
        st: &mut Self::State,
        tokens: &[u32],
        logits: &mut [f32],
    ) -> Result<(), Self::Error> {
        let out = self.net.verify(&mut st.inner, tokens)?;
        logits[..out.len()].copy_from_slice(&out);
        Ok(())
    }

    fn media_supported(&self) -> bool {
        true
    }

    fn attach_media(
        &mut self,
        st: &mut Self::State,
        media: &[rustico_engine::scheduler::Media],
    ) -> Result<(), Self::Error> {
        st.media = media.to_vec();
        Ok(())
    }

    fn forward(
        &mut self,
        st: &mut Self::State,
        tokens: &[u32],
        logits: Option<&mut [f32]>,
    ) -> Result<(), Self::Error> {
        let t = tokens.len();
        if t == 0 {
            return Ok(());
        }
        let pos0 = st.inner.pos();
        let pos1 = pos0 + t;
        let has_overlap = st.media.iter().any(|m| {
            let m_end = m.start + m.gh * m.gw;
            m.start < pos1 && pos0 < m_end
        });
        if !has_overlap {
            let out = self.net.forward(&mut st.inner, tokens, logits.is_some())?;
            if let (Some(dst), Some(src)) = (logits, out) {
                dst[..src.len()].copy_from_slice(&src);
            }
            return Ok(());
        }

        // Split [pos0, pos1) into contiguous text and image-embedding runs.
        let e = self.net.cfg().n_embd;
        let mut cur = 0usize;
        let mut final_out = None;
        while cur < t {
            let abs = pos0 + cur;
            if let Some(m) = st
                .media
                .iter()
                .find(|m| abs >= m.start && abs < m.start + m.gh * m.gw)
            {
                let m_end = m.start + m.gh * m.gw;
                let take = (m_end - abs).min(t - cur);
                let emb_off = (abs - m.start) * e;
                let is_last = cur + take == t;
                final_out = self.net.forward_embeddings(
                    &mut st.inner,
                    &m.embeds[emb_off..emb_off + take * e],
                    false,
                    is_last && logits.is_some(),
                )?;
                cur += take;
            } else {
                let next_m = st
                    .media
                    .iter()
                    .filter(|m| m.start > abs)
                    .map(|m| m.start)
                    .min()
                    .unwrap_or(pos1);
                let take = (next_m - abs).min(t - cur);
                let is_last = cur + take == t;
                final_out = self.net.forward(
                    &mut st.inner,
                    &tokens[cur..cur + take],
                    is_last && logits.is_some(),
                )?;
                cur += take;
            }
        }
        if let (Some(dst), Some(src)) = (logits, final_out) {
            dst[..src.len()].copy_from_slice(&src);
        }
        Ok(())
    }
}
