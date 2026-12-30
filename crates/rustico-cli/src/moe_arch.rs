//! CLI / server bridge for general MoE models (`qwen3moe`, `deepseek2`, `mixtral`, `gpt-oss`,
//! M20 P4.1–P4.3) on the fast CPU backend.

use std::path::Path;

use anyhow::Result;
use rustico_cpu::moe_arch::{GeneralMoeCpu, GeneralMoeState};
use rustico_engine::Forward;
use rustico_gguf::{GgufFile, GgufModel};
use rustico_model::moe_arch::GeneralMoeConfig;

/// Maximum prefill tokens processed per forward call.
pub const MAX_CHUNK: usize = 256;

/// True when `path` is a general MoE GGUF file (`qwen3moe`, `deepseek2`, `mixtral`, `gpt-oss`).
pub fn is_general_moe(path: &Path) -> bool {
    GgufFile::open(path)
        .ok()
        .and_then(|f| {
            f.header
                .architecture()
                .map(GeneralMoeConfig::is_supported_arch)
        })
        .unwrap_or(false)
}

pub struct Runner<'m> {
    pub net: GeneralMoeCpu<'m>,
    spec_pos: usize,
}

impl<'m> Runner<'m> {
    pub fn load(m: &'m GgufModel, ctx: usize, threads: Option<usize>) -> Result<Self> {
        let cfg = GeneralMoeConfig::from_header(m.header())?;
        cfg.validate_tensors(m)?;
        let ctx = ctx.min(cfg.n_ctx);
        let net = GeneralMoeCpu::new(cfg, m, ctx, threads)?;
        let c = net.config();
        eprintln!(
            "moe ({}): {} layers, {} embd, {} experts ({} used), ctx {}, {} CPU thread(s)",
            c.arch_prefix,
            c.n_layer,
            c.n_embd,
            c.n_expert,
            c.n_expert_used,
            ctx,
            net.threads(),
        );
        Ok(Self { net, spec_pos: 0 })
    }
}

impl Forward for Runner<'_> {
    type State = GeneralMoeState;
    type Checkpoint = usize;
    type Error = rustico_cpu::reference::WeightError;

    fn n_vocab(&self) -> usize {
        self.net.config().n_vocab
    }

    fn max_batch(&self) -> usize {
        MAX_CHUNK
    }

    fn new_state(&mut self) -> Result<Self::State, Self::Error> {
        Ok(self.net.new_state())
    }

    fn checkpoint(&mut self, st: &Self::State) -> Result<Self::Checkpoint, Self::Error> {
        Ok(st.pos())
    }

    fn rewind(&mut self, st: &mut Self::State, cp: &Self::Checkpoint) -> Result<(), Self::Error> {
        st.truncate(*cp);
        Ok(())
    }

    fn forward(
        &mut self,
        st: &mut Self::State,
        tokens: &[u32],
        logits: Option<&mut [f32]>,
    ) -> Result<(), Self::Error> {
        let out = self.net.forward(st, tokens, logits.is_some())?;
        if let (Some(dst), Some(src)) = (logits, out) {
            dst[..src.len()].copy_from_slice(&src);
        }
        Ok(())
    }

    fn spec_supported(&self) -> bool {
        true
    }

    fn spec_begin(&mut self, st: &mut Self::State) -> Result<(), Self::Error> {
        self.spec_pos = st.pos();
        Ok(())
    }

    fn spec_rollback(&mut self, st: &mut Self::State) -> Result<(), Self::Error> {
        st.truncate(self.spec_pos);
        Ok(())
    }

    fn spec_restore(
        &mut self,
        st: &mut Self::State,
        _tokens: &[u32],
        m: usize,
    ) -> Result<bool, Self::Error> {
        st.truncate(self.spec_pos + m + 1);
        Ok(true)
    }

    fn verify(
        &mut self,
        st: &mut Self::State,
        tokens: &[u32],
        logits: &mut [f32],
    ) -> Result<(), Self::Error> {
        let out = self.net.verify(st, tokens)?;
        logits[..out.len()].copy_from_slice(&out);
        Ok(())
    }
}
