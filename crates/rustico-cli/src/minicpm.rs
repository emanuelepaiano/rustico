//! CLI / server bridge for MiniCPM (and dense Llama-like) models on the fast CPU backend.

use std::path::Path;

use anyhow::Result;
use rustico_cpu::minicpm::{MiniCpmCpu, MiniCpmState};
use rustico_engine::Forward;
use rustico_gguf::{GgufFile, GgufModel};
use rustico_model::minicpm::MiniCpmConfig;

/// Maximum prefill tokens processed per forward call.
pub const MAX_CHUNK: usize = 512;

/// True when `path` is a MiniCPM (or dense Llama) GGUF file.
pub fn is_minicpm(path: &Path) -> bool {
    GgufFile::open(path)
        .ok()
        .and_then(|f| {
            f.header
                .architecture()
                .map(MiniCpmConfig::is_supported_arch)
        })
        .unwrap_or(false)
}

pub struct Runner<'m> {
    pub net: MiniCpmCpu<'m>,
    spec_pos: usize,
}

impl<'m> Runner<'m> {
    pub fn load(m: &'m GgufModel, ctx: usize, threads: Option<usize>) -> Result<Self> {
        let cfg = MiniCpmConfig::from_header(m.header())?;
        cfg.validate_tensors(m)?;
        let ctx = ctx.min(cfg.n_ctx);
        let net = MiniCpmCpu::new(cfg, m, ctx, threads)?;
        let c = net.config();
        let kv_mib =
            (c.n_layer * 2 * ctx * c.n_head_kv * c.head_dim * 4) as f64 / (1u64 << 20) as f64;
        eprintln!(
            "minicpm ({}): {} layers, {} embd, {} heads ({} kv), ctx {}, F32 KV {:.1} MiB, {} CPU thread(s)",
            c.arch,
            c.n_layer,
            c.n_embd,
            c.n_head,
            c.n_head_kv,
            ctx,
            kv_mib,
            net.threads(),
        );
        Ok(Self { net, spec_pos: 0 })
    }
}

pub struct MiniCpmRunnerState {
    inner: MiniCpmState,
    media: Vec<rustico_engine::scheduler::Media>,
}

impl Forward for Runner<'_> {
    type State = MiniCpmRunnerState;
    type Checkpoint = usize;
    type Error = rustico_cpu::reference::WeightError;

    fn n_vocab(&self) -> usize {
        self.net.config().n_vocab
    }

    fn max_batch(&self) -> usize {
        MAX_CHUNK
    }

    fn new_state(&mut self) -> Result<Self::State, Self::Error> {
        Ok(MiniCpmRunnerState {
            inner: self.net.new_state(),
            media: Vec::new(),
        })
    }

    fn checkpoint(&mut self, st: &Self::State) -> Result<Self::Checkpoint, Self::Error> {
        Ok(st.inner.pos())
    }

    fn rewind(&mut self, st: &mut Self::State, cp: &Self::Checkpoint) -> Result<(), Self::Error> {
        st.inner.truncate(*cp);
        Ok(())
    }

    fn forward(
        &mut self,
        st: &mut Self::State,
        tokens: &[u32],
        logits: Option<&mut [f32]>,
    ) -> Result<(), Self::Error> {
        let out =
            self.net
                .forward_with_media(&mut st.inner, tokens, &st.media, logits.is_some())?;
        if let (Some(dst), Some(src)) = (logits, out) {
            dst[..src.len()].copy_from_slice(&src);
        }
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

    fn spec_supported(&self) -> bool {
        true
    }

    fn spec_begin(&mut self, st: &mut Self::State) -> Result<(), Self::Error> {
        self.spec_pos = st.inner.pos();
        Ok(())
    }

    fn spec_rollback(&mut self, st: &mut Self::State) -> Result<(), Self::Error> {
        st.inner.truncate(self.spec_pos);
        Ok(())
    }

    fn spec_restore(
        &mut self,
        st: &mut Self::State,
        _tokens: &[u32],
        m: usize,
    ) -> Result<bool, Self::Error> {
        st.inner.truncate(self.spec_pos + m + 1);
        Ok(true)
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
}
