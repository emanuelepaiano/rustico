//! CLI / server bridge for `DeepSeek-V4.1` (`general.architecture = "deepseek41"`).

use std::path::Path;

use anyhow::Result;
use rustico_backend::Backend;
use rustico_deepseek41::{
    DeepSeek41Config, DeepSeek41Error, DeepSeek41Gpu, DeepSeek41State, PleTable,
};
use rustico_engine::Forward;
use rustico_gguf::{GgufFile, GgufModel};

/// Maximum prefill tokens processed per forward call.
pub const MAX_CHUNK: usize = 512;

/// True when `path` is a DeepSeek-V4.1 GGUF file (`general.architecture == "deepseek41"`).
pub fn is_deepseek41(path: &Path) -> bool {
    GgufFile::open(path)
        .ok()
        .and_then(|f| f.header.architecture().map(|a| a == "deepseek41"))
        .unwrap_or(false)
}

pub struct Runner<'m, 'p, B: Backend + 'm> {
    pub net: DeepSeek41Gpu<'m, 'p, B>,
}

impl<'m, 'p, B: Backend + 'm> Runner<'m, 'p, B> {
    pub fn load(
        m: &'m GgufModel,
        ple_file: Option<&'p GgufFile>,
        dev: B,
        ctx: usize,
        vram_budget: Option<u64>,
        backend_label: &str,
    ) -> Result<Self> {
        let cfg = DeepSeek41Config::from_header(m.header())?;
        let ple = match (ple_file, &cfg.ple) {
            (Some(f), Some(pcfg)) => Some(PleTable::from_gguf(f, pcfg)?),
            (Some(_), None) => {
                eprintln!(
                    "deepseek41: warning: --ple was provided, but model has no ple.* metadata; ignoring"
                );
                None
            }
            (None, Some(pcfg)) => {
                eprintln!(
                    "deepseek41: note: model defines Engram PLE layers {:?}; pass --ple <engram.gguf> to enable",
                    pcfg.layers
                );
                None
            }
            (None, None) => None,
        };
        let net = DeepSeek41Gpu::new(dev, cfg, m, ple, ctx, vram_budget)?;
        let c = net.config();
        eprintln!(
            "deepseek41 ({backend_label}): {} layers, {} embd, {} heads (1 kv, win {}), {} experts \
             (top-{}, {}/layer in VRAM cache), ctx {}, ple {}",
            c.n_layer,
            c.n_embd,
            c.n_head,
            c.sliding_window,
            c.n_expert,
            c.n_expert_used,
            net.max_vram_experts_per_layer(),
            net.ctx(),
            if net.has_ple() { "on" } else { "off" },
        );
        Ok(Self { net })
    }
}

impl<'m, B: Backend + 'm> Forward for Runner<'m, '_, B> {
    type State = DeepSeek41State;
    type Checkpoint = DeepSeek41State;
    type Error = DeepSeek41Error;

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
        Ok(st.clone())
    }

    fn rewind(&mut self, st: &mut Self::State, cp: &Self::Checkpoint) -> Result<(), Self::Error> {
        *st = cp.clone();
        Ok(())
    }

    fn forward(
        &mut self,
        st: &mut Self::State,
        tokens: &[u32],
        logits: Option<&mut [f32]>,
    ) -> Result<(), Self::Error> {
        let out = self.net.forward(st, tokens)?;
        if let Some(dst) = logits {
            dst[..out.len()].copy_from_slice(&out);
        }
        Ok(())
    }
}
