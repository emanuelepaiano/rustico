//! NemoChonk behind the scheduler: its device forward (`rustico_sycl::nemochonk`) as a
//! [`Forward`], and the loading of one with the experts the memory plan keeps on the device.

use std::path::Path;

use anyhow::{Context, Result, bail};
use rustico_engine::scheduler::Forward;
use rustico_gguf::GgufModel;
use rustico_model::nemochonk::NemoChonkConfig;
use rustico_moe::nemochonk::{Options, split};
use rustico_sycl::nemochonk::{Checkpoint, NemoChonkSycl, State, first_experts};
use rustico_sycl::{SyclDevice, SyclError};

/// Most tokens of one device pass: more would grow the activation buffers without a gain, the
/// experts on the host dominate.
pub const MAX_CHUNK: usize = 64;
/// Device memory left to the driver and the activations.
const RESERVE: u64 = 1 << 30;

/// Whether the model file is a NemoChonk (the other commands expect a Qwen4).
pub fn is_nemochonk(model: &Path) -> bool {
    rustico_gguf::GgufModel::open(model)
        .is_ok_and(|m| m.header().get_str("general.architecture") == Some("nemochonk"))
}

/// What `--sycl N`, the budgets and the sequences ask for.
pub struct LoadOptions {
    pub device: usize,
    /// `None`: the free device memory.
    pub vram_budget: Option<u64>,
    pub ram_budget: Option<u64>,
    /// Positions of one sequence.
    pub ctx: usize,
    pub n_seq: usize,
    pub chunk: usize,
    pub threads: usize,
}

pub struct Runner<'m> {
    net: NemoChonkSycl<'m>,
}

/// Loads the model with the resident experts of the plan.
pub fn load<'m>(model: &'m GgufModel, o: &LoadOptions) -> Result<Runner<'m>> {
    let cfg = NemoChonkConfig::from_header(model.header())?;
    cfg.validate_tensors(model)?;
    let vram = match o.vram_budget {
        Some(b) => b,
        None => {
            let (total, free) = rustico_sycl::device_memory(o.device)
                .context("the device does not report its memory: give --vram-budget")?;
            let free = if free > 0 { free } else { total };
            free.saturating_sub(RESERVE)
        }
    };
    let plan = split(
        model.tensors(),
        &cfg,
        &Options {
            vram_budget: vram,
            ram_budget: o.ram_budget,
            ctx: o.ctx,
            n_seq: o.n_seq,
            reserve: RESERVE,
        },
    )?;
    let counts: Vec<usize> = plan.resident.iter().map(|&n| n as usize).collect();
    let total = plan.device_experts + plan.host_experts;
    eprintln!(
        "nemochonk: {:.1} of {:.1} GiB of experts on the device, the rest read from RAM; \
         {} positions, {} sequence(s)",
        plan.device_experts as f64 / (1u64 << 30) as f64,
        total as f64 / (1u64 << 30) as f64,
        o.ctx,
        o.n_seq
    );
    let dev = SyclDevice::new(o.device)?;
    let net = NemoChonkSycl::new(
        dev,
        cfg,
        model,
        &first_experts(&counts),
        o.ctx,
        o.chunk.clamp(1, MAX_CHUNK),
        rustico_cpu::threads::ThreadPool::new(o.threads, None),
    )?;
    Ok(Runner { net })
}

impl Forward for Runner<'_> {
    type State = State;
    type Checkpoint = Checkpoint;
    type Error = SyclError;

    fn n_vocab(&self) -> usize {
        self.net.cfg.n_vocab as usize
    }

    fn max_batch(&self) -> usize {
        self.net.chunk()
    }

    fn new_state(&mut self) -> Result<State, SyclError> {
        self.net.new_state()
    }

    fn forward(
        &mut self,
        st: &mut State,
        tokens: &[u32],
        mut logits: Option<&mut [f32]>,
    ) -> Result<(), SyclError> {
        let chunk = self.net.chunk();
        let calls = tokens.len().div_ceil(chunk);
        for (i, part) in tokens.chunks(chunk).enumerate() {
            let want = logits.is_some() && i + 1 == calls;
            let out = self.net.forward(st, part, want, None, None)?;
            if let (Some(out), Some(into)) = (out, logits.as_deref_mut()) {
                into.copy_from_slice(&out);
            }
        }
        Ok(())
    }

    fn checkpoint(&mut self, st: &State) -> Result<Checkpoint, SyclError> {
        self.net.checkpoint(st)
    }

    fn rewind(&mut self, st: &mut State, cp: &Checkpoint) -> Result<(), SyclError> {
        self.net.restore(st, cp)
    }

    fn prefix_cache_supported(&self) -> bool {
        true
    }

    fn export_kv(&mut self, st: &State, from: usize, to: usize) -> Result<Vec<u8>, SyclError> {
        self.net.export_rows(st, from, to)
    }

    fn import_kv(&mut self, st: &mut State, from: usize, data: &[u8]) -> Result<(), SyclError> {
        self.net.import_rows(st, from, data)
    }

    fn restore_recurrent(&mut self, st: &mut State, cp: &Checkpoint) -> Result<(), SyclError> {
        self.net.restore(st, cp)
    }

    fn encode_checkpoint(&self, cp: &Checkpoint) -> Option<Vec<u8>> {
        Some(cp.encode())
    }

    fn decode_checkpoint(&self, bytes: &[u8]) -> Option<Checkpoint> {
        Checkpoint::decode(bytes)
    }

    fn checkpoint_bytes(&self, cp: &Checkpoint) -> usize {
        cp.bytes()
    }
}

/// The options of the server that do not apply to this model.
pub fn refuse(flags: &[(bool, &str)]) -> Result<()> {
    if let Some((_, f)) = flags.iter().find(|(set, _)| *set) {
        bail!("nemochonk does not support {f}");
    }
    Ok(())
}
