//! NemoChonk behind the scheduler: its device forward (`rustico_sycl::nemochonk`) as a
//! [`Forward`], and the loading of one with the experts the memory plan keeps on the device.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use rustico_engine::scheduler::Forward;
use rustico_gguf::GgufModel;
use rustico_model::nemochonk::NemoChonkConfig;
use rustico_moe::nemochonk::{Options, split};
use rustico_sycl::nemochonk::{Checkpoint, NemoChonkSycl, State, Usage, most_used_experts};
use rustico_sycl::{SyclDevice, SyclError};

/// Most tokens of one device pass: more would grow the activation buffers without a gain, the
/// experts on the host dominate.
pub const MAX_CHUNK: usize = 64;
/// Device memory left to the driver and the activations.
const RESERVE: u64 = 1 << 30;

/// Tokens between two writes of the usage file.
const SAVE_EVERY: usize = 256;
const USAGE_MAGIC: &[u8; 4] = b"NCU1";

/// Where the router's choices for `model` are counted across runs: the next load keeps the most
/// used experts on the device.
pub fn usage_path(model: &Path) -> PathBuf {
    let name = model.file_name().unwrap_or_default().to_string_lossy();
    let size = std::fs::metadata(model).map_or(0, |m| m.len());
    crate::profile::cache_dir()
        .join("nemochonk")
        .join(format!("{name}-{size}.usage"))
}

fn encode_usage(usage: &Usage) -> Vec<u8> {
    let mut out = USAGE_MAGIC.to_vec();
    out.extend((usage.len() as u32).to_le_bytes());
    for layer in usage {
        out.extend((layer.len() as u32).to_le_bytes());
        out.extend(layer.iter().flat_map(|n| n.to_le_bytes()));
    }
    out
}

/// `None` unless the counts are of a model with `layers` layers of `n_expert` experts.
fn decode_usage(bytes: &[u8], layers: usize, n_expert: usize) -> Option<Usage> {
    let mut b = bytes.strip_prefix(USAGE_MAGIC.as_slice())?;
    let mut take = |n: usize| -> Option<&[u8]> {
        let (head, rest) = b.split_at_checked(n)?;
        b = rest;
        Some(head)
    };
    let number = |v: &[u8]| Some(u32::from_le_bytes(v.try_into().ok()?) as usize);
    if number(take(4)?)? != layers {
        return None;
    }
    let mut usage = Vec::with_capacity(layers);
    for _ in 0..layers {
        let n = number(take(4)?)?;
        if n != 0 && n != n_expert {
            return None;
        }
        let counts = take(8 * n)?;
        usage.push(
            counts
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap_or_default()))
                .collect(),
        );
    }
    b.is_empty().then_some(usage)
}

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
    /// Read at load and rewritten while serving (see [`usage_path`]).
    pub usage: Option<PathBuf>,
}

pub struct Runner<'m> {
    net: NemoChonkSycl<'m>,
    usage_path: Option<PathBuf>,
    unsaved: usize,
}

impl Runner<'_> {
    /// Writes the usage file, through a temporary one. Statistics only: a failure is reported
    /// and nothing else.
    fn save_usage(&mut self) {
        let Some(path) = self.usage_path.as_ref().filter(|_| self.unsaved > 0) else {
            return;
        };
        let tmp = path.with_extension("tmp");
        let write = || -> std::io::Result<()> {
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            std::fs::write(&tmp, encode_usage(&self.net.usage))?;
            std::fs::rename(&tmp, path)
        };
        if let Err(e) = write() {
            eprintln!("expert usage not saved to {}: {e}", path.display());
        }
        self.unsaved = 0;
    }
}

impl Drop for Runner<'_> {
    fn drop(&mut self) {
        self.save_usage();
    }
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
    let (layers, n_expert) = (cfg.layers.len(), cfg.n_expert as usize);
    let seen = o
        .usage
        .as_ref()
        .and_then(|p| std::fs::read(p).ok())
        .and_then(|b| decode_usage(&b, layers, n_expert));
    if seen.is_some() {
        eprintln!("nemochonk: keeping the experts used most in the previous runs");
    }
    let dev = SyclDevice::new(o.device)?;
    let mut net = NemoChonkSycl::new(
        dev,
        cfg,
        model,
        &most_used_experts(seen.as_ref().unwrap_or(&Vec::new()), &counts),
        o.ctx,
        o.chunk.clamp(1, MAX_CHUNK),
        rustico_cpu::threads::ThreadPool::new(o.threads, None),
    )?;
    if let Some(seen) = seen {
        net.usage = seen;
    }
    Ok(Runner {
        net,
        usage_path: o.usage.clone(),
        unsaved: 0,
    })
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
        self.unsaved += tokens.len();
        if self.unsaved >= SAVE_EVERY {
            self.save_usage();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_round_trip() {
        let usage: Usage = vec![Vec::new(), vec![3, 0, 7, u64::MAX]];
        let bytes = encode_usage(&usage);
        assert_eq!(decode_usage(&bytes, 2, 4), Some(usage));
        assert_eq!(decode_usage(&bytes, 3, 4), None);
        assert_eq!(decode_usage(&bytes, 2, 5), None);
        assert_eq!(decode_usage(&bytes[..bytes.len() - 1], 2, 4), None);
    }
}
