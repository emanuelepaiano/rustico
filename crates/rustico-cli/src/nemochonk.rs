//! NemoChonk behind the scheduler: its device forward (`rustico_nemochonk`, on any backend that
//! implements [`NemoDevice`]) as a [`Forward`], and the loading of one with the experts the
//! memory plan keeps on the device.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, bail};
use rustico_engine::scheduler::Forward;
use rustico_gguf::GgufModel;
use rustico_model::nemochonk::NemoChonkConfig;
use rustico_moe::nemochonk::{Options, split};
use rustico_nemochonk::{Checkpoint, NemoChonk, NemoDevice, State, Usage, most_used_experts};

/// Most tokens of one device pass: more would grow the activation buffers without a gain, the
/// experts on the host dominate.
pub const MAX_CHUNK: usize = 64;
/// Device memory left to the driver and the activations.
const RESERVE: u64 = 1 << 30;

/// Tokens between two writes of the usage file.
const SAVE_EVERY: usize = 256;
const WARM_THREADS: usize = 4;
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

/// Reads the experts that stay in RAM into the page cache, in file order: the first requests
/// would otherwise fetch them from disk one by one, at random. Skipped when they do not fit in
/// the memory available.
fn warm_host_experts(
    model: &GgufModel,
    resident: &[Vec<u32>],
    n_expert: usize,
    ram_budget: Option<u64>,
) {
    let mut slices = Vec::new();
    for (il, ids) in resident.iter().enumerate() {
        let mut on_device = vec![false; n_expert];
        ids.iter().for_each(|&e| on_device[e as usize] = true);
        for name in ["ffn_down_exps", "ffn_up_exps"] {
            let Some(data) = model.tensor_data(&format!("blk.{il}.{name}.weight")) else {
                continue;
            };
            let host = data.chunks_exact(data.len() / n_expert).zip(&on_device);
            slices.extend(host.filter(|(_, on)| !**on).map(|(e, _)| e));
        }
    }
    let bytes: u64 = slices.iter().map(|s| s.len() as u64).sum();
    let gib = bytes as f64 / (1u64 << 30) as f64;
    let available = crate::profile::mem_available();
    if bytes > ram_budget.map_or(available, |b| b.min(available)) {
        eprintln!("nemochonk: {gib:.1} GiB of experts do not fit in the free RAM, not read ahead");
        return;
    }
    let start = std::time::Instant::now();
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..WARM_THREADS {
            scope.spawn(|| {
                while let Some(slice) = slices.get(next.fetch_add(1, Ordering::Relaxed)) {
                    read_ahead(slice);
                    let sum = slice.iter().step_by(4096).fold(0u8, |a, &b| a ^ b);
                    std::hint::black_box(sum);
                }
            });
        }
    });
    eprintln!(
        "nemochonk: {gib:.1} GiB of host experts in RAM in {:.1} s",
        start.elapsed().as_secs_f64()
    );
}

/// Asks for the whole of a mapped slice at once: by page faults alone the kernel sees several
/// threads at different offsets, gives up on read-ahead and reads 4 KiB at a time.
fn read_ahead(slice: &[u8]) {
    #[cfg(unix)]
    {
        // SAFETY: sysconf has no preconditions.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
        let start = slice.as_ptr() as usize;
        let from = start - start % page;
        // SAFETY: the range starts on the page holding the slice's first byte and ends with the
        // slice, so it is mapped; WILLNEED changes no content.
        unsafe {
            libc::madvise(
                from as *mut libc::c_void,
                start - from + slice.len(),
                libc::MADV_WILLNEED,
            );
        }
    }
    #[cfg(not(unix))]
    let _ = slice;
}

/// Whether the model file is a NemoChonk (the other commands expect a Qwen4).
pub fn is_nemochonk(model: &Path) -> bool {
    rustico_gguf::GgufModel::open(model)
        .is_ok_and(|m| m.header().get_str("general.architecture") == Some("nemochonk"))
}

/// What the device flag, the budgets and the sequences ask for.
pub struct LoadOptions {
    /// The device's `(total, free)` memory, where it reports it.
    pub memory: Option<(u64, u64)>,
    /// `None`: the free device memory.
    pub vram_budget: Option<u64>,
    pub ram_budget: Option<u64>,
    /// Positions of one sequence.
    pub ctx: usize,
    pub n_seq: usize,
    pub chunk: usize,
    pub threads: usize,
    /// Most tokens of a draft to verify in one call (0: no speculation).
    pub max_draft: usize,
    /// Read at load and rewritten while serving (see [`usage_path`]).
    pub usage: Option<PathBuf>,
}

pub struct Runner<'m, D: NemoDevice> {
    net: NemoChonk<'m, D>,
    speculate: bool,
    usage_path: Option<PathBuf>,
    unsaved: usize,
}

impl<D: NemoDevice> Runner<'_, D> {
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

impl<D: NemoDevice> Drop for Runner<'_, D> {
    fn drop(&mut self) {
        self.save_usage();
    }
}

/// Loads the model with the resident experts of the plan.
pub fn load<'m, D: NemoDevice>(
    model: &'m GgufModel,
    o: &LoadOptions,
    dev: D,
) -> Result<Runner<'m, D>> {
    let cfg = NemoChonkConfig::from_header(model.header())?;
    cfg.validate_tensors(model)?;
    let vram = match o.vram_budget {
        Some(b) => b,
        None => {
            let (total, free) = o
                .memory
                .context("the device does not report its memory: give --vram-budget")?;
            let free = if free > 0 { free } else { total };
            // `split` keeps the reserve out of it
            free
        }
    };
    let plan = split(
        model.tensors(),
        &cfg,
        &Options {
            vram_budget: vram,
            // the experts on the host are mapped from the file: a small RAM budget makes them
            // come from disk (warned below), it does not stop the load
            ram_budget: None,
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
    if o.ram_budget.is_some_and(|b| plan.host_experts > b) {
        eprintln!(
            "nemochonk: the experts left on the host exceed --ram-budget: part of them is read \
             from disk at every token"
        );
    }
    if seen.is_some() {
        eprintln!("nemochonk: keeping the experts used most in the previous runs");
    }
    let kept = most_used_experts(seen.as_ref().unwrap_or(&Vec::new()), &counts, n_expert);
    let mut net = NemoChonk::new(
        dev,
        cfg,
        model,
        &kept,
        o.ctx,
        o.chunk.clamp(1, MAX_CHUNK),
        rustico_cpu::threads::ThreadPool::new(o.threads, None),
    )?;
    if let Some(seen) = seen {
        net.usage = seen;
    }
    warm_host_experts(model, &kept, n_expert, o.ram_budget);
    if o.max_draft > 0 {
        net.enable_verify(o.max_draft + 1)?;
    }
    Ok(Runner {
        net,
        speculate: o.max_draft > 0,
        usage_path: o.usage.clone(),
        unsaved: 0,
    })
}

impl<D: NemoDevice> Forward for Runner<'_, D> {
    type State = State<D::Buf>;
    type Checkpoint = Checkpoint;
    type Error = D::Error;

    fn n_vocab(&self) -> usize {
        self.net.cfg.n_vocab as usize
    }

    fn max_batch(&self) -> usize {
        self.net.chunk()
    }

    fn new_state(&mut self) -> Result<Self::State, D::Error> {
        self.net.new_state()
    }

    fn forward(
        &mut self,
        st: &mut Self::State,
        tokens: &[u32],
        mut logits: Option<&mut [f32]>,
    ) -> Result<(), D::Error> {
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

    fn checkpoint(&mut self, st: &Self::State) -> Result<Checkpoint, D::Error> {
        self.net.checkpoint(st)
    }

    fn rewind(&mut self, st: &mut Self::State, cp: &Checkpoint) -> Result<(), D::Error> {
        self.net.restore(st, cp)
    }

    fn spec_supported(&self) -> bool {
        self.speculate
    }

    /// Nothing to do: [`NemoChonk::verify`] keeps what it needs to come back.
    fn spec_begin(&mut self, _st: &mut Self::State) -> Result<(), D::Error> {
        Ok(())
    }

    fn verify(
        &mut self,
        st: &mut Self::State,
        tokens: &[u32],
        logits: &mut [f32],
    ) -> Result<(), D::Error> {
        logits.copy_from_slice(&self.net.verify(st, tokens)?);
        self.unsaved += tokens.len();
        Ok(())
    }

    fn spec_restore(
        &mut self,
        st: &mut Self::State,
        _tokens: &[u32],
        m: usize,
    ) -> Result<bool, D::Error> {
        self.net.keep(st, m + 1)?;
        Ok(true)
    }

    fn spec_rollback(&mut self, st: &mut Self::State) -> Result<(), D::Error> {
        self.net.keep(st, 0)
    }

    fn prefix_cache_supported(&self) -> bool {
        true
    }

    fn export_kv(&mut self, st: &Self::State, from: usize, to: usize) -> Result<Vec<u8>, D::Error> {
        self.net.export_rows(st, from, to)
    }

    fn import_kv(
        &mut self,
        st: &mut Self::State,
        from: usize,
        data: &[u8],
    ) -> Result<(), D::Error> {
        self.net.import_rows(st, from, data)
    }

    fn restore_recurrent(&mut self, st: &mut Self::State, cp: &Checkpoint) -> Result<(), D::Error> {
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

/// A draft and the token before it stay under the 16 (Vulkan) and 17 (CUDA) tokens from which they multiply
/// matrices another way, with other roundings: greedy output would not be that of plain decoding.
const MAX_DRAFT: usize = 14;

/// Most tokens to draft (0: no speculation); n-grams are the only drafts of this model.
pub fn max_draft(spec: &[String], draft_max: usize) -> Result<usize> {
    if let Some(m) = spec.iter().find(|m| *m != "ngram") {
        bail!("nemochonk does not support --spec {m} (only ngram)");
    }
    if spec.is_empty() {
        return Ok(0);
    }
    if draft_max == 0 {
        bail!("--draft-max must be at least 1");
    }
    Ok(draft_max.min(MAX_DRAFT))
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
    fn only_ngram_drafts_of_a_bounded_length() {
        let spec = |s: &[&str]| s.iter().map(|m| m.to_string()).collect::<Vec<_>>();
        assert_eq!(max_draft(&spec(&[]), 8).unwrap(), 0);
        assert_eq!(max_draft(&spec(&["ngram"]), 8).unwrap(), 8);
        assert_eq!(max_draft(&spec(&["ngram"]), 40).unwrap(), MAX_DRAFT);
        assert!(max_draft(&spec(&["ngram"]), 0).is_err());
        assert!(max_draft(&spec(&["ngram", "mtp"]), 8).is_err());
    }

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
