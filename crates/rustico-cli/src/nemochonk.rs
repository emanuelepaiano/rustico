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

/// Most tokens of one device pass on GPUs with >= 8 GiB VRAM (64 on smaller GPUs): larger chunks
/// let the multi-token MXFP4 CPU/GPU kernels reuse each expert's weights across more tokens.
pub const MAX_CHUNK: usize = 256;
const SMALL_GPU_CHUNK: usize = 64;
/// Device memory left to the driver and the activations.
const RESERVE: u64 = 1 << 30;

/// Tokens between two writes of the usage file.
const SAVE_EVERY: usize = 256;
const WARM_THREADS: usize = 8;
/// RAM left free when the host's experts do not all fit: the sequences, the server, the system.
const WARM_MARGIN: u64 = 3 << 30;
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

/// The experts on the host (`bytes[il]` each) to read into RAM: all of them if they fit in
/// `room`, else those used most in the previous runs. In file order.
fn host_experts_for_ram(
    usage: &Usage,
    resident: &[Vec<u32>],
    bytes: &[u64],
    n_expert: usize,
    room: u64,
) -> Vec<(usize, usize)> {
    let mut all = Vec::new();
    for (il, ids) in resident.iter().enumerate().filter(|&(il, _)| bytes[il] > 0) {
        let mut on_device = vec![false; n_expert];
        ids.iter().for_each(|&e| on_device[e as usize] = true);
        let used = |e: usize| usage.get(il).and_then(|l| l.get(e)).copied().unwrap_or(0);
        let host = (0..n_expert).filter(|&e| !on_device[e]);
        all.extend(host.map(|e| (std::cmp::Reverse(used(e)), e, il)));
    }
    all.sort_unstable();
    let mut left = room;
    let mut picked: Vec<(usize, usize)> = all
        .into_iter()
        .map_while(|(_, e, il)| {
            left = left.checked_sub(bytes[il])?;
            Some((il, e))
        })
        .collect();
    picked.sort_unstable();
    picked
}

/// The resident experts used least in the previous runs, as many as fit in `room`.
fn first_to_leave(
    usage: &Usage,
    resident: &[Vec<u32>],
    bytes: &[u64],
    room: u64,
) -> Vec<(usize, usize)> {
    let used = |il: usize, e: usize| usage.get(il).and_then(|l| l.get(e)).copied().unwrap_or(0);
    let mut all: Vec<(u64, usize, usize)> = resident
        .iter()
        .enumerate()
        .flat_map(|(il, ids)| ids.iter().map(move |&e| (il, e as usize)))
        .map(|(il, e)| (used(il, e), e, il))
        .collect();
    all.sort_unstable();
    let mut left = room;
    all.into_iter()
        .map_while(|(_, e, il)| {
            left = left.checked_sub(bytes[il])?;
            Some((il, e))
        })
        .collect()
}

/// Reads the experts that stay in RAM into the page cache, in file order: the first requests
/// would otherwise fetch them from disk one by one, at random. Returns whether all of them fit.
fn warm_host_experts(
    model: &GgufModel,
    usage: &Usage,
    resident: &[Vec<u32>],
    n_expert: usize,
    ram_budget: Option<u64>,
    adapt: bool,
) -> bool {
    let tensors: Vec<[&[u8]; 2]> = (0..resident.len())
        .map(|il| {
            ["ffn_down_exps", "ffn_up_exps"].map(|name| {
                let data = model.tensor_data(&format!("blk.{il}.{name}.weight"));
                data.unwrap_or_default()
            })
        })
        .collect();
    let bytes: Vec<u64> = tensors
        .iter()
        .map(|t| t.iter().map(|d| (d.len() / n_expert) as u64).sum())
        .collect();
    let on_host = |il: usize| (n_expert - resident[il].len()) as u64;
    let total: u64 = (0..bytes.len()).map(|il| bytes[il] * on_host(il)).sum();
    let available = crate::profile::mem_available();
    let room = ram_budget.map_or(available, |b| b.min(available));
    let fit = total <= room;
    let room = if fit {
        room
    } else {
        room.saturating_sub(WARM_MARGIN)
    };
    let mut picked = host_experts_for_ram(usage, resident, &bytes, n_expert, room);
    if adapt && fit {
        // the first to leave the device when the text changes: from disk they would hold it up;
        // leave a wider margin (2 * WARM_MARGIN = 6 GiB) so pre-warming outgoing experts never
        // evicts host experts out of the page cache on 32–38 GB machines.
        let room = room.min(available.saturating_sub(2 * WARM_MARGIN));
        let room = room.saturating_sub(total);
        picked.extend(first_to_leave(usage, resident, &bytes, room));
        picked.sort_unstable();
    }
    let expert = |il: usize, e: usize| {
        tensors[il].map(|d| {
            let size = d.len() / n_expert;
            &d[e * size..(e + 1) * size]
        })
    };
    // what the upload to the device left in RAM would take the place of the host's
    for (il, ids) in resident.iter().enumerate() {
        for e in ids.iter().map(|&e| e as usize) {
            if picked.binary_search(&(il, e)).is_err() {
                expert(il, e)
                    .into_iter()
                    .for_each(rustico_cpu::engram::let_go);
            }
        }
    }
    let slices: Vec<&[u8]> = picked.iter().flat_map(|&(il, e)| expert(il, e)).collect();
    let read: u64 = slices.iter().map(|s| s.len() as u64).sum();
    let start = std::time::Instant::now();
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..WARM_THREADS {
            scope.spawn(|| {
                while let Some(slice) = slices.get(next.fetch_add(1, Ordering::Relaxed)) {
                    rustico_cpu::engram::read_ahead(slice);
                    let sum = slice.iter().step_by(4096).fold(0u8, |a, &b| a ^ b);
                    std::hint::black_box(sum);
                }
            });
        }
    });
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    eprintln!(
        "nemochonk: {:.1} of {:.1} GiB of host experts in RAM{} in {:.1} s{}",
        gib(read.min(total)),
        gib(total),
        if read > total {
            format!(", and {:.1} of the device's", gib(read - total))
        } else {
            String::new()
        },
        start.elapsed().as_secs_f64(),
        if fit {
            ""
        } else {
            "; the others are read from disk when used"
        }
    );
    fit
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
    /// The experts on the device follow the text, instead of staying those chosen at load (they
    /// stay with speculation).
    pub adapt: bool,
    /// KV cache types (`F32`, `F16`, `Q8_0`); falls back to `F32` on backends that only support
    /// `F32` KV.
    pub cache_k: rustico_gguf::GgmlType,
    pub cache_v: rustico_gguf::GgmlType,
    /// Optional adaptive top-k expert pruning (fewer experts per token when router mass concentrates).
    pub adaptive_topk: Option<rustico_nemochonk::AdaptiveTopK>,
    /// Optional standalone `nemochonk_mtp` GGUF (`--drafter`) for `--spec mtp`.
    pub mtp_file: Option<PathBuf>,
    /// Optional JSON array of token IDs (e.g. 32K reduced draft vocabulary) for faster MTP head.
    pub draft_vocab: Option<PathBuf>,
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
        let s = &self.net.stats;
        let uses = s.device_experts + s.host_experts;
        if uses > 0 {
            eprintln!(
                "nemochonk: {:.1}% of the expert uses on the device, {} experts swapped",
                100.0 * s.device_experts as f64 / uses as f64,
                s.swaps
            );
        }
        #[cfg(feature = "sycl")]
        rustico_sycl::print_profile();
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
    let (cache_k, cache_v) = {
        let pick = |ty: rustico_gguf::GgmlType| {
            if dev.kv_type_supported(ty) {
                ty
            } else {
                rustico_gguf::GgmlType::F32
            }
        };
        let (k, v) = (pick(o.cache_k), pick(o.cache_v));
        if (k, v) != (o.cache_k, o.cache_v) {
            eprintln!(
                "nemochonk: KV cache {:?}/{:?} not supported on this backend, using {:?}/{:?}",
                o.cache_k, o.cache_v, k, v
            );
        }
        (k, v)
    };
    let reserve = RESERVE
        + if o.mtp_file.is_some() {
            512u64 << 20
        } else {
            0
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
            reserve,
            cache_k,
            cache_v,
        },
    )?;
    let counts: Vec<usize> = plan.resident.iter().map(|&n| n as usize).collect();
    let total = plan.device_experts + plan.host_experts;
    eprintln!(
        "nemochonk: {:.1} of {:.1} GiB of experts on the device, the rest read from RAM; \
         {} positions, {} sequence(s), KV {:?}/{:?}",
        plan.device_experts as f64 / (1u64 << 30) as f64,
        total as f64 / (1u64 << 30) as f64,
        o.ctx,
        o.n_seq,
        cache_k,
        cache_v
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
    let cores = rustico_cpu::threads::physical_cores();
    let pin = (o.threads <= cores.len()).then_some(cores.as_slice());
    let max_chunk = if vram >= (8u64 << 30) {
        MAX_CHUNK
    } else {
        SMALL_GPU_CHUNK
    };
    let mut net = NemoChonk::new_with_kv(
        dev,
        cfg,
        model,
        &kept,
        o.ctx,
        o.chunk.clamp(1, max_chunk),
        cache_k,
        cache_v,
        rustico_cpu::threads::ThreadPool::new(o.threads, pin),
    )?;
    if let Some(seen) = seen {
        net.usage = seen;
    }
    // speculation promises the text of a run without it, to the bit: which experts are where, and
    // so the rounding, must not depend on how the tokens were grouped
    let adapt = o.adapt && plan.host_experts > 0 && o.max_draft == 0;
    let fit = warm_host_experts(model, &net.usage, &kept, n_expert, o.ram_budget, adapt);
    net.read_ahead = !fit;
    if adapt {
        net.adapt();
    }
    if o.max_draft > 0 {
        net.enable_verify(o.max_draft + 1)?;
    }
    if let Some(ak) = &o.adaptive_topk {
        eprintln!(
            "nemochonk: adaptive top-k enabled (min={}, cum_mass={:.2}, exclude={:?})",
            ak.min_k, ak.cum_mass, ak.exclude_layers
        );
        net.set_adaptive_topk(ak.clone());
    }
    if let Some(mtp_path) = &o.mtp_file {
        let mtp_m = GgufModel::open(mtp_path)
            .with_context(|| format!("opening MTP drafter {}", mtp_path.display()))?;
        let vocab: Option<Vec<u32>> = match &o.draft_vocab {
            Some(vp) => {
                let raw = std::fs::read_to_string(vp)
                    .with_context(|| format!("reading draft vocab {}", vp.display()))?;
                let ids: Vec<u32> = serde_json::from_str(&raw)
                    .with_context(|| format!("parsing draft vocab JSON {}", vp.display()))?;
                Some(ids)
            }
            None => None,
        };
        let mtp_on_device = plan.host_experts == 0 && vram >= (52u64 << 30);
        net.load_mtp(mtp_m, vocab.as_deref(), mtp_on_device)?;
        let where_exps = if mtp_on_device { "100% GPU" } else { "RAM" };
        if let Some(ids) = &vocab {
            eprintln!(
                "nemochonk: MTP layer 40 loaded ({}, experts in {where_exps}) with reduced draft head ({} tokens)",
                mtp_path.display(),
                ids.len()
            );
        } else {
            eprintln!(
                "nemochonk: MTP layer 40 loaded ({}, experts in {where_exps})",
                mtp_path.display()
            );
        }
    }
    Ok(Runner {
        net,
        speculate: o.max_draft > 0,
        usage_path: o.usage.clone(),
        unsaved: 0,
    })
}

impl<D: NemoDevice> Runner<'_, D> {
    pub fn layer_dims(&self) -> (usize, usize) {
        (self.net.cfg.layers.len(), self.net.cfg.n_embd as usize)
    }

    pub fn set_control_vector(&mut self, cv: &rustico_model::ControlVector) -> Result<()> {
        self.net.set_control_vector(cv)?;
        Ok(())
    }

    pub fn capture_last_hiddens(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let mut st = self.net.new_state()?;
        self.net.begin_capture();
        self.net.forward(&mut st, tokens, false, None, None)?;
        Ok(self.net.take_capture())
    }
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

    fn forward_batch(
        &mut self,
        items: &mut [(&mut Self::State, &[u32])],
        logits: &mut [f32],
    ) -> Result<(), D::Error> {
        let n_tokens: usize = items.iter().map(|(_, t)| t.len()).sum();
        self.net.forward_batch(items, logits)?;
        self.unsaved += n_tokens;
        if self.unsaved >= SAVE_EVERY {
            self.save_usage();
        }
        Ok(())
    }

    fn forward_argmax(
        &mut self,
        st: &mut Self::State,
        tokens: &[u32],
    ) -> Result<Option<u32>, D::Error> {
        let chunk = self.net.chunk();
        let calls = tokens.len().div_ceil(chunk);
        let mut last = None;
        for (i, part) in tokens.chunks(chunk).enumerate() {
            if i + 1 == calls {
                last = self.net.forward_argmax(st, part)?;
            } else {
                self.net.forward(st, part, false, None, None)?;
            }
        }
        self.unsaved += tokens.len();
        if self.unsaved >= SAVE_EVERY {
            self.save_usage();
        }
        Ok(last)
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

    fn verify_argmax(
        &mut self,
        st: &mut Self::State,
        tokens: &[u32],
        ids: &mut [u32],
    ) -> Result<bool, D::Error> {
        let ok = self.net.verify_argmax(st, tokens, ids)?;
        if ok {
            self.unsaved += tokens.len();
        }
        Ok(ok)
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

    fn mtp_supported(&self) -> bool {
        self.net.mtp_supported()
    }

    fn mtp_draft(
        &mut self,
        st: &mut Self::State,
        last: u32,
        k: usize,
        _min_p: f32,
        out: &mut Vec<u32>,
    ) -> Result<(), D::Error> {
        self.net.mtp_draft(st, last, k, out)
    }

    fn prefix_cache_supported(&self) -> bool {
        true
    }

    fn media_supported(&self) -> bool {
        true
    }

    fn attach_media(
        &mut self,
        st: &mut Self::State,
        media: &[rustico_engine::scheduler::Media],
    ) -> Result<(), D::Error> {
        st.attach_media(
            media
                .iter()
                .map(|m| (m.start, m.n(), m.embeds.clone()))
                .collect(),
        );
        Ok(())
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

/// Most tokens to draft (0: no speculation); supports `ngram` and `mtp`.
pub fn max_draft(spec: &[String], draft_max: usize) -> Result<usize> {
    if let Some(m) = spec.iter().find(|m| !matches!(m.as_str(), "ngram" | "mtp")) {
        bail!("nemochonk does not support --spec {m} (only ngram, mtp)");
    }
    if spec.is_empty() {
        return Ok(0);
    }
    if draft_max == 0 {
        bail!("--draft-max must be at least 1");
    }
    Ok(draft_max.min(MAX_DRAFT))
}

/// `--expert-cache 0` keeps the experts chosen at load; the size of the cache is the plan's.
pub fn adapts(expert_cache: Option<&str>) -> Result<bool> {
    match expert_cache.map(rustico_moe::parse_size).transpose()? {
        None => Ok(true),
        Some(0) => Ok(false),
        Some(_) => bail!("nemochonk takes only `--expert-cache 0`; use --vram-budget for the size"),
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
    fn only_ngram_drafts_of_a_bounded_length() {
        let spec = |s: &[&str]| s.iter().map(|m| m.to_string()).collect::<Vec<_>>();
        assert_eq!(max_draft(&spec(&[]), 8).unwrap(), 0);
        assert_eq!(max_draft(&spec(&["ngram"]), 8).unwrap(), 8);
        assert_eq!(max_draft(&spec(&["ngram"]), 40).unwrap(), MAX_DRAFT);
        assert!(max_draft(&spec(&["ngram"]), 0).is_err());
        assert_eq!(max_draft(&spec(&["ngram", "mtp"]), 8).unwrap(), 8);
        assert!(max_draft(&spec(&["dflash2"]), 8).is_err());
    }

    #[test]
    fn ram_goes_to_the_host_experts_used_most() {
        let usage: Usage = vec![Vec::new(), vec![5, 9, 0, 7], vec![6, 0, 8, 1]];
        // Layer 0 has no experts; expert 1 of layer 1 is on the device.
        let resident = [vec![], vec![1], vec![]];
        let pick = |room| host_experts_for_ram(&usage, &resident, &[0, 10, 10], 4, room);
        assert_eq!(pick(0), []);
        assert_eq!(pick(29), [(1, 3), (2, 2)]);
        assert_eq!(pick(40), [(1, 0), (1, 3), (2, 0), (2, 2)]);
        assert_eq!(pick(1000).len(), 7);
        let none = host_experts_for_ram(&Vec::new(), &resident, &[0, 10, 10], 4, 30);
        assert_eq!(none.len(), 3);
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
