//! Routed experts of the hybrid MoE (APP.md §5): the experts stay in host memory (the model's
//! mmap or a hugepage copy), a VRAM cache holds the hot ones, the rest run on the CPU.
//!
//! - Decode (fewer than `prefill_gpu_min_tokens` tokens): experts in the cache run on the GPU,
//!   the missed ones on the CPU (`rustico_cpu::kernels::experts`) at the same time; the CPU
//!   outputs are uploaded and summed with the others on the GPU.
//! - Prefill: every expert used by the batch that is not in the cache is uploaded for the layer
//!   and run on the GPU.
//! - Cache: per-layer slots (`rustico_moe::CachePolicy`, LFU with decay); a missed expert that
//!   now scores above the weakest resident is copied into a pinned staging buffer and uploaded
//!   on a dedicated stream, and used once the upload has completed.

use std::path::Path;

use rustico_cpu::kernels::experts::{ExpertLayer, ExpertTensor, HostBytes, HostOptions};
use rustico_gguf::GgmlType;
use rustico_moe::{CachePolicy, CacheStats};

use crate::Result;
use crate::device::{Device, Event, PinnedBuf, Stream};
use crate::pool::MemPool;
use crate::quant::QMatrix;

/// Where the routed experts live.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExpertPlacement {
    /// All in VRAM (models that fit, tests).
    Vram,
    /// In host memory, with `slots_per_layer` experts of each layer cached in VRAM.
    Hybrid { slots_per_layer: usize },
}

#[derive(Clone, Debug)]
pub struct CudaOptions {
    pub vram_budget: usize,
    pub experts: ExpertPlacement,
    /// CPU threads for the missed experts (pinned to physical cores).
    pub cpu_threads: usize,
    pub host: HostOptions,
    /// From this batch size on, the experts of a layer are uploaded and run on the GPU.
    pub prefill_gpu_min_tokens: usize,
    /// Prefill: `(CPU seconds per expert-token pair, upload seconds per byte)`. When set, the
    /// uncached experts of a layer that few tokens use are computed by the CPU while the rest
    /// are uploaded, split so both sides finish together (`docs/piano-cuda.md` C2). `None`: all
    /// uncached experts are uploaded.
    pub prefill_cpu_share: Option<(f64, f64)>,
    /// Decode: this fraction of the layer's missing experts (rounded, at least 0) is copied to the
    /// GPU and computed there instead of on the CPU, in parallel with the CPU ones
    /// (`docs/piano-cuda.md` C3). Deterministic: depends only on how many experts are missing.
    pub decode_pcie_share: f32,
    /// Half-life of the cache scores, in tokens.
    pub half_life: f32,
    /// Score margin a missed expert needs over the weakest resident to replace it.
    pub admit_margin: f32,
    /// Uploads started per layer and step at most.
    pub max_uploads_per_layer: usize,
    /// Small batches with the f32 matvec (the reference's arithmetic) instead of the
    /// integer-dot kernel on q8_1 activations (ggml's mmvq, the default).
    pub exact_matvec: bool,
    /// Prefill attention (≥ 16 tokens, head_dim 256) on f16 tensor cores over the union of a
    /// token tile's cells (`qsa_flash_*`); off: the f32 kernel per token. Default on unless
    /// `exact_matvec`.
    pub flash_attention: Option<bool>,
    /// K/V rows in VRAM paged: address space reserved for the context, pages (2 MiB) mapped as
    /// it grows, no copy (CUDA virtual memory; off or unsupported: grown by doubling and copy).
    pub paged_kv: bool,
    /// K and V cache types: F32, F16 or Q8_0 (GGUF block layout).
    pub cache_k: GgmlType,
    pub cache_v: GgmlType,
    /// Context length the KV caches are allocated for on first use (the planner's `ctx`), so
    /// they never grow by doubling (which needs both copies at once); 0: grow on demand.
    pub max_ctx: usize,
    /// Prefill: the uncached experts of a layer are uploaded this many at a time, two groups
    /// in flight (the VRAM they take is bounded, the copies overlap the products).
    pub prefill_group: usize,
    /// RAM for cached Engram table rows (the table itself stays on disk).
    pub engram_cache: usize,
    /// Experimental: at most this many experts of the next layer, predicted by its router on
    /// this layer's FFN input, start uploading before their layer runs (0: off).
    pub prefetch_experts: usize,
    /// K/V rows of the attention layers in mapped pinned RAM instead of VRAM: decode reads the
    /// kept cells over PCIe, prefill copies a layer's rows to VRAM first. Only the indexer's
    /// pooled keys stay in VRAM, so the context is bounded by RAM.
    pub kv_host: bool,
    /// With the K/V rows in RAM: VRAM slots per attention layer of the decode block cache (a
    /// block is `kpool` K and V rows; the kept cells of a decode step read their blocks there,
    /// copied from RAM only when missing). 0: off, the cells are read over PCIe.
    pub kv_cache_blocks: usize,
}

impl CudaOptions {
    pub fn new(vram_budget: usize) -> Self {
        Self {
            vram_budget,
            experts: ExpertPlacement::Vram,
            cpu_threads: 8,
            host: HostOptions::default(),
            prefill_gpu_min_tokens: 32,
            prefill_cpu_share: None,
            decode_pcie_share: 0.0,
            half_life: 256.0,
            admit_margin: 1.0,
            max_uploads_per_layer: 1,
            exact_matvec: false,
            flash_attention: None,
            paged_kv: true,
            cache_k: GgmlType::F32,
            cache_v: GgmlType::F32,
            max_ctx: 0,
            prefill_group: 16,
            engram_cache: 256 << 20,
            prefetch_experts: 0,
            kv_host: false,
            kv_cache_blocks: 0,
        }
    }
}

/// One expert tensor of a layer in host memory.
pub(crate) struct HostTensor<'m> {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub bytes: HostBytes<'m>,
}

impl HostTensor<'_> {
    pub fn view(&self) -> ExpertTensor<'_> {
        ExpertTensor {
            ty: self.ty,
            rows: self.rows,
            cols: self.cols,
            data: self.bytes.bytes(),
        }
    }
    fn expert(&self, e: usize) -> &[u8] {
        let b = self.view().expert_bytes();
        &self.bytes.bytes()[e * b..(e + 1) * b]
    }
}

/// The routed experts of one layer, in host memory.
pub struct HostExperts<'m> {
    pub(crate) layer: usize,
    pub(crate) gate: HostTensor<'m>,
    pub(crate) up: HostTensor<'m>,
    pub(crate) down: HostTensor<'m>,
}

impl HostExperts<'_> {
    pub(crate) fn view(&self) -> ExpertLayer<'_> {
        ExpertLayer {
            gate: self.gate.view(),
            up: self.up.view(),
            down: self.down.view(),
        }
    }

    pub(crate) fn tensors(&self) -> [&HostTensor<'_>; 3] {
        [&self.gate, &self.up, &self.down]
    }
}

/// An expert in a VRAM slot: gate, up, down.
pub(crate) struct Slot {
    pub mats: [QMatrix; 3],
    /// Recorded on the upload stream after the copies; the slot is used once it completed.
    pub ready: Event,
    pub done: bool,
}

/// A pinned staging buffer and the event of its last upload.
struct Staging {
    buf: PinnedBuf<u8>,
    last: Option<Event>,
}

pub(crate) struct ExpertCache {
    pub policy: CachePolicy,
    /// Per layer, per slot.
    pub slots: Vec<Vec<Option<Slot>>>,
    staging: Vec<Staging>,
    next: usize,
    /// Two staging buffers for the prefill expert groups.
    stream_staging: Vec<Staging>,
    pub upload_stream: Stream,
}

/// Threads copying a prefill expert group into its staging buffer.
const COPY_THREADS: usize = 4;

/// Staging buffers in flight at most.
const STAGING: usize = 4;

impl ExpertCache {
    pub fn new(device: &Device, half_life: f32) -> Result<Self> {
        Ok(Self {
            policy: CachePolicy::new(0, &[], &[], half_life),
            slots: Vec::new(),
            staging: Vec::new(),
            next: 0,
            stream_staging: Vec::new(),
            upload_stream: device.new_stream()?,
        })
    }

    /// Registers a layer of `n_expert` experts with `slots` VRAM slots.
    pub fn add_layer(&mut self, h: &HostExperts<'_>, n_expert: usize, slots: usize) {
        let bytes = h.view().expert_bytes() as u64;
        self.policy.set_layer(h.layer, n_expert, slots, bytes);
        while self.slots.len() <= h.layer {
            self.slots.push(Vec::new());
        }
        self.slots[h.layer] = (0..slots).map(|_| None).collect();
    }

    /// The matrices of `expert` if it is resident and uploaded.
    pub fn ready(&mut self, layer: usize, expert: u32) -> Option<u32> {
        let s = self.policy.lookup(layer, expert)?;
        let slot = self.slots[layer][s as usize].as_mut()?;
        if !slot.done {
            slot.done = slot.ready.is_complete().unwrap_or(false);
        }
        slot.done.then_some(s)
    }

    /// Uploads `expert` of `h` into `slot` asynchronously (through a pinned staging buffer).
    ///
    /// Ordering (the backend runs without cudarc's per-use events): the upload stream first waits
    /// for the work queued on `main`, which may still read the slot being replaced (its buffers
    /// go back to the pool) through raw pointers; a replaced slot whose upload is still in flight
    /// is waited for, so its buffers are idle when the pool hands them out again; `main` uses a
    /// slot only after its `ready` event has completed (see `ready`).
    #[allow(clippy::too_many_arguments)]
    pub fn start_upload(
        &mut self,
        device: &Device,
        pool: &MemPool,
        main: &Stream,
        h: &HostExperts<'_>,
        expert: usize,
        slot: u32,
    ) -> Result<()> {
        if let Some(old) = &self.slots[h.layer][slot as usize]
            && !old.done
        {
            old.ready.synchronize()?;
        }
        let ev = device.new_event(false)?;
        main.record(&ev)?;
        self.upload_stream.wait(&ev)?;
        let sizes = h.tensors().map(|t| t.view().expert_bytes());
        let total: usize = sizes.iter().sum();
        if self.staging.len() < STAGING {
            self.staging.push(Staging {
                buf: device.alloc_pinned::<u8>(total)?,
                last: None,
            });
            self.next = self.staging.len() - 1;
        }
        let i = self.next;
        self.next = (self.next + 1) % STAGING;
        let st = &mut self.staging[i];
        if let Some(e) = st.last.take() {
            e.synchronize()?;
        }
        if st.buf.len() < total {
            st.buf = device.alloc_pinned::<u8>(total)?;
        }
        let host = st.buf.as_mut_slice()?;
        let mut off = 0;
        for (t, &n) in h.tensors().iter().zip(&sizes) {
            host[off..off + n].copy_from_slice(t.expert(expert));
            off += n;
        }
        let s = &self.upload_stream;
        let mut mats = Vec::with_capacity(3);
        let mut off = 0;
        let host = st.buf.as_slice()?;
        for (t, &n) in h.tensors().iter().zip(&sizes) {
            let mut b = pool.alloc(n, s)?;
            // SAFETY: the staging buffer is page-locked and is not written again before the
            // event recorded below has completed (checked when the buffer is reused).
            unsafe { b.upload_async_raw(&host[off..off + n], s)? };
            mats.push(QMatrix::from_buffer(t.ty, t.cols, t.rows, b)?);
            off += n;
        }
        let ev = device.new_event(false)?;
        s.record(&ev)?;
        let done_ev = device.new_event(false)?;
        s.record(&done_ev)?;
        st.last = Some(ev);
        let mats: [QMatrix; 3] = mats.try_into().ok().expect("three matrices");
        self.slots[h.layer][slot as usize] = Some(Slot {
            mats,
            ready: done_ev,
            done: false,
        });
        Ok(())
    }

    /// Uploads experts `es` of `h` for one prefill group through staging buffer `which` (0 or 1)
    /// on the upload stream, after the work queued so far on `main` (which may still read buffers
    /// the pool hands out again here); `main` waits for the copies.
    pub fn stream_group(
        &mut self,
        device: &Device,
        pool: &MemPool,
        main: &Stream,
        h: &HostExperts<'_>,
        es: &[usize],
        which: usize,
    ) -> Result<Vec<[QMatrix; 3]>> {
        let sizes = h.tensors().map(|t| t.view().expert_bytes());
        // Each matrix at a 256-byte aligned offset, the same in the staging and the device copy.
        let padded = sizes.map(|n| n.next_multiple_of(256));
        let per: usize = padded.iter().sum();
        let total = per * es.len();
        while self.stream_staging.len() <= which {
            self.stream_staging.push(Staging {
                buf: device.alloc_pinned::<u8>(total.max(1))?,
                last: None,
            });
        }
        let st = &mut self.stream_staging[which];
        if let Some(e) = st.last.take() {
            e.synchronize()?;
        }
        if st.buf.len() < total {
            st.buf = device.alloc_pinned::<u8>(total)?;
        }
        let host = st.buf.as_mut_slice()?;
        // RAM → pinned copy on a few threads (one thread reaches ~half the RAM bandwidth).
        let tensors = h.tensors();
        std::thread::scope(|sc| {
            let chunk = es.len().div_ceil(COPY_THREADS).max(1);
            for (ids, dst) in es.chunks(chunk).zip(host[..total].chunks_mut(chunk * per)) {
                sc.spawn(move || {
                    let mut off = 0;
                    for &e in ids {
                        for ((t, &n), &p) in tensors.iter().zip(&sizes).zip(&padded) {
                            dst[off..off + n].copy_from_slice(t.expert(e));
                            off += p;
                        }
                    }
                });
            }
        });
        let ev = device.new_event(false)?;
        main.record(&ev)?;
        let s = &self.upload_stream;
        s.wait(&ev)?;
        let host = st.buf.as_slice()?;
        // One copy for the whole group (per-matrix copies of ~0.4 MB reach ~2/3 of the PCIe
        // bandwidth).
        let mut buf = pool.alloc(total.max(1), s)?;
        // SAFETY: the staging buffer is page-locked and is not written again before the event
        // recorded below has completed (checked when the buffer is reused).
        unsafe { buf.upload_async_raw(&host[..total], s)? };
        let buf = std::sync::Arc::new(buf);
        let mut out = Vec::with_capacity(es.len());
        let mut off = 0;
        for _ in es {
            let mut mats = Vec::with_capacity(3);
            for (t, &p) in h.tensors().iter().zip(&padded) {
                mats.push(QMatrix::from_shared(
                    t.ty,
                    t.cols,
                    t.rows,
                    buf.clone(),
                    off,
                )?);
                off += p;
            }
            out.push(mats.try_into().ok().expect("three matrices"));
        }
        let done = device.new_event(false)?;
        s.record(&done)?;
        main.wait(&done)?;
        st.last = Some(done);
        Ok(out)
    }

    pub fn stats(&self) -> CacheStats {
        self.policy.stats
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        self.policy.save(path)
    }
}
