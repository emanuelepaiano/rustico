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

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use rustico_cpu::kernels::experts::{ExpertLayer, ExpertTensor, HostBytes, HostOptions};
use rustico_gguf::GgmlType;
use rustico_moe::{CachePolicy, CacheStats};

use crate::device::{Device, Event, PinnedBuf, Stream};
use crate::pool::{DeviceBuf, MemPool};
use crate::quant::QMatrix;
use crate::{CudaError, Result};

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
            half_life: std::env::var("RUSTICO_CACHE_HALF_LIFE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(64.0),
            admit_margin: std::env::var("RUSTICO_ADMIT_MARGIN")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1.0),
            max_uploads_per_layer: std::env::var("RUSTICO_MAX_UPLOADS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1),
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
    /// Fence tied to `ExpertCache`'s background upload worker: dropping `HostExperts` drains any
    /// in-flight host→pinned copies before the underlying mmap/RAM can be unmapped.
    pub(crate) upload_fence: Option<Arc<UploadFence>>,
}

impl Drop for HostExperts<'_> {
    fn drop(&mut self) {
        if let Some(f) = &self.upload_fence {
            f.drain();
        }
    }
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

/// An expert in a VRAM slot: single contiguous `[gate | up | down]` buffer (256-byte aligned)
/// reused in-place across replacements without pool alloc/free churn (K1.5).
pub(crate) struct Slot {
    pub buf: Arc<DeviceBuf>,
    pub mats: [QMatrix; 3],
    /// Recorded on the upload stream after the copy; the slot is used once `submitted && ready`.
    pub ready: Arc<Event>,
    pub submitted: Arc<AtomicBool>,
    pub done: bool,
}

impl Slot {
    /// Non-mutating idle check for `CachePolicy::admit_where`.
    pub fn is_idle_ref(&self) -> bool {
        if self.done {
            return true;
        }
        self.submitted.load(Ordering::Acquire) && self.ready.is_complete().unwrap_or(false)
    }

    /// Idle check that caches completion in `self.done`.
    pub fn is_idle(&mut self) -> Result<bool> {
        if self.done {
            return Ok(true);
        }
        if !self.submitted.load(Ordering::Acquire) {
            return Ok(false);
        }
        if self.ready.is_complete()? {
            self.done = true;
            return Ok(true);
        }
        Ok(false)
    }
}

/// A pinned staging buffer and the reusable events of its last upload.
struct Staging {
    buf: PinnedBuf<u8>,
    sync_ev: Arc<Event>,
    ev: Arc<Event>,
    submitted: Arc<AtomicBool>,
    in_flight: bool,
}

impl Staging {
    fn is_free(&mut self) -> Result<bool> {
        if !self.in_flight {
            return Ok(true);
        }
        if !self.submitted.load(Ordering::Acquire) {
            return Ok(false);
        }
        if self.ev.is_complete()? {
            self.in_flight = false;
            return Ok(true);
        }
        Ok(false)
    }
}

/// One background decode-admission task (`K3.4`): copies 3 expert matrices from host mmap/RAM
/// into a pinned staging buffer and submits the async H2D on `upload_stream`.
struct UploadTask {
    src: [*const u8; 3],
    sizes: [usize; 3],
    padded: [usize; 3],
    per: usize,
    dst_host: *mut u8,
    dst_dptr: u64,
    sync_ev: Arc<Event>,
    ready_ev: Arc<Event>,
    staging_ev: Arc<Event>,
    slot_submitted: Arc<AtomicBool>,
    staging_submitted: Arc<AtomicBool>,
}

// SAFETY: `src` pointers stay valid until `UploadFence::drain()` completes in `HostExperts::drop`;
// `dst_host` is exclusively owned by a pinned `Staging` slot marked `in_flight` until `staging_ev`
// completes (and drained in `ExpertCache::drop`); `dst_dptr` stays alive in `Slot::buf` until
// drained before eviction or drop.
unsafe impl Send for UploadTask {}

/// Shared queue + completion fence for `UploadWorker`.
pub(crate) struct UploadFence {
    state: Mutex<(VecDeque<UploadTask>, bool)>,
    cv: Condvar,
    in_flight: AtomicUsize,
    drain_mu: Mutex<()>,
    drain_cv: Condvar,
}

impl UploadFence {
    fn new() -> Self {
        Self {
            state: Mutex::new((VecDeque::new(), false)),
            cv: Condvar::new(),
            in_flight: AtomicUsize::new(0),
            drain_mu: Mutex::new(()),
            drain_cv: Condvar::new(),
        }
    }

    /// Blocks until every queued background host→pinned copy and H2D submission has finished.
    pub fn drain(&self) {
        if self.in_flight.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut g = self.drain_mu.lock().unwrap_or_else(|e| e.into_inner());
        while self.in_flight.load(Ordering::Acquire) != 0 {
            g = self.drain_cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn push(&self, task: UploadTask) {
        self.in_flight.fetch_add(1, Ordering::Relaxed);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.0.push_back(task);
        self.cv.notify_one();
    }
}

/// Background thread performing RAM→pinned copies and async H2D submissions for decode cache
/// admissions so the decode hot thread never stalls on `memcpy` (`K3.4`).
struct UploadWorker {
    fence: Arc<UploadFence>,
    handle: Option<JoinHandle<()>>,
}

impl UploadWorker {
    fn new(device: &Device, upload_stream: Stream) -> Self {
        let fence = Arc::new(UploadFence::new());
        let f = fence.clone();
        let dev = device.clone();
        let aux = rustico_cpu::threads::aux_cpu(&rustico_cpu::threads::physical_cores());
        let handle = std::thread::Builder::new()
            .name("rustico-upload".into())
            .spawn(move || {
                if let Some(c) = aux {
                    rustico_cpu::threads::pin_to_cpu(c);
                }
                let _ = dev.ctx().bind_to_thread();
                loop {
                    let task = {
                        let mut st = f.state.lock().unwrap_or_else(|e| e.into_inner());
                        while st.0.is_empty() && !st.1 {
                            st = f.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                        }
                        if let Some(t) = st.0.pop_front() {
                            t
                        } else {
                            return;
                        }
                    };
                    // 1. Copy 3 matrices from mmap/RAM into the pinned staging buffer.
                    // SAFETY: `src` and `dst_host` are valid and disjoint while `in_flight > 0`.
                    unsafe {
                        let mut off = 0usize;
                        for z in 0..3 {
                            std::ptr::copy_nonoverlapping(
                                task.src[z],
                                task.dst_host.add(off),
                                task.sizes[z],
                            );
                            off += task.padded[z];
                        }
                    }
                    // 2. Submit async H2D on `upload_stream`, ordered after `sync_ev`.
                    let _ = upload_stream.wait(&task.sync_ev);
                    // SAFETY: `dst_host` is page-locked (`per` bytes) and kept untouched until
                    // `staging_ev` completes; `dst_dptr` holds `per` bytes and prior `main` reads
                    // precede `sync_ev`.
                    unsafe {
                        let host_slice = std::slice::from_raw_parts(task.dst_host, task.per);
                        let _ = cudarc::driver::result::memcpy_htod_async(
                            task.dst_dptr,
                            host_slice,
                            upload_stream.inner.cu_stream(),
                        );
                    }
                    let _ = upload_stream.record(&task.ready_ev);
                    let _ = upload_stream.record(&task.staging_ev);
                    task.slot_submitted.store(true, Ordering::Release);
                    task.staging_submitted.store(true, Ordering::Release);
                    if f.in_flight.fetch_sub(1, Ordering::AcqRel) == 1 {
                        let _g = f.drain_mu.lock().unwrap_or_else(|e| e.into_inner());
                        f.drain_cv.notify_all();
                    }
                }
            })
            .expect("spawn rustico-upload thread");
        Self {
            fence,
            handle: Some(handle),
        }
    }
}

impl Drop for UploadWorker {
    fn drop(&mut self) {
        self.fence.drain();
        {
            let mut st = self.fence.state.lock().unwrap_or_else(|e| e.into_inner());
            st.1 = true;
            self.fence.cv.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Pinned staging slot for the prefill expert ring: paired with per-slot `upload_done` and
/// `compute_done` events so `upload_stream` never stalls on `main_all` (K2.1).
struct RingStaging {
    buf: PinnedBuf<u8>,
    upload_done: Event,
    compute_done: Event,
    in_flight_upload: bool,
    in_flight_compute: bool,
}

/// Persistent worker pool copying prefill expert groups from host mmap/RAM into pinned staging
/// buffers (replaces per-group `std::thread::scope` spawns, K2.1).
struct StagerPool {
    shared: Arc<StagerShared>,
    workers: Vec<JoinHandle<()>>,
}

#[derive(Clone, Copy)]
struct CopyJob {
    /// Raw pointers into the 3 expert tensors (`gate`, `up`, `down`), valid while `copy_group`
    /// waits for `done`.
    src: [*const u8; 3],
    sizes: [usize; 3],
    padded: [usize; 3],
    per: usize,
    es_ptr: *const usize,
    es_len: usize,
    dst_ptr: *mut u8,
    n_parts: usize,
}

// SAFETY: `CopyJob` only carries read-only tensor/id pointers and disjoint output ranges written
// by each worker during the synchronous `copy_group` call; `StagerPool` waits until every worker
// finishes before returning and releasing the borrows.
unsafe impl Send for CopyJob {}
unsafe impl Sync for CopyJob {}

struct StagerState {
    epoch: u64,
    stop: bool,
    job: Option<CopyJob>,
}

struct StagerShared {
    state: Mutex<StagerState>,
    cv: Condvar,
    done: AtomicUsize,
}

impl StagerPool {
    fn new(n_threads: usize) -> Self {
        let n_workers = n_threads.saturating_sub(1);
        let shared = Arc::new(StagerShared {
            state: Mutex::new(StagerState {
                epoch: 0,
                stop: false,
                job: None,
            }),
            cv: Condvar::new(),
            done: AtomicUsize::new(0),
        });
        let mut workers = Vec::with_capacity(n_workers);
        for tid in 1..=n_workers {
            let sh = shared.clone();
            workers.push(std::thread::spawn(move || {
                let mut seen = 0u64;
                loop {
                    let job = {
                        let mut st = sh.state.lock().unwrap_or_else(|e| e.into_inner());
                        while !st.stop && st.epoch == seen {
                            st = sh.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                        }
                        if st.stop {
                            return;
                        }
                        seen = st.epoch;
                        st.job.expect("job present when epoch advances")
                    };
                    Self::run_part(&job, tid);
                    sh.done.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self { shared, workers }
    }

    fn run_part(job: &CopyJob, tid: usize) {
        let chunk = job.es_len.div_ceil(job.n_parts).max(1);
        let start = tid * chunk;
        if start >= job.es_len {
            return;
        }
        let end = (start + chunk).min(job.es_len);
        // SAFETY: `es_ptr` covers `es_len` indices, `src[z]` covers every expert `e * sizes[z]`,
        // and `[start * per .. end * per]` is disjoint across `tid` inside `dst_ptr`.
        unsafe {
            let mut dst = job.dst_ptr.add(start * job.per);
            for idx in start..end {
                let e = *job.es_ptr.add(idx);
                for z in 0..3 {
                    let n = job.sizes[z];
                    std::ptr::copy_nonoverlapping(job.src[z].add(e * n), dst, n);
                    dst = dst.add(job.padded[z]);
                }
            }
        }
    }

    fn copy_group(
        &self,
        h: &HostExperts<'_>,
        es: &[usize],
        dst: &mut [u8],
        sizes: [usize; 3],
        padded: [usize; 3],
        per: usize,
    ) {
        if es.is_empty() {
            return;
        }
        let n_parts = self.workers.len() + 1;
        if es.len() <= 2 || n_parts == 1 {
            let mut off = 0;
            for &e in es {
                for ((t, &n), &p) in h.tensors().iter().zip(&sizes).zip(&padded) {
                    dst[off..off + n].copy_from_slice(t.expert(e));
                    off += p;
                }
            }
            return;
        }
        let tensors = h.tensors();
        let job = CopyJob {
            src: [
                tensors[0].bytes.bytes().as_ptr(),
                tensors[1].bytes.bytes().as_ptr(),
                tensors[2].bytes.bytes().as_ptr(),
            ],
            sizes,
            padded,
            per,
            es_ptr: es.as_ptr(),
            es_len: es.len(),
            dst_ptr: dst.as_mut_ptr(),
            n_parts,
        };
        let n_workers = self.workers.len();
        self.shared.done.store(0, Ordering::Relaxed);
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.job = Some(job);
            st.epoch += 1;
            self.shared.cv.notify_all();
        }
        Self::run_part(&job, 0);
        while self.shared.done.load(Ordering::Acquire) < n_workers {
            std::hint::spin_loop();
        }
    }
}

impl Drop for StagerPool {
    fn drop(&mut self) {
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.stop = true;
            self.shared.cv.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

pub(crate) struct ExpertCache {
    pub policy: CachePolicy,
    /// Background RAM→pinned copy + H2D worker for decode admissions (`K3.4`).
    /// Declared FIRST so it drops and drains before `staging`, `slots`, and `upload_stream`.
    uploader: UploadWorker,
    /// Per layer, per slot.
    pub slots: Vec<Vec<Option<Slot>>>,
    staging: Vec<Staging>,
    next: usize,
    /// Two staging buffers for the fallback/decode `stream_group` path.
    stream_staging: Vec<Staging>,
    /// Prefill expert ring staging slots (per-slot `upload_done` + `compute_done` events, K2.1).
    ring_staging: Vec<RingStaging>,
    /// Persistent host copy threads for prefill expert groups.
    stager: StagerPool,
    /// Reusable event ordering `upload_stream` behind `main`.
    sync_ev: Event,
    pub upload_stream: Stream,
}

/// Threads copying a prefill expert group into its staging buffer (1 host + 3 persistent workers).
const COPY_THREADS: usize = 4;

/// Number of VRAM/pinned slots in the prefill ring (overlaps DMA with MMQ compute).
pub(crate) const PREFILL_RING_SLOTS: usize = 3;

/// Staging buffers in flight at most (16 × ~1.15 MiB ≈ 18 MiB pinned RAM).
const STAGING: usize = 16;

fn expert_layout(h: &HostExperts<'_>) -> ([usize; 3], [usize; 3], usize) {
    let sizes = h.tensors().map(|t| t.view().expert_bytes());
    let padded = sizes.map(|n| n.next_multiple_of(256));
    let per: usize = padded.iter().sum();
    (sizes, padded, per)
}

fn slot_matrices(
    h: &HostExperts<'_>,
    buf: &Arc<DeviceBuf>,
    padded: [usize; 3],
) -> Result<[QMatrix; 3]> {
    let mut mats = Vec::with_capacity(3);
    let mut off = 0;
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
    Ok(mats.try_into().ok().expect("three matrices"))
}

impl ExpertCache {
    pub fn new(device: &Device, half_life: f32) -> Result<Self> {
        let upload_stream = device.new_stream()?;
        let uploader = UploadWorker::new(device, upload_stream.clone());
        Ok(Self {
            policy: CachePolicy::new(0, &[], &[], half_life),
            uploader,
            slots: Vec::new(),
            staging: Vec::new(),
            next: 0,
            stream_staging: Vec::new(),
            ring_staging: Vec::new(),
            stager: StagerPool::new(COPY_THREADS),
            sync_ev: device.new_event(false)?,
            upload_stream,
        })
    }

    pub fn upload_fence(&self) -> Arc<UploadFence> {
        self.uploader.fence.clone()
    }

    /// Waits for any background decode cache copies to finish submitting on `upload_stream`.
    pub fn drain_uploads(&self) {
        self.uploader.fence.drain();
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
            slot.done = slot.is_idle().unwrap_or(false);
        }
        slot.done.then_some(s)
    }

    /// True when at least one pinned staging slot can be reused without blocking the host.
    pub fn has_free_staging(&mut self) -> bool {
        if self.staging.len() < STAGING {
            return true;
        }
        for st in &mut self.staging {
            if st.is_free().unwrap_or(false) {
                return true;
            }
        }
        false
    }

    /// Non-blocking upload of `expert` of `h` into `slot` on the decode hot path (`K3.4`):
    /// offloads the RAM→pinned copy and `cuMemcpyHtoDAsync` to `UploadWorker` (~2 µs on host).
    #[allow(clippy::too_many_arguments)]
    pub fn try_start_upload(
        &mut self,
        device: &Device,
        pool: &MemPool,
        main: &Stream,
        h: &HostExperts<'_>,
        expert: usize,
        slot: u32,
    ) -> Result<bool> {
        if let Some(old) = self.slots[h.layer][slot as usize].as_mut()
            && !old.is_idle()?
        {
            return Ok(false);
        }
        let (sizes, padded, per) = expert_layout(h);
        let mut chosen = None;
        let len = self.staging.len();
        for k in 0..len {
            let idx = (self.next + k) % len;
            if self.staging[idx].is_free()? {
                chosen = Some(idx);
                break;
            }
        }
        let i = match chosen {
            Some(idx) => idx,
            None if self.staging.len() < STAGING => {
                self.staging.push(Staging {
                    buf: device.alloc_pinned::<u8>(per.max(1))?,
                    sync_ev: Arc::new(device.new_event(false)?),
                    ev: Arc::new(device.new_event(false)?),
                    submitted: Arc::new(AtomicBool::new(true)),
                    in_flight: false,
                });
                self.staging.len() - 1
            }
            None => return Ok(false),
        };
        self.next = (i + 1) % STAGING;
        let st = &mut self.staging[i];
        if st.buf.len() < per {
            st.buf = device.alloc_pinned::<u8>(per)?;
        }
        let dst_host = st.buf.as_mut_slice()?.as_mut_ptr();
        let need_alloc = self.slots[h.layer][slot as usize]
            .as_ref()
            .is_none_or(|old| old.buf.bytes() < per);
        if need_alloc {
            let b = pool.alloc(per.max(1), main)?;
            let buf = Arc::new(b);
            let mats = slot_matrices(h, &buf, padded)?;
            let ready = Arc::new(device.new_event(false)?);
            self.slots[h.layer][slot as usize] = Some(Slot {
                buf,
                mats,
                ready,
                submitted: Arc::new(AtomicBool::new(false)),
                done: false,
            });
        }
        let slot_entry = self.slots[h.layer][slot as usize]
            .as_mut()
            .expect("slot present");
        let dst_dptr = slot_entry.buf.dptr(&self.upload_stream);
        main.record(&st.sync_ev)?;
        slot_entry.done = false;
        slot_entry.submitted.store(false, Ordering::Release);
        st.in_flight = true;
        st.submitted.store(false, Ordering::Release);
        let tensors = h.tensors();
        let task = UploadTask {
            src: [
                tensors[0].expert(expert).as_ptr(),
                tensors[1].expert(expert).as_ptr(),
                tensors[2].expert(expert).as_ptr(),
            ],
            sizes,
            padded,
            per,
            dst_host,
            dst_dptr,
            sync_ev: st.sync_ev.clone(),
            ready_ev: slot_entry.ready.clone(),
            staging_ev: st.ev.clone(),
            slot_submitted: slot_entry.submitted.clone(),
            staging_submitted: st.submitted.clone(),
        };
        self.uploader.fence.push(task);
        Ok(true)
    }

    /// Blocking variant used for offline cache warm-up (`warm_up_experts`).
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
        self.drain_uploads();
        if let Some(old) = self.slots[h.layer][slot as usize].as_mut()
            && !old.done
        {
            old.ready.synchronize()?;
            old.done = true;
        }
        let (sizes, padded, per) = expert_layout(h);
        let mut chosen = None;
        let len = self.staging.len();
        for k in 0..len {
            let idx = (self.next + k) % len;
            if self.staging[idx].is_free()? {
                chosen = Some(idx);
                break;
            }
        }
        let i = match chosen {
            Some(idx) => idx,
            None if self.staging.len() < STAGING => {
                self.staging.push(Staging {
                    buf: device.alloc_pinned::<u8>(per.max(1))?,
                    sync_ev: Arc::new(device.new_event(false)?),
                    ev: Arc::new(device.new_event(false)?),
                    submitted: Arc::new(AtomicBool::new(true)),
                    in_flight: false,
                });
                self.staging.len() - 1
            }
            None => {
                let idx = self.next % self.staging.len();
                self.staging[idx].ev.synchronize()?;
                self.staging[idx].in_flight = false;
                idx
            }
        };
        self.next = (i + 1) % STAGING;
        let st = &mut self.staging[i];
        if st.buf.len() < per {
            st.buf = device.alloc_pinned::<u8>(per)?;
        }
        let host = st.buf.as_mut_slice()?;
        let mut off = 0;
        for ((t, &n), &p) in h.tensors().iter().zip(&sizes).zip(&padded) {
            host[off..off + n].copy_from_slice(t.expert(expert));
            off += p;
        }
        main.record(&self.sync_ev)?;
        let s = &self.upload_stream;
        s.wait(&self.sync_ev)?;
        let host = st.buf.as_slice()?;
        if let Some(old) = self.slots[h.layer][slot as usize].as_mut()
            && old.buf.bytes() >= per
        {
            // SAFETY: `old.buf` holds ≥ `per` bytes and is idle; `host` is page-locked.
            unsafe {
                cudarc::driver::result::memcpy_htod_async(
                    old.buf.dptr(s),
                    &host[..per],
                    s.inner.cu_stream(),
                )?;
            }
            s.record(&old.ready)?;
            old.submitted.store(true, Ordering::Release);
            old.done = false;
        } else {
            let mut b = pool.alloc(per.max(1), s)?;
            // SAFETY: `host` is page-locked and kept untouched until `st.ev` completes.
            unsafe { b.upload_async_raw(&host[..per], s)? };
            let buf = Arc::new(b);
            let mats = slot_matrices(h, &buf, padded)?;
            let ready = Arc::new(device.new_event(false)?);
            s.record(&ready)?;
            self.slots[h.layer][slot as usize] = Some(Slot {
                buf,
                mats,
                ready,
                submitted: Arc::new(AtomicBool::new(true)),
                done: false,
            });
        }
        s.record(&st.ev)?;
        st.submitted.store(true, Ordering::Release);
        st.in_flight = true;
        Ok(())
    }

    /// Admits an expert that is already in VRAM (from a prefill `stream_group` buffer) into
    /// `slot` via an async D2D copy on `main` (313 GB/s, zero PCIe traffic, immediately ready
    /// for subsequent work on `main`).
    #[allow(clippy::too_many_arguments)]
    pub fn admit_from_device(
        &mut self,
        device: &Device,
        pool: &MemPool,
        main: &Stream,
        h: &HostExperts<'_>,
        src_buf: &DeviceBuf,
        src_off: usize,
        slot: u32,
    ) -> Result<()> {
        self.drain_uploads();
        let (_, padded, per) = expert_layout(h);
        let src_ptr = src_buf.dptr(main) + src_off as u64;
        if let Some(old) = self.slots[h.layer][slot as usize].as_mut()
            && old.buf.bytes() >= per
        {
            if !old.done {
                main.wait(&old.ready)?;
                old.done = true;
            }
            old.submitted.store(true, Ordering::Release);
            // SAFETY: `src_ptr` addresses `per` bytes inside `src_buf` (alive on `main`),
            // `old.buf` holds ≥ `per` bytes, and any prior `main` reads of `old.buf` precede
            // this copy in stream order.
            let r = unsafe {
                cudarc::driver::sys::cuMemcpyDtoDAsync_v2(
                    old.buf.dptr(main),
                    src_ptr,
                    per,
                    main.inner.cu_stream(),
                )
            };
            if r != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                return Err(CudaError::Kernel(format!("expert D2D copy: {r:?}")));
            }
        } else {
            let b = pool.alloc(per.max(1), main)?;
            // SAFETY: `b` holds ≥ `per` bytes, `src_ptr` addresses `per` bytes inside `src_buf`.
            let r = unsafe {
                cudarc::driver::sys::cuMemcpyDtoDAsync_v2(
                    b.dptr(main),
                    src_ptr,
                    per,
                    main.inner.cu_stream(),
                )
            };
            if r != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                return Err(CudaError::Kernel(format!("expert D2D copy: {r:?}")));
            }
            let buf = Arc::new(b);
            let mats = slot_matrices(h, &buf, padded)?;
            let ready = Arc::new(device.new_event(false)?);
            self.slots[h.layer][slot as usize] = Some(Slot {
                buf,
                mats,
                ready,
                submitted: Arc::new(AtomicBool::new(true)),
                done: true,
            });
        }
        Ok(())
    }

    /// Uploads experts `es` of `h` for one prefill group through staging buffer `which` (0 or 1)
    /// on the upload stream, after the work queued so far on `main` (which may still read buffers
    /// the pool hands out again here); `main` waits for the copies. Returns `(buf, mats, per)`
    /// where expert `idx` sits at byte offset `idx * per` in `buf`.
    pub fn stream_group(
        &mut self,
        device: &Device,
        pool: &MemPool,
        main: &Stream,
        h: &HostExperts<'_>,
        es: &[usize],
        which: usize,
    ) -> Result<(Arc<DeviceBuf>, Vec<[QMatrix; 3]>, usize)> {
        self.drain_uploads();
        let (sizes, padded, per) = expert_layout(h);
        let total = per * es.len();
        while self.stream_staging.len() <= which {
            self.stream_staging.push(Staging {
                buf: device.alloc_pinned::<u8>(total.max(1))?,
                sync_ev: Arc::new(device.new_event(false)?),
                ev: Arc::new(device.new_event(false)?),
                submitted: Arc::new(AtomicBool::new(true)),
                in_flight: false,
            });
        }
        let st = &mut self.stream_staging[which];
        if st.in_flight {
            st.ev.synchronize()?;
            st.in_flight = false;
        }
        if st.buf.len() < total {
            st.buf = device.alloc_pinned::<u8>(total)?;
        }
        let host = st.buf.as_mut_slice()?;
        // RAM → pinned copy on the persistent stager pool (no per-group OS thread spawns).
        self.stager
            .copy_group(h, es, &mut host[..total], sizes, padded, per);
        main.record(&self.sync_ev)?;
        let s = &self.upload_stream;
        s.wait(&self.sync_ev)?;
        let host = st.buf.as_slice()?;
        // One copy for the whole group (per-matrix copies of ~0.4 MB reach ~2/3 of the PCIe
        // bandwidth).
        let mut buf = pool.alloc(total.max(1), s)?;
        // SAFETY: the staging buffer is page-locked and is not written again before `st.ev`
        // completes (checked when the buffer is reused).
        unsafe { buf.upload_async_raw(&host[..total], s)? };
        let buf = Arc::new(buf);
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
        s.record(&st.ev)?;
        main.wait(&st.ev)?;
        st.in_flight = true;
        Ok((buf, out, per))
    }

    /// Prepares `n_slots` VRAM buffers for a layer's prefill ring (`K2.1`): allocates them once
    /// from `pool` and orders `upload_stream` after any prior `main` work that may have freed
    /// those pool blocks ONCE for the entire layer (subsequent groups sync per-slot only).
    /// Returns `(vram_slots, padded_matrix_bytes, per_expert_bytes)`.
    pub fn begin_prefill_ring(
        &mut self,
        device: &Device,
        pool: &MemPool,
        main: &Stream,
        h: &HostExperts<'_>,
        max_group: usize,
        n_slots: usize,
    ) -> Result<(Vec<Arc<DeviceBuf>>, [usize; 3], usize)> {
        self.drain_uploads();
        let (_, padded, per) = expert_layout(h);
        let slot_bytes = (per * max_group).max(1);
        while self.ring_staging.len() < n_slots {
            self.ring_staging.push(RingStaging {
                buf: device.alloc_pinned::<u8>(slot_bytes)?,
                upload_done: device.new_event(false)?,
                compute_done: device.new_event(false)?,
                in_flight_upload: false,
                in_flight_compute: false,
            });
        }
        for slot in self.ring_staging.iter_mut().take(n_slots) {
            slot.in_flight_compute = false;
        }
        let mut vram = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            vram.push(Arc::new(pool.alloc(slot_bytes, main)?));
        }
        Ok((vram, padded, per))
    }

    /// Orders `upload_stream` after everything queued so far on `main` (prior frees of ring VRAM
    /// blocks, the single pre-packed metadata H2D, and `quantize_q8_1`), right before cached
    /// expert compute and ring uploads begin.
    pub fn sync_ring_start(&self, main: &Stream) -> Result<()> {
        main.record(&self.sync_ev)?;
        self.upload_stream.wait(&self.sync_ev)
    }

    /// Stages experts `es` into `ring_staging[slot_idx]` and queues an async H2D copy into
    /// `vram_slot` on `upload_stream`, waiting only on that specific slot's prior `compute_done`
    /// event (full DMA/compute overlap across slots, K2.1).
    pub fn enqueue_ring_group(
        &mut self,
        device: &Device,
        h: &HostExperts<'_>,
        es: &[usize],
        vram_slot: &Arc<DeviceBuf>,
        slot_idx: usize,
    ) -> Result<()> {
        let (sizes, padded, per) = expert_layout(h);
        let total = per * es.len();
        let st = &mut self.ring_staging[slot_idx];
        if st.in_flight_upload {
            st.upload_done.synchronize()?;
            st.in_flight_upload = false;
        }
        if st.buf.len() < total {
            st.buf = device.alloc_pinned::<u8>(total)?;
        }
        let host = st.buf.as_mut_slice()?;
        self.stager
            .copy_group(h, es, &mut host[..total], sizes, padded, per);
        let s = &self.upload_stream;
        if st.in_flight_compute {
            s.wait(&st.compute_done)?;
            st.in_flight_compute = false;
        }
        let host = st.buf.as_slice()?;
        // SAFETY: `vram_slot` holds ≥ `total` bytes and any prior kernel reading it precedes
        // `st.compute_done` (awaited on `upload_stream` above); `host` is page-locked and kept
        // untouched until `st.upload_done` completes.
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                vram_slot.dptr(s),
                &host[..total],
                s.inner.cu_stream(),
            )?;
        }
        s.record(&st.upload_done)?;
        st.in_flight_upload = true;
        Ok(())
    }

    /// Orders `main` after the H2D copy of `ring_staging[slot_idx]`.
    pub fn wait_ring_upload(&self, main: &Stream, slot_idx: usize) -> Result<()> {
        main.wait(&self.ring_staging[slot_idx].upload_done)
    }

    /// Marks the end of `main` kernels reading `ring_staging[slot_idx]`.
    pub fn mark_ring_compute_done(&mut self, main: &Stream, slot_idx: usize) -> Result<()> {
        let st = &mut self.ring_staging[slot_idx];
        main.record(&st.compute_done)?;
        st.in_flight_compute = true;
        Ok(())
    }

    pub fn stats(&self) -> CacheStats {
        self.policy.stats
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        self.policy.save(path)
    }
}
