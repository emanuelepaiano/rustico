//! SYCL backend of rustico for Intel GPUs (M13, ADR-005). For now: the build of the C++ library,
//! the FFI layer and the generic quantized matvec (15 types), checked against a scalar reference. The
//! `Backend` trait implementation follows the Vulkan one (`rustico-vulkan`).
//!
//! No SYCL type appears in this crate's API: the C++ side only exposes the flat interface of
//! `cpp/rsycl.h`. Without oneAPI the crate builds a host stub ([`is_stub`]) so that it compiles and
//! its tests run anywhere; the stub is *not* evidence that the SYCL code works.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::Arc;

mod backend;
mod kernels;
mod vision;
pub use backend::{SyclBackend, SyclBackendError, SyclMatrix};
pub use kernels::gemm_ok;
mod gdp;
pub mod inkling2;
mod mqa;
mod mxfp4;
pub mod nemochonk;
pub use gdp::{GdpBuffers, gdp_scratch_len};
pub use mxfp4::mxfp4_scratch_bytes;
pub use vision::{
    VIT_MAX_TOKENS, VitDType, VitInklingInput, VitInput, VitPixtralInput, VitSpec, VitSycl,
    VitWeights,
};

#[repr(C)]
struct RawCtx {
    _p: [u8; 0],
}

unsafe extern "C" {
    fn rsycl_is_stub() -> c_int;
    fn rsycl_device_count() -> c_int;
    fn rsycl_device_name(i: c_int) -> *const c_char;
    fn rsycl_device_mem(i: c_int, total: *mut u64, free: *mut u64) -> c_int;
    fn rsycl_device_backend(i: c_int) -> *const c_char;
    fn rsycl_ctx_new(device: c_int, flags: c_int) -> *mut RawCtx;
    fn rsycl_ctx_free(c: *mut RawCtx);
    fn rsycl_set_mmvq(c: *mut RawCtx, on: c_int);
    fn rsycl_q8_keep(c: *mut RawCtx, x: *const c_void, rows: c_int, cols: c_int);
    fn rsycl_q8_release(c: *mut RawCtx);
    fn rsycl_q8_stats(c: *mut RawCtx, quantized: *mut u64, reused: *mut u64);
    fn rsycl_graph_begin(c: *mut RawCtx, limit: c_int) -> c_int;
    fn rsycl_graph_end(c: *mut RawCtx) -> c_int;
    fn rsycl_graph_replay(c: *mut RawCtx, n: c_int, wait_each: c_int) -> c_int;
    fn rsycl_alloc(c: *mut RawCtx, bytes: usize) -> *mut c_void;
    fn rsycl_free(c: *mut RawCtx, p: *mut c_void);
    fn rsycl_upload(c: *mut RawCtx, dst: *mut c_void, src: *const c_void, n: usize) -> c_int;
    fn rsycl_download(c: *mut RawCtx, dst: *mut c_void, src: *const c_void, n: usize) -> c_int;
    fn rsycl_wait(c: *mut RawCtx) -> c_int;
    fn rsycl_upload_async(c: *mut RawCtx, dst: *mut c_void, src: *const c_void, n: usize) -> c_int;
    fn rsycl_stage_wraps(c: *mut RawCtx) -> u64;
    fn rsycl_prof_tag(c: *mut RawCtx, tag: i32) -> usize;
    fn rsycl_prof_collect(c: *mut RawCtx, out: *mut u64, max: usize) -> usize;
    fn rsycl_matvec(
        c: *mut RawCtx,
        ty: c_int,
        w: *const c_void,
        x: *const f32,
        y: *mut f32,
        rows: c_int,
        cols: c_int,
        tokens: c_int,
        tables: *const u32,
    ) -> c_int;
}

#[derive(Debug, thiserror::Error)]
pub enum SyclError {
    #[error("no SYCL device {0}")]
    NoDevice(usize),
    #[error("SYCL call `{0}` failed (code {1})")]
    Call(&'static str, i32),
    #[error("device allocation of {0} bytes failed")]
    Alloc(usize),
    #[error("{0}")]
    Shape(String),
}

type Result<T> = std::result::Result<T, SyclError>;

/// True when the host stub is linked (no oneAPI at build time): nothing runs on a GPU.
pub fn is_stub() -> bool {
    // SAFETY: no arguments, no state.
    unsafe { rsycl_is_stub() != 0 }
}

/// The GPU devices SYCL sees (one fake entry for the stub).
pub fn devices() -> Vec<String> {
    // SAFETY: the C++ side returns NUL-terminated names in static storage (or NULL).
    unsafe {
        let n = if is_stub() { 1 } else { rsycl_device_count() };
        (0..n)
            .filter_map(|i| {
                let p = rsycl_device_name(i);
                (!p.is_null()).then(|| CStr::from_ptr(p).to_string_lossy().into_owned())
            })
            .collect()
    }
}

/// The runtime backend of SYCL device `index`: "OpenCL", "Level Zero", "other" ("host" for the
/// stub). The same card is listed once per backend (the B60 twice with oneAPI's environment).
pub fn device_backend(index: usize) -> Option<String> {
    // SAFETY: plain call; the result is NULL or a static C string.
    let p = unsafe { rsycl_device_backend(index as c_int) };
    if p.is_null() {
        return None;
    }
    // SAFETY: non-NULL, NUL-terminated, static storage.
    Some(
        unsafe { std::ffi::CStr::from_ptr(p) }
            .to_string_lossy()
            .into_owned(),
    )
}

/// Total and free memory of SYCL device `index` in bytes; `free` is 0 when the driver does not
/// report it. `None` for an unknown device or the host stub.
pub fn device_memory(index: usize) -> Option<(u64, u64)> {
    let (mut total, mut free) = (0u64, 0u64);
    // SAFETY: both pointers are valid for one u64 write; the C++ side only writes through them.
    let rc = unsafe { rsycl_device_mem(index as c_int, &mut total, &mut free) };
    (rc == 0 && total > 0).then_some((total, free))
}

/// Owner of the C++ context (queue) plus live VRAM allocation counters `(in_use, peak, budget)`.
struct Ctx(
    *mut RawCtx,
    std::sync::atomic::AtomicU64,
    std::sync::atomic::AtomicU64,
    u64,
);

// SAFETY: the queue is in-order and the C++ side serializes through it; the handle is only used
// through calls into thread-safe SYCL APIs.
unsafe impl Send for Ctx {}
unsafe impl Sync for Ctx {}

impl Drop for Ctx {
    fn drop(&mut self) {
        // SAFETY: came from `rsycl_ctx_new`; buffers hold an `Arc` of this, so none outlives it.
        unsafe { rsycl_ctx_free(self.0) }
    }
}

/// A SYCL queue on one device. Cheap to clone.
#[derive(Clone)]
pub struct SyclDevice {
    ctx: Arc<Ctx>,
}

impl SyclDevice {
    pub fn new(index: usize) -> Result<Self> {
        // SAFETY: plain call; NULL is handled below.
        let flags = if prof::mode() == prof::Mode::Device {
            1 // RSYCL_PROFILE
        } else {
            0
        };
        let ctx = unsafe { rsycl_ctx_new(index as c_int, flags) };
        if ctx.is_null() {
            return Err(SyclError::NoDevice(index));
        }
        prof::CTX.store(ctx, std::sync::atomic::Ordering::Relaxed);
        let budget = device_memory(index).map_or(0, |(t, _)| t);
        Ok(Self {
            ctx: Arc::new(Ctx(
                ctx,
                std::sync::atomic::AtomicU64::new(0),
                std::sync::atomic::AtomicU64::new(0),
                budget,
            )),
        })
    }

    /// `(in_use_bytes, peak_bytes, total_device_bytes)` tracked across live [`DeviceBuf`]s.
    pub fn memory_stats(&self) -> (u64, u64, u64) {
        (
            self.ctx.1.load(std::sync::atomic::Ordering::Relaxed),
            self.ctx.2.load(std::sync::atomic::Ordering::Relaxed),
            self.ctx.3,
        )
    }

    pub fn alloc(&self, bytes: usize) -> Result<DeviceBuf> {
        // SAFETY: `ctx` is live; a NULL result is an error.
        let p = unsafe { rsycl_alloc(self.ctx.0, bytes) };
        if p.is_null() {
            return Err(SyclError::Alloc(bytes));
        }
        let cur = self
            .ctx
            .1
            .fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed)
            + bytes as u64;
        self.ctx
            .2
            .fetch_max(cur, std::sync::atomic::Ordering::Relaxed);
        Ok(DeviceBuf {
            ctx: self.ctx.clone(),
            ptr: p,
            bytes,
        })
    }

    /// Integer-dot matvec (activations quantized to q8_1, `dp4a`, as on CUDA and in llama.cpp) for
    /// the types that have one (every quantized type but IQ1_S). On by default (off with `RUSTICO_SYCL_NO_MMVQ`); off gives
    /// the exact float products, which the golden test compares with the CPU at 1e-3.
    pub fn set_integer_matvec(&self, on: bool) {
        // SAFETY: `ctx` is live; a plain flag store.
        unsafe { rsycl_set_mmvq(self.ctx.0, on as c_int) }
    }

    /// Shares one q8_1 copy of `x` (`rows` × `cols` floats) among the integer-dot matvecs that read
    /// it, until [`Self::release_q8`]. The caller must not write `x` (no command may) in between:
    /// the copy is made once, by the first matvec of `x`.
    pub fn keep_q8(&self, x: &DeviceBuf, rows: usize, cols: usize) {
        // SAFETY: `ctx` is live; the pointer is only compared and read by later matvecs while `x`
        // lives (the caller releases before dropping it).
        unsafe { rsycl_q8_keep(self.ctx.0, x.ptr, rows as c_int, cols as c_int) }
    }

    pub fn release_q8(&self) {
        // SAFETY: `ctx` is live.
        unsafe { rsycl_q8_release(self.ctx.0) }
    }

    /// (activation quantizations made, quantizations saved by [`Self::keep_q8`]) since the start.
    pub fn q8_stats(&self) -> (u64, u64) {
        let (mut a, mut b) = (0u64, 0u64);
        // SAFETY: `ctx` is live; two plain out-pointers.
        unsafe { rsycl_q8_stats(self.ctx.0, &mut a, &mut b) };
        (a, b)
    }

    /// Graph probe (measurements, `tests/graph_probe.rs`): the commands enqueued from here are
    /// recorded into a SYCL graph instead of running, up to `limit` of them (0: all until
    /// [`Self::graph_end`]; the rest runs eagerly). The recorded commands keep their arguments, so
    /// a replay repeats the same step. Level Zero only.
    pub fn graph_begin(&self, limit: usize) -> Result<()> {
        // SAFETY: `ctx` is live.
        chk("graph_begin", unsafe {
            rsycl_graph_begin(self.ctx.0, limit as c_int)
        })
    }

    /// Finalizes the recorded graph; its number of nodes.
    pub fn graph_end(&self) -> Result<usize> {
        // SAFETY: `ctx` is live.
        let n = unsafe { rsycl_graph_end(self.ctx.0) };
        usize::try_from(n).map_err(|_| SyclError::Call("graph_end", 1))
    }

    /// Runs the recorded graph `n` times (draining the queue after each when `wait_each`).
    pub fn graph_replay(&self, n: usize, wait_each: bool) -> Result<()> {
        // SAFETY: `ctx` is live; the graph was finalized by graph_end.
        chk("graph_replay", unsafe {
            rsycl_graph_replay(self.ctx.0, n as c_int, wait_each as c_int)
        })
    }

    pub fn wait(&self) -> Result<()> {
        // SAFETY: `ctx` is live.
        chk("wait", unsafe { rsycl_wait(self.ctx.0) })
    }

    /// `y[t * rows + r] = sum_c W[r][c] * x[t * cols + c]` for `tokens` rows of `x`; `w` is a
    /// matrix in the GGUF layout of `ty`. `tables` is the device copy of
    /// `rustico_quant::iq_buffer::iq_tables()`, required by the IQ types.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec(
        &self,
        ty: QuantType,
        w: &DeviceBuf,
        x: &DeviceBuf,
        y: &DeviceBuf,
        rows: usize,
        cols: usize,
        tokens: usize,
        tables: Option<&DeviceBuf>,
    ) -> Result<()> {
        let (bytes, vals) = ty.block();
        if cols % vals != 0 {
            return Err(SyclError::Shape(format!(
                "cols {cols} is not a multiple of {vals}"
            )));
        }
        if ty.needs_tables() && tables.is_none() {
            return Err(SyclError::Shape(format!("{ty:?} needs the IQ tables")));
        }
        if w.bytes < rows * cols / vals * bytes
            || x.bytes < 4 * tokens * cols
            || y.bytes < 4 * tokens * rows
        {
            return Err(SyclError::Shape("buffer too small".into()));
        }
        let tab = tables.map_or(std::ptr::null(), |t| t.ptr as *const u32);
        let name = prof::shaped(ty.kernel_names().0, rows, cols);
        prof::weights(name, rows * cols / vals * bytes);
        // SAFETY: sizes checked above; all buffers belong to this context.
        chk(name, unsafe {
            rsycl_matvec(
                self.ctx.0,
                ty as c_int,
                w.ptr,
                x.ptr as *const f32,
                y.ptr as *mut f32,
                rows as c_int,
                cols as c_int,
                tokens as c_int,
                tab,
            )
        })
    }
}

/// The GGUF types with a matvec; the numbering is `rd::Type` in `cpp/dequant.h`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum QuantType {
    F32,
    F16,
    Bf16,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    Iq4Xs,
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq3Xxs,
    Iq3S,
    Iq1S,
    Iq1M,
    Q4_0,
}

impl QuantType {
    /// (bytes, values) of one block; f32/f16/bf16 count two values per "block".
    pub fn block(self) -> (usize, usize) {
        match self {
            Self::F32 => (8, 2),
            Self::F16 | Self::Bf16 => (4, 2),
            Self::Q8_0 => (34, 32),
            Self::Q4K => (144, 256),
            Self::Q5K => (176, 256),
            Self::Q6K => (210, 256),
            Self::Iq4Xs => (136, 256),
            Self::Iq2Xxs => (66, 256),
            Self::Iq2Xs => (74, 256),
            Self::Iq2S => (82, 256),
            Self::Iq3Xxs => (98, 256),
            Self::Iq3S => (110, 256),
            Self::Iq1S => (50, 256),
            Self::Iq1M => (56, 256),
            Self::Q4_0 => (18, 32),
        }
    }

    /// Names of the matvec and expert-matvec kernels of this type (for the profile).
    pub(crate) fn kernel_names(self) -> (&'static str, &'static str, &'static str, &'static str) {
        match self {
            Self::F32 => ("matvec_f32", "ids_f32", "gemm_f32", "gemm_ids_f32"),
            Self::F16 => ("matvec_f16", "ids_f16", "gemm_f16", "gemm_ids_f16"),
            Self::Bf16 => ("matvec_bf16", "ids_bf16", "gemm_bf16", "gemm_ids_bf16"),
            Self::Q8_0 => ("matvec_q8_0", "ids_q8_0", "gemm_q8_0", "gemm_ids_q8_0"),
            Self::Q4K => ("matvec_q4_k", "ids_q4_k", "gemm_q4_k", "gemm_ids_q4_k"),
            Self::Q5K => ("matvec_q5_k", "ids_q5_k", "gemm_q5_k", "gemm_ids_q5_k"),
            Self::Q6K => ("matvec_q6_k", "ids_q6_k", "gemm_q6_k", "gemm_ids_q6_k"),
            Self::Iq4Xs => (
                "matvec_iq4_xs",
                "ids_iq4_xs",
                "gemm_iq4_xs",
                "gemm_ids_iq4_xs",
            ),
            Self::Iq2Xxs => (
                "matvec_iq2_xxs",
                "ids_iq2_xxs",
                "gemm_iq2_xxs",
                "gemm_ids_iq2_xxs",
            ),
            Self::Iq2Xs => (
                "matvec_iq2_xs",
                "ids_iq2_xs",
                "gemm_iq2_xs",
                "gemm_ids_iq2_xs",
            ),
            Self::Iq2S => ("matvec_iq2_s", "ids_iq2_s", "gemm_iq2_s", "gemm_ids_iq2_s"),
            Self::Iq3Xxs => (
                "matvec_iq3_xxs",
                "ids_iq3_xxs",
                "gemm_iq3_xxs",
                "gemm_ids_iq3_xxs",
            ),
            Self::Iq3S => ("matvec_iq3_s", "ids_iq3_s", "gemm_iq3_s", "gemm_ids_iq3_s"),
            Self::Iq1S => ("matvec_iq1_s", "ids_iq1_s", "gemm_iq1_s", "gemm_ids_iq1_s"),
            Self::Iq1M => ("matvec_iq1_m", "ids_iq1_m", "gemm_iq1_m", "gemm_ids_iq1_m"),
            Self::Q4_0 => ("matvec_q4_0", "ids_q4_0", "gemm_q4_0", "gemm_ids_q4_0"),
        }
    }

    /// Whether the kernel reads the IQ lookup tables (IQ4_XS has its own constant table).
    pub fn needs_tables(self) -> bool {
        matches!(
            self,
            Self::Iq2Xxs
                | Self::Iq2Xs
                | Self::Iq2S
                | Self::Iq3Xxs
                | Self::Iq3S
                | Self::Iq1S
                | Self::Iq1M
        )
    }
}

/// Device memory; freed on drop.
pub struct DeviceBuf {
    ctx: Arc<Ctx>,
    ptr: *mut c_void,
    bytes: usize,
}

impl DeviceBuf {
    pub fn len(&self) -> usize {
        self.bytes
    }
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }
    pub fn write(&self, data: &[u8]) -> Result<()> {
        if data.len() > self.bytes {
            return Err(SyclError::Shape("write past the end".into()));
        }
        // SAFETY: bounds checked; `ptr` is a live allocation of this context.
        chk("upload", unsafe {
            rsycl_upload(self.ctx.0, self.ptr, data.as_ptr().cast(), data.len())
        })
    }
    /// Like [`write`](Self::write) but returns without waiting for the copy: the bytes go through a
    /// pinned staging ring (so `data` may be dropped at once) and reach the device in queue order,
    /// before any kernel enqueued after this call.
    pub fn write_async(&self, data: &[u8]) -> Result<()> {
        self.write_at_async(0, data)
    }
    /// [`Self::write_async`] at byte offset `off`.
    pub fn write_at_async(&self, off: usize, data: &[u8]) -> Result<()> {
        if off + data.len() > self.bytes {
            return Err(SyclError::Shape("write past the end".into()));
        }
        // SAFETY: bounds checked; `ptr` is a live allocation of this context; the C++ side copies
        // `data` before returning, or waits for the copy.
        chk("upload_async", unsafe {
            rsycl_upload_async(
                self.ctx.0,
                self.ptr.cast::<u8>().add(off).cast(),
                data.as_ptr().cast(),
                data.len(),
            )
        })
    }
    /// Writes `data` at byte offset `off`.
    pub fn write_at(&self, off: usize, data: &[u8]) -> Result<()> {
        if off + data.len() > self.bytes {
            return Err(SyclError::Shape("write past the end".into()));
        }
        // SAFETY: bounds checked; `ptr` is a live allocation of this context.
        chk("upload", unsafe {
            rsycl_upload(
                self.ctx.0,
                self.ptr.cast::<u8>().add(off).cast(),
                data.as_ptr().cast(),
                data.len(),
            )
        })
    }
    /// Reads `out.len()` bytes from byte offset `off`.
    pub fn read_at(&self, off: usize, out: &mut [u8]) -> Result<()> {
        if off + out.len() > self.bytes {
            return Err(SyclError::Shape("read past the end".into()));
        }
        // SAFETY: as in `write_at`.
        chk("download", unsafe {
            rsycl_download(
                self.ctx.0,
                out.as_mut_ptr().cast(),
                self.ptr.cast::<u8>().add(off).cast(),
                out.len(),
            )
        })
    }
    pub fn read(&self, out: &mut [u8]) -> Result<()> {
        if out.len() > self.bytes {
            return Err(SyclError::Shape("read past the end".into()));
        }
        // SAFETY: as in `write`.
        chk("download", unsafe {
            rsycl_download(self.ctx.0, out.as_mut_ptr().cast(), self.ptr, out.len())
        })
    }
}

// SAFETY: a USM allocation is a plain pointer; use is serialized by the in-order queue.
unsafe impl Send for DeviceBuf {}
unsafe impl Sync for DeviceBuf {}

/// Device buffers freed so far: each free drains the queue (`rsycl_free` waits), so frees in the
/// decode loop are synchronizations (reported by the profile).
static FREES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        FREES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.ctx
            .1
            .fetch_sub(self.bytes as u64, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: allocated by `rsycl_alloc` on this context, freed once.
        unsafe { rsycl_free(self.ctx.0, self.ptr) }
    }
}

/// Kernel profile, chosen by `RUSTICO_SYCL_PROFILE`:
/// - `drain`: after every call the queue is drained and the time since the previous call is charged
///   to that call (host work in between included): serialized and slower than a normal run;
/// - any other value: the queue records device timestamps (`enable_profiling`) and every command is
///   charged to the Rust call that enqueued it, with nothing drained, so the run keeps its normal
///   overlap of host and device. Besides the device time per call it reports how long the device sat
///   idle between commands (the host did not feed it) and how many blocking transfers there were.
pub(crate) mod prof {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicPtr, Ordering};
    use std::sync::{LazyLock, Mutex};
    use std::time::Instant;

    use super::RawCtx;

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum Mode {
        Off,
        Drain,
        Device,
    }

    pub static CTX: AtomicPtr<RawCtx> = AtomicPtr::new(std::ptr::null_mut());
    static MODE: LazyLock<Mode> =
        LazyLock::new(|| match std::env::var("RUSTICO_SYCL_PROFILE").as_deref() {
            Err(_) => Mode::Off,
            Ok("drain") => Mode::Drain,
            Ok(_) => Mode::Device,
        });

    pub fn mode() -> Mode {
        *MODE
    }

    /// Kept events past which they are collected (one queue drain every few dozen tokens).
    const FLUSH_EVENTS: usize = 1 << 16;
    /// Idle gaps from this long are counted apart (host stalls rather than dispatch latency).
    const LONG_GAP_NS: u64 = 50_000;

    #[derive(Default)]
    struct Call {
        calls: u64,
        commands: u64,
        device_ns: u64,
        /// Weight bytes the kernel reads (`weights`), for the bandwidth column.
        bytes: u64,
        seconds: f64, // drain mode
    }

    #[derive(Default)]
    struct State {
        names: Vec<&'static str>,
        index: HashMap<&'static str, i32>,
        calls: Vec<Call>,
        last: Option<Instant>,
        // device mode
        prev_end: Option<u64>,
        first_start: Option<u64>,
        last_end: u64,
        busy_ns: u64,
        idle_ns: u64,
        long_gaps: u64,
        long_gap_ns: u64,
        collects: u64,
        events: u64,
        wall: Option<Instant>,
        wraps0: u64,
        frees0: u64,
        /// Tokens of the window (`set_tokens`), for the per-token roofline; 0 = unknown.
        per_token: u64,
    }

    impl State {
        fn idx(&mut self, what: &'static str) -> i32 {
            if let Some(&i) = self.index.get(what) {
                return i;
            }
            let i = self.names.len() as i32;
            self.names.push(what);
            self.index.insert(what, i);
            self.calls.push(Call::default());
            i
        }

        /// Reads back the kept events (drains the queue) and adds them up.
        fn collect(&mut self, c: *mut RawCtx, kept: usize) {
            if kept == 0 {
                return;
            }
            let mut buf = vec![0u64; 4 * kept];
            // SAFETY: `buf` holds `kept` records of 4 words; the context is live.
            let n = unsafe { super::rsycl_prof_collect(c, buf.as_mut_ptr(), kept) };
            for r in buf[..4 * n].chunks_exact(4) {
                let (tag, start, end) = (r[0] as i64, r[2], r[3]);
                let dur = end.saturating_sub(start);
                if let Some(pe) = self.prev_end {
                    let gap = start.saturating_sub(pe);
                    self.idle_ns += gap;
                    if gap >= LONG_GAP_NS {
                        self.long_gaps += 1;
                        self.long_gap_ns += gap;
                    }
                }
                self.first_start.get_or_insert(start);
                self.prev_end = Some(end.max(self.prev_end.unwrap_or(0)));
                self.last_end = self.last_end.max(end);
                self.busy_ns += dur;
                self.events += 1;
                if let Some(call) = usize::try_from(tag)
                    .ok()
                    .and_then(|t| self.calls.get_mut(t))
                {
                    call.commands += 1;
                    call.device_ns += dur;
                }
            }
            self.collects += 1;
            // the drain above left the device idle while the host waited: not a gap of the run
            self.prev_end = None;
        }
    }

    static STATE: LazyLock<Mutex<State>> = LazyLock::new(|| Mutex::new(State::default()));

    pub fn mark(what: &'static str) {
        let c = CTX.load(Ordering::Relaxed);
        if c.is_null() {
            return;
        }
        let mut g = STATE.lock().expect("profile");
        g.wall.get_or_insert_with(Instant::now);
        let i = g.idx(what);
        g.calls[i as usize].calls += 1;
        match mode() {
            Mode::Off => {}
            Mode::Drain => {
                if matches!(what, "upload" | "download" | "wait") {
                    // transfers drain the queue themselves: restart the clock after them
                    g.last = Some(Instant::now());
                    return;
                }
                // SAFETY: the context outlives the profile (it is only set by a live `SyclDevice`).
                unsafe { super::rsycl_wait(c) };
                let now = Instant::now();
                let dt = g.last.map_or(0.0, |l| now.duration_since(l).as_secs_f64());
                g.calls[i as usize].seconds += dt;
                g.last = Some(now);
            }
            Mode::Device => {
                // SAFETY: as above.
                let kept = unsafe { super::rsycl_prof_tag(c, i) };
                if kept >= FLUSH_EVENTS {
                    g.collect(c, kept);
                }
            }
        }
    }

    /// Charges `bytes` of weights read to the next call of `name` (device mode only), so the report
    /// can show the bandwidth each kernel reaches.
    pub fn weights(name: &'static str, bytes: usize) {
        if mode() != Mode::Device || CTX.load(Ordering::Relaxed).is_null() {
            return;
        }
        let mut g = STATE.lock().expect("profile");
        let i = g.idx(name);
        g.calls[i as usize].bytes += bytes as u64;
    }

    /// `name` with the matrix shape (`name RxC`) in the device profile, so that the calls of one
    /// kernel on matrices of different shapes are told apart; `name` itself otherwise.
    pub fn shaped(name: &'static str, rows: usize, cols: usize) -> &'static str {
        if mode() != Mode::Device {
            return name;
        }
        type Names = HashMap<(&'static str, usize, usize), &'static str>;
        static NAMES: LazyLock<Mutex<Names>> = LazyLock::new(|| Mutex::new(HashMap::new()));
        let mut m = NAMES.lock().expect("profile names");
        m.entry((name, rows, cols))
            .or_insert_with(|| Box::leak(format!("{name} {rows}x{cols}").into_boxed_str()))
    }

    /// `name` followed by ` tag` (e.g. a variant of a kernel), with the same rule as [`shaped`].
    pub fn tagged(name: &'static str, tag: &'static str) -> &'static str {
        if mode() != Mode::Device {
            return name;
        }
        type Names = HashMap<(&'static str, &'static str), &'static str>;
        static NAMES: LazyLock<Mutex<Names>> = LazyLock::new(|| Mutex::new(HashMap::new()));
        let mut m = NAMES.lock().expect("profile names");
        m.entry((name, tag))
            .or_insert_with(|| Box::leak(format!("{name} {tag}").into_boxed_str()))
    }

    /// The number of tokens of the current window, for the per-token roofline line.
    pub fn set_tokens(n: usize) {
        STATE.lock().expect("profile").per_token = n as u64;
    }

    /// Drops what was measured so far (e.g. the model load).
    pub fn reset() {
        let c = CTX.load(Ordering::Relaxed);
        let mut g = STATE.lock().expect("profile");
        if !c.is_null() && mode() == Mode::Device {
            // SAFETY: the context is live; tag -2 marks commands that belong to no call.
            let kept = unsafe { super::rsycl_prof_tag(c, -2) };
            g.collect(c, kept);
        }
        let wraps0 = if c.is_null() {
            0
        } else {
            // SAFETY: the context is live.
            unsafe { super::rsycl_stage_wraps(c) }
        };
        let (names, index) = (std::mem::take(&mut g.names), std::mem::take(&mut g.index));
        let n = names.len();
        *g = State {
            names,
            index,
            calls: (0..n).map(|_| Call::default()).collect(),
            wall: Some(Instant::now()),
            wraps0,
            frees0: super::FREES.load(Ordering::Relaxed),
            ..State::default()
        };
    }

    pub fn report(title: &str) {
        let c = CTX.load(Ordering::Relaxed);
        let mut g = STATE.lock().expect("profile");
        match mode() {
            Mode::Off => {}
            Mode::Drain => {
                let mut v: Vec<_> = g
                    .names
                    .iter()
                    .zip(&g.calls)
                    .filter(|x| x.1.calls > 0)
                    .collect();
                v.sort_by(|a, b| b.1.seconds.total_cmp(&a.1.seconds));
                let total: f64 = v.iter().map(|x| x.1.seconds).sum();
                eprintln!(
                    "sycl profile ({title}, drain): {total:.3} s in {} kernels",
                    v.len()
                );
                for (n, k) in v {
                    eprintln!(
                        "  {n:<14} {:>8} calls {:>8.3} s {:>8.1} us each",
                        k.calls,
                        k.seconds,
                        k.seconds / k.calls as f64 * 1e6
                    );
                }
            }
            Mode::Device => {
                if !c.is_null() {
                    // SAFETY: the context is live.
                    let kept = unsafe { super::rsycl_prof_tag(c, -2) };
                    g.collect(c, kept);
                }
                let wall = g.wall.map_or(0.0, |w| w.elapsed().as_secs_f64());
                let span = g
                    .last_end
                    .saturating_sub(g.first_start.unwrap_or(g.last_end));
                let ms = |ns: u64| ns as f64 / 1e6;
                eprintln!(
                    "sycl profile ({title}, device timestamps): wall {:.1} ms, device span {:.1} ms, \
                     busy {:.1} ms ({:.0}% of the span), idle between commands {:.1} ms \
                     ({} gaps >= {} us: {:.1} ms), {} commands, {} read-backs",
                    wall * 1e3,
                    ms(span),
                    ms(g.busy_ns),
                    100.0 * g.busy_ns as f64 / span.max(1) as f64,
                    ms(g.idle_ns),
                    g.long_gaps,
                    LONG_GAP_NS / 1000,
                    ms(g.long_gap_ns),
                    g.events,
                    g.collects,
                );
                let host = |n: &str| g.index.get(n).map_or(0, |&i| g.calls[i as usize].calls);
                let wraps = if c.is_null() {
                    0
                } else {
                    // SAFETY: the context is live.
                    unsafe { super::rsycl_stage_wraps(c) }.saturating_sub(g.wraps0)
                };
                eprintln!(
                    "  host: {} blocking uploads, {} async uploads ({wraps} ring wraps), {} downloads, {} waits, {} frees (each waits)",
                    host("upload"),
                    host("upload_async"),
                    host("download"),
                    host("wait"),
                    super::FREES
                        .load(Ordering::Relaxed)
                        .saturating_sub(g.frees0),
                );
                let mut v: Vec<_> = g
                    .names
                    .iter()
                    .zip(&g.calls)
                    .filter(|x| x.1.calls > 0)
                    .collect();
                v.sort_by_key(|x| std::cmp::Reverse(x.1.device_ns));
                // `RUSTICO_SYCL_PEAK_GBS`: the card's memory bandwidth, for the % of peak column
                let peak = std::env::var("RUSTICO_SYCL_PEAK_GBS")
                    .ok()
                    .and_then(|v| v.parse::<f64>().ok())
                    .filter(|&p| p > 0.0);
                let per = g.per_token.max(1) as f64;
                let (wbytes, wns): (u64, u64) = v
                    .iter()
                    .filter(|x| x.1.bytes > 0)
                    .fold((0, 0), |a, x| (a.0 + x.1.bytes, a.1 + x.1.device_ns));
                if wbytes > 0 {
                    let gb = wbytes as f64 / 1e9 / per;
                    let mut line = format!(
                        "  roofline: {:.3} GB of weights per token in matvecs, {:.2} ms of device \
                         time per token on them ({:.0} GB/s)",
                        gb,
                        ms(wns) / per,
                        wbytes as f64 / wns.max(1) as f64,
                    );
                    if let Some(p) = peak {
                        line += &format!(
                            ", at {p:.0} GB/s they would take {:.2} ms (ceiling {:.0} tok/s on them alone)",
                            gb / p * 1e3,
                            p / gb
                        );
                    }
                    eprintln!("{line}");
                }
                eprintln!(
                    "  {:<30} {:>8} {:>9} {:>10} {:>9} {:>6} {:>7} {:>6}",
                    "call", "calls", "commands", "device ms", "us/call", "%busy", "GB/s", "%peak"
                );
                for (n, k) in v {
                    let gbs = (k.bytes > 0).then(|| k.bytes as f64 / k.device_ns.max(1) as f64);
                    let col = |x: Option<f64>| x.map_or("-".to_string(), |x| format!("{x:.0}"));
                    eprintln!(
                        "  {n:<30} {:>8} {:>9} {:>10.2} {:>9.1} {:>5.1}% {:>7} {:>6}",
                        k.calls,
                        k.commands,
                        ms(k.device_ns),
                        k.device_ns as f64 / 1e3 / k.calls.max(1) as f64,
                        100.0 * k.device_ns as f64 / g.busy_ns.max(1) as f64,
                        col(gbs),
                        col(gbs.zip(peak).map(|(b, p)| 100.0 * b / p)),
                    );
                }
            }
        }
    }
}

/// Prints the kernel profile (`RUSTICO_SYCL_PROFILE`) measured since the start or the last
/// [`profile_reset`]; a no-op when the profile is off.
pub fn print_profile() {
    if prof::mode() != prof::Mode::Off {
        prof::report("whole run");
    }
}

/// Prints the profile of a window (e.g. the generation of `rustico bench`) and starts a new one.
pub fn profile_window(title: &str) {
    if prof::mode() != prof::Mode::Off {
        prof::report(title);
        prof::reset();
    }
}

/// Tells the profile how many tokens the current window holds (per-token roofline figures).
pub fn profile_tokens(n: usize) {
    if prof::mode() != prof::Mode::Off {
        prof::set_tokens(n);
    }
}

/// Starts a new profile window, dropping what was measured so far.
pub fn profile_reset() {
    if prof::mode() != prof::Mode::Off {
        prof::reset();
    }
}

fn chk(what: &'static str, code: c_int) -> Result<()> {
    if prof::mode() != prof::Mode::Off {
        prof::mark(what);
    }
    if code == 0 {
        Ok(())
    } else {
        Err(SyclError::Call(what, code))
    }
}
