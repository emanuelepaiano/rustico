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
pub use backend::{SyclBackend, SyclBackendError, SyclMatrix};
pub use kernels::gemm_ok;

#[repr(C)]
struct RawCtx {
    _p: [u8; 0],
}

unsafe extern "C" {
    fn rsycl_is_stub() -> c_int;
    fn rsycl_device_count() -> c_int;
    fn rsycl_device_name(i: c_int) -> *const c_char;
    fn rsycl_ctx_new(device: c_int) -> *mut RawCtx;
    fn rsycl_ctx_free(c: *mut RawCtx);
    fn rsycl_alloc(c: *mut RawCtx, bytes: usize) -> *mut c_void;
    fn rsycl_free(c: *mut RawCtx, p: *mut c_void);
    fn rsycl_upload(c: *mut RawCtx, dst: *mut c_void, src: *const c_void, n: usize) -> c_int;
    fn rsycl_download(c: *mut RawCtx, dst: *mut c_void, src: *const c_void, n: usize) -> c_int;
    fn rsycl_wait(c: *mut RawCtx) -> c_int;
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

/// Owner of the C++ context (queue); shared by the device handle and its buffers.
struct Ctx(*mut RawCtx);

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
        let ctx = unsafe { rsycl_ctx_new(index as c_int) };
        if ctx.is_null() {
            return Err(SyclError::NoDevice(index));
        }
        prof::CTX.store(ctx, std::sync::atomic::Ordering::Relaxed);
        Ok(Self {
            ctx: Arc::new(Ctx(ctx)),
        })
    }

    pub fn alloc(&self, bytes: usize) -> Result<DeviceBuf> {
        // SAFETY: `ctx` is live; a NULL result is an error.
        let p = unsafe { rsycl_alloc(self.ctx.0, bytes) };
        if p.is_null() {
            return Err(SyclError::Alloc(bytes));
        }
        Ok(DeviceBuf {
            ctx: self.ctx.clone(),
            ptr: p,
            bytes,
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
        // SAFETY: sizes checked above; all buffers belong to this context.
        chk(ty.kernel_names().0, unsafe {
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

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        // SAFETY: allocated by `rsycl_alloc` on this context, freed once.
        unsafe { rsycl_free(self.ctx.0, self.ptr) }
    }
}

/// `RUSTICO_SYCL_PROFILE=1`: after every kernel call the queue is drained and the time since the
/// previous call is charged to that kernel (host work in between included), so the numbers are
/// serialized and slower than a normal run, but they show where the device time goes.
mod prof {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicPtr, Ordering};
    use std::sync::{LazyLock, Mutex};
    use std::time::Instant;

    use super::RawCtx;

    pub static CTX: AtomicPtr<RawCtx> = AtomicPtr::new(std::ptr::null_mut());
    pub static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("RUSTICO_SYCL_PROFILE").is_some());
    type Table = HashMap<&'static str, (u64, f64)>;
    static STATE: LazyLock<Mutex<(Instant, Table)>> =
        LazyLock::new(|| Mutex::new((Instant::now(), HashMap::new())));

    pub fn mark(what: &'static str) {
        let c = CTX.load(Ordering::Relaxed);
        if c.is_null() || matches!(what, "upload" | "download" | "wait") {
            // transfers drain the queue themselves: restart the clock after them
            STATE.lock().expect("profile").0 = Instant::now();
            return;
        }
        // SAFETY: the context outlives the profile (it is only set by a live `SyclDevice`).
        unsafe { super::rsycl_wait(c) };
        let mut g = STATE.lock().expect("profile");
        let now = Instant::now();
        let dt = now.duration_since(g.0).as_secs_f64();
        let e = g.1.entry(what).or_insert((0, 0.0));
        e.0 += 1;
        e.1 += dt;
        g.0 = now;
    }

    pub fn report() {
        let g = STATE.lock().expect("profile");
        let mut v: Vec<_> = g.1.iter().collect();
        v.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
        let total: f64 = v.iter().map(|x| x.1.1).sum();
        eprintln!("sycl profile: {total:.3} s in {} kernels", v.len());
        for (n, (c, t)) in v {
            eprintln!(
                "  {n:<14} {c:>8} calls {t:>8.3} s {:>8.1} us each",
                t / *c as f64 * 1e6
            );
        }
    }
}

/// Prints the per-kernel profile (`RUSTICO_SYCL_PROFILE`); a no-op otherwise.
pub fn print_profile() {
    if *prof::ON {
        prof::report();
    }
}

fn chk(what: &'static str, code: c_int) -> Result<()> {
    if *prof::ON {
        prof::mark(what);
    }
    if code == 0 {
        Ok(())
    } else {
        Err(SyclError::Call(what, code))
    }
}
