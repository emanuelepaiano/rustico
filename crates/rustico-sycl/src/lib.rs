//! SYCL backend of rustico for Intel GPUs (M13, ADR-005). For now: the build of the C++ library,
//! the FFI layer and the first kernel (Q8_0 matvec), checked against a scalar reference. The
//! `Backend` trait implementation follows the Vulkan one (`rustico-vulkan`).
//!
//! No SYCL type appears in this crate's API: the C++ side only exposes the flat interface of
//! `cpp/rsycl.h`. Without oneAPI the crate builds a host stub ([`is_stub`]) so that it compiles and
//! its tests run anywhere; the stub is *not* evidence that the SYCL code works.

use std::ffi::{CStr, c_char, c_int, c_void};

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
    fn rsycl_matvec_q8_0(
        c: *mut RawCtx,
        w: *const c_void,
        x: *const f32,
        y: *mut f32,
        rows: c_int,
        cols: c_int,
        tokens: c_int,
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

/// A SYCL queue on one device.
pub struct SyclDevice {
    ctx: *mut RawCtx,
}

// SAFETY: the queue is in-order and the C++ side serializes through it; the handle is only used
// through `&self` methods that call thread-safe SYCL APIs.
unsafe impl Send for SyclDevice {}
unsafe impl Sync for SyclDevice {}

impl SyclDevice {
    pub fn new(index: usize) -> Result<Self> {
        // SAFETY: plain call; NULL is handled below.
        let ctx = unsafe { rsycl_ctx_new(index as c_int) };
        if ctx.is_null() {
            return Err(SyclError::NoDevice(index));
        }
        Ok(Self { ctx })
    }

    pub fn alloc(&self, bytes: usize) -> Result<DeviceBuf<'_>> {
        // SAFETY: `ctx` is live; a NULL result is an error.
        let p = unsafe { rsycl_alloc(self.ctx, bytes) };
        if p.is_null() {
            return Err(SyclError::Alloc(bytes));
        }
        Ok(DeviceBuf {
            dev: self,
            ptr: p,
            bytes,
        })
    }

    pub fn wait(&self) -> Result<()> {
        // SAFETY: `ctx` is live.
        chk("wait", unsafe { rsycl_wait(self.ctx) })
    }

    /// `y[t * rows + r] = sum_c W[r][c] * x[t * cols + c]` for `tokens` rows of `x`; `w` is a
    /// GGUF Q8_0 matrix (34 bytes per 32 values).
    pub fn matvec_q8_0(
        &self,
        w: &DeviceBuf<'_>,
        x: &DeviceBuf<'_>,
        y: &DeviceBuf<'_>,
        rows: usize,
        cols: usize,
        tokens: usize,
    ) -> Result<()> {
        if cols % 32 != 0 {
            return Err(SyclError::Shape(format!(
                "cols {cols} is not a multiple of 32"
            )));
        }
        if w.bytes < rows * cols / 32 * 34
            || x.bytes < 4 * tokens * cols
            || y.bytes < 4 * tokens * rows
        {
            return Err(SyclError::Shape("buffer too small".into()));
        }
        // SAFETY: sizes checked above; all buffers belong to this context.
        chk("matvec_q8_0", unsafe {
            rsycl_matvec_q8_0(
                self.ctx,
                w.ptr,
                x.ptr as *const f32,
                y.ptr as *mut f32,
                rows as c_int,
                cols as c_int,
                tokens as c_int,
            )
        })
    }
}

impl Drop for SyclDevice {
    fn drop(&mut self) {
        // SAFETY: `ctx` came from `rsycl_ctx_new` and buffers borrow `self`, so none is alive.
        unsafe { rsycl_ctx_free(self.ctx) }
    }
}

/// Device memory; freed on drop.
pub struct DeviceBuf<'d> {
    dev: &'d SyclDevice,
    ptr: *mut c_void,
    bytes: usize,
}

impl DeviceBuf<'_> {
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
            rsycl_upload(self.dev.ctx, self.ptr, data.as_ptr().cast(), data.len())
        })
    }
    pub fn read(&self, out: &mut [u8]) -> Result<()> {
        if out.len() > self.bytes {
            return Err(SyclError::Shape("read past the end".into()));
        }
        // SAFETY: as in `write`.
        chk("download", unsafe {
            rsycl_download(self.dev.ctx, out.as_mut_ptr().cast(), self.ptr, out.len())
        })
    }
}

impl Drop for DeviceBuf<'_> {
    fn drop(&mut self) {
        // SAFETY: allocated by `rsycl_alloc` on this context, freed once.
        unsafe { rsycl_free(self.dev.ctx, self.ptr) }
    }
}

fn chk(what: &'static str, code: c_int) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(SyclError::Call(what, code))
    }
}
