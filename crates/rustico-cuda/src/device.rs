//! Device, streams, events and pinned host memory: thin owners over `cudarc` with no `cudarc`
//! type in their API.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use cudarc::driver::{CudaContext, CudaEvent, CudaStream, PinnedHostSlice, sys};

use crate::{CudaError, Result};

/// Page-locked host bytes allocated now and at most (all devices, [`PinnedBuf`] and
/// [`MappedHost`]): the host memory the driver cannot swap out.
static PINNED_NOW: AtomicUsize = AtomicUsize::new(0);
static PINNED_PEAK: AtomicUsize = AtomicUsize::new(0);

fn pinned_add(bytes: usize) {
    let now = PINNED_NOW.fetch_add(bytes, Ordering::Relaxed) + bytes;
    PINNED_PEAK.fetch_max(now, Ordering::Relaxed);
}

/// `(now, peak)` bytes of page-locked host memory held by this process.
pub fn pinned_bytes() -> (usize, usize) {
    (
        PINNED_NOW.load(Ordering::Relaxed),
        PINNED_PEAK.load(Ordering::Relaxed),
    )
}

mod sealed {
    /// The `cudarc` bounds, kept out of the public API.
    pub trait Sealed: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits {}
}

/// Element types that can live in device and pinned buffers (plain old data, valid as zero bits).
pub trait Scalar: sealed::Sealed + Copy + Default + 'static {}

macro_rules! scalar {
    ($($t:ty),*) => {$(
        impl sealed::Sealed for $t {}
        impl Scalar for $t {}
    )*};
}
scalar!(f32, u8, u16, u32, i32, u64);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub ordinal: usize,
    pub name: String,
    /// `(major, minor)`, e.g. `(8, 6)` for sm_86.
    pub compute_capability: (i32, i32),
    pub sm_count: i32,
    pub total_mem: usize,
}

/// One GPU (its primary context). Cheap to clone.
#[derive(Clone)]
pub struct Device {
    ctx: Arc<CudaContext>,
    info: Arc<DeviceInfo>,
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Device").field(&self.info).finish()
    }
}

impl Device {
    /// Number of CUDA devices; 0 when there is no driver or no GPU (never panics).
    pub fn count() -> usize {
        // cudarc loads libcuda lazily and panics when it is missing.
        std::panic::catch_unwind(CudaContext::device_count)
            .ok()
            .and_then(|r| r.ok())
            .map_or(0, |n| n.max(0) as usize)
    }

    pub fn new(ordinal: usize) -> Result<Self> {
        if ordinal >= Self::count() {
            return Err(CudaError::NoDevice(ordinal));
        }
        let ctx = CudaContext::new(ordinal)?;
        let info = DeviceInfo {
            ordinal,
            name: ctx.name()?,
            compute_capability: ctx.compute_capability()?,
            sm_count: ctx
                .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
            total_mem: ctx.total_mem()?,
        };
        Ok(Self {
            ctx,
            info: Arc::new(info),
        })
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// `(free, total)` device memory in bytes, as the driver reports it now.
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        Ok(self.ctx.mem_get_info()?)
    }

    /// Hands the memory freed on the streams back to the device (best effort).
    pub(crate) fn release_freed(&self) {
        if self.ctx.bind_to_thread().is_err() || self.ctx.synchronize().is_err() {
            return;
        }
        let mut pool = std::ptr::null_mut();
        // SAFETY: the context is current and idle; trimming only releases memory no allocation
        // uses, and `pool` is the device's own, valid when the first call succeeds.
        unsafe {
            if sys::cuDeviceGetDefaultMemPool(&mut pool, self.ctx.cu_device())
                == sys::CUresult::CUDA_SUCCESS
            {
                sys::cuMemPoolTrimTo(pool, 0);
            }
        }
    }

    /// Waits for all work on the device.
    pub fn synchronize(&self) -> Result<()> {
        Ok(self.ctx.synchronize()?)
    }

    /// Stops `cudarc` from recording an event for every use of the device buffers created from
    /// now on (two driver calls per kernel argument): ordering between streams becomes the
    /// caller's job.
    ///
    /// # Safety
    /// For buffers created afterwards, the caller must order by hand every use on one stream after
    /// writes on another, and must not free a buffer while another stream may still use it.
    pub unsafe fn disable_event_tracking(&self) {
        // SAFETY: forwarded to the caller.
        unsafe { self.ctx.disable_event_tracking() }
    }

    /// The legacy default stream.
    pub fn default_stream(&self) -> Stream {
        Stream {
            inner: self.ctx.default_stream(),
        }
    }

    /// A new non-blocking stream.
    pub fn new_stream(&self) -> Result<Stream> {
        Ok(Stream {
            inner: self.ctx.new_stream()?,
        })
    }

    /// An event; `timing` makes it usable with [`Event::elapsed_ms`] (slightly slower to record).
    pub fn new_event(&self, timing: bool) -> Result<Event> {
        let flags = if timing {
            sys::CUevent_flags::CU_EVENT_DEFAULT
        } else {
            sys::CUevent_flags::CU_EVENT_DISABLE_TIMING
        };
        Ok(Event {
            inner: self.ctx.new_event(Some(flags))?,
        })
    }

    /// Page-locked host memory of `len` elements, zeroed (portable across contexts).
    pub fn alloc_pinned<T: Scalar>(&self, len: usize) -> Result<PinnedBuf<T>> {
        // SAFETY: the memory is uninitialized after the call; it is zeroed below before anyone
        // can read it, and `T: Scalar` is valid as all-zero bits.
        let mut inner = unsafe {
            self.ctx
                .alloc_pinned_with_flags::<T>(len, sys::CU_MEMHOSTALLOC_PORTABLE)?
        };
        let p = inner.as_mut_ptr()?;
        // SAFETY: `p` points to `len` elements just allocated and owned by `inner`.
        unsafe { std::ptr::write_bytes(p, 0, len) };
        pinned_add(len * std::mem::size_of::<T>());
        Ok(PinnedBuf { inner })
    }

    /// Page-locked host memory of `len` bytes, zeroed, mapped into the device address space:
    /// kernels can read it over PCIe (zero-copy) and DMA copies move it in bulk.
    pub fn alloc_mapped(&self, len: usize) -> Result<MappedHost> {
        let len = len.max(1);
        // SAFETY: the memory is uninitialized after the call; it is zeroed below before anyone
        // can read it.
        let mut inner = unsafe {
            self.ctx.alloc_pinned_with_flags::<u8>(
                len,
                sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP,
            )?
        };
        let host = inner.as_mut_ptr()?;
        // SAFETY: `host` points to `len` bytes just allocated and owned by `inner`.
        unsafe { std::ptr::write_bytes(host, 0, len) };
        let mut dptr: sys::CUdeviceptr = 0;
        // SAFETY: `host` is a mapped page-locked allocation of this context (DEVICEMAP); the
        // call writes its device address to `dptr`.
        unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dptr, host.cast(), 0) }.result()?;
        pinned_add(len);
        Ok(MappedHost {
            inner,
            host: host as usize,
            dptr,
            len,
        })
    }

    pub(crate) fn ctx(&self) -> &Arc<CudaContext> {
        &self.ctx
    }
}

/// A stream of work, executed in order. Cheap to clone (same stream).
#[derive(Clone)]
pub struct Stream {
    pub(crate) inner: Arc<CudaStream>,
}

impl Stream {
    /// Waits on the host until all work queued so far is done.
    pub fn synchronize(&self) -> Result<()> {
        Ok(self.inner.synchronize()?)
    }

    /// Records the work queued so far into `event`.
    pub fn record(&self, event: &Event) -> Result<()> {
        Ok(event.inner.record(&self.inner)?)
    }

    /// Later work on this stream waits for what `event` recorded (no host wait).
    pub fn wait(&self, event: &Event) -> Result<()> {
        Ok(self.inner.wait(&event.inner)?)
    }

    /// Later work on this stream waits for the work queued so far on `other`.
    pub fn join(&self, other: &Stream) -> Result<()> {
        Ok(self.inner.join(&other.inner)?)
    }
}

/// A marker in a stream: completion queries, cross-stream waits and GPU timing.
pub struct Event {
    inner: CudaEvent,
}

impl Event {
    /// Waits on the host until the recorded work is done.
    pub fn synchronize(&self) -> Result<()> {
        Ok(self.inner.synchronize()?)
    }

    pub fn is_complete(&self) -> Result<bool> {
        Ok(self.inner.try_is_complete()?)
    }

    /// Milliseconds of GPU time from `self` to `end` (both created with timing, both complete).
    pub fn elapsed_ms(&self, end: &Event) -> Result<f32> {
        Ok(self.inner.elapsed_ms(&end.inner)?)
    }
}

/// Page-locked host memory mapped into the device address space ([`Device::alloc_mapped`]).
/// Kernels address it through [`MappedHost::dptr`]; the copies below are queued on a stream, so
/// the host side may only be touched after that stream is synchronized.
pub struct MappedHost {
    inner: PinnedHostSlice<u8>,
    /// Host address of the first byte (owned by `inner`).
    host: usize,
    dptr: u64,
    len: usize,
}

impl Drop for MappedHost {
    fn drop(&mut self) {
        PINNED_NOW.fetch_sub(self.len, Ordering::Relaxed);
    }
}

impl MappedHost {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Device address of the first byte.
    pub fn dptr(&self) -> u64 {
        self.dptr
    }

    /// Host address of the first byte (page-locked, valid while `self` lives).
    pub(crate) fn host_ptr(&self) -> *mut u8 {
        self.host as *mut u8
    }

    /// Queues a copy of `bytes` bytes from device address `src` to offset `off`.
    pub(crate) fn copy_from_device(
        &mut self,
        off: usize,
        src: u64,
        bytes: usize,
        s: &Stream,
    ) -> Result<()> {
        self.check(off, bytes)?;
        // SAFETY: the destination range is inside the allocation (checked); the caller passes a
        // device address with `bytes` readable bytes; the copy is ordered on `s`.
        unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                (self.host + off) as *mut std::ffi::c_void,
                src,
                bytes,
                s.inner.cu_stream(),
            )
        }
        .result()?;
        Ok(())
    }

    /// Queues a copy of `bytes` bytes from offset `off` to device address `dst`.
    pub(crate) fn copy_to_device(
        &self,
        off: usize,
        dst: u64,
        bytes: usize,
        s: &Stream,
    ) -> Result<()> {
        self.check(off, bytes)?;
        // SAFETY: the source range is inside the allocation (checked); the caller passes a
        // device address with `bytes` writable bytes; the copy is ordered on `s`.
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                dst,
                (self.host + off) as *const std::ffi::c_void,
                bytes,
                s.inner.cu_stream(),
            )
        }
        .result()?;
        Ok(())
    }

    /// The bytes on the host. The caller synchronizes the streams that use this memory first.
    pub(crate) fn as_mut_slice(&mut self) -> Result<&mut [u8]> {
        Ok(self.inner.as_mut_slice()?)
    }

    pub(crate) fn as_slice(&self) -> Result<&[u8]> {
        Ok(self.inner.as_slice()?)
    }

    fn check(&self, off: usize, bytes: usize) -> Result<()> {
        if off.checked_add(bytes).is_none_or(|e| e > self.len) {
            return Err(crate::CudaError::Kernel(format!(
                "mapped host range {off}+{bytes} past {} bytes",
                self.len
            )));
        }
        Ok(())
    }
}

/// Page-locked host memory for DMA transfers. Access waits for the transfers using it.
pub struct PinnedBuf<T> {
    pub(crate) inner: PinnedHostSlice<T>,
}

impl<T> Drop for PinnedBuf<T> {
    fn drop(&mut self) {
        PINNED_NOW.fetch_sub(
            self.inner.len() * std::mem::size_of::<T>(),
            Ordering::Relaxed,
        );
    }
}

impl<T: Scalar> PinnedBuf<T> {
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// The data. After a device-to-host copy into this buffer, synchronize the copy's stream
    /// first (see `DeviceBuf::download_pinned`).
    pub fn as_slice(&self) -> Result<&[T]> {
        Ok(self.inner.as_slice()?)
    }

    /// The data, for writing. Copies from this buffer to the device must have finished (the
    /// staging users wait on their own events).
    pub fn as_mut_slice(&mut self) -> Result<&mut [T]> {
        Ok(self.inner.as_mut_slice()?)
    }
}
