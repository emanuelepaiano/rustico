//! Device, streams, events and pinned host memory: thin owners over `cudarc` with no `cudarc`
//! type in their API.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaEvent, CudaStream, PinnedHostSlice, sys};

use crate::{CudaError, Result};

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
        Ok(PinnedBuf { inner })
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

/// Page-locked host memory for DMA transfers. Access waits for the transfers using it.
pub struct PinnedBuf<T> {
    pub(crate) inner: PinnedHostSlice<T>,
}

impl<T: Scalar> PinnedBuf<T> {
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// The data, after any queued transfer that uses this buffer has finished.
    pub fn as_slice(&self) -> Result<&[T]> {
        Ok(self.inner.as_slice()?)
    }

    /// The data, after any queued transfer that uses this buffer has finished.
    pub fn as_mut_slice(&mut self) -> Result<&mut [T]> {
        Ok(self.inner.as_mut_slice()?)
    }
}
