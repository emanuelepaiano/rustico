//! Small host ↔ device transfers of the decode path without synchronous copies (D-020):
//!
//! - [`UploadRing`]: small uploads (routing tables, positions, CPU expert outputs) are written
//!   into a page-locked ring and copied asynchronously, instead of a copy from pageable memory
//!   that stages and waits (~19 µs each, ~3.5 per layer per token).
//! - [`Readback`]: the values the host needs (router logits, the tokens of the CPU experts) are
//!   copied into mapped page-locked memory followed by a flag the GPU sets; the host spins on
//!   the flag instead of a blocking copy, one wait per layer instead of two.

use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use cudarc::driver::sys;

use crate::device::{Device, Event, MappedHost, Stream};
use crate::{CudaError, Result};

/// Segments of the upload ring; one is written while the copies of the others drain.
const SEGMENTS: usize = 4;

pub(crate) struct UploadRing {
    mem: MappedHost,
    seg_bytes: usize,
    /// Per segment: recorded when the ring last left it (its copies queued before).
    left: Vec<Option<Event>>,
    device: Device,
    seg: usize,
    off: usize,
}

impl UploadRing {
    pub(crate) fn new(device: &Device, bytes: usize) -> Result<Self> {
        let seg_bytes = (bytes / SEGMENTS).next_multiple_of(256);
        Ok(Self {
            mem: device.alloc_mapped(seg_bytes * SEGMENTS)?,
            seg_bytes,
            left: (0..SEGMENTS).map(|_| None).collect(),
            device: device.clone(),
            seg: 0,
            off: 0,
        })
    }

    /// Queues a copy of `src` to device address `dst` on `s`; `false` (nothing queued) when it
    /// is larger than a segment.
    ///
    /// # Safety
    /// `dst` must address `src.len()` writable device bytes, alive until the copy is done.
    pub(crate) unsafe fn upload(&mut self, src: &[u8], dst: u64, s: &Stream) -> Result<bool> {
        let n = src.len();
        if n > self.seg_bytes {
            return Ok(false);
        }
        if self.off + n > self.seg_bytes {
            // Leave this segment; the next one is reused once the copies queued the last time
            // the ring left it are done (a lap ago: normally long finished).
            let ev = self.device.new_event(false)?;
            s.record(&ev)?;
            self.left[self.seg] = Some(ev);
            self.seg = (self.seg + 1) % SEGMENTS;
            self.off = 0;
            if let Some(ev) = self.left[self.seg].take() {
                ev.synchronize()?;
            }
        }
        let at = self.seg * self.seg_bytes + self.off;
        // SAFETY: `at + n` ≤ the ring's length (segment bounds above); the segment's previous
        // copies are complete (waited above), so no queued copy reads these bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), self.mem.host_ptr().add(at), n);
            sys::cuMemcpyHtoDAsync_v2(
                dst,
                self.mem.host_ptr().add(at) as *const std::ffi::c_void,
                n,
                s.inner.cu_stream(),
            )
        }
        .result()?;
        self.off += n.next_multiple_of(16);
        Ok(true)
    }
}

/// Mapped memory the GPU copies into, then flags.
pub(crate) struct Readback {
    mem: MappedHost,
    seq: u32,
    /// Bytes of the copies queued by the last [`Self::start`].
    total: usize,
}

/// Bytes before the data (the flag, on its own cache line).
const FLAG_BYTES: usize = 128;

impl Readback {
    pub(crate) fn new(device: &Device, bytes: usize) -> Result<Self> {
        Ok(Self {
            mem: device.alloc_mapped(FLAG_BYTES + bytes)?,
            seq: 0,
            total: 0,
        })
    }

    pub(crate) fn capacity(&self) -> usize {
        self.mem.len() - FLAG_BYTES
    }

    /// Queues copies of the device ranges `srcs` (address, bytes), one after the other, into the
    /// mapped memory, then `signal`, which launches `signal_flag(flag, v)` on `s`. Work queued
    /// after this runs while the host waits in [`Self::wait`].
    pub(crate) fn start(
        &mut self,
        srcs: &[(u64, usize)],
        s: &Stream,
        signal: impl FnOnce(u64, u32) -> Result<()>,
    ) -> Result<()> {
        let total: usize = srcs.iter().map(|r| r.1.next_multiple_of(16)).sum();
        if total > self.capacity() {
            return Err(CudaError::Size {
                need: total,
                have: self.capacity(),
            });
        }
        let mut off = FLAG_BYTES;
        for &(src, n) in srcs {
            self.mem.copy_from_device(off, src, n, s)?;
            off += n.next_multiple_of(16);
        }
        self.seq = self.seq.wrapping_add(1).max(1);
        self.total = total;
        signal(self.mem.dptr(), self.seq)
    }

    /// Waits for the copies of the last [`Self::start`] (spinning on the flag) and returns them.
    pub(crate) fn wait(&self, s: &Stream) -> Result<&[u8]> {
        // SAFETY: the flag is the first, 4-aligned word of the mapped allocation, written only
        // by `signal_flag` (and zero at allocation); read as an atomic.
        let flag = unsafe { &*(self.mem.host_ptr() as *const AtomicU32) };
        let t0 = Instant::now();
        let mut spins = 0u32;
        while flag.load(Ordering::Acquire) != self.seq {
            std::hint::spin_loop();
            spins += 1;
            if spins % 4096 == 0 {
                // A failed launch never sets the flag: the stream reports it.
                // SAFETY: a query of a live stream.
                match unsafe { sys::cuStreamQuery(s.inner.cu_stream()) } {
                    sys::CUresult::CUDA_SUCCESS | sys::CUresult::CUDA_ERROR_NOT_READY => {}
                    e => return Err(CudaError::Kernel(format!("readback: {e:?}"))),
                }
                if t0.elapsed() > Duration::from_millis(200) {
                    // Long kernels ahead (prefill): stop burning the core.
                    std::thread::yield_now();
                }
                if t0.elapsed() > Duration::from_secs(120) {
                    return Err(CudaError::Kernel("readback: flag never set".into()));
                }
            }
        }
        // SAFETY: the copies are complete (ordered before the flag, which was observed with
        // Acquire); the range is inside the allocation (checked by `start`).
        Ok(unsafe { std::slice::from_raw_parts(self.mem.host_ptr().add(FLAG_BYTES), self.total) })
    }
}
