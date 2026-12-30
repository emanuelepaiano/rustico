//! Caching allocator for device memory under a VRAM budget (`--vram-budget`, AGENTS.md §7).
//!
//! Freed buffers go back to a free list by size class instead of to the driver, so steady-state
//! decode allocates nothing. Every byte taken from the driver (in use or cached) counts against
//! the budget; when a new block would exceed it, the cached blocks are released first, and if that
//! is not enough the allocation fails with [`CudaError::OutOfBudget`] instead of overcommitting.
//!
//! Blocks are `cudarc` slices with event tracking: a block freed after work on one stream and
//! reused on another is ordered after that work, so the pool can be shared by every stream.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use cudarc::driver::CudaSlice;

use crate::device::{Device, PinnedBuf, Scalar, Stream};
use crate::{CudaError, Result};

/// Small blocks are rounded to this many bytes...
const SMALL_ROUND: usize = 512;
/// ...up to this size; medium ones (`<= MID_MAX`, e.g. single expert slots) to `MID_ROUND`;
/// larger ones to multiples of [`LARGE_ROUND`].
const SMALL_MAX: usize = 1 << 20;
const MID_ROUND: usize = 64 << 10;
const MID_MAX: usize = 4 << 20;
const LARGE_ROUND: usize = 2 << 20;

/// Bytes actually taken from the driver for a request of `bytes`.
pub fn size_class(bytes: usize) -> usize {
    let r = if bytes <= SMALL_MAX {
        SMALL_ROUND
    } else if bytes <= MID_MAX {
        MID_ROUND
    } else {
        LARGE_ROUND
    };
    bytes.max(1).div_ceil(r) * r
}

/// Largest cached block that may serve a request of class `class` (limits waste to 2×; each
/// tier is only reused within its own range).
fn reuse_limit(class: usize) -> usize {
    if class <= SMALL_MAX {
        (2 * class).min(SMALL_MAX)
    } else if class <= MID_MAX {
        (2 * class).min(MID_MAX)
    } else {
        2 * class
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub budget: usize,
    /// What the pool can really hold now: less than `budget` when another program took part of
    /// the device's memory ([`MemPool::refresh_limit`]).
    pub limit: usize,
    /// Bytes taken from the driver: in use plus cached.
    pub reserved: usize,
    pub in_use: usize,
    pub peak_in_use: usize,
    /// Highest `in_use` since the last [`MemPool::take_window_peak`].
    pub window_peak: usize,
    pub cached: usize,
    /// Allocations served from the cache / from the driver.
    pub hits: u64,
    pub misses: u64,
}

impl PoolStats {
    /// Bytes that can still be taken, cached blocks included.
    pub fn room(&self) -> usize {
        self.limit.saturating_sub(self.in_use)
    }

    /// Another program holds device memory the budget counted on.
    pub fn shared(&self) -> bool {
        self.limit < self.budget
    }

    /// The [`room`](Self::room) the expert cache may fill: on a shared device the last part
    /// stays free for the passes.
    pub(crate) fn cache_room(&self) -> usize {
        let keep = if self.shared() { SHARED_MARGIN } else { 0 };
        self.room().saturating_sub(keep)
    }
}

/// Device memory left to the driver when another program shares the device.
const DRIVER_SLACK: usize = 64 << 20;

/// More slack for a pass while the device is shared: what it takes beside its scratch (K/V
/// pages, checkpoints) no longer has the plan's reserve to fall back on.
pub(crate) const SHARED_MARGIN: usize = 256 << 20;

struct State {
    stats: PoolStats,
    /// Cached blocks by size.
    free: BTreeMap<usize, Vec<CudaSlice<u8>>>,
    /// An allocation failed since the last [`MemPool::take_short`].
    short: bool,
}

impl State {
    fn trim(&mut self) {
        self.free.clear();
        self.stats.reserved -= self.stats.cached;
        self.stats.cached = 0;
    }
}

/// Device memory pool with a budget. Cheap to clone (same pool).
#[derive(Clone)]
pub struct MemPool {
    device: Device,
    state: Arc<Mutex<State>>,
}

impl MemPool {
    /// A pool that never holds more than `budget` bytes of device memory.
    pub fn new(device: &Device, budget: usize) -> Self {
        Self {
            device: device.clone(),
            state: Arc::new(Mutex::new(State {
                stats: PoolStats {
                    budget,
                    limit: budget,
                    ..PoolStats::default()
                },
                free: BTreeMap::new(),
                short: false,
            })),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        // A panic while holding the lock leaves the counters consistent (no partial updates
        // across an await or a fallible call), so a poisoned lock is still usable.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn stats(&self) -> PoolStats {
        self.lock().stats
    }

    /// Asks the driver how much memory is free (a few microseconds) and updates
    /// [`PoolStats::limit`].
    pub fn refresh_limit(&self) -> Result<PoolStats> {
        let (free, _) = self.device.mem_info()?;
        let mut st = self.lock();
        let s = &mut st.stats;
        s.limit = s.budget.min(s.reserved + free.saturating_sub(DRIVER_SLACK));
        Ok(*s)
    }

    /// Whether an allocation failed since the previous call.
    pub(crate) fn take_short(&self) -> bool {
        std::mem::take(&mut self.lock().short)
    }

    /// Records a failed allocation made outside the pool.
    pub(crate) fn note_short(&self) {
        self.lock().short = true;
    }

    /// The highest `in_use` since the previous call (or the start); the window restarts at the
    /// current `in_use`.
    pub fn take_window_peak(&self) -> usize {
        let mut st = self.lock();
        let p = st.stats.window_peak.max(st.stats.in_use);
        st.stats.window_peak = st.stats.in_use;
        p
    }

    /// Returns every cached block to the driver.
    pub fn trim(&self) {
        let mut st = self.lock();
        // As in `alloc`: freed blocks may still be read by queued work.
        if self.device.synchronize().is_ok() {
            st.trim();
            // The driver keeps what is freed on a stream for that stream; K/V pages and other
            // programs need it back.
            self.device.release_freed();
        }
    }

    /// A buffer of `bytes` bytes for work on `stream`. Its contents are unspecified (see
    /// [`DeviceBuf::zero`]).
    pub fn alloc(&self, bytes: usize, stream: &Stream) -> Result<DeviceBuf> {
        let class = size_class(bytes);
        let mut st = self.lock();
        let cached = st
            .free
            .range_mut(class..=reuse_limit(class))
            .find_map(|(&size, v)| v.pop().map(|b| (size, b)));
        let (size, block) = match cached {
            Some((size, block)) => {
                if st.free.get(&size).is_some_and(Vec::is_empty) {
                    st.free.remove(&size);
                }
                st.stats.cached -= size;
                st.stats.hits += 1;
                (size, block)
            }
            None => {
                if st.stats.reserved + class > st.stats.budget {
                    // Cached blocks may still be in use by queued work on any stream (the
                    // backend runs without cudarc's per-use events): wait before freeing them.
                    self.device.synchronize()?;
                    st.trim();
                }
                if st.stats.reserved + class > st.stats.budget {
                    st.short = true;
                    return Err(CudaError::OutOfBudget {
                        requested: class,
                        in_use: st.stats.in_use,
                        budget: st.stats.budget,
                    });
                }
                // SAFETY: the block is uninitialized; `DeviceBuf` documents its contents as
                // unspecified until written, and only plain-old-data types are ever copied out.
                let mut block = unsafe { stream.inner.alloc::<u8>(class) };
                if block.is_err() && st.stats.cached > 0 {
                    // Within the budget, but the device is full (another program uses it too):
                    // the cached blocks of other sizes may make the room.
                    self.device.synchronize()?;
                    st.trim();
                    // SAFETY: as above.
                    block = unsafe { stream.inner.alloc::<u8>(class) };
                }
                st.short |= block.is_err();
                let block = block.map_err(|e| {
                    let mib = |b: usize| b >> 20;
                    CudaError::Driver(format!(
                        "no device memory for {} MiB more ({} MiB in use, budget {} MiB, {} MiB \
                         free): {e:?}",
                        mib(class),
                        mib(st.stats.in_use),
                        mib(st.stats.budget),
                        mib(self.device.mem_info().map_or(0, |m| m.0)),
                    ))
                })?;
                st.stats.reserved += class;
                st.stats.misses += 1;
                (class, block)
            }
        };
        st.stats.in_use += size;
        st.stats.peak_in_use = st.stats.peak_in_use.max(st.stats.in_use);
        st.stats.window_peak = st.stats.window_peak.max(st.stats.in_use);
        Ok(DeviceBuf {
            block: Some(block),
            bytes,
            size,
            pool: self.state.clone(),
        })
    }

    /// Counts `bytes` of device memory allocated outside the pool (paged KV rows) against the
    /// budget, releasing the cached blocks first if they do not fit.
    pub(crate) fn charge(&self, bytes: usize) -> Result<()> {
        let mut st = self.lock();
        if st.stats.reserved + bytes > st.stats.budget {
            // As in `alloc`: cached blocks may still be read by queued work.
            self.device.synchronize()?;
            st.trim();
        }
        if st.stats.reserved + bytes > st.stats.budget {
            st.short = true;
            return Err(CudaError::OutOfBudget {
                requested: bytes,
                in_use: st.stats.in_use,
                budget: st.stats.budget,
            });
        }
        st.stats.reserved += bytes;
        st.stats.in_use += bytes;
        st.stats.peak_in_use = st.stats.peak_in_use.max(st.stats.in_use);
        st.stats.window_peak = st.stats.window_peak.max(st.stats.in_use);
        Ok(())
    }

    /// Returns `bytes` of a [`Self::charge`] (the memory has been freed).
    pub(crate) fn uncharge(&self, bytes: usize) {
        let mut st = self.lock();
        st.stats.reserved -= bytes;
        st.stats.in_use -= bytes;
    }

    /// A zeroed buffer of `len` elements of `T`.
    pub fn alloc_zeros<T: Scalar>(&self, len: usize, stream: &Stream) -> Result<DeviceBuf> {
        let mut b = self.alloc(len * std::mem::size_of::<T>(), stream)?;
        b.zero(stream)?;
        Ok(b)
    }
}

/// Device memory from a [`MemPool`]; goes back to the pool's cache when dropped.
pub struct DeviceBuf {
    block: Option<CudaSlice<u8>>,
    /// Bytes requested (the usable length).
    bytes: usize,
    /// Bytes of the block (its size class).
    size: usize,
    pool: Arc<Mutex<State>>,
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if let Some(b) = self.block.take() {
            let mut st = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            st.stats.in_use -= self.size;
            st.stats.cached += self.size;
            st.free.entry(self.size).or_default().push(b);
        }
    }
}

impl DeviceBuf {
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Elements of `T` the buffer holds.
    pub fn len_of<T: Scalar>(&self) -> usize {
        self.bytes / std::mem::size_of::<T>()
    }

    fn block(&mut self) -> &mut CudaSlice<u8> {
        self.block.as_mut().expect("block present until drop")
    }

    pub(crate) fn raw(&self) -> &CudaSlice<u8> {
        self.block.as_ref().expect("block present until drop")
    }

    pub(crate) fn raw_mut(&mut self) -> &mut CudaSlice<u8> {
        self.block()
    }

    pub(crate) fn check_len<T: Scalar>(&self, len: usize) -> Result<()> {
        self.fits::<T>(len)
    }

    /// Checks that `len` elements of `T` fit in the buffer.
    fn fits<T: Scalar>(&self, len: usize) -> Result<()> {
        let need = len * std::mem::size_of::<T>();
        if need > self.bytes {
            return Err(CudaError::Size {
                need,
                have: self.bytes,
            });
        }
        Ok(())
    }

    /// Zeroes the whole buffer (asynchronous on `stream`).
    pub fn zero(&mut self, stream: &Stream) -> Result<()> {
        let n = self.bytes;
        let mut v = self.block().slice_mut(..n);
        stream.inner.memset_zeros(&mut v)?;
        Ok(())
    }

    /// Copies `src` to the start of the buffer. From pageable memory the call returns once the
    /// data has been staged; prefer [`Self::upload_pinned`] for overlap.
    pub fn upload<T: Scalar>(&mut self, src: &[T], stream: &Stream) -> Result<()> {
        self.fits::<T>(src.len())?;
        let n = src.len();
        // SAFETY: the block holds at least `n` elements of `T` (checked above), device
        // allocations are 256-byte aligned, and `T` is plain old data.
        let mut v = unsafe { self.block().transmute_mut::<T>(n) }.expect("size checked");
        stream.inner.memcpy_htod(src, &mut v)?;
        Ok(())
    }

    /// Asynchronous copy of all of `src` to the start of the buffer.
    pub fn upload_pinned<T: Scalar>(&mut self, src: &PinnedBuf<T>, stream: &Stream) -> Result<()> {
        let n = src.len();
        self.fits::<T>(n)?;
        // SAFETY: as in `upload`.
        let mut v = unsafe { self.block().transmute_mut::<T>(n) }.expect("size checked");
        stream.inner.memcpy_htod(&src.inner, &mut v)?;
        Ok(())
    }

    /// Copies the start of the buffer into `dst` (all of it); waits for the copy.
    pub fn download<T: Scalar>(&self, dst: &mut [T], stream: &Stream) -> Result<()> {
        let n = dst.len();
        self.fits::<T>(n)?;
        let b = self.block.as_ref().expect("block present until drop");
        // SAFETY: as in `upload`.
        let v = unsafe { b.transmute::<T>(n) }.expect("size checked");
        stream.inner.memcpy_dtoh(&v, dst)?;
        stream.synchronize()
    }

    /// Asynchronous copy of the start of the buffer into all of `dst`. Synchronize `stream`
    /// before reading `dst`: `PinnedBuf::as_slice` alone was measured to return stale data when
    /// the copy was queued behind a kernel (2026-12-18).
    pub fn download_pinned<T: Scalar>(
        &self,
        dst: &mut PinnedBuf<T>,
        stream: &Stream,
    ) -> Result<()> {
        let n = dst.len();
        self.fits::<T>(n)?;
        let b = self.block.as_ref().expect("block present until drop");
        // SAFETY: as in `upload`.
        let v = unsafe { b.transmute::<T>(n) }.expect("size checked");
        stream.inner.memcpy_dtoh(&v, &mut dst.inner)?;
        Ok(())
    }

    /// Copies `src` to byte offset `off` through a shared reference (an arena chunk behind an
    /// `Arc`), then waits for the copy.
    ///
    /// # Safety
    /// No kernel or copy may use bytes `off .. off + src.len()` of this buffer concurrently: the
    /// caller owns that range exclusively (the arena hands each range out once).
    pub(crate) unsafe fn write_shared(
        &self,
        off: usize,
        src: &[u8],
        stream: &Stream,
    ) -> Result<()> {
        use cudarc::driver::DevicePtr;
        self.fits::<u8>(off + src.len())?;
        if src.is_empty() {
            return Ok(());
        }
        let block = self.block.as_ref().expect("block present until drop");
        let (ptr, guard) = block.device_ptr(&stream.inner);
        // SAFETY: the destination range lies inside the block (checked above) and is owned by
        // the caller; the copy is enqueued on `stream` and awaited before `src` is released.
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                ptr + off as u64,
                src,
                stream.inner.cu_stream(),
            )?;
        }
        drop(guard);
        stream.synchronize()
    }

    /// Enqueues a copy of `src` to the start of the buffer on `stream` and returns at once.
    ///
    /// # Safety
    /// `src` must stay valid and unchanged until the copy completes (wait for an event recorded
    /// on `stream` after this call), and should be page-locked memory: from pageable memory the
    /// driver copies synchronously.
    pub unsafe fn upload_async_raw(&mut self, src: &[u8], stream: &Stream) -> Result<()> {
        use cudarc::driver::DevicePtrMut;
        self.fits::<u8>(src.len())?;
        if src.is_empty() {
            return Ok(());
        }
        let s = &stream.inner;
        let (ptr, guard) = self.block().device_ptr_mut(s);
        // SAFETY: the destination is this block (≥ src.len() bytes, checked); `device_ptr_mut`
        // made `stream` wait for earlier users of the block and records this write; the caller
        // keeps `src` alive until the copy is done.
        unsafe { cudarc::driver::result::memcpy_htod_async(ptr, src, s.cu_stream())? };
        drop(guard);
        Ok(())
    }

    /// Copies `len` f32 from `src` at f32 offset `src_off` to this buffer at `dst_off`.
    pub fn copy_f32_range(
        &mut self,
        dst_off: usize,
        src: &DeviceBuf,
        src_off: usize,
        len: usize,
        stream: &Stream,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        self.fits::<f32>(dst_off + len)?;
        src.fits::<f32>(src_off + len)?;
        let s = src
            .block
            .as_ref()
            .expect("block present until drop")
            .slice(src_off * 4..(src_off + len) * 4);
        let mut d = self.block().slice_mut(dst_off * 4..(dst_off + len) * 4);
        stream.inner.memcpy_dtod(&s, &mut d)?;
        Ok(())
    }

    /// Device address of the first byte (for kernels and copies that take raw addresses; the
    /// buffer must outlive the work queued with it, as for any pool buffer).
    pub(crate) fn dptr(&self, stream: &Stream) -> u64 {
        use cudarc::driver::DevicePtr;
        let (p, _guard) = self
            .block
            .as_ref()
            .expect("block present until drop")
            .device_ptr(&stream.inner);
        p
    }

    /// Copies `bytes` bytes from the start of `src` to the start of this buffer.
    pub fn copy_from(&mut self, src: &DeviceBuf, bytes: usize, stream: &Stream) -> Result<()> {
        self.fits::<u8>(bytes)?;
        src.fits::<u8>(bytes)?;
        let s = src
            .block
            .as_ref()
            .expect("block present until drop")
            .slice(..bytes);
        let mut d = self.block().slice_mut(..bytes);
        stream.inner.memcpy_dtod(&s, &mut d)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_classes() {
        assert_eq!(size_class(0), 512);
        assert_eq!(size_class(1), 512);
        assert_eq!(size_class(513), 1024);
        assert_eq!(size_class(1 << 20), 1 << 20);
        assert_eq!(size_class((1 << 20) + 1), (1 << 20) + (64 << 10));
        assert_eq!(size_class(4 << 20), 4 << 20);
        assert_eq!(size_class((5 << 20) + 7), 6 << 20);
        assert_eq!(reuse_limit(512), 1024);
        assert_eq!(reuse_limit(1 << 20), 1 << 20);
        assert_eq!(
            reuse_limit((1 << 20) + (64 << 10)),
            2 * ((1 << 20) + (64 << 10))
        );
        assert_eq!(reuse_limit(4 << 20), 4 << 20);
        assert_eq!(reuse_limit(6 << 20), 12 << 20);
    }
}
