//! Host memory bandwidth micro-benchmark (M0).
//!
//! Measures multi-threaded sequential read bandwidth, the quantity that bounds
//! decode speed when cold MoE experts are computed on the CPU.

use std::hint::black_box;
use std::time::Instant;

/// Page backing used for the benchmark buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pages {
    /// Default 4 KiB pages (transparent huge pages not requested).
    Small,
    /// `madvise(MADV_HUGEPAGE)` before first touch.
    Huge,
}

/// Anonymous, page-aligned buffer allocated with `mmap`.
pub struct HostBuffer {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: the buffer is plain memory owned exclusively by this value.
unsafe impl Send for HostBuffer {}
// SAFETY: only shared reads happen through `&HostBuffer`.
unsafe impl Sync for HostBuffer {}

impl HostBuffer {
    /// Allocates `len` bytes (rounded up to 2 MiB) and touches every page.
    pub fn new(len: usize, pages: Pages) -> std::io::Result<Self> {
        let len = len.div_ceil(2 << 20) * (2 << 20);
        // SAFETY: anonymous private mapping with no address hint; result checked below.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        let advice = match pages {
            Pages::Small => libc::MADV_NOHUGEPAGE,
            Pages::Huge => libc::MADV_HUGEPAGE,
        };
        // SAFETY: `ptr..ptr+len` is the mapping created above.
        unsafe { libc::madvise(ptr, len, advice) };
        let buf = Self {
            ptr: ptr.cast(),
            len,
        };
        // SAFETY: the mapping is writable and exactly `len` bytes long.
        unsafe { std::ptr::write_bytes(buf.ptr, 1, len) };
        Ok(buf)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// A buffer of `pages` holding a copy of `src` (the tail up to 2 MiB stays filled with 1s).
    pub fn copy_of(src: &[u8], pages: Pages) -> std::io::Result<Self> {
        let mut b = Self::new(src.len().max(1), pages)?;
        b.as_mut_bytes()[..src.len()].copy_from_slice(src);
        Ok(b)
    }

    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: the mapping holds `len` initialized bytes and lives as long as `self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_bytes(&mut self) -> &mut [u8] {
        // SAFETY: as `as_bytes`, and `&mut self` makes the access exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// Locks the pages in RAM (`mlock`): they are never swapped out.
    pub fn lock(&self) -> std::io::Result<()> {
        // SAFETY: the range is this live mapping.
        if unsafe { libc::mlock(self.ptr.cast(), self.len) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }

    fn as_u64(&self) -> &[u64] {
        // SAFETY: mapping is 2 MiB aligned, initialized, and lives as long as `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.cast(), self.len / 8) }
    }
}

impl Drop for HostBuffer {
    fn drop(&mut self) {
        // SAFETY: unmapping the region created in `new`.
        unsafe { libc::munmap(self.ptr.cast(), self.len) };
    }
}

fn sum_scalar(data: &[u64]) -> u64 {
    let mut acc = [0u64; 8];
    for c in data.chunks_exact(8) {
        for i in 0..8 {
            acc[i] = acc[i].wrapping_add(c[i]);
        }
    }
    acc.iter().fold(0, |a, b| a.wrapping_add(*b))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sum_avx2(data: &[u64]) -> u64 {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();
    let chunks = data.chunks_exact(16);
    for c in chunks {
        let p = c.as_ptr().cast::<__m256i>();
        // SAFETY: each chunk holds 16 u64 = 4 x 256-bit lanes; unaligned loads are allowed.
        unsafe {
            a0 = _mm256_add_epi64(a0, _mm256_loadu_si256(p));
            a1 = _mm256_add_epi64(a1, _mm256_loadu_si256(p.add(1)));
            a2 = _mm256_add_epi64(a2, _mm256_loadu_si256(p.add(2)));
            a3 = _mm256_add_epi64(a3, _mm256_loadu_si256(p.add(3)));
        }
    }
    let s = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
    let mut out = [0u64; 4];
    // SAFETY: `out` is 32 bytes.
    unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), s) };
    out.iter().fold(0, |a, b| a.wrapping_add(*b))
}

fn sum(data: &[u64]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability checked at runtime.
        return unsafe { sum_avx2(data) };
    }
    sum_scalar(data)
}

/// Reads the whole buffer `iters` times with `threads` threads; returns GB/s (1e9 bytes).
/// The best of `iters` passes is reported, as in STREAM.
pub fn read_bandwidth(buf: &HostBuffer, threads: usize, iters: usize) -> f64 {
    read_bandwidth_range(buf, 0, buf.len(), threads, iters)
}

/// Like [`read_bandwidth`] but only over `buf[offset..offset + len]` (bytes, 128-byte aligned).
pub fn read_bandwidth_range(
    buf: &HostBuffer,
    offset: usize,
    len: usize,
    threads: usize,
    iters: usize,
) -> f64 {
    let data = &buf.as_u64()[offset / 8..(offset + len) / 8];
    let per = (data.len() / threads) / 16 * 16;
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let t0 = Instant::now();
        std::thread::scope(|s| {
            for t in 0..threads {
                let part = &data[t * per..(t + 1) * per];
                s.spawn(move || black_box(sum(part)));
            }
        });
        best = best.min(t0.elapsed().as_secs_f64());
    }
    (per * threads * 8) as f64 / best / 1e9
}
