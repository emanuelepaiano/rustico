//! Paged device rows (the KV cache, APP.md §6.1): a virtual address range reserved for the whole
//! context, physical pages mapped on demand as the sequence grows (CUDA virtual memory
//! management). The rows stay contiguous in the address space, so the kernels index them as one
//! array and a growing cache is never copied; the page table is the GPU's MMU. Logical blocks
//! are the indexer's (kpool tokens); a page (the allocation granularity, 2 MiB on sm_86) holds
//! many of them.
//!
//! The mapped pages are charged to the [`MemPool`] budget (`--vram-budget`).

use std::sync::{Arc, Mutex};

use cudarc::driver::CudaContext;
use cudarc::driver::sys::{self, CUdeviceptr, CUmemGenericAllocationHandle, CUresult};

use crate::{CudaError, Device, MemPool, Result};

fn check(r: CUresult, what: &str) -> Result<()> {
    if r == CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CudaError::Kernel(format!("{what}: {r:?}")))
    }
}

fn prop(ordinal: i32) -> sys::CUmemAllocationProp {
    // SAFETY: a plain C struct; all-zero is its documented default (no flags, no handle types).
    let mut p: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
    p.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = ordinal;
    p
}

/// Whether the device supports virtual memory management, and its page size.
pub(crate) fn page_size(device: &Device) -> Option<usize> {
    let ctx = device.ctx();
    ctx.bind_to_thread().ok()?;
    let attr = sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED;
    let ok = ctx.attribute(attr).ok()?;
    if ok == 0 {
        return None;
    }
    let p = prop(ctx.ordinal() as i32);
    let mut g = 0usize;
    // SAFETY: `p` is a valid allocation property for this device, `g` a valid out pointer.
    let r = unsafe {
        sys::cuMemGetAllocationGranularity(
            &mut g,
            &p,
            sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
        )
    };
    (r == CUresult::CUDA_SUCCESS && g > 0).then_some(g)
}

/// Statistics of the paged rows of a backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PagedStats {
    /// Bytes of address space reserved / of pages mapped / of rows written.
    pub reserved: usize,
    pub mapped: usize,
    pub used: usize,
    /// Most bytes mapped at once.
    pub peak_mapped: usize,
    /// Pages mapped since start-up.
    pub pages_mapped: u64,
}

/// A reserved range with its first `mapped` bytes backed by device pages.
pub(crate) struct PagedRows {
    ctx: Arc<CudaContext>,
    pool: MemPool,
    base: CUdeviceptr,
    reserved: usize,
    page: usize,
    handles: Vec<CUmemGenericAllocationHandle>,
    /// Bytes of rows in use (for the statistics).
    used: usize,
    stats: Arc<Mutex<PagedStats>>,
}

fn update(stats: &Mutex<PagedStats>, f: impl FnOnce(&mut PagedStats)) {
    f(&mut stats.lock().unwrap_or_else(|e| e.into_inner()));
}

impl PagedRows {
    /// Reserves `bytes` of address space (rounded up to pages), nothing mapped.
    pub(crate) fn reserve(
        pool: &MemPool,
        stats: &Arc<Mutex<PagedStats>>,
        page: usize,
        bytes: usize,
    ) -> Result<Self> {
        let ctx = pool.device().ctx().clone();
        ctx.bind_to_thread()?;
        let reserved = bytes.max(1).next_multiple_of(page);
        let mut base: CUdeviceptr = 0;
        // SAFETY: `base` is a valid out pointer; the alignment is the page size and no fixed
        // address is requested.
        check(
            unsafe { sys::cuMemAddressReserve(&mut base, reserved, page, 0, 0) },
            "cuMemAddressReserve",
        )?;
        update(stats, |s| s.reserved += reserved);
        Ok(Self {
            ctx,
            pool: pool.clone(),
            base,
            reserved,
            page,
            handles: Vec::new(),
            used: 0,
            stats: stats.clone(),
        })
    }

    pub(crate) fn dptr(&self) -> u64 {
        self.base
    }

    pub(crate) fn reserved(&self) -> usize {
        self.reserved
    }

    pub(crate) fn mapped(&self) -> usize {
        self.handles.len() * self.page
    }

    /// Records `bytes` of rows in use (statistics only).
    pub(crate) fn set_used(&mut self, bytes: usize) {
        let old = std::mem::replace(&mut self.used, bytes);
        update(&self.stats, |s| s.used = s.used + bytes - old);
    }

    /// Maps pages until the first `bytes` are backed; the rows already mapped keep their
    /// contents and address. Returns the pages mapped.
    pub(crate) fn ensure(&mut self, bytes: usize) -> Result<usize> {
        if bytes > self.reserved {
            return Err(CudaError::Size {
                need: bytes,
                have: self.reserved,
            });
        }
        let mut n = 0;
        while self.mapped() < bytes {
            self.pool.charge(self.page)?;
            let mut page = self.map_page();
            if page.is_err() {
                // The device may be full of the pool's cached blocks.
                self.pool.trim();
                page = self.map_page();
            }
            match page {
                Ok(()) => n += 1,
                Err(e) => {
                    self.pool.uncharge(self.page);
                    self.pool.note_short();
                    return Err(e);
                }
            }
        }
        Ok(n)
    }

    fn map_page(&mut self) -> Result<()> {
        self.ctx.bind_to_thread()?;
        let p = prop(self.ctx.ordinal() as i32);
        let mut h: CUmemGenericAllocationHandle = 0;
        // SAFETY: `p` describes device memory of this context's device, size a multiple of the
        // granularity.
        check(
            unsafe { sys::cuMemCreate(&mut h, self.page, &p, 0) },
            "cuMemCreate",
        )?;
        let at = self.base + self.mapped() as u64;
        // SAFETY: `at .. at + page` lies inside the reserved range and is not mapped yet (pages
        // are mapped in order); the handle holds `page` bytes.
        let r = unsafe { sys::cuMemMap(at, self.page, 0, h, 0) };
        if r != CUresult::CUDA_SUCCESS {
            // SAFETY: `h` was created above and is not mapped.
            unsafe { sys::cuMemRelease(h) };
            return check(r, "cuMemMap");
        }
        let desc = sys::CUmemAccessDesc {
            location: p.location,
            flags: sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        // SAFETY: the range was just mapped; one access descriptor.
        let r = unsafe { sys::cuMemSetAccess(at, self.page, &desc, 1) };
        if r != CUresult::CUDA_SUCCESS {
            // SAFETY: undoes the mapping above.
            unsafe {
                sys::cuMemUnmap(at, self.page);
                sys::cuMemRelease(h);
            }
            return check(r, "cuMemSetAccess");
        }
        self.handles.push(h);
        update(&self.stats, |s| {
            s.mapped += self.page;
            s.peak_mapped = s.peak_mapped.max(s.mapped);
            s.pages_mapped += 1;
        });
        Ok(())
    }
}

impl Drop for PagedRows {
    fn drop(&mut self) {
        // Queued kernels may still read the rows: wait before unmapping.
        if self.ctx.bind_to_thread().is_err() || self.ctx.synchronize().is_err() {
            return; // leaked rather than unmapped under running work
        }
        let mapped = self.mapped();
        // SAFETY: the context is idle; the range and the handles are this value's own and are
        // not used after the drop.
        unsafe {
            if mapped > 0 {
                sys::cuMemUnmap(self.base, mapped);
            }
            for &h in &self.handles {
                sys::cuMemRelease(h);
            }
            sys::cuMemAddressFree(self.base, self.reserved);
        }
        self.pool.uncharge(mapped);
        let (reserved, used) = (self.reserved, self.used);
        update(&self.stats, |s| {
            s.reserved -= reserved;
            s.mapped -= mapped;
            s.used -= used;
        });
    }
}
