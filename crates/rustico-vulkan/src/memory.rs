//! Buffers: device-local storage, host staging, uploads and downloads.

use ash::vk;

use crate::device::VkDevice;
use crate::{Result, VkError, vk as chk};

/// A storage buffer. Dropped buffers free their memory.
pub struct Buffer {
    pub(crate) dev: VkDevice,
    pub(crate) buf: vk::Buffer,
    mem: vk::DeviceMemory,
    size: u64,
    /// Mapped pointer for host-visible buffers.
    ptr: Option<*mut u8>,
}

// SAFETY: the mapped pointer is only used through `&self` methods that copy bytes, and Vulkan
// buffers may be used from any thread.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Drop for Buffer {
    fn drop(&mut self) {
        // pending commands may still use the buffer
        let _ = self.dev.flush();
        let d = &self.dev.inner.device;
        // SAFETY: every submission using the buffer has completed (they wait on a fence).
        unsafe {
            if self.ptr.is_some() {
                d.unmap_memory(self.mem);
            }
            d.destroy_buffer(self.buf, None);
            d.free_memory(self.mem, None);
        }
    }
}

const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);

impl VkDevice {
    fn buffer_with(
        &self,
        size: u64,
        want: &[vk::MemoryPropertyFlags],
        what: &'static str,
    ) -> Result<Buffer> {
        let d = &self.inner.device;
        let ci = vk::BufferCreateInfo::default()
            .size(size.max(4))
            .usage(USAGE)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: valid device and create info.
        let buf = chk(unsafe { d.create_buffer(&ci, None) })?;
        // SAFETY: `buf` was just created.
        let req = unsafe { d.get_buffer_memory_requirements(buf) };
        let mem = &self.inner.mem;
        let ty = want.iter().find_map(|&flags| {
            (0..mem.memory_type_count).find(|&i| {
                req.memory_type_bits & (1 << i) != 0
                    && mem.memory_types[i as usize].property_flags.contains(flags)
            })
        });
        let Some(ty) = ty else {
            // SAFETY: `buf` is unused.
            unsafe { d.destroy_buffer(buf, None) };
            return Err(VkError::NoMemory(what));
        };
        let ai = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(ty);
        // SAFETY: valid device and info.
        let m = match chk(unsafe { d.allocate_memory(&ai, None) }) {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: `buf` is unused.
                unsafe { d.destroy_buffer(buf, None) };
                return Err(e);
            }
        };
        // SAFETY: the memory is at least `req.size` bytes and `buf` is unbound.
        chk(unsafe { d.bind_buffer_memory(buf, m, 0) })?;
        let visible = mem.memory_types[ty as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        let ptr = if visible {
            // SAFETY: host-visible memory, mapped once for its whole life.
            Some(
                chk(unsafe { d.map_memory(m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) })?
                    as *mut u8,
            )
        } else {
            None
        };
        Ok(Buffer {
            dev: self.clone(),
            buf,
            mem: m,
            size,
            ptr,
        })
    }

    /// Device-local memory (the fast one).
    pub fn alloc_device(&self, size: u64) -> Result<Buffer> {
        self.buffer_with(
            size,
            &[vk::MemoryPropertyFlags::DEVICE_LOCAL],
            "device-local",
        )
    }

    /// Host-visible, coherent memory for staging (cached when available).
    pub fn alloc_host(&self, size: u64) -> Result<Buffer> {
        use vk::MemoryPropertyFlags as F;
        self.buffer_with(
            size,
            &[
                F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED,
                F::HOST_VISIBLE | F::HOST_COHERENT,
            ],
            "host-visible",
        )
    }

    /// Copies `data` into a host-visible buffer without waiting for pending GPU work: the caller
    /// guarantees the region is not in use by commands still recorded.
    pub fn write_mapped(&self, dst: &Buffer, offset: u64, data: &[u8]) -> Result<()> {
        match dst.ptr {
            Some(p) if offset + data.len() as u64 <= dst.size => {
                // SAFETY: the mapping covers the buffer; bounds checked above.
                unsafe {
                    std::ptr::copy_nonoverlapping(data.as_ptr(), p.add(offset as usize), data.len())
                };
                Ok(())
            }
            _ => Err(VkError::Other(
                "write_mapped: not a mapped buffer or out of range".into(),
            )),
        }
    }

    /// Copies `data` to `dst` at `offset`.
    pub fn write(&self, dst: &Buffer, offset: u64, data: &[u8]) -> Result<()> {
        if offset + data.len() as u64 > dst.size {
            return Err(VkError::Other("write past the end of the buffer".into()));
        }
        self.flush()?;
        if let Some(p) = dst.ptr {
            // SAFETY: the mapping covers the buffer; bounds checked above.
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), p.add(offset as usize), data.len())
            };
            return Ok(());
        }
        const CHUNK: usize = 64 << 20;
        let stage = self.alloc_host(data.len().min(CHUNK) as u64)?;
        for (i, part) in data.chunks(CHUNK).enumerate() {
            self.write(&stage, 0, part)?;
            let off = offset + (i * CHUNK) as u64;
            self.copy(&stage, 0, dst, off, part.len() as u64)?;
        }
        Ok(())
    }

    /// Records a small write of `data` (offset and length multiples of 4) into the current
    /// batch: the bytes travel in the command buffer, so nothing is waited for.
    pub(crate) fn update(&self, dst: &Buffer, offset: u64, data: &[u8]) -> Result<()> {
        if offset + data.len() as u64 > dst.size || offset % 4 != 0 || data.len() % 4 != 0 {
            return Err(VkError::Other("unaligned or out of range update".into()));
        }
        let d = &self.inner.device;
        for (i, part) in data.chunks(65536).enumerate() {
            self.record_cmd(|cb| {
                // SAFETY: `cb` is recording and copies `part` (at most 64 KiB, aligned as
                // checked above) now; the buffer flushes the batch before it is destroyed.
                unsafe {
                    d.cmd_update_buffer(cb, dst.buf, offset + (i * 65536) as u64, part);
                    let barrier = [vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(
                            vk::AccessFlags::SHADER_READ
                                | vk::AccessFlags::SHADER_WRITE
                                | vk::AccessFlags::TRANSFER_READ
                                | vk::AccessFlags::TRANSFER_WRITE,
                        )];
                    d.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &barrier,
                        &[],
                        &[],
                    );
                }
            })?;
        }
        Ok(())
    }

    /// Copies `out.len()` bytes from `src` at `offset`.
    pub fn read(&self, src: &Buffer, offset: u64, out: &mut [u8]) -> Result<()> {
        if offset + out.len() as u64 > src.size {
            return Err(VkError::Other("read past the end of the buffer".into()));
        }
        self.flush()?;
        if let Some(p) = src.ptr {
            // SAFETY: as in `write`. (Coherent memory; the caller's submissions have completed.)
            unsafe {
                std::ptr::copy_nonoverlapping(p.add(offset as usize), out.as_mut_ptr(), out.len())
            };
            return Ok(());
        }
        const CHUNK: usize = 64 << 20;
        let stage = self.alloc_host(out.len().min(CHUNK) as u64)?;
        for (i, part) in out.chunks_mut(CHUNK).enumerate() {
            self.copy(
                src,
                offset + (i * CHUNK) as u64,
                &stage,
                0,
                part.len() as u64,
            )?;
            self.read(&stage, 0, part)?;
        }
        Ok(())
    }

    /// Buffer-to-buffer copy, waiting for completion.
    pub fn copy(&self, src: &Buffer, so: u64, dst: &Buffer, dof: u64, n: u64) -> Result<()> {
        let region = [vk::BufferCopy::default()
            .src_offset(so)
            .dst_offset(dof)
            .size(n)];
        let d = &self.inner.device;
        self.record_cmd(|cb| {
            // SAFETY: `cb` is recording; the buffers flush the batch before they are destroyed.
            unsafe {
                d.cmd_copy_buffer(cb, src.buf, dst.buf, &region);
                let barrier = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE
                            | vk::AccessFlags::TRANSFER_READ
                            | vk::AccessFlags::TRANSFER_WRITE,
                    )];
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &barrier,
                    &[],
                    &[],
                );
            }
        })
    }
}

impl Buffer {
    pub fn size(&self) -> u64 {
        self.size
    }
}
