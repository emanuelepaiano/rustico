//! Compute pipelines over storage buffers (push descriptors) and push constants.

use ash::vk;

use crate::device::VkDevice;
use crate::memory::Buffer;
use crate::{Result, VkError, spirv, vk as chk};

/// A compute shader with `n_buffers` storage buffers at bindings `0..n` and a push-constant block.
pub struct Pipeline {
    dev: VkDevice,
    name: String,
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipe: vk::Pipeline,
    n_buffers: usize,
    push_size: u32,
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        let _ = self.dev.flush();
        let d = &self.dev.inner.device;
        // SAFETY: submissions using the pipeline have completed (they wait on a fence).
        unsafe {
            d.destroy_pipeline(self.pipe, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_shader_module(self.module, None);
        }
    }
}

impl VkDevice {
    /// The shader `name` of `shaders/`; `subgroup` pins the subgroup size (Intel: 8, 16 or 32).
    pub fn pipeline(
        &self,
        name: &str,
        n_buffers: usize,
        push_size: u32,
        subgroup: Option<u32>,
    ) -> Result<Pipeline> {
        if !self.inner.info.push_descriptor {
            return Err(VkError::Other("VK_KHR_push_descriptor is required".into()));
        }
        let bytes = spirv(name).ok_or_else(|| VkError::NoShader(name.into()))?;
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let d = &self.inner.device;
        // SAFETY (all calls below): valid device; the create infos and what they point to
        // outlive each call.
        let module = chk(unsafe {
            d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
        })?;
        let binds: Vec<_> = (0..n_buffers as u32)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let sl = chk(unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                    .bindings(&binds),
                None,
            )
        })?;
        let range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(push_size.max(4))];
        let sls = [sl];
        let layout = chk(unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&sls)
                    .push_constant_ranges(&range),
                None,
            )
        })?;
        let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(subgroup.unwrap_or(0));
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        if subgroup.is_some() {
            stage = stage.push_next(&mut req);
        }
        let ci = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout)];
        let pipe = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) }
            .map_err(|(_, e)| VkError::Vk(format!("{e:?}")))?[0];
        Ok(Pipeline {
            dev: self.clone(),
            name: name.to_owned(),
            module,
            set_layout: sl,
            layout,
            pipe,
            n_buffers,
            push_size,
        })
    }
}

impl Pipeline {
    fn record(
        &self,
        cb: vk::CommandBuffer,
        buffers: &[&Buffer],
        push: &[u8],
        groups: [u32; 3],
        repeat: usize,
    ) -> Result<()> {
        if buffers.len() != self.n_buffers || push.len() as u32 != self.push_size {
            return Err(VkError::Other(format!(
                "pipeline takes {} buffers and {} push bytes, got {} and {}",
                self.n_buffers,
                self.push_size,
                buffers.len(),
                push.len()
            )));
        }
        let d = &self.dev.inner.device;
        let infos: Vec<_> = buffers
            .iter()
            .map(|b| {
                [vk::DescriptorBufferInfo::default()
                    .buffer(b.buf)
                    .range(vk::WHOLE_SIZE)]
            })
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        // SAFETY: `cb` is recording; the buffers live until the caller's wait.
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipe);
            self.dev.inner.push.cmd_push_descriptor_set(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &writes,
            );
            if !push.is_empty() {
                d.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
            let barrier = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::TRANSFER_READ
                        | vk::AccessFlags::TRANSFER_WRITE,
                )];
            for _ in 0..repeat {
                d.cmd_dispatch(cb, groups[0], groups[1], groups[2]);
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &barrier,
                    &[],
                    &[],
                );
            }
        }
        Ok(())
    }

    /// Runs the shader once and waits.
    pub fn dispatch(&self, buffers: &[&Buffer], push: &[u8], groups: [u32; 3]) -> Result<()> {
        if let (Some((qp, names)), true) = (
            &self.dev.inner.qpool,
            self.dev
                .inner
                .batching
                .load(std::sync::atomic::Ordering::SeqCst),
        ) {
            let d = &self.dev.inner.device;
            let mut err = None;
            self.dev.record_cmd(|cb| {
                let mut n = names.lock().unwrap_or_else(|e| e.into_inner());
                let i = 2 * n.len() as u32;
                n.push(format!("{} {:?}", self.name, groups));
                // SAFETY: `cb` is recording; indices are below the pool size (flush at 8192).
                unsafe {
                    d.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, *qp, i);
                }
                err = self.record(cb, buffers, push, groups, 1).err();
                // SAFETY: as above.
                unsafe {
                    d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *qp, i + 1);
                }
                if self.name.starts_with("matvec_")
                    && std::env::var_os("RUSTICO_VK_REPEAT").is_some()
                {
                    // the same dispatch again (inputs untouched): warm-cache time
                    let j = 2 * n.len() as u32;
                    n.push(format!("{} {:?} AGAIN", self.name, groups));
                    unsafe {
                        d.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, *qp, j);
                    }
                    let _ = self.record(cb, buffers, push, groups, 1);
                    unsafe {
                        d.cmd_write_timestamp(
                            cb,
                            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                            *qp,
                            j + 1,
                        );
                    }
                }
            })?;
            return err.map_or(Ok(()), Err);
        }
        if let Some(p) = &self.dev.inner.profile {
            // profiling: alone in a submission, GPU time from timestamps
            let t = self.time_inner(buffers, push, groups, 1)?;
            let mut m = p.lock().unwrap_or_else(|e| e.into_inner());
            let e = m.entry(self.name.clone()).or_default();
            e.0 += 1;
            e.1 += t;
            return Ok(());
        }
        let mut err = None;
        self.dev
            .record_cmd(|cb| err = self.record(cb, buffers, push, groups, 1).err())?;
        err.map_or(Ok(()), Err)
    }

    /// Seconds per dispatch over `iters` back-to-back dispatches (GPU timestamps); one warm-up
    /// batch first.
    pub fn time(
        &self,
        buffers: &[&Buffer],
        push: &[u8],
        groups: [u32; 3],
        iters: usize,
    ) -> Result<f64> {
        self.dispatch(buffers, push, groups)?;
        self.time_inner(buffers, push, groups, iters)
    }

    /// Like [`Self::time`] without the warm-up dispatch (the shader runs exactly `iters` times).
    pub fn time_inner(
        &self,
        buffers: &[&Buffer],
        push: &[u8],
        groups: [u32; 3],
        iters: usize,
    ) -> Result<f64> {
        let d = &self.dev.inner.device;
        // SAFETY: valid device; the pool is destroyed below after the results are read.
        let qp = chk(unsafe {
            d.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2),
                None,
            )
        })?;
        let mut err = None;
        let r = self.dev.submit_wait(|cb| {
            // SAFETY: `cb` is recording; queries 0 and 1 are written once each after the reset.
            unsafe {
                d.cmd_reset_query_pool(cb, qp, 0, 2);
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
            }
            err = self.record(cb, buffers, push, groups, iters).err();
            // SAFETY: as above.
            unsafe { d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1) };
        });
        let mut t = [0u64; 2];
        // SAFETY: both queries were written and the submission has completed.
        let g = unsafe {
            d.get_query_pool_results(
                qp,
                0,
                &mut t,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        };
        // SAFETY: the results were read.
        unsafe { d.destroy_query_pool(qp, None) };
        r?;
        if let Some(e) = err {
            return Err(e);
        }
        chk(g)?;
        Ok(
            (t[1].saturating_sub(t[0])) as f64 * self.dev.info().timestamp_ns as f64 * 1e-9
                / iters as f64,
        )
    }
}
