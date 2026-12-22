//! Instance, physical device selection and logical device.

use std::ffi::{CStr, c_char};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use ash::{Entry, Instance, khr, vk};

use crate::{Result, VkError, vk as chk};

/// A shape of the device's cooperative matrix units (`VK_KHR_cooperative_matrix`): XMX on Intel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoopMatrixShape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    /// Component types as Vulkan names them (`FLOAT16`, `SINT8`, …).
    pub a: String,
    pub b: String,
    pub c: String,
    pub result: String,
}

/// What a device offers (for the planner, the shader variants and `rustico hw`).
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub index: usize,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub discrete: bool,
    pub driver: String,
    pub api_version: (u32, u32, u32),
    /// Largest device-local heap.
    pub vram_bytes: u64,
    /// Device-local memory the CPU can map (resizable BAR): uploads need no staging.
    pub host_visible_vram: bool,
    pub max_alloc: u64,
    pub max_storage_range: u64,
    pub max_workgroup_size: u32,
    pub max_shared_bytes: u32,
    pub subgroup_size: u32,
    pub subgroup_size_range: Option<(u32, u32)>,
    pub subgroup_ops: Vec<&'static str>,
    pub fp16: bool,
    pub int8: bool,
    pub storage_8bit: bool,
    pub storage_16bit: bool,
    pub int_dot: bool,
    pub coop_matrix: Vec<CoopMatrixShape>,
    pub push_descriptor: bool,
    pub timestamp_ns: f32,
}

#[allow(dead_code, reason = "kept alive for the instance; used by later steps")]
pub(crate) struct Inner {
    pub entry: Entry,
    pub instance: Instance,
    pub phys: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: Mutex<vk::Queue>,
    /// Command buffer being recorded (and its command count) while batching.
    pub batch: Mutex<Option<(vk::CommandBuffer, usize)>>,
    /// Batches submitted by [`VkDevice::kick`] and not waited for yet.
    inflight: Mutex<Vec<(vk::CommandBuffer, vk::Fence)>>,
    pub batching: AtomicBool,
    /// Counters: submissions, recorded commands, nanoseconds waiting for the GPU.
    pub stats: [std::sync::atomic::AtomicU64; 3],
    /// `RUSTICO_VK_PROFILE`: wall time per shader, each dispatch submitted alone.
    pub profile: Option<Mutex<std::collections::HashMap<String, (u64, f64)>>>,
    /// `RUSTICO_VK_PROFILE=batch`: timestamps around every dispatch of a batch (pool, names).
    pub qpool: Option<(vk::QueryPool, Mutex<Vec<String>>)>,
    pub qfam: u32,
    pub pool: vk::CommandPool,
    pub mem: vk::PhysicalDeviceMemoryProperties,
    pub push: khr::push_descriptor::Device,
    pub info: DeviceInfo,
}

impl Drop for Inner {
    fn drop(&mut self) {
        // SAFETY: the last handle to the device is going away; no work is in flight because
        // every submission waits for its fence before returning.
        unsafe {
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// A logical Vulkan device with one compute queue. Cheap to clone.
#[derive(Clone)]
pub struct VkDevice {
    pub(crate) inner: Arc<Inner>,
}

fn cstr(s: &[c_char]) -> String {
    // SAFETY: Vulkan fills these fixed arrays with NUL-terminated strings.
    unsafe { CStr::from_ptr(s.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn instance() -> Result<(Entry, Instance)> {
    // SAFETY: loads the system Vulkan loader; no Vulkan call has been made yet.
    let entry =
        unsafe { Entry::load() }.map_err(|e| VkError::Other(format!("Vulkan loader: {e}")))?;
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
    let ci = vk::InstanceCreateInfo::default().application_info(&app);
    // SAFETY: `ci` and `app` outlive the call.
    let inst = chk(unsafe { entry.create_instance(&ci, None) })?;
    Ok((entry, inst))
}

fn coop_name(t: vk::ComponentTypeKHR) -> String {
    format!("{t:?}")
}

fn describe(
    entry: &Entry,
    inst: &Instance,
    pd: vk::PhysicalDevice,
    index: usize,
) -> Result<DeviceInfo> {
    let mut drv = vk::PhysicalDeviceDriverProperties::default();
    let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
    let mut ssc = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut drv)
        .push_next(&mut sub)
        .push_next(&mut ssc);
    // SAFETY: `pd` came from this instance; the chained structs live through the call.
    unsafe { inst.get_physical_device_properties2(pd, &mut p2) };
    let p = p2.properties;
    let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut f11)
        .push_next(&mut f12)
        .push_next(&mut f13);
    // SAFETY: as above.
    unsafe { inst.get_physical_device_features2(pd, &mut f2) };
    // SAFETY: as above.
    let exts = chk(unsafe { inst.enumerate_device_extension_properties(pd) })?;
    let has = |n: &CStr| {
        exts.iter()
            .any(|e| cstr(&e.extension_name) == n.to_string_lossy())
    };
    let coop = if has(khr::cooperative_matrix::NAME) {
        let ci = khr::cooperative_matrix::Instance::new(entry, inst);
        // SAFETY: the extension is advertised by this device.
        unsafe { ci.get_physical_device_cooperative_matrix_properties(pd) }
            .unwrap_or_default()
            .into_iter()
            .filter(|c| c.scope == vk::ScopeKHR::SUBGROUP)
            .map(|c| CoopMatrixShape {
                m: c.m_size,
                n: c.n_size,
                k: c.k_size,
                a: coop_name(c.a_type),
                b: coop_name(c.b_type),
                c: coop_name(c.c_type),
                result: coop_name(c.result_type),
            })
            .collect()
    } else {
        Vec::new()
    };
    // SAFETY: as above.
    let mem = unsafe { inst.get_physical_device_memory_properties(pd) };
    let heaps = &mem.memory_heaps[..mem.memory_heap_count as usize];
    let vram_bytes = heaps
        .iter()
        .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|h| h.size)
        .max()
        .unwrap_or(0);
    let types = &mem.memory_types[..mem.memory_type_count as usize];
    let want = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE;
    let host_visible_vram = types.iter().any(|t| {
        t.property_flags.contains(want)
            && heaps[t.heap_index as usize].size >= vram_bytes / 2
            && vram_bytes > 1 << 30
    });
    let mut m = Vec::new();
    for (f, n) in [
        (vk::SubgroupFeatureFlags::BASIC, "basic"),
        (vk::SubgroupFeatureFlags::VOTE, "vote"),
        (vk::SubgroupFeatureFlags::ARITHMETIC, "arithmetic"),
        (vk::SubgroupFeatureFlags::BALLOT, "ballot"),
        (vk::SubgroupFeatureFlags::SHUFFLE, "shuffle"),
        (
            vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE,
            "shuffle_relative",
        ),
        (vk::SubgroupFeatureFlags::CLUSTERED, "clustered"),
    ] {
        if sub.supported_operations.contains(f) {
            m.push(n);
        }
    }
    let v = p.api_version;
    Ok(DeviceInfo {
        index,
        name: cstr(&p.device_name),
        vendor_id: p.vendor_id,
        device_id: p.device_id,
        discrete: p.device_type == vk::PhysicalDeviceType::DISCRETE_GPU,
        driver: format!("{} {}", cstr(&drv.driver_name), cstr(&drv.driver_info)),
        api_version: (
            vk::api_version_major(v),
            vk::api_version_minor(v),
            vk::api_version_patch(v),
        ),
        vram_bytes,
        host_visible_vram,
        max_alloc: 1 << 30,
        max_storage_range: p.limits.max_storage_buffer_range as u64,
        max_workgroup_size: p.limits.max_compute_work_group_invocations,
        max_shared_bytes: p.limits.max_compute_shared_memory_size,
        subgroup_size: sub.subgroup_size,
        subgroup_size_range: (f13.subgroup_size_control == vk::TRUE)
            .then_some((ssc.min_subgroup_size, ssc.max_subgroup_size)),
        subgroup_ops: m,
        fp16: f12.shader_float16 == vk::TRUE,
        int8: f12.shader_int8 == vk::TRUE,
        storage_8bit: f12.storage_buffer8_bit_access == vk::TRUE,
        storage_16bit: f11.storage_buffer16_bit_access == vk::TRUE,
        int_dot: f13.shader_integer_dot_product == vk::TRUE,
        coop_matrix: coop,
        push_descriptor: has(khr::push_descriptor::NAME),
        timestamp_ns: p.limits.timestamp_period,
    })
}

/// Every Vulkan device the loader sees (software rasterizers included), in loader order.
pub fn enumerate() -> Result<Vec<DeviceInfo>> {
    let (entry, inst) = instance()?;
    // SAFETY: `inst` is a live instance.
    let pds = chk(unsafe { inst.enumerate_physical_devices() })?;
    let out = pds
        .iter()
        .enumerate()
        .map(|(i, &pd)| describe(&entry, &inst, pd, i))
        .collect::<Result<Vec<_>>>();
    // SAFETY: nothing created from `inst` is alive.
    unsafe { inst.destroy_instance(None) };
    out
}

impl VkDevice {
    /// The device at `index` of [`enumerate`].
    pub fn open(index: usize) -> Result<Self> {
        let (entry, inst) = instance()?;
        // SAFETY: `inst` is a live instance.
        let pds = chk(unsafe { inst.enumerate_physical_devices() })?;
        let Some(&pd) = pds.get(index) else {
            // SAFETY: nothing created from `inst` is alive.
            unsafe { inst.destroy_instance(None) };
            return Err(VkError::NoDevice(index));
        };
        let info = describe(&entry, &inst, pd, index)?;
        // SAFETY: as in `describe`.
        let qs = unsafe { inst.get_physical_device_queue_family_properties(pd) };
        // Prefer a compute family without graphics (async compute), else any compute one.
        let qfam = qs
            .iter()
            .position(|q| {
                q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                    && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
            })
            .or_else(|| {
                qs.iter()
                    .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            })
            .ok_or_else(|| VkError::Other("no compute queue".into()))? as u32;
        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qfam)
            .queue_priorities(&prio)];
        // Everything the device supports of the features the shaders use.
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13);
        let has_coop = !info.coop_matrix.is_empty();
        if has_coop {
            f2 = f2.push_next(&mut coop);
        }
        // SAFETY: as above.
        unsafe { inst.get_physical_device_features2(pd, &mut f2) };
        f2.features.robust_buffer_access = vk::FALSE;
        let mut exts: Vec<*const c_char> = Vec::new();
        if info.push_descriptor {
            exts.push(khr::push_descriptor::NAME.as_ptr());
        }
        if has_coop {
            exts.push(khr::cooperative_matrix::NAME.as_ptr());
        }
        let dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qci)
            .enabled_extension_names(&exts)
            .push_next(&mut f2);
        // SAFETY: the create info and everything it points to live through the call.
        let device = match chk(unsafe { inst.create_device(pd, &dci, None) }) {
            Ok(d) => d,
            Err(e) => {
                // SAFETY: nothing else created from `inst`.
                unsafe { inst.destroy_instance(None) };
                return Err(e);
            }
        };
        // SAFETY: `qfam` has one queue (index 0) as requested above.
        let queue = unsafe { device.get_device_queue(qfam, 0) };
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .queue_family_index(qfam)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: valid device and create info.
        let pool = chk(unsafe { device.create_command_pool(&pool_ci, None) })?;
        // SAFETY: as above.
        let mem = unsafe { inst.get_physical_device_memory_properties(pd) };
        let push = khr::push_descriptor::Device::new(&inst, &device);
        let batch_profile = std::env::var("RUSTICO_VK_PROFILE").is_ok_and(|v| v == "batch");
        let qpool = if batch_profile {
            // SAFETY: valid device; destroyed with the device (leaked at exit, profiling only).
            let qp = chk(unsafe {
                device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(16384),
                    None,
                )
            })?;
            Some((qp, Mutex::new(Vec::new())))
        } else {
            None
        };
        Ok(Self {
            inner: Arc::new(Inner {
                entry,
                instance: inst,
                phys: pd,
                device,
                queue: Mutex::new(queue),
                batch: Mutex::new(None),
                inflight: Mutex::new(Vec::new()),
                batching: AtomicBool::new(false),
                stats: Default::default(),
                profile: std::env::var_os("RUSTICO_VK_PROFILE")
                    .map(|_| Mutex::new(Default::default())),
                qpool,
                qfam,
                pool,
                mem,
                push,
                info,
            }),
        })
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.inner.info
    }

    /// Batching mode: dispatches and copies are recorded into one command buffer that is submitted
    /// when something needs their results ([`Self::flush`], reads, writes, dropped buffers) instead
    /// of one submission and fence wait per dispatch.
    pub fn set_batching(&self, on: bool) -> Result<()> {
        if !on {
            self.flush()?;
        }
        self.inner.batching.store(on, Ordering::SeqCst);
        Ok(())
    }

    /// Submits the recorded commands without waiting, so the device works while the host does;
    /// the next [`Self::flush`] waits for them.
    pub fn kick(&self) -> Result<()> {
        // the profiling timestamps are read batch by batch
        if self.inner.qpool.is_some() {
            return Ok(());
        }
        let pending = self
            .inner
            .batch
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let Some((cb, cmds)) = pending else {
            return Ok(());
        };
        let d = &self.inner.device;
        let q = self.inner.queue.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `cb` is a recording primary buffer of our pool; it and the fence are kept in
        // `inflight` until `flush` has waited for the fence.
        unsafe {
            chk(d.end_command_buffer(cb))?;
            let fence = chk(d.create_fence(&vk::FenceCreateInfo::default(), None))?;
            let cbs = [cb];
            let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
            chk(d.queue_submit(*q, &si, fence))?;
            self.inner
                .inflight
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((cb, fence));
        }
        let st = &self.inner.stats;
        st[0].fetch_add(1, Ordering::Relaxed);
        st[1].fetch_add(cmds as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Waits for the batches [`Self::kick`] submitted.
    fn wait_inflight(&self) -> Result<()> {
        let inflight = std::mem::take(
            &mut *self
                .inner
                .inflight
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        );
        let d = &self.inner.device;
        let _q = self.inner.queue.lock().unwrap_or_else(|e| e.into_inner());
        let mut result = Ok(());
        for (cb, fence) in inflight {
            // SAFETY: the fence belongs to the submission of `cb`; both are freed once, after
            // the wait, under the queue lock that serializes the pool.
            unsafe {
                if result.is_ok() {
                    result = chk(d.wait_for_fences(&[fence], true, u64::MAX));
                }
                d.destroy_fence(fence, None);
                d.free_command_buffers(self.inner.pool, &[cb]);
            }
        }
        result
    }

    /// Submits the recorded commands and waits for them and for the kicked ones.
    pub fn flush(&self) -> Result<()> {
        let pending = self
            .inner
            .batch
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let Some((cb, cmds)) = pending else {
            return self.wait_inflight();
        };
        let t0 = std::time::Instant::now();
        let d = &self.inner.device;
        let q = self.inner.queue.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `cb` is a recording primary buffer of our pool; the fence is waited before it is freed.
        unsafe {
            chk(d.end_command_buffer(cb))?;
            let fence = chk(d.create_fence(&vk::FenceCreateInfo::default(), None))?;
            let cbs = [cb];
            let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
            let r = chk(d.queue_submit(*q, &si, fence))
                .and_then(|_| chk(d.wait_for_fences(&[fence], true, u64::MAX)));
            d.destroy_fence(fence, None);
            d.free_command_buffers(self.inner.pool, &cbs);
            if let (Some((qp, names)), Some(prof)) = (&self.inner.qpool, &self.inner.profile) {
                let mut names = names.lock().unwrap_or_else(|e| e.into_inner());
                let mut t = vec![0u64; 2 * names.len()];
                if !t.is_empty()
                    && d.get_query_pool_results(
                        *qp,
                        0,
                        &mut t,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                    )
                    .is_ok()
                {
                    let mut m = prof.lock().unwrap_or_else(|e| e.into_inner());
                    for (i, n) in names.iter().enumerate() {
                        let e = m.entry(n.clone()).or_default();
                        e.0 += 1;
                        e.1 += t[2 * i + 1].saturating_sub(t[2 * i]) as f64
                            * self.inner.info.timestamp_ns as f64
                            * 1e-9;
                    }
                }
                names.clear();
            }
            let st = &self.inner.stats;
            st[0].fetch_add(1, Ordering::Relaxed);
            st[1].fetch_add(cmds as u64, Ordering::Relaxed);
            st[2].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            drop(q);
            r.and(self.wait_inflight())
        }
    }

    /// The per-shader profile (name, dispatches, seconds), slowest first; empty unless
    /// `RUSTICO_VK_PROFILE` is set.
    pub fn profile(&self) -> Vec<(String, u64, f64)> {
        let Some(p) = &self.inner.profile else {
            return Vec::new();
        };
        let mut v: Vec<_> = p
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|(k, (n, t))| (k.clone(), *n, *t))
            .collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        v
    }

    /// (batched submissions, recorded commands, seconds spent submitting and waiting).
    pub fn stats(&self) -> (u64, u64, f64) {
        let s = &self.inner.stats;
        (
            s[0].load(Ordering::Relaxed),
            s[1].load(Ordering::Relaxed),
            s[2].load(Ordering::Relaxed) as f64 * 1e-9,
        )
    }

    /// Records `f` into the current batch (starting one), or runs it as a single submission
    /// when not batching.
    pub(crate) fn record_cmd(&self, f: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        if !self.inner.batching.load(Ordering::SeqCst) {
            return self.submit_wait(f);
        }
        let full = {
            let mut b = self.inner.batch.lock().unwrap_or_else(|e| e.into_inner());
            if b.is_none() {
                let d = &self.inner.device;
                let ai = vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.inner.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                let _q = self.inner.queue.lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: valid pool; the queue lock serializes pool use.
                let cb = chk(unsafe { d.allocate_command_buffers(&ai) })?[0];
                // SAFETY: `cb` is a fresh primary buffer.
                chk(unsafe {
                    d.begin_command_buffer(
                        cb,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                })?;
                if let Some((qp, names)) = &self.inner.qpool {
                    names.lock().unwrap_or_else(|e| e.into_inner()).clear();
                    // SAFETY: `cb` is recording and outside a render pass.
                    unsafe { d.cmd_reset_query_pool(cb, *qp, 0, 16384) };
                }
                *b = Some((cb, 0));
            }
            let (cb, n) = b.as_mut().expect("batch");
            f(*cb);
            *n += 1;
            *n >= 8192
        };
        if full { self.flush() } else { Ok(()) }
    }

    /// Records `f` into a one-time command buffer, submits it and waits.
    pub(crate) fn submit_wait(&self, f: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        self.flush()?;
        let d = &self.inner.device;
        let ai = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.inner.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: the pool is externally synchronized by the queue lock held below only for
        // the submit; allocation/recording of a private buffer from one pool at a time is
        // guarded by `queue` too (taken first).
        let q = self.inner.queue.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: valid pool and info.
        let cb = chk(unsafe { d.allocate_command_buffers(&ai) })?[0];
        // SAFETY: `cb` is a fresh primary buffer in the initial state.
        chk(unsafe {
            d.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        })?;
        f(cb);
        // SAFETY: recording is complete; the fence is waited before the buffer is freed.
        unsafe {
            chk(d.end_command_buffer(cb))?;
            let fence = chk(d.create_fence(&vk::FenceCreateInfo::default(), None))?;
            let cbs = [cb];
            let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
            let r = chk(d.queue_submit(*q, &si, fence))
                .and_then(|_| chk(d.wait_for_fences(&[fence], true, u64::MAX)));
            d.destroy_fence(fence, None);
            d.free_command_buffers(self.inner.pool, &cbs);
            r
        }
    }
}
