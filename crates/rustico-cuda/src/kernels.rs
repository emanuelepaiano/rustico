//! The kernels built by `build.rs` from `kernels/*.cu`: loading into a device and launching.
//!
//! Images are fatbins (cubin for each architecture in `CUDA_ARCHS` plus PTX of the newest) or,
//! when the crate was built without nvcc, sources compiled here by NVRTC for the device.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use cudarc::driver::{CudaFunction, CudaModule};
use cudarc::nvrtc::{CompileOptions, Ptx, compile_ptx_with_opts};

use crate::device::Device;
use crate::{CudaError, Result};

#[allow(dead_code, reason = "each build embeds only one kind of image")]
pub(crate) enum Image {
    Fatbin(&'static [u8]),
    Source(&'static str),
}

pub(crate) struct Module {
    pub name: &'static str,
    pub image: Image,
}

include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

/// How the kernels were built into this binary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KernelBuild {
    /// nvcc fatbins for these architectures (`86` = sm_86).
    Fatbin(Vec<u32>),
    /// Sources compiled at run time with NVRTC.
    Nvrtc,
}

pub fn kernel_build() -> KernelBuild {
    match MODULES.first().map(|m| &m.image) {
        Some(Image::Source(_)) => KernelBuild::Nvrtc,
        _ => KernelBuild::Fatbin(ARCHS.to_vec()),
    }
}

/// Every kernel module loaded on one device. Cheap to clone.
#[derive(Clone)]
pub struct Kernels {
    device: Device,
    modules: Arc<HashMap<&'static str, Arc<CudaModule>>>,
    functions: Arc<Mutex<HashMap<(&'static str, &'static str), CudaFunction>>>,
}

impl Kernels {
    pub fn load(device: &Device) -> Result<Self> {
        let (major, minor) = device.info().compute_capability;
        let cc = (major * 10 + minor) as u32;
        let mut modules = HashMap::new();
        for m in MODULES {
            let ptx = match m.image {
                Image::Fatbin(bytes) => {
                    if ARCHS.first().is_some_and(|&a| cc < a) {
                        return Err(CudaError::Kernel(format!(
                            "device sm_{cc} older than the built architectures {ARCHS:?} \
                             (rebuild with CUDA_ARCHS={cc})"
                        )));
                    }
                    Ptx::from_binary(bytes.to_vec())
                }
                Image::Source(src) => {
                    let opts = CompileOptions {
                        options: vec![
                            format!("--gpu-architecture=compute_{cc}"),
                            "-std=c++17".into(),
                        ],
                        name: Some(format!("{}.cu", m.name)),
                        ..Default::default()
                    };
                    compile_ptx_with_opts(src, opts)
                        .map_err(|e| CudaError::Kernel(format!("NVRTC on {}: {e:?}", m.name)))?
                }
            };
            let module = device
                .ctx()
                .load_module(ptx)
                .map_err(|e| CudaError::Kernel(format!("loading module {}: {e:?}", m.name)))?;
            modules.insert(m.name, module);
        }
        Ok(Self {
            device: device.clone(),
            modules: Arc::new(modules),
            functions: Arc::default(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The kernel `name` of module `module` (looked up once, then cached).
    pub(crate) fn function(
        &self,
        module: &'static str,
        name: &'static str,
    ) -> Result<CudaFunction> {
        let mut f = self.functions.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(k) = f.get(&(module, name)) {
            return Ok(k.clone());
        }
        let m = self
            .modules
            .get(module)
            .ok_or_else(|| CudaError::Kernel(format!("no kernel module {module}")))?;
        let k = m
            .load_function(name)
            .map_err(|e| CudaError::Kernel(format!("{module}::{name}: {e:?}")))?;
        f.insert((module, name), k.clone());
        Ok(k)
    }

    /// A 1-D launch over `n` elements: 256 threads per block, at most 8 blocks per SM (the
    /// kernels loop over the rest).
    pub(crate) fn grid_1d(&self, n: usize) -> cudarc::driver::LaunchConfig {
        let blocks = n
            .div_ceil(256)
            .clamp(1, 8 * self.device.info().sm_count.max(1) as usize);
        cudarc::driver::LaunchConfig {
            grid_dim: (blocks as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        }
    }
}
