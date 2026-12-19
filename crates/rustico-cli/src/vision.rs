//! The image encoder of `describe` and the server: the vision tower on the GPU when there is one
//! (streaming the weights from the file, ~1 s for a photo), else, or when the GPU runs out of
//! memory, the CPU reference encoder (~12 s, 1.8 GB of RAM, loaded on first use).

use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
#[cfg(any(feature = "cuda", feature = "sycl"))]
use rustico_gguf::GgmlType;
use rustico_gguf::GgufFile;
#[cfg(any(feature = "cuda", feature = "sycl"))]
use rustico_vision::InputPrep;
use rustico_vision::{Preprocessor, VisionConfig, VisionEncoder};

pub struct EncodedImage {
    pub gh: usize,
    pub gw: usize,
    pub embeds: Vec<f32>,
}

#[cfg(any(feature = "cuda", feature = "sycl"))]
struct FileWeights(Arc<GgufFile>);

#[cfg(feature = "cuda")]
impl rustico_cuda::VitWeights for FileWeights {
    fn tensor(&self, name: &str) -> Option<(rustico_cuda::VitDType, &[u8])> {
        use rustico_cuda::VitDType;
        let t = self.0.header.tensor(name)?;
        let ty = match t.ty {
            GgmlType::F32 => VitDType::F32,
            GgmlType::F16 => VitDType::F16,
            GgmlType::BF16 => VitDType::BF16,
            _ => return None,
        };
        Some((ty, self.0.tensor_data(t)))
    }
}

#[cfg(feature = "sycl")]
impl rustico_sycl::VitWeights for FileWeights {
    fn tensor(&self, name: &str) -> Option<(rustico_sycl::VitDType, &[u8])> {
        use rustico_sycl::VitDType;
        let t = self.0.header.tensor(name)?;
        let ty = match t.ty {
            GgmlType::F32 => VitDType::F32,
            GgmlType::F16 => VitDType::F16,
            GgmlType::BF16 => VitDType::BF16,
            _ => return None,
        };
        Some((ty, self.0.tensor_data(t)))
    }
}

/// The tower on an Intel device (SYCL).
#[cfg(feature = "sycl")]
struct SyclGpu {
    prep: InputPrep,
    dev: rustico_sycl::VitSycl,
    weights: FileWeights,
    spec: rustico_sycl::VitSpec,
}

#[cfg(feature = "cuda")]
struct Gpu {
    prep: InputPrep,
    gpu: rustico_cuda::VitGpu,
    weights: FileWeights,
    spec: rustico_cuda::VitSpec,
}

pub struct ImageTower {
    cfg: VisionConfig,
    file: Arc<GgufFile>,
    #[cfg(feature = "cuda")]
    gpu: Option<Mutex<Gpu>>,
    #[cfg(feature = "sycl")]
    sycl: Option<Mutex<SyclGpu>>,
    #[cfg(feature = "sycl")]
    sycl_index: usize,
    cpu: Mutex<Option<VisionEncoder>>,
}

/// Free device memory below which the SYCL tower gives its weights back after each image.
#[cfg(feature = "sycl")]
const MIN_FREE_KEEP: u64 = 4 << 30;

/// Most device memory the tower may take (activations of a large photo plus weight tiles).
#[cfg(feature = "cuda")]
const VRAM_BUDGET: usize = 1 << 30;

impl ImageTower {
    /// `use_gpu`: try the GPU first.
    /// `sycl`: the SYCL device to run the tower on (`serve --sycl N`), tried before the CPU.
    pub fn load(mmproj: &Path, use_gpu: bool, sycl: Option<usize>) -> Result<Self> {
        let file = Arc::new(GgufFile::open(mmproj).context("open mmproj")?);
        let cfg = VisionConfig::from_header(&file.header)?;
        #[cfg(feature = "cuda")]
        let gpu = if use_gpu {
            match Self::open_gpu(&file, &cfg) {
                Ok(g) => Some(Mutex::new(g)),
                Err(e) => {
                    eprintln!("vision: no GPU encoder ({e}); using the CPU");
                    None
                }
            }
        } else {
            None
        };
        #[cfg(not(feature = "cuda"))]
        let _ = use_gpu;
        #[cfg(feature = "sycl")]
        let sycl_index = sycl;
        #[cfg(feature = "sycl")]
        let sycl = match sycl {
            Some(idx) => match Self::open_sycl(&file, &cfg, idx) {
                Ok(g) => Some(Mutex::new(g)),
                Err(e) => {
                    eprintln!("vision: no SYCL encoder ({e}); using the CPU");
                    None
                }
            },
            None => None,
        };
        #[cfg(not(feature = "sycl"))]
        let _ = sycl;
        Ok(Self {
            cfg,
            file,
            #[cfg(feature = "cuda")]
            gpu,
            #[cfg(feature = "sycl")]
            sycl,
            #[cfg(feature = "sycl")]
            sycl_index: sycl_index.unwrap_or(0),
            cpu: Mutex::new(None),
        })
    }

    #[cfg(feature = "cuda")]
    fn open_gpu(file: &Arc<GgufFile>, cfg: &VisionConfig) -> Result<Gpu> {
        let spec = rustico_cuda::VitSpec {
            n_embd: cfg.n_embd,
            n_head: cfg.n_head,
            n_ff: cfg.n_ff,
            n_layer: cfg.n_layer,
            patch_len: 3 * cfg.patch_size * cfg.patch_size,
            merge_tokens: cfg.merge * cfg.merge,
            proj_dim: cfg.proj_dim,
            eps: cfg.eps,
        };
        Ok(Gpu {
            prep: InputPrep::load(file, cfg)?,
            gpu: rustico_cuda::VitGpu::new(0, VRAM_BUDGET)?,
            weights: FileWeights(file.clone()),
            spec,
        })
    }

    #[cfg(feature = "sycl")]
    fn open_sycl(file: &Arc<GgufFile>, cfg: &VisionConfig, idx: usize) -> Result<SyclGpu> {
        let spec = rustico_sycl::VitSpec {
            n_embd: cfg.n_embd,
            n_head: cfg.n_head,
            n_ff: cfg.n_ff,
            n_layer: cfg.n_layer,
            patch_len: 3 * cfg.patch_size * cfg.patch_size,
            merge_tokens: cfg.merge * cfg.merge,
            proj_dim: cfg.proj_dim,
            eps: cfg.eps,
        };
        Ok(SyclGpu {
            prep: InputPrep::load(file, cfg)?,
            dev: rustico_sycl::VitSycl::new(idx)?,
            weights: FileWeights(file.clone()),
            spec,
        })
    }

    pub fn on_gpu(&self) -> bool {
        #[allow(unused_mut)]
        let mut on = false;
        #[cfg(feature = "sycl")]
        {
            on |= self.sycl.is_some();
        }
        #[cfg(feature = "cuda")]
        {
            on |= self.gpu.is_some();
        }
        on
    }

    /// PNG/JPEG bytes → embeddings.
    pub fn encode(&self, bytes: &[u8]) -> Result<EncodedImage> {
        let img = rustico_vision::decode(bytes)?;
        let pre = Preprocessor::new(&self.cfg).run(&img)?;
        let align = self.cfg.align();
        let (gw, gh) = (pre.w / align, pre.h / align);
        #[cfg(feature = "sycl")]
        if let Some(g) = &self.sycl {
            let g = g.lock().unwrap_or_else(|e| e.into_inner());
            let input = g.prep.prepare(&pre)?;
            let r = g.dev.encode(
                &g.spec,
                &g.weights,
                &rustico_sycl::VitInput {
                    patches: &input.patches,
                    pos: &input.pos,
                    rope: &input.rope,
                    n: input.n,
                },
            );
            match r {
                Ok(embeds) => {
                    // The weights (0.9 GB) stay on the device between images only while there is
                    // room: the language model's cache and the KV come first (plan V2).
                    let low = rustico_sycl::device_memory(self.sycl_index)
                        .is_some_and(|(_, free)| free > 0 && free < MIN_FREE_KEEP);
                    if low {
                        g.dev.release();
                    }
                    return Ok(EncodedImage { gh, gw, embeds });
                }
                Err(e) => {
                    eprintln!("vision: SYCL encoder failed ({e}); using the CPU for this image")
                }
            }
        }
        #[cfg(feature = "cuda")]
        if let Some(g) = &self.gpu {
            let g = g.lock().unwrap_or_else(|e| e.into_inner());
            let input = g.prep.prepare(&pre)?;
            let r = g.gpu.encode(
                &g.spec,
                &g.weights,
                &rustico_cuda::VitInput {
                    patches: &input.patches,
                    pos: &input.pos,
                    rope: &input.rope,
                    n: input.n,
                },
            );
            match r {
                Ok(embeds) => return Ok(EncodedImage { gh, gw, embeds }),
                Err(e) => {
                    eprintln!("vision: GPU encoder failed ({e}); using the CPU for this image")
                }
            }
        }
        let mut cpu = self.cpu.lock().unwrap_or_else(|e| e.into_inner());
        if cpu.is_none() {
            *cpu = Some(VisionEncoder::load(&self.file, &self.cfg)?);
        }
        let embeds = cpu.as_ref().expect("just loaded").encode(&pre)?;
        Ok(EncodedImage { gh, gw, embeds })
    }
}

impl rustico_server::vision::ImageEncoder for ImageTower {
    fn encode(&self, bytes: &[u8]) -> Result<rustico_server::vision::EncodedImage, String> {
        let e = ImageTower::encode(self, bytes).map_err(|e| format!("{e:#}"))?;
        Ok(rustico_server::vision::EncodedImage {
            gh: e.gh,
            gw: e.gw,
            embeds: e.embeds,
        })
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;

    /// The GPU tower against the CPU reference on a synthetic image.
    /// `RUSTICO_MMPROJ=… cargo test --release -p rustico-cli gpu_matches_cpu -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn gpu_matches_cpu() {
        let f = Arc::new(GgufFile::open(std::env::var("RUSTICO_MMPROJ").unwrap()).unwrap());
        let cfg = VisionConfig::from_header(&f.header).unwrap();
        let cpu = VisionEncoder::load(&f, &cfg).unwrap();
        let gpu = ImageTower::open_gpu(&f, &cfg).unwrap();
        for (kind, n) in [("gray", 128), ("rainbow", 320), ("cb", 480)] {
            let pre = rustico_vision::synthetic(kind, n);
            let want = cpu.encode(&pre).unwrap();
            let t = std::time::Instant::now();
            let inp = gpu.prep.prepare(&pre).unwrap();
            let got = gpu
                .gpu
                .encode(
                    &gpu.spec,
                    &gpu.weights,
                    &rustico_cuda::VitInput {
                        patches: &inp.patches,
                        pos: &inp.pos,
                        rope: &inp.rope,
                        n: inp.n,
                    },
                )
                .unwrap();
            eprintln!(
                "{kind} {n}: {} tokens in {:?}",
                got.len() / cfg.proj_dim,
                t.elapsed()
            );
            assert_eq!(got.len(), want.len());
            let max = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            eprintln!("max |gpu - cpu| = {max}");
            assert!(max < 2e-3, "{kind}: {max}");
        }
    }
}

#[cfg(all(test, feature = "sycl"))]
mod sycl_tests {
    use super::*;

    /// The SYCL tower against the CPU reference on synthetic images.
    /// `RUSTICO_MMPROJ=… RUSTICO_SYCL_DEVICE=2 cargo test --release -p rustico-cli --features sycl sycl_matches_cpu -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn sycl_matches_cpu() {
        let f = Arc::new(GgufFile::open(std::env::var("RUSTICO_MMPROJ").unwrap()).unwrap());
        let cfg = VisionConfig::from_header(&f.header).unwrap();
        let idx = std::env::var("RUSTICO_SYCL_DEVICE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let cpu = VisionEncoder::load(&f, &cfg).unwrap();
        let g = ImageTower::open_sycl(&f, &cfg, idx).unwrap();
        for (kind, n) in [("gray", 128), ("rainbow", 320), ("cb", 480)] {
            let pre = rustico_vision::synthetic(kind, n);
            let want = cpu.encode(&pre).unwrap();
            let inp = g.prep.prepare(&pre).unwrap();
            let run = || {
                g.dev
                    .encode(
                        &g.spec,
                        &g.weights,
                        &rustico_sycl::VitInput {
                            patches: &inp.patches,
                            pos: &inp.pos,
                            rope: &inp.rope,
                            n: inp.n,
                        },
                    )
                    .unwrap()
            };
            run(); // first call: the driver compiles the kernels
            let t = std::time::Instant::now();
            let got = run();
            eprintln!(
                "{kind} {n}: {} tokens in {:?}",
                got.len() / cfg.proj_dim,
                t.elapsed()
            );
            assert_eq!(got.len(), want.len());
            let max = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            eprintln!(
                "max |sycl - cpu| = {max} (largest value {top}, relative {})",
                max / top
            );
            // f32 products match to 2e-3 absolute; the f16 matrix engine (`RUSTICO_VIT_XMX=1`) to 1e-2 of the range.
            let tol = if std::env::var_os("RUSTICO_VIT_XMX").is_some() {
                1e-2 * top
            } else {
                2e-3
            };
            assert!(max < tol, "{kind}: {max}");
        }
    }
}
