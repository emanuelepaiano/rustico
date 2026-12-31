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

#[derive(Clone)]
pub struct EncodedImage {
    pub gh: usize,
    pub gw: usize,
    pub embeds: Vec<f32>,
    /// Content hash of the file (never 0), see `ImageKey::id`.
    pub hash: u64,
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
    /// Embeddings of the images seen, by content (plan V3.1): the same picture sent again in the
    /// next turn of a conversation is not encoded again.
    cache: Mutex<EmbedCache>,
}

/// An LRU of encoded images bounded in bytes of embeddings (0: off).
struct EmbedCache {
    cap: usize,
    used: usize,
    /// Oldest first.
    items: std::collections::VecDeque<(ImageKey, EncodedImage)>,
    hits: u64,
    misses: u64,
}

/// What identifies an image: its length and two independent 64-bit hashes of its bytes.
#[derive(Clone, Copy, PartialEq, Eq)]
struct ImageKey(usize, u64, u64);

impl ImageKey {
    fn of(bytes: &[u8]) -> Self {
        use std::hash::{Hash, Hasher};
        let mut a = std::collections::hash_map::DefaultHasher::new();
        bytes.hash(&mut a);
        let mut b = std::collections::hash_map::DefaultHasher::new();
        0x9e37_79b9_7f4a_7c15u64.hash(&mut b);
        bytes.hash(&mut b);
        Self(bytes.len(), a.finish(), b.finish())
    }
}

impl ImageKey {
    /// A 64-bit identity for the prefix cache, never 0 (0 means "unknown").
    fn id(&self) -> u64 {
        (self.1 ^ self.2.rotate_left(29) ^ self.0 as u64) | 1
    }
}

impl EmbedCache {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            used: 0,
            items: Default::default(),
            hits: 0,
            misses: 0,
        }
    }

    fn get(&mut self, k: ImageKey) -> Option<EncodedImage> {
        if self.cap == 0 {
            return None;
        }
        match self.items.iter().position(|(key, _)| *key == k) {
            Some(i) => {
                let it = self.items.remove(i).expect("position exists");
                let out = it.1.clone();
                self.items.push_back(it);
                self.hits += 1;
                Some(out)
            }
            None => {
                self.misses += 1;
                None
            }
        }
    }

    fn put(&mut self, k: ImageKey, v: &EncodedImage) {
        let bytes = v.embeds.len() * 4;
        if self.cap == 0 || bytes > self.cap {
            return;
        }
        while self.used + bytes > self.cap
            && let Some((_, old)) = self.items.pop_front()
        {
            self.used -= old.embeds.len() * 4;
        }
        self.used += bytes;
        self.items.push_back((k, v.clone()));
    }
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
    pub fn load(
        mmproj: &Path,
        use_gpu: bool,
        sycl: Option<usize>,
        cache_bytes: usize,
    ) -> Result<Self> {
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
            cache: Mutex::new(EmbedCache::new(cache_bytes)),
        })
    }

    #[cfg(feature = "cuda")]
    fn open_gpu(file: &Arc<GgufFile>, cfg: &VisionConfig) -> Result<Gpu> {
        if !matches!(
            cfg.projector,
            rustico_vision::Projector::Qwen3Vl | rustico_vision::Projector::Inkling2V
        ) {
            anyhow::bail!("{:?} projector uses CPU reference encoder", cfg.projector);
        }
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
        if !matches!(
            cfg.projector,
            rustico_vision::Projector::Qwen3Vl
                | rustico_vision::Projector::Inkling2V
                | rustico_vision::Projector::Pixtral
        ) {
            anyhow::bail!("{:?} projector uses CPU reference encoder", cfg.projector);
        }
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
        let key = ImageKey::of(bytes);
        let hit = {
            let mut c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            let hit = c.get(key);
            if hit.is_some() {
                eprintln!(
                    "vision: image already encoded ({} hits, {} misses)",
                    c.hits, c.misses
                );
            }
            hit
        };
        if let Some(hit) = hit {
            return Ok(hit);
        }
        let mut enc = self.encode_uncached(bytes)?;
        enc.hash = key.id();
        self.cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .put(key, &enc);
        Ok(enc)
    }

    fn encode_uncached(&self, bytes: &[u8]) -> Result<EncodedImage> {
        let img = rustico_vision::decode(bytes)?;
        let pre = Preprocessor::new(&self.cfg).run(&img)?;
        let align = self.cfg.align();
        let (gw, gh) = (pre.w / align, pre.h / align);
        #[cfg(feature = "sycl")]
        if let Some(g) = &self.sycl {
            let g = g.lock().unwrap_or_else(|e| e.into_inner());
            let input = g.prep.prepare(&pre)?;
            let r = if self.cfg.projector == rustico_vision::Projector::Inkling2V {
                let cls = input
                    .cls
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("missing CLS embedding for inkling2v"))?;
                g.dev.encode_inkling2v(
                    &g.spec,
                    &g.weights,
                    &rustico_sycl::VitInklingInput {
                        patches: &input.patches,
                        pos: &input.pos,
                        cls,
                        rope: &input.rope,
                        nx: input.nx,
                        ny: input.ny,
                        merge: self.cfg.merge,
                    },
                )
            } else if self.cfg.projector == rustico_vision::Projector::Pixtral {
                g.dev.encode_pixtral(
                    &g.spec,
                    &g.weights,
                    &rustico_sycl::VitPixtralInput {
                        patches: &input.patches,
                        rope: &input.rope,
                        nx: input.nx,
                        ny: input.ny,
                        merge: self.cfg.merge,
                    },
                )
            } else {
                g.dev.encode(
                    &g.spec,
                    &g.weights,
                    &rustico_sycl::VitInput {
                        patches: &input.patches,
                        pos: &input.pos,
                        rope: &input.rope,
                        n: input.n,
                    },
                )
            };
            match r {
                Ok(embeds) => {
                    // The weights (0.9 GB) stay on the device between images only while there is
                    // room: the language model's cache and the KV come first (plan V2).
                    let low = rustico_sycl::device_memory(self.sycl_index)
                        .is_some_and(|(_, free)| free > 0 && free < MIN_FREE_KEEP);
                    if low {
                        g.dev.release();
                    }
                    return Ok(EncodedImage {
                        gh,
                        gw,
                        embeds,
                        hash: 0,
                    });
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
            let r = if self.cfg.projector == rustico_vision::Projector::Inkling2V {
                let cls = input
                    .cls
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("missing CLS embedding for inkling2v"))?;
                g.gpu.encode_inkling2v(
                    &g.spec,
                    &g.weights,
                    &rustico_cuda::VitInklingInput {
                        patches: &input.patches,
                        pos: &input.pos,
                        cls,
                        rope: &input.rope,
                        nx: input.nx,
                        ny: input.ny,
                        merge: self.cfg.merge,
                    },
                )
            } else {
                g.gpu.encode(
                    &g.spec,
                    &g.weights,
                    &rustico_cuda::VitInput {
                        patches: &input.patches,
                        pos: &input.pos,
                        rope: &input.rope,
                        n: input.n,
                    },
                )
            };
            match r {
                Ok(embeds) => {
                    return Ok(EncodedImage {
                        gh,
                        gw,
                        embeds,
                        hash: 0,
                    });
                }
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
        Ok(EncodedImage {
            gh,
            gw,
            embeds,
            hash: 0,
        })
    }
}

impl rustico_server::vision::ImageEncoder for ImageTower {
    fn encode(&self, bytes: &[u8]) -> Result<rustico_server::vision::EncodedImage, String> {
        let e = ImageTower::encode(self, bytes).map_err(|e| format!("{e:#}"))?;
        Ok(rustico_server::vision::EncodedImage {
            gh: e.gh,
            gw: e.gw,
            embeds: e.embeds,
            hash: e.hash,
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
        let sizes: &[(&str, usize)] = if cfg.projector == rustico_vision::Projector::Pixtral {
            &[("rainbow", 336), ("cb", 672)]
        } else {
            &[("gray", 128), ("rainbow", 320), ("cb", 480)]
        };
        for &(kind, n) in sizes {
            let pre = rustico_vision::synthetic(kind, n);
            let tc = std::time::Instant::now();
            let want = cpu.encode(&pre).unwrap();
            let cpu_dt = tc.elapsed();
            let inp = g.prep.prepare(&pre).unwrap();
            let run = || {
                if cfg.projector == rustico_vision::Projector::Pixtral {
                    g.dev
                        .encode_pixtral(
                            &g.spec,
                            &g.weights,
                            &rustico_sycl::VitPixtralInput {
                                patches: &inp.patches,
                                rope: &inp.rope,
                                nx: inp.nx,
                                ny: inp.ny,
                                merge: cfg.merge,
                            },
                        )
                        .unwrap()
                } else {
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
                }
            };
            run(); // first call: the driver compiles the kernels
            let t = std::time::Instant::now();
            let got = run();
            eprintln!(
                "{kind} {n}: {} tokens — SYCL {:?} vs CPU {:?} ({:.1}x)",
                got.len() / cfg.proj_dim,
                t.elapsed(),
                cpu_dt,
                cpu_dt.as_secs_f64() / t.elapsed().as_secs_f64()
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
            // f32 products match to 2e-3 absolute (5e-3 for 30-layer 1.67B Pixtral, <0.2% rel);
            // the f16 matrix engine (`RUSTICO_VIT_XMX=1`) to 1e-2 of the range.
            let tol = if std::env::var_os("RUSTICO_VIT_XMX").is_some() {
                1e-2 * top
            } else if cfg.projector == rustico_vision::Projector::Pixtral {
                5e-3
            } else {
                2e-3
            };
            assert!(max < tol, "{kind}: {max}");
        }
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    fn img(n: usize) -> EncodedImage {
        EncodedImage {
            gh: 1,
            gw: n,
            embeds: vec![0.0; n],
            hash: 0,
        }
    }

    #[test]
    fn same_bytes_same_key_other_bytes_other_key() {
        assert!(ImageKey::of(b"abc") == ImageKey::of(b"abc"));
        assert!(ImageKey::of(b"abc") != ImageKey::of(b"abd"));
        assert!(ImageKey::of(b"abc") != ImageKey::of(b"abcd"));
    }

    #[test]
    fn lru_evicts_the_oldest_and_a_hit_refreshes() {
        let (a, b, c) = (ImageKey::of(b"a"), ImageKey::of(b"b"), ImageKey::of(b"c"));
        let mut cache = EmbedCache::new(2 * 4 * 100);
        cache.put(a, &img(100));
        cache.put(b, &img(100));
        assert!(cache.get(a).is_some()); // `a` is now the newest
        cache.put(c, &img(100)); // evicts `b`
        assert!(cache.get(b).is_none());
        assert!(cache.get(a).is_some() && cache.get(c).is_some());
        assert_eq!((cache.hits, cache.misses), (3, 1));
    }

    #[test]
    fn off_when_zero_and_too_big_is_not_kept() {
        let mut off = EmbedCache::new(0);
        off.put(ImageKey::of(b"a"), &img(10));
        assert!(off.get(ImageKey::of(b"a")).is_none());
        let mut small = EmbedCache::new(40);
        small.put(ImageKey::of(b"a"), &img(100));
        assert!(small.get(ImageKey::of(b"a")).is_none());
    }
}
