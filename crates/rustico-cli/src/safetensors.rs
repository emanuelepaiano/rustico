//! Read-only access to a sharded safetensors checkpoint (`model.safetensors.index.json` plus
//! `model-*.safetensors`), memory-mapped: tensors are decoded on demand, never all at once.

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value as Json;
use std::collections::BTreeMap;
use std::path::Path;

pub struct StTensor {
    pub dtype: String,
    /// Row-major, outermost dimension first (HF order).
    pub shape: Vec<u64>,
    file: usize,
    start: usize,
    end: usize,
}

pub struct StDir {
    maps: Vec<memmap2::Mmap>,
    tensors: BTreeMap<String, StTensor>,
}

impl StDir {
    /// Opens every `*.safetensors` file of the folder (the index file is not needed: each file's
    /// own header says what it holds).
    pub fn open(dir: &Path, lenient: bool) -> Result<Self> {
        let mut files: Vec<_> = std::fs::read_dir(dir)
            .with_context(|| dir.display().to_string())?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        files.sort();
        ensure!(
            !files.is_empty(),
            "{}: no .safetensors files",
            dir.display()
        );
        let mut maps = Vec::new();
        let mut tensors = BTreeMap::new();
        for p in &files {
            let f = std::fs::File::open(p).with_context(|| p.display().to_string())?;
            // SAFETY: read-only private mapping; the checkpoint is not modified while we run.
            let map = unsafe { memmap2::MmapOptions::new().map(&f) }
                .with_context(|| p.display().to_string())?;
            let name = p.display();
            ensure!(map.len() >= 8, "{name}: too short");
            let n = u64::from_le_bytes(map[..8].try_into().expect("8 bytes")) as usize;
            if lenient && 8 + n > map.len() {
                continue; // a file still being downloaded
            }
            ensure!(8 + n <= map.len(), "{name}: header past the end");
            let head: Json = serde_json::from_slice(&map[8..8 + n])
                .with_context(|| format!("{name}: header"))?;
            let data = 8 + n;
            for (tn, v) in head.as_object().context("header is not an object")? {
                if tn == "__metadata__" {
                    continue;
                }
                let dtype = v["dtype"].as_str().context("dtype")?.to_string();
                let shape: Vec<u64> = v["shape"]
                    .as_array()
                    .context("shape")?
                    .iter()
                    .map(|x| x.as_u64().context("shape entry"))
                    .collect::<Result<_>>()?;
                let off = v["data_offsets"].as_array().context("data_offsets")?;
                let (a, b) = (
                    off[0].as_u64().context("offset")? as usize,
                    off[1].as_u64().context("offset")? as usize,
                );
                if data + b > map.len() {
                    ensure!(lenient, "{name}: {tn} lies past the end of the file");
                    continue; // not downloaded yet
                }
                tensors.insert(
                    tn.clone(),
                    StTensor {
                        dtype,
                        shape,
                        file: maps.len(),
                        start: data + a,
                        end: data + b,
                    },
                );
            }
            maps.push(map);
        }
        Ok(Self { maps, tensors })
    }

    pub fn get(&self, name: &str) -> Option<&StTensor> {
        self.tensors.get(name)
    }

    pub fn bytes(&self, t: &StTensor) -> &[u8] {
        &self.maps[t.file][t.start..t.end]
    }

    /// The tensor as f32 (BF16, F16 and F32 sources).
    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let t = self
            .get(name)
            .with_context(|| format!("tensor {name} not in the checkpoint"))?;
        decode(&t.dtype, self.bytes(t))
    }
}

pub fn decode(dtype: &str, b: &[u8]) -> Result<Vec<f32>> {
    Ok(match dtype {
        "BF16" => b
            .chunks_exact(2)
            .map(|c| rustico_quant::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        "F16" => b
            .chunks_exact(2)
            .map(|c| rustico_quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        "F32" => b
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        d => bail!("dtype {d} is not a float type"),
    })
}
