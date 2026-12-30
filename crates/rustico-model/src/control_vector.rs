//! Inference-time activation steering via Control Vectors (`--control-vector`).
//!
//! Compatible with `llama.cpp`'s control-vector GGUF format (`direction.{il}` tensors, 1-indexed
//! `1..=n_layer`, F32/F16/BF16, shape `[n_embd]`). Supports two modes:
//! - [`SteeringMode::Add`]: `x[t] += scale * dir[il]` (standard CAA / Activation Addition).
//! - [`SteeringMode::Project`]: `x[t] -= scale * (x[t] · dir_hat[il]) * dir_hat[il]`
//!   (directional orthogonalization without permanently modifying model weights).

use std::path::Path;

use rustico_gguf::{GgmlType, GgufFile, Value, writer::GgufWriter};

/// How a control vector modifies each layer's residual stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SteeringMode {
    /// Additive steering: `x += scale * direction`.
    #[default]
    Add,
    /// Directional projection / orthogonalization: `x -= scale * (x · v_hat) * v_hat`.
    Project,
}

#[derive(Debug, thiserror::Error)]
pub enum ControlVectorError {
    #[error("failed to open control vector GGUF: {0}")]
    Gguf(#[from] rustico_gguf::GgufError),
    #[error("I/O error writing control vector GGUF: {0}")]
    Io(#[from] std::io::Error),
    #[error("control vector has no `direction.N` tensors matching n_embd={n_embd}")]
    Empty { n_embd: usize },
    #[error("direction.{layer} has length {got}, expected {want}")]
    DimMismatch {
        layer: usize,
        got: usize,
        want: usize,
    },
    #[error("unsupported tensor type {ty:?} for direction.{layer}")]
    UnsupportedType { layer: usize, ty: GgmlType },
    #[error("invalid layer range {0:?} (expected START..END, 1-indexed inclusive)")]
    InvalidRange(String),
}

/// Per-layer steering directions loaded from a `llama.cpp`-compatible control-vector GGUF.
#[derive(Clone, Debug)]
pub struct ControlVector {
    pub n_embd: usize,
    pub scale: f32,
    pub mode: SteeringMode,
    /// Indexed by 0-based layer index `il` (`direction.{il + 1}` in GGUF).
    /// When `mode == SteeringMode::Project`, stored vectors are unit-normalized (`||v|| = 1`).
    pub layers: Vec<Option<Vec<f32>>>,
}

impl ControlVector {
    /// Parses a `START..END` (1-indexed inclusive) layer range string.
    pub fn parse_layer_range(s: &str) -> Result<(usize, usize), ControlVectorError> {
        let (a, b) = s
            .split_once("..")
            .ok_or_else(|| ControlVectorError::InvalidRange(s.to_owned()))?;
        let start: usize = a
            .trim()
            .parse()
            .map_err(|_| ControlVectorError::InvalidRange(s.to_owned()))?;
        let end: usize = b
            .trim()
            .parse()
            .map_err(|_| ControlVectorError::InvalidRange(s.to_owned()))?;
        if start == 0 || end < start {
            return Err(ControlVectorError::InvalidRange(s.to_owned()));
        }
        Ok((start, end))
    }

    /// Loads `direction.{1..=n_layers}` from a GGUF file, restricting to `layer_range`
    /// (1-indexed inclusive) if specified.
    pub fn load(
        path: &Path,
        n_layers: usize,
        n_embd: usize,
        scale: f32,
        mode: SteeringMode,
        layer_range: Option<(usize, usize)>,
    ) -> Result<Self, ControlVectorError> {
        let f = GgufFile::open(path)?;
        let mut layers = vec![None; n_layers];
        let mut found = 0usize;
        for (il, slot) in layers.iter_mut().enumerate() {
            let l1 = il + 1;
            if let Some((lo, hi)) = layer_range
                && (l1 < lo || l1 > hi)
            {
                continue;
            }
            let name = format!("direction.{l1}");
            let Some(t) = f.header.tensor(&name) else {
                continue;
            };
            let n = t.n_elements() as usize;
            if n != n_embd {
                return Err(ControlVectorError::DimMismatch {
                    layer: l1,
                    got: n,
                    want: n_embd,
                });
            }
            let raw = f.tensor_data(t);
            let mut v = vec![0f32; n];
            match t.ty {
                GgmlType::F32 => {
                    for (dst, c) in v.iter_mut().zip(raw.chunks_exact(4)) {
                        *dst = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    }
                }
                GgmlType::F16 => {
                    for (dst, c) in v.iter_mut().zip(raw.chunks_exact(2)) {
                        *dst = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                    }
                }
                GgmlType::BF16 => {
                    for (dst, c) in v.iter_mut().zip(raw.chunks_exact(2)) {
                        *dst = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
                    }
                }
                ty => return Err(ControlVectorError::UnsupportedType { layer: l1, ty }),
            }
            if mode == SteeringMode::Project {
                let norm: f32 = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
                if norm > 1e-12 {
                    let inv = 1.0 / norm;
                    for x in &mut v {
                        *x *= inv;
                    }
                } else {
                    continue;
                }
            }
            *slot = Some(v);
            found += 1;
        }
        if found == 0 {
            return Err(ControlVectorError::Empty { n_embd });
        }
        Ok(Self {
            n_embd,
            scale,
            mode,
            layers,
        })
    }

    /// Number of active layers with steering vectors.
    pub fn active_layers(&self) -> usize {
        self.layers.iter().filter(|l| l.is_some()).count()
    }

    /// Computes unit-normalized per-layer steering directions `normalize(pos[l] - neg[l])`
    /// from contrastive mean hidden states.
    pub fn from_contrastive(pos_means: &[Vec<f32>], neg_means: &[Vec<f32>]) -> Vec<Vec<f32>> {
        pos_means
            .iter()
            .zip(neg_means)
            .map(|(p, n)| {
                let mut diff: Vec<f32> = p.iter().zip(n).map(|(&a, &b)| a - b).collect();
                let norm: f32 = diff.iter().map(|&x| x * x).sum::<f32>().sqrt();
                if norm > 1e-12 {
                    let inv = 1.0 / norm;
                    for x in &mut diff {
                        *x *= inv;
                    }
                }
                diff
            })
            .collect()
    }

    /// Writes per-layer F32 steering directions (`direction.1`..`direction.N`) in
    /// `llama.cpp`-compatible control-vector GGUF format.
    pub fn save_gguf(path: &Path, arch: &str, dirs: &[Vec<f32>]) -> Result<(), ControlVectorError> {
        let mut w = GgufWriter::new();
        w.add_kv(
            "general.architecture",
            Value::String("controlvector".into()),
        )
        .add_kv("controlvector.model_hint", Value::String(arch.to_owned()))
        .add_kv("controlvector.layer_count", Value::U32(dirs.len() as u32));
        for (il, dir) in dirs.iter().enumerate() {
            if dir.is_empty() {
                continue;
            }
            let mut bytes = Vec::with_capacity(dir.len() * 4);
            for &v in dir {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            w.add_tensor(
                format!("direction.{}", il + 1),
                &[dir.len() as u64],
                GgmlType::F32,
                bytes,
            )?;
        }
        std::fs::write(path, w.to_bytes())?;
        Ok(())
    }

    /// Applies the steering vector for 0-based layer `il` in-place to `x` (`t * n_embd` floats).
    #[inline]
    pub fn apply_host(&self, il: usize, x: &mut [f32]) {
        let Some(Some(dir)) = self.layers.get(il) else {
            return;
        };
        let e = self.n_embd;
        let s = self.scale;
        if s == 0.0 || e == 0 {
            return;
        }
        match self.mode {
            SteeringMode::Add => {
                for row in x.chunks_exact_mut(e) {
                    for (v, &d) in row.iter_mut().zip(dir) {
                        *v += s * d;
                    }
                }
            }
            SteeringMode::Project => {
                for row in x.chunks_exact_mut(e) {
                    let dot: f32 = row.iter().zip(dir).map(|(&a, &b)| a * b).sum();
                    let k = s * dot;
                    for (v, &d) in row.iter_mut().zip(dir) {
                        *v -= k * d;
                    }
                }
            }
        }
    }
}

/// IEEE-754 binary16 → binary32 conversion (no external dependency).
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03FF) << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_and_project_modes_behave_as_expected() {
        let dir = vec![1.0, 0.0, 0.0, 0.0];
        let cv_add = ControlVector {
            n_embd: 4,
            scale: 2.5,
            mode: SteeringMode::Add,
            layers: vec![Some(dir.clone())],
        };
        let mut x = vec![3.0, 4.0, 5.0, 6.0, -1.0, 2.0, 0.0, 1.0];
        cv_add.apply_host(0, &mut x);
        assert_eq!(x, vec![5.5, 4.0, 5.0, 6.0, 1.5, 2.0, 0.0, 1.0]);

        // Project mode with scale=1.0 orthogonalizes completely against `dir`.
        let cv_proj = ControlVector {
            n_embd: 4,
            scale: 1.0,
            mode: SteeringMode::Project,
            layers: vec![Some(dir)],
        };
        let mut y = vec![3.0, 4.0, 5.0, 6.0];
        cv_proj.apply_host(0, &mut y);
        assert!(y[0].abs() < 1e-6);
        assert_eq!(&y[1..], &[4.0, 5.0, 6.0]);
    }

    #[test]
    fn parses_layer_ranges() {
        assert_eq!(
            ControlVector::parse_layer_range("10..20").unwrap(),
            (10, 20)
        );
        assert!(ControlVector::parse_layer_range("0..5").is_err());
        assert!(ControlVector::parse_layer_range("10..5").is_err());
    }

    #[test]
    fn save_and_load_gguf_roundtrip() {
        let dirs = ControlVector::from_contrastive(
            &[vec![3.0, 4.0, 0.0, 0.0], vec![0.0, 0.0, 1.0, 0.0]],
            &[vec![0.0, 0.0, 0.0, 0.0], vec![0.0, 0.0, 0.0, 0.0]],
        );
        let path = std::env::temp_dir().join(format!("rustico-cv-{}.gguf", std::process::id()));
        ControlVector::save_gguf(&path, "minicpm", &dirs).unwrap();
        let cv =
            ControlVector::load(&path, 2, 4, 1.0, SteeringMode::Project, Some((1, 2))).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(cv.active_layers(), 2);
        let d0 = cv.layers[0].as_ref().unwrap();
        assert!((d0[0] - 0.6).abs() < 1e-6);
        assert!((d0[1] - 0.8).abs() < 1e-6);
    }
}
