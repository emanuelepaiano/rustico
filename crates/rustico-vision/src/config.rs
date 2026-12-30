use rustico_gguf::GgufHeader;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Projector {
    Qwen3Vl,
    Qwen2Vl,
    Qwen25Vl,
    Inkling2V,
    Lfm2V,
    MiniCpmV,
    Pixtral,
}

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("not an mmproj file (general.type = {0:?})")]
    NotMmproj(Option<String>),
    #[error(
        "unsupported projector {0:?} (supported: qwen3vl_merger, qwen2.5vl_merger, qwen2vl_merger, inkling2v, lfm2, resampler, pixtral)"
    )]
    Projector(String),
    #[error("missing or invalid metadata key {0}")]
    Key(&'static str),
    #[error("deepstack layers are not supported")]
    Deepstack,
}

/// Hyper-parameters of the vision tower, all from the mmproj metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    pub projector: Projector,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub patch_size: usize,
    /// Side of the learned position grid (`position_embd` has `n_pos_side²` rows).
    pub n_pos_side: usize,
    pub merge: usize,
    /// Width of the LLM embeddings the projector produces.
    pub proj_dim: usize,
    pub eps: f32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// Pixel limits of the preprocessing (llama.cpp defaults: 8 to 2116 merged tokens).
    pub min_pixels: usize,
    pub max_pixels: usize,
    /// Window-attention pattern period for `qwen2.5vl_merger` (0 = full attention on all layers).
    pub n_wa_pattern: usize,
}

impl VisionConfig {
    pub fn from_header(h: &GgufHeader) -> Result<Self, ConfigError> {
        if h.get_str("general.type") != Some("mmproj") {
            return Err(ConfigError::NotMmproj(
                h.get_str("general.type").map(str::to_string),
            ));
        }
        let proj = h
            .get_str("clip.projector_type")
            .or_else(|| h.get_str("clip.vision.projector_type"))
            .unwrap_or("");
        let projector = match proj {
            "qwen3vl_merger" => Projector::Qwen3Vl,
            "qwen2vl_merger" => Projector::Qwen2Vl,
            "qwen2.5vl_merger" => Projector::Qwen25Vl,
            "inkling2v" => Projector::Inkling2V,
            "lfm2" | "lfm3vl" => Projector::Lfm2V,
            "resampler" | "minicpmv4_6" | "minicpmv4_7" => Projector::MiniCpmV,
            "pixtral" => Projector::Pixtral,
            _ => return Err(ConfigError::Projector(proj.to_string())),
        };
        let u = |k: &'static str| h.get_u64(k).map(|v| v as usize).ok_or(ConfigError::Key(k));
        let f = |k: &'static str| h.get_f64(k).map(|v| v as f32).ok_or(ConfigError::Key(k));
        let triple = |k: &'static str| -> Result<[f32; 3], ConfigError> {
            let (_, a) = h
                .get(k)
                .and_then(|v| v.as_array())
                .ok_or(ConfigError::Key(k))?;
            let v: Vec<f32> = a
                .iter()
                .filter_map(|x| x.as_f64())
                .map(|x| x as f32)
                .collect();
            v.try_into().map_err(|_| ConfigError::Key(k))
        };
        if let Some((_, ds)) = h
            .get("clip.vision.is_deepstack_layers")
            .and_then(|v| v.as_array())
            && ds.iter().any(|b| b.as_bool() == Some(true))
        {
            return Err(ConfigError::Deepstack);
        }
        let patch_size = u("clip.vision.patch_size")?;
        let merge = match projector {
            Projector::Pixtral => h.get_u64("clip.vision.spatial_merge_size").map_or(
                if h.tensor("mm.patch_merger.weight").is_some() {
                    2
                } else {
                    1
                },
                |v| v as usize,
            ),
            Projector::MiniCpmV => h
                .get_u64("clip.vision.spatial_merge_size")
                .map_or(1, |v| v as usize),
            _ => u("clip.vision.spatial_merge_size").unwrap_or(2),
        };
        let n_pos_side = match projector {
            Projector::Qwen2Vl | Projector::Qwen25Vl | Projector::Pixtral => {
                h.tensor("v.position_embd.weight").map_or(0, |pos| {
                    (pos.dims.get(1).copied().unwrap_or(0) as f64).sqrt() as usize
                })
            }
            _ => {
                let pos = h
                    .tensor("v.position_embd.weight")
                    .ok_or(ConfigError::Key("v.position_embd.weight"))?;
                (pos.dims.get(1).copied().unwrap_or(0) as f64).sqrt() as usize
            }
        };
        // `set_limit_image_tokens` / `set_default_max_tokens` in llama.cpp mtmd.
        let area = (patch_size * merge).pow(2);
        let (default_min_tok, default_max_tok) = match projector {
            Projector::Qwen3Vl | Projector::Qwen2Vl | Projector::Qwen25Vl => (8usize, 46 * 46),
            Projector::Inkling2V | Projector::Lfm2V | Projector::MiniCpmV | Projector::Pixtral => {
                (1usize, 32 * 32)
            }
        };
        let min_pixels = h
            .get_u64("clip.vision.image_min_pixels")
            .map_or(default_min_tok * area, |v| v as usize);
        let max_pixels = h
            .get_u64("clip.vision.image_max_pixels")
            .map_or(4096 * area, |v| v as usize)
            .min(default_max_tok * area);
        let n_wa_pattern = h.get_u64("clip.vision.n_wa_pattern").unwrap_or(0) as usize;
        Ok(Self {
            projector,
            n_embd: u("clip.vision.embedding_length")?,
            n_ff: u("clip.vision.feed_forward_length")?,
            n_layer: u("clip.vision.block_count")?,
            n_head: u("clip.vision.attention.head_count")?,
            patch_size,
            n_pos_side,
            merge,
            proj_dim: u("clip.vision.projection_dim")?,
            eps: f("clip.vision.attention.layer_norm_epsilon")?,
            mean: triple("clip.vision.image_mean")?,
            std: triple("clip.vision.image_std")?,
            min_pixels: min_pixels.min(max_pixels),
            max_pixels,
            n_wa_pattern,
        })
    }

    /// Pixels per side of one merged token.
    pub fn align(&self) -> usize {
        self.patch_size * self.merge
    }

    pub fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Needs the real file: `RUSTICO_MMPROJ=/path/mmproj-BF16.gguf cargo test -p rustico-vision -- --ignored`.
    #[test]
    #[ignore]
    fn reads_the_qwen4_mmproj() {
        let path = std::env::var("RUSTICO_MMPROJ").expect("RUSTICO_MMPROJ");
        let f = rustico_gguf::GgufFile::open(path).unwrap();
        let c = VisionConfig::from_header(&f.header).unwrap();
        assert_eq!(
            (c.n_embd, c.n_ff, c.n_layer, c.n_head),
            (1152, 4304, 27, 16)
        );
        assert_eq!(
            (c.patch_size, c.merge, c.n_pos_side, c.proj_dim),
            (16, 2, 48, 2048)
        );
        assert_eq!((c.min_pixels, c.max_pixels), (8192, 2116 * 1024));
        assert_eq!(c.head_dim(), 72);
    }
}
