//! The server's image encoder: `rustico-vision` on the CPU, one image at a time.

use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result};
use rustico_server::vision::{EncodedImage, ImageEncoder};
use rustico_vision::{Preprocessor, VisionConfig, VisionEncoder};

pub struct CpuImageEncoder {
    cfg: VisionConfig,
    enc: Mutex<VisionEncoder>,
}

impl CpuImageEncoder {
    pub fn load(mmproj: &Path) -> Result<Self> {
        let f = rustico_gguf::GgufFile::open(mmproj).context("open mmproj")?;
        let cfg = VisionConfig::from_header(&f.header)?;
        let enc = VisionEncoder::load(&f, &cfg)?;
        Ok(Self {
            cfg,
            enc: Mutex::new(enc),
        })
    }
}

impl ImageEncoder for CpuImageEncoder {
    fn encode(&self, bytes: &[u8]) -> Result<EncodedImage, String> {
        let img = rustico_vision::decode(bytes).map_err(|e| e.to_string())?;
        let pre = Preprocessor::new(&self.cfg)
            .run(&img)
            .map_err(|e| e.to_string())?;
        let align = self.cfg.align();
        let (gw, gh) = (pre.w / align, pre.h / align);
        let embeds = self
            .enc
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .encode(&pre)
            .map_err(|e| e.to_string())?;
        Ok(EncodedImage { gh, gw, embeds })
    }
}
