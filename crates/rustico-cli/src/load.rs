//! Opening a model (with its splits) for the commands that run it.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use rustico_gguf::GgufModel;
use rustico_model::ModelConfig;

pub fn open(model: &Path, splits: &[PathBuf]) -> Result<(GgufModel, ModelConfig)> {
    let m = if splits.is_empty() {
        GgufModel::open(model)
    } else {
        let mut all = vec![model.to_path_buf()];
        all.extend_from_slice(splits);
        GgufModel::open_files(&all)
    }
    .with_context(|| format!("opening {}", model.display()))?;
    let cfg = ModelConfig::from_header(m.header())?;
    cfg.validate_tensors(&m)?;
    Ok((m, cfg))
}

/// Text from the argument, or from a file when it starts with `@`.
pub fn text_arg(s: &str) -> Result<String> {
    match s.strip_prefix('@') {
        Some(p) => std::fs::read_to_string(p).with_context(|| format!("reading {p}")),
        None => Ok(s.to_string()),
    }
}
