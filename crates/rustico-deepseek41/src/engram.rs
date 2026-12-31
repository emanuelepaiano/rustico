//! Per-Layer Embedding (Engram) n-gram hashing and external `--ple` table reader.
//!
//! Matches the official `DeepSeek-V4.1-Flash` reference (`inference/engram.py` + `Engram` in
//! `inference/model.py`, MIT). The external `--ple` GGUF stores a single flat matrix
//! `per_layer_token_embd.weight` (`[head_dim, total_rows]`) indexed by `ple.head_offsets`.

use rustico_cpu::reference::Matrix;
use rustico_gguf::GgufFile;

use crate::config::PleConfig;

/// Errors when opening or reading an external `--ple` Engram GGUF.
#[derive(Debug, thiserror::Error)]
pub enum EngramError {
    #[error("missing tensor `per_layer_token_embd.weight` in --ple GGUF")]
    MissingTable,
    #[error("engram table width {got} != expected head_dim {want}")]
    Width { got: usize, want: usize },
    #[error("engram row {row} out of bounds ({rows})")]
    RowOutOfBounds { row: usize, rows: usize },
    #[error("engram matrix error: {0}")]
    Matrix(String),
}

/// Memory-mapped external Engram embedding table (`per_layer_token_embd.weight`).
///
/// Only the rows actually looked up for each token are paged in from disk/OS page cache.
pub struct PleTable<'a> {
    mat: Matrix<'a>,
    head_dim: usize,
    n_rows: usize,
}

impl<'a> PleTable<'a> {
    /// Opens `per_layer_token_embd.weight` from a memory-mapped `--ple` GGUF file.
    pub fn from_gguf(file: &'a GgufFile, cfg: &PleConfig) -> Result<Self, EngramError> {
        let info = file
            .header
            .tensor("per_layer_token_embd.weight")
            .ok_or(EngramError::MissingTable)?;
        let cols = info.dims.first().copied().unwrap_or(0) as usize;
        let rows = info.dims.get(1).copied().unwrap_or(0) as usize;
        if cols != cfg.head_dim {
            return Err(EngramError::Width {
                got: cols,
                want: cfg.head_dim,
            });
        }
        let data = file.tensor_data(info);
        let mat = Matrix::new(info.ty, cols, rows, data)
            .map_err(|e| EngramError::Matrix(e.to_string()))?;
        Ok(Self {
            mat,
            head_dim: cols,
            n_rows: rows,
        })
    }

    /// Reads and concatenates all `hash_ids` rows into `out` (`hash_ids.len() * head_dim` f32s).
    pub fn lookup(&self, hash_ids: &[u64], out: &mut [f32]) -> Result<(), EngramError> {
        debug_assert_eq!(out.len(), hash_ids.len() * self.head_dim);
        for (&row_u64, dst) in hash_ids.iter().zip(out.chunks_exact_mut(self.head_dim)) {
            let row = row_u64 as usize;
            if row >= self.n_rows {
                return Err(EngramError::RowOutOfBounds {
                    row,
                    rows: self.n_rows,
                });
            }
            self.mat
                .row(row, dst)
                .map_err(|e| EngramError::Matrix(e.to_string()))?;
        }
        Ok(())
    }
}

/// Rolling compressed-token history for n-gram hashing across prefill and decode steps.
#[derive(Clone, Debug, Default)]
pub struct NgramHashState {
    /// Compressed token ids seen so far (`-1` marks a dead/image token that breaks n-grams).
    history: Vec<i32>,
}

impl NgramHashState {
    pub const DEAD: i32 = -1;

    pub fn new() -> Self {
        Self {
            history: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.history.len()
    }

    pub fn is_empty(&self) -> bool {
        self.history.is_empty()
    }

    pub fn truncate(&mut self, pos: usize) {
        self.history.truncate(pos);
    }

    /// Appends `tokens` starting at `start_pos` and computes flat global row indices into
    /// `per_layer_token_embd.weight` for every `(token_idx, ple_layer_idx, hash_col)`.
    ///
    /// Output shape: `tokens.len() * cfg.layers.len() * cfg.n_hash_cols()`.
    pub fn push_and_hash(
        &mut self,
        cfg: &PleConfig,
        tokens: &[u32],
        start_pos: usize,
        token_mask: Option<&[bool]>,
    ) -> Vec<u64> {
        let pad_id = cfg.compressed_pad_id();
        if self.history.len() < start_pos {
            self.history.resize(start_pos, pad_id);
        } else {
            self.history.truncate(start_pos);
        }
        for (i, &tok) in tokens.iter().enumerate() {
            let alive = token_mask.is_none_or(|m| m[i]);
            let cid = if alive {
                cfg.token_map.get(tok as usize).copied().unwrap_or(pad_id)
            } else {
                Self::DEAD
            };
            self.history.push(cid);
        }

        let n_layers = cfg.layers.len();
        let max_ng = cfg.ngram_size;
        let h_per_ng = cfg.heads_per_ngram;
        let n_cols = cfg.n_hash_cols();
        let mut out = vec![0u64; tokens.len() * n_layers * n_cols];

        let mut window = vec![pad_id as i64; max_ng];
        for ti in 0..tokens.len() {
            let pos = start_pos + ti;
            let mut blocked = false;
            for (shift, slot) in window.iter_mut().enumerate() {
                if pos < shift {
                    blocked = true;
                } else {
                    let src = self.history[pos - shift];
                    if src == Self::DEAD {
                        blocked = true;
                    } else if !blocked {
                        *slot = src as i64;
                        continue;
                    }
                }
                *slot = pad_id as i64;
            }

            for li in 0..n_layers {
                let mults = &cfg.layer_multipliers[li * max_ng..(li + 1) * max_ng];
                let base_off = li * n_cols;
                let dst =
                    &mut out[(ti * n_layers + li) * n_cols..(ti * n_layers + li + 1) * n_cols];
                let mut rolling = window[0].wrapping_mul(mults[0] as i64);
                for ng in 1..max_ng {
                    rolling ^= window[ng].wrapping_mul(mults[ng] as i64);
                    for h in 0..h_per_ng {
                        let col = (ng - 1) * h_per_ng + h;
                        let prime = cfg.head_vocab_sizes[base_off + col] as i64;
                        let bucket = rolling.rem_euclid(prime) as u64;
                        dst[col] = bucket + cfg.head_offsets[base_off + col];
                    }
                }
            }
        }
        out
    }
}
