//! The `Backend` trait (ADR-002): activation buffers, per-sequence state and block-level ops.
//!
//! Conventions shared by every op:
//! - activations are f32 buffers of `n` tokens laid out token after token (`n × width`); the op
//!   is told `n`, and a buffer may be longer than `n × width` (workspaces sized for the largest
//!   batch);
//! - ops on a stateful block (DeltaNet, sparse attention, Engram) process the `n` tokens in order
//!   as consecutive positions of one sequence, advancing its state;
//! - weights are prepared once from the GGUF views (`prepare_*`) into the backend's own format and
//!   borrow from the model's mmap for `'m`.
//!
//! Streams, events and pinned memory (APP.md §4.2) join the trait with the CUDA backend.

use crate::QTensor;
use crate::blocks::{
    DeltaNetDims, DeltaNetViews, EngramParams, EngramViews, HcDims, HcMixViews, MoeDims, MoeViews,
    QsaDims, QsaViews,
};

/// What a backend can tell about its memory and caches (for dashboards): named gauges (bytes
/// or counts) and, with an expert cache, one row per layer.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DeviceReport {
    pub gauges: Vec<(String, f64)>,
    /// Expert cache: layers × experts, row-major.
    pub heatmap: Option<Heatmap>,
}

/// Residency and decayed use count of every expert of every cached layer.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Heatmap {
    pub layers: usize,
    pub experts: usize,
    /// 1 if the expert is in the VRAM cache.
    pub resident: Vec<u8>,
    pub score: Vec<f32>,
}

/// Where a sparse-attention layer stood (see [`Backend::mark_attention`]).
#[derive(Clone, Debug, PartialEq)]
pub struct AttentionMark {
    /// Positions in the cache.
    pub len: usize,
    /// Raw indexer keys of the incomplete block: `(len % kpool) × idx_head_dim`.
    pub raw: Vec<f32>,
}

/// A copy of an Engram state (see [`Backend::save_engram`]).
#[derive(Clone, Debug, PartialEq)]
pub struct EngramMark {
    pub prev: Vec<Option<u32>>,
    pub conv: Vec<f32>,
}

pub trait Backend {
    type Error: std::error::Error + Send + Sync + 'static;

    /// f32 activations in the backend's memory.
    type Buffer;

    /// A 1-D weight (norm scales and the like).
    type Vector<'m>
    where
        Self: 'm;
    /// A 2-D weight used as `y = W x`.
    type Matrix<'m>
    where
        Self: 'm;
    /// The token embedding: one row read per token (it may stay in host memory).
    type Embedding<'m>
    where
        Self: 'm;
    type HcMix<'m>
    where
        Self: 'm;
    type DeltaNet<'m>
    where
        Self: 'm;
    type Attention<'m>
    where
        Self: 'm;
    type Moe<'m>
    where
        Self: 'm;
    type Engram<'m>
    where
        Self: 'm;
    /// Optional fused gate|up + down MoE expert bank on device (used by Inkling2 SiTU MoE).
    type FusedMoe<'m>
    where
        Self: 'm;

    /// Recurrent state of one DeltaNet layer for one sequence.
    type DeltaNetState;
    /// KV cache (and indexer keys) of one sparse-attention layer for one sequence.
    type AttentionState;
    /// N-gram window and conv history of the Engram block for one sequence.
    type EngramState;

    fn name(&self) -> &str;

    /// Rows up to which a shared op (`matmul`, `hc_mix`, `moe_ffn`, …) computes every row with
    /// the same algorithm it uses for that row alone; past it a call may switch to another one
    /// (e.g. a tiled GEMM) whose rounding differs. `forward_multi` groups its rows so that each
    /// sequence gets exactly the result of its lone run (default: no limit).
    fn uniform_rows(&self) -> usize {
        usize::MAX
    }

    /// Called before a forward pass of `rows` rows: the backend may free memory it can spare
    /// (e.g. expert-cache slots) so that the pass fits, or fail now, before any state changes
    /// (default: nothing to do).
    fn prepare_rows(&self, _rows: usize) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Called between passes after an allocation failed: frees memory the backend can spare until
    /// `bytes` more fit. Whether trying again makes sense (default: no).
    fn make_room(&self, _bytes: usize) -> Result<bool, Self::Error> {
        Ok(false)
    }

    /// Memory and cache gauges (default: nothing).
    fn report(&self) -> DeviceReport {
        DeviceReport::default()
    }

    // ---- buffers -------------------------------------------------------------------------------

    /// A zeroed buffer of `len` f32.
    fn alloc(&self, len: usize) -> Result<Self::Buffer, Self::Error>;
    /// Copies `src` to the start of `dst`.
    fn upload(&self, src: &[f32], dst: &mut Self::Buffer) -> Result<(), Self::Error>;
    /// Copies the start of `src` into `dst` (all of `dst`).
    fn download(&self, src: &Self::Buffer, dst: &mut [f32]) -> Result<(), Self::Error>;

    /// Copies `rows` rows of `width` f32 from row `src_row` of `src` to row `dst_row` of `dst`.
    fn copy_rows(
        &self,
        src: &Self::Buffer,
        src_row: usize,
        dst: &mut Self::Buffer,
        dst_row: usize,
        rows: usize,
        width: usize,
    ) -> Result<(), Self::Error>;

    // ---- weights ------------------------------------------------------------------------------

    fn prepare_vector<'m>(&self, t: &QTensor<'m>) -> Result<Self::Vector<'m>, Self::Error>;
    fn prepare_matrix<'m>(&self, t: &QTensor<'m>) -> Result<Self::Matrix<'m>, Self::Error>;
    fn prepare_embedding<'m>(&self, t: &QTensor<'m>) -> Result<Self::Embedding<'m>, Self::Error>;
    fn prepare_hc_mix<'m>(
        &self,
        d: &HcDims,
        v: &HcMixViews<'m>,
    ) -> Result<Self::HcMix<'m>, Self::Error>;
    fn prepare_delta_net<'m>(
        &self,
        d: &DeltaNetDims,
        v: &DeltaNetViews<'m>,
    ) -> Result<Self::DeltaNet<'m>, Self::Error>;
    fn prepare_attention<'m>(
        &self,
        d: &QsaDims,
        v: &QsaViews<'m>,
    ) -> Result<Self::Attention<'m>, Self::Error>;
    fn prepare_moe<'m>(&self, d: &MoeDims, v: &MoeViews<'m>) -> Result<Self::Moe<'m>, Self::Error>;
    fn prepare_engram<'m>(
        &self,
        p: &EngramParams,
        v: &EngramViews<'m>,
    ) -> Result<Self::Engram<'m>, Self::Error>;

    /// Prepares a fused 3-D `[cols, 2*ff, n_expert]` gate|up and `[ff, cols, n_expert]` down
    /// expert bank on device (optional; default returns `Ok(None)` so callers fall back to
    /// per-expert `Matrix` slices).
    fn prepare_fused_moe<'m>(
        &self,
        _gate_up: &QTensor<'m>,
        _down: &QTensor<'m>,
    ) -> Result<Option<Self::FusedMoe<'m>>, Self::Error> {
        Ok(None)
    }

    /// Executes `n` tokens × `n_used` routed experts with `SiTU` activation completely on device:
    /// `ids` and `wts` have length `n * n_used`, `x` and `y` have length `n * n_embd`.
    #[allow(clippy::too_many_arguments)]
    fn fused_moe_situ(
        &self,
        _w: &Self::FusedMoe<'_>,
        _x: &Self::Buffer,
        _ids: &[u32],
        _wts: &[f32],
        _y: &mut Self::Buffer,
        _n: usize,
        _n_used: usize,
        _beta: f32,
        _lb: f32,
    ) -> Result<(), Self::Error> {
        unreachable!("fused_moe_situ called without prepare_fused_moe returning Some")
    }

    // ---- per-sequence state -------------------------------------------------------------------

    fn new_delta_net_state(&self, d: &DeltaNetDims) -> Result<Self::DeltaNetState, Self::Error>;
    fn new_attention_state(&self, d: &QsaDims) -> Result<Self::AttentionState, Self::Error>;
    fn new_engram_state(&self, p: &EngramParams) -> Result<Self::EngramState, Self::Error>;

    /// RoPE positions `(t, h, w, e)` per token (`4 · n` values) for the **next**
    /// [`Self::sparse_attention`] call on `st`, which consumes them; `None` leaves the default
    /// (text: the position is the row of the cache). Needed for image tokens, whose positions
    /// are not their rows (M15).
    fn set_rope_positions(
        &self,
        st: &mut Self::AttentionState,
        pos: Option<Vec<i32>>,
    ) -> Result<(), Self::Error>;

    // ---- ops ----------------------------------------------------------------------------------

    /// Rows `tokens` of the embedding `w` into `out` (`n × w.cols`).
    fn embed(
        &self,
        w: &Self::Embedding<'_>,
        tokens: &[u32],
        out: &mut Self::Buffer,
    ) -> Result<(), Self::Error>;

    /// `y = W x` for `n` tokens (`x`: `n × cols`, `y`: `n × rows`).
    fn matmul(
        &self,
        w: &Self::Matrix<'_>,
        x: &Self::Buffer,
        y: &mut Self::Buffer,
        n: usize,
    ) -> Result<(), Self::Error>;

    /// The `k` best values of each of the first `rows` rows of `x` (`rows × cols`) into `out[r]`
    /// as `(column, value)`, best first, ties to the lower column ([`crate::host::top_k`]).
    /// Default: download `x` and select on the host.
    fn top_k_rows(
        &self,
        x: &Self::Buffer,
        rows: usize,
        cols: usize,
        k: usize,
        out: &mut [Vec<(u32, f32)>],
    ) -> Result<(), Self::Error> {
        let mut v = vec![0.0; rows * cols];
        self.download(x, &mut v)?;
        for (o, row) in out.iter_mut().zip(v.chunks(cols.max(1))).take(rows) {
            *o = crate::host::top_k(row, k);
        }
        Ok(())
    }

    /// `y = W x` followed by per-row argmax (`top_k_rows(..., k = 1)`). Backends that keep a
    /// two-stage shortlist (`W4` tile-max + exact rescore) override this to avoid materializing
    /// full vocabulary logits on greedy steps.
    fn matmul_argmax(
        &self,
        w: &Self::Matrix<'_>,
        x: &Self::Buffer,
        logits: &mut Self::Buffer,
        rows: usize,
        cols: usize,
        out: &mut [Vec<(u32, f32)>],
    ) -> Result<(), Self::Error> {
        self.matmul(w, x, logits, rows)?;
        self.top_k_rows(logits, rows, cols, 1, out)
    }

    /// `y = W x` followed by per-row top-`k` (`(token_id, exact_logit)` in descending order).
    /// Backends with a two-stage shortlist (`W4` tile-max + exact rescore) override this to avoid
    /// materializing and downloading full vocabulary logits on `top_k` sampling steps.
    #[allow(clippy::too_many_arguments)]
    fn matmul_top_k(
        &self,
        w: &Self::Matrix<'_>,
        x: &Self::Buffer,
        logits: &mut Self::Buffer,
        rows: usize,
        cols: usize,
        k: usize,
        out: &mut [Vec<(u32, f32)>],
    ) -> Result<(), Self::Error> {
        if k == 1 {
            return self.matmul_argmax(w, x, logits, rows, cols, out);
        }
        self.matmul(w, x, logits, rows)?;
        self.top_k_rows(logits, rows, cols, k, out)
    }

    /// Fast approximate head projection for speculative drafters (e.g. MTP): returns top-`k`
    /// `(token_id, draft_logit)` per row (`k == 1` for greedy, `k > 1` for sampled drafting).
    /// Because the target model always verifies against exact logits, backends may skip exact
    /// Stage-3 rescoring or restrict to a high-frequency BPE sub-vocabulary plus a 128-token
    /// special window starting at `special_base` without affecting target output quality.
    #[allow(clippy::too_many_arguments)]
    fn matmul_draft_top_k(
        &self,
        w: &Self::Matrix<'_>,
        x: &Self::Buffer,
        logits: &mut Self::Buffer,
        rows: usize,
        cols: usize,
        k: usize,
        special_base: Option<u32>,
        out: &mut [Vec<(u32, f32)>],
    ) -> Result<(), Self::Error> {
        let _ = special_base;
        self.matmul_top_k(w, x, logits, rows, cols, k, out)
    }

    /// RMS norm with scale `w` of each `w.len()`-wide row of `x` (`n` tokens × `rows` rows each).
    fn rms_norm(
        &self,
        w: &Self::Vector<'_>,
        eps: f32,
        x: &Self::Buffer,
        y: &mut Self::Buffer,
        rows: usize,
    ) -> Result<(), Self::Error>;

    /// Hyper-connection residual start: `count` copies of each token's `x` (`n × n_embd`).
    fn hc_init(
        &self,
        d: &HcDims,
        x: &Self::Buffer,
        res: &mut Self::Buffer,
        n: usize,
    ) -> Result<(), Self::Error>;

    /// Input of the MTP block's `eh_proj`: for token `t`, stream `s`, the row
    /// `[e[t] | h[t][s]]` (`n × count` rows of `2 · n_embd`) from `e` (`n × n_embd`) and `h`
    /// (`n × count × n_embd`).
    fn hc_concat(
        &self,
        d: &HcDims,
        e: &Self::Buffer,
        h: &Self::Buffer,
        out: &mut Self::Buffer,
        n: usize,
    ) -> Result<(), Self::Error>;

    /// Mixes the residual `res` (`n × count × n_embd`) into the block input `y` (`n × n_embd`);
    /// with `inject`, also writes the scatter logits (`n × count`) of a layer mixer.
    fn hc_mix(
        &self,
        d: &HcDims,
        w: &Self::HcMix<'_>,
        res: &Self::Buffer,
        y: &mut Self::Buffer,
        inject: Option<&mut Self::Buffer>,
        n: usize,
    ) -> Result<(), Self::Error>;

    /// Adds the block output `out` (`n × n_embd`) to each stream of `res`, scaled by
    /// `2σ(inject)`.
    fn hc_combine(
        &self,
        d: &HcDims,
        res: &mut Self::Buffer,
        out: &Self::Buffer,
        inject: &Self::Buffer,
        n: usize,
    ) -> Result<(), Self::Error>;

    /// `hc_combine` immediately followed by `hc_mix` of the next mixer (`w`) on the same residual,
    /// with the mixer's scatter logits written to `inject` (which `hc_combine` reads first). The
    /// result is that of the two calls in turn, which is the default; a backend may fuse them into
    /// fewer commands as long as it gives the same values.
    #[allow(clippy::too_many_arguments)]
    fn hc_combine_mix(
        &self,
        d: &HcDims,
        w: &Self::HcMix<'_>,
        res: &mut Self::Buffer,
        out: &Self::Buffer,
        inject: &mut Self::Buffer,
        x: &mut Self::Buffer,
        n: usize,
    ) -> Result<(), Self::Error> {
        self.hc_combine(d, res, out, inject, n)?;
        self.hc_mix(d, w, res, x, Some(inject), n)
    }

    /// Gated DeltaNet on `n` consecutive tokens (`x`, `y`: `n × n_embd`).
    fn delta_net(
        &self,
        d: &DeltaNetDims,
        w: &Self::DeltaNet<'_>,
        x: &Self::Buffer,
        state: &mut Self::DeltaNetState,
        y: &mut Self::Buffer,
        n: usize,
    ) -> Result<(), Self::Error>;

    /// Sparse attention on `n` consecutive tokens (`x`, `y`: `n × n_embd`).
    fn sparse_attention(
        &self,
        d: &QsaDims,
        w: &Self::Attention<'_>,
        x: &Self::Buffer,
        state: &mut Self::AttentionState,
        y: &mut Self::Buffer,
        n: usize,
    ) -> Result<(), Self::Error>;

    /// Called before the MoE of a layer with the weights of the next one and this layer's FFN
    /// input `x`: a backend that caches experts may predict the next layer's experts from it
    /// and start loading them (default: nothing).
    fn moe_prefetch(
        &self,
        _d: &MoeDims,
        _next: &Self::Moe<'_>,
        _x: &Self::Buffer,
        _n: usize,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Routed experts plus the shared expert (`x`, `y`: `n × n_embd`).
    fn moe_ffn(
        &self,
        d: &MoeDims,
        w: &Self::Moe<'_>,
        x: &Self::Buffer,
        y: &mut Self::Buffer,
        n: usize,
    ) -> Result<(), Self::Error>;

    /// Called at the start of a forward pass, before the Engram layer: a backend that reads the
    /// table lazily may start loading the rows of `tokens` (default: nothing).
    fn engram_prefetch(
        &self,
        _p: &EngramParams,
        _w: &Self::Engram<'_>,
        _tokens: &[u32],
        _state: &Self::EngramState,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    /// The `n` most read Engram table rows as `(row, reads)`, most read first (default: none).
    /// Persisted between runs and handed back to [`Self::engram_warm`].
    fn engram_hot_rows(&self, _w: &Self::Engram<'_>, _n: usize) -> Vec<(u32, u32)> {
        Vec::new()
    }

    /// Adds the statistics of earlier runs and loads the hottest rows into the backend's row
    /// cache; returns the rows loaded (default: nothing).
    fn engram_warm(&self, _w: &Self::Engram<'_>, _prior: &[(u32, u32)]) -> usize {
        0
    }

    /// Engram on `n` consecutive `tokens`: adds the n-gram memory to the residual `res`
    /// (`n × count × n_embd`).
    fn engram(
        &self,
        p: &EngramParams,
        w: &Self::Engram<'_>,
        tokens: &[u32],
        state: &mut Self::EngramState,
        res: &mut Self::Buffer,
    ) -> Result<(), Self::Error>;

    /// Applies inference-time activation steering in-place to `n_rows` contiguous rows of `n_embd`
    /// floats in `buf`:
    /// - `mode == 0` (Add): `row[i] += scale * dir[i]`
    /// - `mode == 1` (Project): `row[i] -= scale * (row · dir) * dir[i]`
    ///
    /// Default implementation downloads, updates on host, and re-uploads; GPU backends may
    /// override with a zero-transfer device kernel.
    fn steer_rows(
        &self,
        buf: &mut Self::Buffer,
        dir: &Self::Buffer,
        scale: f32,
        mode: u32,
        n_rows: usize,
        n_embd: usize,
    ) -> Result<(), Self::Error> {
        if scale == 0.0 || n_rows == 0 || n_embd == 0 {
            return Ok(());
        }
        let mut d = vec![0f32; n_embd];
        self.download(dir, &mut d)?;
        let mut x = vec![0f32; n_rows * n_embd];
        self.download(buf, &mut x)?;
        if mode == 0 {
            for row in x.chunks_exact_mut(n_embd) {
                for (v, &dv) in row.iter_mut().zip(&d) {
                    *v += scale * dv;
                }
            }
        } else {
            for row in x.chunks_exact_mut(n_embd) {
                let dot: f32 = row.iter().zip(&d).map(|(&a, &b)| a * b).sum();
                let k = scale * dot;
                for (v, &dv) in row.iter_mut().zip(&d) {
                    *v -= k * dv;
                }
            }
        }
        self.upload(&x, buf)
    }

    // ---- checkpoints of a sequence --------------------------------------------------------------
    //
    // K/V rows and pooled indexer keys are only ever appended, so a sparse-attention layer goes
    // back to an earlier position by restoring its length and the raw keys of its incomplete
    // block; recurrent states (DeltaNet, Engram) are copied whole. Copies are host `f32`s:
    // backend-neutral and storable (sessions, prefix checkpoints, speculative rollback).

    /// The DeltaNet state as host data (`conv` then `ssm`).
    fn save_delta_net(&self, s: &Self::DeltaNetState) -> Result<Vec<f32>, Self::Error>;
    /// Overwrites the state with data from [`Self::save_delta_net`] (same dims).
    fn load_delta_net(&self, s: &mut Self::DeltaNetState, data: &[f32]) -> Result<(), Self::Error>;
    /// Copies the DeltaNet state `src` into `dst` (same dims) without leaving the backend's
    /// memory: the cheap snapshot of speculative decoding (a host copy is ~63 MB per sequence).
    fn copy_delta_net(
        &self,
        dst: &mut Self::DeltaNetState,
        src: &Self::DeltaNetState,
    ) -> Result<(), Self::Error>;
    /// The layer's current position, to [`Self::rewind_attention`] to later.
    fn mark_attention(
        &self,
        d: &QsaDims,
        s: &Self::AttentionState,
    ) -> Result<AttentionMark, Self::Error>;
    /// Goes back to a mark of this same sequence (`m.len` ≤ the current length; positions
    /// after it are forgotten). A mark is valid as long as the sequence has not been rewound to
    /// before it since.
    fn rewind_attention(
        &self,
        d: &QsaDims,
        s: &mut Self::AttentionState,
        m: &AttentionMark,
    ) -> Result<(), Self::Error>;
    // ---- per-position snapshots (fast speculative rollback) ---------------------------------------
    //
    // A verification pass over `n` tokens may keep only the first `m + 1`. A backend that can
    // store the recurrent states after every token of a pass (`*_capture`) lets the caller go to
    // the state after token `m` with a copy (`*_restore`) instead of running the kept tokens
    // again. All default to "not supported": `restore` / `truncate` then return `false` and the
    // caller rolls back and re-runs.

    /// Whether the capture / restore / truncate methods below work.
    fn snapshots_supported(&self) -> bool {
        false
    }
    /// While on, every [`Self::delta_net`] call on `s` also keeps its state after each token.
    fn delta_net_capture(
        &self,
        _s: &mut Self::DeltaNetState,
        _on: bool,
    ) -> Result<(), Self::Error> {
        Ok(())
    }
    /// Sets `s` to its state after token `j` of the last captured pass; `false` if there is none.
    fn delta_net_restore(
        &self,
        _s: &mut Self::DeltaNetState,
        _j: usize,
    ) -> Result<bool, Self::Error> {
        Ok(false)
    }
    /// Like [`Self::delta_net_capture`] for the Engram state.
    fn engram_capture(&self, _s: &mut Self::EngramState, _on: bool) -> Result<(), Self::Error> {
        Ok(())
    }
    /// Like [`Self::delta_net_restore`] for the Engram state.
    fn engram_restore(&self, _s: &mut Self::EngramState, _j: usize) -> Result<bool, Self::Error> {
        Ok(false)
    }
    /// Forgets the positions after `len` (≤ the current length) of an attention layer, as
    /// [`Self::rewind_attention`] does but without a mark: possible when the backend keeps the
    /// raw indexer keys of every position (so those of the incomplete block at `len` are still
    /// there); `false` if not supported.
    fn truncate_attention(
        &self,
        _d: &QsaDims,
        _s: &mut Self::AttentionState,
        _len: usize,
    ) -> Result<bool, Self::Error> {
        Ok(false)
    }

    /// Rows `from..to` of the layer's cache (K, V, the pooled indexer keys of the complete
    /// blocks and, for a `to` that is not a block boundary, the raw keys of the incomplete one)
    /// as opaque backend bytes, to [`Self::import_attention`] into another sequence of the
    /// **same backend, options and model** (prefix cache, slot save). `from` is a multiple of
    /// `d.kpool`, `to` ≤ the cache length and a multiple of `d.kpool` unless it is the length.
    /// Rows keep the cache's own format (quantized rows are copied, not converted), so a
    /// restore is exact.
    fn export_attention(
        &self,
        d: &QsaDims,
        s: &Self::AttentionState,
        from: usize,
        to: usize,
    ) -> Result<Vec<u8>, Self::Error>;
    /// Appends rows exported with [`Self::export_attention`] at position `from`, which must be
    /// the cache's length (rewind first to reuse a longer cache). The length becomes `from` plus
    /// the rows imported.
    fn import_attention(
        &self,
        d: &QsaDims,
        s: &mut Self::AttentionState,
        from: usize,
        data: &[u8],
    ) -> Result<(), Self::Error>;
    fn save_engram(&self, s: &Self::EngramState) -> Result<EngramMark, Self::Error>;
    fn load_engram(&self, s: &mut Self::EngramState, m: &EngramMark) -> Result<(), Self::Error>;
}
