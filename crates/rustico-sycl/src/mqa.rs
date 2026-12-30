//! NemoChonk's sparse attention on the device (`cpp/mqa.cpp`): indexer scores and attention over
//! a list of cells, supporting F32, F16 and GGUF Q8_0 KV caches. The host picks the cells
//! (`reference::nemochonk::top_cells`).

use std::ffi::{c_int, c_void};

use rustico_gguf::GgmlType;

use crate::{DeviceBuf, RawCtx, Result, SyclDevice, SyclError, chk};

unsafe extern "C" {
    fn rsycl_indexer_scores_kv(
        c: *mut RawCtx,
        q: *const f32,
        w: *const f32,
        index: *const c_void,
        score: *mut f32,
        heads: c_int,
        dim: c_int,
        cells: c_int,
        index_ty: c_int,
    ) -> c_int;
    fn rsycl_indexer_scores_kv_batch(
        c: *mut RawCtx,
        q: *const f32,
        w: *const f32,
        index: *const c_void,
        score: *mut f32,
        heads: c_int,
        dim: c_int,
        pos: c_int,
        t: c_int,
        index_ty: c_int,
    ) -> c_int;
    fn rsycl_mqa_attend_kv(
        c: *mut RawCtx,
        q: *const f32,
        keys: *const c_void,
        values: *const c_void,
        ids: *const u32,
        scratch: *mut f32,
        out: *mut f32,
        heads: c_int,
        dim: c_int,
        n: c_int,
        k_ty: c_int,
        v_ty: c_int,
    ) -> c_int;
    fn rsycl_mqa_attend_prefill_kv(
        c: *mut RawCtx,
        q: *const f32,
        keys: *const c_void,
        values: *const c_void,
        ids: *const u32,
        scratch: *mut f32,
        out: *mut f32,
        heads: c_int,
        dim: c_int,
        pos: c_int,
        t: c_int,
        n: c_int,
        k_ty: c_int,
        v_ty: c_int,
    ) -> c_int;
    fn rsycl_kv_store(
        c: *mut RawCtx,
        src: *const f32,
        dst: *mut c_void,
        pos: c_int,
        rows: c_int,
        dim: c_int,
        ty: c_int,
    ) -> c_int;
}

pub(crate) fn kv_code(ty: GgmlType) -> Option<c_int> {
    match ty {
        GgmlType::F32 => Some(0),
        GgmlType::F16 => Some(1),
        GgmlType::Q8_0 => Some(2),
        _ => None,
    }
}

fn kv_row_bytes(dim: usize, ty: GgmlType) -> Option<usize> {
    match ty {
        GgmlType::F32 => Some(4 * dim),
        GgmlType::F16 => Some(2 * dim),
        GgmlType::Q8_0 if dim % 32 == 0 => Some((dim / 32) * 34),
        _ => None,
    }
}

fn need(b: &DeviceBuf, values: usize, what: &str) -> Result<()> {
    if b.bytes < 4 * values {
        return Err(SyclError::Shape(format!(
            "{what}: {} bytes for {values} values",
            b.bytes
        )));
    }
    Ok(())
}

impl SyclDevice {
    /// Stores `rows` f32 vectors of `dim` into `dst` starting at row `pos` in KV type `ty`.
    pub fn kv_store(
        &self,
        src: &DeviceBuf,
        dst: &DeviceBuf,
        pos: usize,
        rows: usize,
        dim: usize,
        ty: GgmlType,
    ) -> Result<()> {
        let code = kv_code(ty).ok_or_else(|| SyclError::Shape(format!("KV type {ty:?}")))?;
        let rb = kv_row_bytes(dim, ty)
            .ok_or_else(|| SyclError::Shape(format!("KV dim {dim} for {ty:?}")))?;
        need(src, rows * dim, "kv_store src")?;
        if dst.bytes < (pos + rows) * rb {
            return Err(SyclError::Shape(format!(
                "kv_store dst: {} bytes for {} rows of {rb} B",
                dst.bytes,
                pos + rows
            )));
        }
        // SAFETY: sizes checked above; all buffers belong to this context.
        chk("kv_store", unsafe {
            rsycl_kv_store(
                self.ctx.0,
                src.ptr as *const f32,
                dst.ptr,
                pos as c_int,
                rows as c_int,
                dim as c_int,
                code,
            )
        })
    }

    /// `score[c]` of the first `cells` cells of `index` (`[cell][dim]` in `F32`) against the
    /// queries `q` (`[head][dim]`) weighted by `weights` (one per head). Returns once enqueued.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_scores(
        &self,
        q: &DeviceBuf,
        weights: &DeviceBuf,
        index: &DeviceBuf,
        score: &DeviceBuf,
        heads: usize,
        dim: usize,
        cells: usize,
    ) -> Result<()> {
        self.indexer_scores_kv(q, weights, index, score, heads, dim, cells, GgmlType::F32)
    }

    /// Like [`Self::indexer_scores`] with `index` stored in `index_ty` (`F32` or `F16`).
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_scores_kv(
        &self,
        q: &DeviceBuf,
        weights: &DeviceBuf,
        index: &DeviceBuf,
        score: &DeviceBuf,
        heads: usize,
        dim: usize,
        cells: usize,
        index_ty: GgmlType,
    ) -> Result<()> {
        let code = match index_ty {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            _ => return Err(SyclError::Shape(format!("indexer KV type {index_ty:?}"))),
        };
        let rb = kv_row_bytes(dim, index_ty)
            .ok_or_else(|| SyclError::Shape(format!("indexer dim {dim}")))?;
        if heads == 0 || heads > 64 || dim % 16 != 0 || cells == 0 {
            return Err(SyclError::Shape(format!(
                "indexer: {heads} heads of {dim}, {cells} cells"
            )));
        }
        need(q, heads * dim, "indexer q")?;
        need(weights, heads, "indexer weights")?;
        if index.bytes < cells * rb {
            return Err(SyclError::Shape(format!(
                "indexer index: {} bytes for {cells} cells of {rb} B",
                index.bytes
            )));
        }
        need(score, cells, "indexer scores")?;
        // SAFETY: every buffer holds what the kernel touches (checked above) and belongs to this
        // context.
        chk("indexer_scores", unsafe {
            rsycl_indexer_scores_kv(
                self.ctx.0,
                q.ptr as *const f32,
                weights.ptr as *const f32,
                index.ptr,
                score.ptr as *mut f32,
                heads as c_int,
                dim as c_int,
                cells as c_int,
                code,
            )
        })
    }

    /// Batched indexer scores for `t` tokens starting at `pos` (`q` and `weights` offset by
    /// `tok_offset` tokens): writes `t × (pos + t)` f32 scores into `score`.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_scores_kv_batch(
        &self,
        q: &DeviceBuf,
        weights: &DeviceBuf,
        tok_offset: usize,
        index: &DeviceBuf,
        score: &DeviceBuf,
        heads: usize,
        dim: usize,
        pos: usize,
        t: usize,
        index_ty: GgmlType,
    ) -> Result<()> {
        let code = match index_ty {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            _ => return Err(SyclError::Shape(format!("indexer KV type {index_ty:?}"))),
        };
        let rb = kv_row_bytes(dim, index_ty)
            .ok_or_else(|| SyclError::Shape(format!("indexer dim {dim}")))?;
        let max_cells = pos + t;
        if heads == 0 || heads > 64 || dim % 16 != 0 || t == 0 {
            return Err(SyclError::Shape(format!(
                "indexer batch: {heads} heads of {dim}, pos {pos}, t {t}"
            )));
        }
        need(q, (tok_offset + t) * heads * dim, "indexer batch q")?;
        need(weights, (tok_offset + t) * heads, "indexer batch weights")?;
        if index.bytes < max_cells * rb {
            return Err(SyclError::Shape(format!(
                "indexer batch index: {} bytes for {max_cells} cells of {rb} B",
                index.bytes
            )));
        }
        need(score, t * max_cells, "indexer batch scores")?;
        // SAFETY: sizes checked above; all buffers belong to this context.
        chk("indexer_scores_batch", unsafe {
            let qp = (q.ptr as *const f32).add(tok_offset * heads * dim);
            let wp = (weights.ptr as *const f32).add(tok_offset * heads);
            rsycl_indexer_scores_kv_batch(
                self.ctx.0,
                qp,
                wp,
                index.ptr,
                score.ptr as *mut f32,
                heads as c_int,
                dim as c_int,
                pos as c_int,
                t as c_int,
                code,
            )
        })
    }

    /// Attention of the `heads` queries in `q` over the `n` cells `ids` of one key/value head
    /// (`F32` KV). Returns once enqueued.
    #[allow(clippy::too_many_arguments)]
    pub fn mqa_attend(
        &self,
        q: &DeviceBuf,
        keys: &DeviceBuf,
        values: &DeviceBuf,
        cells: &[u32],
        ids: &DeviceBuf,
        scratch: &DeviceBuf,
        out: &DeviceBuf,
        heads: usize,
        dim: usize,
    ) -> Result<()> {
        self.mqa_attend_kv(
            q,
            keys,
            values,
            Some(cells),
            cells.len(),
            ids,
            scratch,
            out,
            heads,
            dim,
            GgmlType::F32,
            GgmlType::F32,
        )
    }

    /// Like [`Self::mqa_attend`] with `keys` in `k_ty`, `values` in `v_ty`, and `cells = None`
    /// meaning dense `0..n` (no `ids` upload).
    #[allow(clippy::too_many_arguments)]
    pub fn mqa_attend_kv(
        &self,
        q: &DeviceBuf,
        keys: &DeviceBuf,
        values: &DeviceBuf,
        cells: Option<&[u32]>,
        n: usize,
        ids: &DeviceBuf,
        scratch: &DeviceBuf,
        out: &DeviceBuf,
        heads: usize,
        dim: usize,
        k_ty: GgmlType,
        v_ty: GgmlType,
    ) -> Result<()> {
        let kc = kv_code(k_ty).ok_or_else(|| SyclError::Shape(format!("K type {k_ty:?}")))?;
        let vc = kv_code(v_ty).ok_or_else(|| SyclError::Shape(format!("V type {v_ty:?}")))?;
        let krb = kv_row_bytes(dim, k_ty)
            .ok_or_else(|| SyclError::Shape(format!("K dim {dim} for {k_ty:?}")))?;
        let vrb = kv_row_bytes(dim, v_ty)
            .ok_or_else(|| SyclError::Shape(format!("V dim {dim} for {v_ty:?}")))?;
        if heads == 0 || dim == 0 || dim % 16 != 0 || n == 0 {
            return Err(SyclError::Shape(format!(
                "attention: {heads} heads of {dim}, {n} cells"
            )));
        }
        let cached = (keys.bytes / krb).min(values.bytes / vrb);
        let ids_ptr = match cells {
            Some(c) => {
                if c.len() != n || c.iter().any(|&id| id as usize >= cached) {
                    return Err(SyclError::Shape(format!("cell outside {cached}")));
                }
                need(ids, n, "attention ids")?;
                let raw: Vec<u8> = c.iter().flat_map(|id| id.to_le_bytes()).collect();
                ids.write_async(&raw)?;
                ids.ptr as *const u32
            }
            None => {
                if n > cached {
                    return Err(SyclError::Shape(format!("dense {n} outside {cached}")));
                }
                std::ptr::null()
            }
        };
        need(q, heads * dim, "attention q")?;
        need(scratch, heads * n, "attention scratch")?;
        need(out, heads * dim, "attention out")?;
        // SAFETY: sizes checked above, every id has its row in `keys` and `values`; all buffers
        // belong to this context.
        chk("mqa_attend", unsafe {
            rsycl_mqa_attend_kv(
                self.ctx.0,
                q.ptr as *const f32,
                keys.ptr,
                values.ptr,
                ids_ptr,
                scratch.ptr as *mut f32,
                out.ptr as *mut f32,
                heads as c_int,
                dim as c_int,
                n as c_int,
                kc,
                vc,
            )
        })
    }

    /// Batched MQA attention for `t` consecutive tokens starting at `pos` (reading `q` and writing
    /// `out` at token offset `tok_offset`).
    /// - `cells = None`: dense causal, token `tok` attends to `0 .. pos + tok + 1` (stride `pos + t`).
    /// - `cells = Some(flat)`: sparse, `flat` has `t * n` u32 cell ids (`n` per token).
    #[allow(clippy::too_many_arguments)]
    pub fn mqa_attend_prefill_kv(
        &self,
        q: &DeviceBuf,
        tok_offset: usize,
        keys: &DeviceBuf,
        values: &DeviceBuf,
        cells: Option<&[u32]>,
        pos: usize,
        t: usize,
        n: usize,
        ids: &DeviceBuf,
        scratch: &DeviceBuf,
        out: &DeviceBuf,
        heads: usize,
        dim: usize,
        k_ty: GgmlType,
        v_ty: GgmlType,
    ) -> Result<()> {
        let kc = kv_code(k_ty).ok_or_else(|| SyclError::Shape(format!("K type {k_ty:?}")))?;
        let vc = kv_code(v_ty).ok_or_else(|| SyclError::Shape(format!("V type {v_ty:?}")))?;
        let krb = kv_row_bytes(dim, k_ty)
            .ok_or_else(|| SyclError::Shape(format!("K dim {dim} for {k_ty:?}")))?;
        let vrb = kv_row_bytes(dim, v_ty)
            .ok_or_else(|| SyclError::Shape(format!("V dim {dim} for {v_ty:?}")))?;
        if heads == 0 || dim == 0 || dim % 16 != 0 || t == 0 || n == 0 {
            return Err(SyclError::Shape(format!(
                "attention prefill: {heads} heads of {dim}, t {t}, n {n}"
            )));
        }
        let cached = (keys.bytes / krb).min(values.bytes / vrb);
        let (stride, ids_ptr) = match cells {
            Some(flat) => {
                if flat.len() != t * n || flat.iter().any(|&id| id as usize >= cached) {
                    return Err(SyclError::Shape(format!("prefill cell outside {cached}")));
                }
                need(ids, t * n, "attention prefill ids")?;
                let raw: Vec<u8> = flat.iter().flat_map(|id| id.to_le_bytes()).collect();
                ids.write_async(&raw)?;
                (n, ids.ptr as *const u32)
            }
            None => {
                if pos + t > cached {
                    return Err(SyclError::Shape(format!(
                        "dense prefill {} outside {cached}",
                        pos + t
                    )));
                }
                (pos + t, std::ptr::null())
            }
        };
        need(q, (tok_offset + t) * heads * dim, "attention prefill q")?;
        need(scratch, t * heads * stride, "attention prefill scratch")?;
        need(out, (tok_offset + t) * heads * dim, "attention prefill out")?;
        // SAFETY: sizes checked above; all buffers belong to this context.
        chk("mqa_attend_prefill", unsafe {
            let qp = (q.ptr as *const f32).add(tok_offset * heads * dim);
            let op = (out.ptr as *mut f32).add(tok_offset * heads * dim);
            rsycl_mqa_attend_prefill_kv(
                self.ctx.0,
                qp,
                keys.ptr,
                values.ptr,
                ids_ptr,
                scratch.ptr as *mut f32,
                op,
                heads as c_int,
                dim as c_int,
                pos as c_int,
                t as c_int,
                n as c_int,
                kc,
                vc,
            )
        })
    }
}
