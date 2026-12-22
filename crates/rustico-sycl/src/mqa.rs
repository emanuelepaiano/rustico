//! NemoChonk's sparse attention on the device (`cpp/mqa.cpp`): indexer scores and attention over
//! a list of cells. The host picks the cells (`reference::nemochonk::top_cells`).

use std::ffi::c_int;

use crate::{DeviceBuf, RawCtx, Result, SyclDevice, SyclError, chk};

unsafe extern "C" {
    fn rsycl_indexer_scores(
        c: *mut RawCtx,
        q: *const f32,
        w: *const f32,
        index: *const f32,
        score: *mut f32,
        heads: c_int,
        dim: c_int,
        cells: c_int,
    ) -> c_int;
    fn rsycl_mqa_attend(
        c: *mut RawCtx,
        q: *const f32,
        keys: *const f32,
        values: *const f32,
        ids: *const u32,
        scratch: *mut f32,
        out: *mut f32,
        heads: c_int,
        dim: c_int,
        n: c_int,
    ) -> c_int;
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
    /// `score[c]` of the first `cells` cells of `index` (`[cell][dim]`) against the queries `q`
    /// (`[head][dim]`) weighted by `weights` (one per head). All f32. Returns once enqueued.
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
        if heads == 0 || heads > 64 || dim % 16 != 0 || cells == 0 {
            return Err(SyclError::Shape(format!(
                "indexer: {heads} heads of {dim}, {cells} cells"
            )));
        }
        need(q, heads * dim, "indexer q")?;
        need(weights, heads, "indexer weights")?;
        need(index, cells * dim, "indexer index")?;
        need(score, cells, "indexer scores")?;
        // SAFETY: every buffer holds what the kernel touches (checked above) and belongs to this
        // context.
        chk("indexer_scores", unsafe {
            rsycl_indexer_scores(
                self.ctx.0,
                q.ptr as *const f32,
                weights.ptr as *const f32,
                index.ptr as *const f32,
                score.ptr as *mut f32,
                heads as c_int,
                dim as c_int,
                cells as c_int,
            )
        })
    }

    /// Attention of the `heads` queries in `q` over the `n` cells `ids` (u32, each below the
    /// number of cells `keys` and `values` hold) of one key/value head. `scratch` holds
    /// `heads × n` f32, `out` `heads × dim`. Returns once enqueued.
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
        let n = cells.len();
        if heads == 0 || dim == 0 || dim % 16 != 0 || n == 0 {
            return Err(SyclError::Shape(format!(
                "attention: {heads} heads of {dim}, {n} cells"
            )));
        }
        let cached = keys.bytes.min(values.bytes) / (4 * dim);
        if cells.iter().any(|&c| c as usize >= cached) {
            return Err(SyclError::Shape(format!("cell outside {cached}")));
        }
        need(q, heads * dim, "attention q")?;
        need(ids, n, "attention ids")?;
        need(scratch, heads * n, "attention scratch")?;
        need(out, heads * dim, "attention out")?;
        let raw: Vec<u8> = cells.iter().flat_map(|c| c.to_le_bytes()).collect();
        ids.write_async(&raw)?;
        // SAFETY: sizes checked above, every id has its row in `keys` and `values`; all buffers
        // belong to this context.
        chk("mqa_attend", unsafe {
            rsycl_mqa_attend(
                self.ctx.0,
                q.ptr as *const f32,
                keys.ptr as *const f32,
                values.ptr as *const f32,
                ids.ptr as *const u32,
                scratch.ptr as *mut f32,
                out.ptr as *mut f32,
                heads as c_int,
                dim as c_int,
                n as c_int,
            )
        })
    }
}
