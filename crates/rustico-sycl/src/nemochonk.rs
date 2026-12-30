//! The NemoChonk forward ([`rustico_nemochonk`]) on a SYCL device.

use std::ffi::c_int;

use rustico_gguf::GgmlType;
pub use rustico_nemochonk::{
    AfterLayer, Checkpoint, MoeStats, Trace, Usage, first_experts, most_used_experts,
};
use rustico_nemochonk::{GdpBuffers, GdpDims, NemoDevice};

use crate::{DeviceBuf, QuantType, RawCtx, Result, SyclDevice, SyclError, chk};

pub type NemoChonkSycl<'m> = rustico_nemochonk::NemoChonk<'m, SyclDevice>;
pub type State = rustico_nemochonk::State<DeviceBuf>;

unsafe extern "C" {
    fn rsycl_nc_stream_init(
        c: *mut RawCtx,
        x: *const f32,
        streams: *mut f32,
        n: c_int,
        ns: c_int,
    ) -> c_int;
    fn rsycl_nc_stream_read(
        c: *mut RawCtx,
        streams: *const f32,
        w: *const f32,
        x: *mut f32,
        n: c_int,
        ns: c_int,
    ) -> c_int;
    fn rsycl_nc_stream_read_rms_norm(
        c: *mut RawCtx,
        streams: *const f32,
        w: *const f32,
        norm: *const f32,
        y: *mut f32,
        tokens: c_int,
        n: c_int,
        ns: c_int,
        eps: f32,
    ) -> c_int;
    fn rsycl_nc_stream_write(
        c: *mut RawCtx,
        streams: *mut f32,
        mix: *const f32,
        write: *const f32,
        u: *const f32,
        n: c_int,
        ns: c_int,
    ) -> c_int;
    fn rsycl_nc_relu_sqr(c: *mut RawCtx, x: *mut f32, n: c_int, limit: f32) -> c_int;
    fn rsycl_nc_layer_norm(
        c: *mut RawCtx,
        x: *const f32,
        w: *const f32,
        b: *const f32,
        y: *mut f32,
        n: c_int,
        rows: c_int,
        eps: f32,
    ) -> c_int;
    fn rsycl_nc_add(c: *mut RawCtx, a: *const f32, b: *const f32, y: *mut f32, n: c_int) -> c_int;
    fn rsycl_nc_add_stream_write(
        c: *mut RawCtx,
        streams: *mut f32,
        mix: *const f32,
        write: *const f32,
        a: *const f32,
        b: *const f32,
        n: c_int,
        ns: c_int,
    ) -> c_int;
    fn rsycl_nc_combine_experts(
        c: *mut RawCtx,
        experts_out: *const f32,
        starts: *const u32,
        weights: *const f32,
        latent: *mut f32,
        tokens: c_int,
        dim: c_int,
    ) -> c_int;
    fn rsycl_argmax_rows(
        c: *mut RawCtx,
        x: *const f32,
        part_vals: *mut f32,
        part_ids: *mut u32,
        out_pairs: *mut u32,
        cols: c_int,
        rows: c_int,
        chunk: c_int,
    ) -> c_int;
}

fn ptr(b: &DeviceBuf) -> *const f32 {
    b.ptr as *const f32
}

fn ptr_mut(b: &DeviceBuf) -> *mut f32 {
    b.ptr as *mut f32
}

fn quant(ty: GgmlType) -> Option<QuantType> {
    Some(match ty {
        GgmlType::F32 => QuantType::F32,
        GgmlType::BF16 => QuantType::Bf16,
        GgmlType::Q8_0 => QuantType::Q8_0,
        GgmlType::Q5_K => QuantType::Q5K,
        GgmlType::Q6_K => QuantType::Q6K,
        GgmlType::Q4_K => QuantType::Q4K,
        _ => return None,
    })
}

// The callers (the forward) size every buffer for its chunk, heads and dimensions before the
// first call; the SAFETY comments below rely on that, as the kernels only take pointers. All
// buffers belong to this device's context.
impl NemoDevice for SyclDevice {
    type Buf = DeviceBuf;
    type Error = SyclError;

    fn shape_error(what: String) -> SyclError {
        SyclError::Shape(what)
    }

    fn alloc(&self, bytes: usize) -> Result<DeviceBuf> {
        SyclDevice::alloc(self, bytes)
    }

    fn buf_len(&self, b: &DeviceBuf) -> usize {
        b.len()
    }

    fn zero(&self, b: &DeviceBuf) -> Result<()> {
        SyclDevice::zero(self, b)
    }

    fn buf_write_at(&self, b: &DeviceBuf, offset: usize, data: &[u8]) -> Result<()> {
        b.write_at(offset, data)
    }

    fn buf_write_async(&self, b: &DeviceBuf, data: &[u8]) -> Result<()> {
        b.write_async(data)
    }

    fn buf_write_at_async(&self, b: &DeviceBuf, offset: usize, data: &[u8]) -> Result<()> {
        b.write_at_async(offset, data)
    }

    fn buf_read_at(&self, b: &DeviceBuf, offset: usize, out: &mut [u8]) -> Result<()> {
        b.read_at(offset, out)
    }

    fn copy(
        &self,
        src: &DeviceBuf,
        src_offset: usize,
        dst: &DeviceBuf,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        SyclDevice::copy(self, src, src_offset, dst, dst_offset, bytes)
    }

    fn wait(&self) -> Result<()> {
        SyclDevice::wait(self)
    }

    fn keep_input(&self, x: &DeviceBuf, rows: usize, cols: usize) {
        SyclDevice::keep_q8(self, x, rows, cols);
    }

    fn release_input(&self) {
        SyclDevice::release_q8(self);
    }

    fn weight_type_supported(&self, ty: GgmlType) -> bool {
        quant(ty).is_some()
    }

    fn matvec(
        &self,
        ty: GgmlType,
        w: &DeviceBuf,
        x: &DeviceBuf,
        y: &DeviceBuf,
        rows: usize,
        cols: usize,
        tokens: usize,
    ) -> Result<()> {
        let ty = quant(ty).ok_or_else(|| SyclError::Shape(format!("{ty:?} weights")))?;
        SyclDevice::matvec(self, ty, w, x, y, rows, cols, tokens, None)
    }

    fn repack_matrix(
        &self,
        ty: GgmlType,
        raw: &DeviceBuf,
        rows: usize,
        cols: usize,
    ) -> Result<Option<(DeviceBuf, DeviceBuf)>> {
        // Never quantize F32 tensors (routers / small projections / toy models) down to int8.
        if ty == GgmlType::F32
            || std::env::var_os("RUSTICO_SYCL_NO_DPAS").is_some()
            || !(16..=32768).contains(&rows)
            || cols < 128
            || cols % 128 != 0
        {
            return Ok(None);
        }
        let Some(q) = quant(ty).filter(|q| !q.needs_tables()) else {
            return Ok(None);
        };
        let n_pad = rows.div_ceil(16) * 16;
        let w_vnni = SyclDevice::alloc(self, n_pad * cols)?;
        let scale = SyclDevice::alloc(self, 4 * n_pad)?;
        SyclDevice::repack_i8(self, q, raw, &w_vnni, &scale, rows, cols, None)?;
        // Wait before caller drops `raw` (load-time only).
        SyclDevice::wait(self)?;
        Ok(Some((w_vnni, scale)))
    }

    fn matvec_repacked(
        &self,
        w: &DeviceBuf,
        scale: &DeviceBuf,
        x: &DeviceBuf,
        y: &DeviceBuf,
        rows: usize,
        cols: usize,
        tokens: usize,
    ) -> Result<()> {
        if tokens >= 16 && std::env::var_os("RUSTICO_SYCL_NO_PREFILL_XMX").is_none() {
            SyclDevice::dpas_i8_prefill(self, w, scale, x, y, rows, cols, tokens)
        } else {
            SyclDevice::dpas_i8(self, w, scale, x, y, rows, cols, tokens, false)
        }
    }

    fn rms_norm(
        &self,
        x: &DeviceBuf,
        weight: &DeviceBuf,
        y: &DeviceBuf,
        tokens: usize,
        n: usize,
        eps: f32,
    ) -> Result<()> {
        SyclDevice::rms_norm(self, x, Some((weight, 1)), y, tokens, n, eps)
    }

    fn stream_init(&self, x: &DeviceBuf, streams: &DeviceBuf, n: usize, ns: usize) -> Result<()> {
        // SAFETY: see above.
        chk("stream_init", unsafe {
            rsycl_nc_stream_init(
                self.ctx.0,
                ptr(x),
                ptr_mut(streams),
                n as c_int,
                ns as c_int,
            )
        })
    }

    fn stream_read(
        &self,
        streams: &DeviceBuf,
        w: &DeviceBuf,
        x: &DeviceBuf,
        n: usize,
        ns: usize,
    ) -> Result<()> {
        // SAFETY: see above.
        chk("stream_read", unsafe {
            rsycl_nc_stream_read(
                self.ctx.0,
                ptr(streams),
                ptr(w),
                ptr_mut(x),
                n as c_int,
                ns as c_int,
            )
        })
    }

    fn stream_read_rms_norm(
        &self,
        streams: &DeviceBuf,
        w: &DeviceBuf,
        norm: &DeviceBuf,
        _sum: &DeviceBuf,
        y: &DeviceBuf,
        tokens: usize,
        n: usize,
        ns: usize,
        eps: f32,
    ) -> Result<()> {
        // SAFETY: see above.
        chk("stream_read_rms_norm", unsafe {
            rsycl_nc_stream_read_rms_norm(
                self.ctx.0,
                ptr(streams),
                ptr(w),
                ptr(norm),
                ptr_mut(y),
                tokens as c_int,
                n as c_int,
                ns as c_int,
                eps,
            )
        })
    }

    fn stream_write(
        &self,
        streams: &DeviceBuf,
        mix: &DeviceBuf,
        write: &DeviceBuf,
        update: &DeviceBuf,
        n: usize,
        ns: usize,
    ) -> Result<()> {
        // SAFETY: see above.
        chk("stream_write", unsafe {
            rsycl_nc_stream_write(
                self.ctx.0,
                ptr_mut(streams),
                ptr(mix),
                ptr(write),
                ptr(update),
                n as c_int,
                ns as c_int,
            )
        })
    }

    fn relu_sqr(&self, x: &DeviceBuf, n: usize, limit: f32) -> Result<()> {
        // SAFETY: see above.
        chk("relu_sqr", unsafe {
            rsycl_nc_relu_sqr(self.ctx.0, ptr_mut(x), n as c_int, limit)
        })
    }

    fn layer_norm(
        &self,
        x: &DeviceBuf,
        weight: &DeviceBuf,
        bias: &DeviceBuf,
        y: &DeviceBuf,
        n: usize,
        rows: usize,
        eps: f32,
    ) -> Result<()> {
        // SAFETY: see above.
        chk("layer_norm", unsafe {
            rsycl_nc_layer_norm(
                self.ctx.0,
                ptr(x),
                ptr(weight),
                ptr(bias),
                ptr_mut(y),
                n as c_int,
                rows as c_int,
                eps,
            )
        })
    }

    fn add(&self, a: &DeviceBuf, b: &DeviceBuf, y: &DeviceBuf, n: usize) -> Result<()> {
        // SAFETY: see above.
        chk("add", unsafe {
            rsycl_nc_add(self.ctx.0, ptr(a), ptr(b), ptr_mut(y), n as c_int)
        })
    }

    fn add_stream_write(
        &self,
        streams: &DeviceBuf,
        mix: &DeviceBuf,
        write: &DeviceBuf,
        a: &DeviceBuf,
        b: &DeviceBuf,
        _y: &DeviceBuf,
        n: usize,
        ns: usize,
    ) -> Result<()> {
        // SAFETY: see above.
        chk("add_stream_write", unsafe {
            rsycl_nc_add_stream_write(
                self.ctx.0,
                ptr_mut(streams),
                ptr(mix),
                ptr(write),
                ptr(a),
                ptr(b),
                n as c_int,
                ns as c_int,
            )
        })
    }

    fn gdp(&self, dims: &GdpDims, b: &GdpBuffers<'_, DeviceBuf>, tokens: usize) -> Result<()> {
        SyclDevice::gdp(self, dims, b, tokens)
    }

    fn kv_type_supported(&self, ty: GgmlType) -> bool {
        crate::mqa::kv_code(ty).is_some()
    }

    fn kv_store(
        &self,
        src: &DeviceBuf,
        dst: &DeviceBuf,
        pos: usize,
        rows: usize,
        dim: usize,
        ty: GgmlType,
    ) -> Result<()> {
        SyclDevice::kv_store(self, src, dst, pos, rows, dim, ty)
    }

    fn indexer_scores(
        &self,
        q: &DeviceBuf,
        weights: &DeviceBuf,
        index: &DeviceBuf,
        score: &DeviceBuf,
        heads: usize,
        dim: usize,
        cells: usize,
    ) -> Result<()> {
        SyclDevice::indexer_scores(self, q, weights, index, score, heads, dim, cells)
    }

    fn indexer_scores_kv(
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
        SyclDevice::indexer_scores_kv(self, q, weights, index, score, heads, dim, cells, index_ty)
    }

    fn indexer_scores_kv_batch(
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
    ) -> Result<bool> {
        SyclDevice::indexer_scores_kv_batch(
            self, q, weights, tok_offset, index, score, heads, dim, pos, t, index_ty,
        )?;
        Ok(true)
    }

    fn mqa_attend(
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
        SyclDevice::mqa_attend(self, q, keys, values, cells, ids, scratch, out, heads, dim)
    }

    fn mqa_attend_kv(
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
        SyclDevice::mqa_attend_kv(
            self, q, keys, values, cells, n, ids, scratch, out, heads, dim, k_ty, v_ty,
        )
    }

    fn mqa_attend_prefill_kv(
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
    ) -> Result<bool> {
        SyclDevice::mqa_attend_prefill_kv(
            self, q, tok_offset, keys, values, cells, pos, t, n, ids, scratch, out, heads, dim,
            k_ty, v_ty,
        )?;
        Ok(true)
    }

    fn mxfp4_scratch_bytes(&self, latent: usize, hidden: usize, n: usize, tokens: usize) -> usize {
        crate::mxfp4_scratch_bytes(latent, hidden, n, tokens)
    }

    fn mxfp4_experts(
        &self,
        up: &DeviceBuf,
        down: &DeviceBuf,
        latent: usize,
        hidden: usize,
        pairs: &[(u32, u32)],
        tokens: usize,
        x: &DeviceBuf,
        out: &DeviceBuf,
        pair_buf: &DeviceBuf,
        scratch: &DeviceBuf,
        limit: f32,
    ) -> Result<()> {
        SyclDevice::mxfp4_experts(
            self, up, down, latent, hidden, pairs, tokens, x, out, pair_buf, scratch, limit,
        )
    }

    fn combine_experts(
        &self,
        experts_out: &DeviceBuf,
        starts: &[u32],
        weights: &[f32],
        meta: &DeviceBuf,
        latent: &DeviceBuf,
        tokens: usize,
        dim: usize,
    ) -> Result<bool> {
        let mut raw = Vec::with_capacity(4 * (starts.len() + weights.len()));
        for &s in starts {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        for &w in weights {
            raw.extend_from_slice(&w.to_le_bytes());
        }
        if meta.bytes < raw.len() {
            return Err(SyclError::Shape("combine_meta too small".into()));
        }
        meta.write_async(&raw)?;
        let starts_ptr = meta.ptr as *const u32;
        // SAFETY: `meta.bytes >= 4 * (starts.len() + weights.len())` checked above; `experts_out`
        // and `latent` are sized by the caller for `tokens` and `dim`.
        chk("combine_experts", unsafe {
            let weights_ptr = starts_ptr.add(starts.len()) as *const f32;
            rsycl_nc_combine_experts(
                self.ctx.0,
                ptr(experts_out),
                starts_ptr,
                weights_ptr,
                ptr_mut(latent),
                tokens as c_int,
                dim as c_int,
            )
        })?;
        Ok(true)
    }

    fn argmax_row(&self, x: &DeviceBuf, cols: usize, scratch: &DeviceBuf) -> Result<Option<u32>> {
        let mut id = [0u32; 1];
        if <Self as NemoDevice>::argmax_rows(self, x, cols, 1, scratch, &mut id)? {
            Ok(Some(id[0]))
        } else {
            Ok(None)
        }
    }

    fn argmax_rows(
        &self,
        x: &DeviceBuf,
        cols: usize,
        rows: usize,
        scratch: &DeviceBuf,
        out: &mut [u32],
    ) -> Result<bool> {
        const CHUNK: usize = 16384;
        if rows == 0 || out.len() < rows {
            return Err(SyclError::Shape("argmax_rows output too small".into()));
        }
        let parts = cols.div_ceil(CHUNK);
        let need_u32 = rows * (2 * parts + 2);
        if scratch.bytes < 4 * need_u32 {
            return Err(SyclError::Shape("argmax_rows scratch too small".into()));
        }
        let base = scratch.ptr as *mut u32;
        // SAFETY: `scratch.bytes >= 4 * rows * (2 * parts + 2)` checked above; `x` holds
        // `rows * cols` f32.
        chk("argmax_rows", unsafe {
            let part_vals = base as *mut f32;
            let part_ids = base.add(rows * parts);
            let out_pairs = base.add(2 * rows * parts);
            rsycl_argmax_rows(
                self.ctx.0,
                ptr(x),
                part_vals,
                part_ids,
                out_pairs,
                cols as c_int,
                rows as c_int,
                CHUNK as c_int,
            )
        })?;
        let mut raw = vec![0u8; 8 * rows];
        scratch.read_at(4 * 2 * rows * parts, &mut raw)?;
        for (r, slot) in out.iter_mut().take(rows).enumerate() {
            *slot =
                u32::from_le_bytes([raw[8 * r], raw[8 * r + 1], raw[8 * r + 2], raw[8 * r + 3]]);
        }
        Ok(true)
    }

    fn steer_streams(
        &self,
        streams: &DeviceBuf,
        dir: &DeviceBuf,
        scale: f32,
        mode: u32,
        t: usize,
        n_embd: usize,
        ns: usize,
    ) -> Result<()> {
        if scale == 0.0 || t == 0 || n_embd == 0 || ns == 0 {
            return Ok(());
        }
        unsafe extern "C" {
            fn rsycl_nemo_steer_streams(
                c: *mut crate::RawCtx,
                streams: *mut f32,
                dir: *const f32,
                scale: f32,
                mode: c_int,
                t: c_int,
                e: c_int,
                ns: c_int,
            ) -> c_int;
        }
        // SAFETY: `streams` holds `t * n_embd * ns` f32s and `dir` holds `n_embd` f32s on device.
        chk("nemo_steer_streams", unsafe {
            rsycl_nemo_steer_streams(
                self.ctx.0,
                streams.ptr.cast::<f32>(),
                dir.ptr.cast::<f32>(),
                scale,
                mode as c_int,
                t as c_int,
                n_embd as c_int,
                ns as c_int,
            )
        })
    }
}
