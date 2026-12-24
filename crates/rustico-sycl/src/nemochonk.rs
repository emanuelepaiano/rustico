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

    fn gdp(&self, dims: &GdpDims, b: &GdpBuffers<'_, DeviceBuf>, tokens: usize) -> Result<()> {
        SyclDevice::gdp(self, dims, b, tokens)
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
}
