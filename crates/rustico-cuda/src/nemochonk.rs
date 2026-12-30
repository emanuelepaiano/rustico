//! The NemoChonk forward ([`rustico_nemochonk`]) on a CUDA device: its own kernels
//! (`kernels/nemochonk.cu`) and the backend's matmul for the dense projections.

use std::cell::RefCell;

use cudarc::driver::{LaunchConfig, PushKernelArg, result, sys};
use rustico_gguf::GgmlType;
use rustico_nemochonk::{GdpBuffers, GdpDims, NemoDevice, gdp_scratch_len, kv_row_bytes};

use crate::device::{Device, Stream};
use crate::kernels::Kernels;
use crate::pool::{DeviceBuf, MemPool};
use crate::quant::{Blas, WView, matmul_view};
use crate::{CudaError, Result};

pub use rustico_nemochonk::{
    AfterLayer, Checkpoint, MoeStats, Trace, Usage, first_experts, most_used_experts,
};

pub type NemoChonkCuda<'m> = rustico_nemochonk::NemoChonk<'m, CudaNemo>;

/// Device memory the pool leaves to the driver and cuBLAS.
const MARGIN: usize = 256 << 20;

/// A device buffer and its address. The forward runs on one stream, which orders every use.
pub struct NemoBuf {
    buf: RefCell<DeviceBuf>,
    ptr: u64,
    len: usize,
}

pub struct CudaNemo {
    device: Device,
    kernels: Kernels,
    stream: Stream,
    pool: MemPool,
    blas: RefCell<Blas>,
    group_buf: RefCell<Option<NemoBuf>>,
}

fn check(ok: bool, what: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(CudaError::Kernel(format!("nemochonk: {what}")))
    }
}

fn driver(e: cudarc::driver::DriverError) -> CudaError {
    CudaError::Kernel(format!("nemochonk: {e:?}"))
}

impl CudaNemo {
    pub fn new(ordinal: usize) -> Result<Self> {
        let device = Device::new(ordinal)?;
        let kernels = Kernels::load(&device)?;
        let stream = device.default_stream();
        let (free, _) = device.mem_info()?;
        let pool = MemPool::new(&device, free.saturating_sub(MARGIN));
        let blas = RefCell::new(Blas::new(&pool, &stream)?);
        Ok(Self {
            device,
            kernels,
            stream,
            pool,
            blas,
            group_buf: RefCell::new(None),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Launches `name` with the buffers' addresses, then the words, as its arguments.
    fn run(
        &self,
        name: &'static str,
        buffers: &[&NemoBuf],
        words: &[u32],
        grid: [usize; 2],
        threads: u32,
    ) -> Result<()> {
        let f = self.kernels.function("nemochonk", name)?;
        let pointers: Vec<u64> = buffers.iter().map(|b| b.ptr).collect();
        let mut launch = self.stream.inner.launch_builder(&f);
        for p in &pointers {
            launch.arg(p);
        }
        for w in words {
            launch.arg(w);
        }
        let config = LaunchConfig {
            grid_dim: (grid[0] as u32, grid[1] as u32, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the arguments match the kernel's signature (pointers, then words) and every
        // caller checks that the buffers hold what the dimensions say.
        unsafe { launch.launch(config) }.map_err(driver)?;
        Ok(())
    }

    /// A launch whose threads split `n` elements among themselves.
    fn each(
        &self,
        name: &'static str,
        buffers: &[&NemoBuf],
        words: &[u32],
        n: usize,
    ) -> Result<()> {
        let blocks = n
            .div_ceil(256)
            .clamp(1, 8 * self.device.info().sm_count.max(1) as usize);
        self.run(name, buffers, words, [blocks, 1], 256)
    }
}

impl NemoDevice for CudaNemo {
    type Buf = NemoBuf;
    type Error = CudaError;

    fn shape_error(what: String) -> CudaError {
        CudaError::Kernel(what)
    }

    fn alloc(&self, bytes: usize) -> Result<NemoBuf> {
        // the kernels read whole words
        let buf = self
            .pool
            .alloc(bytes.next_multiple_of(4) + 8, &self.stream)?;
        let ptr = buf.dptr(&self.stream);
        Ok(NemoBuf {
            buf: RefCell::new(buf),
            ptr,
            len: bytes,
        })
    }

    fn buf_len(&self, b: &NemoBuf) -> usize {
        b.len
    }

    fn zero(&self, b: &NemoBuf) -> Result<()> {
        b.buf.borrow_mut().zero(&self.stream)
    }

    fn buf_write_at(&self, b: &NemoBuf, offset: usize, data: &[u8]) -> Result<()> {
        check(offset + data.len() <= b.len, "write past the buffer")?;
        // SAFETY: the range is this buffer's (checked); the copy is awaited before returning.
        unsafe { b.buf.borrow().write_shared(offset, data, &self.stream) }
    }

    fn buf_write_async(&self, b: &NemoBuf, data: &[u8]) -> Result<()> {
        self.buf_write_at(b, 0, data)
    }

    fn buf_read_at(&self, b: &NemoBuf, offset: usize, out: &mut [u8]) -> Result<()> {
        check(offset + out.len() <= b.len, "read past the buffer")?;
        if out.is_empty() {
            return Ok(());
        }
        self.device.ctx().bind_to_thread().map_err(driver)?;
        // SAFETY: the source range is this buffer's (checked) and `out` is written before the
        // stream is synchronized just below.
        unsafe {
            result::memcpy_dtoh_async(out, b.ptr + offset as u64, self.stream.inner.cu_stream())
        }
        .map_err(driver)?;
        self.stream.synchronize()
    }

    fn copy(
        &self,
        src: &NemoBuf,
        src_offset: usize,
        dst: &NemoBuf,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        check(
            src_offset + bytes <= src.len && dst_offset + bytes <= dst.len,
            "copy out of range",
        )?;
        if bytes == 0 {
            return Ok(());
        }
        self.device.ctx().bind_to_thread().map_err(driver)?;
        // SAFETY: both ranges are inside their buffers (checked), which live until the stream
        // is synchronized (the pool waits before it frees).
        unsafe {
            sys::cuMemcpyDtoDAsync_v2(
                dst.ptr + dst_offset as u64,
                src.ptr + src_offset as u64,
                bytes,
                self.stream.inner.cu_stream(),
            )
        }
        .result()
        .map_err(driver)
    }

    fn wait(&self) -> Result<()> {
        self.stream.synchronize()
    }

    fn weight_type_supported(&self, ty: GgmlType) -> bool {
        matches!(
            ty,
            GgmlType::F32
                | GgmlType::BF16
                | GgmlType::Q8_0
                | GgmlType::Q4_K
                | GgmlType::Q5_K
                | GgmlType::Q6_K
        )
    }

    fn matvec(
        &self,
        ty: GgmlType,
        w: &NemoBuf,
        x: &NemoBuf,
        y: &NemoBuf,
        rows: usize,
        cols: usize,
        tokens: usize,
    ) -> Result<()> {
        let row_bytes = ty
            .row_bytes(cols as u64)
            .ok_or_else(|| Self::shape_error("columns not a whole block".into()))?
            as usize;
        check(
            w.len >= rows * row_bytes && x.len >= 4 * tokens * cols && y.len >= 4 * tokens * rows,
            "matvec buffers",
        )?;
        let (w, x) = (w.buf.borrow(), x.buf.borrow());
        let mut y = y.buf.borrow_mut();
        let view = WView {
            ty,
            rows,
            cols,
            row_bytes,
            data: w.raw().slice(..rows * row_bytes),
        };
        matmul_view(
            &self.kernels,
            &mut self.blas.borrow_mut(),
            &mut y.raw_mut().slice_mut(..4 * tokens * rows),
            &view,
            &x.raw().slice(..4 * tokens * cols),
            tokens,
            &self.stream,
        )
    }

    fn rms_norm(
        &self,
        x: &NemoBuf,
        weight: &NemoBuf,
        y: &NemoBuf,
        tokens: usize,
        n: usize,
        eps: f32,
    ) -> Result<()> {
        self.run(
            "nc_rms_norm",
            &[x, weight, y],
            &[n as u32, eps.to_bits()],
            [tokens, 1],
            256,
        )
    }

    fn stream_init(&self, x: &NemoBuf, streams: &NemoBuf, n: usize, ns: usize) -> Result<()> {
        self.each(
            "nc_stream_init",
            &[x, streams],
            &[n as u32, ns as u32],
            n * ns,
        )
    }

    fn stream_read(
        &self,
        streams: &NemoBuf,
        w: &NemoBuf,
        x: &NemoBuf,
        n: usize,
        ns: usize,
    ) -> Result<()> {
        self.each(
            "nc_stream_read",
            &[streams, w, x],
            &[n as u32, ns as u32],
            n,
        )
    }

    fn stream_write(
        &self,
        streams: &NemoBuf,
        mix: &NemoBuf,
        write: &NemoBuf,
        update: &NemoBuf,
        n: usize,
        ns: usize,
    ) -> Result<()> {
        check(ns <= 8, "more than 8 streams")?;
        self.each(
            "nc_stream_write",
            &[streams, mix, write, update],
            &[n as u32, ns as u32],
            n,
        )
    }

    fn relu_sqr(&self, x: &NemoBuf, n: usize, limit: f32) -> Result<()> {
        self.each("nc_relu_sqr", &[x], &[n as u32, limit.to_bits()], n)
    }

    fn layer_norm(
        &self,
        x: &NemoBuf,
        weight: &NemoBuf,
        bias: &NemoBuf,
        y: &NemoBuf,
        n: usize,
        rows: usize,
        eps: f32,
    ) -> Result<()> {
        self.run(
            "nc_layer_norm",
            &[x, weight, bias, y],
            &[n as u32, eps.to_bits()],
            [rows, 1],
            256,
        )
    }

    fn add(&self, a: &NemoBuf, b: &NemoBuf, y: &NemoBuf, n: usize) -> Result<()> {
        self.each("nc_add", &[a, b, y], &[n as u32], n)
    }

    fn gdp(&self, d: &GdpDims, b: &GdpBuffers<'_, NemoBuf>, tokens: usize) -> Result<()> {
        let (groups, n, v) = (d.groups, d.state, d.value);
        check(
            tokens > 0
                && n <= 128
                && v <= n
                && (2..=8).contains(&d.kernel)
                && b.scratch.len >= 4 * gdp_scratch_len(d, tokens),
            "GDP shape",
        )?;
        let words = [
            groups as u32,
            n as u32,
            v as u32,
            d.steps as u32,
            d.kernel as u32,
            tokens as u32,
            d.decay_min.unwrap_or(0.0).to_bits(),
            d.rms_eps.to_bits(),
        ];
        let channels = d.channels();
        self.each(
            "nc_gdp_conv",
            &[b.q, b.k, b.v, b.conv, b.conv_state, b.scratch],
            &words,
            tokens * channels,
        )?;
        self.each(
            "nc_gdp_hist",
            &[b.q, b.k, b.v, b.conv_state],
            &words,
            channels,
        )?;
        self.run(
            "nc_gdp_norm",
            &[b.scratch],
            &words,
            [groups * (1 + d.steps), tokens],
            32,
        )?;
        self.run(
            "nc_gdp_rec",
            &[b.scratch, b.ssm, b.alpha, b.beta, b.gate, b.dt, b.a],
            &words,
            [n, groups],
            32,
        )?;
        self.run(
            "nc_gdp_rms",
            &[b.scratch, b.norm, b.out],
            &words,
            [groups, tokens],
            32,
        )
    }

    fn kv_type_supported(&self, ty: GgmlType) -> bool {
        matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::Q8_0)
    }

    fn kv_store(
        &self,
        src: &NemoBuf,
        dst: &NemoBuf,
        pos: usize,
        rows: usize,
        dim: usize,
        ty: GgmlType,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let row_bytes = kv_row_bytes(dim, ty)
            .ok_or_else(|| CudaError::Kernel(format!("nemochonk: unsupported KV {ty:?}/{dim}")))?;
        check(
            src.len >= 4 * rows * dim && dst.len >= (pos + rows) * row_bytes,
            "kv_store shape",
        )?;
        match ty {
            GgmlType::F32 => self.copy(src, 0, dst, pos * row_bytes, rows * row_bytes),
            GgmlType::F16 => self.each(
                "nc_kv_store_f16",
                &[src, dst],
                &[pos as u32, rows as u32, dim as u32],
                rows * dim,
            ),
            GgmlType::Q8_0 => {
                let total_blocks = rows * (dim / 32);
                self.run(
                    "nc_kv_store_q8_0",
                    &[src, dst],
                    &[pos as u32, rows as u32, dim as u32],
                    [total_blocks.div_ceil(8), 1],
                    256,
                )
            }
            _ => Err(CudaError::Kernel(format!("nemochonk: KV type {ty:?}"))),
        }
    }

    fn indexer_scores(
        &self,
        q: &NemoBuf,
        weights: &NemoBuf,
        index: &NemoBuf,
        score: &NemoBuf,
        heads: usize,
        dim: usize,
        cells: usize,
    ) -> Result<()> {
        self.indexer_scores_kv(q, weights, index, score, heads, dim, cells, GgmlType::F32)
    }

    fn indexer_scores_kv(
        &self,
        q: &NemoBuf,
        weights: &NemoBuf,
        index: &NemoBuf,
        score: &NemoBuf,
        heads: usize,
        dim: usize,
        cells: usize,
        index_ty: GgmlType,
    ) -> Result<()> {
        let ty_code: u32 = match index_ty {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            _ => {
                return Err(CudaError::Kernel(format!(
                    "nemochonk: unsupported indexer KV {index_ty:?}"
                )));
            }
        };
        let row_bytes = kv_row_bytes(dim, index_ty).ok_or_else(|| {
            CudaError::Kernel(format!("nemochonk: indexer shape {index_ty:?}/{dim}"))
        })?;
        check(
            cells > 0 && score.len >= 4 * cells && index.len >= cells * row_bytes,
            "indexer shape",
        )?;
        if ty_code == 0 {
            self.run(
                "nc_mqa_index",
                &[q, weights, index, score],
                &[heads as u32, dim as u32],
                [cells, 1],
                32,
            )
        } else {
            self.run(
                "nc_mqa_index_kv",
                &[q, weights, index, score],
                &[heads as u32, dim as u32, ty_code],
                [cells, 1],
                32,
            )
        }
    }

    fn mqa_attend(
        &self,
        q: &NemoBuf,
        keys: &NemoBuf,
        values: &NemoBuf,
        cells: &[u32],
        ids: &NemoBuf,
        scratch: &NemoBuf,
        out: &NemoBuf,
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

    fn mqa_attend_kv(
        &self,
        q: &NemoBuf,
        keys: &NemoBuf,
        values: &NemoBuf,
        cells: Option<&[u32]>,
        n: usize,
        ids: &NemoBuf,
        scratch: &NemoBuf,
        out: &NemoBuf,
        heads: usize,
        dim: usize,
        k_ty: GgmlType,
        v_ty: GgmlType,
    ) -> Result<()> {
        let code = |ty: GgmlType| -> Result<u32> {
            match ty {
                GgmlType::F32 => Ok(0),
                GgmlType::F16 => Ok(1),
                GgmlType::Q8_0 => Ok(2),
                _ => Err(CudaError::Kernel(format!(
                    "nemochonk: unsupported KV type {ty:?}"
                ))),
            }
        };
        let (k_code, v_code) = (code(k_ty)?, code(v_ty)?);
        let k_row = kv_row_bytes(dim, k_ty)
            .ok_or_else(|| CudaError::Kernel(format!("nemochonk: K shape {k_ty:?}/{dim}")))?;
        let v_row = kv_row_bytes(dim, v_ty)
            .ok_or_else(|| CudaError::Kernel(format!("nemochonk: V shape {v_ty:?}/{dim}")))?;
        let dense: u32 = match cells {
            Some(c) => {
                check(
                    c.len() == n
                        && n > 0
                        && ids.len >= 4 * n
                        && c.iter().all(|&i| {
                            (i as usize + 1) * k_row <= keys.len
                                && (i as usize + 1) * v_row <= values.len
                        }),
                    "attention shape",
                )?;
                let bytes: Vec<u8> = c.iter().flat_map(|i| i.to_le_bytes()).collect();
                self.buf_write_at(ids, 0, &bytes)?;
                0
            }
            None => {
                check(
                    n > 0 && n * k_row <= keys.len && n * v_row <= values.len,
                    "attention shape",
                )?;
                1
            }
        };
        check(
            scratch.len >= 4 * heads * n && out.len >= 4 * heads * dim,
            "attention buffers",
        )?;
        self.run(
            "nc_mqa_logits_kv",
            &[q, keys, ids, scratch],
            &[n as u32, dim as u32, k_code, dense],
            [n, heads],
            32,
        )?;
        self.run("nc_mqa_softmax", &[scratch], &[n as u32], [heads, 1], 256)?;
        self.each(
            "nc_mqa_values_kv",
            &[values, ids, scratch, out],
            &[n as u32, dim as u32, heads as u32, v_code, dense],
            heads * dim,
        )
    }

    fn mxfp4_scratch_bytes(&self, latent: usize, hidden: usize, n: usize, tokens: usize) -> usize {
        // h (f32), one f32 scale and 32 int8 per block
        let blocks = tokens * (latent / 32) + n * (hidden / 32);
        4 * n * hidden + 36 * blocks
    }

    fn mxfp4_experts(
        &self,
        up: &NemoBuf,
        down: &NemoBuf,
        latent: usize,
        hidden: usize,
        pairs: &[(u32, u32)],
        tokens: usize,
        x: &NemoBuf,
        out: &NemoBuf,
        pair_buf: &NemoBuf,
        scratch: &NemoBuf,
        limit: f32,
    ) -> Result<()> {
        let n = pairs.len();
        check(
            n > 0 && tokens > 0 && latent % 32 == 0 && hidden % 32 == 0,
            "expert shape",
        )?;
        let expert = hidden * latent / 32 * 17;
        let n_expert = up.len.min(down.len) / expert;
        check(
            pairs
                .iter()
                .all(|&(e, t)| (e as usize) < n_expert && (t as usize) < tokens),
            "expert or token out of range",
        )?;
        check(
            x.len >= 4 * tokens * latent
                && out.len >= 4 * n * latent
                && scratch.len >= self.mxfp4_scratch_bytes(latent, hidden, n, tokens),
            "expert buffers",
        )?;
        let (bl, bh) = (latent / 32, hidden / 32);
        let (xb, hb) = (tokens * bl, n * bh);
        // scratch: h, the scales of x and h (f32), then their int8 values (offsets in f32)
        let xd = n * hidden;
        let hd = xd + xb;
        let xq = hd + hb;
        let hq = xq + 8 * xb;
        let quantize = |source: &NemoBuf, count: usize, q_off: usize, d_off: usize| {
            self.run(
                "nc_mxfp4_quant",
                &[source, scratch],
                &[count as u32, 4 * q_off as u32, d_off as u32],
                [count.div_ceil(8), 1],
                256,
            )
        };
        // When `tokens > 1` (prefill / speculative verify), group pairs sharing an expert (up to 8
        // tokens per group) so each 17-byte MXFP4 weight block is decoded ONCE in registers.
        if tokens > 1 && n > 1 {
            let mut by_exp: Vec<(u32, u32, u32)> = pairs
                .iter()
                .enumerate()
                .map(|(p, &(e, tok))| (e, tok, p as u32))
                .collect();
            by_exp.sort_unstable_by_key(|&(e, tok, _)| (e, tok));
            let mut groups: Vec<u32> = Vec::new();
            let mut i = 0;
            while i < by_exp.len() {
                let exp = by_exp[i].0;
                let mut cnt = 0usize;
                let mut toks = [0u32; 8];
                let mut pids = [0u32; 8];
                while i + cnt < by_exp.len() && by_exp[i + cnt].0 == exp && cnt < 8 {
                    toks[cnt] = by_exp[i + cnt].1;
                    pids[cnt] = by_exp[i + cnt].2;
                    cnt += 1;
                }
                groups.push(exp);
                groups.push(cnt as u32);
                groups.extend_from_slice(&toks);
                groups.extend_from_slice(&pids);
                i += cnt;
            }
            let n_groups = groups.len() / 18;
            if n_groups < n {
                let need = groups.len() * 4;
                let mut gb_ref = self.group_buf.borrow_mut();
                if gb_ref.as_ref().is_none_or(|b| b.len < need) {
                    *gb_ref = Some(self.alloc(need)?);
                }
                let gbuf = gb_ref.as_ref().expect("allocated above");
                let raw: Vec<u8> = groups.iter().flat_map(|v| v.to_le_bytes()).collect();
                self.buf_write_at(gbuf, 0, &raw)?;
                quantize(x, xb, xq, xd)?;
                self.run(
                    "nc_mxfp4_mv_grouped",
                    &[up, gbuf, scratch, scratch],
                    &[
                        hidden as u32,
                        bl as u32,
                        xq as u32,
                        xd as u32,
                        0,
                        limit.to_bits(),
                    ],
                    [hidden.div_ceil(8), n_groups],
                    256,
                )?;
                quantize(scratch, hb, hq, hd)?;
                return self.run(
                    "nc_mxfp4_mv_grouped",
                    &[down, gbuf, scratch, out],
                    &[
                        latent as u32,
                        bh as u32,
                        hq as u32,
                        hd as u32,
                        1,
                        limit.to_bits(),
                    ],
                    [latent.div_ceil(8), n_groups],
                    256,
                );
            }
        }
        let raw: Vec<u8> = pairs
            .iter()
            .flat_map(|&(e, t)| [e, t])
            .flat_map(u32::to_le_bytes)
            .collect();
        self.buf_write_at(pair_buf, 0, &raw)?;
        quantize(x, xb, xq, xd)?;
        self.run(
            "nc_mxfp4_mv",
            &[up, pair_buf, scratch, scratch],
            &[
                hidden as u32,
                bl as u32,
                xq as u32,
                xd as u32,
                0,
                limit.to_bits(),
            ],
            [hidden.div_ceil(8), n],
            256,
        )?;
        quantize(scratch, hb, hq, hd)?;
        self.run(
            "nc_mxfp4_mv",
            &[down, pair_buf, scratch, out],
            &[
                latent as u32,
                bh as u32,
                hq as u32,
                hd as u32,
                1,
                limit.to_bits(),
            ],
            [latent.div_ceil(8), n],
            256,
        )
    }

    fn argmax_row(&self, x: &NemoBuf, cols: usize, scratch: &NemoBuf) -> Result<Option<u32>> {
        if cols == 0 || x.len < 4 * cols || scratch.len < 4 {
            return Ok(None);
        }
        self.run("nc_argmax_rows", &[x, scratch], &[cols as u32], [1, 1], 256)?;
        let mut raw = [0u8; 4];
        self.buf_read_at(scratch, 0, &mut raw)?;
        Ok(Some(u32::from_le_bytes(raw)))
    }

    fn argmax_rows(
        &self,
        x: &NemoBuf,
        cols: usize,
        rows: usize,
        scratch: &NemoBuf,
        out: &mut [u32],
    ) -> Result<bool> {
        if rows == 0
            || cols == 0
            || out.len() < rows
            || x.len < 4 * rows * cols
            || scratch.len < 4 * rows
        {
            return Ok(false);
        }
        self.run(
            "nc_argmax_rows",
            &[x, scratch],
            &[cols as u32],
            [rows, 1],
            256,
        )?;
        let mut raw = vec![0u8; 4 * rows];
        self.buf_read_at(scratch, 0, &mut raw)?;
        for (dst, c) in out.iter_mut().take(rows).zip(raw.chunks_exact(4)) {
            *dst = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        Ok(true)
    }

    fn steer_streams(
        &self,
        streams: &NemoBuf,
        dir: &NemoBuf,
        scale: f32,
        mode: u32,
        t: usize,
        n_embd: usize,
        ns: usize,
    ) -> Result<()> {
        if scale == 0.0 || t == 0 || n_embd == 0 || ns == 0 {
            return Ok(());
        }
        check(
            streams.len >= 4 * t * n_embd * ns && dir.len >= 4 * n_embd,
            "steer_streams buffers",
        )?;
        self.run(
            "nc_steer_streams",
            &[streams, dir],
            &[scale.to_bits(), mode, n_embd as u32, ns as u32],
            [t * ns, 1],
            256,
        )
    }
}
