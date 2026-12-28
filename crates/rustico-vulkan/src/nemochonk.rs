//! The NemoChonk forward ([`rustico_nemochonk`]) on a Vulkan device.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use rustico_gguf::GgmlType;
use rustico_nemochonk::{GdpBuffers, GdpDims, NemoDevice, gdp_scratch_len, kv_row_bytes};

use crate::backend::{GEMM_MIN_TILES, GEMM_MIN_TOKENS, gemm_of};
use crate::{Buffer, Pipeline, VkDevice, VkError};

pub use rustico_nemochonk::{
    AfterLayer, Checkpoint, MoeStats, Trace, Usage, first_experts, most_used_experts,
};

pub type NemoChonkVk<'m> = rustico_nemochonk::NemoChonk<'m, VulkanNemo>;

#[derive(Debug, thiserror::Error)]
pub enum NemoError {
    #[error(transparent)]
    Vk(#[from] VkError),
    #[error("{0}")]
    Shape(String),
}

type Result<T> = std::result::Result<T, NemoError>;

/// A device buffer and the bytes asked for: the allocation is a little larger, as the kernels
/// read whole words.
pub struct NemoBuf {
    buf: Buffer,
    len: usize,
}

/// Lanes of every kernel.
const SUBGROUP: u32 = 32;
/// Writes up to this size travel in the command buffer.
const MAX_UPDATE: usize = 4 << 20;
/// Workgroups of one dispatch dimension before the kernels go to the next one.
const ROW_GROUPS: usize = 32768;

/// Pipelines by (shader, buffers, push-constant size).
type Pipes = HashMap<(&'static str, usize, u32), Arc<Pipeline>>;

pub struct VulkanNemo {
    dev: VkDevice,
    /// Host-visible memory the reads go through, grown as needed.
    stage: Mutex<Option<Buffer>>,
    pipes: Mutex<Pipes>,
}

fn words(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn matvec_shader(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::F32 => "matvec_f32",
        GgmlType::BF16 => "matvec_bf16",
        GgmlType::Q8_0 => "matvec_q8_0",
        GgmlType::Q4_K => "matvec_q4_k",
        GgmlType::Q5_K => "matvec_q5_k",
        GgmlType::Q6_K => "matvec_q6_k",
        _ => return None,
    })
}

fn groups_of(n: usize, per: usize) -> u32 {
    n.div_ceil(per) as u32
}

impl VulkanNemo {
    pub fn new(device_index: usize) -> Result<Self> {
        let dev = VkDevice::open(device_index)?;
        dev.set_batching(true)?;
        Ok(Self {
            dev,
            stage: Mutex::new(None),
            pipes: Mutex::new(HashMap::new()),
        })
    }

    pub fn device(&self) -> &VkDevice {
        &self.dev
    }

    /// Records one dispatch of `name`; `push` is the shader's push constants, a word each.
    fn run(
        &self,
        name: &'static str,
        buffers: &[&NemoBuf],
        push: &[u32],
        groups: [u32; 2],
    ) -> Result<()> {
        let push = words(push);
        let key = (name, buffers.len(), push.len() as u32);
        let cached = self
            .pipes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .cloned();
        let pipe = match cached {
            Some(p) => p,
            None => {
                let p = Arc::new(self.dev.pipeline(name, key.1, key.2, Some(SUBGROUP))?);
                self.pipes
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(key, p.clone());
                p
            }
        };
        let bufs: Vec<&Buffer> = buffers.iter().map(|b| &b.buf).collect();
        pipe.dispatch(&bufs, &push, [groups[0], groups[1], 1])?;
        Ok(())
    }
}

fn check(ok: bool, what: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(NemoError::Shape(what.into()))
    }
}

impl NemoDevice for VulkanNemo {
    type Buf = NemoBuf;
    type Error = NemoError;

    fn shape_error(what: String) -> NemoError {
        NemoError::Shape(what)
    }

    fn alloc(&self, bytes: usize) -> Result<NemoBuf> {
        let buf = self
            .dev
            .alloc_device(bytes.next_multiple_of(4) as u64 + 8)?;
        Ok(NemoBuf { buf, len: bytes })
    }

    fn buf_len(&self, b: &NemoBuf) -> usize {
        b.len
    }

    fn zero(&self, b: &NemoBuf) -> Result<()> {
        const CHUNK: usize = 1 << 20;
        let zeros = vec![0u8; CHUNK.min(b.len)];
        for at in (0..b.len).step_by(CHUNK) {
            self.dev
                .write(&b.buf, at as u64, &zeros[..CHUNK.min(b.len - at)])?;
        }
        Ok(())
    }

    fn buf_write_at(&self, b: &NemoBuf, offset: usize, data: &[u8]) -> Result<()> {
        check(offset + data.len() <= b.len, "write past the buffer")?;
        // recorded in the batch: a plain write would wait for the kicked experts
        if data.len() <= MAX_UPDATE && offset % 4 == 0 && data.len() % 4 == 0 {
            Ok(self.dev.update(&b.buf, offset as u64, data)?)
        } else {
            Ok(self.dev.write(&b.buf, offset as u64, data)?)
        }
    }

    fn buf_write_async(&self, b: &NemoBuf, data: &[u8]) -> Result<()> {
        self.buf_write_at(b, 0, data)
    }

    fn buf_read_at(&self, b: &NemoBuf, offset: usize, out: &mut [u8]) -> Result<()> {
        check(offset + out.len() <= b.len, "read past the buffer")?;
        if out.is_empty() {
            return Ok(());
        }
        let mut stage = self.stage.lock().unwrap_or_else(|e| e.into_inner());
        if stage.as_ref().is_none_or(|s| s.size() < out.len() as u64) {
            *stage = Some(self.dev.alloc_host(out.len().next_power_of_two() as u64)?);
        }
        let stage = stage.as_ref().expect("just allocated");
        // the copy joins the batch: one submission for the work and the transfer
        self.dev
            .copy(&b.buf, offset as u64, stage, 0, out.len() as u64)?;
        Ok(self.dev.read(stage, 0, out)?)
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
        Ok(self.dev.copy(
            &src.buf,
            src_offset as u64,
            &dst.buf,
            dst_offset as u64,
            bytes as u64,
        )?)
    }

    fn wait(&self) -> Result<()> {
        Ok(self.dev.flush()?)
    }

    fn kick(&self) -> Result<()> {
        Ok(self.dev.kick()?)
    }

    fn weight_type_supported(&self, ty: GgmlType) -> bool {
        matvec_shader(ty).is_some()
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
        let name = matvec_shader(ty).ok_or_else(|| NemoError::Shape(format!("{ty:?} weights")))?;
        check(
            x.len >= 4 * tokens * cols && y.len >= 4 * tokens * rows,
            "matvec buffers",
        )?;
        // many tokens: the tiled GEMM of the type (binding 3, the IQ tables, is unused here)
        let tiles = rows.div_ceil(64) * tokens.div_ceil(64);
        if tokens >= GEMM_MIN_TOKENS && tiles >= GEMM_MIN_TILES / 4 {
            if let Some(gemm) = gemm_of(name) {
                return self.run(
                    gemm,
                    &[w, x, y, x],
                    &[rows as u32, cols as u32, tokens as u32],
                    [groups_of(rows, 64), groups_of(tokens, 64)],
                );
            }
        }
        self.run(
            name,
            &[w, x, y],
            &[rows as u32, cols as u32],
            [rows as u32, tokens as u32],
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
            "rms_norm",
            &[x, weight, y],
            &[1, n as u32, eps.to_bits()],
            [tokens as u32, 1],
        )
    }

    fn stream_init(&self, x: &NemoBuf, streams: &NemoBuf, n: usize, ns: usize) -> Result<()> {
        self.run(
            "nc_stream_init",
            &[x, streams],
            &[n as u32, ns as u32],
            [groups_of(n * ns, 256), 1],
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
        self.run(
            "nc_stream_read",
            &[streams, w, x],
            &[n as u32, ns as u32],
            [groups_of(n, 256), 1],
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
        self.run(
            "nc_stream_write",
            &[streams, mix, write, update],
            &[n as u32, ns as u32],
            [groups_of(n, 256), 1],
        )
    }

    fn relu_sqr(&self, x: &NemoBuf, n: usize, limit: f32) -> Result<()> {
        self.run(
            "nc_relu_sqr",
            &[x],
            &[n as u32, limit.to_bits()],
            [groups_of(n, 256), 1],
        )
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
            [rows as u32, 1],
        )
    }

    fn add(&self, a: &NemoBuf, b: &NemoBuf, y: &NemoBuf, n: usize) -> Result<()> {
        self.run("nc_add", &[a, b, y], &[n as u32], [groups_of(n, 256), 1])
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
        let push = [
            groups as u32,
            n as u32,
            v as u32,
            d.steps as u32,
            d.kernel as u32,
            tokens as u32,
            d.decay_min.unwrap_or(0.0).to_bits(),
            d.rms_eps.to_bits(),
        ];
        let channels = groups_of(d.channels(), 256);
        let t = tokens as u32;
        self.run(
            "gdp_conv",
            &[b.q, b.k, b.v, b.conv, b.conv_state, b.scratch],
            &push,
            [channels, t],
        )?;
        self.run(
            "gdp_hist",
            &[b.q, b.k, b.v, b.conv_state],
            &push,
            [channels, 1],
        )?;
        self.run(
            "gdp_norm",
            &[b.scratch],
            &push,
            [(groups * (1 + d.steps)) as u32, t],
        )?;
        self.run(
            "gdp_rec",
            &[b.scratch, b.ssm, b.alpha, b.beta, b.gate, b.dt, b.a],
            &push,
            [n as u32, groups as u32],
        )?;
        self.run(
            "gdp_rms",
            &[b.scratch, b.norm, b.out],
            &push,
            [groups as u32, t],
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
            .ok_or_else(|| NemoError::Shape(format!("unsupported KV {ty:?}/{dim}")))?;
        check(
            src.len >= 4 * rows * dim && dst.len >= (pos + rows) * row_bytes,
            "kv_store shape",
        )?;
        match ty {
            GgmlType::F32 => self.copy(src, 0, dst, pos * row_bytes, rows * row_bytes),
            GgmlType::F16 => {
                check(dim % 2 == 0, "F16 KV requires even dim")?;
                let pairs = rows * (dim / 2);
                self.run(
                    "nc_kv_store_f16",
                    &[src, dst],
                    &[pos as u32, rows as u32, dim as u32],
                    [groups_of(pairs, 256), 1],
                )
            }
            GgmlType::Q8_0 => {
                check(dim % 64 == 0, "Vulkan Q8_0 KV requires dim multiple of 64")?;
                let pairs = rows * (dim / 64);
                self.run(
                    "nc_kv_store_q8_0",
                    &[src, dst],
                    &[pos as u32, rows as u32, dim as u32],
                    [pairs.min(ROW_GROUPS) as u32, groups_of(pairs, ROW_GROUPS)],
                )
            }
            _ => Err(NemoError::Shape(format!("unsupported KV type {ty:?}"))),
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
                return Err(NemoError::Shape(format!(
                    "unsupported indexer KV {index_ty:?}"
                )));
            }
        };
        let row_bytes = kv_row_bytes(dim, index_ty)
            .ok_or_else(|| NemoError::Shape(format!("indexer shape {index_ty:?}/{dim}")))?;
        check(
            cells > 0 && score.len >= 4 * cells && index.len >= cells * row_bytes,
            "indexer shape",
        )?;
        if ty_code == 0 {
            self.run(
                "mqa_index",
                &[q, weights, index, score],
                &[heads as u32, dim as u32, cells as u32],
                [cells.min(ROW_GROUPS) as u32, groups_of(cells, ROW_GROUPS)],
            )
        } else {
            self.run(
                "mqa_index_kv",
                &[q, weights, index, score],
                &[heads as u32, dim as u32, cells as u32, ty_code],
                [cells.min(ROW_GROUPS) as u32, groups_of(cells, ROW_GROUPS)],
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
                _ => Err(NemoError::Shape(format!("unsupported KV type {ty:?}"))),
            }
        };
        let (k_code, v_code) = (code(k_ty)?, code(v_ty)?);
        let k_row = kv_row_bytes(dim, k_ty)
            .ok_or_else(|| NemoError::Shape(format!("K shape {k_ty:?}/{dim}")))?;
        let v_row = kv_row_bytes(dim, v_ty)
            .ok_or_else(|| NemoError::Shape(format!("V shape {v_ty:?}/{dim}")))?;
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
                self.buf_write_at(ids, 0, &words(c))?;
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
            "mqa_logits_kv",
            &[q, keys, ids, scratch],
            &[n as u32, dim as u32, k_code, dense],
            [n as u32, heads as u32],
        )?;
        self.run("mqa_softmax", &[scratch], &[n as u32], [heads as u32, 1])?;
        self.run(
            "mqa_values_kv",
            &[values, ids, scratch, out],
            &[n as u32, dim as u32, v_code, dense],
            [groups_of(dim, 32), heads as u32],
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
        let raw: Vec<u32> = pairs.iter().flat_map(|&(e, t)| [e, t]).collect();
        self.buf_write_at(pair_buf, 0, &words(&raw))?;
        let (bl, bh) = (latent / 32, hidden / 32);
        let (xb, hb) = (tokens * bl, n * bh);
        // scratch: h, the scales of x and h (f32), then their int8 values (offsets in f32)
        let xd = n * hidden;
        let hd = xd + xb;
        let xq = hd + hb;
        let hq = xq + 8 * xb;
        let quantize = |source: &NemoBuf, count: usize, q_off: usize, d_off: usize| {
            self.run(
                "mxfp4_quant",
                &[source, scratch, scratch],
                &[count as u32, 4 * q_off as u32, d_off as u32],
                [count.min(ROW_GROUPS) as u32, groups_of(count, ROW_GROUPS)],
            )
        };
        quantize(x, xb, xq, xd)?;
        self.run(
            "mxfp4_mv",
            &[up, pair_buf, scratch, scratch, scratch],
            &[
                hidden as u32,
                bl as u32,
                xq as u32,
                xd as u32,
                0,
                limit.to_bits(),
            ],
            [hidden as u32, n as u32],
        )?;
        quantize(scratch, hb, hq, hd)?;
        self.run(
            "mxfp4_mv",
            &[down, pair_buf, scratch, scratch, out],
            &[
                latent as u32,
                bh as u32,
                hq as u32,
                hd as u32,
                1,
                limit.to_bits(),
            ],
            [latent as u32, n as u32],
        )
    }
}
