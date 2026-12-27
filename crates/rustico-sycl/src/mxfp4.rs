//! NemoChonk's latent experts on the device (`cpp/mxfp4.cpp`).

use std::ffi::{c_int, c_void};

use crate::{DeviceBuf, RawCtx, Result, SyclDevice, SyclError, chk};

unsafe extern "C" {
    fn rsycl_mxfp4_experts(
        c: *mut RawCtx,
        up: *const c_void,
        down: *const c_void,
        latent: c_int,
        hidden: c_int,
        pairs: *const u32,
        n: c_int,
        tokens: c_int,
        x: *const f32,
        out: *mut f32,
        scratch: *mut c_void,
        limit: f32,
    ) -> c_int;
    fn rsycl_mxfp4_experts_grouped(
        c: *mut RawCtx,
        up: *const c_void,
        down: *const c_void,
        latent: c_int,
        hidden: c_int,
        groups: *const u32,
        n_groups: c_int,
        n: c_int,
        tokens: c_int,
        x: *const f32,
        out: *mut f32,
        scratch: *mut c_void,
        limit: f32,
    ) -> c_int;
}

/// Scratch bytes [`SyclDevice::mxfp4_experts`] needs for `n` pairs over `tokens` vectors.
pub fn mxfp4_scratch_bytes(latent: usize, hidden: usize, n: usize, tokens: usize) -> usize {
    let blocks = tokens * (latent / 32) + n * (hidden / 32);
    // h (f32), one f32 scale and 32 int8 per block, plus aligned tail for grouped metadata (72 B/pair)
    let base = 4 * n * hidden + 4 * blocks + 32 * blocks;
    base.next_multiple_of(16) + 72 * n
}

impl SyclDevice {
    /// `out[p] = down_e · relu²(up_e · x[t])` for every `(e, t) = pairs[p]`, the squared ReLU
    /// soft-clamped at `limit`. `up` holds the experts' `hidden × latent` matrices in MXFP4,
    /// `down` the reverse; `x` is `tokens × latent` f32, `out` `pairs.len() × latent`.
    /// `pair_buf` holds 8 bytes a pair. Returns once enqueued.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_experts(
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
        let n = pairs.len();
        if n == 0 || tokens == 0 || latent % 32 != 0 || hidden % 32 != 0 {
            return Err(SyclError::Shape(format!(
                "{n} experts of {latent}×{hidden}"
            )));
        }
        // bytes of one expert's matrix: the same for both directions
        let expert = hidden * latent / 32 * 17;
        let n_expert = up.bytes.min(down.bytes) / expert;
        if pairs
            .iter()
            .any(|&(e, t)| e as usize >= n_expert || t as usize >= tokens)
        {
            return Err(SyclError::Shape(format!(
                "expert outside {n_expert} or token outside {tokens}"
            )));
        }
        if x.bytes < 4 * tokens * latent
            || out.bytes < 4 * n * latent
            || pair_buf.bytes < 8 * n
            || scratch.bytes < mxfp4_scratch_bytes(latent, hidden, n, tokens)
        {
            return Err(SyclError::Shape("buffer too small".into()));
        }
        if tokens > 1 && n > 1 {
            // Group pairs by expert into chunks of up to 8 tokens so the GPU decodes each MXFP4
            // weight block once per group instead of once per pair.
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_unstable_by_key(|&p| pairs[p].0);
            let mut groups: Vec<u32> = Vec::with_capacity(18 * n);
            let mut n_groups = 0usize;
            for expert_run in order.chunk_by(|&a, &b| pairs[a].0 == pairs[b].0) {
                let expert = pairs[expert_run[0]].0;
                for chunk in expert_run.chunks(8) {
                    let mut entry = [0u32; 18];
                    entry[0] = expert;
                    entry[1] = chunk.len() as u32;
                    for (k, &p) in chunk.iter().enumerate() {
                        entry[2 + k] = pairs[p].1;
                        entry[10 + k] = p as u32;
                    }
                    groups.extend_from_slice(&entry);
                    n_groups += 1;
                }
            }
            let blocks = tokens * (latent / 32) + n * (hidden / 32);
            let meta_off = (4 * n * hidden + 4 * blocks + 32 * blocks).next_multiple_of(16);
            let raw: Vec<u8> = groups.iter().flat_map(|v| v.to_le_bytes()).collect();
            scratch.write_at_async(meta_off, &raw)?;
            // SAFETY: `scratch.bytes >= meta_off + 72 * n` checked above; all buffers belong to
            // this context.
            return chk("mxfp4_experts_grouped", unsafe {
                let grp_ptr = (scratch.ptr as *const u8).add(meta_off) as *const u32;
                rsycl_mxfp4_experts_grouped(
                    self.ctx.0,
                    up.ptr,
                    down.ptr,
                    latent as c_int,
                    hidden as c_int,
                    grp_ptr,
                    n_groups as c_int,
                    n as c_int,
                    tokens as c_int,
                    x.ptr as *const f32,
                    out.ptr as *mut f32,
                    scratch.ptr,
                    limit,
                )
            });
        }
        let raw: Vec<u8> = pairs
            .iter()
            .flat_map(|&(e, t)| [e.to_le_bytes(), t.to_le_bytes()])
            .flatten()
            .collect();
        pair_buf.write_async(&raw)?;
        // SAFETY: the sizes the kernels touch are checked above (every pair has its matrix in
        // `up` and `down` and its vector in `x`); all buffers belong to this context.
        chk("mxfp4_experts", unsafe {
            rsycl_mxfp4_experts(
                self.ctx.0,
                up.ptr,
                down.ptr,
                latent as c_int,
                hidden as c_int,
                pair_buf.ptr as *const u32,
                n as c_int,
                tokens as c_int,
                x.ptr as *const f32,
                out.ptr as *mut f32,
                scratch.ptr,
                limit,
            )
        })
    }
}
