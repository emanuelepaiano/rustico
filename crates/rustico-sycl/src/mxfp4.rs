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
    fn rsycl_mxfp4_experts_esimd(
        c: *mut RawCtx,
        up: *const c_void,
        down: *const c_void,
        latent: c_int,
        hidden: c_int,
        pairs: *const u32,
        n: c_int,
        x: *const f32,
        out: *mut f32,
        scratch: *mut c_void,
        limit: f32,
    ) -> c_int;
}

/// Opt-in experimental Xe2 ESIMD FP16 MXFP4 kernel (`RUSTICO_SYCL_ESIMD_MXFP4=1`).
/// Kept opt-in because on GGUF's native 17-byte interleaved block layout the subgroup-16 `dp4a`
/// kernel is ~2x faster (85.8 us vs 183.4 us for 2 experts on Intel Arc Pro B60).
static USE_ESIMD_MXFP4: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
    std::env::var("RUSTICO_SYCL_ESIMD_MXFP4").is_ok_and(|v| !v.is_empty() && v != "0")
});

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
        if tokens == 1 && latent == 768 && hidden == 4096 && *USE_ESIMD_MXFP4 {
            // SAFETY: sizes checked above (`scratch` holds >= 4 * n * hidden bytes, ESIMD uses
            // 2 * n * hidden for FP16 intermediates); all buffers belong to this context.
            return chk("mxfp4_experts_esimd", unsafe {
                rsycl_mxfp4_experts_esimd(
                    self.ctx.0,
                    up.ptr,
                    down.ptr,
                    latent as c_int,
                    hidden as c_int,
                    pair_buf.ptr as *const u32,
                    n as c_int,
                    x.ptr as *const f32,
                    out.ptr as *mut f32,
                    scratch.ptr,
                    limit,
                )
            });
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mxfp4_esimd_matches_dp4a() {
        let Ok(dev) = SyclDevice::new(0) else {
            return;
        };
        let latent = 768usize;
        let hidden = 4096usize;
        let n_exp = 2usize;
        let blk_bytes = 17usize;
        let up_bytes = n_exp * hidden * (latent / 32) * blk_bytes;
        let dn_bytes = n_exp * latent * (hidden / 32) * blk_bytes;

        // Deterministic synthetic MXFP4 weights (scale ~ 2^-4 -> e8m0 = 123, varied nibbles).
        let mut up_host = vec![0u8; up_bytes];
        let mut dn_host = vec![0u8; dn_bytes];
        for (i, blk) in up_host.chunks_exact_mut(blk_bytes).enumerate() {
            blk[0] = 123;
            for j in 0..16 {
                // Positive E2M1 codes (1..6) mixed with occasional negative so relu2 is strongly active.
                let lo = (((i + j) % 6) + 1) as u8;
                let hi = (((i * 3 + j) % 6) + 1) as u8;
                blk[1 + j] = lo | (hi << 4);
            }
        }
        for (i, blk) in dn_host.chunks_exact_mut(blk_bytes).enumerate() {
            blk[0] = 121;
            for j in 0..16 {
                let lo = (((i * 13 + j * 5 + 2) % 7) + 1) as u8;
                let hi =
                    ((((i * 3 + j * 7 + 4) % 5) + 1) | if (i + j) % 3 == 0 { 8 } else { 0 }) as u8;
                blk[1 + j] = lo | (hi << 4);
            }
        }
        let x_host: Vec<f32> = (0..latent)
            .map(|i| 0.5 + (((i * 37) % 100) as f32) * 0.01)
            .collect();
        let x_bytes: Vec<u8> = x_host.iter().flat_map(|v| v.to_le_bytes()).collect();

        let up_buf = dev.alloc(up_bytes).unwrap();
        let dn_buf = dev.alloc(dn_bytes).unwrap();
        let x_buf = dev.alloc(x_bytes.len()).unwrap();
        let pairs_buf = dev.alloc(8 * n_exp).unwrap();
        let scratch = dev
            .alloc(mxfp4_scratch_bytes(latent, hidden, n_exp, 1))
            .unwrap();
        let out_dp4a = dev.alloc(4 * n_exp * latent).unwrap();
        let out_esimd = dev.alloc(4 * n_exp * latent).unwrap();
        let sentinel: Vec<u8> = vec![123.456f32; n_exp * latent]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        out_esimd.write(&sentinel).unwrap();

        up_buf.write(&up_host).unwrap();
        dn_buf.write(&dn_host).unwrap();
        x_buf.write(&x_bytes).unwrap();
        let pairs: Vec<u32> = vec![0, 0, 1, 0];
        let pairs_raw: Vec<u8> = pairs.iter().flat_map(|v| v.to_le_bytes()).collect();
        pairs_buf.write(&pairs_raw).unwrap();

        let limit = 16.0f32;
        chk("mxfp4_experts", unsafe {
            rsycl_mxfp4_experts(
                dev.ctx.0,
                up_buf.ptr,
                dn_buf.ptr,
                latent as c_int,
                hidden as c_int,
                pairs_buf.ptr as *const u32,
                n_exp as c_int,
                1,
                x_buf.ptr as *const f32,
                out_dp4a.ptr as *mut f32,
                scratch.ptr,
                limit,
            )
        })
        .unwrap();

        chk("mxfp4_experts_esimd", unsafe {
            rsycl_mxfp4_experts_esimd(
                dev.ctx.0,
                up_buf.ptr,
                dn_buf.ptr,
                latent as c_int,
                hidden as c_int,
                pairs_buf.ptr as *const u32,
                n_exp as c_int,
                x_buf.ptr as *const f32,
                out_esimd.ptr as *mut f32,
                scratch.ptr,
                limit,
            )
        })
        .unwrap();

        let mut a_raw = vec![0u8; 4 * n_exp * latent];
        let mut b_raw = vec![0u8; 4 * n_exp * latent];
        let mut h_raw = vec![0u8; 2 * 16];
        out_dp4a.read(&mut a_raw).unwrap();
        out_esimd.read(&mut b_raw).unwrap();
        scratch.read(&mut h_raw).unwrap();
        let a: Vec<f32> = a_raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let b: Vec<f32> = b_raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let h_bits: Vec<u16> = h_raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect();
        eprintln!(
            "first 8 dp4a : {:?}\nfirst 8 esimd: {:?}\nfirst 16 h_fp16 bits: {:04x?}",
            &a[..8],
            &b[..8],
            h_bits
        );

        let mut max_abs = 0.0f32;
        let mut max_ref = 0.0f32;
        for i in 0..a.len() {
            assert!(
                b[i].is_finite(),
                "ESIMD produced non-finite value at {i}: {}",
                b[i]
            );
            max_abs = max_abs.max((a[i] - b[i]).abs());
            max_ref = max_ref.max(a[i].abs());
        }
        eprintln!("max_abs={max_abs:.6} max_ref={max_ref:.6}");
        assert!(
            max_ref > 1e-3 && max_abs <= max_ref * 0.05 + 1e-2,
            "ESIMD diverged from dp4a: max_abs={max_abs}, max_ref={max_ref}"
        );

        // Quick micro-benchmark: 20 iterations of n_exp=2 experts on device.
        let iters = 20usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            chk("mxfp4_experts", unsafe {
                rsycl_mxfp4_experts(
                    dev.ctx.0,
                    up_buf.ptr,
                    dn_buf.ptr,
                    latent as c_int,
                    hidden as c_int,
                    pairs_buf.ptr as *const u32,
                    n_exp as c_int,
                    1,
                    x_buf.ptr as *const f32,
                    out_dp4a.ptr as *mut f32,
                    scratch.ptr,
                    limit,
                )
            })
            .unwrap();
        }
        out_dp4a.read(&mut a_raw).unwrap();
        let dp4a_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            chk("mxfp4_experts_esimd", unsafe {
                rsycl_mxfp4_experts_esimd(
                    dev.ctx.0,
                    up_buf.ptr,
                    dn_buf.ptr,
                    latent as c_int,
                    hidden as c_int,
                    pairs_buf.ptr as *const u32,
                    n_exp as c_int,
                    x_buf.ptr as *const f32,
                    out_esimd.ptr as *mut f32,
                    scratch.ptr,
                    limit,
                )
            })
            .unwrap();
        }
        out_esimd.read(&mut b_raw).unwrap();
        let esimd_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!(
            "micro-bench ({n_exp} experts, dense h): dp4a={dp4a_us:.1} us | esimd={esimd_us:.1} us ({:.2}x)",
            dp4a_us / esimd_us
        );
    }
}
