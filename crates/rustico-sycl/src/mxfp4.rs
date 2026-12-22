//! NemoChonk's latent experts on the device (`cpp/mxfp4.cpp`).

use std::ffi::{c_int, c_void};

use crate::{DeviceBuf, RawCtx, Result, SyclDevice, SyclError, chk};

/// Most experts of one call.
pub const MXFP4_MAX_EXPERTS: usize = 16;

unsafe extern "C" {
    fn rsycl_mxfp4_experts(
        c: *mut RawCtx,
        up: *const c_void,
        down: *const c_void,
        latent: c_int,
        hidden: c_int,
        ids: *const u32,
        n: c_int,
        x: *const f32,
        out: *mut f32,
        scratch: *mut c_void,
        limit: f32,
    ) -> c_int;
}

/// Scratch bytes [`SyclDevice::mxfp4_experts`] needs for `n` experts.
pub fn mxfp4_scratch_bytes(latent: usize, hidden: usize, n: usize) -> usize {
    let blocks = latent / 32 + n * (hidden / 32);
    // h (f32), one f32 scale and 32 int8 per block
    4 * n * hidden + 4 * blocks + 32 * blocks
}

impl SyclDevice {
    /// `out[i] = down_e · relu²(up_e · x)` for `e = ids[i]`, the squared ReLU soft-clamped at
    /// `limit`. `up` holds every expert's `hidden × latent` matrix in MXFP4, `down` the reverse;
    /// `x` is one f32 latent vector, `out` `ids.len() × latent` f32. Returns once enqueued.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_experts(
        &self,
        up: &DeviceBuf,
        down: &DeviceBuf,
        latent: usize,
        hidden: usize,
        ids: &[u32],
        x: &DeviceBuf,
        out: &DeviceBuf,
        scratch: &DeviceBuf,
        limit: f32,
    ) -> Result<()> {
        let n = ids.len();
        if n == 0 || n > MXFP4_MAX_EXPERTS || latent % 32 != 0 || hidden % 32 != 0 {
            return Err(SyclError::Shape(format!(
                "{n} experts of {latent}×{hidden}"
            )));
        }
        // bytes of one expert's matrix: the same for both directions
        let expert = hidden * latent / 32 * 17;
        let n_expert = up.bytes.min(down.bytes) / expert;
        if ids.iter().any(|&e| e as usize >= n_expert) {
            return Err(SyclError::Shape(format!("expert id outside {n_expert}")));
        }
        if x.bytes < 4 * latent
            || out.bytes < 4 * n * latent
            || scratch.bytes < mxfp4_scratch_bytes(latent, hidden, n)
        {
            return Err(SyclError::Shape("buffer too small".into()));
        }
        // SAFETY: the sizes the kernels touch are checked above (every id has its matrix in `up`
        // and `down`); all buffers belong to this context.
        chk("mxfp4_experts", unsafe {
            rsycl_mxfp4_experts(
                self.ctx.0,
                up.ptr,
                down.ptr,
                latent as c_int,
                hidden as c_int,
                ids.as_ptr(),
                n as c_int,
                x.ptr as *const f32,
                out.ptr as *mut f32,
                scratch.ptr,
                limit,
            )
        })
    }
}
