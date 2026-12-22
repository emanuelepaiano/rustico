//! NemoChonk's GDP layer on the device (`cpp/gdp.cpp`).

use std::ffi::c_int;

use rustico_cpu::reference::nemochonk::GdpDims;

use crate::{DeviceBuf, RawCtx, Result, SyclDevice, SyclError, chk};

#[repr(C)]
struct Dims {
    groups: c_int,
    state: c_int,
    value: c_int,
    steps: c_int,
    kernel: c_int,
    decay_min: f32,
    rms_eps: f32,
}

#[repr(C)]
struct Buffers {
    q: *const f32,
    k: *const f32,
    v: *const f32,
    alpha: *const f32,
    beta: *const f32,
    gate: *const f32,
    conv: *const f32,
    dt: *const f32,
    a: *const f32,
    norm: *const f32,
    conv_state: *mut f32,
    ssm: *mut f32,
    scratch: *mut f32,
    out: *mut f32,
}

unsafe extern "C" {
    fn rsycl_gdp(c: *mut RawCtx, d: *const Dims, b: *const Buffers, tokens: c_int) -> c_int;
}

/// f32 buffers of one GDP layer. The inputs hold `tokens` rows, in the layout of
/// `reference::nemochonk::GdpInputs` with q, k and v apart (as the three projections write them).
pub struct GdpBuffers<'a> {
    pub q: &'a DeviceBuf,
    pub k: &'a DeviceBuf,
    pub v: &'a DeviceBuf,
    pub alpha: &'a DeviceBuf,
    pub beta: &'a DeviceBuf,
    pub gate: &'a DeviceBuf,
    pub conv: &'a DeviceBuf,
    pub dt: &'a DeviceBuf,
    pub a: &'a DeviceBuf,
    pub norm: &'a DeviceBuf,
    /// The last `kernel − 1` inputs of every channel, zero at the start of a sequence.
    pub conv_state: &'a DeviceBuf,
    /// `groups × state × state`, zero at the start of a sequence.
    pub ssm: &'a DeviceBuf,
    /// [`gdp_scratch_len`] values.
    pub scratch: &'a DeviceBuf,
    /// `tokens × groups × value`.
    pub out: &'a DeviceBuf,
}

/// f32 values of scratch [`SyclDevice::gdp`] needs.
pub fn gdp_scratch_len(d: &GdpDims, tokens: usize) -> usize {
    tokens * (d.channels() + d.groups * d.value)
}

impl SyclDevice {
    /// Runs `tokens` tokens of a GDP layer, from the input projections to the input of the
    /// output one, updating both states. Returns once enqueued.
    pub fn gdp(&self, d: &GdpDims, b: &GdpBuffers<'_>, tokens: usize) -> Result<()> {
        let (groups, n, v) = (d.groups, d.state, d.value);
        if tokens == 0
            || groups == 0
            || n % 16 != 0
            || n > 128
            || v % 16 != 0
            || v > n
            || !(2..=8).contains(&d.kernel)
        {
            return Err(SyclError::Shape(format!("GDP {d:?}, {tokens} tokens")));
        }
        let sizes = [
            (b.q, tokens * groups * n),
            (b.k, tokens * groups * d.steps * n),
            (b.v, tokens * groups * d.steps * v),
            (b.alpha, tokens * groups),
            (b.beta, tokens * groups * d.steps),
            (b.gate, tokens * groups * v),
            (b.conv, d.channels() * d.kernel),
            (b.dt, groups),
            (b.a, groups),
            (b.norm, groups * v),
            (b.conv_state, d.channels() * (d.kernel - 1)),
            (b.ssm, groups * n * n),
            (b.scratch, gdp_scratch_len(d, tokens)),
            (b.out, tokens * groups * v),
        ];
        if let Some((i, (buf, len))) = sizes.iter().enumerate().find(|(_, (b, l))| b.bytes < 4 * l)
        {
            return Err(SyclError::Shape(format!(
                "GDP buffer {i}: {} bytes for {len} values",
                buf.bytes
            )));
        }
        let dims = Dims {
            groups: groups as c_int,
            state: n as c_int,
            value: v as c_int,
            steps: d.steps as c_int,
            kernel: d.kernel as c_int,
            decay_min: d.decay_min.unwrap_or(0.0),
            rms_eps: d.rms_eps,
        };
        let f = |b: &DeviceBuf| b.ptr as *const f32;
        let fm = |b: &DeviceBuf| b.ptr as *mut f32;
        let raw = Buffers {
            q: f(b.q),
            k: f(b.k),
            v: f(b.v),
            alpha: f(b.alpha),
            beta: f(b.beta),
            gate: f(b.gate),
            conv: f(b.conv),
            dt: f(b.dt),
            a: f(b.a),
            norm: f(b.norm),
            conv_state: fm(b.conv_state),
            ssm: fm(b.ssm),
            scratch: fm(b.scratch),
            out: fm(b.out),
        };
        // SAFETY: every buffer holds at least what the kernels touch for these sizes (checked
        // above) and belongs to this context; `dims` and `raw` outlive the call, which copies them.
        chk("gdp", unsafe {
            rsycl_gdp(self.ctx.0, &dims, &raw, tokens as c_int)
        })
    }
}
