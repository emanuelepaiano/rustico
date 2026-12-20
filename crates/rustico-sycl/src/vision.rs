//! The vision transformer of a multimodal projector on a SYCL device (M15, plan V1): the same
//! arithmetic as `rustico-cuda/src/vision.rs` and the CPU reference of `rustico-vision`, in f32.
//!
//! The weights stay in the host (the mmproj file); each tensor is uploaded in its stored type,
//! converted to f32 on the device and dropped after its use, so the encoder needs the activations
//! plus about two layers of f32 weights and nothing between images. A failed allocation is an
//! error the caller answers with the CPU encoder.

use std::ffi::{c_int, c_void};

use crate::kernels::{ci, f, fm, need};
use crate::{DeviceBuf, RawCtx, Result, SyclDevice, SyclError, chk};

unsafe extern "C" {
    fn rsycl_vit_convert(
        c: *mut RawCtx,
        src: *const c_void,
        ty: c_int,
        dst: *mut f32,
        n: usize,
        add: c_int,
    ) -> c_int;
    fn rsycl_vit_linear(
        c: *mut RawCtx,
        x: *const f32,
        w: *const f32,
        b: *const f32,
        y: *mut f32,
        n: c_int,
        k: c_int,
        m: c_int,
    ) -> c_int;
    fn rsycl_vit_layernorm(
        c: *mut RawCtx,
        x: *const f32,
        w: *const f32,
        b: *const f32,
        out: *mut f32,
        rows: c_int,
        e: c_int,
        eps: f32,
    ) -> c_int;
    fn rsycl_vit_to_half(
        c: *mut RawCtx,
        src: *const c_void,
        ty: c_int,
        dst: *mut c_void,
        n: usize,
    ) -> c_int;
    fn rsycl_vit_linear_xmx(
        c: *mut RawCtx,
        x: *const c_void,
        w: *const c_void,
        b: *const f32,
        y: *mut f32,
        n: c_int,
        k: c_int,
        m: c_int,
    ) -> c_int;
    fn rsycl_vit_gelu(c: *mut RawCtx, x: *mut f32, n: usize) -> c_int;
    fn rsycl_vit_add(c: *mut RawCtx, y: *mut f32, x: *const f32, n: usize) -> c_int;
    fn rsycl_vit_rope(
        c: *mut RawCtx,
        qkv: *mut f32,
        rope: *const f32,
        n: c_int,
        heads: c_int,
        hd: c_int,
    ) -> c_int;
    fn rsycl_vit_attention(
        c: *mut RawCtx,
        qkv: *const f32,
        out: *mut f32,
        n: c_int,
        heads: c_int,
        hd: c_int,
        scale: f32,
    ) -> c_int;
}

/// Storage type of a tensor in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VitDType {
    F32,
    F16,
    BF16,
}

/// Where the weights come from: tensors of the projector file by their GGUF names.
pub trait VitWeights {
    fn tensor(&self, name: &str) -> Option<(VitDType, &[u8])>;
}

/// Shape of the tower (`v.blk.N.*`, `v.patch_embd.weight` + `.1`, `v.post_ln.*`, `mm.0.*`, `mm.2.*`).
#[derive(Clone, Debug)]
pub struct VitSpec {
    pub n_embd: usize,
    pub n_head: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    /// Values of one flattened patch (`3 · patch²`).
    pub patch_len: usize,
    /// Tokens merged into one output token (`merge²`).
    pub merge_tokens: usize,
    pub proj_dim: usize,
    pub eps: f32,
}

/// What the host prepares for one image (see `rustico-vision`).
pub struct VitInput<'a> {
    /// Patches in token order, `n × patch_len`.
    pub patches: &'a [f32],
    /// Position embeddings in token order, `n × n_embd`.
    pub pos: &'a [f32],
    /// `(cos, sin)` of each rotated pair of each token, `n × head_dim/2 × 2`.
    pub rope: &'a [f32],
    pub n: usize,
}

/// Most tokens the attention kernel holds the scores of in local memory (64 KB on Xe2).
pub const VIT_MAX_TOKENS: usize = 10_000;

/// Time spent uploading weights (diagnostics: `RUSTICO_VIT_TIMING=1`).
static PHASE_NS: [std::sync::atomic::AtomicU64; 3] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];
static UPLOAD_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The encoder on one device (shares the language model's queue only through the device index).
pub struct VitSycl {
    dev: SyclDevice,
    /// Weight buffers reused between tensors: freeing a buffer drains the queue, which would
    /// serialize the uploads with the compute (the queue is in order, so reuse is safe).
    pool: std::cell::RefCell<Vec<DeviceBuf>>,
    /// The tensors as stored in the file, resident after the first image (~0.9 GB for Qwen4's
    /// tower): the upload of the weights, not the compute, was most of the time of an image.
    /// `release` frees them.
    resident: std::cell::RefCell<std::collections::HashMap<String, DeviceBuf>>,
    /// Matrix products in f16 on the matrix engine (f32 accumulation), `RUSTICO_VIT_XMX=1`: off by default,
    /// it is not faster than the f32 kernel yet (docs/bench/2026-12-19-vision-sycl.md) and costs accuracy.
    xmx: bool,
}

/// A pooled buffer, returned to the pool when dropped.
struct Pooled<'a> {
    owner: &'a VitSycl,
    buf: Option<DeviceBuf>,
}

impl std::ops::Deref for Pooled<'_> {
    type Target = DeviceBuf;
    fn deref(&self) -> &DeviceBuf {
        self.buf.as_ref().expect("live pooled buffer")
    }
}

impl Drop for Pooled<'_> {
    fn drop(&mut self) {
        if let Some(b) = self.buf.take() {
            self.owner.pool.borrow_mut().push(b);
        }
    }
}

impl VitSycl {
    pub fn new(index: usize) -> Result<Self> {
        Ok(Self {
            dev: SyclDevice::new(index)?,
            pool: Default::default(),
            resident: Default::default(),
            xmx: std::env::var_os("RUSTICO_VIT_XMX").is_some(),
        })
    }

    /// Runs `f`; with `RUSTICO_VIT_TIMING` the queue is drained around it and the time is added to
    /// the phase `cat` (0: linear, 1: attention) of the report (diagnostics only: it serializes).
    fn timed(&self, cat: usize, f: impl FnOnce() -> Result<()>) -> Result<()> {
        if std::env::var_os("RUSTICO_VIT_TIMING").is_none() {
            return f();
        }
        self.dev.wait()?;
        let t0 = std::time::Instant::now();
        f()?;
        self.dev.wait()?;
        PHASE_NS[cat].fetch_add(
            t0.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        Ok(())
    }

    /// Frees the pooled weight buffers (between images, to give the memory back).
    pub fn release(&self) {
        self.pool.borrow_mut().clear();
        self.resident.borrow_mut().clear();
    }

    /// A buffer of at least `bytes`: the smallest pooled one that fits, else a new one.
    fn pooled(&self, bytes: usize) -> Result<Pooled<'_>> {
        let bytes = bytes.max(4);
        let mut pool = self.pool.borrow_mut();
        let best = pool
            .iter()
            .enumerate()
            .filter(|(_, b)| b.len() >= bytes)
            .min_by_key(|(_, b)| b.len())
            .map(|(i, _)| i);
        let buf = match best {
            Some(i) => pool.swap_remove(i),
            None => {
                drop(pool);
                self.dev.alloc(bytes)?
            }
        };
        Ok(Pooled {
            owner: self,
            buf: Some(buf),
        })
    }

    fn buf(&self, floats: usize) -> Result<DeviceBuf> {
        self.dev.alloc(floats.max(1) * 4)
    }

    /// A tensor as f32 on the device; with `add` the values are summed into `into`.
    fn tensor<'a>(
        &'a self,
        w: &dyn VitWeights,
        name: &str,
        len: usize,
        into: Option<Pooled<'a>>,
    ) -> Result<Pooled<'a>> {
        let (ty, bytes) = w
            .tensor(name)
            .ok_or_else(|| SyclError::Shape(format!("missing tensor {name}")))?;
        let width = match ty {
            VitDType::F32 => 4,
            _ => 2,
        };
        if bytes.len() != len * width {
            return Err(SyclError::Shape(format!(
                "tensor {name}: {} bytes, {} expected",
                bytes.len(),
                len * width
            )));
        }
        let t0 = std::time::Instant::now();
        if !self.resident.borrow().contains_key(name) {
            let raw = self.dev.alloc(bytes.len().max(1))?;
            raw.write_async(bytes)?;
            self.resident.borrow_mut().insert(name.to_string(), raw);
        }
        UPLOAD_NS.fetch_add(
            t0.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        let add = into.is_some();
        let dst = match into {
            Some(b) => b,
            None => self.pooled(len * 4)?,
        };
        let code = match ty {
            VitDType::F32 => 0,
            VitDType::F16 => 1,
            VitDType::BF16 => 2,
        };
        let resident = self.resident.borrow();
        let raw = resident.get(name).expect("just stored");
        // SAFETY: `raw` holds `len` values of the type `code`, `dst` holds `len` f32.
        chk("vit_convert", unsafe {
            rsycl_vit_convert(
                self.dev.c(),
                raw.ptr as *const c_void,
                code,
                dst.ptr as *mut f32,
                len,
                add as c_int,
            )
        })?;
        Ok(dst)
    }

    /// A weight matrix for [`Self::linear`]: f16 when the matrix engine is used, else f32.
    fn weight<'a>(&'a self, w: &dyn VitWeights, name: &str, len: usize) -> Result<Pooled<'a>> {
        if !self.xmx {
            return self.tensor(w, name, len, None);
        }
        let (ty, bytes) = w
            .tensor(name)
            .ok_or_else(|| SyclError::Shape(format!("missing tensor {name}")))?;
        let width = if ty == VitDType::F32 { 4 } else { 2 };
        if bytes.len() != len * width {
            return Err(SyclError::Shape(format!(
                "tensor {name}: {} bytes",
                bytes.len()
            )));
        }
        if !self.resident.borrow().contains_key(name) {
            let raw = self.dev.alloc(bytes.len().max(1))?;
            raw.write_async(bytes)?;
            self.resident.borrow_mut().insert(name.to_string(), raw);
        }
        let dst = self.pooled(len * 2)?;
        let code = match ty {
            VitDType::F32 => 0,
            VitDType::F16 => 1,
            VitDType::BF16 => 2,
        };
        let resident = self.resident.borrow();
        let raw = resident.get(name).expect("just stored");
        // SAFETY: `raw` holds `len` values of the type `code`, `dst` has room for `len` f16.
        chk("vit_to_half", unsafe {
            rsycl_vit_to_half(self.dev.c(), raw.ptr as *const c_void, code, dst.ptr, len)
        })?;
        Ok(dst)
    }

    /// `y = x · wᵀ + b` with `w` from [`Self::weight`].
    #[allow(clippy::too_many_arguments)]
    fn linear_w(
        &self,
        y: &DeviceBuf,
        x: &DeviceBuf,
        w: &DeviceBuf,
        b: &DeviceBuf,
        n: usize,
        k: usize,
        m: usize,
    ) -> Result<()> {
        if !self.xmx || k % 16 != 0 || m % 16 != 0 {
            return self.linear(y, x, w, b, n, k, m);
        }
        need(x, n * k, "vit linear x")?;
        need(b, m, "vit linear b")?;
        need(y, n * m, "vit linear y")?;
        // activations to f16, rows padded to a multiple of 32 (the tile loads read whole tiles)
        let xh = self.pooled(n.div_ceil(32) * 32 * k * 2)?;
        self.timed(0, || {
            // SAFETY: `x` holds `n·k` f32 and `xh` has room for the padded f16 copy.
            chk("vit_to_half", unsafe {
                rsycl_vit_to_half(self.dev.c(), x.ptr, 0, xh.ptr, n * k)
            })?;
            // SAFETY: `w` is `m × k` f16, `xh` padded to whole tiles, `y` is `n × m`.
            chk("vit_linear_xmx", unsafe {
                rsycl_vit_linear_xmx(
                    self.dev.c(),
                    xh.ptr,
                    w.ptr,
                    f(b),
                    fm(y),
                    ci(n),
                    ci(k),
                    ci(m),
                )
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn linear(
        &self,
        y: &DeviceBuf,
        x: &DeviceBuf,
        w: &DeviceBuf,
        b: &DeviceBuf,
        n: usize,
        k: usize,
        m: usize,
    ) -> Result<()> {
        need(x, n * k, "vit linear x")?;
        need(w, m * k, "vit linear w")?;
        need(b, m, "vit linear b")?;
        need(y, n * m, "vit linear y")?;
        self.timed(0, || {
            // SAFETY: sizes checked above.
            chk("vit_linear", unsafe {
                rsycl_vit_linear(self.dev.c(), f(x), f(w), f(b), fm(y), ci(n), ci(k), ci(m))
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_norm(
        &self,
        out: &DeviceBuf,
        x: &DeviceBuf,
        w: &DeviceBuf,
        b: &DeviceBuf,
        rows: usize,
        e: usize,
        eps: f32,
    ) -> Result<()> {
        need(x, rows * e, "vit ln x")?;
        need(out, rows * e, "vit ln out")?;
        // SAFETY: sizes checked above.
        chk("vit_layernorm", unsafe {
            rsycl_vit_layernorm(
                self.dev.c(),
                f(x),
                f(w),
                f(b),
                fm(out),
                ci(rows),
                ci(e),
                eps,
            )
        })
    }

    fn add(&self, y: &DeviceBuf, x: &DeviceBuf, n: usize) -> Result<()> {
        need(y, n, "vit add y")?;
        need(x, n, "vit add x")?;
        // SAFETY: sizes checked above.
        chk("vit_add", unsafe {
            rsycl_vit_add(self.dev.c(), fm(y), f(x), n)
        })
    }

    fn gelu(&self, x: &DeviceBuf, n: usize) -> Result<()> {
        need(x, n, "vit gelu")?;
        // SAFETY: size checked above.
        chk("vit_gelu", unsafe {
            rsycl_vit_gelu(self.dev.c(), fm(x), n)
        })
    }

    /// Runs the tower on one image; returns `n / merge_tokens` rows of `proj_dim` values.
    pub fn encode(&self, spec: &VitSpec, w: &dyn VitWeights, inp: &VitInput) -> Result<Vec<f32>> {
        let (n, e, hd) = (inp.n, spec.n_embd, spec.n_embd / spec.n_head);
        let half = hd / 2;
        let m = spec.merge_tokens;
        if n == 0 || n % m != 0 || n > VIT_MAX_TOKENS || hd > 256 || hd % 2 != 0 {
            return Err(SyclError::Shape(format!(
                "{n} patches of head size {hd}: outside what the SYCL encoder takes"
            )));
        }
        if inp.patches.len() != n * spec.patch_len
            || inp.pos.len() != n * e
            || inp.rope.len() != n * half * 2
        {
            return Err(SyclError::Shape("vision input sizes".into()));
        }
        let up = |data: &[f32]| -> Result<DeviceBuf> {
            let b = self.buf(data.len())?;
            // SAFETY: reinterpreting `f32` as bytes of the same length.
            let bytes = unsafe {
                std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
            };
            b.write(bytes)?;
            Ok(b)
        };
        // Patch embedding: conv as a GEMM over flattened patches (the two temporal kernels summed).
        let x = self.buf(n * e)?;
        {
            let pin = up(inp.patches)?;
            let pw = self.tensor(w, "v.patch_embd.weight", e * spec.patch_len, None)?;
            let pw = self.tensor(w, "v.patch_embd.weight.1", e * spec.patch_len, Some(pw))?;
            let pb = self.tensor(w, "v.patch_embd.bias", e, None)?;
            self.linear(&x, &pin, &pw, &pb, n, spec.patch_len, e)?;
            let pos = up(inp.pos)?;
            self.add(&x, &pos, n * e)?;
        }
        let rope = up(inp.rope)?;

        let cur = self.buf(n * e)?;
        let qkv = self.buf(n * 3 * e)?;
        let ctx = self.buf(n * e)?;
        let proj = self.buf(n * e)?;
        let h = self.buf(n * spec.n_ff)?;
        let scale = 1.0 / (hd as f32).sqrt();
        for li in 0..spec.n_layer {
            let nm = |t: &str| format!("v.blk.{li}.{t}");
            let t = |name: &str, len: usize| self.tensor(w, &nm(name), len, None);
            let wt = |name: &str, len: usize| self.weight(w, &nm(name), len);
            let (ln_w, ln_b) = (t("ln1.weight", e)?, t("ln1.bias", e)?);
            self.layer_norm(&cur, &x, &ln_w, &ln_b, n, e, spec.eps)?;
            let (qw, qb) = (
                wt("attn_qkv.weight", 3 * e * e)?,
                t("attn_qkv.bias", 3 * e)?,
            );
            self.linear_w(&qkv, &cur, &qw, &qb, n, e, 3 * e)?;
            drop((qw, qb));
            // SAFETY: `qkv` is `n × 3e` and `rope` `n × half × 2`, checked above.
            chk("vit_rope", unsafe {
                rsycl_vit_rope(
                    self.dev.c(),
                    fm(&qkv),
                    f(&rope),
                    ci(n),
                    ci(spec.n_head),
                    ci(hd),
                )
            })?;
            self.timed(1, || {
                // SAFETY: `qkv` is `n × 3e`, `ctx` `n × e`.
                chk("vit_attention", unsafe {
                    rsycl_vit_attention(
                        self.dev.c(),
                        f(&qkv),
                        fm(&ctx),
                        ci(n),
                        ci(spec.n_head),
                        ci(hd),
                        scale,
                    )
                })
            })?;
            let (ow, ob) = (wt("attn_out.weight", e * e)?, t("attn_out.bias", e)?);
            self.linear_w(&proj, &ctx, &ow, &ob, n, e, e)?;
            drop((ow, ob));
            self.add(&x, &proj, n * e)?;
            let (ln_w, ln_b) = (t("ln2.weight", e)?, t("ln2.bias", e)?);
            self.layer_norm(&cur, &x, &ln_w, &ln_b, n, e, spec.eps)?;
            let ff = spec.n_ff;
            let (uw, ub) = (wt("ffn_up.weight", e * ff)?, t("ffn_up.bias", ff)?);
            self.linear_w(&h, &cur, &uw, &ub, n, e, ff)?;
            drop((uw, ub));
            self.gelu(&h, n * ff)?;
            let (dw, db) = (wt("ffn_down.weight", e * ff)?, t("ffn_down.bias", e)?);
            self.linear_w(&proj, &h, &dw, &db, n, ff, e)?;
            drop((dw, db));
            self.add(&x, &proj, n * e)?;
        }
        let (ln_w, ln_b) = (
            self.tensor(w, "v.post_ln.weight", e, None)?,
            self.tensor(w, "v.post_ln.bias", e, None)?,
        );
        self.layer_norm(&cur, &x, &ln_w, &ln_b, n, e, spec.eps)?;
        // Merge: consecutive tokens are one row of m·e values.
        let (me, nt) = (m * e, n / m);
        let (w0, b0) = (
            self.weight(w, "mm.0.weight", me * me)?,
            self.tensor(w, "mm.0.bias", me, None)?,
        );
        let hm = self.buf(nt * me)?;
        self.linear_w(&hm, &cur, &w0, &b0, nt, me, me)?;
        self.gelu(&hm, nt * me)?;
        let (w2, b2) = (
            self.weight(w, "mm.2.weight", me * spec.proj_dim)?,
            self.tensor(w, "mm.2.bias", spec.proj_dim, None)?,
        );
        let out = self.buf(nt * spec.proj_dim)?;
        self.linear_w(&out, &hm, &w2, &b2, nt, me, spec.proj_dim)?;
        let mut host = vec![0f32; nt * spec.proj_dim];
        // SAFETY: `host` is `nt × proj_dim` f32; viewing it as bytes of the same length.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, host.len() * 4) };
        out.read(bytes)?;
        if std::env::var_os("RUSTICO_VIT_TIMING").is_some() {
            let up = UPLOAD_NS.swap(0, std::sync::atomic::Ordering::Relaxed);
            let ph =
                |i: usize| PHASE_NS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
            eprintln!(
                "vision: uploads {:.0} ms, linear {:.0} ms, attention {:.0} ms",
                up as f64 / 1e6,
                ph(0),
                ph(1)
            );
        }
        Ok(host)
    }
}
