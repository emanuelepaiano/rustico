//! The vision transformer of a multimodal projector on the GPU (M15): f32 SGEMMs (cuBLAS) and the
//! kernels of `vision.cu`, the same arithmetic as the CPU reference in `rustico-vision`.
//!
//! The weights stay in the host (the mmproj file); each tensor is uploaded in its stored type,
//! converted to f32 on the device and dropped after its layer, so the encoder needs activations
//! plus about two layers of f32 weights (~150 MB for the Qwen4 tower) and nothing in between
//! images. A failed allocation is an error the caller answers with the CPU encoder.

use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, sys::cublasOperation_t};
use cudarc::driver::{LaunchConfig, PushKernelArg};

use crate::device::{Device, Stream};
use crate::kernels::Kernels;
use crate::pool::{DeviceBuf, MemPool};
use crate::{CudaError, Result};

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

/// Shape of the tower (`v.blk.N.*` tensors, `v.patch_embd.weight` + `.1`, `v.post_ln.*`, `mm.0.*`
/// and `mm.2.*`).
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

/// What the host prepares for one `inkling2v` image.
pub struct VitInklingInput<'a> {
    pub patches: &'a [f32],
    pub pos: &'a [f32],
    pub cls: &'a [f32],
    pub rope: &'a [f32],
    pub nx: usize,
    pub ny: usize,
    pub merge: usize,
}

/// Most tokens the attention kernel holds the scores of in shared memory.
pub const VIT_MAX_TOKENS: usize = 10_000;

/// A stream, a cuBLAS handle and a pool of its own on a device: independent of the language
/// model's backend (it shares the device's primary context, so it only competes for memory).
pub struct VitGpu {
    k: Kernels,
    pool: MemPool,
    stream: Stream,
    blas: CudaBlas,
}

fn kerr(what: &str, e: impl std::fmt::Debug) -> CudaError {
    CudaError::Kernel(format!("{what}: {e:?}"))
}

fn u32a(v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| CudaError::Size {
        need: v,
        have: u32::MAX as usize,
    })
}

impl VitGpu {
    /// On device `ordinal`, allocating at most `budget` bytes.
    pub fn new(ordinal: usize, budget: usize) -> Result<Self> {
        let device = Device::new(ordinal)?;
        let k = Kernels::load(&device)?;
        let stream = device.new_stream()?;
        let blas = CudaBlas::new(stream.inner.clone()).map_err(|e| kerr("cuBLAS", e))?;
        Ok(Self {
            k,
            pool: MemPool::new(&device, budget),
            stream,
            blas,
        })
    }

    fn buf(&self, floats: usize) -> Result<DeviceBuf> {
        self.pool.alloc(floats.max(1) * 4, &self.stream)
    }

    fn launch_1d(&self, n: usize) -> LaunchConfig {
        self.k.grid_1d(n)
    }

    /// A tensor of `want` elements as f32 on the device (`add`: summed into `into`).
    fn tensor(
        &self,
        w: &dyn VitWeights,
        name: &str,
        want: usize,
        into: Option<DeviceBuf>,
    ) -> Result<DeviceBuf> {
        let (ty, bytes) = w
            .tensor(name)
            .ok_or_else(|| CudaError::Kernel(format!("tensor {name} missing")))?;
        let size = match ty {
            VitDType::F32 => 4,
            _ => 2,
        };
        if bytes.len() != want * size {
            return Err(CudaError::Kernel(format!(
                "tensor {name}: {} bytes, expected {}",
                bytes.len(),
                want * size
            )));
        }
        let mut raw = self.pool.alloc(bytes.len().max(4), &self.stream)?;
        raw.upload(bytes, &self.stream)?;
        let add = into.is_some();
        let mut dst = match into {
            Some(d) => d,
            None => self.buf(want)?,
        };
        let f = self.k.function("vision", "vit_convert")?;
        let (ty, n64, add) = (ty as i32, want as u64, add as i32);
        let mut b = self.stream.inner.launch_builder(&f);
        b.arg(raw.raw())
            .arg(&ty)
            .arg(dst.raw_mut())
            .arg(&n64)
            .arg(&add);
        // SAFETY: `vit_convert(const uchar*, int, float*, ull, int)` matches the arguments; `raw`
        // holds `want` elements of the stored type and `dst` `want` f32 (both checked above).
        unsafe { b.launch(self.launch_1d(want)) }.map_err(CudaError::from)?;
        Ok(dst)
    }

    /// `y[t] = W · x[t] + b` for `rows` rows: `W` is `n_out × n_in` (row per output).
    #[allow(clippy::too_many_arguments)]
    fn linear_opt_bias(
        &self,
        y: &mut DeviceBuf,
        x: &DeviceBuf,
        w: &DeviceBuf,
        b: Option<&DeviceBuf>,
        rows: usize,
        n_in: usize,
        n_out: usize,
    ) -> Result<()> {
        x.check_len::<f32>(rows * n_in)?;
        w.check_len::<f32>(n_in * n_out)?;
        y.check_len::<f32>(rows * n_out)?;
        let cfg = GemmConfig {
            transa: cublasOperation_t::CUBLAS_OP_T,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: n_out as i32,
            n: rows as i32,
            k: n_in as i32,
            alpha: 1.0f32,
            lda: n_in as i32,
            ldb: n_in as i32,
            beta: 0.0f32,
            ldc: n_out as i32,
        };
        // SAFETY: the buffers are 256-byte aligned f32 data of the sizes checked above.
        unsafe {
            let a = w
                .raw()
                .transmute::<f32>(n_in * n_out)
                .expect("size checked");
            let bm = x.raw().transmute::<f32>(rows * n_in).expect("size checked");
            let mut c = y
                .raw_mut()
                .transmute_mut::<f32>(rows * n_out)
                .expect("size checked");
            self.blas
                .gemm(cfg, &a, &bm, &mut c)
                .map_err(|e| kerr("SGEMM", e))?;
        }
        if let Some(bb) = b {
            let f = self.k.function("vision", "vit_bias")?;
            let (r64, cols) = (rows as u64, u32a(n_out)?);
            let mut bl = self.stream.inner.launch_builder(&f);
            bl.arg(y.raw_mut()).arg(bb.raw()).arg(&r64).arg(&cols);
            // SAFETY: `vit_bias(float*, const float*, ull, uint)`; sizes checked.
            unsafe { bl.launch(self.launch_1d(rows * n_out)) }.map_err(CudaError::from)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn linear(
        &self,
        y: &mut DeviceBuf,
        x: &DeviceBuf,
        w: &DeviceBuf,
        b: &DeviceBuf,
        rows: usize,
        n_in: usize,
        n_out: usize,
    ) -> Result<()> {
        self.linear_opt_bias(y, x, w, Some(b), rows, n_in, n_out)
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_norm(
        &self,
        out: &mut DeviceBuf,
        x: &DeviceBuf,
        w: &DeviceBuf,
        b: &DeviceBuf,
        rows: usize,
        e: usize,
        eps: f32,
    ) -> Result<()> {
        x.check_len::<f32>(rows * e)?;
        out.check_len::<f32>(rows * e)?;
        let f = self.k.function("vision", "vit_layernorm")?;
        let e32 = u32a(e)? as i32;
        let mut bl = self.stream.inner.launch_builder(&f);
        bl.arg(x.raw())
            .arg(w.raw())
            .arg(b.raw())
            .arg(out.raw_mut())
            .arg(&e32)
            .arg(&eps);
        let cfg = LaunchConfig {
            grid_dim: (u32a(rows)?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `vit_layernorm(const float*, const float*, const float*, float*, int, float)`;
        // x and out hold `rows × e`, w and b `e` floats.
        unsafe { bl.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    fn add(&self, y: &mut DeviceBuf, x: &DeviceBuf, n: usize) -> Result<()> {
        y.check_len::<f32>(n)?;
        x.check_len::<f32>(n)?;
        let f = self.k.function("util", "axpy_f32")?;
        let (a, n64) = (1.0f32, n as u64);
        let mut bl = self.stream.inner.launch_builder(&f);
        bl.arg(y.raw_mut()).arg(x.raw()).arg(&a).arg(&n64);
        // SAFETY: `axpy_f32(float*, const float*, float, ull)`; distinct buffers of ≥ n floats.
        unsafe { bl.launch(self.launch_1d(n)) }.map_err(CudaError::from)?;
        Ok(())
    }

    fn gelu(&self, x: &mut DeviceBuf, n: usize) -> Result<()> {
        x.check_len::<f32>(n)?;
        let f = self.k.function("vision", "vit_gelu")?;
        let n64 = n as u64;
        let mut bl = self.stream.inner.launch_builder(&f);
        bl.arg(x.raw_mut()).arg(&n64);
        // SAFETY: `vit_gelu(float*, ull)`; x holds ≥ n floats.
        unsafe { bl.launch(self.launch_1d(n)) }.map_err(CudaError::from)?;
        Ok(())
    }

    fn gelu_erf(&self, x: &mut DeviceBuf, n: usize) -> Result<()> {
        x.check_len::<f32>(n)?;
        let f = self.k.function("vision", "vit_gelu_erf")?;
        let n64 = n as u64;
        let mut bl = self.stream.inner.launch_builder(&f);
        bl.arg(x.raw_mut()).arg(&n64);
        // SAFETY: `vit_gelu_erf(float*, ull)`; x holds ≥ n floats.
        unsafe { bl.launch(self.launch_1d(n)) }.map_err(CudaError::from)?;
        Ok(())
    }

    fn mul_row(&self, x: &mut DeviceBuf, s: &DeviceBuf, rows: usize, cols: usize) -> Result<()> {
        x.check_len::<f32>(rows * cols)?;
        s.check_len::<f32>(cols)?;
        let f = self.k.function("vision", "vit_mul_row")?;
        let (r64, c32) = (rows as u64, u32a(cols)?);
        let mut bl = self.stream.inner.launch_builder(&f);
        bl.arg(x.raw_mut()).arg(s.raw()).arg(&r64).arg(&c32);
        // SAFETY: `vit_mul_row(float*, const float*, ull, uint)`; sizes checked.
        unsafe { bl.launch(self.launch_1d(rows * cols)) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Runs the `inkling2v` vision tower + patch merger + projector on CUDA.
    pub fn encode_inkling2v(
        &self,
        spec: &VitSpec,
        w: &dyn VitWeights,
        inp: &VitInklingInput,
    ) -> Result<Vec<f32>> {
        let (nx, ny, merge) = (inp.nx, inp.ny, inp.merge);
        let n_patches = nx * ny;
        let n = n_patches + 1;
        let (e, hd) = (spec.n_embd, spec.n_embd / spec.n_head);
        let half = hd / 2;
        let m = merge * merge;
        if n_patches == 0
            || nx % merge != 0
            || ny % merge != 0
            || n > VIT_MAX_TOKENS
            || hd > 256
            || hd % 2 != 0
        {
            return Err(CudaError::Kernel(format!(
                "inkling2v: {nx}×{ny} patches, head_dim {hd} outside CUDA limits"
            )));
        }
        if inp.patches.len() != n_patches * spec.patch_len
            || inp.pos.len() != n_patches * e
            || inp.cls.len() != e
            || inp.rope.len() != n * half * 2
        {
            return Err(CudaError::Kernel("inkling2v vision input sizes".into()));
        }
        let s = &self.stream;
        let mut x = self.buf(n * e)?;
        {
            let mut pin = self.buf(inp.patches.len())?;
            pin.upload(inp.patches, s)?;
            let mut patch_out = self.buf(n_patches * e)?;
            let pw = self.tensor(w, "v.patch_embd.weight", e * spec.patch_len, None)?;
            self.linear_opt_bias(
                &mut patch_out,
                &pin,
                &pw,
                None,
                n_patches,
                spec.patch_len,
                e,
            )?;
            let mut pos = self.buf(n_patches * e)?;
            pos.upload(inp.pos, s)?;
            self.add(&mut patch_out, &pos, n_patches * e)?;
            let mut cls_buf = self.buf(e)?;
            cls_buf.upload(inp.cls, s)?;
            let f = self.k.function("vision", "vit_prepend_cls")?;
            let (np32, e32) = (u32a(n_patches)? as i32, u32a(e)? as i32);
            let mut bl = s.inner.launch_builder(&f);
            bl.arg(cls_buf.raw())
                .arg(patch_out.raw())
                .arg(x.raw_mut())
                .arg(&np32)
                .arg(&e32);
            // SAFETY: `vit_prepend_cls(const float*, const float*, float*, int, int)`.
            unsafe { bl.launch(self.launch_1d(n * e)) }.map_err(CudaError::from)?;
        }
        let mut rope = self.buf(inp.rope.len())?;
        rope.upload(inp.rope, s)?;

        let mut cur = self.buf(n * e)?;
        {
            let (pre_w, pre_b) = (
                self.tensor(w, "v.pre_ln.weight", e, None)?,
                self.tensor(w, "v.pre_ln.bias", e, None)?,
            );
            self.layer_norm(&mut cur, &x, &pre_w, &pre_b, n, e, spec.eps)?;
            std::mem::swap(&mut x, &mut cur);
        }

        let mut q = self.buf(n * e)?;
        let mut k = self.buf(n * e)?;
        let mut v = self.buf(n * e)?;
        let mut qkv = self.buf(n * 3 * e)?;
        let mut ctx = self.buf(n * e)?;
        let mut proj = self.buf(n * e)?;
        let mut h = self.buf(n * spec.n_ff)?;
        let (n32, e32, nh32, hd32) = (
            u32a(n)? as i32,
            u32a(e)? as i32,
            u32a(spec.n_head)? as i32,
            u32a(hd)? as i32,
        );
        for li in 0..spec.n_layer {
            let nm = |t: &str| format!("v.blk.{li}.{t}");
            let t = |name: &str, len: usize| self.tensor(w, &nm(name), len, None);
            let (ln_w, ln_b) = (t("ln1.weight", e)?, t("ln1.bias", e)?);
            self.layer_norm(&mut cur, &x, &ln_w, &ln_b, n, e, spec.eps)?;
            {
                let (qw, qb) = (t("attn_q.weight", e * e)?, t("attn_q.bias", e)?);
                self.linear(&mut q, &cur, &qw, &qb, n, e, e)?;
            }
            {
                let (kw, kb) = (t("attn_k.weight", e * e)?, t("attn_k.bias", e)?);
                self.linear(&mut k, &cur, &kw, &kb, n, e, e)?;
            }
            {
                let (vw, vb) = (t("attn_v.weight", e * e)?, t("attn_v.bias", e)?);
                self.linear(&mut v, &cur, &vw, &vb, n, e, e)?;
            }
            {
                let f = self.k.function("vision", "vit_pack_qkv")?;
                let mut bl = s.inner.launch_builder(&f);
                bl.arg(q.raw())
                    .arg(k.raw())
                    .arg(v.raw())
                    .arg(qkv.raw_mut())
                    .arg(&n32)
                    .arg(&e32);
                // SAFETY: `vit_pack_qkv(q, k, v, qkv, n, e)`.
                unsafe { bl.launch(self.launch_1d(n * e)) }.map_err(CudaError::from)?;
            }
            {
                let f = self.k.function("vision", "vit_rope_norm")?;
                let mut bl = s.inner.launch_builder(&f);
                bl.arg(qkv.raw_mut())
                    .arg(rope.raw())
                    .arg(&n32)
                    .arg(&nh32)
                    .arg(&hd32);
                // SAFETY: `vit_rope_norm(qkv, rope, n, heads, hd)`.
                unsafe { bl.launch(self.launch_1d(n * 2 * spec.n_head * half)) }
                    .map_err(CudaError::from)?;
            }
            self.attention(&mut ctx, &qkv, n, spec.n_head, hd)?;
            {
                let (ow, ob) = (t("attn_out.weight", e * e)?, t("attn_out.bias", e)?);
                self.linear(&mut proj, &ctx, &ow, &ob, n, e, e)?;
            }
            let ls1 = t("ls1.weight", e)?;
            self.mul_row(&mut proj, &ls1, n, e)?;
            self.add(&mut x, &proj, n * e)?;

            let (ln_w, ln_b) = (t("ln2.weight", e)?, t("ln2.bias", e)?);
            self.layer_norm(&mut cur, &x, &ln_w, &ln_b, n, e, spec.eps)?;
            let ff = spec.n_ff;
            {
                let (uw, ub) = (t("ffn_up.weight", e * ff)?, t("ffn_up.bias", ff)?);
                self.linear(&mut h, &cur, &uw, &ub, n, e, ff)?;
            }
            self.gelu_erf(&mut h, n * ff)?;
            {
                let (dw, db) = (t("ffn_down.weight", e * ff)?, t("ffn_down.bias", e)?);
                self.linear(&mut proj, &h, &dw, &db, n, ff, e)?;
            }
            let ls2 = t("ls2.weight", e)?;
            self.mul_row(&mut proj, &ls2, n, e)?;
            self.add(&mut x, &proj, n * e)?;
        }

        let (me, nt) = (m * e, n_patches / m);
        let mut merged = self.buf(nt * me)?;
        {
            let f = self.k.function("vision", "vit_merge_patches")?;
            let (nx32, ny32, m32) = (u32a(nx)? as i32, u32a(ny)? as i32, u32a(merge)? as i32);
            let mut bl = s.inner.launch_builder(&f);
            bl.arg(x.raw())
                .arg(merged.raw_mut())
                .arg(&nx32)
                .arg(&ny32)
                .arg(&m32)
                .arg(&e32);
            // SAFETY: `vit_merge_patches(src, dst, nx, ny, merge, e)`.
            unsafe { bl.launch(self.launch_1d(nt * me)) }.map_err(CudaError::from)?;
        }
        let mut hm = self.buf(nt * me)?;
        {
            let w1 = self.tensor(w, "mm.1.weight", me * me, None)?;
            self.linear_opt_bias(&mut hm, &merged, &w1, None, nt, me, me)?;
        }
        self.gelu_erf(&mut hm, nt * me)?;
        let mut out = self.buf(nt * spec.proj_dim)?;
        {
            let w2 = self.tensor(w, "mm.2.weight", me * spec.proj_dim, None)?;
            self.linear_opt_bias(&mut out, &hm, &w2, None, nt, me, spec.proj_dim)?;
        }
        let mut host = vec![0f32; nt * spec.proj_dim];
        out.download(&mut host, s)?;
        Ok(host)
    }

    /// Runs the tower: `n_tokens / merge_tokens × proj_dim` embeddings.
    pub fn encode(&self, spec: &VitSpec, w: &dyn VitWeights, inp: &VitInput) -> Result<Vec<f32>> {
        let (n, e, hd) = (inp.n, spec.n_embd, spec.n_embd / spec.n_head);
        let half = hd / 2;
        let m = spec.merge_tokens;
        if n == 0 || n % m != 0 || n > VIT_MAX_TOKENS || hd > 256 || hd % 2 != 0 {
            return Err(CudaError::Kernel(format!(
                "{n} patches of head size {hd}: outside what the GPU encoder takes"
            )));
        }
        if inp.patches.len() != n * spec.patch_len
            || inp.pos.len() != n * e
            || inp.rope.len() != n * half * 2
        {
            return Err(CudaError::Kernel("vision input sizes".into()));
        }
        let s = &self.stream;
        // Patch embedding: conv as an SGEMM over flattened patches (the two temporal kernels summed).
        let mut x = self.buf(n * e)?;
        {
            let mut pin = self.buf(inp.patches.len())?;
            pin.upload(inp.patches, s)?;
            let pw = self.tensor(w, "v.patch_embd.weight", e * spec.patch_len, None)?;
            let pw = self.tensor(w, "v.patch_embd.weight.1", e * spec.patch_len, Some(pw))?;
            let pb = self.tensor(w, "v.patch_embd.bias", e, None)?;
            self.linear(&mut x, &pin, &pw, &pb, n, spec.patch_len, e)?;
            let mut pos = self.buf(n * e)?;
            pos.upload(inp.pos, s)?;
            self.add(&mut x, &pos, n * e)?;
        }
        let mut rope = self.buf(inp.rope.len())?;
        rope.upload(inp.rope, s)?;

        let mut cur = self.buf(n * e)?;
        let mut qkv = self.buf(n * 3 * e)?;
        let mut ctx = self.buf(n * e)?;
        let mut proj = self.buf(n * e)?;
        let mut h = self.buf(n * spec.n_ff)?;
        for li in 0..spec.n_layer {
            let nm = |t: &str| format!("v.blk.{li}.{t}");
            let t = |name: &str, len: usize| self.tensor(w, &nm(name), len, None);
            let (ln_w, ln_b) = (t("ln1.weight", e)?, t("ln1.bias", e)?);
            self.layer_norm(&mut cur, &x, &ln_w, &ln_b, n, e, spec.eps)?;
            let (qw, qb) = (t("attn_qkv.weight", 3 * e * e)?, t("attn_qkv.bias", 3 * e)?);
            self.linear(&mut qkv, &cur, &qw, &qb, n, e, 3 * e)?;
            drop((qw, qb));
            self.rope(&mut qkv, &rope, n, spec.n_head, hd)?;
            self.attention(&mut ctx, &qkv, n, spec.n_head, hd)?;
            let (ow, ob) = (t("attn_out.weight", e * e)?, t("attn_out.bias", e)?);
            self.linear(&mut proj, &ctx, &ow, &ob, n, e, e)?;
            drop((ow, ob));
            self.add(&mut x, &proj, n * e)?;
            let (ln_w, ln_b) = (t("ln2.weight", e)?, t("ln2.bias", e)?);
            self.layer_norm(&mut cur, &x, &ln_w, &ln_b, n, e, spec.eps)?;
            let ff = spec.n_ff;
            let (uw, ub) = (t("ffn_up.weight", e * ff)?, t("ffn_up.bias", ff)?);
            self.linear(&mut h, &cur, &uw, &ub, n, e, ff)?;
            drop((uw, ub));
            self.gelu(&mut h, n * ff)?;
            let (dw, db) = (t("ffn_down.weight", e * ff)?, t("ffn_down.bias", e)?);
            self.linear(&mut proj, &h, &dw, &db, n, ff, e)?;
            drop((dw, db));
            self.add(&mut x, &proj, n * e)?;
        }
        let (ln_w, ln_b) = (
            self.tensor(w, "v.post_ln.weight", e, None)?,
            self.tensor(w, "v.post_ln.bias", e, None)?,
        );
        self.layer_norm(&mut cur, &x, &ln_w, &ln_b, n, e, spec.eps)?;
        // Merge: consecutive tokens are one row of m·e values.
        let (me, nt) = (m * e, n / m);
        let (w0, b0) = (
            self.tensor(w, "mm.0.weight", me * me, None)?,
            self.tensor(w, "mm.0.bias", me, None)?,
        );
        let mut hm = self.buf(nt * me)?;
        self.linear(&mut hm, &cur, &w0, &b0, nt, me, me)?;
        self.gelu(&mut hm, nt * me)?;
        let (w2, b2) = (
            self.tensor(w, "mm.2.weight", me * spec.proj_dim, None)?,
            self.tensor(w, "mm.2.bias", spec.proj_dim, None)?,
        );
        let mut out = self.buf(nt * spec.proj_dim)?;
        self.linear(&mut out, &hm, &w2, &b2, nt, me, spec.proj_dim)?;
        let mut host = vec![0f32; nt * spec.proj_dim];
        out.download(&mut host, s)?;
        Ok(host)
    }

    fn rope(
        &self,
        qkv: &mut DeviceBuf,
        rope: &DeviceBuf,
        n: usize,
        heads: usize,
        hd: usize,
    ) -> Result<()> {
        qkv.check_len::<f32>(n * 3 * heads * hd)?;
        rope.check_len::<f32>(n * hd)?;
        let f = self.k.function("vision", "vit_rope")?;
        let (n32, h32, hd32) = (u32a(n)? as i32, u32a(heads)? as i32, u32a(hd)? as i32);
        let mut bl = self.stream.inner.launch_builder(&f);
        bl.arg(qkv.raw_mut())
            .arg(rope.raw())
            .arg(&n32)
            .arg(&h32)
            .arg(&hd32);
        // SAFETY: `vit_rope(float*, const float*, int, int, int)`; sizes checked above.
        unsafe { bl.launch(self.launch_1d(n * 2 * heads * hd / 2)) }.map_err(CudaError::from)?;
        Ok(())
    }

    fn attention(
        &self,
        out: &mut DeviceBuf,
        qkv: &DeviceBuf,
        n: usize,
        heads: usize,
        hd: usize,
    ) -> Result<()> {
        qkv.check_len::<f32>(n * 3 * heads * hd)?;
        out.check_len::<f32>(n * heads * hd)?;
        let f = self.k.function("vision", "vit_attention")?;
        let (n32, h32, hd32) = (u32a(n)? as i32, u32a(heads)? as i32, u32a(hd)? as i32);
        let scale = 1.0 / (hd as f32).sqrt();
        let cfg = LaunchConfig {
            grid_dim: (u32a(n)?, u32a(heads)?, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: ((hd + n + 32 + 256) * 4) as u32,
        };
        let mut bl = self.stream.inner.launch_builder(&f);
        bl.arg(qkv.raw())
            .arg(out.raw_mut())
            .arg(&n32)
            .arg(&h32)
            .arg(&hd32)
            .arg(&scale);
        // SAFETY: `vit_attention(const float*, float*, int, int, int, float)` with the dynamic
        // shared memory it documents (n ≤ VIT_MAX_TOKENS keeps it under 48 KB); sizes checked.
        unsafe { bl.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }
}
