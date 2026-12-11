//! [`VulkanBackend`]: the `Backend` trait over a Vulkan device (M12).
//!
//! Ported to the GPU so far: buffers, `matmul` (every quantized type with a shader), `rms_norm`.
//! The embedding stays on the host (one row per token). The block ops (hyper-connections,
//! DeltaNet, sparse attention, MoE, Engram) run on the host reference through a download/upload
//! of their activations, until each gets its own shaders: correct, not fast. Weights of a type
//! without a shader also stay on the host.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use rustico_backend::blocks::{
    DeltaNetDims, DeltaNetViews, EngramParams, EngramViews, HcDims, HcMixViews, MoeDims, MoeViews,
    QsaDims, QsaViews,
};
use rustico_backend::{AttentionMark, Backend, DeviceReport, EngramMark, QTensor};
use rustico_cpu::CpuBackend;
use rustico_cpu::reference::deltanet::{DeltaNetState, DeltaNetWeights};
use rustico_cpu::reference::engram::{EngramState, EngramWeights};
use rustico_cpu::reference::hc::HcMixWeights;
use rustico_cpu::reference::moe::MoeWeights;
use rustico_cpu::reference::qsa::{QsaCache, QsaWeights};
use rustico_cpu::reference::{Matrix, WeightError};
use rustico_gguf::GgmlType;

use crate::tables::{WORDS, iq_tables};
use crate::{Buffer, Pipeline, VkDevice, VkError};

#[derive(Debug, thiserror::Error)]
pub enum VkBackendError {
    #[error(transparent)]
    Vk(#[from] VkError),
    #[error(transparent)]
    Host(#[from] WeightError),
    #[error("{0}")]
    Other(String),
}

type Result<T> = std::result::Result<T, VkBackendError>;

/// An f32 activation buffer on the device.
pub struct VkBuf {
    buf: Buffer,
    len: usize,
}

/// A norm scale: on the host (for fallbacks) and on the device.
pub struct VkVector {
    host: Vec<f32>,
    gpu: Buffer,
}

/// A weight matrix on the device in its GGUF layout, or on the host when no shader handles its
/// type.
pub enum VkMatrix<'m> {
    Gpu {
        buf: Buffer,
        shader: &'static str,
        tabbed: bool,
        rows: usize,
        cols: usize,
    },
    Host(Matrix<'m>),
}

/// `(shader, needs the IQ lookup tables)` of a weight type.
fn shader_of(ty: GgmlType) -> Option<(&'static str, bool)> {
    use GgmlType as T;
    Some(match ty {
        T::F32 => ("matvec_f32", false),
        T::F16 => ("matvec_f16", false),
        T::BF16 => ("matvec_bf16", false),
        T::Q8_0 => ("matvec_q8_0", false),
        T::Q4_K => ("matvec_q4_k", false),
        T::Q5_K => ("matvec_q5_k", false),
        T::Q6_K => ("matvec_q6_k", false),
        T::IQ4_XS => ("matvec_iq4_xs", false),
        T::IQ2_XXS => ("matvec_iq2_xxs", true),
        T::IQ2_XS => ("matvec_iq2_xs", true),
        T::IQ2_S => ("matvec_iq2_s", true),
        T::IQ3_XXS => ("matvec_iq3_xxs", true),
        T::IQ3_S => ("matvec_iq3_s", true),
        T::IQ1_S => ("matvec_iq1_s", true),
        T::IQ1_M => ("matvec_iq1_m", true),
        _ => return None,
    })
}

/// Pipelines by (shader, buffers, push-constant size).
type PipeCache = HashMap<(&'static str, usize, u32), Arc<Pipeline>>;

pub struct VulkanBackend {
    dev: VkDevice,
    cpu: CpuBackend,
    tables: Buffer,
    pipes: Mutex<PipeCache>,
}

impl VulkanBackend {
    pub fn new(device_index: usize) -> Result<Self> {
        let dev = VkDevice::open(device_index)?;
        let tables = dev.alloc_device(4 * WORDS as u64)?;
        dev.write(&tables, 0, &iq_tables())?;
        Ok(Self {
            dev,
            cpu: CpuBackend::new(),
            tables,
            pipes: Mutex::new(HashMap::new()),
        })
    }

    pub fn device(&self) -> &VkDevice {
        &self.dev
    }

    fn pipe(&self, name: &'static str, buffers: usize, push: u32) -> Result<Arc<Pipeline>> {
        let mut m = self.pipes.lock().expect("pipeline cache");
        if let Some(p) = m.get(&(name, buffers, push)) {
            return Ok(p.clone());
        }
        // Reductions assume 32 lanes per row / a subgroup of at least 16.
        let sg = name.starts_with("matvec_").then_some(32);
        let p = Arc::new(self.dev.pipeline(name, buffers, push, sg)?);
        m.insert((name, buffers, push), p.clone());
        Ok(p)
    }

    /// The first `n` f32 of `b` on the host.
    fn host(&self, b: &VkBuf, n: usize) -> Result<Vec<f32>> {
        let mut bytes = vec![0u8; 4 * n.min(b.len)];
        self.dev.read(&b.buf, 0, &mut bytes)?;
        let mut v: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        v.resize(n, 0.0);
        Ok(v)
    }

    /// Writes `v` to the start of `b`.
    fn put(&self, v: &[f32], b: &VkBuf) -> Result<()> {
        if v.len() > b.len {
            return Err(VkBackendError::Other(format!(
                "{} f32 into a buffer of {}",
                v.len(),
                b.len
            )));
        }
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.dev.write(&b.buf, 0, &bytes)?;
        Ok(())
    }

    /// Runs a host op over `inputs` (downloaded) and `outs` (downloaded, written back after).
    fn on_host<F>(
        &self,
        ins: &[(&VkBuf, usize)],
        outs: &mut [(&mut VkBuf, usize)],
        f: F,
    ) -> Result<()>
    where
        F: FnOnce(&[Vec<f32>], &mut [Vec<f32>]) -> std::result::Result<(), WeightError>,
    {
        let hin = ins
            .iter()
            .map(|(b, n)| self.host(b, *n))
            .collect::<Result<Vec<_>>>()?;
        let mut hout = outs
            .iter()
            .map(|(b, n)| self.host(b, *n))
            .collect::<Result<Vec<_>>>()?;
        f(&hin, &mut hout)?;
        for ((b, _), v) in outs.iter().zip(&hout) {
            self.put(v, b)?;
        }
        Ok(())
    }
}

impl Backend for VulkanBackend {
    type Error = VkBackendError;
    type Buffer = VkBuf;
    type Vector<'m> = VkVector;
    type Matrix<'m> = VkMatrix<'m>;
    type Embedding<'m> = Matrix<'m>;
    type HcMix<'m> = HcMixWeights<'m>;
    type DeltaNet<'m> = DeltaNetWeights<'m>;
    type Attention<'m> = QsaWeights<'m>;
    type Moe<'m> = MoeWeights<'m>;
    type Engram<'m> = EngramWeights<'m>;
    type DeltaNetState = DeltaNetState;
    type AttentionState = QsaCache;
    type EngramState = EngramState;

    fn name(&self) -> &str {
        "vulkan"
    }

    fn report(&self) -> DeviceReport {
        DeviceReport {
            gauges: vec![("device".into(), 0.0)],
            heatmap: None,
        }
    }

    fn alloc(&self, len: usize) -> Result<VkBuf> {
        let buf = self.dev.alloc_device(4 * len.max(1) as u64)?;
        let b = VkBuf { buf, len };
        self.put(&vec![0.0; len], &b)?;
        Ok(b)
    }

    fn upload(&self, src: &[f32], dst: &mut VkBuf) -> Result<()> {
        self.put(src, dst)
    }

    fn download(&self, src: &VkBuf, dst: &mut [f32]) -> Result<()> {
        dst.copy_from_slice(&self.host(src, dst.len())?);
        Ok(())
    }

    fn copy_rows(
        &self,
        src: &VkBuf,
        src_row: usize,
        dst: &mut VkBuf,
        dst_row: usize,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        if (src_row + rows) * width > src.len || (dst_row + rows) * width > dst.len {
            return Err(VkBackendError::Other("copy_rows out of range".into()));
        }
        self.dev.copy(
            &src.buf,
            4 * (src_row * width) as u64,
            &dst.buf,
            4 * (dst_row * width) as u64,
            4 * (rows * width) as u64,
        )?;
        Ok(())
    }

    fn prepare_vector<'m>(&self, t: &QTensor<'m>) -> Result<VkVector> {
        let host = self.cpu.prepare_vector(t)?;
        let gpu = self.dev.alloc_device(4 * host.len().max(1) as u64)?;
        let bytes: Vec<u8> = host.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.dev.write(&gpu, 0, &bytes)?;
        Ok(VkVector { host, gpu })
    }

    fn prepare_matrix<'m>(&self, t: &QTensor<'m>) -> Result<VkMatrix<'m>> {
        match shader_of(t.ty) {
            Some((shader, tabbed)) if t.n == 1 && t.cols % 32 == 0 => {
                let data = t.data();
                let buf = self.dev.alloc_device(data.len() as u64)?;
                self.dev.write(&buf, 0, data)?;
                Ok(VkMatrix::Gpu {
                    buf,
                    shader,
                    tabbed,
                    rows: t.rows,
                    cols: t.cols,
                })
            }
            _ => Ok(VkMatrix::Host(self.cpu.prepare_matrix(t)?)),
        }
    }

    fn prepare_embedding<'m>(&self, t: &QTensor<'m>) -> Result<Matrix<'m>> {
        Ok(self.cpu.prepare_embedding(t)?)
    }

    fn prepare_hc_mix<'m>(&self, d: &HcDims, v: &HcMixViews<'m>) -> Result<HcMixWeights<'m>> {
        Ok(self.cpu.prepare_hc_mix(d, v)?)
    }

    fn prepare_delta_net<'m>(
        &self,
        d: &DeltaNetDims,
        v: &DeltaNetViews<'m>,
    ) -> Result<DeltaNetWeights<'m>> {
        Ok(self.cpu.prepare_delta_net(d, v)?)
    }

    fn prepare_attention<'m>(&self, d: &QsaDims, v: &QsaViews<'m>) -> Result<QsaWeights<'m>> {
        Ok(self.cpu.prepare_attention(d, v)?)
    }

    fn prepare_moe<'m>(&self, d: &MoeDims, v: &MoeViews<'m>) -> Result<MoeWeights<'m>> {
        Ok(self.cpu.prepare_moe(d, v)?)
    }

    fn prepare_engram<'m>(
        &self,
        p: &EngramParams,
        v: &EngramViews<'m>,
    ) -> Result<EngramWeights<'m>> {
        Ok(self.cpu.prepare_engram(p, v)?)
    }

    fn new_delta_net_state(&self, d: &DeltaNetDims) -> Result<DeltaNetState> {
        Ok(self.cpu.new_delta_net_state(d)?)
    }

    fn new_attention_state(&self, d: &QsaDims) -> Result<QsaCache> {
        Ok(self.cpu.new_attention_state(d)?)
    }

    fn new_engram_state(&self, p: &EngramParams) -> Result<EngramState> {
        Ok(self.cpu.new_engram_state(p)?)
    }

    fn set_rope_positions(&self, st: &mut QsaCache, pos: Option<Vec<i32>>) -> Result<()> {
        Ok(self.cpu.set_rope_positions(st, pos)?)
    }

    fn embed(&self, w: &Matrix<'_>, tokens: &[u32], out: &mut VkBuf) -> Result<()> {
        let mut rows = vec![0.0; tokens.len() * w.cols];
        self.cpu.embed(w, tokens, &mut rows)?;
        self.put(&rows, out)
    }

    fn matmul(&self, w: &VkMatrix<'_>, x: &VkBuf, y: &mut VkBuf, n: usize) -> Result<()> {
        match w {
            VkMatrix::Gpu {
                buf,
                shader,
                tabbed,
                rows,
                cols,
            } => {
                if x.len < n * cols || y.len < n * rows {
                    return Err(VkBackendError::Other(format!(
                        "matmul {n} × {cols} → {rows}: buffers of {} and {}",
                        x.len, y.len
                    )));
                }
                let mut push = (*rows as u32).to_le_bytes().to_vec();
                push.extend_from_slice(&(*cols as u32).to_le_bytes());
                let groups = [*rows as u32, n as u32, 1];
                if *tabbed {
                    self.pipe(shader, 4, 8)?.dispatch(
                        &[buf, &x.buf, &y.buf, &self.tables],
                        &push,
                        groups,
                    )?;
                } else {
                    self.pipe(shader, 3, 8)?
                        .dispatch(&[buf, &x.buf, &y.buf], &push, groups)?;
                }
                Ok(())
            }
            VkMatrix::Host(m) => {
                let xh = self.host(x, n * m.cols)?;
                let mut yh = vec![0.0; n * m.rows];
                self.cpu.matmul(m, &xh, &mut yh, n)?;
                self.put(&yh, y)
            }
        }
    }

    fn rms_norm(
        &self,
        w: &VkVector,
        eps: f32,
        x: &VkBuf,
        y: &mut VkBuf,
        rows: usize,
    ) -> Result<()> {
        let k = w.host.len();
        if x.len < rows * k || y.len < rows * k {
            return Err(VkBackendError::Other("rms_norm buffers too small".into()));
        }
        let mut push = 1u32.to_le_bytes().to_vec();
        push.extend_from_slice(&(k as u32).to_le_bytes());
        push.extend_from_slice(&eps.to_le_bytes());
        self.pipe("rms_norm", 3, 12)?.dispatch(
            &[&x.buf, &w.gpu, &y.buf],
            &push,
            [rows as u32, 1, 1],
        )?;
        Ok(())
    }

    fn hc_init(&self, d: &HcDims, x: &VkBuf, res: &mut VkBuf, n: usize) -> Result<()> {
        self.on_host(&[(x, n * d.n_embd)], &mut [(res, n * d.width())], |i, o| {
            self.cpu.hc_init(d, &i[0], &mut o[0], n)
        })
    }

    fn hc_concat(&self, d: &HcDims, e: &VkBuf, h: &VkBuf, out: &mut VkBuf, n: usize) -> Result<()> {
        self.on_host(
            &[(e, n * d.n_embd), (h, n * d.width())],
            &mut [(out, n * d.count * 2 * d.n_embd)],
            |i, o| self.cpu.hc_concat(d, &i[0], &i[1], &mut o[0], n),
        )
    }

    fn hc_mix(
        &self,
        d: &HcDims,
        w: &HcMixWeights<'_>,
        res: &VkBuf,
        y: &mut VkBuf,
        inject: Option<&mut VkBuf>,
        n: usize,
    ) -> Result<()> {
        let hres = self.host(res, n * d.width())?;
        let mut hy = self.host(y, n * d.n_embd)?;
        let mut hinj = match &inject {
            Some(b) => Some(self.host(b, n * d.count)?),
            None => None,
        };
        self.cpu.hc_mix(d, w, &hres, &mut hy, hinj.as_mut(), n)?;
        self.put(&hy, y)?;
        if let (Some(b), Some(v)) = (inject, hinj) {
            self.put(&v, b)?;
        }
        Ok(())
    }

    fn hc_combine(
        &self,
        d: &HcDims,
        res: &mut VkBuf,
        out: &VkBuf,
        inject: &VkBuf,
        n: usize,
    ) -> Result<()> {
        self.on_host(
            &[(out, n * d.n_embd), (inject, n * d.count)],
            &mut [(res, n * d.width())],
            |i, o| self.cpu.hc_combine(d, &mut o[0], &i[0], &i[1], n),
        )
    }

    fn delta_net(
        &self,
        d: &DeltaNetDims,
        w: &DeltaNetWeights<'_>,
        x: &VkBuf,
        state: &mut DeltaNetState,
        y: &mut VkBuf,
        n: usize,
    ) -> Result<()> {
        let ne = w.qkvz.cols;
        self.on_host(&[(x, n * ne)], &mut [(y, n * ne)], |i, o| {
            self.cpu.delta_net(d, w, &i[0], state, &mut o[0], n)
        })
    }

    fn sparse_attention(
        &self,
        d: &QsaDims,
        w: &QsaWeights<'_>,
        x: &VkBuf,
        state: &mut QsaCache,
        y: &mut VkBuf,
        n: usize,
    ) -> Result<()> {
        let ne = w.q.cols;
        self.on_host(&[(x, n * ne)], &mut [(y, n * ne)], |i, o| {
            self.cpu.sparse_attention(d, w, &i[0], state, &mut o[0], n)
        })
    }

    fn moe_ffn(
        &self,
        d: &MoeDims,
        w: &MoeWeights<'_>,
        x: &VkBuf,
        y: &mut VkBuf,
        n: usize,
    ) -> Result<()> {
        let ne = w.router.cols;
        self.on_host(&[(x, n * ne)], &mut [(y, n * ne)], |i, o| {
            self.cpu.moe_ffn(d, w, &i[0], &mut o[0], n)
        })
    }

    fn engram(
        &self,
        p: &EngramParams,
        w: &EngramWeights<'_>,
        tokens: &[u32],
        state: &mut EngramState,
        res: &mut VkBuf,
    ) -> Result<()> {
        let n = tokens.len();
        let hres = self.host(res, n * p.width())?;
        let mut hres = hres;
        self.cpu.engram(p, w, tokens, state, &mut hres)?;
        self.put(&hres, res)
    }

    fn save_delta_net(&self, s: &DeltaNetState) -> Result<Vec<f32>> {
        Ok(self.cpu.save_delta_net(s)?)
    }

    fn load_delta_net(&self, s: &mut DeltaNetState, data: &[f32]) -> Result<()> {
        Ok(self.cpu.load_delta_net(s, data)?)
    }

    fn copy_delta_net(&self, dst: &mut DeltaNetState, src: &DeltaNetState) -> Result<()> {
        Ok(self.cpu.copy_delta_net(dst, src)?)
    }

    fn mark_attention(&self, d: &QsaDims, s: &QsaCache) -> Result<AttentionMark> {
        Ok(self.cpu.mark_attention(d, s)?)
    }

    fn rewind_attention(&self, d: &QsaDims, s: &mut QsaCache, m: &AttentionMark) -> Result<()> {
        Ok(self.cpu.rewind_attention(d, s, m)?)
    }

    fn export_attention(
        &self,
        d: &QsaDims,
        s: &QsaCache,
        from: usize,
        to: usize,
    ) -> Result<Vec<u8>> {
        Ok(self.cpu.export_attention(d, s, from, to)?)
    }

    fn import_attention(
        &self,
        d: &QsaDims,
        s: &mut QsaCache,
        from: usize,
        data: &[u8],
    ) -> Result<()> {
        Ok(self.cpu.import_attention(d, s, from, data)?)
    }

    fn save_engram(&self, s: &EngramState) -> Result<EngramMark> {
        Ok(self.cpu.save_engram(s)?)
    }

    fn load_engram(&self, s: &mut EngramState, m: &EngramMark) -> Result<()> {
        Ok(self.cpu.load_engram(s, m)?)
    }
}
