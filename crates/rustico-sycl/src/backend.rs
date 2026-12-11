//! `SyclBackend`: the `Backend` trait with the dense matrix products on the SYCL device and every
//! other block delegated to the CPU backend, as a first working step of M13. Activations stay in
//! host memory (`Vec<f32>`), so each device `matmul` uploads `x` and downloads `y`: correct and
//! testable, not fast. The blocks move to the device one by one after this, following
//! `rustico-vulkan` (where the whole model already runs on the GPU).

use rustico_backend::blocks::{
    DeltaNetDims, DeltaNetViews, EngramParams, EngramViews, HcDims, HcMixViews, MoeDims, MoeViews,
    QsaDims, QsaViews,
};
use rustico_backend::{AttentionMark, Backend, EngramMark, QTensor};
use rustico_cpu::CpuBackend;
use rustico_gguf::GgmlType as G;

use crate::{DeviceBuf, QuantType, SyclDevice, SyclError};

#[derive(Debug, thiserror::Error)]
pub enum SyclBackendError {
    #[error(transparent)]
    Sycl(#[from] SyclError),
    #[error(transparent)]
    Cpu(#[from] rustico_cpu::reference::WeightError),
}

type Result<T> = std::result::Result<T, SyclBackendError>;
type Cpu = CpuBackend;

/// A weight matrix: on the device when its type has a SYCL kernel, else on the host.
pub enum SyclMatrix<'m> {
    Device {
        buf: DeviceBuf,
        ty: QuantType,
        rows: usize,
        cols: usize,
    },
    Host(<Cpu as Backend>::Matrix<'m>),
}

pub struct SyclBackend {
    dev: SyclDevice,
    cpu: Cpu,
    tables: DeviceBuf,
    name: String,
}

fn quant_type(t: G) -> Option<QuantType> {
    Some(match t {
        G::F32 => QuantType::F32,
        G::F16 => QuantType::F16,
        G::BF16 => QuantType::Bf16,
        G::Q8_0 => QuantType::Q8_0,
        G::Q4_K => QuantType::Q4K,
        G::Q5_K => QuantType::Q5K,
        G::Q6_K => QuantType::Q6K,
        G::IQ4_XS => QuantType::Iq4Xs,
        G::IQ2_XXS => QuantType::Iq2Xxs,
        G::IQ2_XS => QuantType::Iq2Xs,
        G::IQ2_S => QuantType::Iq2S,
        G::IQ3_XXS => QuantType::Iq3Xxs,
        G::IQ3_S => QuantType::Iq3S,
        G::IQ1_S => QuantType::Iq1S,
        G::IQ1_M => QuantType::Iq1M,
        _ => return None,
    })
}

impl SyclBackend {
    pub fn new(device: usize) -> Result<Self> {
        let dev = SyclDevice::new(device)?;
        let t = rustico_quant::iq_buffer::iq_tables();
        let tables = dev.alloc(t.len())?;
        tables.write(&t)?;
        let name = format!(
            "sycl:{}{}",
            crate::devices().get(device).cloned().unwrap_or_default(),
            if crate::is_stub() { " (stub)" } else { "" }
        );
        Ok(Self {
            dev,
            cpu: Cpu::new(),
            tables,
            name,
        })
    }
}

impl Backend for SyclBackend {
    type Error = SyclBackendError;
    type Buffer = <Cpu as Backend>::Buffer;
    type Vector<'m> = <Cpu as Backend>::Vector<'m>;
    type Matrix<'m> = SyclMatrix<'m>;
    type Embedding<'m> = <Cpu as Backend>::Embedding<'m>;
    type HcMix<'m> = <Cpu as Backend>::HcMix<'m>;
    type DeltaNet<'m> = <Cpu as Backend>::DeltaNet<'m>;
    type Attention<'m> = <Cpu as Backend>::Attention<'m>;
    type Moe<'m> = <Cpu as Backend>::Moe<'m>;
    type Engram<'m> = <Cpu as Backend>::Engram<'m>;
    type DeltaNetState = <Cpu as Backend>::DeltaNetState;
    type AttentionState = <Cpu as Backend>::AttentionState;
    type EngramState = <Cpu as Backend>::EngramState;

    fn name(&self) -> &str {
        &self.name
    }

    fn alloc(&self, len: usize) -> Result<Self::Buffer> {
        Ok(self.cpu.alloc(len)?)
    }
    fn upload(&self, src: &[f32], dst: &mut Self::Buffer) -> Result<()> {
        Ok(self.cpu.upload(src, dst)?)
    }
    fn download(&self, src: &Self::Buffer, dst: &mut [f32]) -> Result<()> {
        Ok(self.cpu.download(src, dst)?)
    }
    fn copy_rows(
        &self,
        src: &Self::Buffer,
        src_row: usize,
        dst: &mut Self::Buffer,
        dst_row: usize,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        Ok(self
            .cpu
            .copy_rows(src, src_row, dst, dst_row, rows, width)?)
    }

    fn prepare_vector<'m>(&self, t: &QTensor<'m>) -> Result<Self::Vector<'m>> {
        Ok(self.cpu.prepare_vector(t)?)
    }
    fn prepare_matrix<'m>(&self, t: &QTensor<'m>) -> Result<SyclMatrix<'m>> {
        if let Some(ty) = quant_type(t.ty)
            && t.n == 1
            && t.cols % ty.block().1 == 0
        {
            let data = t.data();
            let buf = self.dev.alloc(data.len() + 8)?;
            buf.write(data)?;
            return Ok(SyclMatrix::Device {
                buf,
                ty,
                rows: t.rows,
                cols: t.cols,
            });
        }
        Ok(SyclMatrix::Host(self.cpu.prepare_matrix(t)?))
    }
    fn prepare_embedding<'m>(&self, t: &QTensor<'m>) -> Result<Self::Embedding<'m>> {
        Ok(self.cpu.prepare_embedding(t)?)
    }
    fn prepare_hc_mix<'m>(&self, d: &HcDims, v: &HcMixViews<'m>) -> Result<Self::HcMix<'m>> {
        Ok(self.cpu.prepare_hc_mix(d, v)?)
    }
    fn prepare_delta_net<'m>(
        &self,
        d: &DeltaNetDims,
        v: &DeltaNetViews<'m>,
    ) -> Result<Self::DeltaNet<'m>> {
        Ok(self.cpu.prepare_delta_net(d, v)?)
    }
    fn prepare_attention<'m>(&self, d: &QsaDims, v: &QsaViews<'m>) -> Result<Self::Attention<'m>> {
        Ok(self.cpu.prepare_attention(d, v)?)
    }
    fn prepare_moe<'m>(&self, d: &MoeDims, v: &MoeViews<'m>) -> Result<Self::Moe<'m>> {
        Ok(self.cpu.prepare_moe(d, v)?)
    }
    fn prepare_engram<'m>(
        &self,
        p: &EngramParams,
        v: &EngramViews<'m>,
    ) -> Result<Self::Engram<'m>> {
        Ok(self.cpu.prepare_engram(p, v)?)
    }

    fn new_delta_net_state(&self, d: &DeltaNetDims) -> Result<Self::DeltaNetState> {
        Ok(self.cpu.new_delta_net_state(d)?)
    }
    fn new_attention_state(&self, d: &QsaDims) -> Result<Self::AttentionState> {
        Ok(self.cpu.new_attention_state(d)?)
    }
    fn new_engram_state(&self, p: &EngramParams) -> Result<Self::EngramState> {
        Ok(self.cpu.new_engram_state(p)?)
    }
    fn set_rope_positions(
        &self,
        st: &mut Self::AttentionState,
        pos: Option<Vec<i32>>,
    ) -> Result<()> {
        Ok(self.cpu.set_rope_positions(st, pos)?)
    }

    fn embed(&self, w: &Self::Embedding<'_>, tokens: &[u32], out: &mut Self::Buffer) -> Result<()> {
        Ok(self.cpu.embed(w, tokens, out)?)
    }

    fn matmul(
        &self,
        w: &SyclMatrix<'_>,
        x: &Self::Buffer,
        y: &mut Self::Buffer,
        n: usize,
    ) -> Result<()> {
        match w {
            SyclMatrix::Host(m) => Ok(self.cpu.matmul(m, x, y, n)?),
            SyclMatrix::Device {
                buf,
                ty,
                rows,
                cols,
            } => {
                let xb: Vec<u8> = x[..n * cols].iter().flat_map(|v| v.to_le_bytes()).collect();
                let (dx, dy) = (
                    self.dev.alloc(xb.len().max(4))?,
                    self.dev.alloc((4 * n * rows).max(4))?,
                );
                dx.write(&xb)?;
                self.dev
                    .matvec(*ty, buf, &dx, &dy, *rows, *cols, n, Some(&self.tables))?;
                self.dev.wait()?;
                let mut out = vec![0u8; 4 * n * rows];
                dy.read(&mut out)?;
                for (d, c) in y.iter_mut().zip(out.chunks_exact(4)) {
                    *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
                Ok(())
            }
        }
    }

    fn rms_norm(
        &self,
        w: &Self::Vector<'_>,
        eps: f32,
        x: &Self::Buffer,
        y: &mut Self::Buffer,
        rows: usize,
    ) -> Result<()> {
        Ok(self.cpu.rms_norm(w, eps, x, y, rows)?)
    }
    fn hc_init(
        &self,
        d: &HcDims,
        x: &Self::Buffer,
        res: &mut Self::Buffer,
        n: usize,
    ) -> Result<()> {
        Ok(self.cpu.hc_init(d, x, res, n)?)
    }
    fn hc_concat(
        &self,
        d: &HcDims,
        e: &Self::Buffer,
        h: &Self::Buffer,
        out: &mut Self::Buffer,
        n: usize,
    ) -> Result<()> {
        Ok(self.cpu.hc_concat(d, e, h, out, n)?)
    }
    fn hc_mix(
        &self,
        d: &HcDims,
        w: &Self::HcMix<'_>,
        res: &Self::Buffer,
        y: &mut Self::Buffer,
        inject: Option<&mut Self::Buffer>,
        n: usize,
    ) -> Result<()> {
        Ok(self.cpu.hc_mix(d, w, res, y, inject, n)?)
    }
    fn hc_combine(
        &self,
        d: &HcDims,
        res: &mut Self::Buffer,
        out: &Self::Buffer,
        inject: &Self::Buffer,
        n: usize,
    ) -> Result<()> {
        Ok(self.cpu.hc_combine(d, res, out, inject, n)?)
    }
    fn delta_net(
        &self,
        d: &DeltaNetDims,
        w: &Self::DeltaNet<'_>,
        x: &Self::Buffer,
        state: &mut Self::DeltaNetState,
        y: &mut Self::Buffer,
        n: usize,
    ) -> Result<()> {
        Ok(self.cpu.delta_net(d, w, x, state, y, n)?)
    }
    fn sparse_attention(
        &self,
        d: &QsaDims,
        w: &Self::Attention<'_>,
        x: &Self::Buffer,
        state: &mut Self::AttentionState,
        y: &mut Self::Buffer,
        n: usize,
    ) -> Result<()> {
        Ok(self.cpu.sparse_attention(d, w, x, state, y, n)?)
    }
    fn moe_ffn(
        &self,
        d: &MoeDims,
        w: &Self::Moe<'_>,
        x: &Self::Buffer,
        y: &mut Self::Buffer,
        n: usize,
    ) -> Result<()> {
        Ok(self.cpu.moe_ffn(d, w, x, y, n)?)
    }
    fn engram_prefetch(
        &self,
        p: &EngramParams,
        w: &Self::Engram<'_>,
        tokens: &[u32],
        state: &Self::EngramState,
    ) -> Result<()> {
        Ok(self.cpu.engram_prefetch(p, w, tokens, state)?)
    }
    fn engram_hot_rows(&self, w: &Self::Engram<'_>, n: usize) -> Vec<(u32, u32)> {
        self.cpu.engram_hot_rows(w, n)
    }
    fn engram_warm(&self, w: &Self::Engram<'_>, prior: &[(u32, u32)]) -> usize {
        self.cpu.engram_warm(w, prior)
    }
    fn engram(
        &self,
        p: &EngramParams,
        w: &Self::Engram<'_>,
        tokens: &[u32],
        state: &mut Self::EngramState,
        res: &mut Self::Buffer,
    ) -> Result<()> {
        Ok(self.cpu.engram(p, w, tokens, state, res)?)
    }

    fn save_delta_net(&self, s: &Self::DeltaNetState) -> Result<Vec<f32>> {
        Ok(self.cpu.save_delta_net(s)?)
    }
    fn load_delta_net(&self, s: &mut Self::DeltaNetState, data: &[f32]) -> Result<()> {
        Ok(self.cpu.load_delta_net(s, data)?)
    }
    fn copy_delta_net(
        &self,
        dst: &mut Self::DeltaNetState,
        src: &Self::DeltaNetState,
    ) -> Result<()> {
        Ok(self.cpu.copy_delta_net(dst, src)?)
    }
    fn mark_attention(&self, d: &QsaDims, s: &Self::AttentionState) -> Result<AttentionMark> {
        Ok(self.cpu.mark_attention(d, s)?)
    }
    fn rewind_attention(
        &self,
        d: &QsaDims,
        s: &mut Self::AttentionState,
        m: &AttentionMark,
    ) -> Result<()> {
        Ok(self.cpu.rewind_attention(d, s, m)?)
    }
    fn export_attention(
        &self,
        d: &QsaDims,
        s: &Self::AttentionState,
        from: usize,
        to: usize,
    ) -> Result<Vec<u8>> {
        Ok(self.cpu.export_attention(d, s, from, to)?)
    }
    fn import_attention(
        &self,
        d: &QsaDims,
        s: &mut Self::AttentionState,
        from: usize,
        data: &[u8],
    ) -> Result<()> {
        Ok(self.cpu.import_attention(d, s, from, data)?)
    }
    fn save_engram(&self, s: &Self::EngramState) -> Result<EngramMark> {
        Ok(self.cpu.save_engram(s)?)
    }
    fn load_engram(&self, s: &mut Self::EngramState, m: &EngramMark) -> Result<()> {
        Ok(self.cpu.load_engram(s, m)?)
    }
}
