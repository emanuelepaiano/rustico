//! Dedicated 100% GPU-resident SYCL backend for `inkling2` and `inkling2_loop`
//! (Thinking Machines Lab Inkling 2 Mini).
//!
//! Keeps every activation, KV cache slot, 4× conv history, block residual ring, and MoE expert
//! bank in device VRAM so all 48 looped layers execute back-to-back on the GPU with **zero**
//! host↔device round-trips between layers.

use std::ffi::c_int;
use std::sync::Arc;

use rustico_backend::QTensor;
use rustico_gguf::{GgmlType, GgufModel};
use rustico_model::inkling2::Inkling2Config;

use crate::{DeviceBuf, QuantType, RawCtx, Result, SyclDevice, SyclError};

const MAX_BLOCKS: usize = 32;

unsafe extern "C" {
    fn rsycl_ink_depth_mix(
        c: *mut RawCtx,
        blocks_ring: *const f32,
        n_blocks: c_int,
        cur: *const f32,
        query: *const f32,
        out: *mut f32,
        n_queries: c_int,
        t: c_int,
        e: c_int,
        block_stride: c_int,
    ) -> c_int;
    fn rsycl_ink_concat_norm(
        c: *mut RawCtx,
        cur: *const f32,
        msg: *const f32,
        out: *mut f32,
        t: c_int,
        e: c_int,
    ) -> c_int;
    fn rsycl_ink_control_apply(
        c: *mut RawCtx,
        cur: *const f32,
        msg: *const f32,
        gain: *const f32,
        forget: *const f32,
        out: *mut f32,
        n: c_int,
    ) -> c_int;
    fn rsycl_ink_shortconv(
        c: *mut RawCtx,
        cur: *const f32,
        weight: *const f32,
        dyn_taps: *const f32,
        state: *mut f32,
        out: *mut f32,
        n_ch: c_int,
        n_heads: c_int,
        n_conv: c_int,
        t: c_int,
    ) -> c_int;
    fn rsycl_ink_clip_tau(
        c: *mut RawCtx,
        x: *mut f32,
        scale: *const f32,
        threshold: f32,
        pos0: c_int,
        log_floor: c_int,
        log_alpha: f32,
        apply_tau: c_int,
        head_dim: c_int,
        n_head: c_int,
        t: c_int,
    ) -> c_int;
    fn rsycl_ink_kv_store(
        c: *mut RawCtx,
        k: *const f32,
        v: *const f32,
        k_cache: *mut f32,
        v_cache: *mut f32,
        pos0: c_int,
        kv_dim: c_int,
        t: c_int,
    ) -> c_int;
    fn rsycl_ink_rel_attn(
        c: *mut RawCtx,
        q: *const f32,
        k_cache: *const f32,
        v_cache: *const f32,
        rel: *const f32,
        rel_bias: *const f32,
        sinks: *const f32,
        gate: *const f32,
        out: *mut f32,
        pos0: c_int,
        nh: c_int,
        nkv: c_int,
        hd: c_int,
        n_rel: c_int,
        extent: c_int,
        swa_win: c_int,
        t: c_int,
    ) -> c_int;
    fn rsycl_ink_sigmoid_topk(
        c: *mut RawCtx,
        logits: *const f32,
        bias: *const f32,
        ids: *mut u32,
        wts: *mut f32,
        n_exp: c_int,
        n_used: c_int,
        scale: f32,
        t: c_int,
    ) -> c_int;
    fn rsycl_ink_add(c: *mut RawCtx, x: *const f32, y: *mut f32, n: c_int) -> c_int;
    fn rsycl_ink_softcap(c: *mut RawCtx, x: *mut f32, cap: f32, n: c_int) -> c_int;
    fn rsycl_ink_steer(
        c: *mut RawCtx,
        x: *mut f32,
        dir: *const f32,
        scale: f32,
        mode: c_int,
        t: c_int,
        e: c_int,
    ) -> c_int;
    fn rsycl_rms_norm(
        c: *mut RawCtx,
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        rows: c_int,
        ncols: c_int,
        w_rows: c_int,
        eps: f32,
    ) -> c_int;
    fn rsycl_matvec(
        c: *mut RawCtx,
        ty: c_int,
        w: *const std::ffi::c_void,
        x: *const f32,
        y: *mut f32,
        rows: c_int,
        cols: c_int,
        tokens: c_int,
        tables: *const u32,
    ) -> c_int;
    fn rsycl_gemm(
        c: *mut RawCtx,
        ty: c_int,
        w: *const std::ffi::c_void,
        x: *const f32,
        y: *mut f32,
        rows: c_int,
        cols: c_int,
        tokens: c_int,
        tables: *const u32,
    ) -> c_int;
    fn rsycl_copy(
        c: *mut RawCtx,
        dst: *mut std::ffi::c_void,
        src: *const std::ffi::c_void,
        bytes: usize,
    ) -> c_int;
}

fn chk(op: &'static str, rc: c_int) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(SyclError::Call(op, rc))
    }
}

fn quant_type(t: GgmlType) -> Option<QuantType> {
    Some(match t {
        GgmlType::F32 => QuantType::F32,
        GgmlType::F16 => QuantType::F16,
        GgmlType::BF16 => QuantType::Bf16,
        GgmlType::Q8_0 => QuantType::Q8_0,
        GgmlType::Q4_0 => QuantType::Q4_0,
        GgmlType::Q4_K => QuantType::Q4K,
        GgmlType::Q5_K => QuantType::Q5K,
        GgmlType::Q6_K => QuantType::Q6K,
        GgmlType::IQ4_XS => QuantType::Iq4Xs,
        GgmlType::IQ2_XXS => QuantType::Iq2Xxs,
        GgmlType::IQ2_XS => QuantType::Iq2Xs,
        GgmlType::IQ2_S => QuantType::Iq2S,
        GgmlType::IQ3_XXS => QuantType::Iq3Xxs,
        GgmlType::IQ3_S => QuantType::Iq3S,
        GgmlType::IQ1_S => QuantType::Iq1S,
        GgmlType::IQ1_M => QuantType::Iq1M,
        _ => return None,
    })
}

fn decode_f32_tensor(m: &GgufModel, name: &str) -> Result<Vec<f32>> {
    let qt = QTensor::from_model(m, name).map_err(|e| SyclError::Shape(e.to_string()))?;
    let bytes = qt.data();
    let n = qt.len();
    match qt.ty {
        GgmlType::F32 => Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        GgmlType::BF16 => Ok(bytes
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect()),
        GgmlType::F16 => Ok(bytes
            .chunks_exact(2)
            .map(|c| rustico_quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        GgmlType::Q8_0 => {
            let mut out = Vec::with_capacity(n);
            for blk in bytes.chunks_exact(34) {
                let d = rustico_quant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for &q in &blk[2..34] {
                    out.push(d * (q as i8) as f32);
                }
            }
            Ok(out)
        }
        other => Err(SyclError::Shape(format!(
            "unsupported f32-decoded tensor type {} for {name}",
            other.name()
        ))),
    }
}

fn upload_f32(dev: &SyclDevice, data: &[f32]) -> Result<DeviceBuf> {
    let buf = dev.alloc(data.len() * 4)?;
    // SAFETY: f32 slice is contiguous little-endian POD bytes.
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) };
    buf.write(bytes)?;
    Ok(buf)
}

fn load_dev_f32(dev: &SyclDevice, m: &GgufModel, name: &str) -> Result<DeviceBuf> {
    upload_f32(dev, &decode_f32_tensor(m, name)?)
}

fn load_dev_f32_opt(dev: &SyclDevice, m: &GgufModel, name: &str) -> Result<Option<DeviceBuf>> {
    if m.tensor(name).is_none() {
        return Ok(None);
    }
    load_dev_f32(dev, m, name).map(Some)
}

struct DevMat {
    buf: DeviceBuf,
    ty: QuantType,
    rows: usize,
    cols: usize,
}

fn load_dev_mat(dev: &SyclDevice, m: &GgufModel, name: &str) -> Result<DevMat> {
    let qt = QTensor::from_model(m, name).map_err(|e| SyclError::Shape(e.to_string()))?;
    let ty = quant_type(qt.ty).ok_or_else(|| {
        SyclError::Shape(format!(
            "unsupported matrix type {} for {name}",
            qt.ty.name()
        ))
    })?;
    let buf = dev.alloc(qt.data().len() + 8)?;
    buf.write(qt.data())?;
    Ok(DevMat {
        buf,
        ty,
        rows: qt.rows,
        cols: qt.cols,
    })
}

struct DevExps {
    buf: DeviceBuf,
    ty: QuantType,
}

fn load_dev_exps(dev: &SyclDevice, m: &GgufModel, name: &str) -> Result<DevExps> {
    let qt = QTensor::from_model(m, name).map_err(|e| SyclError::Shape(e.to_string()))?;
    let ty = quant_type(qt.ty).ok_or_else(|| {
        SyclError::Shape(format!(
            "unsupported expert type {} for {name}",
            qt.ty.name()
        ))
    })?;
    let buf = dev.alloc(qt.data().len() + 8)?;
    buf.write(qt.data())?;
    Ok(DevExps { buf, ty })
}

struct LoopLayer {
    msg_query: DeviceBuf,
    ctrl_down: [DevMat; 4],
    ctrl_gain: [DevMat; 4],
    ctrl_forget: [DevMat; 4],
}

struct PhysLayer {
    is_swa: bool,
    n_head: usize,
    n_head_kv: usize,
    n_expert_used: usize,
    n_ff_exp: usize,
    rel_extent: usize,
    attn_norm: Option<DeviceBuf>,
    attn_q_inp_norm: Option<DeviceBuf>,
    attn_k_inp_norm: Option<DeviceBuf>,
    attn_v_inp_norm: Option<DeviceBuf>,
    wq: DevMat,
    wk: DevMat,
    wv: DevMat,
    wo: DevMat,
    wgate: DevMat,
    q_clip: DeviceBuf,
    sink_proj: DevMat,
    attn_rel: DevMat,
    attn_rel_bias: DeviceBuf,
    rel_clip: DeviceBuf,
    k_conv: DeviceBuf,
    v_conv: DeviceBuf,
    k_conv_proj: Option<DevMat>,
    v_conv_proj: Option<DevMat>,
    attn_post_conv: DeviceBuf,
    ffn_post_conv: DeviceBuf,
    attn_res_query: Option<DeviceBuf>,
    ffn_res_query: DeviceBuf,
    ffn_norm: DeviceBuf,
    ffn_gate_inp: DevMat,
    ffn_exp_probs_b: Option<DeviceBuf>,
    gate_up_exps: DevExps,
    down_exps: DevExps,
}

struct SlotState {
    k: DeviceBuf,
    v: DeviceBuf,
    conv_k: DeviceBuf,
    conv_v: DeviceBuf,
    conv_attn: DeviceBuf,
    conv_ffn: DeviceBuf,
}

/// Per-sequence VRAM state for [`SyclInkling2`].
struct SpecBackup {
    pos: usize,
    convs: Vec<(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf)>,
}

pub struct SyclInkling2State {
    pub pos: usize,
    pub max_ctx: usize,
    slots: Vec<SlotState>,
    spec_backup: Option<SpecBackup>,
}

type SlotConvs = (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>);

/// Host checkpoint for [`SyclInkling2State`] (KV is append-only; only tiny conv histories are saved).
pub struct SyclInkling2Checkpoint {
    pos: usize,
    convs: Vec<SlotConvs>,
}

impl SyclInkling2State {
    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn reset(&mut self, dev: &SyclDevice) -> Result<()> {
        self.pos = 0;
        for s in &self.slots {
            dev.zero(&s.conv_k)?;
            dev.zero(&s.conv_v)?;
            dev.zero(&s.conv_attn)?;
            dev.zero(&s.conv_ffn)?;
        }
        Ok(())
    }
}

struct Scratch {
    cap_t: usize,
    cur: DeviceBuf,
    cur2: DeviceBuf,
    blocks_ring: DeviceBuf,
    bank_ring: DeviceBuf,
    prelude: DeviceBuf,
    bank_out: DeviceBuf,
    mixed: DeviceBuf,       // [4, t, e]
    msgs: DeviceBuf,        // [4, t, e]
    inputs: DeviceBuf,      // [3, t, e]
    cat: DeviceBuf,         // [t, 2*e]
    ctrl_gate: DeviceBuf,   // [t, gate_rank]
    ctrl_gain: DeviceBuf,   // [t, e]
    ctrl_forget: DeviceBuf, // [t, e]
    q: DeviceBuf,           // [t, max_q_dim]
    k: DeviceBuf,           // [t, max_kv_dim]
    k2: DeviceBuf,          // [t, max_kv_dim]
    v: DeviceBuf,           // [t, max_kv_dim]
    v2: DeviceBuf,          // [t, max_kv_dim]
    rel: DeviceBuf,         // [t, max_nh * n_rel]
    sinks: DeviceBuf,       // [t, max_nh]
    gate: DeviceBuf,        // [t, max_q_dim]
    k_dyn: DeviceBuf,       // [t, n_conv * max_nkv]
    v_dyn: DeviceBuf,       // [t, n_conv * max_nkv]
    attn: DeviceBuf,        // [t, max_q_dim]
    o1: DeviceBuf,          // [t, e]
    o2: DeviceBuf,          // [t, e]
    ffn_inp: DeviceBuf,     // [t, e]
    ffn_cur: DeviceBuf,     // [t, e]
    r_logits: DeviceBuf,    // [t, n_expert]
    ids: DeviceBuf,         // [t * max_k_used] u32
    wts: DeviceBuf,         // [t * max_k_used] f32
    gu: DeviceBuf,          // [t * max_k_used * 2 * max_ff]
    act: DeviceBuf,         // [t * max_k_used * max_ff]
    dn: DeviceBuf,          // [t * max_k_used * e]
    dummy: DeviceBuf,       // 1 float
    logits: DeviceBuf,      // [n_vocab_padded]
}

impl Scratch {
    fn new(dev: &SyclDevice, cfg: &Inkling2Config, max_t: usize) -> Result<Self> {
        let e = cfg.n_embd;
        let max_nh = cfg.n_head.iter().copied().max().unwrap_or(1);
        let max_nkv = cfg.n_head_kv.iter().copied().max().unwrap_or(1);
        let max_q = max_nh * cfg.head_dim;
        let max_kv = max_nkv * cfg.head_dim;
        let max_k = cfg.n_expert_used.iter().copied().max().unwrap_or(1);
        let max_ff = cfg.n_ff_exp.iter().copied().max().unwrap_or(1);
        let rank = cfg.gate_rank.max(1);
        let alloc_f = |n: usize| dev.alloc(n.max(1) * 4);
        Ok(Self {
            cap_t: max_t,
            cur: alloc_f(max_t * e)?,
            cur2: alloc_f(max_t * e)?,
            blocks_ring: alloc_f(MAX_BLOCKS * max_t * e)?,
            bank_ring: alloc_f(MAX_BLOCKS * max_t * e)?,
            prelude: alloc_f(max_t * e)?,
            bank_out: alloc_f(max_t * e)?,
            mixed: alloc_f(4 * max_t * e)?,
            msgs: alloc_f(4 * max_t * e)?,
            inputs: alloc_f(3 * max_t * e)?,
            cat: alloc_f(max_t * 2 * e)?,
            ctrl_gate: alloc_f(max_t * rank)?,
            ctrl_gain: alloc_f(max_t * e)?,
            ctrl_forget: alloc_f(max_t * e)?,
            q: alloc_f(max_t * max_q)?,
            k: alloc_f(max_t * max_kv)?,
            k2: alloc_f(max_t * max_kv)?,
            v: alloc_f(max_t * max_kv)?,
            v2: alloc_f(max_t * max_kv)?,
            rel: alloc_f(max_t * max_nh * cfg.n_relative)?,
            sinks: alloc_f(max_t * max_nh)?,
            gate: alloc_f(max_t * max_q)?,
            k_dyn: alloc_f(max_t * cfg.shortconv_l_cache * max_nkv)?,
            v_dyn: alloc_f(max_t * cfg.shortconv_l_cache * max_nkv)?,
            attn: alloc_f(max_t * max_q)?,
            o1: alloc_f(max_t * e)?,
            o2: alloc_f(max_t * e)?,
            ffn_inp: alloc_f(max_t * e)?,
            ffn_cur: alloc_f(max_t * e)?,
            r_logits: alloc_f(max_t * cfg.n_expert)?,
            ids: alloc_f(max_t * max_k)?,
            wts: alloc_f(max_t * max_k)?,
            gu: alloc_f(max_t * max_k * 2 * max_ff)?,
            act: alloc_f(max_t * max_k * max_ff)?,
            dn: alloc_f(max_t * max_k * e)?,
            dummy: alloc_f(1)?,
            logits: alloc_f(cfg.n_vocab_padded)?,
        })
    }
}

pub struct SyclInkling2<'m> {
    dev: Arc<SyclDevice>,
    dev_name: String,
    tables: DeviceBuf,
    cfg: Inkling2Config,
    ctx: usize,
    /// Token embedding stays on host (read once per token: 9 KB upload).
    embd_qt: QTensor<'m>,
    tok_norm: DeviceBuf,
    layers: Vec<PhysLayer>,
    loop_layers: Vec<LoopLayer>,
    output_res_query: DeviceBuf,
    output_norm: DeviceBuf,
    output: DevMat,
    scratch: Scratch,
    host_emb: Vec<f32>,
    steer_dirs: Vec<Option<DeviceBuf>>,
    steer_scale: f32,
    steer_mode: c_int,
    capture_last: std::cell::RefCell<Option<Vec<Vec<f32>>>>,
}

impl<'m> SyclInkling2<'m> {
    pub fn load(
        device_idx: usize,
        cfg: Inkling2Config,
        m: &'m GgufModel,
        ctx: usize,
    ) -> Result<Self> {
        let dev = Arc::new(SyclDevice::new(device_idx)?);
        let dev_name = crate::devices()
            .get(device_idx)
            .map(|d| format!("sycl:{d}"))
            .unwrap_or_else(|| format!("sycl:{device_idx}"));
        let iq = rustico_quant::iq_buffer::iq_tables();
        let tables = dev.alloc(iq.len())?;
        tables.write(&iq)?;

        let embd_qt = QTensor::from_model(m, "token_embd.weight")
            .map_err(|e| SyclError::Shape(e.to_string()))?;
        let tok_norm = load_dev_f32(&dev, m, "token_embd_norm.weight")?;
        let output_res_query = load_dev_f32(&dev, m, "output_res_query.weight")?;
        let output_norm = load_dev_f32(&dev, m, "output_norm.weight")?;
        let output = load_dev_mat(&dev, m, "output.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_phys);
        for i in 0..cfg.n_phys {
            let is_swa = cfg.is_swa[i];
            let rel_extent = if is_swa {
                cfg.n_swa
            } else {
                cfg.n_relative_extent
            };
            layers.push(PhysLayer {
                is_swa,
                n_head: cfg.n_head[i],
                n_head_kv: cfg.n_head_kv[i],
                n_expert_used: cfg.n_expert_used[i],
                n_ff_exp: cfg.n_ff_exp[i],
                rel_extent,
                attn_norm: if is_swa {
                    Some(load_dev_f32(&dev, m, &format!("blk.{i}.attn_norm.weight"))?)
                } else {
                    None
                },
                attn_q_inp_norm: if !is_swa {
                    Some(load_dev_f32(
                        &dev,
                        m,
                        &format!("blk.{i}.attn_q_inp_norm.weight"),
                    )?)
                } else {
                    None
                },
                attn_k_inp_norm: if !is_swa {
                    Some(load_dev_f32(
                        &dev,
                        m,
                        &format!("blk.{i}.attn_k_inp_norm.weight"),
                    )?)
                } else {
                    None
                },
                attn_v_inp_norm: if !is_swa {
                    Some(load_dev_f32(
                        &dev,
                        m,
                        &format!("blk.{i}.attn_v_inp_norm.weight"),
                    )?)
                } else {
                    None
                },
                wq: load_dev_mat(&dev, m, &format!("blk.{i}.attn_q.weight"))?,
                wk: load_dev_mat(&dev, m, &format!("blk.{i}.attn_k.weight"))?,
                wv: load_dev_mat(&dev, m, &format!("blk.{i}.attn_v.weight"))?,
                wo: load_dev_mat(&dev, m, &format!("blk.{i}.attn_output.weight"))?,
                wgate: load_dev_mat(&dev, m, &format!("blk.{i}.attn_gate.weight"))?,
                q_clip: load_dev_f32(&dev, m, &format!("blk.{i}.attn_q_clip.weight"))?,
                sink_proj: load_dev_mat(&dev, m, &format!("blk.{i}.attn_sink_proj.weight"))?,
                attn_rel: load_dev_mat(&dev, m, &format!("blk.{i}.attn_rel.weight"))?,
                attn_rel_bias: load_dev_f32(&dev, m, &format!("blk.{i}.attn_rel_bias.weight"))?,
                rel_clip: load_dev_f32(&dev, m, &format!("blk.{i}.attn_rel_clip.weight"))?,
                k_conv: load_dev_f32(&dev, m, &format!("blk.{i}.attn_k_conv.weight"))?,
                v_conv: load_dev_f32(&dev, m, &format!("blk.{i}.attn_v_conv.weight"))?,
                k_conv_proj: if !is_swa {
                    Some(load_dev_mat(
                        &dev,
                        m,
                        &format!("blk.{i}.attn_k_conv_proj.weight"),
                    )?)
                } else {
                    None
                },
                v_conv_proj: if !is_swa {
                    Some(load_dev_mat(
                        &dev,
                        m,
                        &format!("blk.{i}.attn_v_conv_proj.weight"),
                    )?)
                } else {
                    None
                },
                attn_post_conv: load_dev_f32(&dev, m, &format!("blk.{i}.attn_post_conv.weight"))?,
                ffn_post_conv: load_dev_f32(&dev, m, &format!("blk.{i}.ffn_post_conv.weight"))?,
                attn_res_query: if i > 0 {
                    Some(load_dev_f32(
                        &dev,
                        m,
                        &format!("blk.{i}.attn_res_query.weight"),
                    )?)
                } else {
                    None
                },
                ffn_res_query: load_dev_f32(&dev, m, &format!("blk.{i}.ffn_res_query.weight"))?,
                ffn_norm: load_dev_f32(&dev, m, &format!("blk.{i}.ffn_norm.weight"))?,
                ffn_gate_inp: load_dev_mat(&dev, m, &format!("blk.{i}.ffn_gate_inp.weight"))?,
                ffn_exp_probs_b: load_dev_f32_opt(&dev, m, &format!("blk.{i}.exp_probs_b.bias"))?
                    .or(load_dev_f32_opt(
                        &dev,
                        m,
                        &format!("blk.{i}.ffn_exp_probs_b.bias"),
                    )?),
                gate_up_exps: load_dev_exps(&dev, m, &format!("blk.{i}.ffn_gate_up_exps.weight"))?,
                down_exps: load_dev_exps(&dev, m, &format!("blk.{i}.ffn_down_exps.weight"))?,
            });
        }

        let mut loop_layers = Vec::new();
        if cfg.is_loop {
            let legacy_res = if cfg.legacy_loop {
                Some(decode_f32_tensor(m, "loop_res_query.weight")?)
            } else {
                None
            };
            let legacy_kv = if cfg.legacy_loop {
                Some(decode_f32_tensor(m, "loop_kv_res_query.weight")?)
            } else {
                None
            };
            let names = if cfg.legacy_loop {
                ["attn", "k", "v", "mlp"]
            } else {
                ["q_ctrl", "k_ctrl", "v_ctrl", "ffn_ctrl"]
            };
            let e = cfg.n_embd;
            for (idx, il) in (cfg.core_start..cfg.core_end).enumerate() {
                let msg_query = if cfg.legacy_loop {
                    let lr = legacy_res.as_ref().unwrap();
                    let lk = legacy_kv.as_ref().unwrap();
                    let mut q = Vec::with_capacity(4 * e);
                    q.extend_from_slice(&lr[(2 * idx) * e..(2 * idx + 1) * e]);
                    q.extend_from_slice(&lk[(2 * idx) * e..(2 * idx + 2) * e]);
                    q.extend_from_slice(&lr[(2 * idx + 1) * e..(2 * idx + 2) * e]);
                    upload_f32(&dev, &q)?
                } else {
                    load_dev_f32(&dev, m, &format!("blk.{il}.loop_msg_query.weight"))?
                };
                let ctrl_down = [
                    load_dev_mat(&dev, m, &format!("blk.{il}.loop_{}_down.weight", names[0]))?,
                    load_dev_mat(&dev, m, &format!("blk.{il}.loop_{}_down.weight", names[1]))?,
                    load_dev_mat(&dev, m, &format!("blk.{il}.loop_{}_down.weight", names[2]))?,
                    load_dev_mat(&dev, m, &format!("blk.{il}.loop_{}_down.weight", names[3]))?,
                ];
                let ctrl_gain = [
                    load_dev_mat(&dev, m, &format!("blk.{il}.loop_{}_gain.weight", names[0]))?,
                    load_dev_mat(&dev, m, &format!("blk.{il}.loop_{}_gain.weight", names[1]))?,
                    load_dev_mat(&dev, m, &format!("blk.{il}.loop_{}_gain.weight", names[2]))?,
                    load_dev_mat(&dev, m, &format!("blk.{il}.loop_{}_gain.weight", names[3]))?,
                ];
                let ctrl_forget = [
                    load_dev_mat(
                        &dev,
                        m,
                        &format!("blk.{il}.loop_{}_forget.weight", names[0]),
                    )?,
                    load_dev_mat(
                        &dev,
                        m,
                        &format!("blk.{il}.loop_{}_forget.weight", names[1]),
                    )?,
                    load_dev_mat(
                        &dev,
                        m,
                        &format!("blk.{il}.loop_{}_forget.weight", names[2]),
                    )?,
                    load_dev_mat(
                        &dev,
                        m,
                        &format!("blk.{il}.loop_{}_forget.weight", names[3]),
                    )?,
                ];
                loop_layers.push(LoopLayer {
                    msg_query,
                    ctrl_down,
                    ctrl_gain,
                    ctrl_forget,
                });
            }
        }

        let scratch = Scratch::new(&dev, &cfg, 16)?;
        Ok(Self {
            dev,
            dev_name,
            tables,
            cfg,
            ctx,
            embd_qt,
            tok_norm,
            layers,
            loop_layers,
            output_res_query,
            output_norm,
            output,
            scratch,
            host_emb: Vec::new(),
            steer_dirs: Vec::new(),
            steer_scale: 0.0,
            steer_mode: 0,
            capture_last: std::cell::RefCell::new(None),
        })
    }

    /// Uploads a [`rustico_model::ControlVector`] to device VRAM for zero-overhead GPU steering.
    pub fn set_control_vector(&mut self, cv: &rustico_model::ControlVector) -> Result<()> {
        let mut dirs = Vec::with_capacity(cv.layers.len());
        for layer in &cv.layers {
            if let Some(v) = layer {
                let buf = self.dev.alloc(v.len() * 4)?;
                // SAFETY: `v` is contiguous f32 POD.
                let bytes =
                    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
                buf.write(bytes)?;
                dirs.push(Some(buf));
            } else {
                dirs.push(None);
            }
        }
        self.steer_dirs = dirs;
        self.steer_scale = cv.scale;
        self.steer_mode = match cv.mode {
            rustico_model::SteeringMode::Add => 0,
            rustico_model::SteeringMode::Project => 1,
        };
        Ok(())
    }

    pub fn begin_capture(&mut self) {
        *self.capture_last.borrow_mut() = Some(Vec::with_capacity(self.cfg.n_slots));
    }

    pub fn take_capture(&mut self) -> Vec<Vec<f32>> {
        self.capture_last.borrow_mut().take().unwrap_or_default()
    }

    pub fn cfg(&self) -> &Inkling2Config {
        &self.cfg
    }

    pub fn ctx(&self) -> usize {
        self.ctx
    }

    pub fn device_name(&self) -> String {
        self.dev_name.clone()
    }

    pub fn new_state(&self) -> Result<SyclInkling2State> {
        let d_conv = self.cfg.shortconv_l_cache - 1;
        let e = self.cfg.n_embd;
        let mut slots = Vec::with_capacity(self.cfg.n_slots);
        for slot in 0..self.cfg.n_slots {
            let p = self.cfg.layer_phys(slot);
            let kv_row = self.cfg.n_head_kv[p] * self.cfg.head_dim;
            let k = self.dev.alloc(self.ctx * kv_row * 4)?;
            let v = self.dev.alloc(self.ctx * kv_row * 4)?;
            let conv_k = self.dev.alloc(kv_row * d_conv * 4)?;
            let conv_v = self.dev.alloc(kv_row * d_conv * 4)?;
            let conv_attn = self.dev.alloc(e * d_conv * 4)?;
            let conv_ffn = self.dev.alloc(e * d_conv * 4)?;
            self.dev.zero(&conv_k)?;
            self.dev.zero(&conv_v)?;
            self.dev.zero(&conv_attn)?;
            self.dev.zero(&conv_ffn)?;
            slots.push(SlotState {
                k,
                v,
                conv_k,
                conv_v,
                conv_attn,
                conv_ffn,
            });
        }
        Ok(SyclInkling2State {
            pos: 0,
            max_ctx: self.ctx,
            slots,
            spec_backup: None,
        })
    }

    pub fn reset_state(&self, st: &mut SyclInkling2State) -> Result<()> {
        st.reset(&self.dev)
    }

    pub fn checkpoint(&self, st: &SyclInkling2State) -> Result<SyclInkling2Checkpoint> {
        let mut convs = Vec::with_capacity(st.slots.len());
        for s in &st.slots {
            let mut ck = vec![0u8; s.conv_k.bytes];
            let mut cv = vec![0u8; s.conv_v.bytes];
            let mut ca = vec![0u8; s.conv_attn.bytes];
            let mut cf = vec![0u8; s.conv_ffn.bytes];
            s.conv_k.read(&mut ck)?;
            s.conv_v.read(&mut cv)?;
            s.conv_attn.read(&mut ca)?;
            s.conv_ffn.read(&mut cf)?;
            convs.push((ck, cv, ca, cf));
        }
        Ok(SyclInkling2Checkpoint { pos: st.pos, convs })
    }

    pub fn rewind(&self, st: &mut SyclInkling2State, cp: &SyclInkling2Checkpoint) -> Result<()> {
        st.pos = cp.pos;
        for (s, (ck, cv, ca, cf)) in st.slots.iter().zip(&cp.convs) {
            s.conv_k.write_async(ck)?;
            s.conv_v.write_async(cv)?;
            s.conv_attn.write_async(ca)?;
            s.conv_ffn.write_async(cf)?;
        }
        Ok(())
    }

    /// Cheap GPU-resident snapshot for speculative rollback (zero host↔GPU transfer).
    pub fn spec_begin(&self, st: &mut SyclInkling2State) -> Result<()> {
        if st.spec_backup.is_none() {
            let mut convs = Vec::with_capacity(st.slots.len());
            for s in &st.slots {
                convs.push((
                    self.dev.alloc(s.conv_k.len())?,
                    self.dev.alloc(s.conv_v.len())?,
                    self.dev.alloc(s.conv_attn.len())?,
                    self.dev.alloc(s.conv_ffn.len())?,
                ));
            }
            st.spec_backup = Some(SpecBackup { pos: st.pos, convs });
        }
        let b = st.spec_backup.as_mut().expect("just initialized");
        b.pos = st.pos;
        for (s, (bk, bv, ba, bf)) in st.slots.iter().zip(&b.convs) {
            // SAFETY: backup buffers were allocated with exact same byte lengths as slot conv buffers.
            unsafe {
                chk(
                    "spec_save_k",
                    rsycl_copy(self.dev.c(), bk.ptr, s.conv_k.ptr, s.conv_k.len()),
                )?;
                chk(
                    "spec_save_v",
                    rsycl_copy(self.dev.c(), bv.ptr, s.conv_v.ptr, s.conv_v.len()),
                )?;
                chk(
                    "spec_save_a",
                    rsycl_copy(self.dev.c(), ba.ptr, s.conv_attn.ptr, s.conv_attn.len()),
                )?;
                chk(
                    "spec_save_f",
                    rsycl_copy(self.dev.c(), bf.ptr, s.conv_ffn.ptr, s.conv_ffn.len()),
                )?;
            }
        }
        Ok(())
    }

    /// Restores the state saved by [`Self::spec_begin`] in pure device-to-device copies.
    pub fn spec_rollback(&self, st: &mut SyclInkling2State) -> Result<()> {
        let Some(b) = &st.spec_backup else {
            return Ok(());
        };
        st.pos = b.pos;
        for (s, (bk, bv, ba, bf)) in st.slots.iter().zip(&b.convs) {
            // SAFETY: backup buffers match slot conv buffer byte lengths.
            unsafe {
                chk(
                    "spec_rest_k",
                    rsycl_copy(self.dev.c(), s.conv_k.ptr, bk.ptr, s.conv_k.len()),
                )?;
                chk(
                    "spec_rest_v",
                    rsycl_copy(self.dev.c(), s.conv_v.ptr, bv.ptr, s.conv_v.len()),
                )?;
                chk(
                    "spec_rest_a",
                    rsycl_copy(self.dev.c(), s.conv_attn.ptr, ba.ptr, s.conv_attn.len()),
                )?;
                chk(
                    "spec_rest_f",
                    rsycl_copy(self.dev.c(), s.conv_ffn.ptr, bf.ptr, s.conv_ffn.len()),
                )?;
            }
        }
        Ok(())
    }

    fn matmul_ptr(&self, w: &DevMat, x: *const f32, y: *mut f32, t: usize) -> Result<()> {
        let tab = self.tables.ptr.cast::<u32>();
        // Use tiled GEMM for large prefills when supported, otherwise fast matvec.
        if t >= 32 && crate::gemm_ok(w.ty, w.cols) {
            // SAFETY: caller ensures device buffers cover `t * cols` and `t * rows`.
            chk("gemm", unsafe {
                rsycl_gemm(
                    self.dev.c(),
                    w.ty as c_int,
                    w.buf.ptr,
                    x,
                    y,
                    w.rows as c_int,
                    w.cols as c_int,
                    t as c_int,
                    tab,
                )
            })
        } else {
            // SAFETY: caller ensures device buffers cover `t * cols` and `t * rows`.
            chk("matvec", unsafe {
                rsycl_matvec(
                    self.dev.c(),
                    w.ty as c_int,
                    w.buf.ptr,
                    x,
                    y,
                    w.rows as c_int,
                    w.cols as c_int,
                    t as c_int,
                    tab,
                )
            })
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rms_norm_ptr(
        &self,
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        rows: usize,
        ncols: usize,
        w_rows: usize,
        eps: f32,
    ) -> Result<()> {
        // SAFETY: caller ensures valid device pointers.
        chk("rms_norm", unsafe {
            rsycl_rms_norm(
                self.dev.c(),
                x,
                w,
                y,
                rows as c_int,
                ncols as c_int,
                w_rows as c_int,
                eps,
            )
        })
    }

    fn copy_f32(&self, dst: *mut f32, src: *const f32, count: usize) -> Result<()> {
        // SAFETY: caller ensures non-overlapping valid device pointers of `count` f32s.
        chk("copy", unsafe {
            rsycl_copy(self.dev.c(), dst.cast(), src.cast(), count * 4)
        })
    }

    fn apply_control_ptr(
        &self,
        cur: *const f32,
        msg: *const f32,
        out: *mut f32,
        loop_idx: usize,
        ctrl: usize,
        t: usize,
    ) -> Result<()> {
        let e = self.cfg.n_embd;
        let ll = &self.loop_layers[loop_idx];
        let cat = self.scratch.cat.ptr.cast::<f32>();
        let gate = self.scratch.ctrl_gate.ptr.cast::<f32>();
        let gain = self.scratch.ctrl_gain.ptr.cast::<f32>();
        let forget = self.scratch.ctrl_forget.ptr.cast::<f32>();
        // SAFETY: scratch buffers sized for `t` tokens.
        chk("ink_concat_norm", unsafe {
            rsycl_ink_concat_norm(self.dev.c(), cur, msg, cat, t as c_int, e as c_int)
        })?;
        self.matmul_ptr(&ll.ctrl_down[ctrl], cat, gate, t)?;
        self.matmul_ptr(&ll.ctrl_gain[ctrl], gate, gain, t)?;
        self.matmul_ptr(&ll.ctrl_forget[ctrl], gate, forget, t)?;
        // SAFETY: scratch buffers sized for `t * e`.
        chk("ink_control_apply", unsafe {
            rsycl_ink_control_apply(self.dev.c(), cur, msg, gain, forget, out, (t * e) as c_int)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &self,
        slot: usize,
        ip: usize,
        n_blocks: &mut usize,
        has_msgs: bool,
        loop_idx: Option<usize>,
        st: &SyclInkling2State,
        t: usize,
    ) -> Result<()> {
        let l = &self.layers[ip];
        let e = self.cfg.n_embd;
        let te = t * e;
        let hd = self.cfg.head_dim;
        let n_conv = self.cfg.shortconv_l_cache;
        let n_rel = self.cfg.n_relative;
        let nh = l.n_head;
        let nkv = l.n_head_kv;
        let kv_dim = nkv * hd;
        let eps = self.cfg.rms_eps;
        let c = self.dev.c();

        let cur = self.scratch.cur.ptr.cast::<f32>();
        let ring = self.scratch.blocks_ring.ptr.cast::<f32>();
        let mixed = self.scratch.mixed.ptr.cast::<f32>();
        let msgs = self.scratch.msgs.ptr.cast::<f32>();
        let in0 = self.scratch.inputs.ptr.cast::<f32>();
        // SAFETY: `inputs` holds `3 * te` f32s.
        let in1 = unsafe { in0.add(te) };
        let in2 = unsafe { in0.add(2 * te) };

        // 1. Attention residual mix -> inputs[0..3]
        if let Some(arq) = &l.attn_res_query {
            let nq = if l.is_swa { 1 } else { 3 };
            // SAFETY: ring holds `*n_blocks` blocks of stride `te`.
            chk("ink_depth_mix_attn", unsafe {
                rsycl_ink_depth_mix(
                    c,
                    ring,
                    *n_blocks as c_int,
                    cur,
                    arq.ptr.cast::<f32>(),
                    mixed,
                    nq,
                    t as c_int,
                    e as c_int,
                    te as c_int,
                )
            })?;
            if l.is_swa {
                self.copy_f32(in0, mixed, te)?;
                if has_msgs {
                    self.copy_f32(in1, mixed, te)?;
                    self.copy_f32(in2, mixed, te)?;
                }
            } else {
                self.copy_f32(in0, mixed, 3 * te)?;
            }
        } else {
            self.copy_f32(in0, cur, te)?;
            if !l.is_swa || has_msgs {
                self.copy_f32(in1, cur, te)?;
                self.copy_f32(in2, cur, te)?;
            }
        }

        // 2. Optional loop control for Q, K, V
        if has_msgs && let Some(li) = loop_idx {
            let tmp = self.scratch.cur2.ptr.cast::<f32>();
            for j in 0..3 {
                // SAFETY: `inputs` has `3 * te` and `msgs` has `4 * te`.
                let inp_j = unsafe { in0.add(j * te) };
                let msg_j = unsafe { msgs.add(j * te) };
                self.apply_control_ptr(inp_j, msg_j, tmp, li, j, t)?;
                self.copy_f32(inp_j, tmp, te)?;
            }
        }

        // 3. Attention input RMSNorms
        if l.is_swa {
            let wn = l.attn_norm.as_ref().unwrap().ptr.cast::<f32>();
            self.rms_norm_ptr(in0, wn, in0, t, e, 1, eps)?;
            if has_msgs {
                self.rms_norm_ptr(in1, wn, in1, t, e, 1, eps)?;
                self.rms_norm_ptr(in2, wn, in2, t, e, 1, eps)?;
            }
        } else {
            self.rms_norm_ptr(
                in0,
                l.attn_q_inp_norm.as_ref().unwrap().ptr.cast::<f32>(),
                in0,
                t,
                e,
                1,
                eps,
            )?;
            self.rms_norm_ptr(
                in1,
                l.attn_k_inp_norm.as_ref().unwrap().ptr.cast::<f32>(),
                in1,
                t,
                e,
                1,
                eps,
            )?;
            self.rms_norm_ptr(
                in2,
                l.attn_v_inp_norm.as_ref().unwrap().ptr.cast::<f32>(),
                in2,
                t,
                e,
                1,
                eps,
            )?;
        }

        let k_src = if l.is_swa && !has_msgs { in0 } else { in1 };
        let v_src = if l.is_swa && !has_msgs { in0 } else { in2 };

        // 4. Self-attention projections (keep q8_1 of `in0` shared across wq/rel/sinks/gate + wk/wv!)
        let q_ptr = self.scratch.q.ptr.cast::<f32>();
        let k_ptr = self.scratch.k.ptr.cast::<f32>();
        let k2_ptr = self.scratch.k2.ptr.cast::<f32>();
        let v_ptr = self.scratch.v.ptr.cast::<f32>();
        let v2_ptr = self.scratch.v2.ptr.cast::<f32>();
        let rel_ptr = self.scratch.rel.ptr.cast::<f32>();
        let sinks_ptr = self.scratch.sinks.ptr.cast::<f32>();
        let gate_ptr = self.scratch.gate.ptr.cast::<f32>();

        // SAFETY: `inputs` is valid device buffer for `t * e` f32s until released below.
        unsafe {
            crate::rsycl_q8_keep(c, in0.cast(), t as c_int, e as c_int);
        }
        self.matmul_ptr(&l.wq, in0, q_ptr, t)?;
        self.matmul_ptr(&l.attn_rel, in0, rel_ptr, t)?;
        self.matmul_ptr(&l.sink_proj, in0, sinks_ptr, t)?;
        self.matmul_ptr(&l.wgate, in0, gate_ptr, t)?;
        if l.is_swa && !has_msgs {
            self.matmul_ptr(&l.wk, in0, k_ptr, t)?;
            self.matmul_ptr(&l.wv, in0, v_ptr, t)?;
            // SAFETY: pairs with rsycl_q8_keep above.
            unsafe {
                crate::rsycl_q8_release(c);
            }
        } else {
            // SAFETY: pairs with rsycl_q8_keep above.
            unsafe {
                crate::rsycl_q8_release(c);
            }
            self.matmul_ptr(&l.wk, k_src, k_ptr, t)?;
            self.matmul_ptr(&l.wv, v_src, v_ptr, t)?;
        }

        let k_dyn_ptr = if let Some(kp) = &l.k_conv_proj {
            let p = self.scratch.k_dyn.ptr.cast::<f32>();
            self.matmul_ptr(kp, k_src, p, t)?;
            p as *const f32
        } else {
            std::ptr::null()
        };
        let v_dyn_ptr = if let Some(vp) = &l.v_conv_proj {
            let p = self.scratch.v_dyn.ptr.cast::<f32>();
            self.matmul_ptr(vp, v_src, p, t)?;
            p as *const f32
        } else {
            std::ptr::null()
        };

        let slot_st = &st.slots[slot];
        // 5. K/V short convolutions
        // SAFETY: all buffers allocated for `t` tokens and layer dims.
        chk("ink_shortconv_k", unsafe {
            rsycl_ink_shortconv(
                c,
                k_ptr,
                l.k_conv.ptr.cast::<f32>(),
                k_dyn_ptr,
                slot_st.conv_k.ptr.cast::<f32>(),
                k2_ptr,
                kv_dim as c_int,
                nkv as c_int,
                n_conv as c_int,
                t as c_int,
            )
        })?;
        // SAFETY: all buffers allocated for `t` tokens and layer dims.
        chk("ink_shortconv_v", unsafe {
            rsycl_ink_shortconv(
                c,
                v_ptr,
                l.v_conv.ptr.cast::<f32>(),
                v_dyn_ptr,
                slot_st.conv_v.ptr.cast::<f32>(),
                v2_ptr,
                kv_dim as c_int,
                nkv as c_int,
                n_conv as c_int,
                t as c_int,
            )
        })?;

        // 6. Clip Q/K/R, optional tau on full-attention, RMSNorm V
        let apply_tau = if l.is_swa { 0 } else { 1 };
        // SAFETY: device pointers sized for `t * q_dim`.
        chk("ink_clip_q", unsafe {
            rsycl_ink_clip_tau(
                c,
                q_ptr,
                l.q_clip.ptr.cast::<f32>(),
                self.cfg.qk_clip,
                st.pos as c_int,
                self.cfg.log_scale_floor as c_int,
                self.cfg.log_scale_alpha,
                apply_tau,
                hd as c_int,
                nh as c_int,
                t as c_int,
            )
        })?;
        // SAFETY: device pointers sized for `t * kv_dim`.
        chk("ink_clip_k", unsafe {
            rsycl_ink_clip_tau(
                c,
                k2_ptr,
                std::ptr::null(),
                self.cfg.qk_clip,
                st.pos as c_int,
                self.cfg.log_scale_floor as c_int,
                self.cfg.log_scale_alpha,
                0,
                hd as c_int,
                nkv as c_int,
                t as c_int,
            )
        })?;
        self.rms_norm_ptr(v2_ptr, std::ptr::null(), v2_ptr, t * nkv, hd, 0, eps)?;
        // SAFETY: device pointers sized for `t * nh * n_rel`.
        chk("ink_clip_rel", unsafe {
            rsycl_ink_clip_tau(
                c,
                rel_ptr,
                l.rel_clip.ptr.cast::<f32>(),
                self.cfg.relative_clip,
                st.pos as c_int,
                self.cfg.log_scale_floor as c_int,
                self.cfg.log_scale_alpha,
                apply_tau,
                n_rel as c_int,
                nh as c_int,
                t as c_int,
            )
        })?;

        // 7. Store K/V in VRAM cache and run relative-bias attention + output gate
        // SAFETY: KV cache allocated for `max_ctx * kv_dim`.
        chk("ink_kv_store", unsafe {
            rsycl_ink_kv_store(
                c,
                k2_ptr,
                v2_ptr,
                slot_st.k.ptr.cast::<f32>(),
                slot_st.v.ptr.cast::<f32>(),
                st.pos as c_int,
                kv_dim as c_int,
                t as c_int,
            )
        })?;
        let attn_ptr = self.scratch.attn.ptr.cast::<f32>();
        let swa_win = if l.is_swa { self.cfg.n_swa as c_int } else { 0 };
        // SAFETY: all attention buffers sized for layer dims.
        chk("ink_rel_attn", unsafe {
            rsycl_ink_rel_attn(
                c,
                q_ptr,
                slot_st.k.ptr.cast::<f32>(),
                slot_st.v.ptr.cast::<f32>(),
                rel_ptr,
                l.attn_rel_bias.ptr.cast::<f32>(),
                sinks_ptr,
                gate_ptr,
                attn_ptr,
                st.pos as c_int,
                nh as c_int,
                nkv as c_int,
                hd as c_int,
                n_rel as c_int,
                l.rel_extent as c_int,
                swa_win,
                t as c_int,
            )
        })?;

        // 8. Output projection + attn_post_conv
        let o1 = self.scratch.o1.ptr.cast::<f32>();
        let o2 = self.scratch.o2.ptr.cast::<f32>();
        self.matmul_ptr(&l.wo, attn_ptr, o1, t)?;
        // SAFETY: buffers sized for `t * e`.
        chk("ink_shortconv_attn", unsafe {
            rsycl_ink_shortconv(
                c,
                o1,
                l.attn_post_conv.ptr.cast::<f32>(),
                std::ptr::null(),
                slot_st.conv_attn.ptr.cast::<f32>(),
                o2,
                e as c_int,
                1,
                n_conv as c_int,
                t as c_int,
            )
        })?;

        // 9. Block residual stream update -> ffn_inp
        let ffn_inp = self.scratch.ffn_inp.ptr.cast::<f32>();
        if ip % self.cfg.attn_res_block_size == 0 {
            if *n_blocks >= MAX_BLOCKS {
                return Err(SyclError::Shape("MAX_BLOCKS exceeded".into()));
            }
            // SAFETY: ring has `MAX_BLOCKS * te` f32s.
            let dst_blk = unsafe { ring.add(*n_blocks * te) };
            self.copy_f32(dst_blk, cur, te)?;
            *n_blocks += 1;
            self.copy_f32(ffn_inp, o2, te)?;
        } else {
            self.copy_f32(ffn_inp, cur, te)?;
            // SAFETY: buffers sized for `te`.
            chk("ink_add_attn", unsafe {
                rsycl_ink_add(c, o2, ffn_inp, te as c_int)
            })?;
        }

        // 10. MoE depth mix + optional FFN loop control + ffn_norm
        let ffn_cur = self.scratch.ffn_cur.ptr.cast::<f32>();
        // SAFETY: ring has `*n_blocks` blocks of stride `te`.
        chk("ink_depth_mix_ffn", unsafe {
            rsycl_ink_depth_mix(
                c,
                ring,
                *n_blocks as c_int,
                ffn_inp,
                l.ffn_res_query.ptr.cast::<f32>(),
                ffn_cur,
                1,
                t as c_int,
                e as c_int,
                te as c_int,
            )
        })?;
        if has_msgs && let Some(li) = loop_idx {
            let tmp = self.scratch.cur2.ptr.cast::<f32>();
            // SAFETY: `msgs` has `4 * te`, slot 3 is FFN message.
            let msg_ffn = unsafe { msgs.add(3 * te) };
            self.apply_control_ptr(ffn_cur, msg_ffn, tmp, li, 3, t)?;
            self.copy_f32(ffn_cur, tmp, te)?;
        }
        self.rms_norm_ptr(ffn_cur, l.ffn_norm.ptr.cast::<f32>(), ffn_cur, t, e, 1, eps)?;

        // 11. Router + Sigmoid Top-K + Fused SiTU MoE — 100% on GPU!
        let r_logits = self.scratch.r_logits.ptr.cast::<f32>();
        self.matmul_ptr(&l.ffn_gate_inp, ffn_cur, r_logits, t)?;
        let bias_ptr = l
            .ffn_exp_probs_b
            .as_ref()
            .map_or(std::ptr::null(), |b| b.ptr.cast::<f32>());
        // SAFETY: router buffers sized for `t * n_expert` and `t * n_expert_used`.
        chk("ink_sigmoid_topk", unsafe {
            rsycl_ink_sigmoid_topk(
                c,
                r_logits,
                bias_ptr,
                self.scratch.ids.ptr.cast::<u32>(),
                self.scratch.wts.ptr.cast::<f32>(),
                self.cfg.n_expert as c_int,
                l.n_expert_used as c_int,
                self.cfg.expert_weights_scale,
                t as c_int,
            )
        })?;

        let slots_n = t * l.n_expert_used;
        let ff_e = l.n_ff_exp;
        self.dev.matvec_ids(
            l.gate_up_exps.ty,
            &l.gate_up_exps.buf,
            &self.scratch.ffn_cur,
            &self.scratch.gu,
            &self.scratch.ids,
            2 * ff_e,
            e,
            slots_n,
            l.n_expert_used,
            Some(&self.tables),
        )?;
        self.dev.situ_split(
            &self.scratch.gu,
            &self.scratch.act,
            slots_n,
            ff_e,
            self.cfg.situ_beta,
            self.cfg.situ_linear_beta,
        )?;
        self.dev.matvec_ids(
            l.down_exps.ty,
            &l.down_exps.buf,
            &self.scratch.act,
            &self.scratch.dn,
            &self.scratch.ids,
            e,
            ff_e,
            slots_n,
            1,
            Some(&self.tables),
        )?;
        self.dev.moe_combine(
            &self.scratch.dn,
            &self.scratch.wts,
            &self.scratch.dummy,
            &self.scratch.dummy,
            &self.scratch.o1,
            e,
            l.n_expert_used,
            false,
            t,
        )?;

        // 12. ffn_post_conv + residual -> cur
        // SAFETY: buffers sized for `t * e`.
        chk("ink_shortconv_ffn", unsafe {
            rsycl_ink_shortconv(
                c,
                o1,
                l.ffn_post_conv.ptr.cast::<f32>(),
                std::ptr::null(),
                slot_st.conv_ffn.ptr.cast::<f32>(),
                o2,
                e as c_int,
                1,
                n_conv as c_int,
                t as c_int,
            )
        })?;
        self.copy_f32(cur, ffn_inp, te)?;
        // SAFETY: buffers sized for `te`.
        chk("ink_add_ffn", unsafe {
            rsycl_ink_add(c, o2, cur, te as c_int)
        })?;
        if let Some(Some(dir)) = self.steer_dirs.get(slot) {
            // SAFETY: `cur` holds `t * e` f32s and `dir` holds `e` f32s.
            chk("ink_steer", unsafe {
                rsycl_ink_steer(
                    c,
                    cur,
                    dir.ptr.cast::<f32>(),
                    self.steer_scale,
                    self.steer_mode,
                    t as c_int,
                    e as c_int,
                )
            })?;
        }
        if let Some(cap) = self.capture_last.borrow_mut().as_mut() {
            let mut host = vec![0f32; te];
            // SAFETY: `host` is contiguous f32 POD of length `te`.
            let bytes =
                unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr().cast::<u8>(), te * 4) };
            self.scratch.cur.read(bytes)?;
            cap.push(host[(t - 1) * e..te].to_vec());
        }
        Ok(())
    }

    pub fn forward(
        &mut self,
        st: &mut SyclInkling2State,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let t = tokens.len();
        if t == 0 {
            return Ok(None);
        }
        if st.pos + t > st.max_ctx {
            return Err(SyclError::Shape(format!(
                "context full: {} + {t} > {}",
                st.pos, st.max_ctx
            )));
        }
        if t > self.scratch.cap_t {
            self.scratch = Scratch::new(&self.dev, &self.cfg, t)?;
        }

        let e = self.cfg.n_embd;
        let te = t * e;
        self.host_emb.resize(te, 0.0);
        let row_bytes = self.embd_qt.row_bytes();
        for (i, &tok) in tokens.iter().enumerate() {
            let off = tok as usize * row_bytes;
            let row = &self.embd_qt.data()[off..off + row_bytes];
            let dst = &mut self.host_emb[i * e..(i + 1) * e];
            match self.embd_qt.ty {
                GgmlType::F32 => {
                    for (d, c) in dst.iter_mut().zip(row.chunks_exact(4)) {
                        *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    }
                }
                GgmlType::F16 => {
                    for (d, c) in dst.iter_mut().zip(row.chunks_exact(2)) {
                        *d = rustico_quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                    }
                }
                GgmlType::BF16 => {
                    for (d, c) in dst.iter_mut().zip(row.chunks_exact(2)) {
                        *d = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
                    }
                }
                other => {
                    rustico_quant::dequantize(other, row, dst)
                        .map_err(|err| SyclError::Shape(err.to_string()))?;
                }
            }
        }
        // SAFETY: `host_emb` is contiguous f32 POD.
        let emb_bytes =
            unsafe { std::slice::from_raw_parts(self.host_emb.as_ptr().cast::<u8>(), te * 4) };
        self.scratch.cur.write_async(emb_bytes)?;
        self.forward_loaded(
            st,
            t,
            true,
            if want_logits {
                LogitsMode::Last
            } else {
                LogitsMode::None
            },
        )
    }

    /// Runs `tokens` in one batched pass and returns logits for **every** position
    /// (`tokens.len() * n_vocab_unpadded`), for speculative verification.
    pub fn verify(&mut self, st: &mut SyclInkling2State, tokens: &[u32]) -> Result<Vec<f32>> {
        let t = tokens.len();
        if t == 0 {
            return Ok(Vec::new());
        }
        if st.pos + t > st.max_ctx {
            return Err(SyclError::Shape(format!(
                "context full: {} + {t} > {}",
                st.pos, st.max_ctx
            )));
        }
        if t > self.scratch.cap_t {
            self.scratch = Scratch::new(&self.dev, &self.cfg, t)?;
        }
        let e = self.cfg.n_embd;
        let te = t * e;
        self.host_emb.resize(te, 0.0);
        let row_bytes = self.embd_qt.row_bytes();
        for (i, &tok) in tokens.iter().enumerate() {
            let off = tok as usize * row_bytes;
            let row = &self.embd_qt.data()[off..off + row_bytes];
            let dst = &mut self.host_emb[i * e..(i + 1) * e];
            match self.embd_qt.ty {
                GgmlType::F32 => {
                    for (d, c) in dst.iter_mut().zip(row.chunks_exact(4)) {
                        *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    }
                }
                GgmlType::F16 => {
                    for (d, c) in dst.iter_mut().zip(row.chunks_exact(2)) {
                        *d = rustico_quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                    }
                }
                GgmlType::BF16 => {
                    for (d, c) in dst.iter_mut().zip(row.chunks_exact(2)) {
                        *d = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
                    }
                }
                other => {
                    rustico_quant::dequantize(other, row, dst)
                        .map_err(|err| SyclError::Shape(err.to_string()))?;
                }
            }
        }
        // SAFETY: `host_emb` is contiguous f32 POD.
        let emb_bytes =
            unsafe { std::slice::from_raw_parts(self.host_emb.as_ptr().cast::<u8>(), te * 4) };
        self.scratch.cur.write_async(emb_bytes)?;
        Ok(self
            .forward_loaded(st, t, true, LogitsMode::All)?
            .unwrap_or_default())
    }

    /// Forward raw precomputed embeddings (`t * n_embd` floats), e.g. from `inkling2v` vision
    /// encoder. When `apply_tok_norm` is `false` (required for image embeddings per
    /// `llama.cpp/src/models/inkling2.cpp`), `token_embd_norm` is skipped.
    pub fn forward_embeddings(
        &mut self,
        st: &mut SyclInkling2State,
        embeds: &[f32],
        apply_tok_norm: bool,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let e = self.cfg.n_embd;
        if embeds.is_empty() {
            return Ok(None);
        }
        if embeds.len() % e != 0 {
            return Err(SyclError::Shape(format!(
                "embeddings length {} is not a multiple of n_embd {e}",
                embeds.len()
            )));
        }
        let t = embeds.len() / e;
        if st.pos + t > st.max_ctx {
            return Err(SyclError::Shape(format!(
                "context full: {} + {t} > {}",
                st.pos, st.max_ctx
            )));
        }
        if t > self.scratch.cap_t {
            self.scratch = Scratch::new(&self.dev, &self.cfg, t)?;
        }
        // SAFETY: `embeds` is contiguous f32 POD.
        let emb_bytes =
            unsafe { std::slice::from_raw_parts(embeds.as_ptr().cast::<u8>(), embeds.len() * 4) };
        self.scratch.cur.write_async(emb_bytes)?;
        self.forward_loaded(
            st,
            t,
            apply_tok_norm,
            if want_logits {
                LogitsMode::Last
            } else {
                LogitsMode::None
            },
        )
    }

    fn forward_loaded(
        &mut self,
        st: &mut SyclInkling2State,
        t: usize,
        apply_tok_norm: bool,
        logits_mode: LogitsMode,
    ) -> Result<Option<Vec<f32>>> {
        let e = self.cfg.n_embd;
        let te = t * e;
        let cur = self.scratch.cur.ptr.cast::<f32>();
        if apply_tok_norm {
            self.rms_norm_ptr(
                cur,
                self.tok_norm.ptr.cast::<f32>(),
                cur,
                t,
                e,
                1,
                self.cfg.rms_eps,
            )?;
        }

        let mut n_blocks = 0usize;
        if !self.cfg.is_loop {
            for il in 0..self.cfg.n_phys {
                self.run_layer(il, il, &mut n_blocks, false, None, st, t)?;
            }
        } else {
            let start = self.cfg.core_start;
            let end = self.cfg.core_end;
            for il in 0..start {
                self.run_layer(il, il, &mut n_blocks, false, None, st, t)?;
            }
            let prelude_ptr = self.scratch.prelude.ptr.cast::<f32>();
            self.copy_f32(prelude_ptr, cur, te)?;
            let prelude_blocks = n_blocks;
            let ring = self.scratch.blocks_ring.ptr.cast::<f32>();
            let bank_ring = self.scratch.bank_ring.ptr.cast::<f32>();
            let bank_out = self.scratch.bank_out.ptr.cast::<f32>();
            let msgs = self.scratch.msgs.ptr.cast::<f32>();

            for pass in 0..self.cfg.n_passes {
                let mut n_bank = 0usize;
                if pass > 0 {
                    // Copy core blocks after the first core block into `bank_ring`.
                    let b_start = prelude_blocks + 1;
                    n_bank = n_blocks.saturating_sub(b_start);
                    if n_bank > 0 {
                        // SAFETY: `b_start + n_bank <= MAX_BLOCKS`.
                        let src = unsafe { ring.add(b_start * te) };
                        self.copy_f32(bank_ring, src, n_bank * te)?;
                    }
                    self.copy_f32(bank_out, cur, te)?;
                    self.copy_f32(cur, prelude_ptr, te)?;
                    n_blocks = prelude_blocks;
                }
                for ip in start..end {
                    let il = if pass == 0 {
                        ip
                    } else {
                        self.cfg.n_phys + (pass - 1) * (end - start) + (ip - start)
                    };
                    if pass == 0 {
                        self.run_layer(il, ip, &mut n_blocks, false, None, st, t)?;
                    } else {
                        let li = ip - start;
                        // SAFETY: `bank_ring` has `n_bank` blocks of stride `te`.
                        chk("ink_depth_mix_loop", unsafe {
                            rsycl_ink_depth_mix(
                                self.dev.c(),
                                bank_ring,
                                n_bank as c_int,
                                bank_out,
                                self.loop_layers[li].msg_query.ptr.cast::<f32>(),
                                msgs,
                                4,
                                t as c_int,
                                e as c_int,
                                te as c_int,
                            )
                        })?;
                        self.run_layer(il, ip, &mut n_blocks, true, Some(li), st, t)?;
                    }
                }
            }
            for il in end..self.cfg.n_phys {
                self.run_layer(il, il, &mut n_blocks, false, None, st, t)?;
            }
        }

        st.pos += t;
        if logits_mode == LogitsMode::None {
            return Ok(None);
        }

        let mixed = self.scratch.mixed.ptr.cast::<f32>();
        // SAFETY: `blocks_ring` has `n_blocks` blocks of stride `te`.
        chk("ink_depth_mix_out", unsafe {
            rsycl_ink_depth_mix(
                self.dev.c(),
                self.scratch.blocks_ring.ptr.cast::<f32>(),
                n_blocks as c_int,
                cur,
                self.output_res_query.ptr.cast::<f32>(),
                mixed,
                1,
                t as c_int,
                e as c_int,
                te as c_int,
            )
        })?;
        let n_rows = if logits_mode == LogitsMode::All { t } else { 1 };
        let norm_in = if logits_mode == LogitsMode::All {
            mixed
        } else {
            // SAFETY: `mixed` has `t * e` f32s.
            unsafe { mixed.add((t - 1) * e) }
        };
        let norm_out = self.scratch.o1.ptr.cast::<f32>();
        self.rms_norm_ptr(
            norm_in,
            self.output_norm.ptr.cast::<f32>(),
            norm_out,
            n_rows,
            e,
            1,
            self.cfg.rms_eps,
        )?;
        let n_pad = self.cfg.n_vocab_padded;
        let need_bytes = n_rows * n_pad * 4;
        if self.scratch.logits.len() < need_bytes {
            self.scratch.logits = self.dev.alloc(need_bytes)?;
        }
        let logits_ptr = self.scratch.logits.ptr.cast::<f32>();
        self.matmul_ptr(&self.output, norm_out, logits_ptr, n_rows)?;
        let n_out = self.cfg.n_vocab_unpadded;
        if self.cfg.final_logit_softcapping != 0.0 {
            for r in 0..n_rows {
                // SAFETY: `logits_ptr` has `n_rows * n_pad` f32s.
                let row_ptr = unsafe { logits_ptr.add(r * n_pad) };
                chk("ink_softcap", unsafe {
                    rsycl_ink_softcap(
                        self.dev.c(),
                        row_ptr,
                        self.cfg.final_logit_softcapping,
                        n_out as c_int,
                    )
                })?;
            }
        }
        if n_out == n_pad {
            let mut out = vec![0f32; n_rows * n_out];
            // SAFETY: `out` is contiguous f32 POD of length `n_rows * n_out`.
            let out_bytes = unsafe {
                std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), out.len() * 4)
            };
            self.scratch.logits.read(out_bytes)?;
            Ok(Some(out))
        } else {
            let mut raw = vec![0f32; n_rows * n_pad];
            // SAFETY: `raw` is contiguous f32 POD of length `n_rows * n_pad`.
            let raw_bytes = unsafe {
                std::slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<u8>(), raw.len() * 4)
            };
            self.scratch.logits.read(raw_bytes)?;
            let mut out = Vec::with_capacity(n_rows * n_out);
            for r in 0..n_rows {
                out.extend_from_slice(&raw[r * n_pad..r * n_pad + n_out]);
            }
            Ok(Some(out))
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LogitsMode {
    None,
    Last,
    All,
}
