//! [`CpuBackend`]: the `Backend` trait over the f32 reference (`crate::reference`), one token at
//! a time. It is the correctness baseline of the production graph: same numbers as the M2
//! reference, bit for bit. The fast CPU kernels (AVX2, MoE offload) replace its ops in M4.
//!
//! The reference allocates scratch vectors per call: fine for a baseline, not for the decode
//! hot path of a production backend.

use rustico_backend::blocks::{
    DeltaNetDims, DeltaNetViews, EngramParams, EngramViews, HcDims, HcMixViews, MoeDims, MoeViews,
    QsaDims, QsaViews,
};
use rustico_backend::{AttentionMark, Backend, EngramMark, QTensor};

use crate::reference::deltanet::{self, DeltaNetState, DeltaNetWeights};
use crate::reference::engram::{self, EngramState, EngramWeights};
use crate::reference::hc::{self, HcMixWeights};
use crate::reference::moe::{self, MoeWeights};
use crate::reference::qsa::{self, QsaCache, QsaWeights};
use crate::reference::{Matrix, WeightError, rms_norm};

#[derive(Clone, Copy, Debug, Default)]
pub struct CpuBackend;

impl CpuBackend {
    pub fn new() -> Self {
        Self
    }
}

fn shape(what: &str, msg: String) -> WeightError {
    WeightError::Shape {
        name: what.into(),
        msg,
    }
}

/// Checks that `buf` holds `n` rows of `width`.
fn fits(what: &str, buf: &[f32], n: usize, width: usize) -> Result<(), WeightError> {
    if buf.len() < n * width {
        return Err(shape(
            what,
            format!("buffer of {} f32 for {n} × {width}", buf.len()),
        ));
    }
    Ok(())
}

impl Backend for CpuBackend {
    type Error = WeightError;
    type Buffer = Vec<f32>;

    type Vector<'m> = Vec<f32>;
    type Matrix<'m> = Matrix<'m>;
    type Embedding<'m> = Matrix<'m>;
    type HcMix<'m> = HcMixWeights<'m>;
    type DeltaNet<'m> = DeltaNetWeights<'m>;
    type Attention<'m> = QsaWeights<'m>;
    type Moe<'m> = MoeWeights<'m>;
    type Engram<'m> = EngramWeights<'m>;
    type FusedMoe<'m> = ();

    type DeltaNetState = DeltaNetState;
    type AttentionState = QsaCache;
    type EngramState = EngramState;

    fn name(&self) -> &str {
        "cpu-reference"
    }

    fn alloc(&self, len: usize) -> Result<Vec<f32>, WeightError> {
        Ok(vec![0.0; len])
    }

    fn upload(&self, src: &[f32], dst: &mut Vec<f32>) -> Result<(), WeightError> {
        fits("upload", dst, 1, src.len())?;
        dst[..src.len()].copy_from_slice(src);
        Ok(())
    }

    fn download(&self, src: &Vec<f32>, dst: &mut [f32]) -> Result<(), WeightError> {
        fits("download", src, 1, dst.len())?;
        dst.copy_from_slice(&src[..dst.len()]);
        Ok(())
    }

    fn copy_rows(
        &self,
        src: &Vec<f32>,
        src_row: usize,
        dst: &mut Vec<f32>,
        dst_row: usize,
        rows: usize,
        width: usize,
    ) -> Result<(), WeightError> {
        fits("copy_rows src", src, src_row + rows, width)?;
        fits("copy_rows dst", dst, dst_row + rows, width)?;
        let (a, b) = (src_row * width, dst_row * width);
        dst[b..b + rows * width].copy_from_slice(&src[a..a + rows * width]);
        Ok(())
    }

    fn prepare_vector<'m>(&self, t: &QTensor<'m>) -> Result<Vec<f32>, WeightError> {
        Matrix::from_view(t)?.to_f32()
    }

    fn prepare_matrix<'m>(&self, t: &QTensor<'m>) -> Result<Matrix<'m>, WeightError> {
        Matrix::from_view(t)
    }

    fn prepare_embedding<'m>(&self, t: &QTensor<'m>) -> Result<Matrix<'m>, WeightError> {
        Matrix::from_view(t)
    }

    fn prepare_hc_mix<'m>(
        &self,
        _: &HcDims,
        v: &HcMixViews<'m>,
    ) -> Result<HcMixWeights<'m>, WeightError> {
        HcMixWeights::from_views(v)
    }

    fn prepare_delta_net<'m>(
        &self,
        _: &DeltaNetDims,
        v: &DeltaNetViews<'m>,
    ) -> Result<DeltaNetWeights<'m>, WeightError> {
        DeltaNetWeights::from_views(v)
    }

    fn prepare_attention<'m>(
        &self,
        _: &QsaDims,
        v: &QsaViews<'m>,
    ) -> Result<QsaWeights<'m>, WeightError> {
        QsaWeights::from_views(v)
    }

    fn prepare_moe<'m>(
        &self,
        _: &MoeDims,
        v: &MoeViews<'m>,
    ) -> Result<MoeWeights<'m>, WeightError> {
        MoeWeights::from_views(v)
    }

    fn prepare_engram<'m>(
        &self,
        _: &EngramParams,
        v: &EngramViews<'m>,
    ) -> Result<EngramWeights<'m>, WeightError> {
        EngramWeights::from_views(v)
    }

    fn new_delta_net_state(&self, d: &DeltaNetDims) -> Result<DeltaNetState, WeightError> {
        Ok(DeltaNetState::new(d))
    }

    fn new_attention_state(&self, _: &QsaDims) -> Result<QsaCache, WeightError> {
        Ok(QsaCache::default())
    }

    fn new_engram_state(&self, p: &EngramParams) -> Result<EngramState, WeightError> {
        Ok(EngramState::new(p))
    }

    fn save_delta_net(&self, s: &DeltaNetState) -> Result<Vec<f32>, WeightError> {
        Ok([s.conv.as_slice(), &s.ssm].concat())
    }

    fn load_delta_net(&self, s: &mut DeltaNetState, data: &[f32]) -> Result<(), WeightError> {
        let nc = s.conv.len();
        if data.len() != nc + s.ssm.len() {
            return Err(shape(
                "load_delta_net",
                format!("{} f32 for a state of {}", data.len(), nc + s.ssm.len()),
            ));
        }
        s.conv.copy_from_slice(&data[..nc]);
        s.ssm.copy_from_slice(&data[nc..]);
        Ok(())
    }

    fn copy_delta_net(
        &self,
        dst: &mut DeltaNetState,
        src: &DeltaNetState,
    ) -> Result<(), WeightError> {
        if dst.conv.len() != src.conv.len() || dst.ssm.len() != src.ssm.len() {
            return Err(shape("copy_delta_net", "states of other dims".into()));
        }
        dst.conv.copy_from_slice(&src.conv);
        dst.ssm.copy_from_slice(&src.ssm);
        Ok(())
    }

    fn mark_attention(&self, d: &QsaDims, s: &QsaCache) -> Result<AttentionMark, WeightError> {
        let ihd = d.idx_head_dim;
        let start = s.len - s.len % d.kpool;
        Ok(AttentionMark {
            len: s.len,
            raw: s.idx_k_raw[start * ihd..s.len * ihd].to_vec(),
        })
    }

    fn rewind_attention(
        &self,
        d: &QsaDims,
        s: &mut QsaCache,
        m: &AttentionMark,
    ) -> Result<(), WeightError> {
        let (ihd, kvd) = (d.idx_head_dim, d.kv_dim());
        let start = m.len - m.len % d.kpool;
        if m.len > s.len || m.raw.len() != (m.len - start) * ihd {
            return Err(shape(
                "rewind_attention",
                format!(
                    "mark at {} ({} raw f32) for a cache of {}",
                    m.len,
                    m.raw.len(),
                    s.len
                ),
            ));
        }
        s.k.truncate(m.len * kvd);
        s.v.truncate(m.len * kvd);
        s.idx_k_raw.truncate(m.len * ihd);
        s.idx_k_raw[start * ihd..].copy_from_slice(&m.raw);
        s.pooled.truncate(m.len / d.kpool * ihd);
        s.len = m.len;
        Ok(())
    }

    fn export_attention(
        &self,
        d: &QsaDims,
        s: &QsaCache,
        from: usize,
        to: usize,
    ) -> Result<Vec<u8>, WeightError> {
        let (kvd, ihd, kp) = (d.kv_dim(), d.idx_head_dim, d.kpool);
        let aligned = to.is_multiple_of(kp);
        if from > to || !from.is_multiple_of(kp) || to > s.len || !(aligned || to == s.len) {
            return Err(shape(
                "export_attention",
                format!("rows {from}..{to} (kpool {kp}) of a cache of {}", s.len),
            ));
        }
        let tail = to % kp;
        let parts = [
            &s.k[from * kvd..to * kvd],
            &s.v[from * kvd..to * kvd],
            &s.pooled[from / kp * ihd..to / kp * ihd],
            &s.idx_k_raw[(to - tail) * ihd..to * ihd],
        ];
        let mut out = Vec::with_capacity(4 + 4 * parts.iter().map(|p| p.len()).sum::<usize>());
        for p in parts {
            out.extend(p.iter().flat_map(|x| x.to_le_bytes()));
        }
        out.extend((tail as u32).to_le_bytes());
        Ok(out)
    }

    fn import_attention(
        &self,
        d: &QsaDims,
        s: &mut QsaCache,
        from: usize,
        data: &[u8],
    ) -> Result<(), WeightError> {
        let (kvd, ihd, kp) = (d.kv_dim(), d.idx_head_dim, d.kpool);
        let bad = || {
            shape(
                "import_attention",
                format!("{} bytes at {from} into a cache of {}", data.len(), s.len),
            )
        };
        let (body, t) = data.split_last_chunk::<4>().ok_or_else(bad)?;
        let tail = u32::from_le_bytes(*t) as usize;
        let block_bytes = 4 * (2 * kp * kvd + ihd);
        let tail_bytes = 4 * (2 * tail * kvd + ihd * tail);
        if from != s.len
            || !from.is_multiple_of(kp)
            || tail >= kp
            || body.len() < tail_bytes
            || !(body.len() - tail_bytes).is_multiple_of(block_bytes)
        {
            return Err(bad());
        }
        let blocks = (body.len() - tail_bytes) / block_bytes;
        let rows = blocks * kp + tail;
        let f = |b: &[u8]| -> Vec<f32> {
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let (kb, rest) = body.split_at(4 * rows * kvd);
        let (vb, rest) = rest.split_at(4 * rows * kvd);
        let (pb, rb) = rest.split_at(4 * blocks * ihd);
        s.k.extend(f(kb));
        s.v.extend(f(vb));
        s.pooled.extend(f(pb));
        // Raw keys of the complete blocks are never read again: zeros; the tail's are real.
        s.idx_k_raw.resize((from + blocks * kp) * ihd, 0.0);
        s.idx_k_raw.extend(f(rb));
        s.len = from + rows;
        Ok(())
    }

    fn save_engram(&self, s: &EngramState) -> Result<EngramMark, WeightError> {
        Ok(EngramMark {
            prev: s.prev.clone(),
            conv: s.conv.clone(),
        })
    }

    fn load_engram(&self, s: &mut EngramState, m: &EngramMark) -> Result<(), WeightError> {
        if m.prev.len() != s.prev.len() || m.conv.len() != s.conv.len() {
            return Err(shape("load_engram", "mark of another Engram shape".into()));
        }
        s.prev.clone_from(&m.prev);
        s.conv.clone_from(&m.conv);
        Ok(())
    }

    fn embed(&self, w: &Matrix<'_>, tokens: &[u32], out: &mut Vec<f32>) -> Result<(), WeightError> {
        fits("embed", out, tokens.len(), w.cols)?;
        for (&t, row) in tokens.iter().zip(out.chunks_mut(w.cols)) {
            if t as usize >= w.rows {
                return Err(shape("embed", format!("token {t} ≥ {} rows", w.rows)));
            }
            w.row(t as usize, row)?;
        }
        Ok(())
    }

    fn matmul(
        &self,
        w: &Matrix<'_>,
        x: &Vec<f32>,
        y: &mut Vec<f32>,
        n: usize,
    ) -> Result<(), WeightError> {
        fits("matmul x", x, n, w.cols)?;
        fits("matmul y", y, n, w.rows)?;
        for (x, y) in x.chunks(w.cols).zip(y.chunks_mut(w.rows)).take(n) {
            w.matvec(x, y)?;
        }
        Ok(())
    }

    fn rms_norm(
        &self,
        w: &Vec<f32>,
        eps: f32,
        x: &Vec<f32>,
        y: &mut Vec<f32>,
        rows: usize,
    ) -> Result<(), WeightError> {
        let k = w.len();
        fits("rms_norm x", x, rows, k)?;
        fits("rms_norm y", y, rows, k)?;
        for (x, y) in x.chunks(k).zip(y.chunks_mut(k)).take(rows) {
            rms_norm(x, Some(w), eps, y);
        }
        Ok(())
    }

    fn hc_init(
        &self,
        d: &HcDims,
        x: &Vec<f32>,
        res: &mut Vec<f32>,
        n: usize,
    ) -> Result<(), WeightError> {
        fits("hc_init x", x, n, d.n_embd)?;
        fits("hc_init res", res, n, d.width())?;
        for (x, r) in x.chunks(d.n_embd).zip(res.chunks_mut(d.width())).take(n) {
            r.copy_from_slice(&hc::init(d, x));
        }
        Ok(())
    }

    fn hc_concat(
        &self,
        d: &HcDims,
        e: &Vec<f32>,
        h: &Vec<f32>,
        out: &mut Vec<f32>,
        n: usize,
    ) -> Result<(), WeightError> {
        let ne = d.n_embd;
        fits("hc_concat e", e, n, ne)?;
        fits("hc_concat h", h, n, d.width())?;
        fits("hc_concat out", out, n * d.count, 2 * ne)?;
        for t in 0..n {
            for s in 0..d.count {
                let o = (t * d.count + s) * 2 * ne;
                out[o..o + ne].copy_from_slice(&e[t * ne..(t + 1) * ne]);
                let hs = t * d.width() + s * ne;
                out[o + ne..o + 2 * ne].copy_from_slice(&h[hs..hs + ne]);
            }
        }
        Ok(())
    }

    fn hc_mix(
        &self,
        d: &HcDims,
        w: &HcMixWeights<'_>,
        res: &Vec<f32>,
        y: &mut Vec<f32>,
        mut inject: Option<&mut Vec<f32>>,
        n: usize,
    ) -> Result<(), WeightError> {
        fits("hc_mix res", res, n, d.width())?;
        fits("hc_mix y", y, n, d.n_embd)?;
        if let Some(inj) = &inject {
            fits("hc_mix inject", inj, n, d.count)?;
        }
        for t in 0..n {
            let r = &res[t * d.width()..(t + 1) * d.width()];
            let out = hc::mix(d, w, r, &mut y[t * d.n_embd..(t + 1) * d.n_embd])?;
            if let Some(inj) = inject.as_deref_mut() {
                let out = out.ok_or_else(|| shape("hc_mix", "mixer has no inject rows".into()))?;
                inj[t * d.count..(t + 1) * d.count].copy_from_slice(&out);
            }
        }
        Ok(())
    }

    fn hc_combine(
        &self,
        d: &HcDims,
        res: &mut Vec<f32>,
        out: &Vec<f32>,
        inject: &Vec<f32>,
        n: usize,
    ) -> Result<(), WeightError> {
        fits("hc_combine res", res, n, d.width())?;
        fits("hc_combine out", out, n, d.n_embd)?;
        fits("hc_combine inject", inject, n, d.count)?;
        let it = res
            .chunks_mut(d.width())
            .zip(out.chunks(d.n_embd))
            .zip(inject.chunks(d.count));
        for ((r, o), i) in it.take(n) {
            hc::combine(d, r, o, i);
        }
        Ok(())
    }

    fn delta_net(
        &self,
        d: &DeltaNetDims,
        w: &DeltaNetWeights<'_>,
        x: &Vec<f32>,
        state: &mut DeltaNetState,
        y: &mut Vec<f32>,
        n: usize,
    ) -> Result<(), WeightError> {
        let (cin, cout) = (w.qkvz.cols, w.out.rows);
        fits("delta_net x", x, n, cin)?;
        fits("delta_net y", y, n, cout)?;
        for (x, y) in x.chunks(cin).zip(y.chunks_mut(cout)).take(n) {
            deltanet::forward_token(d, w, x, state, y)?;
        }
        Ok(())
    }

    fn set_rope_positions(
        &self,
        _st: &mut QsaCache,
        pos: Option<Vec<i32>>,
    ) -> Result<(), WeightError> {
        match pos {
            None => Ok(()),
            Some(_) => Err(WeightError::Shape {
                name: "rope positions".into(),
                msg: "the CPU reference backend does not support image positions".into(),
            }),
        }
    }

    fn sparse_attention(
        &self,
        d: &QsaDims,
        w: &QsaWeights<'_>,
        x: &Vec<f32>,
        state: &mut QsaCache,
        y: &mut Vec<f32>,
        n: usize,
    ) -> Result<(), WeightError> {
        let (cin, cout) = (w.q.cols, w.o.rows);
        fits("sparse_attention x", x, n, cin)?;
        fits("sparse_attention y", y, n, cout)?;
        for (x, y) in x.chunks(cin).zip(y.chunks_mut(cout)).take(n) {
            qsa::forward_token(d, w, x, state, y)?;
        }
        Ok(())
    }

    fn moe_ffn(
        &self,
        d: &MoeDims,
        w: &MoeWeights<'_>,
        x: &Vec<f32>,
        y: &mut Vec<f32>,
        n: usize,
    ) -> Result<(), WeightError> {
        let k = w.router.cols;
        fits("moe_ffn x", x, n, k)?;
        fits("moe_ffn y", y, n, k)?;
        for (x, y) in x.chunks(k).zip(y.chunks_mut(k)).take(n) {
            moe::forward(d, w, x, y)?;
        }
        Ok(())
    }

    fn engram(
        &self,
        p: &EngramParams,
        w: &EngramWeights<'_>,
        tokens: &[u32],
        state: &mut EngramState,
        res: &mut Vec<f32>,
    ) -> Result<(), WeightError> {
        fits("engram res", res, tokens.len(), p.width())?;
        for (&t, r) in tokens.iter().zip(res.chunks_mut(p.width())) {
            engram::forward_token(p, w, t, state, r)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustico_gguf::GgmlType;

    /// Deterministic pseudo-random f32 bytes.
    fn bytes(len: usize, seed: u32) -> Vec<u8> {
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..len)
            .flat_map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s % 2001) as f32 / 1000.0 - 1.0).to_le_bytes()
            })
            .collect()
    }

    fn view<'a>(name: &'a str, data: &'a [u8], shape: [usize; 3]) -> QTensor<'a> {
        QTensor::new(name, GgmlType::F32, shape, data).unwrap()
    }

    /// The batched ops give exactly the per-token reference results.
    #[test]
    fn batched_ops_equal_reference() {
        let b = CpuBackend::new();
        let d = HcDims {
            n_embd: 8,
            count: 2,
            low_rank: 3,
            eps: 1e-6,
        };
        let (ne, w, n) = (d.n_embd, d.width(), 3);
        let (norm, down, up) = (bytes(w, 1), bytes(w * 5, 2), bytes(3 * w, 3));
        let mix_v = HcMixViews {
            norm: view("norm", &norm, [w, 1, 1]),
            down: view("down", &down, [w, 5, 1]),
            up: view("up", &up, [3, w, 1]),
        };
        let mix = b.prepare_hc_mix(&d, &mix_v).unwrap();
        let md = MoeDims {
            n_expert: 4,
            n_used: 2,
        };
        let (ff, ex) = (6, 4);
        let (router, eu, eg, ed) = (
            bytes(ne * ex, 4),
            bytes(ne * ff * ex, 5),
            bytes(ne * ff * ex, 6),
            bytes(ff * ne * ex, 7),
        );
        let moe_v = MoeViews {
            router: view("router", &router, [ne, ex, 1]),
            up: view("up", &eu, [ne, ff, ex]),
            gate: view("gate", &eg, [ne, ff, ex]),
            down: view("down", &ed, [ff, ne, ex]),
            shared: None,
        };
        let moe = b.prepare_moe(&md, &moe_v).unwrap();
        let emb_b = bytes(ne * 10, 8);
        let emb = b
            .prepare_embedding(&view("emb", &emb_b, [ne, 10, 1]))
            .unwrap();

        // Batched: embed → init → mix (with inject) → moe → combine.
        let tokens = [7u32, 2, 9];
        let mut x = b.alloc(n * ne).unwrap();
        let mut res = b.alloc(n * w).unwrap();
        let mut y = b.alloc(n * ne).unwrap();
        let mut f = b.alloc(n * ne).unwrap();
        let mut inj = b.alloc(n * d.count).unwrap();
        b.embed(&emb, &tokens, &mut x).unwrap();
        b.hc_init(&d, &x, &mut res, n).unwrap();
        b.hc_mix(&d, &mix, &res, &mut y, Some(&mut inj), n).unwrap();
        b.moe_ffn(&md, &moe, &y, &mut f, n).unwrap();
        b.hc_combine(&d, &mut res, &f, &inj, n).unwrap();

        for (t, &tok) in tokens.iter().enumerate() {
            let mut e = vec![0.0; ne];
            emb.row(tok as usize, &mut e).unwrap();
            let mut r = hc::init(&d, &e);
            let mut yy = vec![0.0; ne];
            let i = hc::mix(&d, &mix, &r, &mut yy).unwrap().unwrap();
            let mut ff_out = vec![0.0; ne];
            moe::forward(&md, &moe, &yy, &mut ff_out).unwrap();
            hc::combine(&d, &mut r, &ff_out, &i);
            assert_eq!(&y[t * ne..(t + 1) * ne], &yy[..], "mix, token {t}");
            assert_eq!(&res[t * w..(t + 1) * w], &r[..], "residual, token {t}");
        }

        // A final mixer has no inject rows: asking for them is an error, not a panic.
        let down_f = bytes(w * 3, 9);
        let head_v = HcMixViews {
            down: view("down", &down_f, [w, 3, 1]),
            ..mix_v
        };
        let head = b.prepare_hc_mix(&d, &head_v).unwrap();
        assert!(b.hc_mix(&d, &head, &res, &mut y, None, n).is_ok());
        assert!(
            b.hc_mix(&d, &head, &res, &mut y, Some(&mut inj), n)
                .is_err()
        );
        // Short buffers are errors.
        assert!(b.hc_mix(&d, &mix, &res, &mut y, None, n + 1).is_err());
    }
}
