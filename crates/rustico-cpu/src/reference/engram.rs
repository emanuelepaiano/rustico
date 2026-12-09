//! Engram of `qwen4exp` (n-gram hash embeddings, called PLE in llama.cpp), one token at a time.
//!
//! Port of `llm_graph_input_qwen4exp_ple::set_input`, `build_inp_ple` and `build_ple`
//! (llama.cpp `src/models/qwen4exp.cpp`, MIT, commit 5c28615b8). Before the hyper-connection
//! mixer of its layer, for the token at position `p`:
//! 1. Hash: the window is `[t_p, t_{p-1}, …]` of `ngram_size` tokens; a missing predecessor or an
//!    EOS among the predecessors cuts it, and every cut slot reads as EOS (the token's own EOS
//!    does not cut). For each `n` in `2..=ngram_size`, `mixed = ⊕_j t_{p-j}·mult[j]` (u64,
//!    wrapping) and head `h` of that n-gram reads row `mixed % vocab[h] + offset[h]`.
//! 2. `emb` = the `n_heads` table rows, concatenated (head-major).
//! 3. `key = W_k·emb` (`count × n_embd`), `value = W_v·emb` (`n_embd`). Per stream `s`:
//!    `x = (norm(key_s) · norm(res_s)) / √n_embd`, `gate_s = σ(sgn(x)·√max(|x|, 1e-6))`.
//! 4. `gated_s = value · gate_s`; `conv_in = norm(gated)` per stream; a depthwise causal conv of
//!    `conv_kernel` taps dilated by `ngram_size` (history of `(kernel−1)·ngram_size` inputs per
//!    channel), then SiLU.
//! 5. `res_s += gated_s + conv_s`.

use super::{Matrix, WeightError, rms_norm, sigmoid, silu};

#[derive(Clone, Debug)]
pub struct EngramParams {
    pub n_embd: usize,
    /// Hyper-connection streams.
    pub count: usize,
    pub eps: f32,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    /// Row width of the table.
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub eos: u32,
    pub multipliers: Vec<u64>,
    pub offsets: Vec<u32>,
    pub vocab_sizes: Vec<u32>,
}

impl EngramParams {
    pub fn n_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }
    pub fn width(&self) -> usize {
        self.count * self.n_embd
    }
    /// Conv inputs kept per channel.
    pub fn history(&self) -> usize {
        (self.conv_kernel - 1) * self.ngram_size
    }
}

pub struct EngramWeights<'a> {
    /// `[n_rows][head_dim]`, shared by all heads.
    pub table: Matrix<'a>,
    pub key: Matrix<'a>,
    pub value: Matrix<'a>,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    /// `[channel][tap]`, `conv_kernel` taps per channel.
    pub conv1d: Vec<f32>,
    /// Stored type of `conv1d` (ggml runs the conv as a matmul with it).
    pub conv1d_ty: rustico_gguf::GgmlType,
}

impl<'a> EngramWeights<'a> {
    pub fn from_model(
        m: &'a rustico_gguf::GgufModel,
        il: usize,
        p: &EngramParams,
    ) -> Result<Self, WeightError> {
        let t = |n: &str| Matrix::from_model(m, &format!("blk.{il}.ple_{n}.weight"));
        let w = Self {
            table: Matrix::from_model(m, "per_layer_token_embd.weight")?,
            key: t("key")?,
            value: t("value")?,
            norm_key: t("norm_key")?.to_f32()?,
            norm_query: t("norm_query")?.to_f32()?,
            norm_conv: t("norm_conv")?.to_f32()?,
            conv1d: t("conv1d")?.to_f32()?,
            conv1d_ty: t("conv1d")?.ty,
        };
        let emb = p.n_heads() * p.head_dim;
        let rows_needed = (0..p.n_heads())
            .map(|h| p.offsets[h] as usize + p.vocab_sizes[h] as usize)
            .max()
            .unwrap_or(0);
        let ok = w.table.cols == p.head_dim
            && w.table.rows >= rows_needed
            && w.key.cols == emb
            && w.key.rows == p.width()
            && w.value.cols == emb
            && w.value.rows == p.n_embd
            && [&w.norm_key, &w.norm_query, &w.norm_conv]
                .iter()
                .all(|v| v.len() == p.width())
            && w.conv1d.len() == p.width() * p.conv_kernel;
        if !ok {
            return Err(WeightError::Shape {
                name: format!("blk.{il}.ple_*"),
                msg: format!("does not match {p:?}"),
            });
        }
        Ok(w)
    }
}

/// Per-sequence state: the last `ngram_size − 1` tokens and the conv history.
#[derive(Clone, Debug)]
pub struct EngramState {
    /// Predecessors, most recent first; `None` before the sequence start.
    pub prev: Vec<Option<u32>>,
    /// `[channel][history]`, oldest first.
    pub conv: Vec<f32>,
}

impl EngramState {
    pub fn new(p: &EngramParams) -> Self {
        Self {
            prev: vec![None; p.ngram_size - 1],
            conv: vec![0.0; p.width() * p.history()],
        }
    }
}

/// Table rows of token `tok` with predecessors `prev` (most recent first, `None` if missing).
pub fn hash_rows(p: &EngramParams, tok: u32, prev: &[Option<u32>]) -> Vec<u32> {
    let mut ctx = vec![tok as u64; p.ngram_size];
    let mut cut = false;
    for s in 1..p.ngram_size {
        let t = if cut { None } else { prev[s - 1] };
        cut = cut || t.is_none_or(|t| t == p.eos);
        ctx[s] = if cut { p.eos } else { t.unwrap() } as u64;
    }
    let mut rows = Vec::with_capacity(p.n_heads());
    for n in 2..=p.ngram_size {
        let mut mixed = ctx[0].wrapping_mul(p.multipliers[0]);
        for j in 1..n {
            mixed ^= ctx[j].wrapping_mul(p.multipliers[j]);
        }
        for g in 0..p.heads_per_ngram {
            let h = (n - 2) * p.heads_per_ngram + g;
            rows.push((mixed % p.vocab_sizes[h] as u64) as u32 + p.offsets[h]);
        }
    }
    rows
}

/// Concatenated table rows: `rows.len() × head_dim`.
pub fn gather(w: &EngramWeights, rows: &[u32], emb: &mut [f32]) -> Result<(), WeightError> {
    let hd = w.table.cols;
    for (r, out) in rows.iter().zip(emb.chunks_mut(hd)) {
        w.table.row(*r as usize, out)?;
    }
    Ok(())
}

/// Per-stream gates from the raw key (`count × n_embd`) and the residual.
pub fn gates(p: &EngramParams, w: &EngramWeights, key: &[f32], res: &[f32]) -> Vec<f32> {
    let n = p.n_embd;
    let (mut kn, mut qn) = (vec![0.0; n], vec![0.0; n]);
    (0..p.count)
        .map(|s| {
            let r = s * n..(s + 1) * n;
            rms_norm(
                &key[r.clone()],
                Some(&w.norm_key[r.clone()]),
                p.eps,
                &mut kn,
            );
            rms_norm(&res[r.clone()], Some(&w.norm_query[r]), p.eps, &mut qn);
            // ggml_sum_rows accumulates in double.
            let dot = kn.iter().zip(&qn).map(|(a, b)| (a * b) as f64).sum::<f64>() as f32;
            let x = dot * (1.0 / (n as f32).sqrt());
            let mag = x.abs().max(1e-6).sqrt();
            let sgn = if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            };
            sigmoid(sgn * mag)
        })
        .collect()
}

/// One step of the dilated causal conv + SiLU: `x` (`width`) in, `out` (`width`), history updated.
pub fn conv_step(p: &EngramParams, conv1d: &[f32], hist: &mut [f32], x: &[f32], out: &mut [f32]) {
    let (k, h, dil) = (p.conv_kernel, p.history(), p.ngram_size);
    for c in 0..x.len() {
        let hc = &mut hist[c * h..(c + 1) * h];
        let w = &conv1d[c * k..(c + 1) * k];
        // tap j reads the input (k − 1 − j)·dil steps back; the last tap is the current one
        let mut acc = 0.0f64;
        for (j, &wj) in w.iter().enumerate() {
            let back = (k - 1 - j) * dil;
            let v = if back == 0 { x[c] } else { hc[h - back] };
            acc += (wj * v) as f64;
        }
        out[c] = silu(acc as f32);
        if h > 0 {
            hc.copy_within(1.., 0);
            hc[h - 1] = x[c];
        }
    }
}

/// Adds the Engram of token `tok` to the residual `res` (`count × n_embd`), advancing `state`.
pub fn forward_token(
    p: &EngramParams,
    w: &EngramWeights,
    tok: u32,
    state: &mut EngramState,
    res: &mut [f32],
) -> Result<(), WeightError> {
    let rows = hash_rows(p, tok, &state.prev);
    state.prev.rotate_right(1);
    if let Some(first) = state.prev.first_mut() {
        *first = Some(tok);
    }
    let mut emb = vec![0.0; p.n_heads() * p.head_dim];
    gather(w, &rows, &mut emb)?;
    let mut key = vec![0.0; p.width()];
    w.key.matvec(&emb, &mut key)?;
    let mut value = vec![0.0; p.n_embd];
    w.value.matvec(&emb, &mut value)?;
    let g = gates(p, w, &key, res);

    let n = p.n_embd;
    let mut gated = vec![0.0; p.width()];
    for (s, chunk) in gated.chunks_mut(n).enumerate() {
        for (o, &v) in chunk.iter_mut().zip(&value) {
            *o = v * g[s];
        }
    }
    let mut normed = vec![0.0; p.width()];
    for s in 0..p.count {
        let r = s * n..(s + 1) * n;
        rms_norm(
            &gated[r.clone()],
            Some(&w.norm_conv[r.clone()]),
            p.eps,
            &mut normed[r],
        );
    }
    let mut conv = vec![0.0; p.width()];
    if super::ggml_round::enabled()
        && let Some(r) = super::ggml_round::for_weight(w.conv1d_ty, &normed)
    {
        normed = r;
    }
    conv_step(p, &w.conv1d, &mut state.conv, &normed, &mut conv);
    for ((r, &a), &b) in res.iter_mut().zip(&gated).zip(&conv) {
        *r += a + b;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> EngramParams {
        EngramParams {
            n_embd: 1,
            count: 1,
            eps: 1e-6,
            ngram_size: 3,
            heads_per_ngram: 2,
            head_dim: 1,
            conv_kernel: 3,
            eos: 9,
            multipliers: vec![3, 5, 7],
            offsets: vec![0, 100, 200, 300],
            vocab_sizes: vec![97, 89, 83, 79],
        }
    }

    #[test]
    fn hash_and_eos_cut() {
        let p = params();
        // full window [4, 2, 1]: bigram 4·3 ^ 2·5 = 12 ^ 10 = 6, trigram 6 ^ 7 = 1
        assert_eq!(hash_rows(&p, 4, &[Some(2), Some(1)]), [6, 106, 201, 301]);
        // EOS predecessor cuts the rest: window [4, 9, 9]
        let b = (12u64 ^ 45) as u32;
        let t = (12u64 ^ 45 ^ 63) as u32;
        let want = [b % 97, b % 89 + 100, t % 83 + 200, t % 79 + 300];
        assert_eq!(hash_rows(&p, 4, &[Some(9), Some(1)]), want);
        // missing predecessors read as EOS
        assert_eq!(hash_rows(&p, 4, &[None, None]), want);
        // the token's own EOS does not cut: window [9, 2, 1]
        let b = (27u64 ^ 10) as u32;
        assert_eq!(hash_rows(&p, 9, &[Some(2), Some(1)])[0], b % 97);
    }

    #[test]
    fn dilated_conv_reads_every_ngram_size_steps() {
        let p = params();
        // taps [1, 10, 100] read t − 6, t − 3 and t (dilation 3); zeros before the start
        let w = [1.0, 10.0, 100.0];
        let mut hist = vec![0.0; p.history()];
        let mut out = [0.0];
        let mut seen = Vec::new();
        for t in 0..10 {
            let x = (t + 1) as f32 * 0.01;
            conv_step(&p, &w, &mut hist, &[x], &mut out);
            seen.push(x);
            let at = |back: usize| if t >= back { seen[t - back] } else { 0.0 };
            let want = silu(at(6) + 10.0 * at(3) + 100.0 * at(0));
            assert!((out[0] - want).abs() < 1e-6, "t={t}");
        }
    }
}
