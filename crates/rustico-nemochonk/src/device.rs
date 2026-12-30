//! What a backend gives the NemoChonk forward: buffers and the operations on them. Every
//! operation may return once enqueued, in order; [`NemoDevice::buf_read_at`] and
//! [`NemoDevice::wait`] see all that came before.

use rustico_cpu::reference::nemochonk::GdpDims;
use rustico_gguf::GgmlType;

/// The buffers of a GDP layer call, all f32 but the weights the backend converts itself.
pub struct GdpBuffers<'a, B> {
    pub q: &'a B,
    pub k: &'a B,
    pub v: &'a B,
    pub alpha: &'a B,
    pub beta: &'a B,
    pub gate: &'a B,
    pub conv: &'a B,
    pub dt: &'a B,
    pub a: &'a B,
    pub norm: &'a B,
    /// The last `kernel − 1` inputs of every channel, zero at the start of a sequence.
    pub conv_state: &'a B,
    /// `groups × state × state`, zero at the start of a sequence.
    pub ssm: &'a B,
    /// [`gdp_scratch_len`] values.
    pub scratch: &'a B,
    /// `tokens × groups × value`.
    pub out: &'a B,
}

/// f32 values of scratch a GDP call of `tokens` needs.
pub fn gdp_scratch_len(d: &GdpDims, tokens: usize) -> usize {
    tokens * (d.channels() + d.groups * d.value)
}

pub trait NemoDevice {
    type Buf;
    type Error: std::error::Error + Send + Sync + 'static;

    /// A request that does not fit the model or the buffers.
    fn shape_error(what: String) -> Self::Error;

    fn alloc(&self, bytes: usize) -> Result<Self::Buf, Self::Error>;
    fn buf_len(&self, b: &Self::Buf) -> usize;
    fn zero(&self, b: &Self::Buf) -> Result<(), Self::Error>;
    fn buf_write_at(&self, b: &Self::Buf, offset: usize, data: &[u8]) -> Result<(), Self::Error>;
    /// Like [`Self::buf_write_at`] at 0, without waiting.
    fn buf_write_async(&self, b: &Self::Buf, data: &[u8]) -> Result<(), Self::Error>;
    /// Like [`Self::buf_write_at`], without waiting on the backends that can.
    fn buf_write_at_async(
        &self,
        b: &Self::Buf,
        offset: usize,
        data: &[u8],
    ) -> Result<(), Self::Error> {
        self.buf_write_at(b, offset, data)
    }
    fn buf_read_at(&self, b: &Self::Buf, offset: usize, out: &mut [u8]) -> Result<(), Self::Error>;
    fn copy(
        &self,
        src: &Self::Buf,
        src_offset: usize,
        dst: &Self::Buf,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<(), Self::Error>;
    fn wait(&self) -> Result<(), Self::Error>;
    /// Starts what is enqueued without waiting, on backends that would otherwise hold it until
    /// the next wait: the host has its own work to do meanwhile.
    fn kick(&self) -> Result<(), Self::Error> {
        Ok(())
    }
    /// Hint that `x` (`rows × cols` f32) will be multiplied by several matrices in a row, so the
    /// backend may keep its quantized form until [`Self::release_input`].
    fn keep_input(&self, _x: &Self::Buf, _rows: usize, _cols: usize) {}
    fn release_input(&self) {}

    /// Whether [`Self::matvec`] takes weights of this type.
    fn weight_type_supported(&self, ty: GgmlType) -> bool;
    /// `y[t] = W x[t]` for `tokens` rows of `x`; `w` holds `rows × cols` in `ty`.
    #[allow(clippy::too_many_arguments)]
    fn matvec(
        &self,
        ty: GgmlType,
        w: &Self::Buf,
        x: &Self::Buf,
        y: &Self::Buf,
        rows: usize,
        cols: usize,
        tokens: usize,
    ) -> Result<(), Self::Error>;
    /// Optional load-time repack of a 2D weight matrix (`rows × cols`) into a faster device
    /// representation (e.g. XMX/DPAS VNNI int8 + per-row scale). Returns `Ok(None)` to keep `raw`.
    #[allow(clippy::type_complexity)]
    fn repack_matrix(
        &self,
        _ty: GgmlType,
        _raw: &Self::Buf,
        _rows: usize,
        _cols: usize,
    ) -> Result<Option<(Self::Buf, Self::Buf)>, Self::Error> {
        Ok(None)
    }
    /// `y[t] = W x[t]` on a matrix returned by [`Self::repack_matrix`].
    #[allow(clippy::too_many_arguments)]
    fn matvec_repacked(
        &self,
        _w: &Self::Buf,
        _scale: &Self::Buf,
        _x: &Self::Buf,
        _y: &Self::Buf,
        _rows: usize,
        _cols: usize,
        _tokens: usize,
    ) -> Result<(), Self::Error> {
        Err(Self::shape_error("repacked matvec not supported".into()))
    }
    /// RMS norm of `tokens` rows of `n` values, times `weight` (n values).
    fn rms_norm(
        &self,
        x: &Self::Buf,
        weight: &Self::Buf,
        y: &Self::Buf,
        tokens: usize,
        n: usize,
        eps: f32,
    ) -> Result<(), Self::Error>;
    /// `streams[i] = x[i / ns]` for `i < n · ns`.
    fn stream_init(
        &self,
        x: &Self::Buf,
        streams: &Self::Buf,
        n: usize,
        ns: usize,
    ) -> Result<(), Self::Error>;
    /// `x[i] = Σ_s streams[i ns + s] · w[s]` for `i < n`.
    fn stream_read(
        &self,
        streams: &Self::Buf,
        w: &Self::Buf,
        x: &Self::Buf,
        n: usize,
        ns: usize,
    ) -> Result<(), Self::Error>;
    /// Fused [`Self::stream_read`] + [`Self::rms_norm`]. Default runs the two operations via `sum`.
    #[allow(clippy::too_many_arguments)]
    fn stream_read_rms_norm(
        &self,
        streams: &Self::Buf,
        w: &Self::Buf,
        norm: &Self::Buf,
        sum: &Self::Buf,
        y: &Self::Buf,
        tokens: usize,
        n: usize,
        ns: usize,
        eps: f32,
    ) -> Result<(), Self::Error> {
        self.stream_read(streams, w, sum, tokens * n, ns)?;
        self.rms_norm(sum, norm, y, tokens, n, eps)
    }

    /// Applies activation steering in-place to interleaved `streams` (`[t, n_embd, ns]`):
    /// - `mode == 0` (Add): `streams[tok, e, s] += scale * dir[e]`
    /// - `mode == 1` (Project): for each `(tok, s)`, `streams[tok, :, s] -= scale * (streams[tok, :, s] · dir) * dir`
    #[allow(clippy::too_many_arguments)]
    fn steer_streams(
        &self,
        streams: &Self::Buf,
        dir: &Self::Buf,
        scale: f32,
        mode: u32,
        t: usize,
        n_embd: usize,
        ns: usize,
    ) -> Result<(), Self::Error> {
        if scale == 0.0 || t == 0 || n_embd == 0 || ns == 0 {
            return Ok(());
        }
        let mut d_bytes = vec![0u8; 4 * n_embd];
        self.buf_read_at(dir, 0, &mut d_bytes)?;
        let d: Vec<f32> = d_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let total = t * n_embd * ns;
        let mut s_bytes = vec![0u8; 4 * total];
        self.buf_read_at(streams, 0, &mut s_bytes)?;
        let mut s: Vec<f32> = s_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if mode == 0 {
            for tok in 0..t {
                let base = tok * n_embd * ns;
                for (e, &dv) in d.iter().enumerate() {
                    let delta = scale * dv;
                    for st in 0..ns {
                        s[base + e * ns + st] += delta;
                    }
                }
            }
        } else {
            for tok in 0..t {
                let base = tok * n_embd * ns;
                for st in 0..ns {
                    let mut dot = 0.0f32;
                    for (e, &dv) in d.iter().enumerate() {
                        dot += s[base + e * ns + st] * dv;
                    }
                    let k = scale * dot;
                    for (e, &dv) in d.iter().enumerate() {
                        s[base + e * ns + st] -= k * dv;
                    }
                }
            }
        }
        for (dst, &v) in s_bytes.chunks_exact_mut(4).zip(&s) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        self.buf_write_at(streams, 0, &s_bytes)
    }
    /// The streams of every value mixed by `mix`, plus `write[s] · update[i]`.
    fn stream_write(
        &self,
        streams: &Self::Buf,
        mix: &Self::Buf,
        write: &Self::Buf,
        update: &Self::Buf,
        n: usize,
        ns: usize,
    ) -> Result<(), Self::Error>;
    /// ReLU, soft-clamped at `limit` (none if 0), squared, in place.
    fn relu_sqr(&self, x: &Self::Buf, n: usize, limit: f32) -> Result<(), Self::Error>;
    /// LayerNorm with weight and bias of `rows` rows of `n` values.
    #[allow(clippy::too_many_arguments)]
    fn layer_norm(
        &self,
        x: &Self::Buf,
        weight: &Self::Buf,
        bias: &Self::Buf,
        y: &Self::Buf,
        n: usize,
        rows: usize,
        eps: f32,
    ) -> Result<(), Self::Error>;
    fn add(&self, a: &Self::Buf, b: &Self::Buf, y: &Self::Buf, n: usize)
    -> Result<(), Self::Error>;
    /// Fused [`Self::add`] + [`Self::stream_write`]. Default runs the two operations via `y`.
    #[allow(clippy::too_many_arguments)]
    fn add_stream_write(
        &self,
        streams: &Self::Buf,
        mix: &Self::Buf,
        write: &Self::Buf,
        a: &Self::Buf,
        b: &Self::Buf,
        y: &Self::Buf,
        n: usize,
        ns: usize,
    ) -> Result<(), Self::Error> {
        self.add(a, b, y, n)?;
        self.stream_write(streams, mix, write, y, n, ns)
    }

    /// `tokens` tokens of a GDP layer from the input projections to the input of the output
    /// one, updating both states.
    fn gdp(
        &self,
        dims: &GdpDims,
        b: &GdpBuffers<'_, Self::Buf>,
        tokens: usize,
    ) -> Result<(), Self::Error>;
    /// Whether this backend supports storing K/V rows in `ty` (`F32`, `F16`, `Q8_0`).
    fn kv_type_supported(&self, ty: GgmlType) -> bool {
        ty == GgmlType::F32
    }
    /// Stores `rows` f32 vectors of `dim` elements from `src` into `dst` starting at row `pos`,
    /// converting to `ty`.
    fn kv_store(
        &self,
        src: &Self::Buf,
        dst: &Self::Buf,
        pos: usize,
        rows: usize,
        dim: usize,
        ty: GgmlType,
    ) -> Result<(), Self::Error> {
        if ty == GgmlType::F32 {
            self.copy(src, 0, dst, 4 * pos * dim, 4 * rows * dim)
        } else {
            Err(Self::shape_error(format!(
                "KV cache type {ty:?} not supported by this backend"
            )))
        }
    }
    /// The indexer's score of every one of `cells` keys for one query (f32 index).
    #[allow(clippy::too_many_arguments)]
    fn indexer_scores(
        &self,
        q: &Self::Buf,
        weights: &Self::Buf,
        index: &Self::Buf,
        score: &Self::Buf,
        heads: usize,
        dim: usize,
        cells: usize,
    ) -> Result<(), Self::Error>;
    /// Like [`Self::indexer_scores`] with indexer keys stored in `index_ty` (`F32` or `F16`).
    #[allow(clippy::too_many_arguments)]
    fn indexer_scores_kv(
        &self,
        q: &Self::Buf,
        weights: &Self::Buf,
        index: &Self::Buf,
        score: &Self::Buf,
        heads: usize,
        dim: usize,
        cells: usize,
        index_ty: GgmlType,
    ) -> Result<(), Self::Error> {
        if index_ty == GgmlType::F32 {
            self.indexer_scores(q, weights, index, score, heads, dim, cells)
        } else {
            Err(Self::shape_error(format!(
                "indexer KV type {index_ty:?} not supported by this backend"
            )))
        }
    }
    /// Batched [`Self::indexer_scores_kv`] for `t` tokens starting at `pos` (reading `q`/`weights`
    /// from `tok_offset`): writes `t × (pos + t)` f32 scores into `score`. Returns `Ok(false)` when
    /// unsupported (caller falls back to per-token calls).
    #[allow(clippy::too_many_arguments)]
    fn indexer_scores_kv_batch(
        &self,
        _q: &Self::Buf,
        _weights: &Self::Buf,
        _tok_offset: usize,
        _index: &Self::Buf,
        _score: &Self::Buf,
        _heads: usize,
        _dim: usize,
        _pos: usize,
        _t: usize,
        _index_ty: GgmlType,
    ) -> Result<bool, Self::Error> {
        Ok(false)
    }
    /// Multi-query attention of one token over `cells` (`ids` holds them on the device, f32 KV).
    #[allow(clippy::too_many_arguments)]
    fn mqa_attend(
        &self,
        q: &Self::Buf,
        keys: &Self::Buf,
        values: &Self::Buf,
        cells: &[u32],
        ids: &Self::Buf,
        scratch: &Self::Buf,
        out: &Self::Buf,
        heads: usize,
        dim: usize,
    ) -> Result<(), Self::Error>;
    /// Like [`Self::mqa_attend`] with `keys` in `k_ty`, `values` in `v_ty`, and `cells = None`
    /// meaning dense `0..n` (no ids upload needed).
    #[allow(clippy::too_many_arguments)]
    fn mqa_attend_kv(
        &self,
        q: &Self::Buf,
        keys: &Self::Buf,
        values: &Self::Buf,
        cells: Option<&[u32]>,
        n: usize,
        ids: &Self::Buf,
        scratch: &Self::Buf,
        out: &Self::Buf,
        heads: usize,
        dim: usize,
        k_ty: GgmlType,
        v_ty: GgmlType,
    ) -> Result<(), Self::Error> {
        if k_ty == GgmlType::F32 && v_ty == GgmlType::F32 {
            match cells {
                Some(c) => self.mqa_attend(q, keys, values, c, ids, scratch, out, heads, dim),
                None => {
                    let dense: Vec<u32> = (0..n as u32).collect();
                    self.mqa_attend(q, keys, values, &dense, ids, scratch, out, heads, dim)
                }
            }
        } else {
            Err(Self::shape_error(format!(
                "KV cache types {k_ty:?}/{v_ty:?} not supported by this backend"
            )))
        }
    }
    /// Batched MQA attention for `t` consecutive tokens starting at `pos` (reading `q` and writing
    /// `out` at `tok_offset`). Returns `Ok(false)` when unsupported.
    #[allow(clippy::too_many_arguments)]
    fn mqa_attend_prefill_kv(
        &self,
        _q: &Self::Buf,
        _tok_offset: usize,
        _keys: &Self::Buf,
        _values: &Self::Buf,
        _cells: Option<&[u32]>,
        _pos: usize,
        _t: usize,
        _n: usize,
        _ids: &Self::Buf,
        _scratch: &Self::Buf,
        _out: &Self::Buf,
        _heads: usize,
        _dim: usize,
        _k_ty: GgmlType,
        _v_ty: GgmlType,
    ) -> Result<bool, Self::Error> {
        Ok(false)
    }
    /// Scratch bytes [`Self::mxfp4_experts`] needs for `n` pairs over `tokens` vectors.
    fn mxfp4_scratch_bytes(&self, latent: usize, hidden: usize, n: usize, tokens: usize) -> usize;
    /// `out[p] = down_e · relu²(up_e · x[t])` for every `(e, t) = pairs[p]`, both MXFP4.
    /// `pair_buf` holds 8 bytes a pair.
    #[allow(clippy::too_many_arguments)]
    fn mxfp4_experts(
        &self,
        up: &Self::Buf,
        down: &Self::Buf,
        latent: usize,
        hidden: usize,
        pairs: &[(u32, u32)],
        tokens: usize,
        x: &Self::Buf,
        out: &Self::Buf,
        pair_buf: &Self::Buf,
        scratch: &Self::Buf,
        limit: f32,
    ) -> Result<(), Self::Error>;
    /// Adds the weighted outputs of the device's experts into `latent` (`tokens × dim`), which
    /// already holds the host's experts' weighted sum. `starts` has `tokens + 1` offsets into
    /// `experts_out` and `weights`. Returns `Ok(false)` when unsupported (caller falls back to
    /// reading `experts_out` back to the host).
    #[allow(clippy::too_many_arguments)]
    fn combine_experts(
        &self,
        _experts_out: &Self::Buf,
        _starts: &[u32],
        _weights: &[f32],
        _meta: &Self::Buf,
        _latent: &Self::Buf,
        _tokens: usize,
        _dim: usize,
    ) -> Result<bool, Self::Error> {
        Ok(false)
    }
    /// Index of the largest value of a single `cols`-element f32 row on the device (ties to the
    /// lower index), without downloading the row. `Ok(None)` when unsupported.
    fn argmax_row(
        &self,
        _x: &Self::Buf,
        _cols: usize,
        _scratch: &Self::Buf,
    ) -> Result<Option<u32>, Self::Error> {
        Ok(None)
    }
    /// Argmax of each of `rows` consecutive `cols`-element f32 rows on the device, writing the
    /// winning column indices into `out[..rows]`. Returns `Ok(false)` when unsupported.
    fn argmax_rows(
        &self,
        _x: &Self::Buf,
        _cols: usize,
        _rows: usize,
        _scratch: &Self::Buf,
        _out: &mut [u32],
    ) -> Result<bool, Self::Error> {
        Ok(false)
    }
}
