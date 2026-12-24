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

    /// `tokens` tokens of a GDP layer from the input projections to the input of the output
    /// one, updating both states.
    fn gdp(
        &self,
        dims: &GdpDims,
        b: &GdpBuffers<'_, Self::Buf>,
        tokens: usize,
    ) -> Result<(), Self::Error>;
    /// The indexer's score of every one of `cells` keys for one query.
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
    /// Multi-query attention of one token over `cells` (`ids` holds them on the device).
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
}
