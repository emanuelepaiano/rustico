//! The production graph of `qwen4exp`, generic over the [`Backend`] (ADR-002).
//!
//! Port of the main graph of `llama_model_qwen4exp::graph` (llama.cpp `src/models/qwen4exp.cpp`,
//! MIT, commit 5c28615b8), in the same order as the M2 reference (`rustico_cpu::reference::model`):
//! the residual starts as `count` copies of the token embedding; each main layer runs Engram (on
//! its layer), the attention mixer, Gated DeltaNet or sparse attention, combine, the FFN mixer,
//! MoE, combine; the final mixer gives the normalized output and `output` the logits.
//!
//! A forward pass takes a batch of consecutive tokens of one sequence: every token goes through
//! layer 0, then layer 1, and so on.

use rustico_backend::blocks::{EngramParams, MtpViews, QsaDims};
use rustico_backend::{AttentionMark, Backend, EngramMark, ViewError};
use rustico_gguf::GgufModel;

use super::media::{self, Media};
use super::{Dims, MixerViews, ModelViews, load_mtp};
use crate::ModelConfig;

#[derive(Debug, thiserror::Error)]
pub enum GraphError<E: std::error::Error + 'static> {
    #[error("backend: {0}")]
    Backend(#[source] E),
    #[error(transparent)]
    View(#[from] ViewError),
    #[error("{0}")]
    Usage(String),
}

/// Which logits a forward pass returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Logits {
    /// None (e.g. a prompt batch whose positions are not scored).
    None,
    /// The last token's (`n_vocab`).
    Last,
    /// Every token's (`n × n_vocab`).
    All,
    /// Not logits: the last token's final hidden state (`n_embd`), what the output matrix reads.
    Hidden,
    /// The index of the largest logit of every token (`n` values, ids as f32: exact below 2^24),
    /// selected on the device, ties to the lower id: what a greedy verification needs, without
    /// downloading `n × n_vocab` logits.
    Argmax,
}

enum Mixer<'m, B: Backend + 'm> {
    Recurrent(B::DeltaNet<'m>),
    Sparse(QsaDims, B::Attention<'m>),
}

struct Layer<'m, B: Backend + 'm> {
    attn_mix: B::HcMix<'m>,
    mixer: Mixer<'m, B>,
    ffn_mix: B::HcMix<'m>,
    ffn: B::Moe<'m>,
}

/// The model's weights prepared by the backend `B`.
pub struct Model<'m, B: Backend + 'm> {
    pub dims: Dims,
    backend: B,
    tok_embd: B::Embedding<'m>,
    layers: Vec<Layer<'m, B>>,
    engram: Option<(usize, EngramParams, B::Engram<'m>)>,
    head_mix: B::HcMix<'m>,
    output: B::Matrix<'m>,
    mtp: Option<Mtp<'m, B>>,
    steer_dirs: Vec<Option<B::Buffer>>,
    steer_scale: f32,
    steer_mode: u32,
    capturing: std::sync::atomic::AtomicBool,
    capture_last: std::sync::Mutex<Option<Vec<Vec<f32>>>>,
}

/// The MTP block (`blk.{n_layer}`): a draft head taking a token and the main model's residual.
struct Mtp<'m, B: Backend + 'm> {
    dims: QsaDims,
    enorm: B::Vector<'m>,
    hnorm: B::Vector<'m>,
    eh_proj: B::Matrix<'m>,
    attn_mix: B::HcMix<'m>,
    attn: B::Attention<'m>,
    ffn_mix: B::HcMix<'m>,
    ffn: B::Moe<'m>,
    head_mix: B::HcMix<'m>,
}

/// Most tokens the MTP block processes per chunk; longer passes are fed in consecutive chunks so
/// MTP's attention cache sees the full prompt history.
pub const MTP_BATCH: usize = 64;

/// Per-sequence state of the MTP block: its own attention cache and the main model's residual
/// at the last position it has seen.
pub struct MtpState<B: Backend> {
    attn: B::AttentionState,
    zero: AttentionMark,
    /// `count × n_embd`: the residual `h` that goes with the next token.
    h_prev: B::Buffer,
    /// Rows committed in `attn` so `mtp_draft` can rewind via `truncate_attention` (0 D2H/H2D).
    attn_len: usize,
    /// True once at least one token has run so `h_prev` holds a real residual (no garbage
    /// `(x_0, zeros)` entry is written to MTP's attention cache at position 0).
    has_prev: bool,
    /// When `mtp_draft` keeps step 0's KV row at `attn_len` (computed from `(last, h_prev)`),
    /// remembers `last` so the following `mtp_advance(&[last, ...])` can skip re-running row 0.
    cached_last: Option<u32>,
}

/// Buffers of the MTP block (at most [`MTP_BATCH`] tokens).
struct MtpWs<B: Backend> {
    e: B::Buffer,
    en: B::Buffer,
    hin: B::Buffer,
    hn: B::Buffer,
    cat: B::Buffer,
    r: B::Buffer,
    inject: B::Buffer,
    x: B::Buffer,
    y: B::Buffer,
    host: Vec<f32>,
}

enum LayerState<B: Backend> {
    Recurrent(B::DeltaNetState),
    Sparse(B::AttentionState),
}

/// The state of one sequence.
pub struct State<B: Backend> {
    layers: Vec<LayerState<B>>,
    engram: Option<B::EngramState>,
    /// Tokens processed so far.
    pub pos: usize,
    /// Speculation: the state before a verification pass (see [`Model::spec_begin`]).
    spec: Option<Spec<B>>,
    /// The MTP block's state, with [`Model::load_mtp`].
    mtp: Option<MtpState<B>>,
    /// Images of the sequence, by row (see [`Media`]).
    media: Vec<Media>,
    /// A block drafter's memory of this sequence (opaque here; made by the drafter).
    pub drafter: Option<Box<dyn std::any::Any + Send>>,
}

impl<B: Backend> State<B> {
    /// Registers an image whose placeholder tokens are the rows `media.start ..` of the sequence;
    /// it must come after the rows run so far and after the previous image.
    pub fn push_media(&mut self, media: Media) -> Result<(), String> {
        if media.gh == 0 || media.gw == 0 {
            return Err("image without tokens".into());
        }
        if media.start < self.pos || self.media.last().is_some_and(|m| media.start < m.end()) {
            return Err(format!(
                "image at row {} overlaps rows already run ({}) or the previous image",
                media.start, self.pos
            ));
        }
        self.media.push(media);
        Ok(())
    }

    /// Forgets the images (a new sequence in the same state).
    pub fn clear_media(&mut self) {
        self.media.clear();
    }

    pub fn has_media(&self) -> bool {
        !self.media.is_empty()
    }
}

/// What [`Model::spec_begin`] keeps to go back: copies of the DeltaNet states made in the
/// backend's memory (reused from one verification to the next) and the light marks of the
/// attention layers and of Engram.
struct Spec<B: Backend> {
    /// One per layer: the copy of a recurrent layer's state (`None` for attention layers).
    shadow: Vec<Option<B::DeltaNetState>>,
    marks: Vec<Option<AttentionMark>>,
    engram: Option<EngramMark>,
    pos: usize,
    /// Whether the copy is current (a begin without a commit or rollback since).
    armed: bool,
    /// Tokens of the last verification pass whose per-position states were kept (0: none).
    snap_n: usize,
}

enum LayerMark {
    Recurrent(Vec<f32>),
    Sparse(AttentionMark),
}

/// A sequence at one position, in host memory: [`Model::rewind`] brings the state back to it.
///
/// It holds the recurrent states (DeltaNet, Engram) whole and, for the attention layers, only the
/// cache length and the raw indexer keys of the incomplete block (the K/V rows are append-only).
/// So it is valid for the sequence it was taken from as long as that sequence has not been
/// rewound to before it since.
pub struct Checkpoint {
    layers: Vec<LayerMark>,
    engram: Option<EngramMark>,
    /// Tokens processed at the checkpoint.
    pub pos: usize,
}

impl Checkpoint {
    /// The checkpoint as bytes (little endian), for the disk cache and slot files.
    pub fn to_bytes(&self) -> Vec<u8> {
        fn f32s(out: &mut Vec<u8>, v: &[f32]) {
            out.extend((v.len() as u64).to_le_bytes());
            out.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        }
        let mut out = vec![1u8]; // format version
        out.extend((self.pos as u64).to_le_bytes());
        out.extend((self.layers.len() as u32).to_le_bytes());
        for l in &self.layers {
            match l {
                LayerMark::Recurrent(v) => {
                    out.push(0);
                    f32s(&mut out, v);
                }
                LayerMark::Sparse(m) => {
                    out.push(1);
                    out.extend((m.len as u64).to_le_bytes());
                    f32s(&mut out, &m.raw);
                }
            }
        }
        match &self.engram {
            None => out.push(0),
            Some(e) => {
                out.push(1);
                out.extend((e.prev.len() as u32).to_le_bytes());
                for p in &e.prev {
                    out.push(p.is_some() as u8);
                    out.extend(p.unwrap_or(0).to_le_bytes());
                }
                f32s(&mut out, &e.conv);
            }
        }
        out
    }

    /// Inverse of [`Self::to_bytes`]; `None` for anything malformed.
    pub fn from_bytes(data: &[u8]) -> Option<Self> {
        struct R<'a>(&'a [u8]);
        impl R<'_> {
            fn take(&mut self, n: usize) -> Option<&[u8]> {
                let (a, b) = self.0.split_at_checked(n)?;
                self.0 = b;
                Some(a)
            }
            fn u8(&mut self) -> Option<u8> {
                Some(self.take(1)?[0])
            }
            fn u32(&mut self) -> Option<u32> {
                Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
            }
            fn u64(&mut self) -> Option<u64> {
                Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
            }
            fn f32s(&mut self) -> Option<Vec<f32>> {
                let n = usize::try_from(self.u64()?).ok()?;
                let b = self.take(n.checked_mul(4)?)?;
                Some(
                    b.chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect(),
                )
            }
        }
        let mut r = R(data);
        if r.u8()? != 1 {
            return None;
        }
        let pos = usize::try_from(r.u64()?).ok()?;
        let n = r.u32()? as usize;
        let mut layers = Vec::with_capacity(n.min(4096));
        for _ in 0..n {
            layers.push(match r.u8()? {
                0 => LayerMark::Recurrent(r.f32s()?),
                1 => {
                    let len = usize::try_from(r.u64()?).ok()?;
                    LayerMark::Sparse(AttentionMark {
                        len,
                        raw: r.f32s()?,
                    })
                }
                _ => return None,
            });
        }
        let engram = match r.u8()? {
            0 => None,
            1 => {
                let n = r.u32()? as usize;
                let mut prev = Vec::with_capacity(n.min(1024));
                for _ in 0..n {
                    let some = r.u8()? != 0;
                    let t = r.u32()?;
                    prev.push(some.then_some(t));
                }
                Some(EngramMark {
                    prev,
                    conv: r.f32s()?,
                })
            }
            _ => return None,
        };
        r.0.is_empty().then_some(Self {
            layers,
            engram,
            pos,
        })
    }

    /// Host bytes held (mostly the DeltaNet states).
    pub fn bytes(&self) -> usize {
        let l: usize = self
            .layers
            .iter()
            .map(|l| match l {
                LayerMark::Recurrent(v) => v.len(),
                LayerMark::Sparse(m) => m.raw.len(),
            })
            .sum();
        4 * (l + self.engram.as_ref().map_or(0, |e| e.conv.len()))
    }
}

/// Activation buffers for batches of at most `max_batch` tokens, allocated once.
/// Rows of logits computed per output-head product.
pub const LOGIT_ROWS: usize = 32;

/// Maximum sub-chunk tokens for non-MoE ops (DeltaNet, sparse attention, HC, Engram) during
/// layer-major prefill (`K2.4`): keeps mixer VRAM scratch bounded (~90 MiB) while MoE processes
/// the full super-chunk (up to 8192 tokens) in a single pass so routed experts stream once.
pub const LAYER_MAJOR_SUB: usize = 1024;

pub struct Workspace<B: Backend> {
    max_batch: usize,
    x: B::Buffer,
    y: B::Buffer,
    res: B::Buffer,
    inject: B::Buffer,
    last: B::Buffer,
    logits: B::Buffer,
    /// One sequence's rows of x / y / res for [`Model::forward_multi`], made at its first use.
    seq: Option<[B::Buffer; 3]>,
    mtp: Option<MtpWs<B>>,
    /// Set by [`Model::forward_layer_major`] when it already advanced the MTP attention cache
    /// from its temporary full-sequence residual buffer, so a trailing [`Model::mtp_advance`]
    /// call becomes a no-op.
    mtp_advanced: bool,
    /// Feature taps for a block drafter ([`Model::enable_taps`]); `None`: no cost at all.
    taps: Option<Taps<B>>,
}

/// The block inputs of some layers, captured by [`Model::forward`] for a drafter.
struct Taps<B: Backend> {
    /// Per main layer: the feature it captures at its attention input, if any.
    at: Vec<Option<usize>>,
    /// Per feature: the rows of the last forward pass (`max_batch × n_embd`).
    bufs: Vec<B::Buffer>,
    /// Rows the last forward pass wrote (0: none since the taps were enabled, or a pass of
    /// several sequences, which does not capture).
    rows: usize,
}

impl<B: Backend> Workspace<B> {
    pub fn max_batch(&self) -> usize {
        self.max_batch
    }
}

impl<'m, B: Backend + 'm> Model<'m, B> {
    /// Loads the views of `m` (checking names and shapes) and prepares them on `backend`.
    pub fn load(
        backend: B,
        m: &'m GgufModel,
        c: &ModelConfig,
    ) -> Result<Self, GraphError<B::Error>> {
        Self::new(backend, &super::load(m, c)?)
    }

    pub fn new(backend: B, v: &ModelViews<'m>) -> Result<Self, GraphError<B::Error>> {
        let b = &backend;
        let d = &v.dims;
        let be = GraphError::Backend;
        let mut layers = Vec::with_capacity(v.layers.len());
        for l in &v.layers {
            let mixer = match &l.mixer {
                MixerViews::Recurrent(w) => {
                    Mixer::Recurrent(b.prepare_delta_net(&d.delta, w).map_err(be)?)
                }
                MixerViews::Sparse(ad, w) => {
                    Mixer::Sparse(*ad, b.prepare_attention(ad, w).map_err(be)?)
                }
            };
            layers.push(Layer {
                attn_mix: b.prepare_hc_mix(&d.hc, &l.attn_mix).map_err(be)?,
                mixer,
                ffn_mix: b.prepare_hc_mix(&d.hc, &l.ffn_mix).map_err(be)?,
                ffn: b.prepare_moe(&d.moe, &l.ffn).map_err(be)?,
            });
        }
        let engram = match (&d.engram, &v.engram) {
            (Some((il, p)), Some(w)) => Some((*il, p.clone(), b.prepare_engram(p, w).map_err(be)?)),
            _ => None,
        };
        Ok(Self {
            tok_embd: b.prepare_embedding(&v.tok_embd).map_err(be)?,
            layers,
            engram,
            head_mix: b.prepare_hc_mix(&d.hc, &v.head_mix).map_err(be)?,
            output: b.prepare_matrix(&v.output).map_err(be)?,
            mtp: None,
            steer_dirs: Vec::new(),
            steer_scale: 0.0,
            steer_mode: 0,
            capturing: std::sync::atomic::AtomicBool::new(false),
            capture_last: std::sync::Mutex::new(None),
            dims: d.clone(),
            backend,
        })
    }

    /// Uploads a [`crate::ControlVector`] to device buffers for zero-overhead inference steering.
    pub fn set_control_vector(
        &mut self,
        cv: &crate::ControlVector,
    ) -> Result<(), GraphError<B::Error>> {
        let be = GraphError::Backend;
        let mut dirs = Vec::with_capacity(cv.layers.len());
        for layer in &cv.layers {
            if let Some(v) = layer {
                let mut buf = self.backend.alloc(v.len()).map_err(be)?;
                self.backend.upload(v, &mut buf).map_err(be)?;
                dirs.push(Some(buf));
            } else {
                dirs.push(None);
            }
        }
        self.steer_dirs = dirs;
        self.steer_scale = cv.scale;
        self.steer_mode = match cv.mode {
            crate::SteeringMode::Add => 0,
            crate::SteeringMode::Project => 1,
        };
        Ok(())
    }

    pub fn begin_capture(&self) {
        if let Ok(mut g) = self.capture_last.lock() {
            *g = Some(Vec::with_capacity(self.layers.len()));
        }
        self.capturing
            .store(true, std::sync::atomic::Ordering::Release);
    }

    pub fn take_capture(&self) -> Vec<Vec<f32>> {
        self.capturing
            .store(false, std::sync::atomic::Ordering::Release);
        self.capture_last
            .lock()
            .ok()
            .and_then(|mut g| g.take())
            .unwrap_or_default()
    }

    #[inline]
    fn has_layer_hook(&self, il: usize) -> bool {
        self.steer_dirs.get(il).is_some_and(Option::is_some)
            || self.capturing.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn apply_layer_hook(
        &self,
        il: usize,
        res: &mut B::Buffer,
        last_buf: &mut B::Buffer,
        n: usize,
    ) -> Result<(), GraphError<B::Error>> {
        let be = GraphError::Backend;
        let hc = &self.dims.hc;
        if let Some(Some(dir)) = self.steer_dirs.get(il) {
            self.backend
                .steer_rows(
                    res,
                    dir,
                    self.steer_scale,
                    self.steer_mode,
                    n * hc.count,
                    self.dims.n_embd,
                )
                .map_err(be)?;
        }
        if self.capturing.load(std::sync::atomic::Ordering::Acquire) {
            self.backend
                .copy_rows(res, n - 1, last_buf, 0, 1, hc.width())
                .map_err(be)?;
            let mut host = vec![0f32; hc.width()];
            self.backend.download(last_buf, &mut host).map_err(be)?;
            let e = self.dims.n_embd;
            let inv = 1.0 / hc.count as f32;
            let mut mean = vec![0f32; e];
            for s in 0..hc.count {
                for (m, &v) in mean.iter_mut().zip(&host[s * e..(s + 1) * e]) {
                    *m += v * inv;
                }
            }
            if let Ok(mut g) = self.capture_last.lock()
                && let Some(cap) = g.as_mut()
            {
                cap.push(mean);
            }
        }
        Ok(())
    }

    /// The `n` most read Engram table rows (see [`Backend::engram_hot_rows`]); empty without
    /// Engram.
    pub fn engram_hot_rows(&self, n: usize) -> Vec<(u32, u32)> {
        match &self.engram {
            Some((_, _, w)) => self.backend.engram_hot_rows(w, n),
            None => Vec::new(),
        }
    }

    /// Starts reading the Engram rows of `tokens`, which will follow the sequence's current
    /// position (a hint: the pass that runs them reads whatever is missing).
    pub fn prefetch_next(&self, st: &State<B>, tokens: &[u32]) -> Result<(), GraphError<B::Error>> {
        if let (Some((_, p, w)), Some(es)) = (&self.engram, &st.engram) {
            self.backend
                .engram_prefetch(p, w, tokens, es)
                .map_err(GraphError::Backend)?;
        }
        Ok(())
    }

    /// Warms the Engram row cache from earlier runs' statistics; returns the rows loaded.
    pub fn engram_warm(&self, prior: &[(u32, u32)]) -> usize {
        match &self.engram {
            Some((_, _, w)) => self.backend.engram_warm(w, prior),
            None => 0,
        }
    }

    /// The MoE blocks, layer by layer (including the MTP block `blk.{n_layer}` when loaded).
    pub fn moe_layers(&self) -> impl Iterator<Item = &B::Moe<'m>> {
        self.layers
            .iter()
            .map(|l| &l.ffn)
            .chain(self.mtp.iter().map(|m| &m.ffn))
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// An empty sequence.
    ///
    /// On a device another program shares, the memory may be gone: the backend then gives some of
    /// its own back, and the state is made again.
    pub fn new_state(&self) -> Result<State<B>, GraphError<B::Error>> {
        let mut state = self.try_new_state();
        for bytes in [256 << 20, 768 << 20] {
            if state.is_ok() || !self.make_room(bytes)? {
                break;
            }
            state = self.try_new_state();
        }
        state
    }

    /// See [`Backend::make_room`].
    pub fn make_room(&self, bytes: usize) -> Result<bool, GraphError<B::Error>> {
        self.backend.make_room(bytes).map_err(GraphError::Backend)
    }

    fn try_new_state(&self) -> Result<State<B>, GraphError<B::Error>> {
        let (b, d) = (&self.backend, &self.dims);
        let layers = self
            .layers
            .iter()
            .map(|l| match &l.mixer {
                Mixer::Recurrent(_) => b.new_delta_net_state(&d.delta).map(LayerState::Recurrent),
                Mixer::Sparse(ad, _) => b.new_attention_state(ad).map(LayerState::Sparse),
            })
            .collect::<Result<_, _>>()
            .map_err(GraphError::Backend)?;
        let engram = match &self.engram {
            Some((_, p, _)) => Some(b.new_engram_state(p).map_err(GraphError::Backend)?),
            None => None,
        };
        let mtp = match &self.mtp {
            Some(m) => {
                let attn = b
                    .new_attention_state(&m.dims)
                    .map_err(GraphError::Backend)?;
                let zero = b
                    .mark_attention(&m.dims, &attn)
                    .map_err(GraphError::Backend)?;
                let mut h_prev = b.alloc(d.hc.width()).map_err(GraphError::Backend)?;
                let zeros = vec![0.0; d.hc.width()];
                b.upload(&zeros, &mut h_prev).map_err(GraphError::Backend)?;
                Some(MtpState {
                    attn,
                    zero,
                    h_prev,
                    attn_len: 0,
                    has_prev: false,
                    cached_last: None,
                })
            }
            None => None,
        };
        Ok(State {
            layers,
            engram,
            pos: 0,
            spec: None,
            mtp,
            media: Vec::new(),
            drafter: None,
        })
    }

    /// The sequence `st` at its current position (see [`Checkpoint`]).
    pub fn checkpoint(&self, st: &State<B>) -> Result<Checkpoint, GraphError<B::Error>> {
        let b = &self.backend;
        let be = GraphError::Backend;
        let layers = self
            .layers
            .iter()
            .zip(&st.layers)
            .map(|(l, ls)| match (&l.mixer, ls) {
                (Mixer::Recurrent(_), LayerState::Recurrent(s)) => {
                    b.save_delta_net(s).map(LayerMark::Recurrent)
                }
                (Mixer::Sparse(ad, _), LayerState::Sparse(s)) => {
                    b.mark_attention(ad, s).map(LayerMark::Sparse)
                }
                _ => unreachable!("state built by new_state"),
            })
            .collect::<Result<_, _>>()
            .map_err(be)?;
        let engram = match &st.engram {
            Some(es) => Some(b.save_engram(es).map_err(be)?),
            None => None,
        };
        Ok(Checkpoint {
            layers,
            engram,
            pos: st.pos,
        })
    }

    /// Brings `st` back to `cp`, taken earlier from the same sequence (`cp.pos ≤ st.pos`), also
    /// after a pass that failed half-way.
    pub fn rewind(&self, st: &mut State<B>, cp: &Checkpoint) -> Result<(), GraphError<B::Error>> {
        if cp.pos > st.pos || cp.layers.len() != st.layers.len() {
            return Err(GraphError::Usage(format!(
                "checkpoint at {} for a sequence at {}",
                cp.pos, st.pos
            )));
        }
        // A verification pass that failed left its capture on.
        self.spec_capture(st, 0, false)?;
        if let Some(spec) = st.spec.as_mut() {
            spec.armed = false;
            spec.snap_n = 0;
        }
        let b = &self.backend;
        let be = GraphError::Backend;
        for ((l, ls), m) in self.layers.iter().zip(&mut st.layers).zip(&cp.layers) {
            match (&l.mixer, ls, m) {
                (Mixer::Recurrent(_), LayerState::Recurrent(s), LayerMark::Recurrent(v)) => {
                    b.load_delta_net(s, v).map_err(be)?
                }
                (Mixer::Sparse(ad, _), LayerState::Sparse(s), LayerMark::Sparse(m)) => {
                    b.rewind_attention(ad, s, m).map_err(be)?
                }
                _ => return Err(GraphError::Usage("checkpoint of another model".into())),
            }
        }
        match (&mut st.engram, &cp.engram) {
            (Some(es), Some(m)) => b.load_engram(es, m).map_err(be)?,
            (None, None) => {}
            _ => return Err(GraphError::Usage("checkpoint of another model".into())),
        }
        st.pos = cp.pos;
        self.mtp_reset(st)?;
        Ok(())
    }

    /// Remembers the sequence at its current position so that [`Self::spec_rollback`] can come
    /// back after a verification pass that is only partly kept. Cheap: the DeltaNet states are
    /// copied inside the backend's memory (no host transfer), attention layers keep a length
    /// and a few raw keys.
    pub fn spec_begin(&self, st: &mut State<B>) -> Result<(), GraphError<B::Error>> {
        let (b, be) = (&self.backend, GraphError::Backend);
        if b.snapshots_supported() {
            // Backends with per-position snapshots restore any `m < n` directly via `spec_restore`
            // (`delta_net_restore` + `truncate_attention` + `engram_restore`): avoid flushing lazy
            // DeltaNet logs, copying 60 MB of SSM shadow states, and blocking D2H `mark_attention`
            // / `save_engram` reads on every speculative step.
            let spec = st.spec.get_or_insert_with(|| Spec {
                shadow: Vec::new(),
                marks: Vec::new(),
                engram: None,
                pos: 0,
                armed: false,
                snap_n: 0,
            });
            spec.pos = st.pos;
            spec.armed = true;
            spec.snap_n = 0;
            return Ok(());
        }
        if st.spec.is_none() {
            let shadow = self
                .layers
                .iter()
                .map(|l| match &l.mixer {
                    Mixer::Recurrent(_) => b.new_delta_net_state(&self.dims.delta).map(Some),
                    Mixer::Sparse(..) => Ok(None),
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(GraphError::Backend)?;
            st.spec = Some(Spec {
                shadow,
                marks: vec![None; self.layers.len()],
                engram: None,
                pos: 0,
                armed: false,
                snap_n: 0,
            });
        }
        let spec = st.spec.as_mut().expect("made above");
        for (((l, ls), sh), mk) in self
            .layers
            .iter()
            .zip(&st.layers)
            .zip(&mut spec.shadow)
            .zip(&mut spec.marks)
        {
            match (&l.mixer, ls) {
                (Mixer::Recurrent(_), LayerState::Recurrent(s)) => {
                    b.copy_delta_net(sh.as_mut().expect("recurrent layer"), s)
                        .map_err(be)?;
                }
                (Mixer::Sparse(ad, _), LayerState::Sparse(s)) => {
                    *mk = Some(b.mark_attention(ad, s).map_err(GraphError::Backend)?);
                }
                _ => unreachable!("state built by new_state"),
            }
        }
        spec.engram = match &st.engram {
            Some(es) => Some(b.save_engram(es).map_err(GraphError::Backend)?),
            None => None,
        };
        spec.pos = st.pos;
        spec.armed = true;
        Ok(())
    }

    /// Goes back to the position of the last [`Self::spec_begin`] (positions after it are
    /// forgotten). Usable once per begin.
    pub fn spec_rollback(&self, st: &mut State<B>) -> Result<(), GraphError<B::Error>> {
        let b = &self.backend;
        let Some(spec) = st.spec.as_mut().filter(|s| s.armed) else {
            return Err(GraphError::Usage("rollback without spec_begin".into()));
        };
        if spec.shadow.is_empty() && b.snapshots_supported() {
            return Err(GraphError::Usage(
                "spec_rollback unavailable when snapshots_supported (use spec_restore)".into(),
            ));
        }
        for (((l, ls), sh), mk) in self
            .layers
            .iter()
            .zip(&mut st.layers)
            .zip(&spec.shadow)
            .zip(&spec.marks)
        {
            match (&l.mixer, ls) {
                (Mixer::Recurrent(_), LayerState::Recurrent(s)) => b
                    .copy_delta_net(s, sh.as_ref().expect("recurrent layer"))
                    .map_err(GraphError::Backend)?,
                (Mixer::Sparse(ad, _), LayerState::Sparse(s)) => b
                    .rewind_attention(ad, s, mk.as_ref().expect("marked by begin"))
                    .map_err(GraphError::Backend)?,
                _ => unreachable!("state built by new_state"),
            }
        }
        if let (Some(es), Some(m)) = (&mut st.engram, &spec.engram) {
            b.load_engram(es, m).map_err(GraphError::Backend)?;
        }
        st.pos = spec.pos;
        spec.armed = false;
        Ok(())
    }

    /// Turns the per-token state capture of the recurrent layers (DeltaNet, Engram) on or off for
    /// a verification pass over `n` tokens that follows [`Self::spec_begin`]. Returns whether it
    /// is on (not when the backend cannot). Switching off keeps what was captured for
    /// [`Self::spec_restore`].
    pub fn spec_capture(
        &self,
        st: &mut State<B>,
        n: usize,
        on: bool,
    ) -> Result<bool, GraphError<B::Error>> {
        let b = &self.backend;
        let Some(spec) = st.spec.as_mut().filter(|s| s.armed) else {
            return Ok(false);
        };
        if on {
            spec.snap_n = 0;
            if !b.snapshots_supported() || n == 0 {
                return Ok(false);
            }
        }
        for (l, ls) in self.layers.iter().zip(&mut st.layers) {
            if let (Mixer::Recurrent(_), LayerState::Recurrent(s)) = (&l.mixer, ls) {
                b.delta_net_capture(s, on).map_err(GraphError::Backend)?;
            }
        }
        if let Some(es) = st.engram.as_mut() {
            b.engram_capture(es, on).map_err(GraphError::Backend)?;
        }
        if on && let Some(spec) = st.spec.as_mut() {
            spec.snap_n = n;
        }
        Ok(on)
    }

    /// Goes to the state after the first `m + 1` tokens of the last verification pass without
    /// running them again (needs [`Self::spec_capture`] to have been on for that pass). `false`
    /// (nothing changed): not captured; the caller does [`Self::spec_rollback`] and re-runs.
    pub fn spec_restore(&self, st: &mut State<B>, m: usize) -> Result<bool, GraphError<B::Error>> {
        let b = &self.backend;
        let Some(spec) = st.spec.as_mut().filter(|s| s.armed && m < s.snap_n) else {
            return Ok(false);
        };
        let new_pos = spec.pos + m + 1;
        let bad = || GraphError::Usage("snapshot missing for a captured pass".into());
        for (l, ls) in self.layers.iter().zip(&mut st.layers) {
            match (&l.mixer, ls) {
                (Mixer::Recurrent(_), LayerState::Recurrent(s)) => {
                    if !b.delta_net_restore(s, m).map_err(GraphError::Backend)? {
                        return Err(bad());
                    }
                }
                (Mixer::Sparse(ad, _), LayerState::Sparse(s)) => {
                    if !b
                        .truncate_attention(ad, s, new_pos)
                        .map_err(GraphError::Backend)?
                    {
                        return Err(bad());
                    }
                }
                _ => unreachable!("state built by new_state"),
            }
        }
        if let Some(es) = st.engram.as_mut()
            && !b.engram_restore(es, m).map_err(GraphError::Backend)?
        {
            return Err(bad());
        }
        st.pos = new_pos;
        if let Some(spec) = st.spec.as_mut() {
            spec.armed = false;
            spec.snap_n = 0;
        }
        Ok(true)
    }

    /// Keeps the state as it is after a verification pass: the begin is spent.
    pub fn spec_commit(&self, st: &mut State<B>) {
        if let Some(s) = st.spec.as_mut() {
            s.armed = false;
        }
    }

    /// Positions a cached block must be a multiple of: the layers' indexer pooling block
    /// (lcm over the sparse layers; 1 without any).
    pub fn kv_block_align(&self) -> usize {
        fn gcd(a: usize, b: usize) -> usize {
            if b == 0 { a } else { gcd(b, a % b) }
        }
        self.layers
            .iter()
            .filter_map(|l| match &l.mixer {
                Mixer::Sparse(ad, _) => Some(ad.kpool.max(1)),
                Mixer::Recurrent(_) => None,
            })
            .fold(1, |a, k| a / gcd(a, k) * k)
    }

    /// Rows `from..to` of every sparse-attention layer as one opaque blob (see
    /// [`Backend::export_attention`]); `from` and `to` are multiples of the layers' `kpool`.
    /// Encoding: per sparse layer, its length (u64 LE) then its bytes.
    pub fn export_kv(
        &self,
        st: &State<B>,
        from: usize,
        to: usize,
    ) -> Result<Vec<u8>, GraphError<B::Error>> {
        let mut out = Vec::new();
        for (l, ls) in self.layers.iter().zip(&st.layers) {
            if let (Mixer::Sparse(ad, _), LayerState::Sparse(s)) = (&l.mixer, ls) {
                let b = self
                    .backend
                    .export_attention(ad, s, from, to)
                    .map_err(GraphError::Backend)?;
                out.extend((b.len() as u64).to_le_bytes());
                out.extend(b);
            }
        }
        Ok(out)
    }

    /// Appends rows exported by [`Self::export_kv`] at position `from` (the length of every
    /// attention cache of `st`). The recurrent states and `st.pos` are not touched: finish with
    /// [`Self::restore_recurrent`].
    pub fn import_kv(
        &self,
        st: &mut State<B>,
        from: usize,
        data: &[u8],
    ) -> Result<(), GraphError<B::Error>> {
        let bad = || GraphError::Usage("malformed KV block".into());
        let mut rest = data;
        for (l, ls) in self.layers.iter().zip(&mut st.layers) {
            if let (Mixer::Sparse(ad, _), LayerState::Sparse(s)) = (&l.mixer, ls) {
                let (n, r) = rest.split_first_chunk::<8>().ok_or_else(bad)?;
                let n = u64::from_le_bytes(*n) as usize;
                if n > r.len() {
                    return Err(bad());
                }
                let (blob, r) = r.split_at(n);
                self.backend
                    .import_attention(ad, s, from, blob)
                    .map_err(GraphError::Backend)?;
                rest = r;
            }
        }
        if !rest.is_empty() {
            return Err(bad());
        }
        Ok(())
    }

    /// Loads the recurrent states (DeltaNet, Engram) of `cp` and sets `st.pos` to `cp.pos`:
    /// the last step of restoring a prefix whose attention rows came from [`Self::import_kv`]
    /// (so every attention cache of `st` must already be `cp.pos` long).
    pub fn restore_recurrent(
        &self,
        st: &mut State<B>,
        cp: &Checkpoint,
    ) -> Result<(), GraphError<B::Error>> {
        if cp.layers.len() != st.layers.len() {
            return Err(GraphError::Usage("checkpoint of another model".into()));
        }
        let b = &self.backend;
        for ((l, ls), m) in self.layers.iter().zip(&mut st.layers).zip(&cp.layers) {
            match (&l.mixer, ls, m) {
                (Mixer::Recurrent(_), LayerState::Recurrent(s), LayerMark::Recurrent(v)) => {
                    b.load_delta_net(s, v).map_err(GraphError::Backend)?
                }
                (Mixer::Sparse(..), LayerState::Sparse(_), LayerMark::Sparse(_)) => {}
                _ => return Err(GraphError::Usage("checkpoint of another model".into())),
            }
        }
        match (&mut st.engram, &cp.engram) {
            (Some(es), Some(m)) => b.load_engram(es, m).map_err(GraphError::Backend)?,
            (None, None) => {}
            _ => return Err(GraphError::Usage("checkpoint of another model".into())),
        }
        st.pos = cp.pos;
        self.mtp_reset(st)?;
        Ok(())
    }

    // ---- MTP draft head ------------------------------------------------------------------------

    /// Loads the MTP block (`blk.{n_layer}`) of `m`: states made after this have its cache.
    pub fn load_mtp(&mut self, m: &'m GgufModel) -> Result<(), GraphError<B::Error>> {
        if self.dims.layers.len() != self.layers.len() {
            return Err(GraphError::Usage("inconsistent layers".into()));
        }
        let v = load_mtp(m, self.layers.len(), &self.dims.mtp())?;
        self.enable_mtp(&v)
    }

    /// Prepares the MTP block from its views.
    pub fn enable_mtp(&mut self, v: &MtpViews<'m>) -> Result<(), GraphError<B::Error>> {
        let (b, d, be) = (&self.backend, &self.dims, GraphError::Backend);
        self.mtp = Some(Mtp {
            dims: d.attn,
            enorm: b.prepare_vector(&v.enorm).map_err(be)?,
            hnorm: b.prepare_vector(&v.hnorm).map_err(be)?,
            eh_proj: b.prepare_matrix(&v.eh_proj).map_err(be)?,
            attn_mix: b.prepare_hc_mix(&d.hc, &v.attn_mix).map_err(be)?,
            attn: b.prepare_attention(&d.attn, &v.attn).map_err(be)?,
            ffn_mix: b.prepare_hc_mix(&d.hc, &v.ffn_mix).map_err(be)?,
            ffn: b.prepare_moe(&d.moe, &v.ffn).map_err(be)?,
            head_mix: b.prepare_hc_mix(&d.hc, &v.head_mix).map_err(be)?,
        });
        Ok(())
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Forgets what the MTP block has seen of `st` (after the sequence jumped somewhere else).
    fn mtp_reset(&self, st: &mut State<B>) -> Result<(), GraphError<B::Error>> {
        let (Some(m), Some(ms)) = (&self.mtp, &mut st.mtp) else {
            return Ok(());
        };
        let b = &self.backend;
        b.rewind_attention(&m.dims, &mut ms.attn, &ms.zero)
            .map_err(GraphError::Backend)?;
        let zeros = vec![0.0; self.dims.hc.width()];
        ms.attn_len = 0;
        ms.has_prev = false;
        ms.cached_last = None;
        b.upload(&zeros, &mut ms.h_prev)
            .map_err(GraphError::Backend)
    }

    fn mtp_ws(&self, max_batch: usize) -> Result<MtpWs<B>, GraphError<B::Error>> {
        let (b, d) = (&self.backend, &self.dims);
        let m = MTP_BATCH.min(max_batch);
        let alloc = |len| b.alloc(len).map_err(GraphError::Backend);
        Ok(MtpWs {
            e: alloc(m * d.n_embd)?,
            en: alloc(m * d.n_embd)?,
            hin: alloc(m * d.hc.width())?,
            hn: alloc(m * d.hc.width())?,
            cat: alloc(m * d.hc.count * 2 * d.n_embd)?,
            r: alloc(m * d.hc.width())?,
            inject: alloc(m * d.hc.count)?,
            x: alloc(m * d.n_embd)?,
            y: alloc(m * d.n_embd)?,
            host: vec![0.0; d.n_vocab],
        })
    }

    /// Attention half of the MTP block on `tokens` with residuals `w.hin`: updates `attn`'s KV
    /// cache and leaves `w.r`, `w.y` and `w.inject` ready for [`Self::mtp_ffn_step`].
    fn mtp_attn_step(
        &self,
        m: &Mtp<'m, B>,
        attn: &mut B::AttentionState,
        w: &mut MtpWs<B>,
        tokens: &[u32],
    ) -> Result<(), GraphError<B::Error>> {
        let (b, d, be) = (&self.backend, &self.dims, GraphError::Backend);
        let (hc, n) = (&d.hc, tokens.len());
        b.embed(&self.tok_embd, tokens, &mut w.e).map_err(be)?;
        b.rms_norm(&m.enorm, hc.eps, &w.e, &mut w.en, n)
            .map_err(be)?;
        b.rms_norm(&m.hnorm, hc.eps, &w.hin, &mut w.hn, n)
            .map_err(be)?;
        b.hc_concat(hc, &w.en, &w.hn, &mut w.cat, n).map_err(be)?;
        b.matmul(&m.eh_proj, &w.cat, &mut w.r, n * hc.count)
            .map_err(be)?;
        b.hc_mix(hc, &m.attn_mix, &w.r, &mut w.x, Some(&mut w.inject), n)
            .map_err(be)?;
        b.sparse_attention(&m.dims, &m.attn, &w.x, attn, &mut w.y, n)
            .map_err(be)?;
        Ok(())
    }

    /// The full MTP block on `tokens` with the residuals `w.hin` (one per token: the main model's
    /// `h` of the position before): updates `attn` and leaves the output residual in `w.r`.
    fn mtp_block(
        &self,
        m: &Mtp<'m, B>,
        attn: &mut B::AttentionState,
        w: &mut MtpWs<B>,
        tokens: &[u32],
    ) -> Result<(), GraphError<B::Error>> {
        let (b, d, be) = (&self.backend, &self.dims, GraphError::Backend);
        let (hc, n) = (&d.hc, tokens.len());
        self.mtp_attn_step(m, attn, w, tokens)?;
        b.hc_combine_mix(hc, &m.ffn_mix, &mut w.r, &w.y, &mut w.inject, &mut w.x, n)
            .map_err(be)?;
        b.moe_ffn(&d.moe, &m.ffn, &w.x, &mut w.y, n).map_err(be)?;
        b.hc_combine(hc, &mut w.r, &w.y, &w.inject, n).map_err(be)?;
        Ok(())
    }

    /// Feeds the MTP block the tokens of the forward pass that has just run on `st` (their
    /// residuals are still in `ws`), so that its attention cache follows the entire sequence.
    /// Call after every [`Self::forward`] on a state with MTP, and after a verification pass that
    /// is kept whole. Long passes are processed in chunks of [`MTP_BATCH`], running only the
    /// attention half (the FFN output `w.r` is unused when advancing the cache).
    pub fn mtp_advance(
        &self,
        st: &mut State<B>,
        ws: &mut Workspace<B>,
        tokens: &[u32],
    ) -> Result<(), GraphError<B::Error>> {
        if std::mem::take(&mut ws.mtp_advanced) {
            return Ok(());
        }
        let (Some(m), Some(ms)) = (&self.mtp, &mut st.mtp) else {
            return Ok(());
        };
        let (b, be, wd) = (&self.backend, GraphError::Backend, self.dims.hc.width());
        let n = tokens.len();
        if n == 0 {
            return Ok(());
        }
        if ws.mtp.is_none() {
            ws.mtp = Some(self.mtp_ws(ws.max_batch)?);
        }
        let Workspace { res, mtp, .. } = ws;
        let w = mtp.as_mut().expect("made above");
        let chunk = MTP_BATCH.min(ws.max_batch);
        self.mtp_advance_from(m, ms, w, res, tokens, chunk, b, be, wd)
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_advance_from(
        &self,
        m: &Mtp<'m, B>,
        ms: &mut MtpState<B>,
        w: &mut MtpWs<B>,
        res: &B::Buffer,
        tokens: &[u32],
        chunk: usize,
        b: &B,
        be: fn(B::Error) -> GraphError<B::Error>,
        wd: usize,
    ) -> Result<(), GraphError<B::Error>> {
        let n = tokens.len();
        // Qwen4 MTP pairs `(token[j], h[j - 1])` at MTP position `j - 1` (no `(token[0], 0)` row):
        // on the very first pass (`!ms.has_prev`), skip `tokens[0]` and start at `tokens[1..]`
        // paired with `res[0..n - 1]`. If `mtp_draft` already kept row `ms.attn_len` for
        // `tokens[0]` with the same `ms.h_prev`, reuse it directly (0 launches on `m == 0`).
        let mut start = if let Some(cached) = ms.cached_last.take() {
            if ms.has_prev && tokens[0] == cached {
                ms.attn_len += 1;
                1
            } else {
                let _ = b.truncate_attention(&m.dims, &mut ms.attn, ms.attn_len);
                if ms.has_prev { 0 } else { 1 }
            }
        } else if ms.has_prev {
            0
        } else {
            1
        };
        while start < n {
            let k = (n - start).min(chunk);
            if start == 0 {
                b.copy_rows(&ms.h_prev, 0, &mut w.hin, 0, 1, wd)
                    .map_err(be)?;
                if k > 1 {
                    b.copy_rows(res, 0, &mut w.hin, 1, k - 1, wd).map_err(be)?;
                }
            } else {
                b.copy_rows(res, start - 1, &mut w.hin, 0, k, wd)
                    .map_err(be)?;
            }
            self.mtp_attn_step(m, &mut ms.attn, w, &tokens[start..start + k])?;
            ms.attn_len += k;
            start += k;
        }
        b.copy_rows(res, n - 1, &mut ms.h_prev, 0, 1, wd)
            .map_err(be)?;
        ms.has_prev = true;
        Ok(())
    }

    /// Up to `k` draft tokens after `last`, the token that `st` has not run yet: the block is
    /// applied step by step, each step on its own previous residual and greedy token. The
    /// block's cache is left as it was. With `min_p > 0` the chain stops before the first token
    /// the head gives less than that probability (that token is not kept).
    pub fn mtp_draft(
        &self,
        st: &mut State<B>,
        ws: &mut Workspace<B>,
        last: u32,
        k: usize,
        min_p: f32,
        out: &mut Vec<u32>,
    ) -> Result<(), GraphError<B::Error>> {
        out.clear();
        let (Some(m), Some(ms)) = (&self.mtp, &mut st.mtp) else {
            return Ok(());
        };
        if k == 0 || !ms.has_prev {
            return Ok(());
        }
        let (b, d, be) = (&self.backend, &self.dims, GraphError::Backend);
        let wd = d.hc.width();
        if ws.mtp.is_none() {
            ws.mtp = Some(self.mtp_ws(ws.max_batch)?);
        }
        let Workspace { logits, mtp, .. } = ws;
        let w = mtp.as_mut().expect("made above");
        // Prefer O(1) `truncate_attention` (0 D2H/H2D on SYCL); fall back to `mark/rewind` on
        // backends that do not implement `truncate_attention`.
        ms.cached_last = None;
        let mark = if b
            .truncate_attention(&m.dims, &mut ms.attn, ms.attn_len)
            .map_err(be)?
        {
            None
        } else {
            Some(b.mark_attention(&m.dims, &ms.attn).map_err(be)?)
        };
        b.copy_rows(&ms.h_prev, 0, &mut w.hin, 0, 1, wd)
            .map_err(be)?;
        let mut tok = last;
        // `RUSTICO_MTP_LOGITS=1`: the logits path (A/B)
        let host_logits = std::env::var_os("RUSTICO_MTP_LOGITS").is_some();
        let special_base = d.engram.as_ref().map(|(_, e)| (e.eos / 64) * 64);
        for step in 0..k {
            self.mtp_block(m, &mut ms.attn, w, &[tok])?;
            b.hc_mix(&d.hc, &m.head_mix, &w.r, &mut w.x, None, 1)
                .map_err(be)?;
            if !host_logits {
                // Fast sub-vocab draft head on device (target verify always uses exact full logits).
                // When `min_p > 0`, fetch top-64 candidates on device (~0.65 ms, 512 B D2H) instead
                // of downloading the full 248k logits to CPU (~3 ms); the top-64 softmax sum is
                // tightly accurate whenever the top token clears `min_p` (e.g. 0.3–0.5).
                let want_k = if min_p > 0.0 { 64 } else { 1 };
                let mut best = [Vec::new()];
                b.matmul_draft_top_k(
                    &self.output,
                    &w.x,
                    logits,
                    1,
                    d.n_vocab,
                    want_k,
                    special_base,
                    &mut best,
                )
                .map_err(be)?;
                let Some(&(id, top)) = best[0].first() else {
                    break;
                };
                if min_p > 0.0 {
                    let z: f32 = best[0].iter().map(|&(_, v)| (v - top).exp()).sum();
                    if 1.0 / z < min_p {
                        break;
                    }
                }
                tok = id;
                out.push(tok);
                if step + 1 < k {
                    b.copy_rows(&w.r, 0, &mut w.hin, 0, 1, wd).map_err(be)?;
                }
                continue;
            }
            b.matmul(&self.output, &w.x, logits, 1).map_err(be)?;
            b.download(logits, &mut w.host).map_err(be)?;
            let (best, top) =
                w.host
                    .iter()
                    .enumerate()
                    .fold(
                        (0, f32::NEG_INFINITY),
                        |a, (i, &v)| if v > a.1 { (i, v) } else { a },
                    );
            tok = best as u32;
            if min_p > 0.0 {
                // softmax probability of the top token: 1 / Σ exp(logit − top)
                let z: f32 = w.host.iter().map(|&v| (v - top).exp()).sum();
                if 1.0 / z < min_p {
                    break;
                }
            }
            out.push(tok);
            if step + 1 < k {
                b.copy_rows(&w.r, 0, &mut w.hin, 0, 1, wd).map_err(be)?;
            }
        }
        match mark {
            Some(mk) => b.rewind_attention(&m.dims, &mut ms.attn, &mk).map_err(be)?,
            None => {
                // Keep step 0's exact KV row `(last, h_prev)` at `attn_len` for `mtp_advance`.
                b.truncate_attention(&m.dims, &mut ms.attn, ms.attn_len + 1)
                    .map_err(be)?;
                ms.cached_last = Some(last);
            }
        }
        Ok(())
    }

    /// Like [`Self::mtp_draft`] for sampled (`temperature > 0`) speculative decoding: at each step
    /// fetches the top-`top_k` exact head candidates on device via `matmul_top_k` (two-stage W4 +
    /// exact rescore on SYCL) and lets `pick` sample the next draft token and record its draft
    /// distribution `q`. Returning `None` from `pick` stops drafting early.
    pub fn mtp_draft_sampled(
        &self,
        st: &mut State<B>,
        ws: &mut Workspace<B>,
        last: u32,
        k: usize,
        top_k: usize,
        mut pick: impl FnMut(&[(u32, f32)]) -> Option<u32>,
    ) -> Result<(), GraphError<B::Error>> {
        let (Some(m), Some(ms)) = (&self.mtp, &mut st.mtp) else {
            return Ok(());
        };
        if k == 0 || top_k == 0 || !ms.has_prev {
            return Ok(());
        }
        let (b, d, be) = (&self.backend, &self.dims, GraphError::Backend);
        let wd = d.hc.width();
        if ws.mtp.is_none() {
            ws.mtp = Some(self.mtp_ws(ws.max_batch)?);
        }
        let Workspace { logits, mtp, .. } = ws;
        let w = mtp.as_mut().expect("made above");
        ms.cached_last = None;
        let mark = if b
            .truncate_attention(&m.dims, &mut ms.attn, ms.attn_len)
            .map_err(be)?
        {
            None
        } else {
            Some(b.mark_attention(&m.dims, &ms.attn).map_err(be)?)
        };
        b.copy_rows(&ms.h_prev, 0, &mut w.hin, 0, 1, wd)
            .map_err(be)?;
        let mut tok = last;
        let mut cands = [Vec::new()];
        let special_base = d.engram.as_ref().map(|(_, e)| (e.eos / 64) * 64);
        for step in 0..k {
            self.mtp_block(m, &mut ms.attn, w, &[tok])?;
            b.hc_mix(&d.hc, &m.head_mix, &w.r, &mut w.x, None, 1)
                .map_err(be)?;
            b.matmul_draft_top_k(
                &self.output,
                &w.x,
                logits,
                1,
                d.n_vocab,
                top_k,
                special_base,
                &mut cands,
            )
            .map_err(be)?;
            let Some(next) = pick(&cands[0]) else {
                break;
            };
            tok = next;
            if step + 1 < k {
                b.copy_rows(&w.r, 0, &mut w.hin, 0, 1, wd).map_err(be)?;
            }
        }
        match mark {
            Some(mk) => b.rewind_attention(&m.dims, &mut ms.attn, &mk).map_err(be)?,
            None => {
                b.truncate_attention(&m.dims, &mut ms.attn, ms.attn_len + 1)
                    .map_err(be)?;
                ms.cached_last = Some(last);
            }
        }
        Ok(())
    }

    /// Buffers for batches of up to `max_batch` tokens; logits for at most [`LOGIT_ROWS`] rows
    /// at a time (the vocabulary is large: 512 rows would take 0.5 GB).
    pub fn workspace(&self, max_batch: usize) -> Result<Workspace<B>, GraphError<B::Error>> {
        if max_batch == 0 {
            return Err(GraphError::Usage("max_batch must be at least 1".into()));
        }
        let (b, d) = (&self.backend, &self.dims);
        let alloc = |len| b.alloc(len).map_err(GraphError::Backend);
        Ok(Workspace {
            max_batch,
            x: alloc(max_batch * d.n_embd)?,
            y: alloc(max_batch * d.n_embd)?,
            res: alloc(max_batch * d.hc.width())?,
            inject: alloc(max_batch * d.hc.count)?,
            last: alloc(d.hc.width())?,
            logits: alloc(max_batch.min(LOGIT_ROWS) * d.n_vocab)?,
            seq: None,
            mtp: None,
            mtp_advanced: false,
            taps: None,
        })
    }

    /// Captures, from now on, the features of the target layers `layers` (0-based, in feature
    /// order) at every [`Self::forward`] into `ws`: the feature of layer `L` is the input of
    /// layer `L + 1`'s token mixer, the hyper-connection mix of the 4 streams after layer `L`
    /// (B-Line's `--drafter-feat-tap 1`). Read them with [`Self::read_taps`].
    pub fn enable_taps(
        &self,
        ws: &mut Workspace<B>,
        layers: &[usize],
    ) -> Result<(), GraphError<B::Error>> {
        let n_layer = self.layers.len();
        let mut at = vec![None; n_layer];
        for (j, &l) in layers.iter().enumerate() {
            if l + 1 >= n_layer || at[l + 1].is_some() {
                return Err(GraphError::Usage(format!(
                    "feature layer {l}: needs a layer after it (of {n_layer}), once"
                )));
            }
            at[l + 1] = Some(j);
        }
        let len = ws.max_batch * self.dims.n_embd;
        let bufs = layers
            .iter()
            .map(|_| self.backend.alloc(len).map_err(GraphError::Backend))
            .collect::<Result<_, _>>()?;
        ws.taps = Some(Taps { at, bufs, rows: 0 });
        Ok(())
    }

    /// The features of the last [`Self::forward`]'s rows, `[rows][features × n_embd]`, into
    /// `out` (cleared first); returns the rows (0 when there are none).
    pub fn read_taps(
        &self,
        ws: &Workspace<B>,
        out: &mut Vec<f32>,
    ) -> Result<usize, GraphError<B::Error>> {
        out.clear();
        let Some(t) = &ws.taps else { return Ok(0) };
        let (e, f, n) = (self.dims.n_embd, t.bufs.len(), t.rows);
        out.resize(n * f * e, 0.0);
        let mut tmp = vec![0.0; n * e];
        for (j, b) in t.bufs.iter().enumerate() {
            self.backend
                .download(b, &mut tmp)
                .map_err(GraphError::Backend)?;
            for r in 0..n {
                out[(r * f + j) * e..(r * f + j + 1) * e].copy_from_slice(&tmp[r * e..(r + 1) * e]);
            }
        }
        Ok(n)
    }

    /// The token embeddings of `tokens` (`tokens.len() × n_embd`, at most `max_batch`).
    pub fn embed_rows(
        &self,
        ws: &mut Workspace<B>,
        tokens: &[u32],
        out: &mut [f32],
    ) -> Result<(), GraphError<B::Error>> {
        let (b, e) = (&self.backend, self.dims.n_embd);
        if tokens.len() > ws.max_batch || out.len() != tokens.len() * e {
            return Err(GraphError::Usage("embed_rows: sizes".into()));
        }
        b.embed(&self.tok_embd, tokens, &mut ws.x)
            .map_err(GraphError::Backend)?;
        b.download(&ws.x, out).map_err(GraphError::Backend)
    }

    /// The output head (`output`) on `rows` hidden rows `h` (`rows × n_embd`, at most
    /// `max_batch` and [`LOGIT_ROWS`]): logits into `out` (`rows × n_vocab`).
    pub fn head_rows(
        &self,
        ws: &mut Workspace<B>,
        h: &[f32],
        out: &mut [f32],
    ) -> Result<(), GraphError<B::Error>> {
        let (b, d) = (&self.backend, &self.dims);
        let rows = h.len() / d.n_embd;
        if rows == 0
            || rows > ws.max_batch.min(LOGIT_ROWS)
            || h.len() != rows * d.n_embd
            || out.len() != rows * d.n_vocab
        {
            return Err(GraphError::Usage("head_rows: sizes".into()));
        }
        b.upload(h, &mut ws.x).map_err(GraphError::Backend)?;
        b.matmul(&self.output, &ws.x, &mut ws.logits, rows)
            .map_err(GraphError::Backend)?;
        b.download(&ws.logits, out).map_err(GraphError::Backend)
    }

    /// The `k` best logits of hidden rows `h` (`rows × n_embd`, rows ≤ the workspace's batch and
    /// [`LOGIT_ROWS`]) into `out[r]`, best first, ties to the lower token
    /// ([`Backend::top_k_rows`]: the logits stay on the device where the backend can select there).
    pub fn head_rows_top_k(
        &self,
        ws: &mut Workspace<B>,
        h: &[f32],
        k: usize,
        out: &mut [Vec<(u32, f32)>],
    ) -> Result<(), GraphError<B::Error>> {
        let (b, d) = (&self.backend, &self.dims);
        let rows = h.len() / d.n_embd;
        if rows == 0
            || rows > ws.max_batch.min(LOGIT_ROWS)
            || h.len() != rows * d.n_embd
            || out.len() < rows
        {
            return Err(GraphError::Usage("head_rows_top_k: sizes".into()));
        }
        b.upload(h, &mut ws.x).map_err(GraphError::Backend)?;
        if k == 1 {
            return b
                .matmul_argmax(&self.output, &ws.x, &mut ws.logits, rows, d.n_vocab, out)
                .map_err(GraphError::Backend);
        }
        b.matmul(&self.output, &ws.x, &mut ws.logits, rows)
            .map_err(GraphError::Backend)?;
        b.top_k_rows(&ws.logits, rows, d.n_vocab, k, out)
            .map_err(GraphError::Backend)
    }

    /// Overwrites the embeddings of the image tokens among rows `a .. a + n` of `st`, which sit at
    /// row `row0` of `x`.
    fn inject_media(
        &self,
        st: &State<B>,
        a: usize,
        n: usize,
        x: &mut B::Buffer,
        row0: usize,
    ) -> Result<(), GraphError<B::Error>> {
        let (b, e, be) = (&self.backend, self.dims.n_embd, GraphError::Backend);
        for (m, at, from, rows) in media::overlaps(&st.media, a, n) {
            if m.embeds.len() != m.n() * e {
                return Err(GraphError::Usage(format!(
                    "image of {} tokens has {} embedding values, need {}",
                    m.n(),
                    m.embeds.len(),
                    m.n() * e
                )));
            }
            let mut tmp = b.alloc(rows * e).map_err(be)?;
            b.upload(&m.embeds[from * e..(from + rows) * e], &mut tmp)
                .map_err(be)?;
            b.copy_rows(&tmp, 0, x, row0 + at, rows, e).map_err(be)?;
        }
        Ok(())
    }

    /// Hands the RoPE positions of rows `a .. a + n` of `st` to its attention layers, when images
    /// make them differ from the rows.
    fn set_positions(
        &self,
        st: &mut State<B>,
        a: usize,
        n: usize,
    ) -> Result<(), GraphError<B::Error>> {
        let Some(p) = media::rope_positions(&st.media, a, n) else {
            return Ok(());
        };
        for ls in &mut st.layers {
            if let LayerState::Sparse(s) = ls {
                self.backend
                    .set_rope_positions(s, Some(p.clone()))
                    .map_err(GraphError::Backend)?;
            }
        }
        Ok(())
    }

    /// Runs several sequences in one pass: `seqs[i]` is a state and its next tokens (at most the
    /// workspace's `max_batch` in all). The rows of every sequence go through the shared ops
    /// (embeddings, hyper-connections, MoE with its expert weights read once, output head)
    /// together; the mixers (DeltaNet, sparse attention) and Engram, which carry per-sequence
    /// state, run on each sequence's rows. Writes the logits of the last token of each sequence
    /// into `out` (`seqs.len() × n_vocab`). The result per sequence is that of
    /// [`Self::forward`] with its tokens alone.
    ///
    /// On an error the states may have advanced partly: drop them (as after a failed
    /// [`Self::forward`]).
    ///
    /// The shared products run the same algorithm for a row as its lone run would: sequences of
    /// at most [`Backend::uniform_rows`] tokens go in passes of at most that many rows (their lone
    /// run is that short too), the longer ones in a pass of their own.
    pub fn forward_multi(
        &self,
        seqs: &mut [(&mut State<B>, &[u32])],
        ws: &mut Workspace<B>,
        out: &mut [f32],
    ) -> Result<(), GraphError<B::Error>> {
        let limit = self.backend.uniform_rows();
        let n: usize = seqs.iter().map(|s| s.1.len()).sum();
        if n <= limit || seqs.iter().all(|s| s.1.len() > limit) {
            return self.forward_group(seqs, ws, out);
        }
        let v = self.dims.n_vocab;
        if out.len() != seqs.len() * v {
            return Err(GraphError::Usage(format!(
                "{} logits for {} sequences, need {}",
                out.len(),
                seqs.len(),
                seqs.len() * v
            )));
        }
        // the groups, as indices into `seqs`: the long sequences together, the short ones packed
        // in order into passes of at most `limit` rows
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let long: Vec<usize> = (0..seqs.len())
            .filter(|&i| seqs[i].1.len() > limit)
            .collect();
        let mut cur: (Vec<usize>, usize) = (Vec::new(), 0);
        for i in (0..seqs.len()).filter(|&i| seqs[i].1.len() <= limit) {
            let m = seqs[i].1.len();
            if cur.1 + m > limit {
                groups.push(std::mem::take(&mut cur.0));
                cur.1 = 0;
            }
            cur.0.push(i);
            cur.1 += m;
        }
        if !cur.0.is_empty() {
            groups.push(cur.0);
        }
        if !long.is_empty() {
            groups.push(long);
        }
        let mut slots: Vec<Option<(&mut State<B>, &[u32])>> = seqs
            .iter_mut()
            .map(|(st, t)| Some((&mut **st, *t)))
            .collect();
        let mut logits = Vec::new();
        for g in groups {
            let mut part: Vec<(&mut State<B>, &[u32])> = Vec::with_capacity(g.len());
            for &i in &g {
                part.push(slots[i].take().expect("each sequence in one group"));
            }
            logits.resize(g.len() * v, 0.0);
            self.forward_group(&mut part, ws, &mut logits)?;
            for (j, &i) in g.iter().enumerate() {
                out[i * v..(i + 1) * v].copy_from_slice(&logits[j * v..(j + 1) * v]);
            }
        }
        Ok(())
    }

    /// [`Self::forward_multi`] on sequences whose rows may share every product.
    fn forward_group(
        &self,
        seqs: &mut [(&mut State<B>, &[u32])],
        ws: &mut Workspace<B>,
        out: &mut [f32],
    ) -> Result<(), GraphError<B::Error>> {
        let (b, d) = (&self.backend, &self.dims);
        if let [(st, tokens)] = seqs {
            return self.forward(st, ws, tokens, Logits::Last, out);
        }
        let k = seqs.len();
        let n: usize = seqs.iter().map(|s| s.1.len()).sum();
        if k == 0 || seqs.iter().any(|s| s.1.is_empty()) || n > ws.max_batch {
            return Err(GraphError::Usage(format!(
                "{k} sequences of {n} tokens (each ≥ 1, workspace: ≤ {})",
                ws.max_batch
            )));
        }
        if out.len() != k * d.n_vocab {
            return Err(GraphError::Usage(format!(
                "{} logits for {k} sequences, need {}",
                out.len(),
                k * d.n_vocab
            )));
        }
        let tokens: Vec<u32> = seqs.iter().flat_map(|s| s.1.iter().copied()).collect();
        if let Some(t) = &mut ws.taps {
            t.rows = 0;
        }
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= d.n_vocab) {
            return Err(GraphError::Usage(format!(
                "token {t} ≥ n_vocab {}",
                d.n_vocab
            )));
        }
        let be = GraphError::Backend;
        b.prepare_rows(n).map_err(be)?;
        let hc = &d.hc;
        if ws.seq.is_none() {
            let alloc = |len| b.alloc(len).map_err(be);
            let m = ws.max_batch;
            ws.seq = Some([
                alloc(m * d.n_embd)?,
                alloc(m * d.n_embd)?,
                alloc(m * hc.width())?,
            ]);
        }
        let Workspace {
            x,
            y,
            res,
            inject,
            logits,
            seq,
            ..
        } = ws;
        let [sx, sy, sres] = seq.as_mut().expect("made above");
        let offs: Vec<usize> = seqs
            .iter()
            .scan(0, |o, s| {
                let r = *o;
                *o += s.1.len();
                Some(r)
            })
            .collect();

        for (st, toks) in seqs.iter() {
            if let (Some((_, p, w)), Some(es)) = (&self.engram, &st.engram) {
                b.engram_prefetch(p, w, toks, es).map_err(be)?;
            }
        }
        b.embed(&self.tok_embd, &tokens, x).map_err(be)?;
        for ((st, toks), &o) in seqs.iter_mut().zip(&offs) {
            if st.has_media() {
                let a = st.pos;
                self.inject_media(st, a, toks.len(), x, o)?;
                self.set_positions(st, a, toks.len())?;
            }
        }
        b.hc_init(hc, x, res, n).map_err(be)?;
        let mut mixed = false;
        for (il, l) in self.layers.iter().enumerate() {
            if let Some((el, p, w)) = &self.engram
                && *el == il
            {
                for ((st, toks), &o) in seqs.iter_mut().zip(&offs) {
                    let Some(es) = &mut st.engram else { continue };
                    let m = toks.len();
                    b.copy_rows(res, o, sres, 0, m, hc.width()).map_err(be)?;
                    b.engram(p, w, toks, es, sres).map_err(be)?;
                    b.copy_rows(sres, 0, res, o, m, hc.width()).map_err(be)?;
                }
            }
            if !mixed {
                b.hc_mix(hc, &l.attn_mix, res, x, Some(inject), n)
                    .map_err(be)?;
            }
            mixed = false;
            for ((st, toks), &o) in seqs.iter_mut().zip(&offs) {
                let m = toks.len();
                b.copy_rows(x, o, sx, 0, m, d.n_embd).map_err(be)?;
                match (&l.mixer, &mut st.layers[il]) {
                    (Mixer::Recurrent(w), LayerState::Recurrent(s)) => {
                        b.delta_net(&d.delta, w, sx, s, sy, m).map_err(be)?
                    }
                    (Mixer::Sparse(ad, w), LayerState::Sparse(s)) => {
                        b.sparse_attention(ad, w, sx, s, sy, m).map_err(be)?
                    }
                    _ => unreachable!("state built by new_state"),
                }
                b.copy_rows(sy, 0, y, o, m, d.n_embd).map_err(be)?;
            }
            b.hc_combine_mix(hc, &l.ffn_mix, res, y, inject, x, n)
                .map_err(be)?;
            if let Some(next) = self.layers.get(il + 1) {
                b.moe_prefetch(&d.moe, &next.ffn, x, n).map_err(be)?;
            }
            b.moe_ffn(&d.moe, &l.ffn, x, y, n).map_err(be)?;
            let hook = self.has_layer_hook(il);
            match self.layers.get(il + 1) {
                Some(next)
                    if !hook && self.engram.as_ref().is_none_or(|(el, _, _)| *el != il + 1) =>
                {
                    b.hc_combine_mix(hc, &next.attn_mix, res, y, inject, x, n)
                        .map_err(be)?;
                    mixed = true;
                }
                _ => {
                    b.hc_combine(hc, res, y, inject, n).map_err(be)?;
                    if hook {
                        self.apply_layer_hook(il, res, sres, n)?;
                    }
                }
            }
        }
        for (st, toks) in seqs.iter_mut() {
            st.pos += toks.len();
        }
        // The last row of each sequence through the head, LOGIT_ROWS at a time.
        let v = d.n_vocab;
        let lasts: Vec<usize> = seqs
            .iter()
            .zip(&offs)
            .map(|(s, &o)| o + s.1.len() - 1)
            .collect();
        for (c, rows) in lasts.chunks(LOGIT_ROWS).enumerate() {
            for (j, &r) in rows.iter().enumerate() {
                b.copy_rows(res, r, sres, j, 1, hc.width()).map_err(be)?;
            }
            let m = rows.len();
            b.hc_mix(hc, &self.head_mix, sres, x, None, m).map_err(be)?;
            b.matmul(&self.output, x, logits, m).map_err(be)?;
            let r0 = c * LOGIT_ROWS;
            b.download(logits, &mut out[r0 * v..(r0 + m) * v])
                .map_err(be)?;
        }
        Ok(())
    }

    /// Runs `tokens` (consecutive positions of the sequence `st`, at most the workspace's
    /// `max_batch`) and writes the logits asked for into `out` (`n_vocab` for [`Logits::Last`],
    /// `tokens.len() × n_vocab` for [`Logits::All`], nothing for [`Logits::None`]).
    pub fn forward(
        &self,
        st: &mut State<B>,
        ws: &mut Workspace<B>,
        tokens: &[u32],
        logits: Logits,
        out: &mut [f32],
    ) -> Result<(), GraphError<B::Error>> {
        ws.mtp_advanced = false;
        let (b, d) = (&self.backend, &self.dims);
        let n = tokens.len();
        if n == 0 || n > ws.max_batch {
            return Err(GraphError::Usage(format!(
                "batch of {n} tokens (workspace: 1..={})",
                ws.max_batch
            )));
        }
        // Large single-sequence prefills use layer-major sub-chunking for non-MoE ops so mixer
        // scratch stays bounded at `LAYER_MAJOR_SUB` while MoE streams experts once over all `n`.
        if n > LAYER_MAJOR_SUB && ws.taps.is_none() {
            return self.forward_layer_major(st, ws, tokens, logits, out);
        }
        b.prepare_rows(n).map_err(GraphError::Backend)?;
        let want = match logits {
            Logits::None => 0,
            Logits::Last => d.n_vocab,
            Logits::All => n * d.n_vocab,
            Logits::Hidden => d.n_embd,
            Logits::Argmax => n,
        };
        if out.len() != want {
            return Err(GraphError::Usage(format!(
                "{} logits for {logits:?} of {n} tokens, need {want}",
                out.len()
            )));
        }
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= d.n_vocab) {
            return Err(GraphError::Usage(format!(
                "token {t} ≥ n_vocab {}",
                d.n_vocab
            )));
        }
        let be = GraphError::Backend;
        let hc = &d.hc;

        if let (Some((_, p, w)), Some(es)) = (&self.engram, &st.engram) {
            b.engram_prefetch(p, w, tokens, es).map_err(be)?;
        }
        b.embed(&self.tok_embd, tokens, &mut ws.x).map_err(be)?;
        if st.has_media() {
            let a = st.pos;
            self.inject_media(st, a, n, &mut ws.x, 0)?;
            self.set_positions(st, a, n)?;
        }
        b.hc_init(hc, &ws.x, &mut ws.res, n).map_err(be)?;
        // The attention mixer of a layer follows the last combine of the one before it: a backend
        // may do both in one go (`hc_combine_mix`), unless the Engram block changes the residual
        // between them.
        let mut mixed = false;
        for (il, (l, ls)) in self.layers.iter().zip(&mut st.layers).enumerate() {
            if let (Some((el, p, w)), Some(es)) = (&self.engram, &mut st.engram)
                && *el == il
            {
                b.engram(p, w, tokens, es, &mut ws.res).map_err(be)?;
            }
            if !mixed {
                b.hc_mix(hc, &l.attn_mix, &ws.res, &mut ws.x, Some(&mut ws.inject), n)
                    .map_err(be)?;
            }
            mixed = false;
            if let Some(t) = &mut ws.taps
                && let Some(j) = t.at[il]
            {
                b.copy_rows(&ws.x, 0, &mut t.bufs[j], 0, n, d.n_embd)
                    .map_err(be)?;
            }
            match (&l.mixer, ls) {
                (Mixer::Recurrent(w), LayerState::Recurrent(s)) => b
                    .delta_net(&d.delta, w, &ws.x, s, &mut ws.y, n)
                    .map_err(be)?,
                (Mixer::Sparse(ad, w), LayerState::Sparse(s)) => b
                    .sparse_attention(ad, w, &ws.x, s, &mut ws.y, n)
                    .map_err(be)?,
                _ => unreachable!("state built by new_state"),
            }
            b.hc_combine_mix(
                hc,
                &l.ffn_mix,
                &mut ws.res,
                &ws.y,
                &mut ws.inject,
                &mut ws.x,
                n,
            )
            .map_err(be)?;
            if let Some(next) = self.layers.get(il + 1) {
                b.moe_prefetch(&d.moe, &next.ffn, &ws.x, n).map_err(be)?;
            }
            b.moe_ffn(&d.moe, &l.ffn, &ws.x, &mut ws.y, n).map_err(be)?;
            let hook = self.has_layer_hook(il);
            match self.layers.get(il + 1) {
                Some(next)
                    if !hook && self.engram.as_ref().is_none_or(|(el, _, _)| *el != il + 1) =>
                {
                    b.hc_combine_mix(
                        hc,
                        &next.attn_mix,
                        &mut ws.res,
                        &ws.y,
                        &mut ws.inject,
                        &mut ws.x,
                        n,
                    )
                    .map_err(be)?;
                    mixed = true;
                }
                _ => {
                    b.hc_combine(hc, &mut ws.res, &ws.y, &ws.inject, n)
                        .map_err(be)?;
                    if hook {
                        self.apply_layer_hook(il, &mut ws.res, &mut ws.last, n)?;
                    }
                }
            }
        }
        st.pos += n;
        if let Some(t) = &mut ws.taps {
            t.rows = n;
        }

        match logits {
            Logits::None => {}
            Logits::Last => {
                b.copy_rows(&ws.res, n - 1, &mut ws.last, 0, 1, hc.width())
                    .map_err(be)?;
                b.hc_mix(hc, &self.head_mix, &ws.last, &mut ws.x, None, 1)
                    .map_err(be)?;
                b.matmul(&self.output, &ws.x, &mut ws.logits, 1)
                    .map_err(be)?;
                b.download(&ws.logits, out).map_err(be)?;
            }
            Logits::Hidden => {
                b.copy_rows(&ws.res, n - 1, &mut ws.last, 0, 1, hc.width())
                    .map_err(be)?;
                b.hc_mix(hc, &self.head_mix, &ws.last, &mut ws.x, None, 1)
                    .map_err(be)?;
                b.download(&ws.x, out).map_err(be)?;
            }
            Logits::Argmax => {
                b.hc_mix(hc, &self.head_mix, &ws.res, &mut ws.x, None, n)
                    .map_err(be)?;
                let v = d.n_vocab;
                let mut best = vec![Vec::new(); LOGIT_ROWS];
                for r0 in (0..n).step_by(LOGIT_ROWS) {
                    let rows = LOGIT_ROWS.min(n - r0);
                    let src = if r0 == 0 {
                        &ws.x
                    } else {
                        b.copy_rows(&ws.x, r0, &mut ws.y, 0, rows, d.n_embd)
                            .map_err(be)?;
                        &ws.y
                    };
                    b.matmul_argmax(
                        &self.output,
                        src,
                        &mut ws.logits,
                        rows,
                        v,
                        &mut best[..rows],
                    )
                    .map_err(be)?;
                    for (o, top) in out[r0..r0 + rows].iter_mut().zip(&best) {
                        *o = top.first().map_or(0, |&(id, _)| id) as f32;
                    }
                }
            }
            Logits::All => {
                b.hc_mix(hc, &self.head_mix, &ws.res, &mut ws.x, None, n)
                    .map_err(be)?;
                let v = d.n_vocab;
                for r0 in (0..n).step_by(LOGIT_ROWS) {
                    let rows = LOGIT_ROWS.min(n - r0);
                    let src = if r0 == 0 {
                        &ws.x
                    } else {
                        b.copy_rows(&ws.x, r0, &mut ws.y, 0, rows, d.n_embd)
                            .map_err(be)?;
                        &ws.y
                    };
                    b.matmul(&self.output, src, &mut ws.logits, rows)
                        .map_err(be)?;
                    b.download(&ws.logits, &mut out[r0 * v..(r0 + rows) * v])
                        .map_err(be)?;
                }
            }
        }
        Ok(())
    }

    /// Layer-major prefill (`K2.4`): runs embed, Engram, DeltaNet, sparse attention and HC mixers
    /// in sub-chunks of `sub = ws.max_batch.min(LAYER_MAJOR_SUB)` tokens (bounding mixer scratch
    /// to ~90 MiB while keeping `ws` small for decode), and runs `moe_ffn` once per layer over all
    /// `n` tokens so routed experts stream over PCIe **once** per super-chunk instead of once per
    /// sub-chunk. Supports any `n >= 1` even when `n > ws.max_batch`.
    pub fn forward_layer_major(
        &self,
        st: &mut State<B>,
        ws: &mut Workspace<B>,
        tokens: &[u32],
        logits: Logits,
        out: &mut [f32],
    ) -> Result<(), GraphError<B::Error>> {
        ws.mtp_advanced = false;
        let (b, d) = (&self.backend, &self.dims);
        let n = tokens.len();
        if n == 0 {
            return Err(GraphError::Usage("batch of 0 tokens".into()));
        }
        let want = match logits {
            Logits::None => 0,
            Logits::Last => d.n_vocab,
            Logits::All => n * d.n_vocab,
            Logits::Hidden => d.n_embd,
            Logits::Argmax => n,
        };
        if out.len() != want {
            return Err(GraphError::Usage(format!(
                "{} logits for {logits:?} of {n} tokens, need {want}",
                out.len()
            )));
        }
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= d.n_vocab) {
            return Err(GraphError::Usage(format!(
                "token {t} ≥ n_vocab {}",
                d.n_vocab
            )));
        }
        let be = GraphError::Backend;
        let hc = &d.hc;
        // Always run mixer sub-chunks at up to `LAYER_MAJOR_SUB` (1024) so dense projections
        // amortize weight reads even when the decode workspace is small (e.g. `ws.max_batch=512`).
        let sub = LAYER_MAJOR_SUB.min(n);
        b.prepare_rows(n).map_err(be)?;

        if let (Some((_, p, w)), Some(es)) = (&self.engram, &st.engram) {
            b.engram_prefetch(p, w, tokens, es).map_err(be)?;
        }

        // Temporary full-sequence activation buffers freed back to the pool when prefill ends.
        let mut res_all = b.alloc(n * hc.width()).map_err(be)?;
        let mut x_all = b.alloc(n * d.n_embd).map_err(be)?;
        let mut y_all = b.alloc(n * d.n_embd).map_err(be)?;
        let mut inj_all = b.alloc(n * hc.count).map_err(be)?;
        let mut tmp_sub = if sub > ws.max_batch {
            Some((
                b.alloc(sub * hc.width()).map_err(be)?,
                b.alloc(sub * d.n_embd).map_err(be)?,
                b.alloc(sub * d.n_embd).map_err(be)?,
                b.alloc(sub * hc.count).map_err(be)?,
            ))
        } else {
            None
        };
        let (s_res, s_x, s_y, s_inj) = match tmp_sub.as_mut() {
            Some((r, x, y, i)) => (r, x, y, i),
            None => (&mut ws.res, &mut ws.x, &mut ws.y, &mut ws.inject),
        };

        for s0 in (0..n).step_by(sub) {
            let m = (n - s0).min(sub);
            b.embed(&self.tok_embd, &tokens[s0..s0 + m], s_x)
                .map_err(be)?;
            if st.has_media() {
                self.inject_media(st, st.pos + s0, m, s_x, 0)?;
            }
            b.hc_init(hc, s_x, s_res, m).map_err(be)?;
            b.copy_rows(s_res, 0, &mut res_all, s0, m, hc.width())
                .map_err(be)?;
        }

        let has_media = !st.media.is_empty();
        for (il, (l, ls)) in self.layers.iter().zip(&mut st.layers).enumerate() {
            // Phase A: Engram + attention/DeltaNet mixer + pre-FFN HC combine/mix in sub-chunks.
            for s0 in (0..n).step_by(sub) {
                let m = (n - s0).min(sub);
                b.copy_rows(&res_all, s0, s_res, 0, m, hc.width())
                    .map_err(be)?;
                if let (Some((el, p, w)), Some(es)) = (&self.engram, &mut st.engram)
                    && *el == il
                {
                    b.engram(p, w, &tokens[s0..s0 + m], es, s_res).map_err(be)?;
                }
                b.hc_mix(hc, &l.attn_mix, s_res, s_x, Some(s_inj), m)
                    .map_err(be)?;
                if let Some(t) = &mut ws.taps
                    && let Some(j) = t.at[il]
                    && s0 + m <= ws.max_batch
                {
                    b.copy_rows(s_x, 0, &mut t.bufs[j], s0, m, d.n_embd)
                        .map_err(be)?;
                }
                match (&l.mixer, &mut *ls) {
                    (Mixer::Recurrent(w), LayerState::Recurrent(s)) => {
                        b.delta_net(&d.delta, w, s_x, s, s_y, m).map_err(be)?
                    }
                    (Mixer::Sparse(ad, w), LayerState::Sparse(s)) => {
                        if has_media
                            && let Some(pos) = media::rope_positions(&st.media, st.pos + s0, m)
                        {
                            b.set_rope_positions(s, Some(pos)).map_err(be)?;
                        }
                        b.sparse_attention(ad, w, s_x, s, s_y, m).map_err(be)?;
                    }
                    _ => unreachable!("state built by new_state"),
                }
                b.hc_combine_mix(hc, &l.ffn_mix, s_res, s_y, s_inj, s_x, m)
                    .map_err(be)?;
                b.copy_rows(s_res, 0, &mut res_all, s0, m, hc.width())
                    .map_err(be)?;
                b.copy_rows(s_x, 0, &mut x_all, s0, m, d.n_embd)
                    .map_err(be)?;
                b.copy_rows(s_inj, 0, &mut inj_all, s0, m, hc.count)
                    .map_err(be)?;
            }
            // Phase B: MoE over ALL `n` tokens in one pass (streams uncached experts once).
            b.moe_ffn(&d.moe, &l.ffn, &x_all, &mut y_all, n)
                .map_err(be)?;
            // Phase C: elementwise residual combine over all `n` tokens (0 scratch).
            b.hc_combine(hc, &mut res_all, &y_all, &inj_all, n)
                .map_err(be)?;
            if self.has_layer_hook(il) {
                self.apply_layer_hook(il, &mut res_all, &mut ws.last, n)?;
            }
        }

        drop(tmp_sub);
        drop(x_all);
        drop(y_all);
        drop(inj_all);
        st.pos += n;
        if let Some(t) = &mut ws.taps {
            t.rows = n.min(ws.max_batch);
        }
        if let (Some(m), Some(ms)) = (&self.mtp, &mut st.mtp) {
            if ws.mtp.is_none() {
                ws.mtp = Some(self.mtp_ws(ws.max_batch)?);
            }
            let w = ws.mtp.as_mut().expect("made above");
            let chunk = MTP_BATCH.min(ws.max_batch);
            self.mtp_advance_from(m, ms, w, &res_all, tokens, chunk, b, be, hc.width())?;
            ws.mtp_advanced = true;
        }

        match logits {
            Logits::None => {}
            Logits::Last => {
                b.copy_rows(&res_all, n - 1, &mut ws.last, 0, 1, hc.width())
                    .map_err(be)?;
                b.hc_mix(hc, &self.head_mix, &ws.last, &mut ws.x, None, 1)
                    .map_err(be)?;
                b.matmul(&self.output, &ws.x, &mut ws.logits, 1)
                    .map_err(be)?;
                b.download(&ws.logits, out).map_err(be)?;
            }
            Logits::Hidden => {
                b.copy_rows(&res_all, n - 1, &mut ws.last, 0, 1, hc.width())
                    .map_err(be)?;
                b.hc_mix(hc, &self.head_mix, &ws.last, &mut ws.x, None, 1)
                    .map_err(be)?;
                b.download(&ws.x, out).map_err(be)?;
            }
            Logits::Argmax => {
                let v = d.n_vocab;
                let step = LOGIT_ROWS.min(ws.max_batch);
                let mut best = vec![Vec::new(); step];
                for r0 in (0..n).step_by(step) {
                    let rows = step.min(n - r0);
                    b.copy_rows(&res_all, r0, &mut ws.res, 0, rows, hc.width())
                        .map_err(be)?;
                    b.hc_mix(hc, &self.head_mix, &ws.res, &mut ws.x, None, rows)
                        .map_err(be)?;
                    b.matmul_argmax(
                        &self.output,
                        &ws.x,
                        &mut ws.logits,
                        rows,
                        v,
                        &mut best[..rows],
                    )
                    .map_err(be)?;
                    for (o, top) in out[r0..r0 + rows].iter_mut().zip(&best) {
                        *o = top.first().map_or(0, |&(id, _)| id) as f32;
                    }
                }
            }
            Logits::All => {
                let v = d.n_vocab;
                let step = LOGIT_ROWS.min(ws.max_batch);
                for r0 in (0..n).step_by(step) {
                    let rows = step.min(n - r0);
                    b.copy_rows(&res_all, r0, &mut ws.res, 0, rows, hc.width())
                        .map_err(be)?;
                    b.hc_mix(hc, &self.head_mix, &ws.res, &mut ws.x, None, rows)
                        .map_err(be)?;
                    b.matmul(&self.output, &ws.x, &mut ws.logits, rows)
                        .map_err(be)?;
                    b.download(&ws.logits, &mut out[r0 * v..(r0 + rows) * v])
                        .map_err(be)?;
                }
            }
        }
        Ok(())
    }

    /// Runs `tokens` and returns the top-`k` `(token_id, exact_logit)` candidates for every
    /// position in `out[0..tokens.len()]`, avoiding full-vocabulary downloads via `matmul_top_k`.
    pub fn forward_top_k(
        &self,
        st: &mut State<B>,
        ws: &mut Workspace<B>,
        tokens: &[u32],
        k: usize,
        out: &mut [Vec<(u32, f32)>],
    ) -> Result<(), GraphError<B::Error>> {
        let n = tokens.len();
        if out.len() < n {
            return Err(GraphError::Usage(format!(
                "{} output slots for forward_top_k of {n} tokens",
                out.len()
            )));
        }
        self.forward(st, ws, tokens, Logits::None, &mut [])?;
        let (b, d, hc, be) = (
            &self.backend,
            &self.dims,
            &self.dims.hc,
            GraphError::Backend,
        );
        b.hc_mix(hc, &self.head_mix, &ws.res, &mut ws.x, None, n)
            .map_err(be)?;
        let v = d.n_vocab;
        for r0 in (0..n).step_by(LOGIT_ROWS) {
            let rows = LOGIT_ROWS.min(n - r0);
            let src = if r0 == 0 {
                &ws.x
            } else {
                b.copy_rows(&ws.x, r0, &mut ws.y, 0, rows, d.n_embd)
                    .map_err(be)?;
                &ws.y
            };
            b.matmul_top_k(
                &self.output,
                src,
                &mut ws.logits,
                rows,
                v,
                k,
                &mut out[r0..r0 + rows],
            )
            .map_err(be)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_bytes_round_trip() {
        let cp = Checkpoint {
            layers: vec![
                LayerMark::Recurrent(vec![1.0, -2.5, 3.25]),
                LayerMark::Sparse(AttentionMark {
                    len: 13,
                    raw: vec![0.5; 4],
                }),
            ],
            engram: Some(EngramMark {
                prev: vec![Some(7), None],
                conv: vec![9.0, 8.0],
            }),
            pos: 13,
        };
        let b = cp.to_bytes();
        let back = Checkpoint::from_bytes(&b).expect("valid");
        assert_eq!(back.to_bytes(), b);
        assert_eq!(back.pos, 13);
        // Truncated or extended data is refused.
        assert!(Checkpoint::from_bytes(&b[..b.len() - 1]).is_none());
        let mut longer = b.clone();
        longer.push(0);
        assert!(Checkpoint::from_bytes(&longer).is_none());
        assert!(Checkpoint::from_bytes(&[]).is_none());
    }
}
