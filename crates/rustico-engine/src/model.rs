//! [`Forward`] for the production graph ([`rustico_model::qwen4exp::Model`]) on any backend.

use rustico_backend::Backend;
use rustico_model::qwen4exp::{
    Checkpoint, GraphError, LOGIT_ROWS, Logits, Model, State, Workspace,
};
use rustico_spec::block::{BlockDrafter, DraftError, DraftTarget};

use crate::scheduler::Forward;

/// A model with its activation workspace, shared by every slot (one forward pass at a time).
pub struct ModelRunner<'a, 'm, B: Backend + 'm> {
    model: &'a Model<'m, B>,
    ws: Workspace<B>,
    /// Maximum single-sequence prefill super-chunk (`>= ws.max_batch()`): passes exceeding
    /// `ws.max_batch()` use [`Model::forward_layer_major`] without bloating the permanent decode
    /// workspace (`K2.4`).
    prefill_max: usize,
    /// A block drafter fed by the model's feature taps ([`Self::with_drafter`]).
    drafter: Option<&'a dyn BlockDrafter>,
    /// The last pass's features (host rows).
    feat: Vec<f32>,
}

/// The target's embedding and head, for a drafter, through the runner's workspace.
struct Target<'r, 'm, B: Backend + 'm> {
    model: &'r Model<'m, B>,
    ws: &'r mut Workspace<B>,
}

impl<'m, B: Backend + 'm> DraftTarget for Target<'_, 'm, B> {
    fn embed(&mut self, tokens: &[u32], out: &mut [f32]) -> Result<(), DraftError> {
        let e = self.model.dims.n_embd;
        let step = self.ws.max_batch();
        for (t, o) in tokens.chunks(step).zip(out.chunks_mut(step * e)) {
            self.model
                .embed_rows(self.ws, t, o)
                .map_err(|e| DraftError(format!("target embedding: {e}")))?;
        }
        Ok(())
    }

    fn head_top_k(
        &mut self,
        h: &[f32],
        k: usize,
        out: &mut [Vec<(u32, f32)>],
    ) -> Result<(), DraftError> {
        let e = self.model.dims.n_embd;
        let step = self.ws.max_batch().min(LOGIT_ROWS);
        for (x, o) in h.chunks(step * e).zip(out.chunks_mut(step)) {
            self.model
                .head_rows_top_k(self.ws, x, k, o)
                .map_err(|e| DraftError(format!("target head: {e}")))?;
        }
        Ok(())
    }
}

impl<'a, 'm, B: Backend + 'm> ModelRunner<'a, 'm, B> {
    /// A workspace for forward passes of up to `max_batch` tokens.
    pub fn new(model: &'a Model<'m, B>, max_batch: usize) -> Result<Self, GraphError<B::Error>> {
        Self::new_with_prefill(model, max_batch, max_batch)
    }

    /// Keeps the permanent workspace at `ws_batch` tokens while allowing single-sequence idle
    /// prefills up to `prefill_max` tokens via [`Model::forward_layer_major`] (`K2.4`).
    pub fn new_with_prefill(
        model: &'a Model<'m, B>,
        ws_batch: usize,
        prefill_max: usize,
    ) -> Result<Self, GraphError<B::Error>> {
        Ok(Self {
            ws: model.workspace(ws_batch)?,
            prefill_max: prefill_max.max(ws_batch),
            model,
            drafter: None,
            feat: Vec::new(),
        })
    }

    /// Attaches a block drafter: the model captures its features from now on (every
    /// single-sequence pass), and [`Forward::block_draft`] works.
    pub fn with_drafter(mut self, d: &'a dyn BlockDrafter) -> Result<Self, GraphError<B::Error>> {
        self.model.enable_taps(&mut self.ws, d.target_layers())?;
        self.drafter = Some(d);
        Ok(self)
    }

    /// The features of the pass that just ran over `st`'s last rows into its drafter context.
    fn observe(&mut self, st: &mut State<B>) -> Result<(), GraphError<B::Error>> {
        let Some(d) = self.drafter else {
            return Ok(());
        };
        let rows = self.model.read_taps(&self.ws, &mut self.feat)?;
        if rows == 0 {
            return Ok(());
        }
        let ctx = st.drafter.get_or_insert_with(|| d.new_context());
        d.observe(ctx, st.pos - rows, &self.feat)
            .map_err(|e| GraphError::Usage(format!("drafter: {e}")))
    }

    pub fn model(&self) -> &'a Model<'m, B> {
        self.model
    }
}

impl<'m, B: Backend + 'm> Forward for ModelRunner<'_, 'm, B>
where
    B::Error: std::error::Error + Send + Sync + 'static,
{
    type State = State<B>;
    type Checkpoint = Checkpoint;
    type Error = GraphError<B::Error>;

    fn n_vocab(&self) -> usize {
        self.model.dims.n_vocab
    }

    fn max_batch(&self) -> usize {
        self.prefill_max
    }

    fn new_state(&mut self) -> Result<State<B>, Self::Error> {
        self.model.new_state()
    }

    fn make_room(&mut self, bytes: usize) -> bool {
        self.model.make_room(bytes).unwrap_or(false)
    }

    fn forward(
        &mut self,
        st: &mut State<B>,
        tokens: &[u32],
        logits: Option<&mut [f32]>,
    ) -> Result<(), Self::Error> {
        let use_lm = tokens.len() > self.ws.max_batch();
        match (use_lm, logits) {
            (true, Some(out)) => {
                self.model
                    .forward_layer_major(st, &mut self.ws, tokens, Logits::Last, out)
            }
            (true, None) => {
                self.model
                    .forward_layer_major(st, &mut self.ws, tokens, Logits::None, &mut [])
            }
            (false, Some(out)) => self
                .model
                .forward(st, &mut self.ws, tokens, Logits::Last, out),
            (false, None) => self
                .model
                .forward(st, &mut self.ws, tokens, Logits::None, &mut []),
        }?;
        self.observe(st)?;
        self.model.mtp_advance(st, &mut self.ws, tokens)
    }

    fn forward_argmax(
        &mut self,
        st: &mut State<B>,
        tokens: &[u32],
    ) -> Result<Option<u32>, Self::Error> {
        if tokens.len() != 1 {
            return Ok(None);
        }
        let mut best = [0.0f32];
        self.model
            .forward(st, &mut self.ws, tokens, Logits::Argmax, &mut best)?;
        self.observe(st)?;
        self.model.mtp_advance(st, &mut self.ws, tokens)?;
        Ok(Some(best[0] as u32))
    }

    fn forward_top_k(
        &mut self,
        st: &mut State<B>,
        tokens: &[u32],
        k: usize,
    ) -> Result<Option<Vec<(u32, f32)>>, Self::Error> {
        if tokens.len() != 1 || k == 0 {
            return Ok(None);
        }
        let mut out = [Vec::new()];
        self.model
            .forward_top_k(st, &mut self.ws, tokens, k, &mut out)?;
        self.observe(st)?;
        self.model.mtp_advance(st, &mut self.ws, tokens)?;
        Ok(Some(std::mem::take(&mut out[0])))
    }

    fn embed_dim(&self) -> usize {
        self.model.dims.n_embd
    }

    fn forward_embed(
        &mut self,
        st: &mut State<B>,
        tokens: &[u32],
        out: &mut [f32],
    ) -> Result<(), Self::Error> {
        // The state is thrown away afterwards: no drafter features, no MTP step.
        self.model
            .forward(st, &mut self.ws, tokens, Logits::Hidden, out)
    }

    fn forward_batch(
        &mut self,
        items: &mut [(&mut State<B>, &[u32])],
        logits: &mut [f32],
    ) -> Result<(), Self::Error> {
        self.model.forward_multi(items, &mut self.ws, logits)?;
        // A single sequence leaves its residuals in the workspace: the draft head follows it.
        // With several, the head falls behind (its drafts get worse, never wrong).
        if let [(st, tokens)] = items {
            self.observe(st)?;
            self.model.mtp_advance(st, &mut self.ws, tokens)?;
        }
        Ok(())
    }

    fn block_draft_supported(&self) -> bool {
        self.drafter.is_some()
    }

    fn block_draft(
        &mut self,
        st: &mut State<B>,
        last: u32,
        k: usize,
        out: &mut Vec<u32>,
    ) -> Result<(), Self::Error> {
        out.clear();
        let Some(d) = self.drafter else {
            return Ok(());
        };
        let ctx = st.drafter.get_or_insert_with(|| d.new_context());
        let mut t = Target {
            model: self.model,
            ws: &mut self.ws,
        };
        let r = d
            .draft(ctx, &mut t, last, st.pos, k)
            .map_err(|e| GraphError::Usage(format!("drafter: {e}")))?;
        out.extend(r.tokens);
        Ok(())
    }

    fn media_supported(&self) -> bool {
        true
    }

    fn attach_media(
        &mut self,
        st: &mut State<B>,
        media: &[rustico_model::qwen4exp::Media],
    ) -> Result<(), Self::Error> {
        for m in media {
            st.push_media(m.clone()).map_err(GraphError::Usage)?;
        }
        Ok(())
    }

    fn mtp_supported(&self) -> bool {
        self.model.has_mtp()
    }

    fn mtp_draft(
        &mut self,
        st: &mut State<B>,
        last: u32,
        k: usize,
        min_p: f32,
        out: &mut Vec<u32>,
    ) -> Result<(), Self::Error> {
        self.model.mtp_draft(st, &mut self.ws, last, k, min_p, out)
    }

    fn mtp_draft_sampled(
        &mut self,
        st: &mut State<B>,
        last: u32,
        k: usize,
        top_k: usize,
        min_p: f32,
        sampler: &mut crate::Sampler,
        out: &mut Vec<u32>,
        dists: &mut Vec<Vec<(u32, f32)>>,
    ) -> Result<bool, Self::Error> {
        // Early-exit thresholds for sampled (`temperature > 0`) MTP drafting:
        // 1. Before drawing `tok`: `max_p = max_x q(x)` depends ONLY on the prefix (deterministic
        //    given `q`), so stopping before drawing when `min_p > 0 && max_p < min_p` is a
        //    prefix-measurable stopping rule that preserves exact Leviathan target sampling while
        //    skipping uncertain drafts on hybrid GPUs where each extra verify token is costly.
        // 2. After pushing `tok`: stop extending the chain once cumulative draft confidence
        //    `cum_q < stop_p` (`max(min_p, RUSTICO_MTP_SAMPLED_STOP_P)`, default `0.25`).
        static STOP_P: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let env_stop_p = *STOP_P.get_or_init(|| {
            std::env::var("RUSTICO_MTP_SAMPLED_STOP_P")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.25)
        });
        let stop_p = env_stop_p.max(min_p);
        out.clear();
        dists.clear();
        let mut cum_q = 1.0f32;
        self.model
            .mtp_draft_sampled(st, &mut self.ws, last, k, top_k, |cands| {
                if cands.is_empty() {
                    return None;
                }
                let q = sampler.distribution_candidates(cands);
                if q.is_empty() {
                    return None;
                }
                if min_p > 0.0 {
                    let max_p = q.iter().map(|&(_, pr)| pr).fold(0.0f32, f32::max);
                    if max_p < min_p {
                        return None;
                    }
                }
                let tok = sampler.draw_probs(&q);
                let p_tok = q
                    .iter()
                    .find_map(|&(id, pr)| (id == tok).then_some(pr))
                    .unwrap_or(0.0);
                out.push(tok);
                dists.push(q);
                cum_q *= p_tok;
                if stop_p > 0.0 && cum_q < stop_p {
                    None
                } else {
                    Some(tok)
                }
            })?;
        Ok(true)
    }

    fn spec_advance(&mut self, st: &mut State<B>, tokens: &[u32]) -> Result<(), Self::Error> {
        self.model.mtp_advance(st, &mut self.ws, tokens)
    }

    fn prefetch_next(&mut self, st: &State<B>, tokens: &[u32]) {
        // A failed hint changes nothing: the pass reads the rows itself.
        let _ = self.model.prefetch_next(st, tokens);
    }

    fn checkpoint(&mut self, st: &State<B>) -> Result<Checkpoint, Self::Error> {
        self.model.checkpoint(st)
    }

    fn rewind(&mut self, st: &mut State<B>, cp: &Checkpoint) -> Result<(), Self::Error> {
        self.model.rewind(st, cp)
    }

    fn device_report(&self) -> rustico_backend::DeviceReport {
        self.model.backend().report()
    }

    fn spec_supported(&self) -> bool {
        true
    }

    fn spec_begin(&mut self, st: &mut State<B>) -> Result<(), Self::Error> {
        self.model.spec_begin(st)
    }

    fn spec_rollback(&mut self, st: &mut State<B>) -> Result<(), Self::Error> {
        self.model.spec_rollback(st)
    }

    fn spec_commit(&mut self, st: &mut State<B>) {
        self.model.spec_commit(st);
    }

    fn verify(
        &mut self,
        st: &mut State<B>,
        tokens: &[u32],
        logits: &mut [f32],
    ) -> Result<(), Self::Error> {
        let captured = self.model.spec_capture(st, tokens.len(), true)?;
        let r = self
            .model
            .forward(st, &mut self.ws, tokens, Logits::All, logits);
        if captured {
            self.model.spec_capture(st, tokens.len(), false)?;
        }
        r?;
        // every row's features: a later draft drops the rejected ones (positions ≥ its start)
        self.observe(st)
    }

    fn verify_argmax(
        &mut self,
        st: &mut State<B>,
        tokens: &[u32],
        ids: &mut [u32],
    ) -> Result<bool, Self::Error> {
        let mut best = vec![0.0f32; tokens.len()];
        let captured = self.model.spec_capture(st, tokens.len(), true)?;
        let r = self
            .model
            .forward(st, &mut self.ws, tokens, Logits::Argmax, &mut best);
        if captured {
            self.model.spec_capture(st, tokens.len(), false)?;
        }
        r?;
        for (o, &b) in ids.iter_mut().zip(&best) {
            *o = b as u32;
        }
        self.observe(st)?;
        Ok(true)
    }

    fn verify_top_k(
        &mut self,
        st: &mut State<B>,
        tokens: &[u32],
        k: usize,
        out: &mut [Vec<(u32, f32)>],
    ) -> Result<bool, Self::Error> {
        if k == 0 {
            return Ok(false);
        }
        let captured = self.model.spec_capture(st, tokens.len(), true)?;
        let r = self.model.forward_top_k(st, &mut self.ws, tokens, k, out);
        if captured {
            self.model.spec_capture(st, tokens.len(), false)?;
        }
        r?;
        self.observe(st)?;
        Ok(true)
    }

    fn spec_restore(
        &mut self,
        st: &mut State<B>,
        tokens: &[u32],
        m: usize,
    ) -> Result<bool, Self::Error> {
        if !self.model.spec_restore(st, m)? {
            return Ok(false);
        }
        // The MTP block follows the kept tokens (their residuals are still in the workspace).
        self.model.mtp_advance(st, &mut self.ws, &tokens[..=m])?;
        Ok(true)
    }

    fn prefix_cache_supported(&self) -> bool {
        true
    }

    fn block_align(&self) -> usize {
        self.model.kv_block_align()
    }

    fn export_kv(&mut self, st: &State<B>, from: usize, to: usize) -> Result<Vec<u8>, Self::Error> {
        self.model.export_kv(st, from, to)
    }

    fn import_kv(
        &mut self,
        st: &mut State<B>,
        from: usize,
        data: &[u8],
    ) -> Result<(), Self::Error> {
        self.model.import_kv(st, from, data)
    }

    fn restore_recurrent(&mut self, st: &mut State<B>, cp: &Checkpoint) -> Result<(), Self::Error> {
        self.model.restore_recurrent(st, cp)
    }

    fn encode_checkpoint(&self, cp: &Checkpoint) -> Option<Vec<u8>> {
        Some(cp.to_bytes())
    }

    fn decode_checkpoint(&self, bytes: &[u8]) -> Option<Checkpoint> {
        Checkpoint::from_bytes(bytes)
    }

    fn checkpoint_bytes(&self, cp: &Checkpoint) -> usize {
        cp.bytes()
    }
}
