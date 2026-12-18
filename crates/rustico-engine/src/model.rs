//! [`Forward`] for the production graph ([`rustico_model::qwen4exp::Model`]) on any backend.

use rustico_backend::Backend;
use rustico_model::qwen4exp::{Checkpoint, GraphError, Logits, Model, State, Workspace};

use crate::scheduler::Forward;

/// A model with its activation workspace, shared by every slot (one forward pass at a time).
pub struct ModelRunner<'a, 'm, B: Backend + 'm> {
    model: &'a Model<'m, B>,
    ws: Workspace<B>,
}

impl<'a, 'm, B: Backend + 'm> ModelRunner<'a, 'm, B> {
    /// A workspace for forward passes of up to `max_batch` tokens.
    pub fn new(model: &'a Model<'m, B>, max_batch: usize) -> Result<Self, GraphError<B::Error>> {
        Ok(Self {
            ws: model.workspace(max_batch)?,
            model,
        })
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
        self.ws.max_batch()
    }

    fn new_state(&mut self) -> Result<State<B>, Self::Error> {
        self.model.new_state()
    }

    fn forward(
        &mut self,
        st: &mut State<B>,
        tokens: &[u32],
        logits: Option<&mut [f32]>,
    ) -> Result<(), Self::Error> {
        match logits {
            Some(out) => self
                .model
                .forward(st, &mut self.ws, tokens, Logits::Last, out),
            None => self
                .model
                .forward(st, &mut self.ws, tokens, Logits::None, &mut []),
        }?;
        self.model.mtp_advance(st, &mut self.ws, tokens)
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
            self.model.mtp_advance(st, &mut self.ws, tokens)?;
        }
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

    fn spec_advance(&mut self, st: &mut State<B>, tokens: &[u32]) -> Result<(), Self::Error> {
        self.model.mtp_advance(st, &mut self.ws, tokens)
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
        r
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
