//! Block drafters (DFlash 2): one pass proposes a whole chain of tokens, conditioned on
//! features the target model captures at some of its layers.
//!
//! The engine owns the target; a drafter reaches the target's embedding table and output head
//! through [`DraftTarget`], and keeps its per-sequence memory (the context keys and values of
//! the verified positions) in an opaque [`DraftContext`] that the engine stores with each
//! sequence. The drafter only proposes: the target verifies every token, so the output is the
//! target's whatever the drafter says.

use std::any::Any;

/// A drafter's failure (shapes, a target call that failed).
#[derive(Debug, Clone, thiserror::Error)]
#[error("{0}")]
pub struct DraftError(pub String);

/// The target model's parts a block drafter borrows.
pub trait DraftTarget {
    /// The token embeddings of `tokens` into `out` (`tokens.len() × hidden`).
    fn embed(&mut self, tokens: &[u32], out: &mut [f32]) -> Result<(), DraftError>;
    /// The output head on hidden rows `h` (`rows × hidden`): the `k` best logits of row `r` into
    /// `out[r]` as `(token, logit)`, best first, ties to the lower token.
    fn head_top_k(
        &mut self,
        h: &[f32],
        k: usize,
        out: &mut [Vec<(u32, f32)>],
    ) -> Result<(), DraftError>;
}

/// A drafter's memory of one sequence, made by [`BlockDrafter::new_context`].
pub type DraftContext = Box<dyn Any + Send>;

/// What one draft pass gives.
#[derive(Debug, Clone, Default)]
pub struct Draft {
    /// The proposed tokens after the anchor, in order.
    pub tokens: Vec<u32>,
}

pub trait BlockDrafter {
    /// Target layers (0-based) whose features the drafter reads, in feature order.
    fn target_layers(&self) -> &[usize];
    /// Rows of a block: the anchor and at most `block() - 1` drafts.
    fn block(&self) -> usize;
    /// An empty context for a new sequence.
    fn new_context(&self) -> DraftContext;
    /// The target's features of positions `pos0 ..` (`rows × features × hidden`, rows of
    /// [`Self::target_layers`] in order) enter the context. Positions at or past `pos0` the
    /// context already has are replaced; a gap before `pos0` drops what came before.
    fn observe(
        &self,
        ctx: &mut DraftContext,
        pos0: usize,
        features: &[f32],
    ) -> Result<(), DraftError>;
    /// Up to `n` tokens that may follow `anchor`, the token at position `start` (not run by the
    /// target yet). Context rows at `start` and after are dropped first (a rejected draft's).
    fn draft(
        &self,
        ctx: &mut DraftContext,
        target: &mut dyn DraftTarget,
        anchor: u32,
        start: usize,
        n: usize,
    ) -> Result<Draft, DraftError>;
}
