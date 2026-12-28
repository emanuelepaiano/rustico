//! Request scheduler: slots, queue, chunked prefill interleaved with decode, cancellation.
//!
//! The scheduler owns a fixed number of **slots**; each holds the state of one sequence (KV cache,
//! recurrent states) and, while busy, one request. Requests wait in a FIFO queue until a slot is
//! free (higher [`Request::priority`] first, FIFO among equals; at most
//! [`SchedulerConfig::max_queue`] waiting, beyond that [`Client::submit`] refuses with
//! [`SubmitError::QueueFull`]). Every [`Scheduler::step`]:
//!
//! 1. takes new requests and drops the cancelled ones;
//! 2. admits queued requests into free slots, preferring the slot whose cached tokens are a
//!    prefix of the prompt (a chat that goes on: only the new tokens are evaluated);
//! 3. runs, in **one forward pass** ([`Forward::forward_batch`]), one decode token for every slot
//!    that is generating and at most `prefill_chunk` prompt tokens (capped by the room
//!    [`Forward::max_batch`] leaves) of the slots still reading their prompt, highest priority
//!    first (the oldest among equals); more passes when the decoding slots alone exceed it.
//!
//! So a long prompt never stalls the requests that are already generating for more than one chunk,
//! and the weights a pass reads (the experts above all) serve every sequence of the batch
//! (continuous batching).
//!
//! The model is reached through [`Forward`], so the scheduler is tested with a fake model.
//! [`Scheduler::run`] is the blocking loop fed by [`Client`]s from other threads; each request
//! streams [`Event`]s on its own channel and is cancelled by [`RequestHandle::cancel`] or by
//! dropping the handle.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rustico_kv::disk::{BlockFile, DiskCache, DiskStats};
use rustico_kv::prefix::{PrefixCache, PrefixStats, chain_keys};
pub use rustico_model::qwen4exp::Media;
use rustico_spec::ngram::{NgramCache, NgramSet, NgramStats};

use crate::sampler::{Sampler, SamplerParams};

/// A model the scheduler can run: one sequence per forward pass.
pub trait Forward {
    /// The state of one sequence.
    type State;
    /// A sequence at one position, to come back to (see [`Forward::rewind`]).
    type Checkpoint;
    type Error: std::error::Error + Send + Sync + 'static;

    fn n_vocab(&self) -> usize;
    /// Most tokens per forward pass.
    fn max_batch(&self) -> usize;
    /// An empty sequence.
    fn new_state(&mut self) -> Result<Self::State, Self::Error>;
    /// Called between passes after one failed: if it was for lack of memory, frees `bytes` of what
    /// the model can spare. Whether trying again makes sense (default: no).
    fn make_room(&mut self, _bytes: usize) -> bool {
        false
    }
    /// Runs `tokens` (the next positions of `st`); with `logits`, writes the last token's logits
    /// (`n_vocab`) into it.
    fn forward(
        &mut self,
        st: &mut Self::State,
        tokens: &[u32],
        logits: Option<&mut [f32]>,
    ) -> Result<(), Self::Error>;
    /// Like [`Self::forward`] for one token, but returns only the index of the largest logit (ties
    /// to the lower index), selected on the device: no logits download. `Ok(None)`: not supported
    /// (nothing was run), use [`Self::forward`].
    fn forward_argmax(
        &mut self,
        _st: &mut Self::State,
        _tokens: &[u32],
    ) -> Result<Option<u32>, Self::Error> {
        Ok(None)
    }
    /// Like [`Self::forward`] for one token, returning only the top-`k` `(token_id, exact_logit)`
    /// candidates selected on device (no full-vocabulary logits download). `Ok(None)`: not
    /// supported (nothing was run), use [`Self::forward`].
    fn forward_top_k(
        &mut self,
        _st: &mut Self::State,
        _tokens: &[u32],
        _k: usize,
    ) -> Result<Option<Vec<(u32, f32)>>, Self::Error> {
        Ok(None)
    }
    /// Size of the vectors [`Self::forward_embed`] writes (0: the model cannot embed).
    fn embed_dim(&self) -> usize {
        0
    }
    /// Like [`Self::forward`], but writes the last token's final hidden state (`embed_dim`).
    fn forward_embed(
        &mut self,
        _st: &mut Self::State,
        _tokens: &[u32],
        _out: &mut [f32],
    ) -> Result<(), Self::Error> {
        unreachable!("embed_dim is 0")
    }
    /// `tokens` are the next prompt tokens of `st`: what they need from disk can be read while the
    /// device still works on the pass just enqueued (default: nothing).
    fn prefetch_next(&mut self, _st: &Self::State, _tokens: &[u32]) {}
    /// The sequence `st` at its current position.
    fn checkpoint(&mut self, st: &Self::State) -> Result<Self::Checkpoint, Self::Error>;
    /// Brings `st` back to `cp`, taken from it earlier (and not rewound to before it since).
    fn rewind(&mut self, st: &mut Self::State, cp: &Self::Checkpoint) -> Result<(), Self::Error>;

    /// Memory and cache gauges of the device, for monitoring (default: nothing).
    fn device_report(&self) -> rustico_backend::DeviceReport {
        rustico_backend::DeviceReport::default()
    }

    // ---- speculative decoding (optional) -------------------------------------------------------

    /// Whether [`Self::spec_begin`] / [`Self::spec_rollback`] / [`Self::verify`] work.
    fn spec_supported(&self) -> bool {
        false
    }
    /// Remembers `st` as it is, cheaply, for one [`Self::spec_rollback`].
    fn spec_begin(&mut self, _st: &mut Self::State) -> Result<(), Self::Error> {
        unreachable!("spec_supported is false")
    }
    /// Back to the state of the last [`Self::spec_begin`].
    fn spec_rollback(&mut self, _st: &mut Self::State) -> Result<(), Self::Error> {
        unreachable!("spec_supported is false")
    }
    /// Keeps the state as it is (the begin is not needed any more).
    fn spec_commit(&mut self, _st: &mut Self::State) {}
    /// Runs `tokens` like [`Self::forward`] but writes the logits of **every** position into
    /// `logits` (`tokens.len() × n_vocab`).
    fn verify(
        &mut self,
        _st: &mut Self::State,
        _tokens: &[u32],
        _logits: &mut [f32],
    ) -> Result<(), Self::Error> {
        unreachable!("spec_supported is false")
    }

    /// Like [`Self::verify`] but only the greedy choice of every position: `ids[j]` is the
    /// index of the largest logit after `tokens[j]` (ties to the lower index). `Ok(false)`: not
    /// supported (nothing was run), use [`Self::verify`].
    fn verify_argmax(
        &mut self,
        _st: &mut Self::State,
        _tokens: &[u32],
        _ids: &mut [u32],
    ) -> Result<bool, Self::Error> {
        Ok(false)
    }

    /// Like [`Self::verify`] returning only the top-`k` `(token_id, exact_logit)` candidates of
    /// every position in `out[0..tokens.len()]`. `Ok(false)`: not supported, use [`Self::verify`].
    fn verify_top_k(
        &mut self,
        _st: &mut Self::State,
        _tokens: &[u32],
        _k: usize,
        _out: &mut [Vec<(u32, f32)>],
    ) -> Result<bool, Self::Error> {
        Ok(false)
    }

    /// Whether [`Self::mtp_draft`] works (the model has an MTP block and states made now have
    /// its cache).
    fn mtp_supported(&self) -> bool {
        false
    }
    /// Up to `k` tokens that may follow `last` (not run yet), from the model's own draft head.
    fn mtp_draft(
        &mut self,
        _st: &mut Self::State,
        _last: u32,
        _k: usize,
        _min_p: f32,
        _out: &mut Vec<u32>,
    ) -> Result<(), Self::Error> {
        unreachable!("mtp_supported is false")
    }
    /// Like [`Self::mtp_draft`] for sampled (`temperature > 0`) speculative decoding: drafts up
    /// to `k` tokens by sampling each step from the draft head's top-`top_k` distribution `q`,
    /// recording both `out` and per-step `dists`. `Ok(false)`: fall back to [`Self::mtp_draft`].
    #[allow(clippy::too_many_arguments)]
    fn mtp_draft_sampled(
        &mut self,
        _st: &mut Self::State,
        _last: u32,
        _k: usize,
        _top_k: usize,
        _min_p: f32,
        _sampler: &mut Sampler,
        _out: &mut Vec<u32>,
        _dists: &mut Vec<Vec<(u32, f32)>>,
    ) -> Result<bool, Self::Error> {
        Ok(false)
    }
    /// Whether [`Self::block_draft`] works (a block drafter such as DFlash 2 is attached).
    fn block_draft_supported(&self) -> bool {
        false
    }
    /// Up to `k` tokens that may follow `last` (not run yet), from the block drafter: one pass
    /// for the whole chain.
    fn block_draft(
        &mut self,
        _st: &mut Self::State,
        _last: u32,
        _k: usize,
        _out: &mut Vec<u32>,
    ) -> Result<(), Self::Error> {
        unreachable!("block_draft_supported is false")
    }
    /// After a [`Self::verify`] pass over `tokens` of which only the first `m + 1` are kept: goes
    /// to the state after them without running them again. `false` (nothing changed): not
    /// possible this time; the caller does [`Self::spec_rollback`] and runs the kept tokens.
    fn spec_restore(
        &mut self,
        _st: &mut Self::State,
        _tokens: &[u32],
        _m: usize,
    ) -> Result<bool, Self::Error> {
        Ok(false)
    }
    /// Tells the draft head that the last [`Self::verify`] pass over `tokens` was kept whole
    /// (a [`Self::forward`] keeps it up to date by itself).
    fn spec_advance(&mut self, _st: &mut Self::State, _tokens: &[u32]) -> Result<(), Self::Error> {
        Ok(())
    }

    // ---- prefix cache (optional) ---------------------------------------------------------------

    /// Whether [`Self::export_kv`], [`Self::import_kv`] and [`Self::restore_recurrent`] work.
    fn prefix_cache_supported(&self) -> bool {
        false
    }
    /// Tokens a cached block must be a multiple of (the attention's pooling block).
    fn block_align(&self) -> usize {
        1
    }
    /// The KV rows `from..to` of `st` as an opaque blob.
    fn export_kv(
        &mut self,
        _st: &Self::State,
        _from: usize,
        _to: usize,
    ) -> Result<Vec<u8>, Self::Error> {
        unreachable!("prefix_cache_supported is false")
    }
    /// Appends rows from [`Self::export_kv`] at `from` (the length of `st`'s caches).
    fn import_kv(
        &mut self,
        _st: &mut Self::State,
        _from: usize,
        _data: &[u8],
    ) -> Result<(), Self::Error> {
        unreachable!("prefix_cache_supported is false")
    }
    /// Loads the recurrent states of `cp` into `st`, whose KV rows (up to `cp`'s position) came
    /// from [`Self::import_kv`], and sets its position.
    fn restore_recurrent(
        &mut self,
        _st: &mut Self::State,
        _cp: &Self::Checkpoint,
    ) -> Result<(), Self::Error> {
        unreachable!("prefix_cache_supported is false")
    }
    /// A checkpoint as bytes, for the disk cache and slot files (`None`: not persistable).
    fn encode_checkpoint(&self, _cp: &Self::Checkpoint) -> Option<Vec<u8>> {
        None
    }
    /// Inverse of [`Self::encode_checkpoint`]; `None` if the bytes are not a valid checkpoint.
    fn decode_checkpoint(&self, _bytes: &[u8]) -> Option<Self::Checkpoint> {
        None
    }
    /// Host bytes a checkpoint holds (for the cache budget).
    fn checkpoint_bytes(&self, _cp: &Self::Checkpoint) -> usize {
        0
    }

    /// Whether requests may carry images ([`Request::media`]).
    fn media_supported(&self) -> bool {
        false
    }
    /// Registers the images of a request on its fresh state, before the prompt runs.
    fn attach_media(&mut self, _st: &mut Self::State, _media: &[Media]) -> Result<(), Self::Error> {
        unreachable!("media_supported is false")
    }

    /// Runs several sequences in one pass (at most [`Self::max_batch`] tokens in all): for each
    /// `(state, tokens)`, the logits of its last token into `logits[i·n_vocab ..]`. Each gets
    /// what [`Self::forward`] would give it alone. Default: one pass per sequence. On an error
    /// every state of the batch may have advanced partly.
    fn forward_batch(
        &mut self,
        items: &mut [(&mut Self::State, &[u32])],
        logits: &mut [f32],
    ) -> Result<(), Self::Error> {
        let v = self.n_vocab();
        for ((st, tokens), out) in items.iter_mut().zip(logits.chunks_mut(v)) {
            self.forward(st, tokens, Some(out))?;
        }
        Ok(())
    }
}

/// What a client asks for.
#[derive(Clone, Debug)]
pub struct Request {
    pub prompt: Vec<u32>,
    /// Tokens to generate at most.
    pub max_tokens: usize,
    pub sampler: SamplerParams,
    /// Tokens that end the generation (end-of-generation ids); they are reported, then the
    /// request finishes with [`FinishReason::Stop`].
    pub stop_tokens: Vec<u32>,
    /// Added to the logits of these tokens before sampling.
    pub logit_bias: Vec<(u32, f32)>,
    /// Higher first: admission into a slot and the prefill chunk of each step (0: default).
    pub priority: i32,
    /// Report the log-probability of each generated token and of this many most likely ones
    /// ([`Event::Logprobs`]); 0: off.
    pub top_logprobs: usize,
    /// Images: their embeddings replace the prompt tokens at `start ..` (see [`Media`]). A request
    /// with images starts from an empty state and neither uses nor feeds the prefix caches.
    pub media: Vec<Media>,
    /// The generated text must follow this grammar (JSON schema, GBNF).
    pub constraint: Option<std::sync::Arc<crate::grammar::Constraint>>,
}

impl Request {
    pub fn new(prompt: Vec<u32>, max_tokens: usize, sampler: SamplerParams) -> Self {
        Self {
            prompt,
            max_tokens,
            sampler,
            stop_tokens: Vec::new(),
            logit_bias: Vec::new(),
            priority: 0,
            top_logprobs: 0,
            media: Vec::new(),
            constraint: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// A stop token was generated.
    Stop,
    /// `max_tokens` reached.
    Length,
    /// The slot's context is full.
    Context,
    /// Cancelled by the client.
    Cancelled,
}

/// Timings and counts of a finished request.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Finish {
    pub reason: FinishReason,
    pub prompt_tokens: usize,
    /// Prompt tokens taken from the slot's cache instead of being evaluated.
    pub cached_tokens: usize,
    pub generated: usize,
    /// From submission to admission into a slot.
    pub queued: Duration,
    /// From admission to the first generated token.
    pub prefill: Duration,
    /// From the first generated token to the last.
    pub decode: Duration,
}

/// What the scheduler streams back for a request.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// Admitted into `slot`; `cached` prompt tokens are reused.
    Started {
        slot: usize,
        cached: usize,
    },
    /// Sent just before the [`Event::Token`] it describes, if [`Request::top_logprobs`] > 0:
    /// natural-log probabilities of the model (before sampling parameters) of that token and of
    /// the most likely ones, best first.
    Logprobs {
        id: u32,
        token: f32,
        top: Vec<(u32, f32)>,
    },
    Token(u32),
    Done(Finish),
    Error(String),
}

/// Scheduler settings.
#[derive(Clone, Copy, Debug)]
pub struct SchedulerConfig {
    pub n_slots: usize,
    /// Positions per slot (prompt + generated).
    pub n_ctx: usize,
    /// Prompt tokens per prefill forward pass (capped by [`Forward::max_batch`]).
    pub prefill_chunk: usize,
    /// Prompt tokens per prefill pass while no sequence is generating (nothing to stall): larger
    /// pieces share each expert upload among more tokens. 0 or below `prefill_chunk`: the same
    /// as `prefill_chunk`. Capped by [`Forward::max_batch`].
    pub idle_chunk: usize,
    /// Checkpoint each slot at the end of its prompt (with the logits there): a later prompt
    /// that starts with it (the same prompt again, a chat whose last answer was changed) goes
    /// back to it instead of starting over. Costs a host copy of the recurrent states per
    /// request (~63 MB on Qwen4-35B-A3B).
    pub prompt_checkpoints: bool,
    /// Requests waiting for a slot at most (submitted and not yet admitted); 0: no limit.
    pub max_queue: usize,
}

/// Speculative decoding by n-gram lookup (see [`Scheduler::enable_speculative`]).
#[derive(Clone, Copy, Debug)]
pub struct SpecConfig {
    /// Most tokens drafted per verification pass.
    pub max_draft: usize,
    /// A continuation must have been seen this many times to be drafted from the request's own
    /// text / from the shared caches.
    pub min_count_context: u32,
    pub min_count_shared: u32,
    /// Draft from the n-gram caches (`--spec ngram`). When `false` (e.g. `--spec mtp` alone),
    /// skips the 1-gram-capable `NgramCache` so noisy short matches do not hijack MTP steps.
    pub ngram: bool,
    /// Minimum exact suffix length (`>= 2`) for zero-cost prompt-lookup drafting alongside MTP
    /// (`0`: disabled; default `3` in greedy, `>= 4` in sampled mode).
    pub prompt_lookup_min_n: usize,
    /// Longest n-gram context of the per-request cache.
    pub ngram_n: usize,
    /// Draft whatever the measured costs say (experiments); by default a draft is tried only
    /// when the measured cost of a verification pass and the observed acceptance predict
    /// more tokens per second than plain decoding.
    pub force: bool,
    /// Also draft with the model's MTP block when the n-gram caches have nothing.
    pub mtp: bool,
    /// Most tokens drafted by the MTP block in one step (capped by `max_draft`; default 3).
    /// Keeping MTP chains short avoids paying linear draft + verify cost on low-acceptance tails.
    pub mtp_max_draft: usize,
    /// MTP: a drafted token is kept only if the head gives it at least this probability; the
    /// chain stops before the first one below (0: no threshold). A row of the verification pass
    /// costs about a decode here, so rows unlikely to be accepted are not worth running.
    pub mtp_min_p: f32,
    /// Draft with the block drafter ([`Forward::block_draft`]) instead of the n-gram caches and
    /// the MTP block: always `max_draft` tokens (one pass drafts them all).
    pub block: bool,
}

impl Default for SpecConfig {
    fn default() -> Self {
        Self {
            max_draft: 8,
            min_count_context: 1,
            min_count_shared: 2,
            ngram: true,
            prompt_lookup_min_n: 3,
            ngram_n: 4,
            force: false,
            mtp: false,
            mtp_max_draft: 3,
            mtp_min_p: 0.0,
            block: false,
        }
    }
}

/// Opportunities skipped as unprofitable between two probes of a short draft: a probe costs
/// about one extra token of a pass, so looking often is cheap and lets the costs recover.
const PROBE_EVERY: u32 = 16;

/// What speculation costs here, measured as the scheduler runs (milliseconds).
///
/// On a MoE with the experts partly on the CPU a pass of `n` tokens reads about `n` times the
/// experts of a single token, so a verification pass is far from free (measured: ~37 ms per
/// token against 26 ms for a decode step on the reference machine). Drafting pays only when the
/// expected tokens per second beat plain decoding; this decides it from the numbers.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpecCosts {
    /// A decode pass of one token (alone in its batch).
    pub decode_ms: Option<f64>,
    /// A verification pass, per token it evaluates.
    pub verify_ms_per_token: Option<f64>,
    /// What each token beyond the first adds to a verification pass (a pass of `n` tokens takes
    /// about `decode_ms + (n - 1) × verify_extra_ms` where the weights are read once per pass).
    pub verify_extra_ms: Option<f64>,
    /// A step of the MTP draft head.
    pub draft_ms: Option<f64>,
    /// A rollback (restore and re-run of the kept tokens).
    pub rollback_ms: Option<f64>,
    /// Conditional per-token acceptance probability (EMA of `m / min(m + 1, k)`).
    pub accept: f64,
    /// Separate conditional acceptance EMAs per draft source so n-gram and MTP do not pollute
    /// each other when combined.
    accept_ngram: Option<f64>,
    accept_mtp: Option<f64>,
    /// Opportunities skipped since the last probe.
    skipped: u32,
    /// Verification passes run since `decode_ms` was last updated by a plain decode step.
    verifies_since_decode: u32,
}

/// Tokens of the request's own text that must match before a prompt-lookup draft may be longer than
/// [`LOOKUP_SHORT_DRAFT`].
const LOOKUP_LONG_MATCH: usize = 8;
const LOOKUP_SHORT_DRAFT: usize = 4;

/// The length of the next prompt-lookup draft of a request, after one of `k` tokens with `m`
/// accepted under the limit `limit`: it follows how far the request copies its text without a
/// change, as a long wrong draft costs more than it can save.
fn next_lookup_k(limit: usize, m: usize, k: usize, max: usize) -> usize {
    let next = if m < k {
        (limit + m) / 2
    } else if k >= limit {
        limit + limit / 2
    } else {
        limit
    };
    next.min(max).max(LOOKUP_SHORT_DRAFT)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DraftSource {
    Ngram,
    Mtp,
    Block,
}

impl SpecCosts {
    fn ema(slot: &mut Option<f64>, x: f64) {
        *slot = Some(slot.map_or(x, |o| 0.8 * o + 0.2 * x));
    }

    /// Records the result of a verification pass (`m` accepted out of `k` drafted) for `src`.
    /// Uses the geometric conditional estimator `m / min(m + 1, k)` rather than `m / k`: once
    /// position `m` fails, later drafted positions are not independent trials, so dividing by `k`
    /// systematically underestimates per-token `p` whenever `k > 1`.
    fn record_accept(&mut self, src: DraftSource, m: usize, k: usize) {
        let trials = (m + 1).min(k).max(1);
        let p = m as f64 / trials as f64;
        self.accept = 0.8 * self.accept + 0.2 * p;
        match src {
            DraftSource::Ngram => Self::ema(&mut self.accept_ngram, p),
            DraftSource::Mtp => Self::ema(&mut self.accept_mtp, p),
            DraftSource::Block => {}
        }
    }

    /// The draft length (≤ `k`) with the best expected speed-up over plain decoding, if any
    /// beats it by 5%. Unknown costs: a probe every so often to learn them.
    #[cfg(test)]
    fn best_draft(&mut self, k: usize, draft_ms: f64) -> Option<usize> {
        self.best_draft_with(k, draft_ms, self.accept)
    }

    fn best_draft_for(&mut self, src: DraftSource, k: usize, draft_ms: f64) -> Option<usize> {
        let p = match src {
            DraftSource::Ngram => self.accept_ngram.unwrap_or(self.accept),
            DraftSource::Mtp => self.accept_mtp.unwrap_or(self.accept),
            DraftSource::Block => self.accept,
        };
        self.best_draft_with(k, draft_ms, p)
    }

    /// Optimal draft length `1..=k` maximizing expected `tokens / ms` even when `--spec-force`
    /// keeps speculation active (avoids collapsing `k` to 1 after every single `m == 0` miss).
    fn best_draft_for_force(&self, src: DraftSource, k: usize, draft_ms: f64) -> usize {
        let k = k.max(1);
        let (Some(t1), Some(cv)) = (self.decode_ms, self.verify_ms_per_token) else {
            return k.min(3);
        };
        let p = match src {
            DraftSource::Ngram => self.accept_ngram.unwrap_or(self.accept),
            DraftSource::Mtp => self.accept_mtp.unwrap_or(self.accept),
            DraftSource::Block => self.accept,
        }
        .clamp(0.0, 0.99);
        let roll = self.rollback_ms.unwrap_or(cv);
        let extra = self.verify_extra_ms;
        let (mut best, mut best_tps) = (1usize, 0.0f64);
        for kk in 1..=k {
            let tokens: f64 = (0..=kk).map(|j| p.powi(j as i32)).sum();
            let pass = match extra {
                Some(e) => t1 + e * kk as f64,
                None => cv * (kk + 1) as f64,
            };
            let ms = pass + draft_ms * kk as f64 + (1.0 - p.powi(kk as i32)) * roll;
            let tps = tokens / ms;
            if tps > best_tps {
                (best, best_tps) = (kk, tps);
            }
        }
        best
    }

    fn best_draft_with(&mut self, k: usize, draft_ms: f64, accept: f64) -> Option<usize> {
        let (Some(t1), Some(cv)) = (self.decode_ms, self.verify_ms_per_token) else {
            // Nothing measured yet: decode normally until `t1` is known, then try a short draft.
            return self.decode_ms.map(|_| k.min(2));
        };
        let roll = self.rollback_ms.unwrap_or(cv);
        let extra = self.verify_extra_ms;
        let p = accept.clamp(0.0, 0.99);
        let (mut best, mut best_gain) = (None, 1.05);
        for kk in 1..=k {
            let tokens: f64 = (0..=kk).map(|j| p.powi(j as i32)).sum();
            let pass = match extra {
                Some(e) => t1 + e * kk as f64,
                None => cv * (kk + 1) as f64,
            };
            let ms = pass + draft_ms * kk as f64 + (1.0 - p.powi(kk as i32)) * roll;
            let gain = tokens / ms * t1;
            if gain > best_gain {
                (best, best_gain) = (Some(kk), gain);
            }
        }
        if best.is_none() {
            // Costs and acceptance change (experts get cached, the text turns repetitive): look
            // again now and then with a short draft.
            self.skipped += 1;
            if self.skipped >= PROBE_EVERY {
                self.skipped = 0;
                return Some(1);
            }
        }
        best
    }
}

/// One finished request, for the history of a dashboard.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RequestRecord {
    pub id: u64,
    /// Seconds since the Unix epoch when it ended.
    pub finished_unix: u64,
    pub finish: Finish,
}

/// Everything a monitor can see of the scheduler, as of its last update (about once per step).
#[derive(Clone, Debug, Default)]
pub struct Telemetry {
    pub stats: SchedulerStats,
    pub load: Load,
    /// Last finished requests, oldest first.
    pub recent: Vec<RequestRecord>,
    /// Speculation: the configuration and the measured costs, if on.
    pub spec: Option<(SpecConfig, SpecCosts)>,
    pub device: rustico_backend::DeviceReport,
    /// Seconds since the scheduler was made.
    pub uptime_s: f64,
    pub n_slots: usize,
    pub n_ctx: usize,
    /// One entry per slot.
    pub slots: Vec<SlotStatus>,
}

/// What a slot holds right now (for `/slots` and the dashboard).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlotStatus {
    pub id: usize,
    /// A request is running in it.
    pub busy: bool,
    /// Prefill (prompt not fully evaluated) rather than decode, when busy.
    pub prefilling: bool,
    /// Tokens evaluated into the slot's state.
    pub n_past: usize,
    /// The running request: id, prompt tokens, tokens generated, priority.
    pub request: Option<(u64, usize, usize, i32)>,
    /// Position of the slot's prompt checkpoint, if it has one.
    pub checkpoint: Option<usize>,
}

/// Requests kept in [`Telemetry::recent`].
const RECENT: usize = 100;

/// Buckets of [`SchedulerStats::spec_kept`].
pub const SPEC_KEPT_BUCKETS: usize = 17;

/// Counters since the scheduler started.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SchedulerStats {
    pub requests_done: u64,
    pub requests_cancelled: u64,
    pub requests_failed: u64,
    /// Refused by [`Client::submit`] because the queue was full.
    pub requests_rejected: u64,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    /// Prompt checkpoints taken, and requests that went back to one.
    pub checkpoints: u64,
    pub rewinds: u64,
    /// Requests started from the prefix cache, and the tokens they did not evaluate.
    pub prefix_restores: u64,
    pub prefix_restored_tokens: u64,
    /// Speculation: verification passes, tokens drafted and accepted, and the passes that had
    /// to go back (some of the draft was wrong).
    pub spec_verifies: u64,
    pub spec_drafted: u64,
    pub spec_accepted: u64,
    pub spec_rollbacks: u64,
    /// Time in verification passes and in the rollbacks (restore + short pass).
    pub spec_verify_time: Duration,
    pub spec_rollback_time: Duration,
    /// Time in block-drafter passes ([`Forward::block_draft`]).
    pub spec_draft_time: Duration,
    /// Verification passes by how many draft tokens they kept (the last bucket: that many or
    /// more): `P(draft position d kept) = Σ_{m ≥ d} n_m / Σ n_m`.
    pub spec_kept: [u64; SPEC_KEPT_BUCKETS],
    pub generated_tokens: u64,
    pub prefill_time: Duration,
    pub decode_time: Duration,
}

/// Hit rates and sizes of every cache tier, as of the last scheduler step that changed them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CacheMetrics {
    /// Prefix cache L1 (RAM): counters, bytes used and budget.
    pub prefix: Option<(PrefixStats, usize, usize)>,
    /// Prefix cache L2 (disk).
    pub disk: Option<DiskStats>,
    /// Requests served from the prefix cache and the tokens that saved.
    pub prefix_restores: u64,
    pub prefix_restored_tokens: u64,
    /// Prompt tokens served from a slot's own sequence (an ongoing chat) out of all prompt
    /// tokens.
    pub slot_cached_tokens: u64,
    pub prompt_tokens: u64,
    /// Dynamic n-gram cache: contexts and lookup counters.
    pub ngram: Option<(usize, NgramStats)>,
}

/// A live snapshot of the scheduler.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Load {
    pub queued: usize,
    pub prefilling: usize,
    pub decoding: usize,
}

struct Job {
    /// Same as [`RequestHandle::id`].
    id: u64,
    req: Request,
    events: Sender<Event>,
    cancel: Arc<AtomicBool>,
    submitted: Instant,
    /// Times it went on after a pass that failed for lack of memory, since `retried_at`.
    retries: u32,
    /// Tokens it had generated at the last of them.
    retried_at: usize,
}

/// A request goes on after a failed pass at most this often, with more memory freed each time...
const MAX_RETRIES: u32 = 2;
/// ...without generating at least this many tokens in between.
const RETRY_PROGRESS: usize = 64;

impl Job {
    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
}

enum Phase {
    /// Prompt tokens from `next` on are still to be evaluated.
    Prefill { next: usize },
    /// `last` was sampled and still has to go through the model.
    Decode { last: u32 },
}

struct Active {
    job: Job,
    phase: Phase,
    /// The state was lost while decoding: the tokens to evaluate again (prompt and reply) in
    /// place of the prompt, and the sampled token that follows them.
    replay: Option<(Vec<u32>, u32)>,
    sampler: Sampler,
    cached: usize,
    generated: usize,
    admitted: Instant,
    first_token: Option<Instant>,
    queued: Duration,
    /// Prefix-cache keys of the prompt's full blocks (empty without the cache).
    chain: Vec<u64>,
    /// The prompt as the prefix cache keys it (see `keyed_prompt`): the blocks inserted into the
    /// cache are made of these tokens. Empty: the request's own prompt.
    key_tokens: Vec<u32>,
    /// Speculation: this request's own n-gram cache and how much of its sequence it has seen,
    /// the current draft length and the steps to wait before drafting again.
    ctx_cache: NgramCache,
    ctx_observed: usize,
    spec_k: usize,
    /// Longest prompt-lookup draft after a long match (see [`next_lookup_k`]).
    lookup_k: usize,
    spec_skip: u32,
}

impl Active {
    /// The tokens its prefill evaluates.
    fn to_prefill(&self) -> &[u32] {
        self.replay
            .as_ref()
            .map_or(&self.job.req.prompt, |(tokens, _)| tokens)
    }
}

/// One sequence's part of a forward pass.
#[derive(Clone, Copy, Debug)]
enum Work {
    /// The token `last` sampled for `slot`.
    Decode { slot: usize, last: u32 },
    /// Prompt tokens `next .. end` of `slot`.
    Prefill {
        slot: usize,
        next: usize,
        end: usize,
    },
}

impl Work {
    fn slot(&self) -> usize {
        match *self {
            Work::Decode { slot, .. } | Work::Prefill { slot, .. } => slot,
        }
    }
}

/// A slot's checkpoint at the end of a prompt.
struct Mark<C> {
    /// `tokens[..pos]` of the slot.
    pos: usize,
    cp: C,
    /// Logits of the last token of the prompt.
    logits: Vec<f32>,
}

struct Slot<S, C> {
    state: Option<S>,
    /// Tokens evaluated into `state`, in order.
    tokens: Vec<u32>,
    mark: Option<Mark<C>>,
    active: Option<Active>,
}

impl<S, C> Slot<S, C> {
    fn reset(&mut self) {
        self.state = None;
        self.tokens.clear();
        self.mark = None;
    }
}

/// How a slot can take a prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reuse {
    /// From an empty state.
    Fresh,
    /// The slot's tokens are a strict prefix of the prompt: go on from them.
    Extend(usize),
    /// The slot's checkpoint covers the first `n` tokens of the prompt: go back to it.
    Rewind(usize),
}

impl Reuse {
    fn tokens(self) -> usize {
        match self {
            Reuse::Fresh => 0,
            Reuse::Extend(n) | Reuse::Rewind(n) => n,
        }
    }
}

/// Message from the clients to the scheduler loop.
enum Msg {
    Submit(Job),
    Slot {
        slot: usize,
        op: SlotOp,
        reply: Sender<Result<SlotInfo, String>>,
    },
    Embed {
        tokens: Vec<u32>,
        reply: Sender<Result<Vec<f32>, String>>,
    },
    Shutdown,
}

/// An embedding request: the tokens and where the answer goes.
type EmbedJob = (Vec<u32>, Sender<Result<Vec<f32>, String>>);

/// What to do with an idle slot's sequence (see [`Client::slot_op`]).
#[derive(Clone, Debug)]
pub enum SlotOp {
    /// Write the slot's tokens, KV rows and recurrent states to a file.
    Save(std::path::PathBuf),
    /// Replace the slot's sequence with the one in a file.
    Restore(std::path::PathBuf),
    /// Forget the slot's sequence.
    Erase,
}

/// Result of a [`SlotOp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotInfo {
    /// Positions saved, restored or erased.
    pub tokens: usize,
    /// File size (0 for an erase).
    pub bytes: u64,
}

/// Submits requests to a [`Scheduler`] running [`Scheduler::run`] on another thread.
#[derive(Clone)]
pub struct Client {
    /// Shared by the clones, so a new scheduler can take over (see [`Scheduler::attach`]).
    tx: Arc<std::sync::Mutex<Sender<Msg>>>,
    next_id: Arc<AtomicU64>,
    /// Requests sent but not yet admitted into a slot (in the channel or in the queue).
    pending: Arc<AtomicUsize>,
    /// Requests sent but not yet taken from the channel by the scheduler.
    unread: Arc<AtomicUsize>,
    rejected: Arc<AtomicU64>,
    max_queue: usize,
    metrics: Arc<std::sync::Mutex<CacheMetrics>>,
    telemetry: Arc<std::sync::Mutex<Telemetry>>,
}

/// One submitted request: its events and its cancellation flag.
pub struct RequestHandle {
    pub id: u64,
    pub events: Receiver<Event>,
    cancel: Arc<AtomicBool>,
}

impl RequestHandle {
    /// Asks the scheduler to stop the request; it ends with [`FinishReason::Cancelled`].
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    /// A flag that cancels the request when set (e.g. from a disconnecting HTTP stream).
    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }
}

impl Drop for RequestHandle {
    fn drop(&mut self) {
        self.cancel();
    }
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum SubmitError {
    #[error("the scheduler has stopped")]
    Stopped,
    #[error("the request queue is full ({0} waiting)")]
    QueueFull(usize),
}

impl Client {
    /// Queues `req`; refused when [`SchedulerConfig::max_queue`] requests are already waiting.
    pub fn submit(&self, req: Request) -> Result<RequestHandle, SubmitError> {
        let (job, h) = self.job(req);
        // Reserve a place in the queue (atomically against other clients).
        let limit = if self.max_queue == 0 {
            usize::MAX
        } else {
            self.max_queue
        };
        let mut p = self.pending.load(Ordering::SeqCst);
        loop {
            if p >= limit {
                self.rejected.fetch_add(1, Ordering::Relaxed);
                return Err(SubmitError::QueueFull(p));
            }
            match self
                .pending
                .compare_exchange_weak(p, p + 1, Ordering::SeqCst, Ordering::SeqCst)
            {
                Ok(_) => break,
                Err(now) => p = now,
            }
        }
        self.unread.fetch_add(1, Ordering::SeqCst);
        if self.send(Msg::Submit(job)).is_err() {
            self.unread.fetch_sub(1, Ordering::SeqCst);
            self.pending.fetch_sub(1, Ordering::SeqCst);
            return Err(SubmitError::Stopped);
        }
        Ok(h)
    }

    /// The embedding of `tokens`: the final hidden state of the last one, after the whole text
    /// went through the model (`Err` when the model cannot embed, the text is too long, or the
    /// scheduler stopped). Runs on an idle slot's memory, between scheduling steps; blocks.
    pub fn embed(&self, tokens: Vec<u32>) -> Result<Vec<f32>, String> {
        let (reply, rx) = mpsc::channel();
        self.send(Msg::Embed { tokens, reply })
            .map_err(|_| "the scheduler has stopped".to_string())?;
        rx.recv_timeout(Duration::from_secs(600))
            .map_err(|_| "no answer from the scheduler".to_string())?
    }

    /// Saves, restores or erases the sequence of an **idle** slot and waits for the result
    /// (the scheduler loop must be running). Save and restore need
    /// [`Scheduler::enable_slot_files`].
    pub fn slot_op(&self, slot: usize, op: SlotOp) -> Result<SlotInfo, String> {
        let (reply, rx) = mpsc::channel();
        self.send(Msg::Slot { slot, op, reply })
            .map_err(|_| "the scheduler has stopped".to_string())?;
        rx.recv_timeout(Duration::from_secs(600))
            .map_err(|_| "no answer from the scheduler".to_string())?
    }

    /// The cache counters as of the scheduler's last update.
    pub fn cache_metrics(&self) -> CacheMetrics {
        *self.metrics.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// What the scheduler last published about itself (see [`Telemetry`]).
    pub fn telemetry(&self) -> Telemetry {
        self.telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Asks the loop to return once the requests already submitted are done.
    pub fn shutdown(&self) {
        let _ = self.send(Msg::Shutdown);
    }

    /// `Err` when the scheduler is gone.
    fn send(&self, m: Msg) -> Result<(), ()> {
        self.tx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .send(m)
            .map_err(|_| ())
    }

    /// A client that is not connected to any scheduler yet: every submit answers
    /// [`SubmitError::Stopped`] until a scheduler [`Scheduler::attach`]es to it.
    pub fn detached(max_queue: usize) -> Self {
        let (tx, _) = mpsc::channel();
        Self {
            tx: Arc::new(std::sync::Mutex::new(tx)),
            next_id: Arc::new(AtomicU64::new(0)),
            pending: Arc::new(AtomicUsize::new(0)),
            unread: Arc::new(AtomicUsize::new(0)),
            rejected: Arc::new(AtomicU64::new(0)),
            max_queue,
            metrics: Arc::new(std::sync::Mutex::new(CacheMetrics::default())),
            telemetry: Arc::new(std::sync::Mutex::new(Telemetry::default())),
        }
    }

    fn job(&self, req: Request) -> (Job, RequestHandle) {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (events, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let job = Job {
            id,
            req,
            events,
            cancel: cancel.clone(),
            submitted: Instant::now(),
            retries: 0,
            retried_at: 0,
        };
        let h = RequestHandle {
            id,
            events: rx,
            cancel,
        };
        (job, h)
    }
}

/// The scheduler and the model it drives.
pub struct Scheduler<F: Forward> {
    model: F,
    cfg: SchedulerConfig,
    slots: Vec<Slot<F::State, F::Checkpoint>>,
    queue: VecDeque<Job>,
    /// Embedding requests waiting for an idle slot.
    embeds: VecDeque<EmbedJob>,
    /// Admission order of the busy slots (prefill goes to the oldest).
    order: VecDeque<usize>,
    logits: Vec<f32>,
    /// Logits of the sequences of a batched pass.
    batch_logits: Vec<f32>,
    rx: Receiver<Msg>,
    client: Client,
    shutdown: bool,
    stats: SchedulerStats,
    prefix: Option<Prefix<F>>,
    /// Tag and compression of the slot files, when enabled.
    slot_files: Option<(u64, bool)>,
    ngram: Option<NgramPersist>,
    spec: Option<SpecConfig>,
    spec_logits: Vec<f32>,
    spec_costs: SpecCosts,
    recent: std::collections::VecDeque<RequestRecord>,
    started: Instant,
    device: rustico_backend::DeviceReport,
    device_at: Option<Instant>,
}

/// The n-gram caches fed by finished requests, saved every few of them.
struct NgramPersist {
    set: NgramSet,
    path: Option<(std::path::PathBuf, u64)>,
    every: u32,
    since: u32,
}

/// The L1 prefix cache: blocks of `block` tokens, each with its KV rows and the recurrent
/// states at its end.
struct Prefix<F: Forward> {
    block: usize,
    cache: PrefixCache<Vec<u8>, F::Checkpoint>,
    /// L2: blocks are written through to it and read back into the L1 on demand.
    disk: Option<DiskCache>,
}

#[derive(Debug, thiserror::Error)]
#[error("invalid scheduler config: {0}")]
pub struct ConfigError(String);

impl<F: Forward> Scheduler<F> {
    pub fn new(model: F, cfg: SchedulerConfig) -> Result<Self, ConfigError> {
        if cfg.n_slots == 0 || cfg.n_ctx < 2 || cfg.prefill_chunk == 0 || model.max_batch() == 0 {
            return Err(ConfigError(format!(
                "{cfg:?}, max_batch {}",
                model.max_batch()
            )));
        }
        let (tx, rx) = mpsc::channel();
        let slots = (0..cfg.n_slots)
            .map(|_| Slot {
                state: None,
                tokens: Vec::new(),
                mark: None,
                active: None,
            })
            .collect();
        Ok(Self {
            logits: vec![0.0; model.n_vocab()],
            batch_logits: Vec::new(),
            model,
            cfg,
            slots,
            queue: VecDeque::new(),
            embeds: VecDeque::new(),
            order: VecDeque::new(),
            rx,
            client: Client {
                tx: Arc::new(std::sync::Mutex::new(tx)),
                next_id: Arc::new(AtomicU64::new(0)),
                pending: Arc::new(AtomicUsize::new(0)),
                unread: Arc::new(AtomicUsize::new(0)),
                rejected: Arc::new(AtomicU64::new(0)),
                max_queue: cfg.max_queue,
                metrics: Arc::new(std::sync::Mutex::new(CacheMetrics::default())),
                telemetry: Arc::new(std::sync::Mutex::new(Telemetry::default())),
            },
            shutdown: false,
            stats: SchedulerStats::default(),
            prefix: None,
            slot_files: None,
            ngram: None,
            spec: None,
            spec_logits: Vec::new(),
            recent: std::collections::VecDeque::new(),
            started: Instant::now(),
            device: rustico_backend::DeviceReport::default(),
            device_at: None,
            spec_costs: SpecCosts {
                accept: 0.5,
                ..SpecCosts::default()
            },
        })
    }

    /// Makes `outer` talk to this scheduler and publish into its counters: the way a server that
    /// outlives its model reloads one (the HTTP handlers keep a clone of `outer`). Call it before
    /// [`Self::run`]; whatever the previous scheduler left queued is forgotten.
    pub fn attach(&mut self, outer: &Client) {
        let real = self
            .client
            .tx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        *outer.tx.lock().unwrap_or_else(|e| e.into_inner()) = real;
        outer.pending.store(0, Ordering::SeqCst);
        outer.unread.store(0, Ordering::SeqCst);
        let (dummy, _) = mpsc::channel();
        let mut mine = outer.clone();
        mine.tx = Arc::new(std::sync::Mutex::new(dummy));
        self.client = mine;
    }

    /// Turns on the prefix cache: prompts are evaluated in pieces that end on multiples of
    /// `block_tokens` (rounded up to the model's alignment), each full block's KV rows and
    /// recurrent states are kept in RAM (LRU, at most `budget_bytes`), and a request whose
    /// prompt starts with cached blocks starts from them. Fails when the model cannot.
    pub fn enable_prefix_cache(
        &mut self,
        block_tokens: usize,
        budget_bytes: usize,
    ) -> Result<(), ConfigError> {
        if !self.model.prefix_cache_supported() {
            return Err(ConfigError("this model has no prefix cache support".into()));
        }
        let align = self.model.block_align().max(1);
        let block = block_tokens.max(1).next_multiple_of(align);
        self.prefix = Some(Prefix {
            block,
            cache: PrefixCache::new(block, budget_bytes),
            disk: None,
        });
        Ok(())
    }

    /// Adds the disk tier under `dir` to the prefix cache (see [`Self::enable_prefix_cache`],
    /// which must come first). `tag` identifies what makes the files valid (model, KV types:
    /// see [`rustico_kv::disk::tag_of`]); files are pruned to `max_bytes` (0: no limit).
    /// Blocks survive restarts.
    pub fn enable_disk_cache(
        &mut self,
        dir: &std::path::Path,
        tag: u64,
        max_bytes: u64,
        compress: bool,
    ) -> Result<(), ConfigError> {
        let Some(p) = self.prefix.as_mut() else {
            return Err(ConfigError("the disk tier needs the prefix cache".into()));
        };
        let d = DiskCache::open(dir, tag, p.block, max_bytes, compress)
            .map_err(|e| ConfigError(format!("{}: {e}", dir.display())))?;
        p.disk = Some(d);
        Ok(())
    }

    /// Allows [`SlotOp::Save`] / [`SlotOp::Restore`]; `tag` identifies what makes a file valid
    /// (as for [`Self::enable_disk_cache`]).
    pub fn enable_slot_files(&mut self, tag: u64, compress: bool) -> Result<(), ConfigError> {
        if !self.model.prefix_cache_supported() {
            return Err(ConfigError("this model cannot save its sequences".into()));
        }
        self.slot_files = Some((tag, compress));
        Ok(())
    }

    /// Keeps an n-gram cache of every finished request (prompt and output) in `set.dynamic`; with
    /// `save` = `(file, tag)` the dynamic cache is written to the file every `every` finished
    /// requests and when the loop ends. The speculative drafter (M7) reads it through
    /// [`Self::ngram`].
    pub fn enable_ngram(
        &mut self,
        set: NgramSet,
        save: Option<(std::path::PathBuf, u64)>,
        every: u32,
    ) {
        self.ngram = Some(NgramPersist {
            set,
            path: save,
            every: every.max(1),
            since: 0,
        });
    }

    /// Turns on speculative decoding for greedy requests (temperature 0): each step drafts a
    /// continuation from the request's own text, the dynamic and the static n-gram caches (see
    /// [`Self::enable_ngram`]; without it only the request's text is used), checks the draft in
    /// one forward pass and keeps the tokens the model would have produced anyway. Fails when
    /// the model cannot go back to an earlier state.
    pub fn enable_speculative(&mut self, cfg: SpecConfig) -> Result<(), ConfigError> {
        if !self.model.spec_supported() {
            return Err(ConfigError("this model has no speculation support".into()));
        }
        if cfg.mtp && !self.model.mtp_supported() {
            return Err(ConfigError("the model has no MTP block loaded".into()));
        }
        if cfg.block && !self.model.block_draft_supported() {
            return Err(ConfigError("no block drafter attached".into()));
        }
        if cfg.max_draft == 0 || cfg.max_draft + 1 > self.model.max_batch() {
            return Err(ConfigError(format!(
                "max_draft {} with batches of {}",
                cfg.max_draft,
                self.model.max_batch()
            )));
        }
        if self.ngram.is_none() {
            self.enable_ngram(NgramSet::new(cfg.ngram_n, 4_000_000, None), None, u32::MAX);
        }
        self.spec = Some(SpecConfig {
            ngram_n: cfg.ngram_n.max(1),
            ..cfg
        });
        Ok(())
    }

    /// The measured costs of speculation (see [`SpecCosts`]).
    pub fn spec_costs(&self) -> SpecCosts {
        self.spec_costs
    }

    /// The n-gram caches and their counters, if on.
    pub fn ngram(&mut self) -> Option<&mut NgramSet> {
        self.ngram.as_mut().map(|n| &mut n.set)
    }

    /// Dynamic-cache counters: contexts held and the lookup counters.
    pub fn ngram_stats(&self) -> Option<(usize, NgramStats)> {
        let n = self.ngram.as_ref()?;
        Some((n.set.dynamic.len(), n.set.stats()))
    }

    /// Writes the dynamic n-gram cache now (a no-op without a file).
    pub fn save_ngram(&mut self) {
        if let Some(n) = self.ngram.as_mut()
            && let Some((p, tag)) = &n.path
        {
            // A failed save only loses what the next one will write again.
            let _ = n.set.dynamic.save(p, *tag);
            n.since = 0;
        }
    }

    /// The cache counters now.
    pub fn cache_metrics(&self) -> CacheMetrics {
        CacheMetrics {
            prefix: self.prefix_cache(),
            disk: self.disk_cache(),
            prefix_restores: self.stats.prefix_restores,
            prefix_restored_tokens: self.stats.prefix_restored_tokens,
            slot_cached_tokens: self.stats.cached_tokens
                - self
                    .stats
                    .prefix_restored_tokens
                    .min(self.stats.cached_tokens),
            prompt_tokens: self.stats.prompt_tokens,
            ngram: self
                .ngram
                .as_ref()
                .map(|n| (n.set.dynamic.len(), n.set.stats())),
        }
    }

    fn publish_metrics(&mut self) {
        if self
            .device_at
            .is_none_or(|t| t.elapsed() >= Duration::from_secs(1))
        {
            self.device = self.model.device_report();
            self.device_at = Some(Instant::now());
        }
        let t = Telemetry {
            stats: self.stats,
            load: self.load(),
            recent: self.recent.iter().copied().collect(),
            spec: self.spec.map(|c| (c, self.spec_costs)),
            device: self.device.clone(),
            uptime_s: self.started.elapsed().as_secs_f64(),
            n_slots: self.cfg.n_slots,
            n_ctx: self.cfg.n_ctx,
            slots: self
                .slots
                .iter()
                .enumerate()
                .map(|(id, sl)| SlotStatus {
                    id,
                    busy: sl.active.is_some(),
                    prefilling: sl
                        .active
                        .as_ref()
                        .is_some_and(|a| matches!(a.phase, Phase::Prefill { .. })),
                    n_past: sl.tokens.len(),
                    request: sl.active.as_ref().map(|a| {
                        (
                            a.job.id,
                            a.job.req.prompt.len(),
                            a.generated,
                            a.job.req.priority,
                        )
                    }),
                    checkpoint: sl.mark.as_ref().map(|m| m.pos),
                })
                .collect(),
        };
        *self
            .client
            .telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = t;
        let m = self.cache_metrics();
        *self
            .client
            .metrics
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = m;
    }

    /// Counters of the disk tier, if on.
    pub fn disk_cache(&self) -> Option<DiskStats> {
        Some(self.prefix.as_ref()?.disk.as_ref()?.stats())
    }

    /// Waits until the blocks queued for the disk tier are written.
    pub fn flush_disk_cache(&self) {
        if let Some(d) = self.prefix.as_ref().and_then(|p| p.disk.as_ref()) {
            d.flush();
        }
    }

    /// Counters, bytes used and budget of the prefix cache, if on.
    pub fn prefix_cache(&self) -> Option<(PrefixStats, usize, usize)> {
        let p = self.prefix.as_ref()?;
        Some((p.cache.stats(), p.cache.used_bytes(), p.cache.budget()))
    }

    pub fn client(&self) -> Client {
        self.client.clone()
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.cfg
    }

    pub fn stats(&self) -> SchedulerStats {
        SchedulerStats {
            requests_rejected: self.client.rejected.load(Ordering::Relaxed),
            ..self.stats
        }
    }

    pub fn model(&self) -> &F {
        &self.model
    }

    pub fn load(&self) -> Load {
        let mut l = Load {
            queued: self.queue.len(),
            ..Load::default()
        };
        for a in self.slots.iter().filter_map(|s| s.active.as_ref()) {
            match a.phase {
                Phase::Prefill { .. } => l.prefilling += 1,
                Phase::Decode { .. } => l.decoding += 1,
            }
        }
        l
    }

    /// Whether there is nothing submitted, queued or running.
    pub fn idle(&self) -> bool {
        self.queue.is_empty()
            && self.embeds.is_empty()
            && self.order.is_empty()
            && self.client.unread.load(Ordering::SeqCst) == 0
    }

    /// Runs until a client calls [`Client::shutdown`] (and the work already submitted is done)
    /// or every client is dropped. Blocks while idle.
    pub fn run(mut self) -> SchedulerStats {
        // Drop our own sender, so the loop ends once the last external client is gone.
        let (dummy, _) = mpsc::channel();
        self.client.tx = Arc::new(std::sync::Mutex::new(dummy));
        self.publish_metrics();
        loop {
            if self.idle() {
                if self.shutdown {
                    break;
                }
                match self.rx.recv_timeout(Duration::from_millis(200)) {
                    Ok(m) => self.accept(m),
                    Err(RecvTimeoutError::Timeout) => {
                        self.publish_metrics();
                        continue;
                    }
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
            self.step();
        }
        self.save_ngram();
        self.stats()
    }

    /// One scheduling iteration (see the module docs). Returns the tokens evaluated.
    pub fn step(&mut self) -> usize {
        while let Ok(m) = self.rx.try_recv() {
            self.accept(m);
        }
        self.drop_cancelled();
        self.admit();
        self.run_embeds();
        self.publish_metrics();
        let max = self.model.max_batch();
        // Slots with a draft run their own verification pass and are done for this step.
        let mut stepped = 0;
        let mut speculated = Vec::new();
        if self.spec.is_some() {
            let order: Vec<usize> = self.order.iter().copied().collect();
            for i in order {
                let before = self.slots[i].tokens.len();
                if self.speculate(i) {
                    speculated.push(i);
                    stepped += self.slots[i].tokens.len().saturating_sub(before);
                }
            }
        }
        let decoding: Vec<Work> = self
            .order
            .iter()
            .filter(|i| !speculated.contains(i))
            .filter_map(|&i| match self.slots[i].active.as_ref()?.phase {
                Phase::Decode { last } => Some(Work::Decode { slot: i, last }),
                Phase::Prefill { .. } => None,
            })
            .collect();
        // The prefilling slots, highest priority first (the oldest among equals).
        let mut prefilling: Vec<(i32, std::cmp::Reverse<usize>, usize)> = self
            .order
            .iter()
            .enumerate()
            .filter_map(|(k, &i)| {
                let a = self.slots[i].active.as_ref()?;
                matches!(a.phase, Phase::Prefill { .. }).then_some((
                    a.job.req.priority,
                    std::cmp::Reverse(k),
                    i,
                ))
            })
            .collect();
        prefilling.sort_by(|x, y| y.cmp(x));
        let mut pre = Vec::with_capacity(prefilling.len());
        for (_, _, i) in prefilling {
            let a = self.slots[i].active.as_ref().expect("busy slot");
            let Phase::Prefill { next } = a.phase else {
                unreachable!("filtered above")
            };
            if next == a.to_prefill().len() {
                // The whole prompt is the slot's checkpoint: its logits are kept.
                let m = self.slots[i]
                    .mark
                    .as_ref()
                    .expect("admitted by its checkpoint");
                self.logits.copy_from_slice(&m.logits);
                self.sample(i);
            } else {
                pre.push((i, next, a.to_prefill().len()));
            }
        }
        // Decode tokens in passes of at most `max`; prompt chunks, `prefill_chunk` tokens in all,
        // in the room of the last.
        let mut batches: Vec<Vec<Work>> = decoding.chunks(max).map(<[Work]>::to_vec).collect();
        if !pre.is_empty() {
            let room = match batches.last() {
                Some(b) if b.len() < max => max - b.len(),
                _ => {
                    batches.push(Vec::new());
                    max
                }
            };
            let chunk = if decoding.is_empty() {
                self.cfg.prefill_chunk.max(self.cfg.idle_chunk)
            } else {
                self.cfg.prefill_chunk
            };
            let mut budget = chunk.min(room);
            let last = batches.last_mut().expect("pushed above");
            for (slot, next, len) in pre {
                if budget == 0 {
                    break;
                }
                let mut end = (next + budget).min(len);
                if let Some(p) = &self.prefix {
                    if decoding.is_empty() && self.cfg.idle_chunk > p.block && len - next > p.block
                    {
                        // Layer-major idle prefill (K2.4): keep super-chunks intact (up to
                        // `idle_chunk`) so routed experts stream over PCIe once instead of every
                        // `p.block` tokens; align intermediate super-chunk ends to `p.block`.
                        if end < len {
                            let aligned = (end / p.block) * p.block;
                            if aligned > next {
                                end = aligned;
                            }
                        }
                    } else {
                        // Stop on block boundaries: that is where blocks are captured.
                        end = end.min((next / p.block + 1) * p.block);
                    }
                }
                budget -= end - next;
                last.push(Work::Prefill { slot, next, end });
            }
        }
        stepped
            + batches
                .into_iter()
                .map(|b| self.run_batch(&b))
                .sum::<usize>()
    }

    /// One forward pass over `batch`, then each slot moves on (samples, or keeps prefilling).
    fn run_batch(&mut self, batch: &[Work]) -> usize {
        let v = self.logits.len();
        let tokens: Vec<Vec<u32>> = batch
            .iter()
            .map(|w| match *w {
                Work::Decode { last, .. } => vec![last],
                Work::Prefill { slot, next, end } => {
                    let a = self.slots[slot].active.as_ref().expect("busy slot");
                    a.to_prefill()[next..end].to_vec()
                }
            })
            .collect();
        self.batch_logits.resize(batch.len() * v, 0.0);
        // Alone, a prefill chunk that does not end the prompt needs no logits.
        let want = match *batch {
            [Work::Prefill { slot, end, .. }] => {
                let a = self.slots[slot].active.as_ref().expect("busy slot");
                a.replay.is_none() && end == a.job.req.prompt.len()
            }
            _ => true,
        };
        // One plain-greedy or fast-top-k decode token: the device picks/shortlists it without
        // downloading the full vocabulary.
        let mut picked: Option<u32> = None;
        let mut top_cands: Option<Vec<(u32, f32)>> = None;
        let allow_fast = std::env::var_os("RUSTICO_VERIFY_LOGITS").is_none();
        let argmax_ok = allow_fast
            && matches!(*batch, [Work::Decode { slot, .. }]
            if self.slots[slot].active.as_ref().is_some_and(|a| {
                a.sampler.is_plain_greedy() && a.job.req.top_logprobs == 0
            }));
        let fast_k = if !argmax_ok && allow_fast {
            match *batch {
                [Work::Decode { slot, .. }] => self.slots[slot]
                    .active
                    .as_ref()
                    .filter(|a| a.job.req.top_logprobs == 0)
                    .and_then(|a| a.sampler.fast_top_k()),
                _ => None,
            }
        } else {
            None
        };
        let t_pass = Instant::now();
        let r = {
            let mut states: Vec<Option<&mut F::State>> =
                self.slots.iter_mut().map(|s| s.state.as_mut()).collect();
            let mut items: Vec<(&mut F::State, &[u32])> = batch
                .iter()
                .zip(&tokens)
                .map(|(w, t)| {
                    let st = states[w.slot()].take().expect("busy slot has a state");
                    (st, t.as_slice())
                })
                .collect();
            match (&mut items[..], batch) {
                // One sequence: logits only where they are used.
                ([(st, t)], [_]) => {
                    if argmax_ok {
                        match self.model.forward_argmax(st, t) {
                            Ok(Some(id)) => {
                                picked = Some(id);
                                Ok(())
                            }
                            Ok(None) => {
                                let out = want.then_some(&mut self.batch_logits[..v]);
                                self.model.forward(st, t, out)
                            }
                            Err(e) => Err(e),
                        }
                    } else if let Some(fk) = fast_k {
                        match self.model.forward_top_k(st, t, fk) {
                            Ok(Some(cands)) => {
                                top_cands = Some(cands);
                                Ok(())
                            }
                            Ok(None) => {
                                let out = want.then_some(&mut self.batch_logits[..v]);
                                self.model.forward(st, t, out)
                            }
                            Err(e) => Err(e),
                        }
                    } else {
                        let out = want.then_some(&mut self.batch_logits[..v]);
                        self.model.forward(st, t, out)
                    }
                }
                (items, _) => self.model.forward_batch(items, &mut self.batch_logits),
            }
        };
        if r.is_ok() && matches!(batch, [Work::Decode { .. }]) {
            SpecCosts::ema(
                &mut self.spec_costs.decode_ms,
                t_pass.elapsed().as_secs_f64() * 1e3,
            );
            self.spec_costs.verifies_since_decode = 0;
        }
        if let Err(e) = r {
            // The states of the batch may be inconsistent: no request goes on from its own.
            let failed: Vec<(usize, String)> = batch
                .iter()
                .map(|w| match w {
                    Work::Decode { slot, .. } => (*slot, format!("decode: {e}")),
                    Work::Prefill { slot, .. } => (*slot, format!("prefill: {e}")),
                })
                .collect();
            self.fail_all(failed);
            return 0;
        }
        let mut n = 0;
        // Taken out of `self` while the loop calls `&mut self` methods.
        let batch_logits = std::mem::take(&mut self.batch_logits);
        for (k, w) in batch.iter().enumerate() {
            let out = &batch_logits[k * v..(k + 1) * v];
            match *w {
                Work::Decode { slot, last } => {
                    self.slots[slot].tokens.push(last);
                    if let Some(t) = picked {
                        self.emit(slot, t);
                    } else if let Some(cands) = top_cands.take() {
                        let a = self.slots[slot].active.as_mut().expect("busy slot");
                        let t = a.sampler.sample_candidates(&cands);
                        self.emit(slot, t);
                    } else {
                        self.logits.copy_from_slice(out);
                        self.sample(slot);
                    }
                    n += 1;
                }
                Work::Prefill { slot, next, end } => {
                    n += end - next;
                    let s = &mut self.slots[slot];
                    let a = s.active.as_mut().expect("busy slot");
                    let prompt = a.to_prefill();
                    s.tokens.extend_from_slice(&prompt[next..end]);
                    if end < prompt.len()
                        && let Some(st) = s.state.as_ref()
                    {
                        // Before the capture, which waits for the device.
                        let upto = (end + (end - next)).min(prompt.len());
                        self.model.prefetch_next(st, &prompt[end..upto]);
                    }
                    self.capture(slot);
                    let s = &mut self.slots[slot];
                    let a = s.active.as_mut().expect("busy slot");
                    if end < a.to_prefill().len() {
                        a.phase = Phase::Prefill { next: end };
                        continue;
                    }
                    if let Some((_, last)) = a.replay.take() {
                        // Back where the reply stopped: `last` was sampled and sent already.
                        a.phase = Phase::Decode { last };
                        continue;
                    }
                    self.logits.copy_from_slice(out);
                    if self.cfg.prompt_checkpoints {
                        let st = s.state.as_ref().expect("busy slot has a state");
                        // A failed checkpoint only loses the reuse.
                        s.mark = match self.model.checkpoint(st) {
                            Ok(cp) => {
                                self.stats.checkpoints += 1;
                                Some(Mark {
                                    pos: end,
                                    cp,
                                    logits: self.logits.clone(),
                                })
                            }
                            Err(_) => None,
                        };
                    }
                    self.sample(slot);
                }
            }
        }
        self.batch_logits = batch_logits;
        n
    }

    /// Loads into the L1, from the disk tier, the blocks of `prompt` (all but its last token)
    /// that the L1 lacks, as far as the chain goes on disk.
    fn warm_from_disk(&mut self, prompt: &[u32]) {
        let Some(p) = self.prefix.as_mut() else {
            return;
        };
        let Some(disk) = &p.disk else { return };
        let usable = prompt.len().saturating_sub(1) / p.block;
        let chain = chain_keys(&prompt[..usable * p.block], p.block);
        for (j, &key) in chain.iter().enumerate() {
            if p.cache.checkpoint(key).is_some() {
                continue;
            }
            let parent = (j > 0).then(|| chain[j - 1]);
            let tokens = &prompt[j * p.block..(j + 1) * p.block];
            let Some(b) = disk.get(key) else { return };
            if b.parent != parent || b.tokens != tokens {
                return;
            }
            let Some(cp) = self.model.decode_checkpoint(&b.checkpoint) else {
                return;
            };
            let cb = self.model.checkpoint_bytes(&cp);
            let n = b.payload.len();
            if p.cache
                .insert(parent, tokens, b.payload, n, Some((cp, cb)))
                .is_none()
            {
                return;
            }
        }
    }

    /// Keeps the block that ends at the slot's position, if it is a block boundary within the
    /// prompt and the block is not cached yet.
    fn capture(&mut self, i: usize) {
        let Some(p) = self.prefix.as_mut() else {
            return;
        };
        let slot = &self.slots[i];
        let a = slot.active.as_ref().expect("busy slot");
        let pos = slot.tokens.len();
        if pos == 0 || pos % p.block != 0 || pos > a.job.req.prompt.len() {
            return;
        }
        let j = pos / p.block - 1;
        let Some(&key) = a.chain.get(j) else { return };
        if p.cache.checkpoint(key).is_some() {
            return;
        }
        let parent = (j > 0).then(|| a.chain[j - 1]);
        if parent.is_some_and(|k| !p.cache.contains(k)) {
            return; // the chain has a hole (an evicted ancestor): nothing could reach this block
        }
        let st = slot.state.as_ref().expect("busy slot has a state");
        // A failed export only loses the reuse.
        let Ok(kv) = self.model.export_kv(st, pos - p.block, pos) else {
            return;
        };
        let Ok(cp) = self.model.checkpoint(st) else {
            return;
        };
        let cb = self.model.checkpoint_bytes(&cp);
        let n = kv.len();
        let tokens = if a.key_tokens.is_empty() {
            &a.job.req.prompt[pos - p.block..pos]
        } else {
            &a.key_tokens[pos - p.block..pos]
        };
        if let Some(d) = &p.disk
            && let Some(cpb) = self.model.encode_checkpoint(&cp)
        {
            d.put(BlockFile {
                key,
                parent,
                tokens: tokens.to_vec(),
                payload: kv.clone(),
                checkpoint: cpb,
            });
        }
        p.cache.insert(parent, tokens, kv, n, Some((cp, cb)));
    }

    fn slot_op(&mut self, i: usize, op: SlotOp) -> Result<SlotInfo, String> {
        use rustico_kv::disk::{SlotFile, read_slot, write_slot};
        let n = self.slots.len();
        let slot = self
            .slots
            .get_mut(i)
            .ok_or_else(|| format!("slot {i} does not exist (0..{n})"))?;
        if slot.active.is_some() {
            return Err(format!("slot {i} is busy"));
        }
        if let SlotOp::Erase = op {
            let tokens = slot.tokens.len();
            slot.reset();
            return Ok(SlotInfo { tokens, bytes: 0 });
        }
        let (tag, compress) = self.slot_files.ok_or("slot files are not enabled")?;
        match op {
            SlotOp::Save(path) => {
                let st = slot.state.as_ref().filter(|_| !slot.tokens.is_empty());
                let st = st.ok_or_else(|| format!("slot {i} is empty"))?;
                let len = slot.tokens.len();
                let payload = self
                    .model
                    .export_kv(st, 0, len)
                    .map_err(|e| format!("export: {e}"))?;
                let cp = self
                    .model
                    .checkpoint(st)
                    .map_err(|e| format!("checkpoint: {e}"))?;
                let checkpoint = self
                    .model
                    .encode_checkpoint(&cp)
                    .ok_or("this model cannot save its sequences")?;
                let f = SlotFile {
                    tokens: slot.tokens.clone(),
                    payload,
                    checkpoint,
                };
                let bytes = write_slot(&path, tag, &f, compress)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                Ok(SlotInfo { tokens: len, bytes })
            }
            SlotOp::Restore(path) => {
                let f = read_slot(&path, tag).map_err(|e| format!("{}: {e}", path.display()))?;
                if f.tokens.is_empty() || f.tokens.len() > self.cfg.n_ctx {
                    return Err(format!(
                        "{} positions do not fit the slot context of {}",
                        f.tokens.len(),
                        self.cfg.n_ctx
                    ));
                }
                let cp = self
                    .model
                    .decode_checkpoint(&f.checkpoint)
                    .ok_or("the file's recurrent state is not valid")?;
                slot.reset(); // free the old state first
                let mut st = self
                    .model
                    .new_state()
                    .map_err(|e| format!("new state: {e}"))?;
                self.model
                    .import_kv(&mut st, 0, &f.payload)
                    .map_err(|e| format!("import: {e}"))?;
                self.model
                    .restore_recurrent(&mut st, &cp)
                    .map_err(|e| format!("restore: {e}"))?;
                let tokens = f.tokens.len();
                slot.state = Some(st);
                slot.tokens = f.tokens;
                Ok(SlotInfo { tokens, bytes: 0 })
            }
            SlotOp::Erase => unreachable!("handled above"),
        }
    }

    /// Runs the waiting embedding requests on idle slots (the slot's cached sequence is lost).
    fn run_embeds(&mut self) {
        while !self.embeds.is_empty() {
            // the idle slot with the least to lose
            let Some(i) = (0..self.slots.len())
                .filter(|&i| self.slots[i].active.is_none())
                .min_by_key(|&i| self.slots[i].tokens.len())
            else {
                return;
            };
            let (tokens, reply) = self.embeds.pop_front().expect("not empty");
            let r = self.embed_on(i, &tokens);
            let _ = reply.send(r);
        }
    }

    fn embed_on(&mut self, i: usize, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.slots[i].reset();
        let mut st = self
            .model
            .new_state()
            .map_err(|e| format!("new state: {e}"))?;
        let max = self.model.max_batch();
        let mut out = vec![0.0f32; self.model.embed_dim()];
        let mut at = 0;
        while at < tokens.len() {
            let end = (at + max).min(tokens.len());
            let r = if end == tokens.len() {
                self.model
                    .forward_embed(&mut st, &tokens[at..end], &mut out)
            } else {
                self.model.forward(&mut st, &tokens[at..end], None)
            };
            r.map_err(|e| format!("embedding: {e}"))?;
            at = end;
        }
        Ok(out)
    }

    fn accept(&mut self, m: Msg) {
        match m {
            Msg::Shutdown => self.shutdown = true,
            Msg::Slot { slot, op, reply } => {
                let r = self.slot_op(slot, op);
                let _ = reply.send(r);
            }
            Msg::Embed { tokens, reply } => {
                let err = if self.model.embed_dim() == 0 {
                    Some("this model cannot make embeddings".to_string())
                } else if tokens.is_empty() {
                    Some("empty input".to_string())
                } else if tokens.len() > self.cfg.n_ctx {
                    Some(format!(
                        "input of {} tokens does not fit the slot context of {}",
                        tokens.len(),
                        self.cfg.n_ctx
                    ))
                } else if let Some(&t) = tokens.iter().find(|&&t| t as usize >= self.logits.len()) {
                    Some(format!("token {t} ≥ n_vocab {}", self.logits.len()))
                } else {
                    None
                };
                match err {
                    Some(e) => {
                        let _ = reply.send(Err(e));
                    }
                    None => self.embeds.push_back((tokens, reply)),
                }
            }
            Msg::Submit(job) => {
                self.client.unread.fetch_sub(1, Ordering::SeqCst);
                let r = &job.req;
                let err = if r.prompt.is_empty() {
                    Some("empty prompt".to_string())
                } else if r.prompt.len() > self.cfg.n_ctx {
                    Some(format!(
                        "prompt of {} tokens does not fit the slot context of {}",
                        r.prompt.len(),
                        self.cfg.n_ctx
                    ))
                } else if let Some(&t) = r.prompt.iter().find(|&&t| t as usize >= self.logits.len())
                {
                    Some(format!("token {t} ≥ n_vocab {}", self.logits.len()))
                } else {
                    None
                };
                match err {
                    Some(e) => {
                        self.client.pending.fetch_sub(1, Ordering::SeqCst);
                        self.stats.requests_failed += 1;
                        let _ = job.events.send(Event::Error(e));
                    }
                    None => {
                        // After the waiting jobs of the same or a higher priority.
                        let p = job.req.priority;
                        let at = self
                            .queue
                            .iter()
                            .position(|j| j.req.priority < p)
                            .unwrap_or(self.queue.len());
                        self.queue.insert(at, job);
                    }
                }
            }
        }
    }

    fn drop_cancelled(&mut self) {
        let mut kept = VecDeque::with_capacity(self.queue.len());
        for job in self.queue.drain(..) {
            if job.cancelled() {
                self.client.pending.fetch_sub(1, Ordering::SeqCst);
                self.stats.requests_cancelled += 1;
                let _ = job.events.send(Event::Done(Finish {
                    reason: FinishReason::Cancelled,
                    prompt_tokens: job.req.prompt.len(),
                    cached_tokens: 0,
                    generated: 0,
                    queued: job.submitted.elapsed(),
                    prefill: Duration::ZERO,
                    decode: Duration::ZERO,
                }));
            } else {
                kept.push_back(job);
            }
        }
        self.queue = kept;
        for i in self.order.clone() {
            if self.slots[i]
                .active
                .as_ref()
                .is_some_and(|a| a.job.cancelled())
            {
                self.finish(i, FinishReason::Cancelled);
            }
        }
    }

    /// How `slot` can take `prompt`: on from its tokens if they are a strict prefix of it, back
    /// to its checkpoint if that covers a prefix of it (the whole prompt included: the logits are
    /// kept), the longer of the two.
    fn reusable(slot: &Slot<F::State, F::Checkpoint>, prompt: &[u32]) -> Reuse {
        if slot.state.is_none() {
            return Reuse::Fresh;
        }
        let t = &slot.tokens;
        let extend = if !t.is_empty() && t.len() < prompt.len() && prompt.starts_with(t) {
            t.len()
        } else {
            0
        };
        let rewind = match &slot.mark {
            Some(m) if m.pos > extend && m.pos <= prompt.len() && prompt[..m.pos] == t[..m.pos] => {
                m.pos
            }
            _ => 0,
        };
        if rewind > 0 {
            Reuse::Rewind(rewind)
        } else if extend > 0 {
            Reuse::Extend(extend)
        } else {
            Reuse::Fresh
        }
    }

    /// Whether the images of `req` fit its prompt and the model takes them.
    /// The prompt as the prefix cache keys it: each image token becomes a value above the
    /// vocabulary derived from the image's hash and its index, so the same picture in the same
    /// place gives the same keys and a different one does not. `None` when an image has no hash.
    fn keyed_prompt(req: &Request) -> Option<Vec<u32>> {
        if req.media.iter().any(|m| m.hash == 0) {
            return None;
        }
        let mut k = req.prompt.clone();
        for m in &req.media {
            for i in 0..m.n() {
                let mut x = m.hash ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                x ^= x >> 33;
                x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
                x ^= x >> 33;
                if let Some(t) = k.get_mut(m.start + i) {
                    *t = 0x8000_0000 | (x as u32 & 0x7fff_ffff);
                }
            }
        }
        Some(k)
    }

    fn check_media(&self, req: &Request) -> Result<(), String> {
        if !self.model.media_supported() {
            return Err("this model does not take images".into());
        }
        let mut end = 0;
        for m in &req.media {
            if m.gh == 0 || m.gw == 0 || m.start < end || m.end() > req.prompt.len() {
                return Err(format!(
                    "image of {}×{} tokens at {} does not fit the prompt of {} tokens",
                    m.gh,
                    m.gw,
                    m.start,
                    req.prompt.len()
                ));
            }
            end = m.end();
        }
        Ok(())
    }

    fn admit(&mut self) {
        while let Some(job) = self.queue.front() {
            let free = (0..self.slots.len()).filter(|&i| self.slots[i].active.is_none());
            // Most reusable tokens; among equals, an empty slot, then the slot with the fewest
            // cached tokens (a short side request, such as a chat title, must not wipe the long
            // conversation that sits in another slot), then the lowest index.
            let best = free.max_by_key(|&i| {
                let s = &self.slots[i];
                (
                    Self::reusable(s, &job.req.prompt).tokens(),
                    s.state.is_none(),
                    std::cmp::Reverse(s.tokens.len()),
                    std::cmp::Reverse(i),
                )
            });
            let Some(i) = best else { break };
            let job = self.queue.pop_front().expect("front exists");
            self.client.pending.fetch_sub(1, Ordering::SeqCst);
            let has_media = !job.req.media.is_empty();
            if has_media && let Err(e) = self.check_media(&job.req) {
                self.stats.requests_failed += 1;
                let _ = job.events.send(Event::Error(e));
                continue;
            }
            let reuse = if has_media {
                Reuse::Fresh
            } else {
                Self::reusable(&self.slots[i], &job.req.prompt)
            };
            // The prefix cache keys the prompt; with images the placeholder tokens are replaced by
            // keys derived from the image's content (V3.2), and only when every image has a hash.
            let keyed = if has_media {
                Self::keyed_prompt(&job.req)
            } else {
                Some(job.req.prompt.clone())
            };
            if let Some(k) = &keyed {
                self.warm_from_disk(k);
            }
            // The cache is worth it when it covers more than the slot does. The last prompt
            // token is never taken from it: its logits are needed.
            let hit = match (self.prefix.as_mut(), &keyed) {
                (Some(p), Some(k)) if k.len() > 1 => p
                    .cache
                    .lookup(&k[..k.len() - 1], true)
                    .filter(|m| m.tokens > reuse.tokens()),
                _ => None,
            };
            let cached = hit.as_ref().map_or(reuse.tokens(), |m| m.tokens);
            let chain = match (&self.prefix, &keyed) {
                (Some(p), Some(k)) => chain_keys(k, p.block),
                _ => Vec::new(),
            };
            let slot = &mut self.slots[i];
            if let Some(m) = hit {
                slot.reset();
                let p = self.prefix.as_ref().expect("a hit needs the cache");
                let restored = (|| -> Result<F::State, F::Error> {
                    let mut st = self.model.new_state()?;
                    if has_media {
                        // Registered while the state is still at row 0: the rows imported below
                        // are then known to hold the images, and the positions after them follow.
                        self.model.attach_media(&mut st, &job.req.media)?;
                    }
                    for (b, &k) in m.keys.iter().enumerate() {
                        let kv = p.cache.payload(k).expect("matched block");
                        self.model.import_kv(&mut st, b * p.block, kv)?;
                    }
                    let last = *m.keys.last().expect("a match has blocks");
                    let cp = p.cache.checkpoint(last).expect("matched on a checkpoint");
                    self.model.restore_recurrent(&mut st, cp)?;
                    Ok(st)
                })();
                match restored {
                    Ok(st) => {
                        slot.state = Some(st);
                        slot.tokens.extend_from_slice(&job.req.prompt[..m.tokens]);
                        self.stats.prefix_restores += 1;
                        self.stats.prefix_restored_tokens += m.tokens as u64;
                    }
                    Err(e) => {
                        self.stats.requests_failed += 1;
                        let _ = job
                            .events
                            .send(Event::Error(format!("prefix restore: {e}")));
                        continue;
                    }
                }
            } else {
                match reuse {
                    Reuse::Fresh => {
                        // Free the old state before allocating the new one.
                        slot.reset();
                        match self.model.new_state() {
                            Ok(s) => slot.state = Some(s),
                            Err(e) => {
                                self.stats.requests_failed += 1;
                                let _ = job.events.send(Event::Error(format!("new state: {e}")));
                                continue;
                            }
                        }
                        if has_media {
                            let st = slot.state.as_mut().expect("just made");
                            if let Err(e) = self.model.attach_media(st, &job.req.media) {
                                slot.reset();
                                self.stats.requests_failed += 1;
                                let _ = job.events.send(Event::Error(format!("images: {e}")));
                                continue;
                            }
                        }
                    }
                    Reuse::Extend(_) => {}
                    Reuse::Rewind(n) => {
                        let st = slot.state.as_mut().expect("checked by reusable");
                        let m = slot.mark.as_ref().expect("checked by reusable");
                        if n < slot.tokens.len()
                            && let Err(e) = self.model.rewind(st, &m.cp)
                        {
                            slot.reset();
                            self.stats.requests_failed += 1;
                            let _ = job.events.send(Event::Error(format!("rewind: {e}")));
                            continue;
                        }
                        slot.tokens.truncate(n);
                        self.stats.rewinds += 1;
                    }
                }
            }
            let _ = job.events.send(Event::Started { slot: i, cached });
            let mut sampler = Sampler::new(job.req.sampler);
            sampler.set_logit_bias(job.req.logit_bias.clone());
            for &t in &job.req.prompt {
                sampler.accept(t);
            }
            if let Some(c) = &job.req.constraint {
                sampler.set_constraint(c.clone());
            }
            slot.active = Some(Active {
                sampler,
                phase: Phase::Prefill { next: cached },
                replay: None,
                cached,
                generated: 0,
                admitted: Instant::now(),
                first_token: None,
                queued: job.submitted.elapsed(),
                chain,
                key_tokens: if has_media {
                    keyed.unwrap_or_default()
                } else {
                    Vec::new()
                },
                ctx_cache: NgramCache::new(self.spec.map_or(1, |c| c.ngram_n)),
                ctx_observed: 0,
                spec_k: self.spec.map_or(0, |c| c.max_draft.div_ceil(2)),
                lookup_k: 2 * LOOKUP_SHORT_DRAFT,
                spec_skip: 0,
                job,
            });
            self.order.push_back(i);
        }
    }

    /// Samples from `self.logits` for slot `i`, emits the token and finishes or moves on.
    fn sample(&mut self, i: usize) {
        let a = self.slots[i].active.as_mut().expect("busy slot");
        let t = a.sampler.sample(&self.logits);
        self.emit(i, t);
    }

    /// Emits the sampled token `t` of slot `i`: it finishes the request or becomes the token to
    /// evaluate next. Returns whether the request finished.
    fn emit(&mut self, i: usize, t: u32) -> bool {
        let slot = &mut self.slots[i];
        let a = slot.active.as_mut().expect("busy slot");
        if a.job.req.top_logprobs > 0 {
            let (token, top) = top_logprobs(&self.logits, t, a.job.req.top_logprobs);
            let _ = a.job.events.send(Event::Logprobs { id: t, token, top });
        }
        a.sampler.accept(t);
        a.generated += 1;
        a.first_token.get_or_insert_with(Instant::now);
        let sent = a.job.events.send(Event::Token(t)).is_ok();
        let reason = if !sent {
            Some(FinishReason::Cancelled)
        } else if a.job.req.stop_tokens.contains(&t) {
            Some(FinishReason::Stop)
        } else if a.generated >= a.job.req.max_tokens {
            Some(FinishReason::Length)
        } else if slot.tokens.len() >= self.cfg.n_ctx {
            // No position left to evaluate `t`.
            Some(FinishReason::Context)
        } else {
            None
        };
        match reason {
            Some(r) => {
                self.finish(i, r);
                true
            }
            None => {
                a.phase = Phase::Decode { last: t };
                false
            }
        }
    }

    /// Tries to decode several tokens of slot `i` at once: drafts a continuation, runs
    /// `[last, draft…]` in one pass, keeps the longest prefix the model agrees with and goes
    /// back (state, then a short pass over the kept tokens) if some of the draft was wrong.
    /// Returns whether it ran (the slot has then advanced by at least one token).
    fn speculate(&mut self, i: usize) -> bool {
        let Some(cfg) = self.spec else { return false };
        let slot = &mut self.slots[i];
        let Some(a) = slot.active.as_mut() else {
            return false;
        };
        let Phase::Decode { last } = a.phase else {
            return false;
        };
        let temp = a.job.req.sampler.temperature;
        if temp < 0.0 || (temp > 0.0 && a.job.req.top_logprobs > 0) {
            return false;
        }
        if a.spec_skip > 0 {
            a.spec_skip -= 1;
            return false;
        }
        // Keep `decode_ms` calibrated to warm/thermal reality: if a cold-start spike froze
        // `decode_ms` high (e.g. 40 ms during initial NVMe page faults), running 1 plain decode
        // every 64 verifies refreshes the baseline so `best_draft_with` does not over-draft.
        if !cfg.force && self.spec_costs.verifies_since_decode >= 64 {
            self.spec_costs.verifies_since_decode = 0;
            return false;
        }
        // Positions left, and tokens still wanted: a pass writes `1 + k` positions.
        let room = self.cfg.n_ctx.saturating_sub(slot.tokens.len() + 1);
        let want = a.job.req.max_tokens.saturating_sub(a.generated + 1);
        let cap = room.min(want).min(self.model.max_batch() - 1);
        let block = cfg.block && self.model.block_draft_supported() && temp == 0.0;
        let k = if block { cfg.max_draft } else { a.spec_k }.min(cap);
        if k == 0 {
            return false;
        }
        let mut draft = Vec::new();
        let mut draft_dists: Vec<Vec<(u32, f32)>> = Vec::new();
        let src = if block {
            let kk = if cfg.force {
                k
            } else {
                match self.spec_costs.best_draft_for(
                    DraftSource::Block,
                    k,
                    self.spec_costs.draft_ms.unwrap_or(5.0),
                ) {
                    Some(kk) => kk.min(k),
                    None => return false,
                }
            };
            let st = slot.state.as_mut().expect("busy slot has a state");
            let t_draft = Instant::now();
            if let Err(e) = self.model.block_draft(st, last, kk, &mut draft) {
                self.fail(i, format!("block draft: {e}"));
                return true;
            }
            self.stats.spec_draft_time += t_draft.elapsed();
            if !draft.is_empty() {
                SpecCosts::ema(
                    &mut self.spec_costs.draft_ms,
                    t_draft.elapsed().as_secs_f64() * 1e3 / draft.len() as f64,
                );
            }
            draft.truncate(kk);
            Some(DraftSource::Block)
        } else {
            let src =
                self.ngram_or_mtp_draft(i, last, k, cap, temp > 0.0, &mut draft, &mut draft_dists);
            if self.slots[i].active.is_none() {
                return true;
            }
            src
        };
        let Some(src) = src else {
            return false;
        };
        if draft.is_empty() {
            return false;
        }
        self.verify_draft(i, last, draft, draft_dists, src)
    }

    /// The n-gram caches' draft for slot `i`, or the MTP block's when they have none (the slot
    /// fails on an MTP error).
    #[allow(clippy::too_many_arguments)]
    fn ngram_or_mtp_draft(
        &mut self,
        i: usize,
        last: u32,
        k: usize,
        cap: usize,
        sampled: bool,
        draft: &mut Vec<u32>,
        draft_dists: &mut Vec<Vec<(u32, f32)>>,
    ) -> Option<DraftSource> {
        let cfg = self.spec?;
        let slot = &mut self.slots[i];
        let a = slot.active.as_mut()?;
        let mut ctx = Vec::with_capacity(slot.tokens.len() + 1);
        ctx.extend_from_slice(&slot.tokens);
        ctx.push(last);
        if cfg.ngram {
            a.ctx_cache.observe(&ctx, a.ctx_observed);
            a.ctx_observed = ctx.len();
            let set = &mut self.ngram.as_mut().expect("speculation has a set").set;
            // The shared caches need a stronger signal than the request's own text.
            let (d1, src) = set.draft_in(&a.ctx_cache, &ctx, k, cfg.min_count_context);
            *draft = d1;
            if matches!(
                src,
                Some(rustico_spec::ngram::Source::Dynamic | rustico_spec::ngram::Source::Static)
            ) {
                let (d2, _) = set.draft_in(&NgramCache::new(1), &ctx, k, cfg.min_count_shared);
                *draft = d2;
            }
            if !draft.is_empty() {
                let kk = if cfg.force {
                    draft.len()
                } else {
                    match self
                        .spec_costs
                        .best_draft_for(DraftSource::Ngram, draft.len(), 0.0)
                    {
                        Some(kk) => kk.min(draft.len()),
                        None => {
                            draft.clear();
                            0
                        }
                    }
                };
                if kk > 0 {
                    draft.truncate(kk);
                    draft_dists.clear();
                    return Some(DraftSource::Ngram);
                }
            }
        } else if cfg.mtp && cfg.prompt_lookup_min_n >= 2 {
            // High-precision zero-cost prompt-lookup alongside MTP: only triggers on exact
            // repeated suffixes (>= 3 tokens in greedy, >= 4 in sampled mode), never 1-grams.
            let min_n = if sampled {
                cfg.prompt_lookup_min_n.max(4)
            } else {
                cfg.prompt_lookup_min_n
            };
            let cap_lookup = cfg.max_draft.min(cap);
            let (mut pl, matched) = rustico_spec::ngram::prompt_lookup_matched(
                &ctx,
                cap_lookup,
                min_n,
                6,
                4096,
                LOOKUP_LONG_MATCH,
            );
            // A few equal tokens happen by chance; many mean the text is being copied.
            pl.truncate(if matched < LOOKUP_LONG_MATCH {
                LOOKUP_SHORT_DRAFT
            } else {
                a.lookup_k
            });
            if pl.len() >= 2 {
                *draft = pl;
                draft_dists.clear();
                return Some(DraftSource::Ngram);
            }
        }
        if cfg.mtp && self.model.mtp_supported() {
            let mtp_cap = cfg.mtp_max_draft.max(1).min(cfg.max_draft).min(cap);
            let kk = if cfg.force {
                self.spec_costs
                    .best_draft_for_force(
                        DraftSource::Mtp,
                        mtp_cap,
                        self.spec_costs.draft_ms.unwrap_or(1.0),
                    )
                    .min(mtp_cap)
            } else {
                self.spec_costs
                    .best_draft_for(
                        DraftSource::Mtp,
                        mtp_cap,
                        self.spec_costs.draft_ms.unwrap_or(1.0),
                    )?
                    .min(mtp_cap)
            };
            let st = slot.state.as_mut().expect("busy slot has a state");
            let t_draft = Instant::now();
            if sampled {
                let top_k = a.sampler.fast_top_k().unwrap_or(64);
                match self.model.mtp_draft_sampled(
                    st,
                    last,
                    kk,
                    top_k,
                    cfg.mtp_min_p,
                    &mut a.sampler,
                    draft,
                    draft_dists,
                ) {
                    Ok(true) => {}
                    Ok(false) => {
                        draft_dists.clear();
                        if let Err(e) = self.model.mtp_draft(st, last, kk, cfg.mtp_min_p, draft) {
                            self.fail(i, format!("mtp draft: {e}"));
                            return None;
                        }
                    }
                    Err(e) => {
                        self.fail(i, format!("mtp draft: {e}"));
                        return None;
                    }
                }
            } else if let Err(e) = self.model.mtp_draft(st, last, kk, cfg.mtp_min_p, draft) {
                self.fail(i, format!("mtp draft: {e}"));
                return None;
            }
            let elapsed = t_draft.elapsed();
            self.stats.spec_draft_time += elapsed;
            if !draft.is_empty() {
                SpecCosts::ema(
                    &mut self.spec_costs.draft_ms,
                    elapsed.as_secs_f64() * 1e3 / draft.len() as f64,
                );
                return Some(DraftSource::Mtp);
            }
        }
        None
    }

    /// Runs `[last, draft…]` for slot `i` in one pass and keeps what the model agrees with.
    fn verify_draft(
        &mut self,
        i: usize,
        last: u32,
        draft: Vec<u32>,
        draft_dists: Vec<Vec<(u32, f32)>>,
        src: DraftSource,
    ) -> bool {
        let Some(cfg) = self.spec else { return false };
        let slot = &mut self.slots[i];
        let k = draft.len();
        let tokens: Vec<u32> = std::iter::once(last).chain(draft).collect();
        let v = self.logits.len();
        let mut lg = std::mem::take(&mut self.spec_logits);
        let st = slot.state.as_mut().expect("busy slot has a state");
        let allow_fast = std::env::var_os("RUSTICO_VERIFY_LOGITS").is_none();
        let sampled = slot
            .active
            .as_ref()
            .is_some_and(|a| a.job.req.sampler.temperature > 0.0);
        // A plain greedy request needs only the index of each position's largest logit; a
        // bounded top-k sampled request needs only the top-k exact candidates per position.
        let greedy = allow_fast
            && !sampled
            && slot
                .active
                .as_ref()
                .is_some_and(|a| a.sampler.is_plain_greedy() && a.job.req.top_logprobs == 0);
        let fast_k = if allow_fast && sampled {
            slot.active
                .as_ref()
                .filter(|a| a.job.req.top_logprobs == 0)
                .and_then(|a| a.sampler.fast_top_k())
        } else {
            None
        };
        let mut picked: Option<Vec<u32>> = None;
        let mut top_cands: Option<Vec<Vec<(u32, f32)>>> = None;
        let t_verify = Instant::now();
        let r = self.model.spec_begin(st).and_then(|()| {
            if greedy {
                let mut ids = vec![0u32; tokens.len()];
                if self.model.verify_argmax(st, &tokens, &mut ids)? {
                    picked = Some(ids);
                    return Ok(());
                }
            } else if let Some(fk) = fast_k {
                let mut cands = vec![Vec::new(); tokens.len()];
                if self.model.verify_top_k(st, &tokens, fk, &mut cands)? {
                    top_cands = Some(cands);
                    return Ok(());
                }
            }
            lg.resize(tokens.len() * v, 0.0);
            self.model.verify(st, &tokens, &mut lg)
        });
        let took = t_verify.elapsed();
        self.stats.spec_verify_time += took;
        self.spec_costs.verifies_since_decode =
            self.spec_costs.verifies_since_decode.saturating_add(1);
        SpecCosts::ema(
            &mut self.spec_costs.verify_ms_per_token,
            took.as_secs_f64() * 1e3 / tokens.len() as f64,
        );
        if let Some(t1) = self.spec_costs.decode_ms
            && tokens.len() > 1
        {
            let extra = (took.as_secs_f64() * 1e3 - t1) / (tokens.len() - 1) as f64;
            let slot = &mut self.spec_costs.verify_extra_ms;
            // the first passes are cold (kernels compiled on first use): forget them fast
            *slot = Some(slot.map_or(extra, |o| 0.5 * o + 0.5 * extra.max(0.1)));
        }
        if let Err(e) = r {
            self.spec_logits = lg;
            self.fail(i, format!("verify: {e}"));
            return true;
        }
        // Walk the positions: position j's logits say what follows tokens[j].
        let mut m = 0;
        if sampled {
            for j in 0..=k {
                self.slots[i].tokens.push(tokens[j]);
                let p_j = if let Some(cands) = &top_cands {
                    let a = self.slots[i].active.as_mut().expect("busy slot");
                    a.sampler.distribution_candidates(&cands[j])
                } else {
                    self.logits.copy_from_slice(&lg[j * v..(j + 1) * v]);
                    let a = self.slots[i].active.as_mut().expect("busy slot");
                    a.sampler.distribution(&self.logits)
                };
                if j < k {
                    let q_j = draft_dists.get(j).map(|v| v.as_slice());
                    let corr = {
                        let a = self.slots[i].active.as_mut().expect("busy slot");
                        a.sampler.speculative_accept(&p_j, q_j, tokens[j + 1])
                    };
                    match corr {
                        None => {
                            let finished = self.emit(i, tokens[j + 1]);
                            m = j;
                            if finished {
                                break;
                            }
                        }
                        Some(t) => {
                            let _ = self.emit(i, t);
                            m = j;
                            break;
                        }
                    }
                } else {
                    let bonus = {
                        let a = self.slots[i].active.as_mut().expect("busy slot");
                        a.sampler.draw_probs(&p_j)
                    };
                    let _ = self.emit(i, bonus);
                    m = k;
                }
            }
        } else {
            for j in 0..=k {
                self.slots[i].tokens.push(tokens[j]);
                let t = if let Some(ids) = &picked {
                    ids[j]
                } else {
                    self.logits.copy_from_slice(&lg[j * v..(j + 1) * v]);
                    let a = self.slots[i].active.as_mut().expect("busy slot");
                    a.sampler.sample(&self.logits)
                };
                let finished = self.emit(i, t);
                m = j;
                if finished || j == k || t != tokens[j + 1] {
                    break;
                }
            }
        }
        self.spec_logits = lg;
        self.stats.spec_verifies += 1;
        self.stats.spec_drafted += k as u64;
        self.stats.spec_accepted += m as u64;
        self.stats.spec_kept[m.min(SPEC_KEPT_BUCKETS - 1)] += 1;
        self.spec_costs.record_accept(src, m, k);
        let slot = &mut self.slots[i];
        if src == DraftSource::Ngram
            && let Some(a) = slot.active.as_mut()
        {
            a.lookup_k = next_lookup_k(a.lookup_k, m, k, cfg.max_draft);
        }
        // `emit` may have finished a multimodal request and called `slot.reset()` (dropping
        // `slot.state` so image KV rows cannot leak into a subsequent prompt). Nothing to roll
        // back or advance once the slot has already been reset.
        if let Some(st) = slot.state.as_mut() {
            if m < k {
                self.stats.spec_rollbacks += 1;
                let t_back = Instant::now();
                // The pass advanced past the kept tokens: back, then re-run the kept ones.
                let fixed = match self.model.spec_restore(st, &tokens, m) {
                    Ok(true) => Ok(()),
                    Ok(false) => self
                        .model
                        .spec_rollback(st)
                        .and_then(|()| self.model.forward(st, &tokens[..=m], None)),
                    Err(e) => Err(e),
                };
                self.stats.spec_rollback_time += t_back.elapsed();
                SpecCosts::ema(
                    &mut self.spec_costs.rollback_ms,
                    t_back.elapsed().as_secs_f64() * 1e3,
                );
                if let Err(e) = fixed {
                    if slot.active.is_some() {
                        self.fail(i, format!("rollback: {e}"));
                    } else {
                        slot.reset();
                    }
                    return true;
                }
            } else {
                self.model.spec_commit(st);
                if let Err(e) = self.model.spec_advance(st, &tokens) {
                    if slot.active.is_some() {
                        self.fail(i, format!("mtp advance: {e}"));
                    } else {
                        slot.reset();
                    }
                    return true;
                }
            }
        }
        if let Some(a) = self.slots[i].active.as_mut() {
            if m == k {
                let step = if src == DraftSource::Mtp { 1 } else { 2 };
                a.spec_k = (a.spec_k + step).min(cfg.max_draft);
            } else if m == 0 {
                a.spec_k = (a.spec_k / 2).max(1);
                // Skipping 2 steps after a miss helps n-gram-only speculation avoid thrashing on
                // non-repetitive text, but penalizes neural MTP (independent per-step acceptance).
                if src == DraftSource::Ngram && !cfg.mtp {
                    a.spec_skip = 2;
                }
            }
        }
        true
    }

    fn finish(&mut self, i: usize, reason: FinishReason) {
        let a = self.slots[i].active.take().expect("busy slot");
        let had_media = !a.job.req.media.is_empty();
        self.order.retain(|&j| j != i);
        let now = Instant::now();
        let first = a.first_token.unwrap_or(now);
        let f = Finish {
            reason,
            prompt_tokens: a.job.req.prompt.len(),
            cached_tokens: a.cached,
            generated: a.generated,
            queued: a.queued,
            prefill: first - a.admitted,
            decode: now - first,
        };
        let s = &mut self.stats;
        if reason == FinishReason::Cancelled {
            s.requests_cancelled += 1;
        } else {
            s.requests_done += 1;
        }
        s.prompt_tokens += f.prompt_tokens as u64;
        s.cached_tokens += f.cached_tokens as u64;
        s.generated_tokens += f.generated as u64;
        s.prefill_time += f.prefill;
        s.decode_time += f.decode;
        let _ = a.job.events.send(Event::Done(f));
        if self.recent.len() == RECENT {
            self.recent.pop_front();
        }
        self.recent.push_back(RequestRecord {
            id: a.job.id,
            finished_unix: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
            finish: f,
        });
        self.publish_metrics();
        if reason != FinishReason::Cancelled
            && !had_media
            && let Some(n) = self.ngram.as_mut()
        {
            n.set.finish_request(&self.slots[i].tokens);
            n.since += 1;
            if n.since >= n.every {
                self.save_ngram();
            }
        }
        if had_media {
            // The state holds the images: no other prompt may continue from it.
            self.slots[i].reset();
        }
    }

    /// A pass of slot `i` failed: see [`Self::fail_all`].
    fn fail(&mut self, i: usize, msg: String) {
        self.fail_all(vec![(i, msg)]);
    }

    /// One pass over these slots failed: their states may be inconsistent. If it was memory
    /// (another program took some of the device's) and the model can free some, each request goes
    /// on: a prompt starts over, a reply is evaluated again up to where it stopped. The others
    /// end with the error.
    fn fail_all(&mut self, failed: Vec<(usize, String)>) {
        let mut most = None;
        for (i, _) in &failed {
            let a = self.slots[*i].active.as_mut().expect("busy slot");
            if a.generated >= a.job.retried_at + RETRY_PROGRESS {
                a.job.retries = 0;
            }
            if a.job.retries < MAX_RETRIES {
                most = most.max(Some(a.job.retries));
            }
        }
        // Once for the whole pass: it failed once.
        let room = most.is_some_and(|n| self.model.make_room((512 << 20) << n));
        for (i, msg) in failed {
            let slot = &mut self.slots[i];
            let mut a = slot.active.take().expect("busy slot");
            if !room || a.job.retries >= MAX_RETRIES {
                self.end_failed(i, a, msg);
                continue;
            }
            a.job.retries += 1;
            a.job.retried_at = a.generated;
            let replay = match (a.replay.take(), &a.phase) {
                (Some(r), _) => r,
                (None, Phase::Decode { last }) => (slot.tokens.clone(), *last),
                (None, Phase::Prefill { .. }) => {
                    tracing::warn!("{msg}; freed some memory, starting the prompt again");
                    self.order.retain(|&j| j != i);
                    slot.reset();
                    self.client.pending.fetch_add(1, Ordering::SeqCst);
                    self.queue.push_front(a.job);
                    continue;
                }
            };
            match self.restore_for(i, &a.job.req.media) {
                Ok(next) => {
                    tracing::warn!(
                        "{msg}; freed some memory, evaluating {} tokens again to go on",
                        replay.0.len() - next
                    );
                    a.phase = if next == replay.0.len() {
                        Phase::Decode { last: replay.1 }
                    } else {
                        a.replay = Some(replay);
                        Phase::Prefill { next }
                    };
                    self.slots[i].active = Some(a);
                }
                Err(e) => self.end_failed(i, a, format!("{msg}; then: {e}")),
            }
        }
    }

    fn end_failed(&mut self, i: usize, a: Active, msg: String) {
        self.order.retain(|&j| j != i);
        self.slots[i].reset();
        self.stats.requests_failed += 1;
        let _ = a.job.events.send(Event::Error(msg));
    }

    /// Brings slot `i`, whose state may be inconsistent, to a sound one: its prompt checkpoint, or
    /// an empty state. How many of its tokens that one holds.
    fn restore_for(&mut self, i: usize, media: &[Media]) -> Result<usize, F::Error> {
        let slot = &mut self.slots[i];
        if media.is_empty()
            && let (Some(st), Some(m)) = (slot.state.as_mut(), slot.mark.as_ref())
            && m.pos <= slot.tokens.len()
            && self.model.rewind(st, &m.cp).is_ok()
        {
            slot.tokens.truncate(m.pos);
            return Ok(m.pos);
        }
        // Free the old state before allocating the new one.
        slot.reset();
        let mut st = self.model.new_state()?;
        if !media.is_empty() {
            self.model.attach_media(&mut st, media)?;
        }
        slot.state = Some(st);
        Ok(0)
    }
}

/// Log-probabilities of `token` and of the `n` most likely tokens under `logits`.
fn top_logprobs(logits: &[f32], token: u32, n: usize) -> (f32, Vec<(u32, f32)>) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = max + logits.iter().map(|&l| (l - max).exp()).sum::<f32>().ln();
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(n + 1);
    for (i, &l) in logits.iter().enumerate() {
        if top.len() == n && l <= top[n - 1].1 {
            continue;
        }
        let at = top.partition_point(|&(_, v)| v >= l);
        top.insert(at, (i as u32, l));
        top.truncate(n);
    }
    for t in &mut top {
        t.1 -= lse;
    }
    (logits[token as usize] - lse, top)
}

/// Collects a request's events until it ends: the generated tokens and how it finished.
pub fn collect(h: &RequestHandle) -> Result<(Vec<u32>, Finish), String> {
    let mut out = Vec::new();
    for ev in h.events.iter() {
        match ev {
            Event::Started { .. } => {}
            Event::Token(t) => out.push(t),
            Event::Logprobs { .. } => {}
            Event::Done(f) => return Ok((out, f)),
            Event::Error(e) => return Err(e),
        }
    }
    Err("the scheduler has stopped".into())
}

#[cfg(test)]
mod tests;
