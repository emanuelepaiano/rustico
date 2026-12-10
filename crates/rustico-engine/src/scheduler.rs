//! Request scheduler: slots, queue, chunked prefill interleaved with decode, cancellation.
//!
//! The scheduler owns a fixed number of **slots**; each holds the state of one sequence (KV cache,
//! recurrent states) and, while busy, one request. Requests wait in a FIFO queue until a slot is
//! free. Every [`Scheduler::step`]:
//!
//! 1. takes new requests and drops the cancelled ones;
//! 2. admits queued requests into free slots, preferring the slot whose cached tokens are a
//!    prefix of the prompt (a chat that goes on: only the new tokens are evaluated);
//! 3. runs one decode token for every slot that is generating;
//! 4. runs **one** prefill chunk of at most `prefill_chunk` tokens for the oldest slot still
//!    reading its prompt.
//!
//! So a long prompt never stalls the requests that are already generating for more than one chunk
//! (continuous batching at the step level). Each forward pass still covers one sequence: fusing
//! the decode tokens of several slots in one pass needs multi-sequence ops in the backend
//! (MILESTONES M5, scheduler sub-item b).
//!
//! The model is reached through [`Forward`], so the scheduler is tested with a fake model.
//! [`Scheduler::run`] is the blocking loop fed by [`Client`]s from other threads; each request
//! streams [`Event`]s on its own channel and is cancelled by [`RequestHandle::cancel`] or by
//! dropping the handle.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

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
    /// Runs `tokens` (the next positions of `st`); with `logits`, writes the last token's logits
    /// (`n_vocab`) into it.
    fn forward(
        &mut self,
        st: &mut Self::State,
        tokens: &[u32],
        logits: Option<&mut [f32]>,
    ) -> Result<(), Self::Error>;
    /// The sequence `st` at its current position.
    fn checkpoint(&mut self, st: &Self::State) -> Result<Self::Checkpoint, Self::Error>;
    /// Brings `st` back to `cp`, taken from it earlier (and not rewound to before it since).
    fn rewind(&mut self, st: &mut Self::State, cp: &Self::Checkpoint) -> Result<(), Self::Error>;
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
}

impl Request {
    pub fn new(prompt: Vec<u32>, max_tokens: usize, sampler: SamplerParams) -> Self {
        Self {
            prompt,
            max_tokens,
            sampler,
            stop_tokens: Vec::new(),
            logit_bias: Vec::new(),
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
    /// Checkpoint each slot at the end of its prompt (with the logits there): a later prompt
    /// that starts with it (the same prompt again, a chat whose last answer was changed) goes
    /// back to it instead of starting over. Costs a host copy of the recurrent states per
    /// request (~63 MB on Qwen4-35B-A3B).
    pub prompt_checkpoints: bool,
}

/// Counters since the scheduler started.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SchedulerStats {
    pub requests_done: u64,
    pub requests_cancelled: u64,
    pub requests_failed: u64,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    /// Prompt checkpoints taken, and requests that went back to one.
    pub checkpoints: u64,
    pub rewinds: u64,
    pub generated_tokens: u64,
    pub prefill_time: Duration,
    pub decode_time: Duration,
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
    #[allow(dead_code)]
    id: u64,
    req: Request,
    events: Sender<Event>,
    cancel: Arc<AtomicBool>,
    submitted: Instant,
}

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
    sampler: Sampler,
    cached: usize,
    generated: usize,
    admitted: Instant,
    first_token: Option<Instant>,
    queued: Duration,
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
    Shutdown,
}

/// Submits requests to a [`Scheduler`] running [`Scheduler::run`] on another thread.
#[derive(Clone)]
pub struct Client {
    tx: Sender<Msg>,
    next_id: Arc<AtomicU64>,
    /// Requests sent but not yet taken by the scheduler.
    pending: Arc<AtomicUsize>,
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

#[derive(Debug, thiserror::Error)]
#[error("the scheduler has stopped")]
pub struct Stopped;

impl Client {
    pub fn submit(&self, req: Request) -> Result<RequestHandle, Stopped> {
        let (job, h) = self.job(req);
        self.pending.fetch_add(1, Ordering::SeqCst);
        if self.tx.send(Msg::Submit(job)).is_err() {
            self.pending.fetch_sub(1, Ordering::SeqCst);
            return Err(Stopped);
        }
        Ok(h)
    }

    /// Asks the loop to return once the requests already submitted are done.
    pub fn shutdown(&self) {
        let _ = self.tx.send(Msg::Shutdown);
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
    /// Admission order of the busy slots (prefill goes to the oldest).
    order: VecDeque<usize>,
    logits: Vec<f32>,
    rx: Receiver<Msg>,
    client: Client,
    shutdown: bool,
    stats: SchedulerStats,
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
            model,
            cfg,
            slots,
            queue: VecDeque::new(),
            order: VecDeque::new(),
            rx,
            client: Client {
                tx,
                next_id: Arc::new(AtomicU64::new(0)),
                pending: Arc::new(AtomicUsize::new(0)),
            },
            shutdown: false,
            stats: SchedulerStats::default(),
        })
    }

    pub fn client(&self) -> Client {
        self.client.clone()
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.cfg
    }

    pub fn stats(&self) -> &SchedulerStats {
        &self.stats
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
            && self.order.is_empty()
            && self.client.pending.load(Ordering::SeqCst) == 0
    }

    /// Runs until a client calls [`Client::shutdown`] (and the work already submitted is done)
    /// or every client is dropped. Blocks while idle.
    pub fn run(mut self) -> SchedulerStats {
        // Drop our own sender, so the loop ends once the last external client is gone.
        let (dummy, _) = mpsc::channel();
        self.client.tx = dummy;
        loop {
            if self.idle() {
                if self.shutdown {
                    break;
                }
                match self.rx.recv_timeout(Duration::from_millis(200)) {
                    Ok(m) => self.accept(m),
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
            self.step();
        }
        self.stats
    }

    /// One scheduling iteration (see the module docs). Returns the tokens evaluated.
    pub fn step(&mut self) -> usize {
        while let Ok(m) = self.rx.try_recv() {
            self.accept(m);
        }
        self.drop_cancelled();
        self.admit();
        let mut n = 0;
        let busy: Vec<usize> = self.order.iter().copied().collect();
        for &i in &busy {
            if matches!(
                self.slots[i].active.as_ref().map(|a| &a.phase),
                Some(Phase::Decode { .. })
            ) {
                n += self.decode(i);
            }
        }
        if let Some(i) = self.order.iter().copied().find(|&i| {
            matches!(
                self.slots[i].active.as_ref().map(|a| &a.phase),
                Some(Phase::Prefill { .. })
            )
        }) {
            n += self.prefill(i);
        }
        n
    }

    fn accept(&mut self, m: Msg) {
        match m {
            Msg::Shutdown => self.shutdown = true,
            Msg::Submit(job) => {
                self.client.pending.fetch_sub(1, Ordering::SeqCst);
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
                        self.stats.requests_failed += 1;
                        let _ = job.events.send(Event::Error(e));
                    }
                    None => self.queue.push_back(job),
                }
            }
        }
    }

    fn drop_cancelled(&mut self) {
        let mut kept = VecDeque::with_capacity(self.queue.len());
        for job in self.queue.drain(..) {
            if job.cancelled() {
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

    fn admit(&mut self) {
        while let Some(job) = self.queue.front() {
            let free = (0..self.slots.len()).filter(|&i| self.slots[i].active.is_none());
            // Most reusable tokens; among equals, an empty slot, then the lowest index.
            let best = free.max_by_key(|&i| {
                let s = &self.slots[i];
                (
                    Self::reusable(s, &job.req.prompt).tokens(),
                    s.state.is_none(),
                    std::cmp::Reverse(i),
                )
            });
            let Some(i) = best else { break };
            let job = self.queue.pop_front().expect("front exists");
            let reuse = Self::reusable(&self.slots[i], &job.req.prompt);
            let cached = reuse.tokens();
            let slot = &mut self.slots[i];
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
            let _ = job.events.send(Event::Started { slot: i, cached });
            let mut sampler = Sampler::new(job.req.sampler);
            sampler.set_logit_bias(job.req.logit_bias.clone());
            for &t in &job.req.prompt {
                sampler.accept(t);
            }
            slot.active = Some(Active {
                sampler,
                phase: Phase::Prefill { next: cached },
                cached,
                generated: 0,
                admitted: Instant::now(),
                first_token: None,
                queued: job.submitted.elapsed(),
                job,
            });
            self.order.push_back(i);
        }
    }

    fn prefill(&mut self, i: usize) -> usize {
        let chunk = self.cfg.prefill_chunk.min(self.model.max_batch());
        let slot = &mut self.slots[i];
        let a = slot.active.as_mut().expect("busy slot");
        let Phase::Prefill { next } = a.phase else {
            unreachable!("prefill of a decoding slot")
        };
        let prompt = &a.job.req.prompt;
        if next == prompt.len() {
            // The whole prompt is the slot's checkpoint: its logits are kept.
            let m = slot.mark.as_ref().expect("admitted by its checkpoint");
            self.logits.copy_from_slice(&m.logits);
            self.sample(i);
            return 0;
        }
        let end = (next + chunk).min(prompt.len());
        let last = end == prompt.len();
        let st = slot.state.as_mut().expect("busy slot has a state");
        let r = self.model.forward(
            st,
            &prompt[next..end],
            last.then_some(self.logits.as_mut_slice()),
        );
        if let Err(e) = r {
            self.fail(i, format!("prefill: {e}"));
            return 0;
        }
        slot.tokens.extend_from_slice(&prompt[next..end]);
        let n = end - next;
        if last && self.cfg.prompt_checkpoints {
            // A failed checkpoint only loses the reuse.
            slot.mark = match self.model.checkpoint(&*st) {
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
        if last {
            self.sample(i);
        } else {
            a.phase = Phase::Prefill { next: end };
        }
        n
    }

    fn decode(&mut self, i: usize) -> usize {
        let slot = &mut self.slots[i];
        let a = slot.active.as_ref().expect("busy slot");
        let Phase::Decode { last } = a.phase else {
            unreachable!("decode of a prefilling slot")
        };
        let st = slot.state.as_mut().expect("busy slot has a state");
        if let Err(e) = self
            .model
            .forward(st, &[last], Some(self.logits.as_mut_slice()))
        {
            self.fail(i, format!("decode: {e}"));
            return 0;
        }
        slot.tokens.push(last);
        self.sample(i);
        1
    }

    /// Samples from `self.logits` for slot `i`, emits the token and finishes or moves on.
    fn sample(&mut self, i: usize) {
        let slot = &mut self.slots[i];
        let a = slot.active.as_mut().expect("busy slot");
        let t = a.sampler.sample(&self.logits);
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
            Some(r) => self.finish(i, r),
            None => a.phase = Phase::Decode { last: t },
        }
    }

    fn finish(&mut self, i: usize, reason: FinishReason) {
        let a = self.slots[i].active.take().expect("busy slot");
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
    }

    /// A forward pass failed: the state may be inconsistent, so it is dropped.
    fn fail(&mut self, i: usize, msg: String) {
        let a = self.slots[i].active.take().expect("busy slot");
        self.order.retain(|&j| j != i);
        self.slots[i].reset();
        self.stats.requests_failed += 1;
        let _ = a.job.events.send(Event::Error(msg));
    }
}

/// Collects a request's events until it ends: the generated tokens and how it finished.
pub fn collect(h: &RequestHandle) -> Result<(Vec<u32>, Finish), String> {
    let mut out = Vec::new();
    for ev in h.events.iter() {
        match ev {
            Event::Started { .. } => {}
            Event::Token(t) => out.push(t),
            Event::Done(f) => return Ok((out, f)),
            Event::Error(e) => return Err(e),
        }
    }
    Err("the scheduler has stopped".into())
}

#[cfg(test)]
mod tests;
