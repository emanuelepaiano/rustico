use super::*;

const V: usize = 50;
/// Evaluating this token fails.
const POISON: u32 = 49;

#[derive(Debug, thiserror::Error)]
#[error("fake failure")]
struct FakeError;

/// The next token is a hash of the whole history, so a wrong state, order or chunking shows up
/// in the output. Records every forward pass.
#[derive(Default)]
struct Fake {
    max_batch: usize,
    /// (state id, tokens) of every pass.
    calls: Vec<(usize, usize)>,
    states: usize,
    rewinds: usize,
    imports: usize,
    /// A model whose next token depends on the last one (and, now and then, on the length):
    /// repetitive enough for n-gram drafts, with some wrong ones.
    cyclic: bool,
    /// Offers a draft head (right except when the position is a multiple of 3), and the tokens
    /// `spec_advance` was told about.
    mtp: bool,
    mtp_draft_lens: Vec<usize>,
    advanced: usize,
    /// Offers a block drafter (right except when the position is a multiple of 4); its passes.
    block: bool,
    block_drafts: usize,
    /// Passes of `verify` and of `spec_rollback`.
    verifies: usize,
    spec_rollbacks: usize,
    /// Per batched pass: (state id, tokens) of each sequence.
    batches: Vec<Vec<(usize, usize)>>,
    /// Takes images; `attached`: (state id, images) of every `attach_media`.
    media: bool,
    attached: Vec<(usize, usize)>,
    /// The next passes that fail for lack of memory; `make_room` calls, and whether they help.
    short: usize,
    rooms: Vec<usize>,
    spare: bool,
    /// Counts the operations that may fail; those numbered here do, half-way.
    ops: usize,
    fail_ops: Vec<usize>,
}

struct FakeState {
    id: usize,
    hist: Vec<u32>,
    saved: Option<Vec<u32>>,
}

fn next_cyclic(hist: &[u32]) -> u32 {
    let base = (hist.last().copied().unwrap_or(0) * 7 + 3) % 48;
    if hist.len() % 5 == 0 {
        (base + 1) % 48
    } else {
        base
    }
}

impl Fake {
    /// One operation on `st`: when it is its turn to fail, it leaves junk behind.
    fn trip(&mut self, st: &mut FakeState) -> Result<(), FakeError> {
        self.ops += 1;
        if self.fail_ops.contains(&self.ops) {
            st.hist.push(77);
            return Err(FakeError);
        }
        Ok(())
    }
    fn next(&self, hist: &[u32]) -> u32 {
        if self.cyclic {
            next_cyclic(hist)
        } else {
            next_of(hist)
        }
    }
}

fn next_of(hist: &[u32]) -> u32 {
    let h = hist
        .iter()
        .fold(7u64, |h, &t| h.wrapping_mul(31).wrapping_add(t as u64 + 1));
    (h % (V as u64 - 1)) as u32 // never POISON
}

impl Forward for Fake {
    type State = FakeState;
    type Checkpoint = (usize, Vec<u32>);
    type Error = FakeError;
    fn n_vocab(&self) -> usize {
        V
    }
    fn max_batch(&self) -> usize {
        self.max_batch
    }
    fn new_state(&mut self) -> Result<FakeState, FakeError> {
        self.states += 1;
        Ok(FakeState {
            id: self.states,
            hist: Vec::new(),
            saved: None,
        })
    }
    fn forward(
        &mut self,
        st: &mut FakeState,
        tokens: &[u32],
        logits: Option<&mut [f32]>,
    ) -> Result<(), FakeError> {
        assert!(!tokens.is_empty() && tokens.len() <= self.max_batch);
        if tokens.contains(&POISON) {
            return Err(FakeError);
        }
        if self.short > 0 {
            self.short -= 1;
            return Err(FakeError);
        }
        self.trip(st)?;
        self.calls.push((st.id, tokens.len()));
        st.hist.extend_from_slice(tokens);
        if let Some(out) = logits {
            out.fill(0.0);
            out[self.next(&st.hist) as usize] = 10.0;
        }
        Ok(())
    }
    fn make_room(&mut self, bytes: usize) -> bool {
        self.rooms.push(bytes);
        self.spare
    }
    fn embed_dim(&self) -> usize {
        3
    }
    fn forward_embed(
        &mut self,
        st: &mut FakeState,
        tokens: &[u32],
        out: &mut [f32],
    ) -> Result<(), FakeError> {
        self.forward(st, tokens, None)?;
        // length, sum and last token of the whole sequence: wrong chunking or state shows up
        out[0] = st.hist.len() as f32;
        out[1] = st.hist.iter().sum::<u32>() as f32;
        out[2] = *st.hist.last().unwrap() as f32;
        Ok(())
    }
    fn forward_batch(
        &mut self,
        items: &mut [(&mut FakeState, &[u32])],
        logits: &mut [f32],
    ) -> Result<(), FakeError> {
        let n: usize = items.iter().map(|i| i.1.len()).sum();
        assert!(items.len() > 1 && n <= self.max_batch);
        self.batches
            .push(items.iter().map(|(s, t)| (s.id, t.len())).collect());
        for ((st, t), out) in items.iter_mut().zip(logits.chunks_mut(V)) {
            self.forward(st, t, Some(out))?;
        }
        Ok(())
    }
    fn checkpoint(&mut self, st: &FakeState) -> Result<(usize, Vec<u32>), FakeError> {
        Ok((st.id, st.hist.clone()))
    }
    fn media_supported(&self) -> bool {
        self.media
    }
    fn attach_media(&mut self, st: &mut FakeState, media: &[Media]) -> Result<(), FakeError> {
        self.attached.push((st.id, media.len()));
        Ok(())
    }
    fn spec_supported(&self) -> bool {
        true
    }
    fn mtp_supported(&self) -> bool {
        self.mtp
    }
    fn mtp_draft(
        &mut self,
        st: &mut FakeState,
        last: u32,
        k: usize,
        _min_p: f32,
        out: &mut Vec<u32>,
    ) -> Result<(), FakeError> {
        out.clear();
        self.trip(st)?;
        self.mtp_draft_lens.push(k);
        let mut hist = st.hist.clone();
        hist.push(last);
        for _ in 0..k {
            let mut t = next_cyclic(&hist);
            if hist.len() % 3 == 0 {
                t = (t + 1) % 48;
            }
            out.push(t);
            hist.push(t);
        }
        Ok(())
    }
    fn block_draft_supported(&self) -> bool {
        self.block
    }
    fn block_draft(
        &mut self,
        st: &mut FakeState,
        last: u32,
        k: usize,
        out: &mut Vec<u32>,
    ) -> Result<(), FakeError> {
        self.block_drafts += 1;
        out.clear();
        self.trip(st)?;
        self.mtp_draft_lens.push(k);
        let mut hist = st.hist.clone();
        hist.push(last);
        for _ in 0..k {
            let mut t = next_cyclic(&hist);
            if hist.len() % 4 == 0 {
                t = (t + 5) % 48;
            }
            out.push(t);
            hist.push(t);
        }
        Ok(())
    }
    fn spec_advance(&mut self, st: &mut FakeState, tokens: &[u32]) -> Result<(), FakeError> {
        self.trip(st)?;
        self.advanced += tokens.len();
        Ok(())
    }
    fn spec_begin(&mut self, st: &mut FakeState) -> Result<(), FakeError> {
        st.saved = Some(st.hist.clone());
        Ok(())
    }
    fn spec_rollback(&mut self, st: &mut FakeState) -> Result<(), FakeError> {
        self.trip(st)?;
        st.hist = st.saved.take().expect("begin before rollback");
        self.spec_rollbacks += 1;
        Ok(())
    }
    fn spec_commit(&mut self, st: &mut FakeState) {
        st.saved = None;
    }
    fn verify(
        &mut self,
        st: &mut FakeState,
        tokens: &[u32],
        logits: &mut [f32],
    ) -> Result<(), FakeError> {
        assert!(tokens.len() <= self.max_batch);
        self.trip(st)?;
        self.verifies += 1;
        for (t, out) in tokens.iter().zip(logits.chunks_mut(V)) {
            st.hist.push(*t);
            out.fill(0.0);
            out[self.next(&st.hist) as usize] = 10.0;
        }
        Ok(())
    }
    fn verify_argmax(
        &mut self,
        st: &mut FakeState,
        tokens: &[u32],
        ids: &mut [u32],
    ) -> Result<bool, FakeError> {
        let mut lg = vec![0.0f32; tokens.len() * V];
        self.verify(st, tokens, &mut lg)?;
        for (o, row) in ids.iter_mut().zip(lg.chunks(V)) {
            *o = row
                .iter()
                .enumerate()
                .fold(0, |b, (i, &x)| if x > row[b] { i } else { b }) as u32;
        }
        Ok(true)
    }
    fn prefix_cache_supported(&self) -> bool {
        true
    }
    fn export_kv(&mut self, st: &FakeState, from: usize, to: usize) -> Result<Vec<u8>, FakeError> {
        Ok(st.hist[from..to]
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect())
    }
    fn import_kv(&mut self, st: &mut FakeState, from: usize, d: &[u8]) -> Result<(), FakeError> {
        assert_eq!(st.hist.len(), from, "rows appended at the cache length");
        st.hist.extend(
            d.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        );
        self.imports += 1;
        Ok(())
    }
    fn restore_recurrent(
        &mut self,
        st: &mut FakeState,
        cp: &(usize, Vec<u32>),
    ) -> Result<(), FakeError> {
        assert_eq!(
            st.hist, cp.1,
            "imported rows must equal the checkpoint's history"
        );
        Ok(())
    }
    fn encode_checkpoint(&self, cp: &(usize, Vec<u32>)) -> Option<Vec<u8>> {
        Some(
            cp.1.iter()
                .flat_map(|t| t.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
    }
    fn decode_checkpoint(&self, b: &[u8]) -> Option<(usize, Vec<u32>)> {
        Some((
            0,
            b.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        ))
    }
    fn checkpoint_bytes(&self, cp: &(usize, Vec<u32>)) -> usize {
        4 * cp.1.len()
    }
    fn rewind(&mut self, st: &mut FakeState, cp: &(usize, Vec<u32>)) -> Result<(), FakeError> {
        assert_eq!(st.id, cp.0, "checkpoint of another sequence");
        assert!(
            st.hist.starts_with(&cp.1),
            "checkpoint not on this sequence"
        );
        st.hist.clone_from(&cp.1);
        self.rewinds += 1;
        Ok(())
    }
}

/// What a sequential greedy generation gives.
fn reference(prompt: &[u32], n: usize, stop: &[u32]) -> Vec<u32> {
    let mut hist = prompt.to_vec();
    let mut out = Vec::new();
    while out.len() < n {
        let t = next_of(&hist);
        out.push(t);
        if stop.contains(&t) {
            break;
        }
        hist.push(t);
    }
    out
}

fn sched(n_slots: usize, n_ctx: usize, chunk: usize) -> Scheduler<Fake> {
    let fake = Fake {
        max_batch: 8,
        ..Fake::default()
    };
    Scheduler::new(
        fake,
        SchedulerConfig {
            n_slots,
            n_ctx,
            prefill_chunk: chunk,
            idle_chunk: 0,
            prompt_checkpoints: true,
            max_queue: 0,
        },
    )
    .unwrap()
}

fn req(prompt: Vec<u32>, max_tokens: usize) -> Request {
    Request::new(prompt, max_tokens, SamplerParams::greedy())
}

fn drain(s: &mut Scheduler<Fake>) {
    for _ in 0..10_000 {
        if s.idle() {
            return;
        }
        s.step();
    }
    panic!("scheduler did not finish");
}

#[test]
fn lookup_drafts_grow_while_accepted_and_shrink_on_a_miss() {
    assert_eq!(next_lookup_k(8, 8, 8, 48), 12);
    // At the end of the text the draft was shorter than the limit: nothing learnt.
    assert_eq!(next_lookup_k(8, 4, 4, 48), 8);
    assert_eq!(next_lookup_k(40, 40, 40, 48), 48);
    assert_eq!(next_lookup_k(48, 20, 48, 48), 34);
    assert_eq!(next_lookup_k(8, 0, 8, 48), LOOKUP_SHORT_DRAFT);
    assert_eq!(next_lookup_k(5, 0, 5, 48), LOOKUP_SHORT_DRAFT);
}

#[test]
fn matches_sequential_generation() {
    let mut s = sched(3, 256, 5);
    let c = s.client();
    let prompts: Vec<Vec<u32>> = (0..5)
        .map(|k| (0..3 + 7 * k).map(|i| ((i * 13 + k) % 40) as u32).collect())
        .collect();
    let hs: Vec<_> = prompts
        .iter()
        .map(|p| c.submit(req(p.clone(), 12)).unwrap())
        .collect();
    drain(&mut s);
    for (p, h) in prompts.iter().zip(&hs) {
        let (out, f) = collect(h).unwrap();
        assert_eq!(out, reference(p, 12, &[]));
        assert_eq!(f.reason, FinishReason::Length);
        assert_eq!(
            (f.prompt_tokens, f.generated, f.cached_tokens),
            (p.len(), 12, 0)
        );
    }
    // 5 requests on 3 slots: states are reused, never more than one per request.
    assert_eq!(s.model().states, 5);
    assert!(s.model().calls.iter().all(|&(_, n)| n <= 5));
    assert_eq!(s.stats().requests_done, 5);
    assert_eq!(s.stats().generated_tokens, 60);
}

#[test]
fn long_prefill_does_not_stall_decode() {
    let mut s = sched(2, 512, 8);
    let c = s.client();
    let short = c.submit(req(vec![1, 2, 3], 40)).unwrap();
    s.step(); // short prompt read, first token out
    let long_prompt: Vec<u32> = (0..200).map(|i| (i % 40) as u32).collect();
    let long = c.submit(req(long_prompt.clone(), 4)).unwrap();
    // While the long prompt is read (25 chunks), the short request gets one token per step.
    for _ in 0..20 {
        s.step();
    }
    let got = short
        .events
        .try_iter()
        .filter(|e| matches!(e, Event::Token(_)))
        .count();
    assert_eq!(got, 21);
    drain(&mut s);
    assert_eq!(collect(&long).unwrap().0, reference(&long_prompt, 4, &[]));
    assert!(s.model().calls.iter().all(|&(_, n)| n <= 8));
}

#[test]
fn stop_token_and_context_limit() {
    let p = vec![5, 6, 7];
    let full = reference(&p, 30, &[]);
    let stop = full[4];
    let first = full.iter().position(|&t| t == stop).unwrap();
    let mut s = sched(1, 10, 4);
    let c = s.client();
    let mut r = req(p.clone(), 30);
    r.stop_tokens = vec![stop];
    let a = c.submit(r).unwrap();
    let b = c.submit(req(p.clone(), 30)).unwrap();
    let too_long = c.submit(req((0..11).collect(), 1)).unwrap();
    drain(&mut s);
    let (out, f) = collect(&a).unwrap();
    assert_eq!(out, full[..=first]);
    assert_eq!(f.reason, FinishReason::Stop);
    // 10 positions: 3 prompt + 7 evaluated tokens, the 8th is generated but not evaluated.
    let (out, f) = collect(&b).unwrap();
    assert_eq!(f.reason, FinishReason::Context);
    assert_eq!(out, full[..8]);
    assert!(collect(&too_long).unwrap_err().contains("does not fit"));
}

#[test]
fn reuses_the_slot_whose_tokens_prefix_the_prompt() {
    let mut s = sched(2, 256, 16);
    let c = s.client();
    let p1: Vec<u32> = (0..10).collect();
    let p2: Vec<u32> = (20..30).collect();
    let h1 = c.submit(req(p1.clone(), 5)).unwrap();
    let h2 = c.submit(req(p2.clone(), 5)).unwrap();
    drain(&mut s);
    let (o1, _) = collect(&h1).unwrap();
    collect(&h2).unwrap();
    // The chat goes on: previous prompt + answer + new text. The last generated token was not
    // evaluated, so 10 + 4 tokens are cached.
    let mut p3 = p1.clone();
    p3.extend_from_slice(&o1);
    p3.extend_from_slice(&[33, 34]);
    let h3 = c.submit(req(p3.clone(), 6)).unwrap();
    drain(&mut s);
    assert!(matches!(
        h3.events.recv().unwrap(),
        Event::Started {
            slot: 0,
            cached: 14
        }
    ));
    let (o3, f) = collect(&h3).unwrap();
    assert_eq!(o3, reference(&p3, 6, &[]));
    assert_eq!(f.cached_tokens, 14);
    assert_eq!(s.model().states, 2);
    // An unrelated prompt replaces a state.
    let h4 = c.submit(req(vec![40, 41], 2)).unwrap();
    drain(&mut s);
    assert_eq!(collect(&h4).unwrap().0, reference(&[40, 41], 2, &[]));
    assert_eq!(s.model().states, 3);
}

#[test]
fn an_unrelated_request_takes_the_slot_with_the_least_to_lose() {
    let mut s = sched(2, 256, 16);
    let c = s.client();
    // Slot 0 ends up with a long conversation, slot 1 with a short one.
    let long: Vec<u32> = (0..40).collect();
    let h1 = c.submit(req(long, 3)).unwrap();
    drain(&mut s);
    collect(&h1).unwrap();
    let h2 = c.submit(req(vec![41, 42], 2)).unwrap();
    drain(&mut s);
    collect(&h2).unwrap();
    // A request that shares nothing (a title generation) replaces the short one, not the long.
    let h3 = c.submit(req(vec![45, 46, 47], 2)).unwrap();
    drain(&mut s);
    assert!(matches!(
        h3.events.recv().unwrap(),
        Event::Started { slot: 1, cached: 0 }
    ));
    collect(&h3).unwrap();
    // The long conversation is still there to be continued.
    let again: Vec<u32> = (0..40).chain([44]).collect();
    let h4 = c.submit(req(again, 2)).unwrap();
    drain(&mut s);
    assert!(matches!(
        h4.events.recv().unwrap(),
        Event::Started { slot: 0, cached } if cached >= 40
    ));
}

#[test]
fn cancel_queued_running_and_dropped() {
    let mut s = sched(1, 256, 4);
    let c = s.client();
    let running = c.submit(req(vec![1, 2], 1000)).unwrap();
    let queued = c.submit(req(vec![3, 4], 5)).unwrap();
    let dropped = c.submit(req(vec![5, 6], 5)).unwrap();
    s.step();
    s.step();
    queued.cancel();
    drop(dropped);
    s.step();
    running.cancel();
    drain(&mut s);
    let (out, f) = collect(&running).unwrap();
    assert_eq!(f.reason, FinishReason::Cancelled);
    assert_eq!(out, reference(&[1, 2], out.len(), &[]));
    let (out, f) = collect(&queued).unwrap();
    assert_eq!((out.len(), f.reason), (0, FinishReason::Cancelled));
    assert_eq!(s.stats().requests_cancelled, 3);
}

#[test]
fn failed_forward_reports_and_frees_the_slot() {
    let mut s = sched(1, 256, 4);
    let c = s.client();
    let bad = c.submit(req(vec![1, POISON, 3], 3)).unwrap();
    let good = c.submit(req(vec![1, 2, 3], 3)).unwrap();
    drain(&mut s);
    assert!(collect(&bad).unwrap_err().contains("prefill"));
    assert_eq!(collect(&good).unwrap().0, reference(&[1, 2, 3], 3, &[]));
    assert_eq!(s.stats().requests_failed, 1);
}

#[test]
fn run_loop_serves_threads_and_shuts_down() {
    let s = sched(2, 256, 4);
    let c = s.client();
    let stats = std::thread::scope(|sc| {
        let h = sc.spawn(move || s.run());
        let ws: Vec<_> = (0..4u32)
            .map(|k| {
                let c = c.clone();
                sc.spawn(move || {
                    let p = vec![k, k + 1, k + 2];
                    let h = c.submit(req(p.clone(), 7)).unwrap();
                    assert_eq!(collect(&h).unwrap().0, reference(&p, 7, &[]));
                })
            })
            .collect();
        for w in ws {
            w.join().unwrap();
        }
        c.shutdown();
        h.join().unwrap()
    });
    assert_eq!(stats.requests_done, 4);
    assert_eq!(stats.generated_tokens, 28);
}

#[test]
fn a_new_scheduler_takes_over_the_clients_of_the_old_one() {
    // The server keeps one client for its whole life; each (re)load brings a new scheduler.
    let outer = Client::detached(0);
    assert_eq!(
        outer.submit(req(vec![1, 2, 3], 4)).err(),
        Some(SubmitError::Stopped),
        "nothing is listening yet"
    );
    for round in 0..2u32 {
        let mut s = sched(1, 256, 4);
        s.attach(&outer);
        let c = outer.clone();
        let p = vec![round, round + 1, round + 2];
        let done = std::thread::scope(|sc| {
            let h = sc.spawn(move || s.run());
            let r = c.submit(req(p.clone(), 5)).unwrap();
            assert_eq!(collect(&r).unwrap().0, reference(&p, 5, &[]));
            c.shutdown();
            h.join().unwrap()
        });
        assert_eq!(done.requests_done, 1, "round {round}");
        // the scheduler is gone: the shared client says so instead of hanging
        assert_eq!(
            outer.submit(req(vec![1], 1)).err(),
            Some(SubmitError::Stopped)
        );
    }
}

#[test]
fn a_grammar_keeps_the_generated_text_inside_it() {
    use crate::grammar::{Constraint, Grammar, TokenTable};
    // token 0 ends the generation, the others are letters and digits
    let bytes: Vec<Vec<u8>> = (0..V)
        .map(|i| {
            if i == 0 || i == POISON as usize {
                Vec::new()
            } else {
                vec![b"abcdefghijklmnopqrstuvwxyz0123456789"[i % 36]]
            }
        })
        .collect();
    let table = std::sync::Arc::new(TokenTable::new(&bytes, vec![0]));
    let c = Constraint::new(
        Grammar::parse("root ::= [a-c]{3} [0-9]+").unwrap(),
        table.clone(),
    );
    let mut s = sched(2, 256, 4);
    let cl = s.client();
    let mut r = req(vec![5, 6, 7], 40);
    r.stop_tokens = vec![0];
    let free = cl.submit(r.clone()).unwrap();
    r.constraint = Some(c);
    let con = cl.submit(r).unwrap();
    drain(&mut s);
    let text = |t: &[u32]| -> Vec<u8> { t.iter().flat_map(|&i| table.bytes(i).to_vec()).collect() };
    let (toks, fin) = collect(&con).unwrap();
    let out = text(&toks);
    assert!(
        Grammar::parse("root ::= [a-c]{3} [0-9]+")
            .unwrap()
            .viable(&out),
        "{out:?}"
    );
    assert!(out.len() >= 4 && out[..3].iter().all(|b| (b'a'..=b'c').contains(b)));
    assert!(out[3..].iter().all(u8::is_ascii_digit));
    // it can only stop once the grammar is complete, or run into max_tokens
    assert!(
        matches!(fin.reason, FinishReason::Stop | FinishReason::Length),
        "{fin:?}"
    );
    // a request without a grammar next to it is untouched
    assert_eq!(collect(&free).unwrap().0, reference(&[5, 6, 7], 40, &[0]));
}

#[test]
fn embeddings_run_on_idle_slots_beside_generation() {
    let s = sched(2, 256, 4);
    let c = s.client();
    // one slot is busy generating; the other takes the embeddings, 20 tokens in 3 chunks of 8
    let gen_prompt = vec![1, 2, 3];
    let g = c.submit(req(gen_prompt.clone(), 30)).unwrap();
    let toks: Vec<u32> = (0..20).map(|i| (i * 3 % 40) as u32).collect();
    let (want_len, want_sum, want_last) = (
        20.0,
        toks.iter().sum::<u32>() as f32,
        *toks.last().unwrap() as f32,
    );
    let got = std::thread::scope(|sc| {
        let h = sc.spawn(move || s.run());
        let e1 = c.embed(toks.clone());
        let e2 = c.embed(toks.clone()); // the same again: the slot was reset, same answer
        let bad = [
            c.embed(vec![]),
            c.embed(vec![V as u32]),
            c.embed(vec![1; 300]),
        ];
        assert_eq!(collect(&g).unwrap().0, reference(&gen_prompt, 30, &[]));
        c.shutdown();
        h.join().unwrap();
        (e1, e2, bad)
    });
    assert_eq!(got.0.unwrap(), vec![want_len, want_sum, want_last]);
    assert_eq!(got.1.unwrap(), vec![want_len, want_sum, want_last]);
    for e in got.2 {
        assert!(e.is_err());
    }
}

#[test]
fn goes_back_to_the_prompt_checkpoint() {
    let mut s = sched(1, 256, 4);
    let c = s.client();
    let p: Vec<u32> = (0..11).collect();
    let h = c.submit(req(p.clone(), 6)).unwrap();
    drain(&mut s);
    let (o1, _) = collect(&h).unwrap();
    let calls = s.model().calls.len();
    // The same prompt again: no forward pass before the first token, same output.
    let h = c.submit(req(p.clone(), 6)).unwrap();
    drain(&mut s);
    assert!(matches!(
        h.events.recv().unwrap(),
        Event::Started { cached: 11, .. }
    ));
    let (o2, f) = collect(&h).unwrap();
    assert_eq!((o2.clone(), f.cached_tokens), (o1.clone(), 11));
    assert_eq!(s.model().calls.len() - calls, 5); // only the 5 decode steps
    // A branch: the prompt, then other text than the answer.
    let mut b = p.clone();
    b.extend_from_slice(&[40, 41, 42]);
    let h = c.submit(req(b.clone(), 4)).unwrap();
    drain(&mut s);
    let (o3, f) = collect(&h).unwrap();
    assert_eq!(o3, reference(&b, 4, &[]));
    assert_eq!(f.cached_tokens, 11);
    // A prompt that diverges inside the checkpointed prefix starts over.
    let mut d = p.clone();
    d[5] = 44;
    let h = c.submit(req(d.clone(), 3)).unwrap();
    drain(&mut s);
    let (o4, f) = collect(&h).unwrap();
    assert_eq!((o4, f.cached_tokens), (reference(&d, 3, &[]), 0));
    assert_eq!(s.model().states, 2);
    assert_eq!(s.model().rewinds, 2);
    assert_eq!((s.stats().rewinds, s.stats().checkpoints), (2, 3));
}

#[test]
fn checkpoints_off_reads_the_prompt_again() {
    let fake = Fake {
        max_batch: 8,
        ..Fake::default()
    };
    let mut s = Scheduler::new(
        fake,
        SchedulerConfig {
            n_slots: 1,
            n_ctx: 64,
            prefill_chunk: 8,
            idle_chunk: 0,
            prompt_checkpoints: false,
            max_queue: 0,
        },
    )
    .unwrap();
    let c = s.client();
    for _ in 0..2 {
        let h = c.submit(req(vec![1, 2, 3], 2)).unwrap();
        drain(&mut s);
        assert_eq!(collect(&h).unwrap().1.cached_tokens, 0);
    }
    assert_eq!(s.stats().checkpoints, 0);
}

/// Admission and the prefill chunk go to the highest priority first, FIFO among equals.
#[test]
fn priority_orders_admission() {
    let mut s = sched(1, 256, 8);
    let c = s.client();
    let busy = c.submit(req(vec![1, 2], 3)).unwrap();
    s.step(); // admitted into the only slot
    // Prompt length = tag: the prefill passes (one per request) give the admission order.
    let with = |p: i32, len: usize| Request {
        priority: p,
        ..req((0..len as u32).map(|i| 5 * len as u32 + i).collect(), 1)
    };
    let hs: Vec<_> = [(0, 3), (5, 4), (0, 5), (5, 6), (-1, 7)]
        .iter()
        .map(|&(p, len)| c.submit(with(p, len)).unwrap())
        .collect();
    drain(&mut s);
    collect(&busy).unwrap();
    for h in &hs {
        collect(h).unwrap();
    }
    let order: Vec<usize> = s
        .model()
        .calls
        .iter()
        .map(|c| c.1)
        .filter(|&n| n >= 3)
        .collect();
    assert_eq!(order, [4, 6, 3, 5, 7]);
}

/// The prefill chunk of a step goes to the prefilling slot of highest priority.
#[test]
fn priority_orders_prefill() {
    let mut s = sched(2, 256, 4);
    let c = s.client();
    let low = c.submit(req((0..12).collect(), 1)).unwrap();
    let high = c
        .submit(Request {
            priority: 1,
            ..req((20..32).collect(), 1)
        })
        .unwrap();
    drain(&mut s);
    collect(&low).unwrap();
    collect(&high).unwrap();
    // States 0 (low, admitted first) and 1 (high): the three chunks of 1 come first.
    let ids: Vec<usize> = s.model().calls.iter().map(|c| c.0).collect();
    assert_eq!(&ids[..3], [1, 1, 1], "{ids:?}");
}

/// Past `max_queue` waiting requests `submit` refuses; the places come back as requests are
/// admitted or cancelled.
#[test]
fn queue_limit_refuses() {
    let fake = Fake {
        max_batch: 8,
        ..Fake::default()
    };
    let cfg = SchedulerConfig {
        n_slots: 1,
        n_ctx: 256,
        prefill_chunk: 8,
        idle_chunk: 0,
        prompt_checkpoints: false,
        max_queue: 2,
    };
    let mut s = Scheduler::new(fake, cfg).unwrap();
    let c = s.client();
    let a = c.submit(req(vec![1, 2], 50)).unwrap();
    let b = c.submit(req(vec![3, 4], 5)).unwrap();
    assert_eq!(
        c.submit(req(vec![5], 5)).err(),
        Some(SubmitError::QueueFull(2))
    );
    s.step(); // a admitted: one place back
    let d = c.submit(req(vec![6, 7], 5)).unwrap();
    assert!(c.submit(req(vec![8], 5)).is_err());
    d.cancel();
    s.step(); // d dropped from the queue
    let e = c.submit(req(vec![9, 10], 5)).unwrap();
    drain(&mut s);
    for h in [&a, &b, &e] {
        collect(h).unwrap();
    }
    assert_eq!(s.stats().requests_rejected, 2);
    assert_eq!(s.stats().requests_cancelled, 1);
}

/// The decode tokens of every generating slot go through one pass, with the prefill chunk of a
/// new prompt in the room `max_batch` leaves; the output is that of sequential generation.
#[test]
fn decode_tokens_share_a_pass() {
    let mut s = sched(4, 256, 16); // max_batch 8
    let c = s.client();
    let short: Vec<_> = (0..3u32)
        .map(|k| {
            let p = vec![k + 1, k + 2];
            (p.clone(), c.submit(req(p, 6)).unwrap())
        })
        .collect();
    // Admitted together: the three prompts in one pass, then decode passes of three tokens.
    s.step();
    s.step();
    let long: Vec<u32> = (0..20).map(|i| (i * 7 % 40) as u32).collect();
    let lh = c.submit(req(long.clone(), 3)).unwrap();
    drain(&mut s);
    for (p, h) in &short {
        assert_eq!(collect(h).unwrap().0, reference(p, 6, &[]));
    }
    assert_eq!(collect(&lh).unwrap().0, reference(&long, 3, &[]));
    let b = &s.model().batches;
    assert_eq!(b[0], [(1, 2), (2, 2), (3, 2)], "{b:?}");
    assert_eq!(b[1], [(1, 1), (2, 1), (3, 1)], "{b:?}");
    // The long prompt in chunks of 8 − 3 = 5 tokens beside the three decode tokens.
    assert_eq!(b[2], [(1, 1), (2, 1), (3, 1), (4, 5)], "{b:?}");
    assert!(b.iter().all(|p| p.iter().map(|x| x.1).sum::<usize>() <= 8));
}

/// A prompt that shares whole blocks with an earlier one (another chat, same system prompt)
/// starts from the cache: only the rest is evaluated, and the output is the same.
#[test]
fn prefix_cache_serves_shared_blocks() {
    let mut s = sched(1, 256, 16);
    s.enable_prefix_cache(8, 1 << 20).unwrap();
    let c = s.client();
    let a: Vec<u32> = (0..40).collect();
    let ha = c.submit(req(a.clone(), 3)).unwrap();
    drain(&mut s);
    assert_eq!(collect(&ha).unwrap().0, reference(&a, 3, &[]));
    // Chunks stopped on block boundaries; 5 blocks of 8 were captured.
    assert_eq!(
        s.prefix_cache().unwrap().1,
        5 * (8 * 4 + 4 * 8 * (1..=5).sum::<usize>() / 5)
    );
    let mut b: Vec<u32> = (0..24).collect();
    b.extend([40, 41, 42, 43, 44, 45]);
    let calls = s.model().calls.len();
    let hb = c.submit(req(b.clone(), 4)).unwrap();
    drain(&mut s);
    let ev = hb.events.recv().unwrap();
    assert!(
        matches!(ev, Event::Started { cached: 24, .. }),
        "{ev:?} {:?}",
        s.prefix_cache()
    );
    let (ob, f) = collect(&hb).unwrap();
    assert_eq!(ob, reference(&b, 4, &[]));
    assert_eq!(f.cached_tokens, 24);
    assert_eq!(s.stats().prefix_restores, 1);
    assert_eq!(s.model().imports, 3);
    // 6 prompt tokens in one pass, then 3 decode passes.
    assert_eq!(s.model().calls.len() - calls, 4);
    let (st, _, _) = s.prefix_cache().unwrap();
    assert!(st.hits >= 1);
    // The clients see the counters.
    let m = s.client().cache_metrics();
    assert_eq!((m.prefix_restores, m.prefix_restored_tokens), (1, 24));
    assert_eq!(m.prompt_tokens, 70);
    assert_eq!(m.prefix.unwrap().0.hits, st.hits);
}

/// A full-prompt match leaves the last token to evaluate (its logits are needed), and a small
/// budget evicts without breaking anything.
#[test]
fn prefix_cache_leaves_the_last_token_and_respects_the_budget() {
    let mut s = sched(1, 256, 16);
    s.enable_prefix_cache(8, 600).unwrap();
    let c = s.client();
    let a: Vec<u32> = (0..32).collect();
    let ha = c.submit(req(a.clone(), 2)).unwrap();
    drain(&mut s);
    collect(&ha).unwrap();
    let (_, used, budget) = s.prefix_cache().unwrap();
    assert!(used <= budget);
    // Another slot-less restart of the same prompt: the slot already extends it, so the cache
    // is not used; the result is still right.
    let other: Vec<u32> = (0..32).chain([7]).collect();
    let h = c.submit(req(other.clone(), 3)).unwrap();
    drain(&mut s);
    assert_eq!(collect(&h).unwrap().0, reference(&other, 3, &[]));
}

/// The disk tier outlives the process: a new scheduler (a restart) with empty RAM reads the
/// blocks back and starts from them; a different tag finds nothing.
#[test]
fn prefix_cache_survives_a_restart_through_the_disk_tier() {
    let dir = rustico_kv::disk::scratch_dir("sched");
    let a: Vec<u32> = (0..40).collect();
    {
        let mut s = sched(1, 256, 16);
        s.enable_prefix_cache(8, 1 << 20).unwrap();
        s.enable_disk_cache(&dir, 7, 0, false).unwrap();
        let h = s.client().submit(req(a.clone(), 2)).unwrap();
        drain(&mut s);
        collect(&h).unwrap();
        s.flush_disk_cache();
        assert_eq!(s.disk_cache().unwrap().written_blocks, 5);
    }
    // "Restart": new scheduler, new model state, same directory and tag.
    let mut s = sched(1, 256, 16);
    s.enable_prefix_cache(8, 1 << 20).unwrap();
    s.enable_disk_cache(&dir, 7, 0, false).unwrap();
    let mut b = a[..24].to_vec();
    b.extend([40, 41, 42, 43]);
    let h = s.client().submit(req(b.clone(), 3)).unwrap();
    drain(&mut s);
    let (out, f) = collect(&h).unwrap();
    assert_eq!(out, reference(&b, 3, &[]));
    assert_eq!(f.cached_tokens, 24);
    assert_eq!(s.model().imports, 3);
    assert_eq!(s.disk_cache().unwrap().read_hits, 3);
    // Another tag (another model or KV type): nothing to find.
    let mut s = sched(1, 256, 16);
    s.enable_prefix_cache(8, 1 << 20).unwrap();
    s.enable_disk_cache(&dir, 8, 0, false).unwrap();
    let h = s.client().submit(req(b.clone(), 3)).unwrap();
    drain(&mut s);
    assert_eq!(collect(&h).unwrap().1.cached_tokens, 0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Slot save / erase / restore: the restored sequence goes on as if it had never left, and the
/// requests that cannot work are refused.
#[test]
fn slot_save_and_restore() {
    let dir = rustico_kv::disk::scratch_dir("slots");
    let mut s = sched(2, 256, 16);
    s.enable_slot_files(5, false).unwrap();
    let c = s.client();
    // The loop runs on another thread: slot operations wait for its answer.
    let p1: Vec<u32> = (0..13).collect();
    let h = c.submit(req(p1.clone(), 4)).unwrap();
    drain(&mut s);
    let (o1, _) = collect(&h).unwrap();
    let file = dir.join("chat.bin");
    let run = |s: &mut Scheduler<Fake>, slot: usize, op: SlotOp| {
        let c = s.client();
        let t = std::thread::spawn(move || c.slot_op(slot, op));
        while !t.is_finished() {
            s.step();
            std::thread::sleep(Duration::from_millis(1));
        }
        t.join().unwrap()
    };
    let info = run(&mut s, 0, SlotOp::Save(file.clone())).unwrap();
    assert_eq!(info.tokens, 13 + 3); // the last generated token was not evaluated
    assert!(info.bytes > 0);
    assert!(
        run(&mut s, 1, SlotOp::Save(file.clone()))
            .unwrap_err()
            .contains("empty")
    );
    assert!(
        run(&mut s, 9, SlotOp::Erase)
            .unwrap_err()
            .contains("does not exist")
    );
    assert_eq!(run(&mut s, 0, SlotOp::Erase).unwrap().tokens, 16);
    // Restore into the other slot and go on from there.
    assert_eq!(
        run(&mut s, 1, SlotOp::Restore(file.clone()))
            .unwrap()
            .tokens,
        16
    );
    let mut p2 = p1.clone();
    p2.extend_from_slice(&o1);
    p2.extend([30, 31]);
    let h2 = c.submit(req(p2.clone(), 5)).unwrap();
    drain(&mut s);
    assert!(matches!(
        h2.events.recv().unwrap(),
        Event::Started {
            slot: 1,
            cached: 16
        }
    ));
    assert_eq!(collect(&h2).unwrap().0, reference(&p2, 5, &[]));
    // Foreign or missing files, and a slot that is busy.
    assert!(run(&mut s, 0, SlotOp::Restore(dir.join("nope"))).is_err());
    s.enable_slot_files(6, false).unwrap();
    assert!(
        run(&mut s, 0, SlotOp::Restore(file))
            .unwrap_err()
            .contains("another model")
    );
    let busy = c.submit(req(vec![1, 2], 1000)).unwrap();
    s.step();
    assert!(run(&mut s, 0, SlotOp::Erase).unwrap_err().contains("busy"));
    busy.cancel();
    let _ = std::fs::remove_dir_all(&dir);
}

/// Finished requests feed the dynamic n-gram cache, which is saved every few of them.
#[test]
fn finished_requests_feed_the_ngram_cache() {
    use rustico_spec::ngram::{NgramCache, NgramSet};
    let dir = rustico_kv::disk::scratch_dir("ngram");
    let file = dir.join("dyn.rkng");
    let mut s = sched(1, 256, 16);
    s.enable_ngram(NgramSet::new(3, 10_000, None), Some((file.clone(), 3)), 2);
    let c = s.client();
    let p: Vec<u32> = (0..12).collect();
    let h = c.submit(req(p.clone(), 5)).unwrap();
    drain(&mut s);
    collect(&h).unwrap();
    // One request done, `every` is 2: nothing on disk yet.
    assert!(!file.exists());
    assert!(s.ngram_stats().unwrap().0 > 0);
    let h = c.submit(req((20..30).collect(), 3)).unwrap();
    drain(&mut s);
    collect(&h).unwrap();
    let saved = NgramCache::load(&file, 3).expect("saved after two requests");
    // The first request's text is in it: after 0 1 2 comes 3.
    assert_eq!(saved.draft(&[0, 1, 2], 1, 1), vec![3]);
    // A cancelled request is not learned from.
    let before = s.ngram_stats().unwrap().0;
    let h = c.submit(req(vec![40, 41, 42, 43], 1000)).unwrap();
    s.step();
    h.cancel();
    drain(&mut s);
    assert_eq!(s.ngram_stats().unwrap().0, before);
    let _ = std::fs::remove_dir_all(&dir);
}

/// What a sequential greedy generation of the cyclic fake gives.
fn reference_cyclic(prompt: &[u32], n: usize) -> Vec<u32> {
    let mut hist = prompt.to_vec();
    let mut out = Vec::new();
    for _ in 0..n {
        let t = next_cyclic(&hist);
        out.push(t);
        hist.push(t);
    }
    out
}

fn spec_sched(spec: bool) -> Scheduler<Fake> {
    let fake = Fake {
        max_batch: 12,
        cyclic: true,
        ..Fake::default()
    };
    let mut s = Scheduler::new(
        fake,
        SchedulerConfig {
            n_slots: 2,
            n_ctx: 512,
            prefill_chunk: 16,
            idle_chunk: 0,
            prompt_checkpoints: false,
            max_queue: 0,
        },
    )
    .unwrap();
    if spec {
        s.enable_speculative(SpecConfig {
            force: true,
            ..SpecConfig::default()
        })
        .unwrap();
    }
    s
}

/// Speculation changes how many passes it takes, never what comes out: the greedy output is the
/// sequential one, token for token, whether the drafts are right or wrong.
#[test]
fn speculative_greedy_output_equals_sequential() {
    for (prompt, n) in [
        ((0..12).collect::<Vec<u32>>(), 80usize),
        (vec![5], 60),
        (vec![3, 9, 3, 9, 3, 9, 3, 9], 100),
    ] {
        let want = reference_cyclic(&prompt, n);
        let mut base = spec_sched(false);
        let h = base.client().submit(req(prompt.clone(), n)).unwrap();
        drain(&mut base);
        assert_eq!(collect(&h).unwrap().0, want, "sequential");
        let base_passes = base.model().calls.len();

        let mut s = spec_sched(true);
        let h = s.client().submit(req(prompt.clone(), n)).unwrap();
        drain(&mut s);
        let (out, f) = collect(&h).unwrap();
        assert_eq!(out, want, "speculative, prompt {prompt:?}");
        assert_eq!(f.generated, n);
        let st = s.stats();
        assert!(st.spec_verifies > 0 && st.spec_accepted > 0, "{st:?}");
        assert!(st.spec_rollbacks > 0, "wrong drafts must happen: {st:?}");
        assert_eq!(s.model().verifies as u64, st.spec_verifies);
        assert_eq!(s.model().spec_rollbacks as u64, st.spec_rollbacks);
        // Fewer passes than one per token (the point of it).
        let passes = s.model().calls.len() + s.model().verifies;
        assert!(
            passes < base_passes,
            "{passes} passes vs {base_passes} sequential"
        );
    }
}

/// Stop tokens, `max_tokens`, other slots and sampled requests are not disturbed.
#[test]
fn speculation_respects_stops_limits_and_other_requests() {
    let mut s = spec_sched(true);
    let c = s.client();
    let p: Vec<u32> = (0..12).collect();
    let full = reference_cyclic(&p, 200);
    // A stop token somewhere in the middle of the stream.
    let stop = full[37];
    let first = full.iter().position(|&t| t == stop).unwrap();
    let a = c
        .submit(Request {
            stop_tokens: vec![stop],
            ..req(p.clone(), 200)
        })
        .unwrap();
    // A short request, and a sampled one (no speculation) alongside.
    let b = c.submit(req(p.clone(), 7)).unwrap();
    drain(&mut s);
    let (oa, fa) = collect(&a).unwrap();
    assert_eq!(fa.reason, FinishReason::Stop);
    assert_eq!(oa, full[..=first]);
    let (ob, fb) = collect(&b).unwrap();
    assert_eq!(
        (ob.as_slice(), fb.reason),
        (&full[..7], FinishReason::Length)
    );
    // The slot that stopped inside a draft is consistent: the chat can go on from it.
    let mut p2 = p.clone();
    p2.extend_from_slice(&oa[..oa.len() - 1]);
    p2.extend([11, 12]);
    let h = c.submit(req(p2.clone(), 20)).unwrap();
    drain(&mut s);
    let (o2, f2) = collect(&h).unwrap();
    assert_eq!(o2, reference_cyclic(&p2, 20));
    assert!(f2.cached_tokens > 0, "the stopped sequence was reusable");
    assert_eq!(s.stats().requests_failed, 0);
}

/// The cost model: drafting is chosen only when it is predicted to beat plain decoding.
#[test]
fn spec_costs_decide_whether_to_draft() {
    let costs = |t1, cv, roll, p| SpecCosts {
        decode_ms: t1,
        verify_ms_per_token: cv,
        rollback_ms: roll,
        accept: p,
        ..SpecCosts::default()
    };
    // Nothing known: decode first; once a decode is timed, a short probe.
    assert_eq!(costs(None, None, None, 0.5).best_draft(8, 0.0), None);
    assert_eq!(
        costs(Some(26.0), None, None, 0.5).best_draft(8, 0.0),
        Some(2)
    );
    // The reference machine: a verified token costs more than a decoded one, never worth it
    // (checked over 128 skipped steps: a probe of length 1 comes round every PROBE_EVERY).
    let mut c = costs(Some(26.0), Some(37.0), Some(55.0), 0.9);
    let picks: Vec<_> = (0..128).map(|_| c.best_draft(8, 0.0)).collect();
    assert_eq!(
        picks.iter().filter(|p| p.is_some()).count(),
        128 / PROBE_EVERY as usize
    );
    assert_eq!(picks[PROBE_EVERY as usize - 1], Some(1));
    // A pass whose extra tokens are cheap (weights read once) pays at a good acceptance, even
    // when its per-token average would not.
    let mut e = costs(Some(26.0), Some(37.0), Some(1.0), 0.8);
    e.verify_extra_ms = Some(6.0);
    assert!(e.best_draft(8, 0.0).is_some());
    // Cheap verification (experts on the GPU) and a good acceptance: draft. With a cost
    // proportional to the tokens a short draft wins (the measured MoE case); a pass with a
    // fixed part (here modelled by a low per-token cost for the same pass) favours longer ones.
    let short = costs(Some(26.0), Some(8.0), Some(20.0), 0.9)
        .best_draft(8, 0.0)
        .unwrap();
    assert!((1..=8).contains(&short));
    // Cheap passes but hopeless drafts: no.
    assert_eq!(
        costs(Some(26.0), Some(8.0), Some(20.0), 0.05).best_draft(8, 0.0),
        None
    );
}

/// With a draft head and nothing in the n-gram caches, drafts come from the head; the greedy
/// output is still the sequential one.
#[test]
fn mtp_drafts_keep_greedy_output_identical() {
    let fake = Fake {
        max_batch: 12,
        cyclic: true,
        mtp: true,
        ..Fake::default()
    };
    let mut s = Scheduler::new(
        fake,
        SchedulerConfig {
            n_slots: 1,
            n_ctx: 512,
            prefill_chunk: 16,
            idle_chunk: 0,
            prompt_checkpoints: false,
            max_queue: 0,
        },
    )
    .unwrap();
    s.enable_speculative(SpecConfig {
        force: true,
        mtp: true,
        // no n-gram match ever: contexts of one cycle step
        min_count_context: u32::MAX,
        min_count_shared: u32::MAX,
        ..SpecConfig::default()
    })
    .unwrap();
    let prompt: Vec<u32> = (0..9).collect();
    let want = reference_cyclic(&prompt, 60);
    let h = s.client().submit(req(prompt, 60)).unwrap();
    drain(&mut s);
    assert_eq!(collect(&h).unwrap().0, want);
    let st = s.stats();
    assert!(st.spec_verifies > 0 && st.spec_accepted > 0, "{st:?}");
    assert!(st.spec_rollbacks > 0, "{st:?}");
    assert!(s.model().advanced > 0, "kept passes reach the head");
    // Default mtp_max_draft caps MTP chains at 3 even when max_draft is 8.
    assert!(
        s.model()
            .mtp_draft_lens
            .iter()
            .all(|&k| (1..=3).contains(&k)),
        "mtp chains capped at 3: {:?}",
        s.model().mtp_draft_lens
    );
}

/// Conditional acceptance uses `m / min(m + 1, k)` and tracks n-gram / MTP independently.
#[test]
fn spec_costs_conditional_accept_and_separate_sources() {
    let mut c = SpecCosts {
        decode_ms: Some(13.0),
        verify_ms_per_token: Some(7.0),
        verify_extra_ms: Some(2.0),
        rollback_ms: Some(0.5),
        ..SpecCosts::default()
    };
    // 2 accepted out of 8 drafted -> 2 successes in 3 Bernoulli trials (p = 2/3, not 2/8).
    for _ in 0..20 {
        c.record_accept(DraftSource::Mtp, 2, 8);
    }
    assert!(
        c.accept > 0.60 && c.accept < 0.70,
        "conditional p should converge near 2/3, got {}",
        c.accept
    );
    // Repeated n-gram misses must not collapse MTP's own acceptance estimate.
    for _ in 0..20 {
        c.record_accept(DraftSource::Ngram, 0, 4);
    }
    assert!(
        c.best_draft_for(DraftSource::Mtp, 3, 1.5).is_some(),
        "MTP remains profitable despite n-gram misses"
    );
    assert_eq!(
        c.best_draft_for(DraftSource::Ngram, 4, 0.0),
        None,
        "n-gram with 0% acceptance is not drafted"
    );
}

/// A miss (`m == 0`) on MTP does not stall speculation for 2 steps via `spec_skip`.
#[test]
fn mtp_miss_does_not_skip_next_step() {
    let fake = Fake {
        max_batch: 12,
        cyclic: true,
        mtp: true,
        ..Fake::default()
    };
    let mut s = Scheduler::new(
        fake,
        SchedulerConfig {
            n_slots: 1,
            n_ctx: 512,
            prefill_chunk: 16,
            idle_chunk: 0,
            prompt_checkpoints: false,
            max_queue: 0,
        },
    )
    .unwrap();
    s.enable_speculative(SpecConfig {
        force: true,
        mtp: true,
        mtp_max_draft: 2,
        min_count_context: u32::MAX,
        min_count_shared: u32::MAX,
        ..SpecConfig::default()
    })
    .unwrap();
    let prompt: Vec<u32> = (0..9).collect();
    let h = s.client().submit(req(prompt.clone(), 40)).unwrap();
    drain(&mut s);
    assert_eq!(collect(&h).unwrap().0, reference_cyclic(&prompt, 40));
    // Every decode step after prefill should attempt MTP (no 2-step skip after a miss):
    // only the single prefill call should be in `calls`, plus at most 1 final decode when
    // `want == 0` (last token of the request).
    let single_decodes = s.model().calls.iter().filter(|&&(_, n)| n == 1).count();
    assert!(
        single_decodes <= 1,
        "expected no spec_skip single-token decodes under MTP, got {single_decodes}"
    );
}

/// A block drafter drafts `max_draft` tokens per pass, instead of the n-gram caches; the
/// greedy output is still the sequential one.
#[test]
fn block_drafts_keep_greedy_output_identical() {
    for n_slots in [1, 2] {
        let fake = Fake {
            max_batch: 12,
            cyclic: true,
            block: true,
            ..Fake::default()
        };
        let mut s = Scheduler::new(
            fake,
            SchedulerConfig {
                n_slots,
                n_ctx: 512,
                prefill_chunk: 16,
                idle_chunk: 0,
                prompt_checkpoints: false,
                max_queue: 0,
            },
        )
        .unwrap();
        s.enable_speculative(SpecConfig {
            force: true,
            block: true,
            max_draft: 7,
            ..SpecConfig::default()
        })
        .unwrap();
        let prompts: Vec<Vec<u32>> = vec![(0..9).collect(), vec![4, 4, 1]];
        let hs: Vec<_> = prompts
            .iter()
            .take(n_slots)
            .map(|p| s.client().submit(req(p.clone(), 70)).unwrap())
            .collect();
        drain(&mut s);
        for (p, h) in prompts.iter().zip(&hs) {
            assert_eq!(
                collect(h).unwrap().0,
                reference_cyclic(p, 70),
                "{n_slots} slots"
            );
        }
        let st = s.stats();
        assert!(st.spec_verifies > 0 && st.spec_rollbacks > 0, "{st:?}");
        assert_eq!(s.model().block_drafts as u64, st.spec_verifies);
        // a pass drafts the whole chain: more than 2 tokens kept per pass on this model
        assert!(st.spec_accepted > 2 * st.spec_verifies, "{st:?}");
    }
}

#[test]
fn block_drafting_needs_a_drafter() {
    let mut s = spec_sched(false);
    let r = s.enable_speculative(SpecConfig {
        block: true,
        ..SpecConfig::default()
    });
    assert!(r.is_err());
}

#[test]
fn mtp_needs_a_model_with_a_head() {
    let mut s = spec_sched(false);
    let r = s.enable_speculative(SpecConfig {
        mtp: true,
        ..SpecConfig::default()
    });
    assert!(r.is_err());
}

#[test]
fn logprobs_events_precede_their_tokens() {
    let mut s = spec_sched(false);
    let prompt: Vec<u32> = (0..6).collect();
    let h = s
        .client()
        .submit(Request {
            top_logprobs: 3,
            ..req(prompt, 4)
        })
        .unwrap();
    drain(&mut s);
    let mut probs = 0;
    type Lp = (u32, f32, Vec<(u32, f32)>);
    let mut last_lp: Option<Lp> = None;
    for ev in h.events.try_iter() {
        match ev {
            Event::Logprobs { id, token, top } => {
                assert_eq!(top.len(), 3);
                assert!(top.windows(2).all(|w| w[0].1 >= w[1].1), "best first");
                assert!(top.iter().all(|t| t.1 <= 0.0));
                last_lp = Some((id, token, top));
            }
            Event::Token(t) => {
                let (id, lp, top) = last_lp.take().expect("logprobs before the token");
                assert_eq!(id, t);
                // The fake puts nearly all the mass on one token: greedy picks it.
                assert_eq!(top[0].0, t);
                assert!((lp - top[0].1).abs() < 1e-6);
                probs += 1;
            }
            _ => {}
        }
    }
    assert_eq!(probs, 4);
}

fn sched_media() -> Scheduler<Fake> {
    let fake = Fake {
        max_batch: 8,
        media: true,
        ..Fake::default()
    };
    Scheduler::new(
        fake,
        SchedulerConfig {
            n_slots: 1,
            n_ctx: 256,
            prefill_chunk: 16,
            idle_chunk: 0,
            prompt_checkpoints: true,
            max_queue: 0,
        },
    )
    .unwrap()
}

fn image(start: usize, gh: usize, gw: usize) -> Media {
    Media {
        hash: 0,
        start,
        gh,
        gw,
        embeds: Arc::new(vec![0.0; gh * gw]),
    }
}

/// The prefix cache's disk tier keys images by content too: after a restart the same picture and
/// text start from the saved blocks, another picture does not.
#[test]
fn images_reach_the_disk_tier_and_come_back_after_a_restart() {
    let dir = rustico_kv::disk::scratch_dir("sched-img");
    let img = |hash: u64| Media {
        hash,
        ..image(4, 2, 2)
    };
    let p: Vec<u32> = (0..40).collect();
    let started = |s: &mut Scheduler<Fake>, media: Vec<Media>| {
        let mut r = req(p.clone(), 3);
        r.media = media;
        let h = s.client().submit(r).unwrap();
        drain(s);
        let Event::Started { cached, .. } = h.events.recv().unwrap() else {
            panic!("not started")
        };
        collect(&h).unwrap();
        cached
    };
    {
        let mut s = sched_media();
        s.enable_prefix_cache(8, 1 << 20).unwrap();
        s.enable_disk_cache(&dir, 7, 0, false).unwrap();
        assert_eq!(started(&mut s, vec![img(7)]), 0);
        s.flush_disk_cache();
        assert!(s.disk_cache().unwrap().written_blocks > 0);
    }
    let mut s = sched_media();
    s.enable_prefix_cache(8, 1 << 20).unwrap();
    s.enable_disk_cache(&dir, 7, 0, false).unwrap();
    assert_eq!(started(&mut s, vec![img(8)]), 0, "another picture");
    assert_eq!(started(&mut s, vec![img(7)]), 32, "the same picture");
    assert!(s.disk_cache().unwrap().read_hits > 0);
    assert_eq!(
        s.model().attached.len(),
        2,
        "the image is registered before the blocks"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn images_need_a_model_that_takes_them_and_fit_the_prompt() {
    // Not supported.
    let mut s = sched(1, 256, 16);
    let c = s.client();
    let mut r = req((0..12).collect(), 3);
    r.media = vec![image(2, 2, 2)];
    let h = c.submit(r).unwrap();
    drain(&mut s);
    let ev: Vec<_> = h.events.try_iter().collect();
    assert!(matches!(ev.last(), Some(Event::Error(e)) if e.contains("does not take images")));

    // Supported, but the image runs past the prompt, or overlaps another.
    let mut s = sched_media();
    let c = s.client();
    for media in [vec![image(10, 2, 2)], vec![image(2, 2, 2), image(4, 1, 2)]] {
        let mut r = req((0..12).collect(), 3);
        r.media = media;
        let h = c.submit(r).unwrap();
        drain(&mut s);
        let ev: Vec<_> = h.events.try_iter().collect();
        assert!(matches!(ev.last(), Some(Event::Error(e)) if e.contains("does not fit")));
    }
    assert_eq!(s.model().attached.len(), 0);
}

#[test]
fn a_request_with_images_starts_fresh_and_leaves_no_state_behind() {
    let mut s = sched_media();
    let c = s.client();
    // A plain request first: its state would be reused by a prompt that extends it.
    let p1: Vec<u32> = (0..10).collect();
    let h1 = c.submit(req(p1.clone(), 4)).unwrap();
    drain(&mut s);
    let (o1, _) = collect(&h1).unwrap();
    let mut p2 = p1.clone();
    p2.extend_from_slice(&o1);
    p2.extend_from_slice(&[30, 31, 32]);
    let mut r = req(p2.clone(), 3);
    r.media = vec![image(11, 1, 2)];
    let h2 = c.submit(r).unwrap();
    drain(&mut s);
    let (_, f) = collect(&h2).unwrap();
    assert_eq!(f.cached_tokens, 0, "no reuse with images");
    assert_eq!(
        s.model().attached,
        vec![(2, 1)],
        "one fresh state got the image"
    );
    // The slot is empty afterwards: the same prompt without the image starts from nothing too.
    let h3 = c.submit(req(p2.clone(), 3)).unwrap();
    drain(&mut s);
    let (_, f3) = collect(&h3).unwrap();
    assert_eq!(f3.cached_tokens, 0);
    assert_eq!(s.model().states, 3);
}

#[test]
fn multimodal_request_finishing_in_spec_step_does_not_panic() {
    let fake = Fake {
        max_batch: 16,
        media: true,
        mtp: true,
        ..Fake::default()
    };
    let mut s = Scheduler::new(
        fake,
        SchedulerConfig {
            n_slots: 1,
            n_ctx: 256,
            prefill_chunk: 16,
            idle_chunk: 0,
            prompt_checkpoints: false,
            max_queue: 0,
        },
    )
    .unwrap();
    s.enable_speculative(SpecConfig {
        force: true,
        mtp: true,
        min_count_context: u32::MAX,
        min_count_shared: u32::MAX,
        ..SpecConfig::default()
    })
    .unwrap();
    let c = s.client();
    let mut r = req((0..12).collect(), 10);
    r.media = vec![image(4, 1, 2)];
    let h1 = c.submit(r).unwrap();
    drain(&mut s);
    let (out1, _) = collect(&h1).unwrap();
    assert_eq!(out1.len(), 10);
    assert!(s.stats().spec_verifies > 0);
    // A subsequent text-only request must succeed cleanly on the reset slot.
    let h2 = c.submit(req((0..6).collect(), 5)).unwrap();
    drain(&mut s);
    assert_eq!(collect(&h2).unwrap().0.len(), 5);
}

/// With nothing generating, a prompt is read in `idle_chunk` pieces; once another request is
/// generating, in `prefill_chunk` pieces again. The text does not change either way.
#[test]
fn idle_chunk_is_used_only_while_nothing_generates() {
    let prompt: Vec<u32> = (0..24).map(|i| (i * 7 % 40) as u32).collect();
    let run = |idle_chunk: usize| {
        let fake = Fake {
            max_batch: 8,
            ..Fake::default()
        };
        let mut s = Scheduler::new(
            fake,
            SchedulerConfig {
                n_slots: 1,
                n_ctx: 256,
                prefill_chunk: 2,
                idle_chunk,
                prompt_checkpoints: true,
                max_queue: 0,
            },
        )
        .unwrap();
        let h = s.client().submit(req(prompt.clone(), 3)).unwrap();
        drain(&mut s);
        let out = collect(&h).unwrap().0;
        (s.model().calls.clone(), out)
    };
    let (small, out_small) = run(0);
    let (big, out_big) = run(8);
    assert!(small.iter().take(12).all(|&(_, n)| n == 2));
    // 24 prompt tokens: 3 passes of 8, then the decode steps.
    assert_eq!(
        big.iter().take(3).map(|&(_, n)| n).collect::<Vec<_>>(),
        [8, 8, 8]
    );
    assert!(big.len() < small.len());
    assert_eq!(out_small, out_big);
}

/// The same image in the same place of the same text is served from the prefix cache (V3.2); another
/// image, or one without a hash, is not.
#[test]
fn prefix_cache_keys_images_by_content() {
    let img = |hash: u64| Media {
        hash,
        ..image(4, 2, 2)
    };
    let started = |s: &mut Scheduler<Fake>, prompt: &[u32], media: Vec<Media>| {
        let c = s.client();
        let mut r = req(prompt.to_vec(), 3);
        r.media = media;
        let h = c.submit(r).unwrap();
        drain(s);
        let ev = h.events.recv().unwrap();
        let Event::Started { cached, .. } = ev else {
            panic!("{ev:?}")
        };
        collect(&h).unwrap();
        cached
    };
    let mut s = sched_media();
    s.enable_prefix_cache(8, 1 << 20).unwrap();
    let p: Vec<u32> = (0..40).collect();
    assert_eq!(started(&mut s, &p, vec![img(7)]), 0);
    let attached = s.model().attached.len();
    // Same picture, same text: the blocks come from the cache, the image is registered first.
    assert_eq!(started(&mut s, &p, vec![img(7)]), 32);
    assert_eq!(s.model().attached.len(), attached + 1);
    assert_eq!(s.stats().prefix_restores, 1);
    // Same picture, the text after the first blocks changes: the shared blocks only.
    let mut q = p.clone();
    q[20] = 45;
    assert_eq!(started(&mut s, &q, vec![img(7)]), 16);
    // Another picture in the same place: the first block already differs.
    assert_eq!(started(&mut s, &p, vec![img(8)]), 0);
    // No hash: not cached, not served.
    assert_eq!(started(&mut s, &p, vec![img(0)]), 0);
    assert_eq!(started(&mut s, &p, vec![img(0)]), 0);
}

#[test]
fn a_prompt_short_of_memory_starts_again() {
    let run = |short: usize, spare: bool| {
        let mut s = sched(1, 256, 4);
        s.model.short = short;
        s.model.spare = spare;
        let h = s.client().submit(req(vec![1, 2, 3, 4, 5, 6], 3)).unwrap();
        drain(&mut s);
        (collect(&h), s.model.rooms.clone(), s.stats())
    };
    let want = reference(&[1, 2, 3, 4, 5, 6], 3, &[]);
    let (out, rooms, stats) = run(2, true);
    assert_eq!(out.unwrap().0, want);
    assert_eq!(rooms, [512 << 20, 1 << 30]);
    assert_eq!((stats.requests_failed, stats.requests_done), (0, 1));
    // three failures, or nothing to give: the request fails
    let (out, rooms, stats) = run(3, true);
    assert!(out.is_err());
    assert_eq!((rooms.len(), stats.requests_failed), (2, 1));
    let (out, rooms, _) = run(1, false);
    assert!(out.is_err());
    assert_eq!(rooms.len(), 1);
}

/// Whichever operation runs out of memory, and also when the next ones do, every client gets the
/// text it would have had, once, and nothing fails.
#[test]
fn a_reply_short_of_memory_goes_on_where_it_was() {
    type Make = fn() -> Scheduler<Fake>;
    fn with(mtp: bool, block: bool) -> Scheduler<Fake> {
        let mut s = spec_sched(false);
        (s.model.mtp, s.model.block) = (mtp, block);
        s.enable_speculative(SpecConfig {
            force: true,
            mtp,
            block,
            ..SpecConfig::default()
        })
        .unwrap();
        s
    }
    let cases: [(&str, Make, f32, bool); 8] = [
        ("plain", || spec_sched(false), 0.0, false),
        ("sampled", || spec_sched(false), 0.9, false),
        ("ngram", || with(false, false), 0.0, false),
        ("mtp", || with(true, false), 0.0, false),
        ("mtp sampled", || with(true, false), 0.9, false),
        ("block", || with(false, true), 0.0, false),
        (
            "no checkpoint",
            || {
                let mut s = spec_sched(false);
                s.cfg.prompt_checkpoints = false;
                s
            },
            0.0,
            false,
        ),
        ("images", sched_media, 0.0, true),
    ];
    for (name, make, temperature, media) in cases {
        let run = |fail: Vec<usize>| {
            let mut s = make();
            s.model.spare = true;
            s.model.fail_ops = fail;
            let c = s.client();
            let hs: Vec<_> = [vec![1, 2, 3, 4, 5, 6, 7], vec![9, 8, 7]]
                .into_iter()
                .map(|p| {
                    let mut q = req(p, 40);
                    q.sampler.temperature = temperature;
                    q.sampler.seed = 7;
                    if media {
                        q.media = vec![image(0, 1, 2)];
                    }
                    c.submit(q).unwrap()
                })
                .collect();
            drain(&mut s);
            assert_eq!(s.stats().requests_failed, 0, "{name}");
            let out: Vec<_> = hs.iter().map(|h| collect(h).unwrap()).collect();
            let texts: Vec<_> = out.iter().map(|o| o.0.clone()).collect();
            assert!(out.iter().all(|o| o.1.generated == o.0.len()));
            (texts, s.model.ops, s.model.rooms.len())
        };
        let (want, ops, rooms) = run(Vec::new());
        assert_eq!(rooms, 0);
        assert!(ops > 10, "{name}: {ops}");
        let mut resumed = 0;
        for k in 1..=ops {
            for fail in [vec![k], vec![k, k + 1]] {
                let (got, _, rooms) = run(fail.clone());
                resumed += usize::from(rooms > 0);
                if name == "mtp sampled" {
                    // Other drafts draw other numbers: another text, as valid.
                    assert!(got.iter().all(|t| t.len() == 40), "{name}: {fail:?}");
                } else {
                    assert_eq!(got, want, "{name}: failures at {fail:?}");
                }
            }
        }
        // All but the odd clean-up after the last token.
        assert!(resumed >= 2 * ops - 4, "{name}: {resumed} of {}", 2 * ops);
    }
}

#[test]
fn a_reply_that_keeps_running_out_of_memory_fails() {
    let run = |fail: Vec<usize>, spare: bool, n: usize| {
        let mut s = sched(1, 512, 4);
        s.model.fail_ops = fail;
        s.model.spare = spare;
        let h = s.client().submit(req(vec![1, 2, 3], n)).unwrap();
        drain(&mut s);
        (collect(&h), s.model.rooms.len(), s.stats().requests_failed)
    };
    // Three in a row, without progress.
    let (out, rooms, failed) = run(vec![10, 11, 12], true, 20);
    assert!(out.is_err());
    assert_eq!((rooms, failed), (2, 1));
    // Not memory, or none to spare.
    let (out, rooms, failed) = run(vec![10], false, 20);
    assert!(out.is_err());
    assert_eq!((rooms, failed), (1, 1));
    // Far apart, a long reply may meet more of them.
    let (out, rooms, _) = run(vec![10, 100, 200, 300], true, 300);
    assert_eq!(out.unwrap().0, reference(&[1, 2, 3], 300, &[]));
    assert_eq!(rooms, 4);
}
