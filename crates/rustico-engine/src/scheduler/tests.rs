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
}

struct FakeState {
    id: usize,
    hist: Vec<u32>,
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
        self.calls.push((st.id, tokens.len()));
        st.hist.extend_from_slice(tokens);
        if let Some(out) = logits {
            out.fill(0.0);
            out[next_of(&st.hist) as usize] = 10.0;
        }
        Ok(())
    }
    fn checkpoint(&mut self, st: &FakeState) -> Result<(usize, Vec<u32>), FakeError> {
        Ok((st.id, st.hist.clone()))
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
            prompt_checkpoints: true,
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
            prompt_checkpoints: false,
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
