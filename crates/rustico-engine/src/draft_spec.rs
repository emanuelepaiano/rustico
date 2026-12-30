//! Universal Draft-Model Speculative Decoding (`--draft-model`, M22 S2).
//!
//! Wraps any target [`Forward`] model `T` together with any smaller draft [`Forward`] model `D`
//! sharing the same vocabulary (`T::n_vocab() == D::n_vocab()`). Exposes the draft model through
//! the scheduler's existing `mtp_draft` / `mtp_draft_sampled` hooks so both greedy (`temp == 0`,
//! bit-identical) and sampled (`temp > 0`, exact speculative sampling) work automatically with
//! zero changes to [`crate::Scheduler`].
//!
//! Both states (`target` and `draft`) are kept at the exact same token position at every step,
//! and when `D` supports [`Forward::spec_restore`] (O(1) KV truncation on pure-KV models such as
//! `MiniCPM4-0.5B`, `Qwen3-0.6B`, `Llama-3.2-1B`), partial acceptance requires **zero** redundant
//! forward passes on the draft model.

use crate::sampler::Sampler;
use crate::scheduler::{Forward, Media};

#[derive(Debug, thiserror::Error)]
pub enum DraftSpecError<TE: std::error::Error, DE: std::error::Error> {
    #[error("target model: {0}")]
    Target(TE),
    #[error("draft model: {0}")]
    Draft(DE),
}

pub struct DraftSpecState<TS, DS> {
    pub target: TS,
    pub draft: DS,
    /// True when the last `mtp_draft` / `mtp_draft_sampled` call already advanced `draft` through
    /// `tokens[..k]` (`[last, d_0, ..., d_{k-2}]`), so `spec_restore` / `spec_advance` can reuse
    /// that KV prefix without re-running it.
    draft_ran: bool,
    draft_len: usize,
}

pub struct DraftSpecCheckpoint<TC, DC> {
    pub target: TC,
    pub draft: DC,
}

/// Generic speculative runner pairing a target model `T` with a smaller draft model `D`.
pub struct DraftSpecRunner<T: Forward, D: Forward> {
    pub target: T,
    pub draft: D,
    draft_logits: Vec<f32>,
}

impl<T: Forward, D: Forward> DraftSpecRunner<T, D> {
    pub fn new(target: T, draft: D) -> Result<Self, String> {
        if target.n_vocab() != draft.n_vocab() {
            return Err(format!(
                "draft model vocab size {} does not match target vocab size {}",
                draft.n_vocab(),
                target.n_vocab()
            ));
        }
        if !target.spec_supported() {
            return Err("target model does not support speculative verification".into());
        }
        let n_vocab = draft.n_vocab();
        Ok(Self {
            target,
            draft,
            draft_logits: vec![0.0; n_vocab],
        })
    }

    fn sync_draft_on_restore(
        &mut self,
        st: &mut DraftSpecState<T::State, D::State>,
        tokens: &[u32],
        m: usize,
    ) -> Result<(), DraftSpecError<T::Error, D::Error>> {
        let ran = st.draft_ran;
        let dlen = st.draft_len;
        st.draft_ran = false;
        st.draft_len = 0;
        if ran {
            // `draft` already ran `tokens[..dlen]` (where `dlen == k >= m + 1`).
            if self.draft.spec_supported()
                && self
                    .draft
                    .spec_restore(&mut st.draft, &tokens[..dlen], m)
                    .map_err(DraftSpecError::Draft)?
            {
                return Ok(());
            }
            if self.draft.spec_supported() {
                self.draft
                    .spec_rollback(&mut st.draft)
                    .map_err(DraftSpecError::Draft)?;
            }
        }
        self.draft
            .forward(&mut st.draft, &tokens[..=m], None)
            .map_err(DraftSpecError::Draft)
    }
}

impl<T: Forward, D: Forward> Forward for DraftSpecRunner<T, D> {
    type State = DraftSpecState<T::State, D::State>;
    type Checkpoint = DraftSpecCheckpoint<T::Checkpoint, D::Checkpoint>;
    type Error = DraftSpecError<T::Error, D::Error>;

    fn n_vocab(&self) -> usize {
        self.target.n_vocab()
    }

    fn max_batch(&self) -> usize {
        self.target.max_batch().min(self.draft.max_batch())
    }

    fn new_state(&mut self) -> Result<Self::State, Self::Error> {
        Ok(DraftSpecState {
            target: self.target.new_state().map_err(DraftSpecError::Target)?,
            draft: self.draft.new_state().map_err(DraftSpecError::Draft)?,
            draft_ran: false,
            draft_len: 0,
        })
    }

    fn forward(
        &mut self,
        st: &mut Self::State,
        tokens: &[u32],
        logits: Option<&mut [f32]>,
    ) -> Result<(), Self::Error> {
        self.target
            .forward(&mut st.target, tokens, logits)
            .map_err(DraftSpecError::Target)?;
        self.draft
            .forward(&mut st.draft, tokens, None)
            .map_err(DraftSpecError::Draft)?;
        Ok(())
    }

    fn checkpoint(&mut self, st: &Self::State) -> Result<Self::Checkpoint, Self::Error> {
        Ok(DraftSpecCheckpoint {
            target: self
                .target
                .checkpoint(&st.target)
                .map_err(DraftSpecError::Target)?,
            draft: self
                .draft
                .checkpoint(&st.draft)
                .map_err(DraftSpecError::Draft)?,
        })
    }

    fn rewind(&mut self, st: &mut Self::State, cp: &Self::Checkpoint) -> Result<(), Self::Error> {
        self.target
            .rewind(&mut st.target, &cp.target)
            .map_err(DraftSpecError::Target)?;
        self.draft
            .rewind(&mut st.draft, &cp.draft)
            .map_err(DraftSpecError::Draft)?;
        st.draft_ran = false;
        st.draft_len = 0;
        Ok(())
    }

    fn device_report(&self) -> rustico_backend::DeviceReport {
        self.target.device_report()
    }

    fn media_supported(&self) -> bool {
        self.target.media_supported() && self.draft.media_supported()
    }

    fn attach_media(&mut self, st: &mut Self::State, media: &[Media]) -> Result<(), Self::Error> {
        self.target
            .attach_media(&mut st.target, media)
            .map_err(DraftSpecError::Target)?;
        self.draft
            .attach_media(&mut st.draft, media)
            .map_err(DraftSpecError::Draft)?;
        Ok(())
    }

    fn spec_supported(&self) -> bool {
        self.target.spec_supported()
    }

    fn spec_begin(&mut self, st: &mut Self::State) -> Result<(), Self::Error> {
        self.target
            .spec_begin(&mut st.target)
            .map_err(DraftSpecError::Target)
    }

    fn spec_rollback(&mut self, st: &mut Self::State) -> Result<(), Self::Error> {
        self.target
            .spec_rollback(&mut st.target)
            .map_err(DraftSpecError::Target)?;
        if st.draft_ran {
            if self.draft.spec_supported() {
                self.draft
                    .spec_rollback(&mut st.draft)
                    .map_err(DraftSpecError::Draft)?;
            }
            st.draft_ran = false;
            st.draft_len = 0;
        }
        Ok(())
    }

    fn spec_commit(&mut self, st: &mut Self::State) {
        self.target.spec_commit(&mut st.target);
        if st.draft_ran && self.draft.spec_supported() {
            self.draft.spec_commit(&mut st.draft);
        }
    }

    fn spec_restore(
        &mut self,
        st: &mut Self::State,
        tokens: &[u32],
        m: usize,
    ) -> Result<bool, Self::Error> {
        let ok = self
            .target
            .spec_restore(&mut st.target, tokens, m)
            .map_err(DraftSpecError::Target)?;
        if ok {
            self.sync_draft_on_restore(st, tokens, m)?;
        }
        Ok(ok)
    }

    fn spec_advance(&mut self, st: &mut Self::State, tokens: &[u32]) -> Result<(), Self::Error> {
        self.target
            .spec_advance(&mut st.target, tokens)
            .map_err(DraftSpecError::Target)?;
        let ran = st.draft_ran;
        let dlen = st.draft_len;
        st.draft_ran = false;
        st.draft_len = 0;
        if ran && dlen <= tokens.len() {
            // `draft` already processed `tokens[..dlen]`; only feed the remaining tail (`d_{k-1}`).
            if dlen < tokens.len() {
                self.draft
                    .forward(&mut st.draft, &tokens[dlen..], None)
                    .map_err(DraftSpecError::Draft)?;
            }
        } else {
            self.draft
                .forward(&mut st.draft, tokens, None)
                .map_err(DraftSpecError::Draft)?;
        }
        Ok(())
    }

    fn verify(
        &mut self,
        st: &mut Self::State,
        tokens: &[u32],
        logits: &mut [f32],
    ) -> Result<(), Self::Error> {
        self.target
            .verify(&mut st.target, tokens, logits)
            .map_err(DraftSpecError::Target)
    }

    fn verify_argmax(
        &mut self,
        st: &mut Self::State,
        tokens: &[u32],
        ids: &mut [u32],
    ) -> Result<bool, Self::Error> {
        self.target
            .verify_argmax(&mut st.target, tokens, ids)
            .map_err(DraftSpecError::Target)
    }

    fn verify_top_k(
        &mut self,
        st: &mut Self::State,
        tokens: &[u32],
        k: usize,
        out: &mut [Vec<(u32, f32)>],
    ) -> Result<bool, Self::Error> {
        self.target
            .verify_top_k(&mut st.target, tokens, k, out)
            .map_err(DraftSpecError::Target)
    }

    fn mtp_supported(&self) -> bool {
        true
    }

    fn mtp_draft(
        &mut self,
        st: &mut Self::State,
        last: u32,
        k: usize,
        _min_p: f32,
        out: &mut Vec<u32>,
    ) -> Result<(), Self::Error> {
        out.clear();
        if k == 0 {
            return Ok(());
        }
        if self.draft.spec_supported() {
            self.draft
                .spec_begin(&mut st.draft)
                .map_err(DraftSpecError::Draft)?;
        } else {
            return Ok(());
        }
        let mut cur = last;
        for _ in 0..k {
            self.draft
                .forward(&mut st.draft, &[cur], Some(&mut self.draft_logits))
                .map_err(DraftSpecError::Draft)?;
            let next = self
                .draft_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(i, _)| i as u32);
            out.push(next);
            cur = next;
        }
        st.draft_ran = true;
        st.draft_len = out.len();
        Ok(())
    }

    fn mtp_draft_sampled(
        &mut self,
        st: &mut Self::State,
        last: u32,
        k: usize,
        _top_k: usize,
        _min_p: f32,
        sampler: &mut Sampler,
        out: &mut Vec<u32>,
        dists: &mut Vec<Vec<(u32, f32)>>,
    ) -> Result<bool, Self::Error> {
        out.clear();
        dists.clear();
        if k == 0 || !self.draft.spec_supported() {
            return Ok(false);
        }
        self.draft
            .spec_begin(&mut st.draft)
            .map_err(DraftSpecError::Draft)?;
        let mut cur = last;
        for _ in 0..k {
            self.draft
                .forward(&mut st.draft, &[cur], Some(&mut self.draft_logits))
                .map_err(DraftSpecError::Draft)?;
            let dist = sampler.distribution(&self.draft_logits);
            let next = sampler.draw_probs(&dist);
            out.push(next);
            dists.push(dist);
            cur = next;
        }
        st.draft_ran = true;
        st.draft_len = out.len();
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduler::{Request, Scheduler, SchedulerConfig, SpecConfig};

    #[derive(Debug, thiserror::Error)]
    #[error("toy error")]
    struct ToyErr;

    /// Deterministic toy LM: predicts `(last_token + offset) % vocab`, tracks exact history.
    struct ToyLm {
        vocab: usize,
        offset: u32,
        saved: Option<Vec<u32>>,
    }

    impl Forward for ToyLm {
        type State = Vec<u32>;
        type Checkpoint = Vec<u32>;
        type Error = ToyErr;

        fn n_vocab(&self) -> usize {
            self.vocab
        }
        fn max_batch(&self) -> usize {
            64
        }
        fn new_state(&mut self) -> Result<Self::State, Self::Error> {
            Ok(Vec::new())
        }
        fn forward(
            &mut self,
            st: &mut Self::State,
            tokens: &[u32],
            logits: Option<&mut [f32]>,
        ) -> Result<(), Self::Error> {
            st.extend_from_slice(tokens);
            if let Some(lg) = logits {
                lg.fill(-10.0);
                let pred = (st.last().copied().unwrap_or(0) + self.offset) % self.vocab as u32;
                lg[pred as usize] = 10.0;
            }
            Ok(())
        }
        fn checkpoint(&mut self, st: &Self::State) -> Result<Self::Checkpoint, Self::Error> {
            Ok(st.clone())
        }
        fn rewind(
            &mut self,
            st: &mut Self::State,
            cp: &Self::Checkpoint,
        ) -> Result<(), Self::Error> {
            *st = cp.clone();
            Ok(())
        }
        fn spec_supported(&self) -> bool {
            true
        }
        fn spec_begin(&mut self, st: &mut Self::State) -> Result<(), Self::Error> {
            self.saved = Some(st.clone());
            Ok(())
        }
        fn spec_rollback(&mut self, st: &mut Self::State) -> Result<(), Self::Error> {
            if let Some(s) = self.saved.take() {
                *st = s;
            }
            Ok(())
        }
        fn spec_restore(
            &mut self,
            st: &mut Self::State,
            _tokens: &[u32],
            m: usize,
        ) -> Result<bool, Self::Error> {
            if let Some(s) = self.saved.take() {
                st.truncate(s.len() + m + 1);
                return Ok(true);
            }
            Ok(false)
        }
        fn verify(
            &mut self,
            st: &mut Self::State,
            tokens: &[u32],
            logits: &mut [f32],
        ) -> Result<(), Self::Error> {
            let v = self.vocab;
            for (i, &tok) in tokens.iter().enumerate() {
                st.push(tok);
                let row = &mut logits[i * v..(i + 1) * v];
                row.fill(-10.0);
                let pred = (tok + self.offset) % v as u32;
                row[pred as usize] = 10.0;
            }
            Ok(())
        }
    }

    fn run_greedy<F>(sched: Scheduler<F>, prompt: Vec<u32>, n: usize) -> Vec<u32>
    where
        F: Forward + Send + 'static,
        F::State: Send,
        F::Checkpoint: Send,
    {
        let client = sched.client();
        let h = client
            .submit(Request::new(
                prompt,
                n,
                crate::SamplerParams {
                    temperature: 0.0,
                    ..Default::default()
                },
            ))
            .unwrap();
        let th = std::thread::spawn(move || sched.run());
        let mut out = Vec::new();
        while let Ok(ev) = h.events.recv() {
            if let crate::Event::Token(t) = ev {
                out.push(t);
            }
        }
        client.shutdown();
        let _ = th.join();
        out
    }

    #[test]
    fn draft_spec_greedy_is_bit_identical_for_matching_and_mismatching_drafters() {
        let cfg = SchedulerConfig {
            n_slots: 1,
            n_ctx: 128,
            prefill_chunk: 16,
            idle_chunk: 0,
            prompt_checkpoints: false,
            max_queue: 0,
        };
        let plain = run_greedy(
            Scheduler::new(
                ToyLm {
                    vocab: 32,
                    offset: 3,
                    saved: None,
                },
                cfg,
            )
            .unwrap(),
            vec![1, 2, 5],
            24,
        );
        // 1. Matching drafter (100% acceptance)
        let mut s_match = Scheduler::new(
            DraftSpecRunner::new(
                ToyLm {
                    vocab: 32,
                    offset: 3,
                    saved: None,
                },
                ToyLm {
                    vocab: 32,
                    offset: 3,
                    saved: None,
                },
            )
            .unwrap(),
            cfg,
        )
        .unwrap();
        s_match
            .enable_speculative(SpecConfig {
                max_draft: 4,
                mtp: true,
                force: true,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(run_greedy(s_match, vec![1, 2, 5], 24), plain);

        // 2. Disagreeing drafter (0% acceptance, full rollbacks)
        let mut s_diff = Scheduler::new(
            DraftSpecRunner::new(
                ToyLm {
                    vocab: 32,
                    offset: 3,
                    saved: None,
                },
                ToyLm {
                    vocab: 32,
                    offset: 7,
                    saved: None,
                },
            )
            .unwrap(),
            cfg,
        )
        .unwrap();
        s_diff
            .enable_speculative(SpecConfig {
                max_draft: 4,
                mtp: true,
                force: true,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(run_greedy(s_diff, vec![1, 2, 5], 24), plain);
    }
}
