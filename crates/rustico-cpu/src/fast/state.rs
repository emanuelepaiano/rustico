//! Recurrent states that can go back to any token of the last pass, for speculative decoding.
//!
//! A captured pass keeps the state it started from and what each token did to it: the decay and
//! the rank-1 update of the memories, and the inputs of the convolutions. Going back applies the
//! kept tokens again with the same operations, without running the model, so the state is the one
//! a pass over those tokens alone would have left, bit for bit.

use std::ops::Deref;

use rustico_backend::blocks::DeltaNetDims;

use super::matrix::each_chunk;
use crate::kernels::float;
use crate::reference::deltanet::DeltaNetState;
use crate::reference::engram::EngramState;
use crate::threads::ThreadPool;

/// The last `h` inputs per channel after `n` tokens (`x`: `n × channels`), from the history
/// `base` (`[channel][h]`, oldest first).
fn shift_history(base: &[f32], x: &[f32], n: usize, h: usize, out: &mut [f32]) {
    let ch = base.len() / h.max(1);
    for (c, (b, o)) in base
        .chunks(h.max(1))
        .zip(out.chunks_mut(h.max(1)))
        .enumerate()
    {
        for (i, o) in o.iter_mut().enumerate() {
            // `i + n` counts from the oldest of the history followed by the inputs
            *o = match (i + n).checked_sub(h) {
                Some(t) => x[t * ch + c],
                None => b[i + n],
            };
        }
    }
}

/// What a captured DeltaNet pass keeps.
#[derive(Default)]
pub(super) struct DeltaLog {
    on: bool,
    /// Tokens of the last captured pass.
    pub n: usize,
    head_dim: usize,
    pub conv: Vec<f32>,
    pub ssm: Vec<f32>,
    /// Inputs of the convolution, `n × channels`.
    pub x: Vec<f32>,
    /// Keys, `n × qk_dim`.
    pub k: Vec<f32>,
    /// `[v head][token]`: the decay, then the error of each row of the memory.
    pub updates: Vec<f32>,
}

pub struct FastDeltaNetState {
    pub(super) s: DeltaNetState,
    pub(super) log: DeltaLog,
}

impl Deref for FastDeltaNetState {
    type Target = DeltaNetState;
    fn deref(&self) -> &DeltaNetState {
        &self.s
    }
}

impl FastDeltaNetState {
    pub(super) fn new(d: &DeltaNetDims) -> Self {
        Self {
            s: DeltaNetState::new(d),
            log: DeltaLog::default(),
        }
    }

    pub(super) fn capture(&mut self, on: bool) {
        self.log.on = on;
        if on {
            self.log.n = 0;
        }
    }

    /// Makes room for a pass of `n` tokens; whether it is captured.
    pub(super) fn begin(&mut self, d: &DeltaNetDims, n: usize) -> bool {
        let l = &mut self.log;
        l.n = 0;
        if l.on {
            l.n = n;
            l.head_dim = d.head_dim;
            l.conv.resize(self.s.conv.len(), 0.0);
            l.ssm.resize(self.s.ssm.len(), 0.0);
            l.x.resize(n * d.conv_channels(), 0.0);
            l.k.resize(n * d.qk_dim(), 0.0);
            l.updates.resize(d.n_v_heads * n * (d.head_dim + 1), 0.0);
        }
        l.on
    }

    /// Goes to the state after token `j` of the last captured pass.
    pub(super) fn restore(&mut self, pool: &ThreadPool, j: usize) -> bool {
        let (s, l) = (&mut self.s, &self.log);
        if j >= l.n {
            return false;
        }
        if j + 1 < l.n {
            let (n_k, ch) = (l.k.len() / l.n, l.x.len() / l.n);
            shift_history(&l.conv, &l.x, j + 1, l.conv.len() / ch, &mut s.conv);
            let hd = l.head_dim;
            each_chunk(pool, &mut s.ssm, hd * hd, &|h, m| {
                m.copy_from_slice(&l.ssm[h * hd * hd..(h + 1) * hd * hd]);
                let kh = h * hd % n_k;
                for t in 0..=j {
                    let u = &l.updates[(h * l.n + t) * (hd + 1)..][..hd + 1];
                    float::delta_write(m, &l.k[t * n_k + kh..][..hd], u[0], &u[1..]);
                }
            });
        }
        self.log.n = 0;
        true
    }

    /// The state was replaced: what the last pass kept is not its past any more.
    pub(super) fn forget(&mut self) {
        self.log.n = 0;
    }
}

pub struct FastEngramState {
    pub(super) s: EngramState,
    on: bool,
    /// The state before the last captured pass, its tokens and convolution inputs.
    base: Option<EngramState>,
    tokens: Vec<u32>,
    x: Vec<f32>,
}

impl Deref for FastEngramState {
    type Target = EngramState;
    fn deref(&self) -> &EngramState {
        &self.s
    }
}

/// The n-gram window after token `t`.
pub(super) fn push_token(prev: &mut [Option<u32>], t: u32) {
    prev.rotate_right(1);
    if let Some(first) = prev.first_mut() {
        *first = Some(t);
    }
}

impl FastEngramState {
    pub(super) fn new(s: EngramState) -> Self {
        Self {
            s,
            on: false,
            base: None,
            tokens: Vec::new(),
            x: Vec::new(),
        }
    }

    pub(super) fn capture(&mut self, on: bool) {
        self.on = on;
        if on {
            self.base = None;
        }
    }

    pub(super) fn begin(&mut self, tokens: &[u32]) {
        self.base = self.on.then(|| self.s.clone());
        if self.on {
            self.tokens = tokens.to_vec();
        }
    }

    /// The convolution inputs of the pass begun.
    pub(super) fn keep(&mut self, x: &[f32]) {
        if self.on {
            self.x.clear();
            self.x.extend_from_slice(x);
        }
    }

    pub(super) fn restore(&mut self, j: usize) -> bool {
        if self.base.is_none() || j >= self.tokens.len() {
            return false;
        }
        let Some(b) = self.base.take() else {
            return false;
        };
        let ch = self.x.len() / self.tokens.len();
        let h = b.conv.len() / ch;
        shift_history(&b.conv, &self.x, j + 1, h, &mut self.s.conv);
        self.s.prev = b.prev;
        for &t in &self.tokens[..=j] {
            push_token(&mut self.s.prev, t);
        }
        true
    }

    pub(super) fn forget(&mut self) {
        self.base = None;
    }
}
