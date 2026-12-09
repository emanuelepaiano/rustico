//! Perplexity as llama.cpp's `llama-perplexity` computes it (`tools/perplexity/perplexity.cpp`, MIT):
//! the text is cut into chunks of `n_ctx` tokens evaluated from an empty context, and only the
//! second half of each chunk is scored, so every prediction has at least `n_ctx/2` tokens of
//! context. Same log-softmax (f32 max, f64 sum of `expf`) and same final estimate.

/// The scored positions of one chunk: logits at `first..n_ctx-1` predict tokens `first+1..n_ctx`.
pub fn scored_positions(n_ctx: usize) -> std::ops::Range<usize> {
    n_ctx / 2..n_ctx - 1
}

/// Chunks of `n_ctx` tokens available in `n_tokens` (`max` caps them when given).
pub fn n_chunks(n_tokens: usize, n_ctx: usize, max: Option<usize>) -> usize {
    let n = n_tokens / n_ctx;
    max.map_or(n, |m| m.min(n))
}

/// `log p(tok)` under the softmax of `logits`.
pub fn log_prob(logits: &[f32], tok: u32) -> f64 {
    let max = logits.iter().fold(logits[0], |m, &v| m.max(v));
    let sum: f64 = logits.iter().map(|&v| (v - max).exp() as f64).sum();
    (logits[tok as usize] - max) as f64 - sum.ln()
}

/// Running sums of the negative log-likelihood.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Nll {
    pub sum: f64,
    pub sum2: f64,
    pub count: usize,
}

impl Nll {
    pub fn add(&mut self, logits: &[f32], next: u32) {
        let nll = -log_prob(logits, next);
        self.sum += nll;
        self.sum2 += nll * nll;
        self.count += 1;
    }

    pub fn merge(&mut self, o: &Nll) {
        self.sum += o.sum;
        self.sum2 += o.sum2;
        self.count += o.count;
    }

    pub fn ppl(&self) -> f64 {
        (self.sum / self.count as f64).exp()
    }

    /// llama.cpp's "+/-": standard error of the mean NLL, times the perplexity.
    pub fn ppl_err(&self) -> f64 {
        let n = self.count as f64;
        let mean = self.sum / n;
        let var = self.sum2 / n - mean * mean;
        if var > 0.0 && self.count > 1 {
            (var / (n - 1.0)).sqrt() * self.ppl()
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_logits_give_vocab_size() {
        let mut n = Nll::default();
        for t in 0..8 {
            n.add(&[0.5; 8], t);
        }
        assert!((n.ppl() - 8.0).abs() < 1e-9);
        assert_eq!(n.ppl_err(), 0.0);
    }

    #[test]
    fn log_prob_is_shift_invariant_and_normalized() {
        let l = [1.0f32, 2.0, 3.0];
        let shifted = [101.0f32, 102.0, 103.0];
        let total: f64 = (0..3).map(|t| log_prob(&l, t).exp()).sum();
        assert!((total - 1.0).abs() < 1e-6);
        assert!((log_prob(&l, 2) - log_prob(&shifted, 2)).abs() < 1e-6);
    }

    #[test]
    fn chunks_and_scored_range_match_llama_cpp() {
        assert_eq!(scored_positions(512), 256..511); // 255 scored tokens per chunk
        assert_eq!(n_chunks(1300, 512, None), 2);
        assert_eq!(n_chunks(5000, 512, Some(4)), 4);
    }

    #[test]
    fn merge_equals_sequential() {
        let rows = [[0.1f32, 2.0, -1.0], [3.0, 0.0, 0.5], [1.0, 1.0, 1.0]];
        let (mut all, mut a, mut b) = (Nll::default(), Nll::default(), Nll::default());
        for (i, r) in rows.iter().enumerate() {
            all.add(r, i as u32);
            if i < 2 {
                a.add(r, i as u32)
            } else {
                b.add(r, i as u32)
            }
        }
        a.merge(&b);
        assert_eq!(a, all);
    }
}
