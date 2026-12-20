//! Token sampling: logit bias → penalties → greedy, or top-k → top-p → min-p → temperature →
//! seeded draw.
//!
//! Same chain, formulas and random stream as llama.cpp's default sampler (`common/sampling.cpp`
//! with `src/llama-sampler.cpp`, MIT, commit 5c28615b8): with the same seed and logits the same
//! token is drawn (`std::mt19937` + libstdc++'s `uniform_real_distribution<double>`). The
//! candidates keep llama.cpp's order (descending once a step has sorted them, vocabulary order
//! otherwise), since the draw walks them in that order. Ties in the logits are sorted by
//! token id; llama.cpp leaves their order unspecified.

/// Sampling parameters; the defaults are llama.cpp's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerParams {
    /// `0` = greedy; `< 0` keeps only the most likely token (still drawing once, as llama.cpp).
    pub temperature: f32,
    /// `<= 0` = off.
    pub top_k: i32,
    /// `>= 1` = off.
    pub top_p: f32,
    /// `<= 0` = off.
    pub min_p: f32,
    /// Fewest candidates top-p and min-p keep.
    pub min_keep: usize,
    /// [`SEED_RANDOM`] picks one from the clock.
    pub seed: u32,
    /// Tokens the penalties look back at (`0` = penalties off).
    pub penalty_last_n: usize,
    /// Repetition penalty (`1` = off): positive logits divided by it, negative ones multiplied.
    pub repeat_penalty: f32,
    /// Subtracted once per occurrence in the window (`0` = off).
    pub frequency_penalty: f32,
    /// Subtracted once if the token is in the window (`0` = off).
    pub presence_penalty: f32,
}

/// llama.cpp's `LLAMA_DEFAULT_SEED`: choose a seed at random.
pub const SEED_RANDOM: u32 = u32::MAX;

impl Default for SamplerParams {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            min_keep: 0,
            seed: SEED_RANDOM,
            penalty_last_n: 64,
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
        }
    }
}

impl SamplerParams {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            ..Self::default()
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Cand {
    id: u32,
    logit: f32,
    p: f32,
}

/// Descending logit, then ascending id.
fn by_logit(a: &Cand, b: &Cand) -> std::cmp::Ordering {
    b.logit.total_cmp(&a.logit).then(a.id.cmp(&b.id))
}

pub struct Sampler {
    params: SamplerParams,
    rng: Mt19937,
    seed: u32,
    cand: Vec<Cand>,
    sorted: bool,
    /// Added to the logits before anything else (llama.cpp's `logit_bias` sampler).
    bias: Vec<(u32, f32)>,
    /// The last `penalty_last_n` accepted tokens, oldest first.
    prev: std::collections::VecDeque<u32>,
    /// Occurrences of each token in `prev`.
    count: std::collections::HashMap<u32, u32>,
    /// Keeps the output inside a grammar (see [`crate::grammar`]).
    matcher: Option<crate::grammar::Matcher>,
}

impl Sampler {
    pub fn new(params: SamplerParams) -> Self {
        let seed = if params.seed == SEED_RANDOM {
            clock_seed()
        } else {
            params.seed
        };
        Self {
            params,
            rng: Mt19937::new(seed),
            seed,
            cand: Vec::new(),
            sorted: false,
            bias: Vec::new(),
            prev: std::collections::VecDeque::new(),
            count: std::collections::HashMap::new(),
            matcher: None,
        }
    }

    /// Restricts the generated text to a grammar. Call it after the prompt tokens were accepted:
    /// from then on every accepted token advances the grammar.
    pub fn set_constraint(&mut self, c: std::sync::Arc<crate::grammar::Constraint>) {
        self.matcher = Some(crate::grammar::Matcher::new(c));
    }

    /// Whether a grammar constrains the output.
    pub fn constrained(&self) -> bool {
        self.matcher.is_some()
    }

    /// Biases added to the logits of the given tokens (`f32::NEG_INFINITY` bans a token).
    pub fn set_logit_bias(&mut self, bias: Vec<(u32, f32)>) {
        self.bias = bias;
    }

    /// Whether [`Self::sample`] is the plain arg-max of the logits (greedy, no bias, penalties or
    /// grammar), so the largest logit's index (ties to the lower one) is the whole answer.
    pub fn is_plain_greedy(&self) -> bool {
        self.params.temperature == 0.0
            && self.bias.is_empty()
            && !self.penalties_on()
            && self.matcher.is_none()
    }

    /// When the sampler discards everything outside a bounded `top_k` right at the start (no
    /// logit bias, penalties or grammar), only those top `k` exact logits are needed from the
    /// device — avoiding full-vocabulary downloads on sampled (`temperature > 0`) steps.
    pub fn fast_top_k(&self) -> Option<usize> {
        let p = self.params;
        if p.top_k > 0
            && (p.top_k as usize) <= 256
            && self.bias.is_empty()
            && !self.penalties_on()
            && self.matcher.is_none()
        {
            Some(p.top_k as usize)
        } else {
            None
        }
    }

    fn penalties_on(&self) -> bool {
        let p = &self.params;
        p.penalty_last_n > 0
            && (p.repeat_penalty != 1.0 || p.frequency_penalty != 0.0 || p.presence_penalty != 0.0)
    }

    /// Records a token of the sequence (prompt or generated) for the penalties.
    pub fn accept(&mut self, t: u32) {
        if let Some(m) = &mut self.matcher {
            m.advance(t);
        }
        if !self.penalties_on() {
            return;
        }
        if self.prev.len() == self.params.penalty_last_n
            && let Some(old) = self.prev.pop_front()
            && let std::collections::hash_map::Entry::Occupied(mut e) = self.count.entry(old)
        {
            *e.get_mut() -= 1;
            if *e.get() == 0 {
                e.remove();
            }
        }
        self.prev.push_back(t);
        *self.count.entry(t).or_insert(0) += 1;
    }

    pub fn params(&self) -> &SamplerParams {
        &self.params
    }

    /// The seed in use (the chosen one when [`SEED_RANDOM`] was asked for).
    pub fn seed(&self) -> u32 {
        self.seed
    }

    /// Restarts the random stream from the seed and forgets the accepted tokens.
    pub fn reset(&mut self) {
        self.rng = Mt19937::new(self.seed);
        self.prev.clear();
        self.count.clear();
    }

    /// Picks the next token from the logits of the whole vocabulary.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        assert!(!logits.is_empty());
        let p = self.params;
        self.cand.clear();
        self.cand
            .extend(logits.iter().enumerate().map(|(i, &logit)| Cand {
                id: i as u32,
                logit,
                p: 0.0,
            }));
        self.sorted = false;
        // llama.cpp's logit_bias then penalties samplers; candidates are in vocabulary order here.
        for &(t, b) in &self.bias {
            if let Some(c) = self.cand.get_mut(t as usize) {
                c.logit += b;
            }
        }
        if self.penalties_on() {
            for (&t, &n) in &self.count {
                let Some(c) = self.cand.get_mut(t as usize) else {
                    continue;
                };
                if c.logit <= 0.0 {
                    c.logit *= p.repeat_penalty;
                } else {
                    c.logit /= p.repeat_penalty;
                }
                c.logit -= n as f32 * p.frequency_penalty + p.presence_penalty;
            }
        }
        if let Some(m) = &self.matcher {
            let a = m.allowed();
            for c in &mut self.cand {
                if !a.contains(c.id) {
                    c.logit = f32::NEG_INFINITY;
                }
            }
        }
        self.top_k(p.top_k);
        self.top_p(p.top_p, p.min_keep);
        self.min_p(p.min_p, p.min_keep);
        if p.temperature == 0.0 {
            // greedy: first maximum in the current order
            let mut best = 0;
            for (i, c) in self.cand.iter().enumerate().skip(1) {
                if c.logit > self.cand[best].logit {
                    best = i;
                }
            }
            return self.cand[best].id;
        }
        self.temperature(p.temperature);
        self.dist()
    }

    /// Samples directly from pre-selected `(token_id, exact_logit)` candidates (valid whenever
    /// [`Self::fast_top_k`] returns `Some(k)` and `cands` holds the top `k` logits).
    pub fn sample_candidates(&mut self, cands: &[(u32, f32)]) -> u32 {
        assert!(!cands.is_empty());
        let p = self.params;
        self.cand.clear();
        self.cand
            .extend(cands.iter().map(|&(id, logit)| Cand { id, logit, p: 0.0 }));
        self.sorted = false;
        self.top_k(p.top_k);
        self.top_p(p.top_p, p.min_keep);
        self.min_p(p.min_p, p.min_keep);
        if p.temperature == 0.0 {
            let mut best = 0;
            for (i, c) in self.cand.iter().enumerate().skip(1) {
                if c.logit > self.cand[best].logit {
                    best = i;
                }
            }
            return self.cand[best].id;
        }
        self.temperature(p.temperature);
        self.dist()
    }

    /// Full target probability distribution `(token_id, prob)` over the surviving candidates after
    /// bias, penalties, grammar, top-k, top-p, min-p and temperature (without drawing from RNG).
    pub fn distribution(&mut self, logits: &[f32]) -> Vec<(u32, f32)> {
        assert!(!logits.is_empty());
        let p = self.params;
        self.cand.clear();
        self.cand
            .extend(logits.iter().enumerate().map(|(i, &logit)| Cand {
                id: i as u32,
                logit,
                p: 0.0,
            }));
        self.sorted = false;
        for &(t, b) in &self.bias {
            if let Some(c) = self.cand.get_mut(t as usize) {
                c.logit += b;
            }
        }
        if self.penalties_on() {
            for (&t, &n) in &self.count {
                let Some(c) = self.cand.get_mut(t as usize) else {
                    continue;
                };
                if c.logit <= 0.0 {
                    c.logit *= p.repeat_penalty;
                } else {
                    c.logit /= p.repeat_penalty;
                }
                c.logit -= n as f32 * p.frequency_penalty + p.presence_penalty;
            }
        }
        if let Some(m) = &self.matcher {
            let a = m.allowed();
            for c in &mut self.cand {
                if !a.contains(c.id) {
                    c.logit = f32::NEG_INFINITY;
                }
            }
        }
        self.finish_distribution()
    }

    /// Probability distribution `(token_id, prob)` from pre-selected top-`k` `(id, logit)`
    /// candidates (without drawing from RNG).
    pub fn distribution_candidates(&mut self, cands: &[(u32, f32)]) -> Vec<(u32, f32)> {
        assert!(!cands.is_empty());
        self.cand.clear();
        self.cand
            .extend(cands.iter().map(|&(id, logit)| Cand { id, logit, p: 0.0 }));
        self.sorted = false;
        self.finish_distribution()
    }

    fn finish_distribution(&mut self) -> Vec<(u32, f32)> {
        let p = self.params;
        self.top_k(p.top_k);
        self.top_p(p.top_p, p.min_keep);
        self.min_p(p.min_p, p.min_keep);
        if p.temperature <= 0.0 {
            let mut best = 0;
            for (i, c) in self.cand.iter().enumerate().skip(1) {
                if c.logit > self.cand[best].logit {
                    best = i;
                }
            }
            return vec![(self.cand[best].id, 1.0)];
        }
        self.temperature(p.temperature);
        self.softmax();
        self.cand
            .iter()
            .filter(|c| c.p > 0.0)
            .map(|c| (c.id, c.p))
            .collect()
    }

    /// Draws one token from a normalized `(token_id, prob)` distribution using this sampler's RNG.
    pub fn draw_probs(&mut self, probs: &[(u32, f32)]) -> u32 {
        assert!(!probs.is_empty());
        let rnd = self.rng.uniform_f64();
        let sum: f64 = probs.iter().map(|&(_, pr)| pr as f64).sum();
        let target = sum * rnd;
        let mut run = 0.0f64;
        for &(id, pr) in probs {
            run += pr as f64;
            if run >= target {
                return id;
            }
        }
        probs[probs.len() - 1].0
    }

    /// Exact speculative sampling step (Leviathan et al. 2023): given target distribution `p`,
    /// optional draft distribution `q` (`None` = deterministic Dirac on `draft_id`, e.g. n-gram),
    /// and the drafted token `draft_id`:
    /// - returns `None` if `draft_id` is **accepted**;
    /// - returns `Some(correction_id)` drawn from `norm(max(0, p - q))` if **rejected**.
    pub fn speculative_accept(
        &mut self,
        p: &[(u32, f32)],
        q: Option<&[(u32, f32)]>,
        draft_id: u32,
    ) -> Option<u32> {
        let px = p
            .iter()
            .find(|&&(id, _)| id == draft_id)
            .map_or(0.0, |&(_, pr)| pr);
        let qx = match q {
            Some(qd) => qd
                .iter()
                .find(|&&(id, _)| id == draft_id)
                .map_or(0.0, |&(_, pr)| pr),
            None => 1.0,
        };
        if px > 0.0 && (qx <= 0.0 || px >= qx) {
            return None;
        }
        let u = self.rng.uniform_f64() as f32;
        if px > 0.0 && u * qx < px {
            return None;
        }
        // Rejected: sample from normalized residual `max(0, p(t) - q(t))`.
        let mut res: Vec<(u32, f32)> = Vec::with_capacity(p.len());
        let mut sum = 0.0f32;
        for &(id, pr) in p {
            let qr = match q {
                Some(qd) => qd
                    .iter()
                    .find(|&&(qid, _)| qid == id)
                    .map_or(0.0, |&(_, v)| v),
                None => {
                    if id == draft_id {
                        1.0
                    } else {
                        0.0
                    }
                }
            };
            let diff = (pr - qr).max(0.0);
            if diff > 0.0 {
                res.push((id, diff));
                sum += diff;
            }
        }
        if sum > 0.0 {
            Some(self.draw_probs(&res))
        } else {
            Some(self.draw_probs(p))
        }
    }

    fn sort_prefix(&mut self, k: usize) {
        let k = k.min(self.cand.len());
        if k == 0 {
            return;
        }
        if k < self.cand.len() {
            self.cand.select_nth_unstable_by(k - 1, by_logit);
        }
        self.cand[..k].sort_unstable_by(by_logit);
    }

    fn top_k(&mut self, k: i32) {
        if k <= 0 {
            return;
        }
        let k = (k as usize).min(self.cand.len());
        if !self.sorted {
            self.sort_prefix(k);
            self.sorted = true;
        }
        self.cand.truncate(k);
    }

    /// Probabilities of the current candidates (f32 sum, as llama.cpp's softmax).
    fn softmax(&mut self) {
        let max = self
            .cand
            .iter()
            .fold(f32::NEG_INFINITY, |m, c| m.max(c.logit));
        let mut sum = 0.0f32;
        for c in &mut self.cand {
            c.p = (c.logit - max).exp();
            sum += c.p;
        }
        for c in &mut self.cand {
            c.p /= sum;
        }
    }

    fn top_p(&mut self, top_p: f32, min_keep: usize) {
        if top_p >= 1.0 {
            return;
        }
        self.softmax();
        if !self.sorted {
            // llama.cpp sorts a 256 prefix and widens to all when the mass is not reached;
            // the resulting order is the same as a full descending sort.
            self.sort_prefix(256.min(self.cand.len()));
            let mut cum = 0.0f32;
            let reached = self.cand[..256.min(self.cand.len())]
                .iter()
                .enumerate()
                .any(|(i, c)| {
                    cum += c.p;
                    cum >= top_p && i + 1 >= min_keep
                });
            if !reached {
                self.sort_prefix(self.cand.len());
            }
            self.sorted = true;
        }
        let mut cum = 0.0f32;
        let mut last = self.cand.len();
        for (i, c) in self.cand.iter().enumerate() {
            cum += c.p;
            if cum >= top_p && i + 1 >= min_keep {
                last = i + 1;
                break;
            }
        }
        self.cand.truncate(last);
    }

    fn min_p(&mut self, min_p: f32, min_keep: usize) {
        if min_p <= 0.0 || self.cand.is_empty() {
            return;
        }
        if !self.sorted {
            let max = self.cand.iter().fold(-f32::MAX, |m, c| m.max(c.logit));
            let min_logit = max + min_p.ln();
            let kept = self.cand.iter().filter(|c| c.logit >= min_logit).count();
            if kept > 0 && kept >= min_keep {
                self.cand.retain(|c| c.logit >= min_logit);
                return;
            }
            self.sort_prefix(self.cand.len());
            self.sorted = true;
        }
        let min_logit = self.cand[0].logit + min_p.ln();
        let mut i = 1;
        while i < self.cand.len() {
            if self.cand[i].logit < min_logit && i >= min_keep {
                break;
            }
            i += 1;
        }
        self.cand.truncate(i);
    }

    fn temperature(&mut self, t: f32) {
        if t <= 0.0 {
            // only the first maximum survives
            let mut best = 0;
            for i in 1..self.cand.len() {
                if self.cand[i].logit > self.cand[best].logit {
                    self.cand[best].logit = f32::NEG_INFINITY;
                    best = i;
                } else {
                    self.cand[i].logit = f32::NEG_INFINITY;
                }
            }
            return;
        }
        for c in &mut self.cand {
            c.logit /= t;
        }
    }

    /// llama.cpp's `llama_sampler_dist_apply`: one uniform draw, cumulative walk.
    fn dist(&mut self) -> u32 {
        let rnd = self.rng.uniform_f64();
        if self.cand.len() == 1 {
            return self.cand[0].id;
        }
        let max = self
            .cand
            .iter()
            .fold(self.cand[0].logit, |m, c| m.max(c.logit));
        let mut sum = 0.0f64;
        for c in &mut self.cand {
            c.p = (c.logit - max).exp();
            sum += c.p as f64;
        }
        let target = sum * rnd;
        let mut run = 0.0f64;
        for c in &self.cand {
            run += c.p as f64;
            if run >= target {
                return c.id;
            }
        }
        self.cand[self.cand.len() - 1].id
    }
}

fn clock_seed() -> u32 {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    (t ^ (t >> 32) ^ (t >> 64)) as u32
}

/// The 32-bit Mersenne Twister of `std::mt19937`.
#[derive(Clone)]
pub struct Mt19937 {
    mt: [u32; 624],
    idx: usize,
}

impl Mt19937 {
    pub fn new(seed: u32) -> Self {
        let mut mt = [0u32; 624];
        mt[0] = seed;
        for i in 1..624 {
            mt[i] = 1812433253u32
                .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        Self { mt, idx: 624 }
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.idx >= 624 {
            for i in 0..624 {
                let y = (self.mt[i] & 0x8000_0000) | (self.mt[(i + 1) % 624] & 0x7fff_ffff);
                let mut v = self.mt[(i + 397) % 624] ^ (y >> 1);
                if y & 1 != 0 {
                    v ^= 0x9908_b0df;
                }
                self.mt[i] = v;
            }
            self.idx = 0;
        }
        let mut y = self.mt[self.idx];
        self.idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// libstdc++'s `generate_canonical<double, 53>`: two draws, `(a + b·2³²) / 2⁶⁴`, below 1.
    pub fn uniform_f64(&mut self) -> f64 {
        let a = self.next_u32() as f64;
        let b = self.next_u32() as f64;
        let r = (a + b * 4294967296.0) / 18446744073709551616.0;
        if r >= 1.0 {
            1.0 - f64::EPSILON / 2.0
        } else {
            r
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mt19937_reference_value() {
        // C++ standard [rand.predef]: the 10000th output of a default-constructed mt19937
        let mut r = Mt19937::new(5489);
        let mut v = 0;
        for _ in 0..10000 {
            v = r.next_u32();
        }
        assert_eq!(v, 4123659995);
    }

    #[test]
    fn greedy_takes_first_maximum() {
        let mut s = Sampler::new(SamplerParams::greedy());
        assert_eq!(s.sample(&[0.0, 3.0, 1.0, 3.0]), 1);
    }

    /// `is_plain_greedy` is exactly when the answer is the first maximum of the logits.
    #[test]
    fn plain_greedy_is_the_arg_max() {
        let mut s = Sampler::new(SamplerParams::greedy());
        assert!(s.is_plain_greedy());
        let mut x = 7u32;
        for _ in 0..50 {
            let l: Vec<f32> = (0..64)
                .map(|_| {
                    x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                    (x >> 28) as f32 // few distinct values: many ties
                })
                .collect();
            let first_max = l
                .iter()
                .enumerate()
                .fold(0, |b, (i, &v)| if v > l[b] { i } else { b });
            assert_eq!(s.sample(&l) as usize, first_max);
        }
        s.set_logit_bias(vec![(1, 1.0)]);
        assert!(!s.is_plain_greedy());
        let hot = Sampler::new(SamplerParams {
            temperature: 0.8,
            ..SamplerParams::greedy()
        });
        assert!(!hot.is_plain_greedy());
        let pen = Sampler::new(SamplerParams {
            penalty_last_n: 8,
            repeat_penalty: 1.1,
            ..SamplerParams::greedy()
        });
        assert!(!pen.is_plain_greedy());
    }

    #[test]
    fn filters_keep_expected_sets() {
        let logits = [2.0f32, 1.0, 0.0, -1.0, -5.0];
        let mut s = Sampler::new(SamplerParams {
            top_k: 2,
            top_p: 1.0,
            min_p: 0.0,
            seed: 1,
            ..SamplerParams::default()
        });
        for _ in 0..100 {
            assert!(s.sample(&logits) <= 1);
        }
        // min_p 0.2: keeps logits >= 2 + ln 0.2 ≈ 0.39 → tokens 0 and 1
        let mut s = Sampler::new(SamplerParams {
            top_k: 0,
            top_p: 1.0,
            min_p: 0.2,
            seed: 2,
            ..SamplerParams::default()
        });
        for _ in 0..100 {
            assert!(s.sample(&logits) <= 1);
        }
        // top_p 0.5: p(0) = 0.64 alone reaches it
        let mut s = Sampler::new(SamplerParams {
            top_k: 0,
            top_p: 0.5,
            min_p: 0.0,
            seed: 3,
            ..SamplerParams::default()
        });
        for _ in 0..100 {
            assert_eq!(s.sample(&logits), 0);
        }
    }

    #[test]
    fn bias_and_penalties_follow_llama_cpp() {
        let logits = [2.0f32, 1.9, -1.0, 0.5];
        let mut s = Sampler::new(SamplerParams::greedy());
        s.set_logit_bias(vec![(0, f32::NEG_INFINITY)]);
        assert_eq!(s.sample(&logits), 1);
        // repeat 2: token 0 → 1.0, token 1 → 0.95; token 3 stays 0.5
        let mut s = Sampler::new(SamplerParams {
            repeat_penalty: 2.0,
            ..SamplerParams::greedy()
        });
        s.accept(0);
        assert_eq!(s.sample(&logits), 1); // 1.0 vs 1.9
        s.accept(1);
        assert_eq!(s.sample(&logits), 0); // 1.0 vs 0.95
        // frequency 0.3 + presence 0.4: two 0s → 2 - 0.6 - 0.4 = 1.0 < 1.9
        let mut s = Sampler::new(SamplerParams {
            frequency_penalty: 0.3,
            presence_penalty: 0.4,
            penalty_last_n: 2,
            ..SamplerParams::greedy()
        });
        s.accept(0);
        s.accept(0);
        assert_eq!(s.sample(&logits), 1);
        // the window of 2 forgets the 0s
        s.accept(2);
        s.accept(2);
        assert_eq!(s.sample(&logits), 0);
        // negative logits are multiplied: -1 × 2 = -2
        let mut s = Sampler::new(SamplerParams {
            repeat_penalty: 2.0,
            ..SamplerParams::greedy()
        });
        s.accept(2);
        assert_eq!(s.sample(&[-1.5, -1.9, -1.0]), 0);
    }

    #[test]
    fn draw_follows_distribution_and_seed() {
        let logits = [0.0f32, (3.0f32).ln()]; // p = 1/4, 3/4
        let params = SamplerParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            min_keep: 0,
            seed: 42,
            ..SamplerParams::default()
        };
        let mut s = Sampler::new(params);
        let a: Vec<u32> = (0..4000).map(|_| s.sample(&logits)).collect();
        let ones = a.iter().filter(|&&t| t == 1).count() as f64 / 4000.0;
        assert!((ones - 0.75).abs() < 0.03, "{ones}");
        s.reset();
        let b: Vec<u32> = (0..4000).map(|_| s.sample(&logits)).collect();
        assert_eq!(a, b);
    }

    #[test]
    fn sample_candidates_matches_full_sample_when_fast_top_k() {
        let logits = [0.2f32, 3.1, -1.0, 2.7, 2.9, 0.5, 1.8, -0.4, 2.2, 1.1];
        let params = SamplerParams {
            temperature: 0.7,
            top_k: 4,
            top_p: 0.95,
            min_p: 0.0,
            min_keep: 0,
            seed: 123,
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            ..SamplerParams::default()
        };
        let mut s_full = Sampler::new(params);
        let mut s_fast = Sampler::new(params);
        assert_eq!(s_fast.fast_top_k(), Some(4));
        let mut cands: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect();
        cands.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        cands.truncate(4);
        for _ in 0..500 {
            assert_eq!(s_full.sample(&logits), s_fast.sample_candidates(&cands));
        }
    }

    #[test]
    fn speculative_accept_preserves_target_distribution_exactly() {
        let p = vec![(0u32, 0.50f32), (1, 0.30), (2, 0.15), (3, 0.05)];
        let q = vec![(0u32, 0.25f32), (1, 0.45), (2, 0.20), (3, 0.10)];
        let mut s = Sampler::new(SamplerParams {
            temperature: 1.0,
            seed: 777,
            ..SamplerParams::default()
        });
        let n = 40_000usize;
        let mut counts = [0usize; 4];
        for _ in 0..n {
            let x = s.draw_probs(&q);
            let out = s.speculative_accept(&p, Some(&q), x).unwrap_or(x);
            counts[out as usize] += 1;
        }
        for &(id, target_p) in &p {
            let emp = counts[id as usize] as f64 / n as f64;
            assert!(
                (emp - target_p as f64).abs() < 0.015,
                "token {id}: emp={emp:.4} vs target={target_p:.4}"
            );
        }
        // Also check deterministic Dirac draft (`q = None`, e.g. n-gram).
        let mut counts_d = [0usize; 4];
        for _ in 0..n {
            let out = s.speculative_accept(&p, None, 1).unwrap_or(1);
            counts_d[out as usize] += 1;
        }
        for &(id, target_p) in &p {
            let emp = counts_d[id as usize] as f64 / n as f64;
            assert!(
                (emp - target_p as f64).abs() < 0.015,
                "dirac token {id}: emp={emp:.4} vs target={target_p:.4}"
            );
        }
    }
}
