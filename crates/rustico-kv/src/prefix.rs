//! Prefix cache, L1 tier (RAM): blocks of tokens chained by hash, evicted LRU under a byte budget.
//!
//! A prompt is cut into blocks of [`PrefixCache::block_tokens`] tokens. The key of block `i` is a
//! hash of the key of block `i-1` and of the tokens of block `i`, so a key identifies the whole
//! prefix up to the end of the block. An entry holds the block's payload (`P`: the KV rows) and,
//! at some blocks, a checkpoint (`C`: the recurrent states at the end of the block).
//!
//! The model is hybrid: the KV rows of any prefix can be reused, but the DeltaNet states exist
//! only where a checkpoint was taken. [`PrefixCache::lookup`] therefore returns the longest
//! chain of blocks that ends on a block with a checkpoint.
//!
//! Eviction takes the least recently used entry that has no cached successor, so a chain is
//! never broken in the middle. Entries store their tokens: a hash collision is detected, not
//! trusted.

use std::collections::{BTreeMap, HashMap};

/// Seed of the first block's hash (changes when the layout of the cached data does).
pub const CHAIN_SEED: u64 = 0x5275_7374_6963_6f01;

/// Hash of a block of tokens that follows the prefix whose key is `parent`.
pub fn block_key(parent: u64, tokens: &[u32]) -> u64 {
    // FNV-1a over the bytes, then a final avalanche (splitmix64) so near keys spread.
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ parent.rotate_left(17);
    h = h.wrapping_mul(0x0000_0100_0000_01b3);
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    let mut z = h.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Keys of the full blocks of `tokens` (`tokens.len() / block` of them).
pub fn chain_keys(tokens: &[u32], block: usize) -> Vec<u64> {
    let mut parent = CHAIN_SEED;
    tokens
        .chunks_exact(block)
        .map(|b| {
            parent = block_key(parent, b);
            parent
        })
        .collect()
}

struct Entry<P, C> {
    parent: Option<u64>,
    tokens: Vec<u32>,
    payload: P,
    payload_bytes: usize,
    checkpoint: Option<(C, usize)>,
    /// Cached blocks that follow this one.
    children: usize,
    tick: u64,
}

impl<P, C> Entry<P, C> {
    fn bytes(&self) -> usize {
        self.payload_bytes + self.checkpoint.as_ref().map_or(0, |c| c.1)
    }
}

/// Counters of the tier, for the metrics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefixStats {
    pub lookups: u64,
    /// Lookups that found at least one block.
    pub hits: u64,
    /// Tokens asked for (full blocks only) and tokens served from the cache.
    pub tokens_asked: u64,
    pub tokens_hit: u64,
    pub inserted_blocks: u64,
    pub evicted_blocks: u64,
}

impl PrefixStats {
    /// Share of the asked tokens served from the cache.
    pub fn token_hit_rate(&self) -> f64 {
        if self.tokens_asked == 0 {
            0.0
        } else {
            self.tokens_hit as f64 / self.tokens_asked as f64
        }
    }
}

/// What [`PrefixCache::lookup`] found: the blocks to restore, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Match {
    /// Keys of the blocks (see [`PrefixCache::payload`], [`PrefixCache::checkpoint`]).
    pub keys: Vec<u64>,
    /// Tokens covered (`keys.len() · block_tokens`).
    pub tokens: usize,
}

/// A byte-budgeted LRU cache of prefix blocks.
pub struct PrefixCache<P, C> {
    block: usize,
    budget: usize,
    used: usize,
    entries: HashMap<u64, Entry<P, C>>,
    /// Recency: tick → key. The smallest tick is the least recently used.
    lru: BTreeMap<u64, u64>,
    clock: u64,
    stats: PrefixStats,
}

impl<P, C> PrefixCache<P, C> {
    /// A cache of blocks of `block_tokens` tokens holding at most `budget_bytes`.
    pub fn new(block_tokens: usize, budget_bytes: usize) -> Self {
        assert!(block_tokens > 0, "a block has at least one token");
        Self {
            block: block_tokens,
            budget: budget_bytes,
            used: 0,
            entries: HashMap::new(),
            lru: BTreeMap::new(),
            clock: 0,
            stats: PrefixStats::default(),
        }
    }

    pub fn block_tokens(&self) -> usize {
        self.block
    }

    pub fn budget(&self) -> usize {
        self.budget
    }

    pub fn used_bytes(&self) -> usize {
        self.used
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn stats(&self) -> PrefixStats {
        self.stats
    }

    /// Changes the budget; evicts at once what no longer fits.
    pub fn set_budget(&mut self, budget_bytes: usize) {
        self.budget = budget_bytes;
        self.evict_to(budget_bytes);
    }

    pub fn payload(&self, key: u64) -> Option<&P> {
        self.entries.get(&key).map(|e| &e.payload)
    }

    pub fn checkpoint(&self, key: u64) -> Option<&C> {
        self.entries
            .get(&key)
            .and_then(|e| e.checkpoint.as_ref().map(|c| &c.0))
    }

    pub fn contains(&self, key: u64) -> bool {
        self.entries.contains_key(&key)
    }

    /// The longest cached prefix of `tokens` that ends on a block with a checkpoint (every
    /// prefix is acceptable with `need_checkpoint == false`, for a model without recurrent
    /// state). Blocks of the match become the most recently used. Counts as one lookup.
    pub fn lookup(&mut self, tokens: &[u32], need_checkpoint: bool) -> Option<Match> {
        let full = tokens.len() / self.block;
        self.stats.lookups += 1;
        self.stats.tokens_asked += (full * self.block) as u64;
        let mut chain = Vec::new();
        let mut parent = CHAIN_SEED;
        let mut best = 0;
        for b in tokens.chunks_exact(self.block) {
            let key = block_key(parent, b);
            match self.entries.get(&key) {
                Some(e)
                    if e.tokens == b
                        && e.parent == (if chain.is_empty() { None } else { Some(parent) }) =>
                {
                    chain.push(key);
                    if !need_checkpoint || e.checkpoint.is_some() {
                        best = chain.len();
                    }
                    parent = key;
                }
                _ => break,
            }
        }
        if best == 0 {
            return None;
        }
        chain.truncate(best);
        for &k in &chain {
            self.touch(k);
        }
        let tokens = best * self.block;
        self.stats.hits += 1;
        self.stats.tokens_hit += tokens as u64;
        Some(Match {
            keys: chain,
            tokens,
        })
    }

    /// Adds block `block_tokens` of a prefix whose previous block has key `parent` (`None` for
    /// the first block); returns its key. `payload_bytes` / `checkpoint` bytes count against the
    /// budget. Refused (`None`) when the parent is not cached (the chain would have a hole), or
    /// when the block alone exceeds the budget. A block already present only gains a checkpoint
    /// it did not have.
    pub fn insert(
        &mut self,
        parent: Option<u64>,
        block_tokens: &[u32],
        payload: P,
        payload_bytes: usize,
        checkpoint: Option<(C, usize)>,
    ) -> Option<u64> {
        assert_eq!(block_tokens.len(), self.block, "a full block");
        if let Some(p) = parent
            && !self.entries.contains_key(&p)
        {
            return None;
        }
        let key = block_key(parent.unwrap_or(CHAIN_SEED), block_tokens);
        if let Some(e) = self.entries.get(&key) {
            if e.tokens != block_tokens {
                return None; // hash collision: keep the older block
            }
            let gain = match (&e.checkpoint, &checkpoint) {
                (None, Some(c)) => c.1,
                _ => 0,
            };
            if gain > 0 {
                if self.used + gain > self.budget && !self.make_room(gain, Some(key)) {
                    return Some(key);
                }
                let e = self.entries.get_mut(&key).expect("present");
                e.checkpoint = checkpoint;
                self.used += gain;
            }
            self.touch(key);
            return Some(key);
        }
        let bytes = payload_bytes + checkpoint.as_ref().map_or(0, |c| c.1);
        if bytes > self.budget || !self.make_room(bytes, parent) {
            return None;
        }
        self.clock += 1;
        if let Some(p) = parent {
            self.entries.get_mut(&p).expect("checked").children += 1;
        }
        self.entries.insert(
            key,
            Entry {
                parent,
                tokens: block_tokens.to_vec(),
                payload,
                payload_bytes,
                checkpoint,
                children: 0,
                tick: self.clock,
            },
        );
        self.lru.insert(self.clock, key);
        self.used += bytes;
        self.stats.inserted_blocks += 1;
        Some(key)
    }

    /// Drops everything.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
        self.used = 0;
    }

    fn touch(&mut self, key: u64) {
        self.clock += 1;
        if let Some(e) = self.entries.get_mut(&key) {
            self.lru.remove(&e.tick);
            e.tick = self.clock;
            self.lru.insert(self.clock, key);
        }
    }

    /// Evicts until `extra` more bytes fit, never taking `keep` or an ancestor of it (the
    /// chain being extended). False if that cannot be done.
    fn make_room(&mut self, extra: usize, keep: Option<u64>) -> bool {
        let mut protected = Vec::new();
        let mut k = keep;
        while let Some(key) = k {
            protected.push(key);
            k = self.entries.get(&key).and_then(|e| e.parent);
        }
        while self.used + extra > self.budget {
            let victim = self
                .lru
                .values()
                .copied()
                .find(|k| self.entries[k].children == 0 && !protected.contains(k));
            match victim {
                Some(v) => self.remove(v),
                None => return false,
            }
        }
        true
    }

    fn evict_to(&mut self, target: usize) {
        while self.used > target {
            let victim = self
                .lru
                .values()
                .copied()
                .find(|k| self.entries[k].children == 0);
            match victim {
                Some(v) => self.remove(v),
                None => break,
            }
        }
    }

    fn remove(&mut self, key: u64) {
        let e = self.entries.remove(&key).expect("present");
        self.lru.remove(&e.tick);
        self.used -= e.bytes();
        if let Some(p) = e.parent
            && let Some(pe) = self.entries.get_mut(&p)
        {
            pe.children -= 1;
        }
        self.stats.evicted_blocks += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Cache = PrefixCache<&'static str, u32>;

    fn toks(from: u32, n: usize) -> Vec<u32> {
        (from..from + n as u32).collect()
    }

    /// Inserts the full blocks of `t`; a checkpoint at every `every`-th block.
    fn fill(c: &mut Cache, t: &[u32], every: usize, bytes: usize) {
        let mut parent = None;
        for (i, b) in t.chunks_exact(c.block_tokens()).enumerate() {
            let cp = ((i + 1) % every == 0).then_some((i as u32, bytes));
            parent = c.insert(parent, b, "kv", bytes, cp);
            assert!(parent.is_some());
        }
    }

    #[test]
    fn chain_keys_match_insert_keys_and_depend_on_the_prefix() {
        let t = toks(0, 12);
        let keys = chain_keys(&t, 4);
        assert_eq!(keys.len(), 3);
        let mut c = Cache::new(4, 1 << 20);
        fill(&mut c, &t, 1, 8);
        assert!(keys.iter().all(|&k| c.contains(k)));
        // Same last block after another prefix: another key.
        let mut u = t.clone();
        u[0] = 99;
        assert_ne!(chain_keys(&u, 4)[2], keys[2]);
    }

    #[test]
    fn lookup_returns_the_longest_cached_prefix() {
        let mut c = Cache::new(4, 1 << 20);
        fill(&mut c, &toks(0, 12), 1, 8);
        let mut q = toks(0, 8);
        q.extend([500, 501, 502, 503, 504]);
        let m = c.lookup(&q, true).expect("two blocks");
        assert_eq!(m.tokens, 8);
        assert_eq!(m.keys.len(), 2);
        assert!(c.lookup(&toks(100, 8), true).is_none());
        // Less than a block: nothing to find.
        assert!(c.lookup(&toks(0, 3), true).is_none());
    }

    #[test]
    fn reuse_stops_at_the_last_checkpoint() {
        let mut c = Cache::new(4, 1 << 20);
        // 5 blocks, checkpoints after the 2nd and 4th.
        fill(&mut c, &toks(0, 20), 2, 8);
        let m = c.lookup(&toks(0, 20), true).unwrap();
        assert_eq!(m.tokens, 16);
        assert!(c.checkpoint(*m.keys.last().unwrap()).is_some());
        // The same prompt cut after block 3: back to block 2.
        assert_eq!(c.lookup(&toks(0, 12), true).unwrap().tokens, 8);
        // Without recurrent state any block will do.
        assert_eq!(c.lookup(&toks(0, 12), false).unwrap().tokens, 12);
        // No checkpoint before block 2: nothing.
        assert!(c.lookup(&toks(0, 4), true).is_none());
    }

    #[test]
    fn insert_needs_the_parent() {
        let mut c = Cache::new(4, 1 << 20);
        let ghost = block_key(CHAIN_SEED, &toks(0, 4));
        assert!(c.insert(Some(ghost), &toks(4, 4), "kv", 8, None).is_none());
        assert!(c.is_empty());
    }

    #[test]
    fn evicts_least_recently_used_leaf_within_the_budget() {
        // Three chains of one block, 10 bytes each, room for two.
        let mut c = Cache::new(4, 20);
        for i in 0..2u32 {
            fill(&mut c, &toks(i * 100, 4), 1, 5); // 5 payload + 5 checkpoint
        }
        assert_eq!(c.used_bytes(), 20);
        // Touch the first so the second is the oldest.
        assert!(c.lookup(&toks(0, 4), true).is_some());
        fill(&mut c, &toks(200, 4), 1, 5);
        assert_eq!(c.len(), 2);
        assert!(c.lookup(&toks(0, 4), true).is_some());
        assert!(c.lookup(&toks(100, 4), true).is_none());
        assert!(c.lookup(&toks(200, 4), true).is_some());
        assert!(c.used_bytes() <= c.budget());
        assert_eq!(c.stats().evicted_blocks, 1);
    }

    #[test]
    fn never_evicts_in_the_middle_of_a_chain() {
        let mut c = Cache::new(4, 30);
        fill(&mut c, &toks(0, 12), 3, 5); // blocks 5, 5, 10 = 20 bytes
        // A new chain needs room: the leaf of the old one goes first, never its first block
        // while later ones live.
        fill(&mut c, &toks(100, 8), 1, 5); // 10 + 10 → over budget
        let m = c.lookup(&toks(0, 12), false);
        if let Some(m) = &m {
            assert!(m.tokens <= 12);
        }
        assert!(c.used_bytes() <= 30);
        // Every cached block has its parent cached.
        for e in c.entries.values() {
            if let Some(p) = e.parent {
                assert!(c.entries.contains_key(&p));
            }
        }
    }

    #[test]
    fn block_larger_than_budget_is_refused() {
        let mut c = Cache::new(4, 4);
        assert!(c.insert(None, &toks(0, 4), "kv", 100, None).is_none());
        assert!(c.is_empty());
    }

    #[test]
    fn a_checkpoint_can_be_added_later() {
        let mut c = Cache::new(4, 1 << 20);
        let k = c.insert(None, &toks(0, 4), "kv", 8, None).unwrap();
        assert!(c.lookup(&toks(0, 4), true).is_none());
        assert_eq!(c.insert(None, &toks(0, 4), "kv", 8, Some((7, 16))), Some(k));
        assert_eq!(c.used_bytes(), 8 + 16);
        assert_eq!(c.checkpoint(k), Some(&7));
        assert!(c.lookup(&toks(0, 4), true).is_some());
    }

    #[test]
    fn shrinking_the_budget_evicts() {
        let mut c = Cache::new(4, 1 << 20);
        fill(&mut c, &toks(0, 16), 1, 10);
        c.set_budget(40);
        assert!(c.used_bytes() <= 40);
        // The first blocks survive: leaves go first.
        assert!(c.lookup(&toks(0, 4), true).is_some());
    }

    #[test]
    fn hit_rate_counts_tokens() {
        let mut c = Cache::new(4, 1 << 20);
        fill(&mut c, &toks(0, 8), 1, 4);
        c.lookup(&toks(0, 8), true); // 8 of 8
        c.lookup(&toks(100, 8), true); // 0 of 8
        let s = c.stats();
        assert_eq!(
            (s.lookups, s.hits, s.tokens_asked, s.tokens_hit),
            (2, 1, 16, 8)
        );
        assert!((s.token_hit_rate() - 0.5).abs() < 1e-9);
    }
}
