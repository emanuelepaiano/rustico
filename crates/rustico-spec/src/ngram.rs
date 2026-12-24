//! N-gram cache: for a context of the last `n` tokens (1 ≤ n ≤ `n_max`), the tokens that
//! followed it and how often. Used to draft continuations without a draft model (lookup
//! decoding); the drafts are verified by the model, so a wrong guess only costs the check.
//!
//! Three caches are combined by [`NgramSet`], longest-context first within each:
//! - **context**: the current request's prompt and output (RAM, reset per request): code and
//!   documents repeat themselves;
//! - **dynamic**: every finished request (RAM, persisted periodically to disk);
//! - **static**: built offline from a corpus (`rustico ngram-build`), read-only, from disk.
//!
//! Keys are 64-bit hashes of the context (a collision only produces a bad draft, which the
//! verification rejects). The file format is versioned and checksummed.

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::Path;

/// Candidate continuations kept per context.
const MAX_CANDIDATES: usize = 4;

const MAGIC: &[u8; 4] = b"RKNG";
const VERSION: u32 = 1;

fn fnv(mut h: u64, data: &[u8]) -> u64 {
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Key of the context `ctx` (its length is part of it: `[a]` and `[a, a]` differ).
fn key(ctx: &[u32]) -> u64 {
    let mut h = fnv(0xcbf2_9ce4_8422_2325, &(ctx.len() as u64).to_le_bytes());
    for t in ctx {
        h = fnv(h, &t.to_le_bytes());
    }
    h
}

/// Prompt-lookup drafting: finds the most recent occurrence of the longest suffix of `ctx` of
/// length `n` in `[min_n..=max_n]` within the trailing `window` tokens of `ctx`, and returns up
/// to `max_draft` following tokens. Requires `min_n >= 2` to avoid noisy single-token matches.
pub fn prompt_lookup(
    ctx: &[u32],
    max_draft: usize,
    min_n: usize,
    max_n: usize,
    window: usize,
) -> Vec<u32> {
    prompt_lookup_matched(ctx, max_draft, min_n, max_n, window, max_n).0
}

/// [`prompt_lookup`], and how many tokens before the draft match the end of `ctx` (counted up to
/// `count`, which may exceed `max_n`): the longer the match, the surer the draft.
pub fn prompt_lookup_matched(
    ctx: &[u32],
    max_draft: usize,
    min_n: usize,
    max_n: usize,
    window: usize,
    count: usize,
) -> (Vec<u32>, usize) {
    let min_n = min_n.max(2);
    let max_n = max_n.max(min_n);
    if max_draft == 0 || ctx.len() <= min_n {
        return (Vec::new(), 0);
    }
    let start = ctx.len().saturating_sub(window.max(max_n + 1));
    let hay = &ctx[start..];
    let hi = max_n.min(hay.len().saturating_sub(1));
    for n in (min_n..=hi).rev() {
        let needle = &hay[hay.len() - n..];
        let last_tok = needle[n - 1];
        // Search backwards so the most recent matching context wins.
        let limit = hay.len() - n;
        for pos in (0..limit).rev() {
            if hay[pos + n - 1] == last_tok && &hay[pos..pos + n] == needle {
                let avail = limit - pos;
                let take = avail.min(max_draft);
                let ends = hay[..pos + n].iter().rev().zip(hay.iter().rev());
                let matched = ends.take(count.max(n)).take_while(|(a, b)| a == b).count();
                return (hay[pos + n..pos + n + take].to_vec(), matched);
            }
        }
    }
    (Vec::new(), 0)
}

/// Counters of lookups, for the hit-rate metrics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NgramStats {
    pub lookups: u64,
    /// Lookups that produced at least one draft token.
    pub hits: u64,
    pub drafted_tokens: u64,
}

impl NgramStats {
    pub fn hit_rate(&self) -> f64 {
        if self.lookups == 0 {
            0.0
        } else {
            self.hits as f64 / self.lookups as f64
        }
    }
}

/// One cache: context hash → continuations `(token, count)`, most frequent first.
#[derive(Clone, Debug)]
pub struct NgramCache {
    n_max: usize,
    map: HashMap<u64, Vec<(u32, u32)>>,
}

impl NgramCache {
    /// A cache of contexts of 1 to `n_max` tokens.
    pub fn new(n_max: usize) -> Self {
        assert!(n_max >= 1, "contexts have at least one token");
        Self {
            n_max,
            map: HashMap::new(),
        }
    }

    pub fn n_max(&self) -> usize {
        self.n_max
    }

    /// Contexts held.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn clear(&mut self) {
        self.map.clear();
    }

    fn bump(&mut self, ctx: &[u32], next: u32, by: u32) {
        let c = self.map.entry(key(ctx)).or_default();
        if let Some(e) = c.iter_mut().find(|e| e.0 == next) {
            e.1 = e.1.saturating_add(by);
        } else if c.len() < MAX_CANDIDATES {
            c.push((next, by));
        } else {
            // Full: the least frequent candidate makes room if this one is no rarer.
            let last = c.len() - 1;
            if by >= c[last].1 {
                c[last] = (next, by);
            }
        }
        c.sort_by_key(|e| std::cmp::Reverse(e.1));
    }

    /// Learns from `tokens[from..]`, each token with the (up to `n_max`) tokens before it as
    /// contexts. Pass `from = 0` for a whole text, or the old length to add what was appended.
    pub fn observe(&mut self, tokens: &[u32], from: usize) {
        for i in from.max(1)..tokens.len() {
            for n in 1..=self.n_max.min(i) {
                self.bump(&tokens[i - n..i], tokens[i], 1);
            }
        }
    }

    /// The continuations of the longest known suffix of `ctx` (at most `n_max` tokens long).
    pub fn candidates(&self, ctx: &[u32]) -> Option<&[(u32, u32)]> {
        (1..=self.n_max.min(ctx.len()))
            .rev()
            .find_map(|n| self.map.get(&key(&ctx[ctx.len() - n..])))
            .map(Vec::as_slice)
    }

    /// Up to `max` tokens that probably follow `ctx`: the most frequent continuation of the
    /// longest known suffix, extended step by step while it was seen at least `min_count`
    /// times and is at least half of the occurrences of its context.
    pub fn draft(&self, ctx: &[u32], max: usize, min_count: u32) -> Vec<u32> {
        let mut work = ctx[ctx.len().saturating_sub(self.n_max)..].to_vec();
        let mut out = Vec::new();
        while out.len() < max {
            let Some(c) = self.candidates(&work) else {
                break;
            };
            let total: u32 = c.iter().map(|e| e.1).sum();
            let (tok, n) = c[0];
            if n < min_count || 2 * n < total {
                break;
            }
            out.push(tok);
            work.push(tok);
            if work.len() > self.n_max {
                work.remove(0);
            }
        }
        out
    }

    /// Keeps the `max_entries` contexts with the most occurrences (a size bound for the dynamic
    /// cache and the static one).
    pub fn trim(&mut self, max_entries: usize) {
        if self.map.len() <= max_entries {
            return;
        }
        let mut by_total: Vec<(u32, u64)> = self
            .map
            .iter()
            .map(|(&k, c)| (c.iter().map(|e| e.1).sum::<u32>(), k))
            .collect();
        by_total.sort_unstable_by(|a, b| b.cmp(a));
        let keep: std::collections::HashSet<u64> =
            by_total[..max_entries].iter().map(|e| e.1).collect();
        self.map.retain(|k, _| keep.contains(k));
    }

    /// Drops the continuations seen fewer than `min_count` times (and the contexts left empty).
    pub fn prune_rare(&mut self, min_count: u32) {
        self.map.retain(|_, c| {
            c.retain(|e| e.1 >= min_count);
            !c.is_empty()
        });
    }

    /// Adds the counts of `other`.
    pub fn merge(&mut self, other: &NgramCache) {
        for (&k, cands) in &other.map {
            let c = self.map.entry(k).or_default();
            for &(t, n) in cands {
                match c.iter_mut().find(|e| e.0 == t) {
                    Some(e) => e.1 = e.1.saturating_add(n),
                    None => c.push((t, n)),
                }
            }
            c.sort_by_key(|e| std::cmp::Reverse(e.1));
            c.truncate(MAX_CANDIDATES);
        }
    }

    /// Writes the cache to `path` (atomically). `tag` identifies the tokenizer/model the token
    /// ids belong to.
    pub fn save(&self, path: &Path, tag: u64) -> io::Result<()> {
        let mut out = Vec::with_capacity(32 + self.map.len() * 24);
        out.extend(MAGIC);
        out.extend(VERSION.to_le_bytes());
        out.extend(tag.to_le_bytes());
        out.extend((self.n_max as u32).to_le_bytes());
        out.extend((self.map.len() as u64).to_le_bytes());
        // Sorted: the same cache always gives the same file.
        let mut keys: Vec<&u64> = self.map.keys().collect();
        keys.sort_unstable();
        for k in keys {
            let c = &self.map[k];
            out.extend(k.to_le_bytes());
            out.push(c.len() as u8);
            for &(t, n) in c {
                out.extend(t.to_le_bytes());
                out.extend(n.to_le_bytes());
            }
        }
        let sum = fnv(0xcbf2_9ce4_8422_2325, &out);
        out.extend(sum.to_le_bytes());
        if let Some(d) = path.parent() {
            fs::create_dir_all(d)?;
        }
        let tmp = path.with_extension("tmp");
        fs::write(&tmp, &out)?;
        fs::rename(&tmp, path)
    }

    /// Reads a file written by [`Self::save`] for the same `tag`; `None` if it is missing,
    /// damaged, of another version or for another tokenizer.
    pub fn load(path: &Path, tag: u64) -> Option<Self> {
        let data = fs::read(path).ok()?;
        let (body, sum) = data.split_last_chunk::<8>()?;
        if u64::from_le_bytes(*sum) != fnv(0xcbf2_9ce4_8422_2325, body) {
            return None;
        }
        let rest = body.strip_prefix(MAGIC.as_slice())?;
        let (v, rest) = rest.split_first_chunk::<4>()?;
        let (t, rest) = rest.split_first_chunk::<8>()?;
        let (n, rest) = rest.split_first_chunk::<4>()?;
        let (cnt, mut rest) = rest.split_first_chunk::<8>()?;
        if u32::from_le_bytes(*v) != VERSION || u64::from_le_bytes(*t) != tag {
            return None;
        }
        let n_max = u32::from_le_bytes(*n) as usize;
        if n_max == 0 {
            return None;
        }
        let mut cache = Self::new(n_max);
        for _ in 0..u64::from_le_bytes(*cnt) {
            let (k, r) = rest.split_first_chunk::<8>()?;
            let (&len, r) = r.split_first()?;
            let len = len as usize;
            if len == 0 || len > MAX_CANDIDATES || r.len() < 8 * len {
                return None;
            }
            let (cands, r) = r.split_at(8 * len);
            let c = cands
                .chunks_exact(8)
                .map(|e| {
                    (
                        u32::from_le_bytes([e[0], e[1], e[2], e[3]]),
                        u32::from_le_bytes([e[4], e[5], e[6], e[7]]),
                    )
                })
                .collect();
            cache.map.insert(u64::from_le_bytes(*k), c);
            rest = r;
        }
        rest.is_empty().then_some(cache)
    }
}

/// The three caches of a server.
pub struct NgramSet {
    /// This request's prompt and output.
    context: NgramCache,
    /// Finished requests.
    pub dynamic: NgramCache,
    /// Built offline, read-only.
    pub static_: Option<NgramCache>,
    /// Contexts the dynamic cache may hold.
    max_dynamic: usize,
    stats: NgramStats,
    per_source: [NgramStats; 3],
}

/// Where a draft came from (index into [`NgramSet::source_stats`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Context = 0,
    Dynamic = 1,
    Static = 2,
}

impl NgramSet {
    pub fn new(n_max: usize, max_dynamic: usize, static_: Option<NgramCache>) -> Self {
        Self {
            context: NgramCache::new(n_max),
            dynamic: NgramCache::new(n_max),
            static_,
            max_dynamic,
            stats: NgramStats::default(),
            per_source: [NgramStats::default(); 3],
        }
    }

    /// A new request: the context cache starts from its prompt.
    pub fn start_request(&mut self, prompt: &[u32]) {
        self.context.clear();
        self.context.observe(prompt, 0);
    }

    /// Tokens `all[from..]` were appended to the request's sequence.
    pub fn extend(&mut self, all: &[u32], from: usize) {
        self.context.observe(all, from);
    }

    /// The request is over: its whole sequence goes to the dynamic cache.
    pub fn finish_request(&mut self, all: &[u32]) {
        self.dynamic.observe(all, 0);
        self.dynamic.trim(self.max_dynamic);
        self.context.clear();
    }

    /// A draft of up to `max` tokens after `ctx`, and which cache gave it.
    pub fn draft(&mut self, ctx: &[u32], max: usize, min_count: u32) -> (Vec<u32>, Option<Source>) {
        let own = std::mem::replace(&mut self.context, NgramCache::new(1));
        let r = self.draft_in(&own, ctx, max, min_count);
        self.context = own;
        r
    }

    /// Like [`Self::draft`] with the request's own cache given by the caller (a server with
    /// several requests keeps one per request); the set's own context cache is not used.
    pub fn draft_in(
        &mut self,
        context: &NgramCache,
        ctx: &[u32],
        max: usize,
        min_count: u32,
    ) -> (Vec<u32>, Option<Source>) {
        self.stats.lookups += 1;
        let tries: [(Source, Option<&NgramCache>); 3] = [
            (Source::Context, Some(context)),
            (Source::Dynamic, Some(&self.dynamic)),
            (Source::Static, self.static_.as_ref()),
        ];
        for (src, cache) in tries {
            let Some(cache) = cache else { continue };
            self.per_source[src as usize].lookups += 1;
            let d = cache.draft(ctx, max, min_count);
            if !d.is_empty() {
                self.stats.hits += 1;
                self.stats.drafted_tokens += d.len() as u64;
                let s = &mut self.per_source[src as usize];
                s.hits += 1;
                s.drafted_tokens += d.len() as u64;
                return (d, Some(src));
            }
        }
        (Vec::new(), None)
    }

    pub fn stats(&self) -> NgramStats {
        self.stats
    }

    /// Lookups, hits and drafted tokens per cache: context, dynamic, static.
    pub fn source_stats(&self) -> [NgramStats; 3] {
        self.per_source
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("rustico-spec-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn learns_continuations_and_drafts_the_longest_context() {
        let mut c = NgramCache::new(3);
        // "1 2 3 4" twice, then "9 2 3 7" once: after [2,3] 4 is likelier than 7.
        c.observe(&[1, 2, 3, 4, 1, 2, 3, 4, 9, 2, 3, 7], 0);
        assert_eq!(c.candidates(&[2, 3]), Some(&[(4, 2), (7, 1)][..]));
        // The longer context [1,2,3] is only followed by 4.
        assert_eq!(c.candidates(&[1, 2, 3]), Some(&[(4, 2)][..]));
        // Unknown contexts fall back to their shorter suffix, then to nothing.
        assert!(c.candidates(&[50, 3]).is_some());
        assert!(c.candidates(&[50]).is_none());
        // A draft goes on while it is confident: with min_count 1 the text cycles on...
        assert_eq!(c.draft(&[1, 2, 3], 5, 1), vec![4, 1, 2, 3, 4]);
        // ...but [2,3,4] → 1 was seen once only: with min_count 2 it stops after the 4.
        assert_eq!(c.draft(&[1, 2, 3], 5, 2), vec![4]);
        assert!(c.draft(&[1, 2, 3], 5, 3).is_empty());
    }

    #[test]
    fn ambiguous_contexts_do_not_draft() {
        let mut c = NgramCache::new(2);
        c.observe(&[1, 2, 5, 1, 2, 6, 1, 2, 7], 0);
        // After [1,2]: 5, 6, 7 once each: no candidate holds half of the occurrences.
        assert!(c.draft(&[1, 2], 4, 1).is_empty());
    }

    #[test]
    fn observe_from_an_offset_adds_only_the_new_tokens() {
        let mut a = NgramCache::new(2);
        a.observe(&[1, 2, 3, 4], 0);
        let n = a.len();
        a.observe(&[1, 2, 3, 4], 4); // nothing new
        assert_eq!(a.len(), n);
        let mut b = NgramCache::new(2);
        b.observe(&[1, 2], 0);
        b.observe(&[1, 2, 3, 4], 2);
        assert_eq!(a.map, b.map);
    }

    #[test]
    fn full_candidate_lists_keep_the_frequent_ones() {
        let mut c = NgramCache::new(1);
        for t in 10..16u32 {
            c.observe(&[1, t], 0);
        }
        c.observe(&[1, 12], 0);
        c.observe(&[1, 12], 0);
        let cands = c.candidates(&[1]).unwrap();
        assert!(cands.len() <= MAX_CANDIDATES);
        assert_eq!(cands[0], (12, 3));
    }

    #[test]
    fn trim_prune_and_merge() {
        let mut a = NgramCache::new(1);
        a.observe(&[1, 2, 1, 2, 1, 2, 3, 4], 0); // [1]→2 ×3, [2]→1 ×2, [2]→3, [3]→4
        let mut b = a.clone();
        a.trim(2);
        assert_eq!(a.len(), 2);
        b.prune_rare(2);
        assert_eq!(b.candidates(&[1]), Some(&[(2, 3)][..]));
        assert!(b.candidates(&[3]).is_none());
        let mut m = NgramCache::new(1);
        m.merge(&b);
        m.merge(&b);
        assert_eq!(m.candidates(&[1]), Some(&[(2, 6)][..]));
    }

    #[test]
    fn save_and_load_round_trip_and_reject_bad_files() {
        let dir = scratch("io");
        let p = dir.join("n.rkng");
        let mut c = NgramCache::new(3);
        c.observe(&[5, 6, 7, 8, 5, 6, 7, 9], 0);
        c.save(&p, 11).unwrap();
        let back = NgramCache::load(&p, 11).unwrap();
        assert_eq!(back.n_max(), 3);
        assert_eq!(back.map, c.map);
        assert_eq!(fs::read(&p).unwrap(), {
            back.save(&dir.join("again"), 11).unwrap();
            fs::read(dir.join("again")).unwrap()
        });
        assert!(NgramCache::load(&p, 12).is_none(), "other tokenizer");
        let mut d = fs::read(&p).unwrap();
        d[30] ^= 1;
        fs::write(&p, &d).unwrap();
        assert!(NgramCache::load(&p, 11).is_none(), "damaged");
        assert!(NgramCache::load(&dir.join("missing"), 11).is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn set_prefers_context_then_dynamic_then_static() {
        let mut st = NgramCache::new(2);
        st.observe(&[1, 2, 3, 1, 2, 3], 0);
        let mut s = NgramSet::new(2, 1000, Some(st));
        // Static only: [1,2] → 3.
        s.start_request(&[9, 9]);
        assert_eq!(s.draft(&[1, 2], 1, 1), (vec![3], Some(Source::Static)));
        // The request itself says [1,2] → 8: the context wins.
        s.start_request(&[1, 2, 8, 1, 2, 8]);
        assert_eq!(s.draft(&[1, 2], 1, 1), (vec![8], Some(Source::Context)));
        // Finished requests feed the dynamic cache, which then answers for a new request.
        s.finish_request(&[1, 2, 4, 1, 2, 4]);
        s.start_request(&[7]);
        assert_eq!(s.draft(&[1, 2], 1, 1), (vec![4], Some(Source::Dynamic)));
        assert_eq!(s.draft(&[40, 41], 1, 1), (vec![], None));
        let t = s.stats();
        assert_eq!((t.lookups, t.hits, t.drafted_tokens), (4, 3, 3));
        assert!((t.hit_rate() - 0.75).abs() < 1e-9);
        let per = s.source_stats();
        assert_eq!((per[0].hits, per[1].hits, per[2].hits), (1, 1, 1));
    }

    #[test]
    fn prompt_lookup_counts_the_match_past_the_searched_length() {
        // 1..=10, then a separator, then 3..=10 again: eight tokens match, six are searched.
        let mut ctx: Vec<u32> = (1..=10).chain([77, 78, 99]).collect();
        ctx.extend(3..=10);
        let (draft, matched) = prompt_lookup_matched(&ctx, 2, 3, 6, 4096, 32);
        assert_eq!((draft, matched), (vec![77, 78], 8));
        assert_eq!(prompt_lookup_matched(&ctx, 2, 3, 6, 4096, 7).1, 7);
        assert_eq!(
            prompt_lookup_matched(&[1, 2, 3, 4], 2, 3, 6, 4096, 32),
            (vec![], 0)
        );
    }

    #[test]
    fn prompt_lookup_prefers_longest_then_most_recent_suffix() {
        // Older match [10, 20, 30] -> [1, 2]; newer match [10, 20, 30] -> [9, 8, 7].
        let ctx = [10, 20, 30, 1, 2, 99, 10, 20, 30, 9, 8, 7, 50, 10, 20, 30];
        assert_eq!(prompt_lookup(&ctx, 4, 3, 6, 4096), vec![9, 8, 7, 50]);
        // Longer 4-gram match wins over a more recent 3-gram match.
        let ctx2 = [5, 10, 20, 30, 42, 43, 10, 20, 30, 99, 5, 10, 20, 30];
        assert_eq!(prompt_lookup(&ctx2, 3, 3, 6, 4096), vec![42, 43, 10]);
        // Single/two-token repeats do not trigger when min_n = 3.
        let ctx3 = [1, 2, 3, 4, 2, 3];
        assert!(prompt_lookup(&ctx3, 4, 3, 6, 4096).is_empty());
    }
}
