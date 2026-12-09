//! Expert cache simulator (M0): replays router traces recorded by `tools/expert-trace` and reports
//! the byte hit rate of a VRAM expert cache for several capacities and policies.
//!
//! Usage: expert-sim <model.gguf> <capacity_gib,...> <train.bin,...> <test.bin,...>
//! `train` traces are only used to rank experts for the static policy; online policies (LRU,
//! decayed LFU) are replayed on `test` and start cold.

use std::collections::HashMap;

use anyhow::{Context, Result, bail, ensure};
use rustico_gguf::GgufFile;

struct Trace {
    n_layer: usize,
    k: usize,
    n_expert: usize,
    ids: Vec<i32>, // [token][layer][k]
}

impl Trace {
    fn load(path: &str) -> Result<Self> {
        let b = std::fs::read(path).with_context(|| path.to_string())?;
        ensure!(
            b.len() >= 24 && &b[0..4] == b"RXT1",
            "{path}: bad trace header"
        );
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        let (n_layer, k, n_expert) = (u32_at(4), u32_at(8), u32_at(12));
        let n_tok = u64::from_le_bytes(b[16..24].try_into().unwrap()) as usize;
        let body = &b[24..];
        ensure!(body.len() == n_tok * n_layer * k * 4, "{path}: truncated");
        let ids: Vec<i32> = body
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        ensure!(
            ids.iter().all(|&e| e >= 0 && (e as usize) < n_expert),
            "{path}: expert id out of range"
        );
        Ok(Self {
            n_layer,
            k,
            n_expert,
            ids,
        })
    }

    fn n_tokens(&self) -> usize {
        self.ids.len() / (self.n_layer * self.k)
    }

    /// (layer, expert) for every access, in order.
    fn accesses(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let (nl, k) = (self.n_layer, self.k);
        self.ids
            .iter()
            .enumerate()
            .map(move |(i, &e)| ((i / k) % nl, e as usize))
    }
}

/// Bytes of one expert (gate + up + down) per layer, from the GGUF tensor sizes.
fn expert_bytes(model: &str, n_layer: usize, n_expert: usize) -> Result<Vec<u64>> {
    let f = GgufFile::open(model)?;
    (0..n_layer)
        .map(|l| {
            let mut tot = 0;
            for p in ["gate", "up", "down"] {
                let name = format!("blk.{l}.ffn_{p}_exps.weight");
                tot += f.tensor(&name).with_context(|| name.clone())?.n_bytes();
            }
            Ok(tot / n_expert as u64)
        })
        .collect()
}

trait Policy {
    /// Returns true on hit; updates the cache state.
    fn access(&mut self, key: usize, size: u64) -> bool;
    fn uploaded(&self) -> u64;
}

struct Static(Vec<bool>);
impl Policy for Static {
    fn access(&mut self, key: usize, _: u64) -> bool {
        self.0[key]
    }
    fn uploaded(&self) -> u64 {
        0
    }
}

/// LRU over a byte budget; every miss is admitted (uploaded), evicting least recent entries.
struct Lru {
    cap: u64,
    used: u64,
    clock: u64,
    last: HashMap<usize, (u64, u64)>, // key -> (last use, size)
    order: std::collections::BTreeMap<u64, usize>,
    uploaded: u64,
}
impl Lru {
    fn new(cap: u64) -> Self {
        Self {
            cap,
            used: 0,
            clock: 0,
            last: HashMap::new(),
            order: Default::default(),
            uploaded: 0,
        }
    }
}
impl Policy for Lru {
    fn access(&mut self, key: usize, size: u64) -> bool {
        self.clock += 1;
        if let Some((t, s)) = self.last.get(&key).copied() {
            self.order.remove(&t);
            self.order.insert(self.clock, key);
            self.last.insert(key, (self.clock, s));
            return true;
        }
        if size > self.cap {
            return false;
        }
        while self.used + size > self.cap {
            let (&t, &k) = self.order.iter().next().unwrap();
            self.order.remove(&t);
            self.used -= self.last.remove(&k).unwrap().1;
        }
        self.order.insert(self.clock, key);
        self.last.insert(key, (self.clock, size));
        self.used += size;
        self.uploaded += size;
        false
    }
    fn uploaded(&self) -> u64 {
        self.uploaded
    }
}

/// LFU with exponential decay (half-life in tokens). A missed expert is admitted only if its
/// score beats the lowest-scored resident entries it would evict (scan-resistant).
struct DecayLfu {
    cap: u64,
    used: u64,
    score: Vec<f64>, // decayed counts, stored scaled by `scale` (lazy decay)
    scale: f64,
    growth: f64,
    resident: Vec<bool>,
    size: Vec<u64>,
    uploaded: u64,
}
impl DecayLfu {
    fn new(cap: u64, n_keys: usize, half_life_accesses: f64, sizes: Vec<u64>) -> Self {
        Self {
            cap,
            used: 0,
            score: vec![0.0; n_keys],
            scale: 1.0,
            growth: 2f64.powf(1.0 / half_life_accesses),
            resident: vec![false; n_keys],
            size: sizes,
            uploaded: 0,
        }
    }
}
impl Policy for DecayLfu {
    fn access(&mut self, key: usize, size: u64) -> bool {
        // Instead of decaying every score, grow the increment (renormalize when large).
        self.scale *= self.growth;
        if self.scale > 1e100 {
            for s in &mut self.score {
                *s /= self.scale;
            }
            self.scale = 1.0;
        }
        self.score[key] += self.scale;
        if self.resident[key] {
            return true;
        }
        if size > self.cap {
            return false;
        }
        if self.used + size <= self.cap {
            self.resident[key] = true;
            self.used += size;
            self.uploaded += size;
            return false;
        }
        // Candidates to evict: lowest-score residents until enough room.
        let mut res: Vec<usize> = (0..self.resident.len())
            .filter(|&i| self.resident[i])
            .collect();
        res.sort_by(|&a, &b| self.score[a].total_cmp(&self.score[b]));
        let mut freed = 0;
        let mut victims = Vec::new();
        for &v in &res {
            if self.used - freed + size <= self.cap {
                break;
            }
            if self.score[v] >= self.score[key] {
                return false; // not worth it
            }
            freed += self.size[v];
            victims.push(v);
        }
        for v in victims {
            self.resident[v] = false;
        }
        self.used -= freed;
        self.resident[key] = true;
        self.used += size;
        self.uploaded += size;
        false
    }
    fn uploaded(&self) -> u64 {
        self.uploaded
    }
}

fn run(p: &mut dyn Policy, traces: &[Trace], sizes: &[u64], n_expert: usize) -> (f64, f64) {
    let (mut hit, mut tot, mut toks) = (0u64, 0u64, 0usize);
    for t in traces {
        for (l, e) in t.accesses() {
            let s = sizes[l];
            tot += s;
            if p.access(l * n_expert + e, s) {
                hit += s;
            }
        }
        toks += t.n_tokens();
    }
    (
        hit as f64 / tot as f64,
        p.uploaded() as f64 / toks as f64 / 1e6,
    )
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 5 {
        bail!(
            "usage: {} <model.gguf> <capacity_gib,...> <train.bin,...> <test.bin,...>",
            a[0]
        );
    }
    let caps: Vec<f64> = a[2].split(',').map(str::parse).collect::<Result<_, _>>()?;
    let train: Vec<Trace> = a[3].split(',').map(Trace::load).collect::<Result<_>>()?;
    let test: Vec<Trace> = a[4].split(',').map(Trace::load).collect::<Result<_>>()?;
    let (nl, ne) = (test[0].n_layer, test[0].n_expert);
    ensure!(
        train
            .iter()
            .chain(&test)
            .all(|t| t.n_layer == nl && t.n_expert == ne),
        "trace mismatch"
    );
    let sizes = expert_bytes(&a[1], nl, ne)?;
    let total: u64 = sizes.iter().sum::<u64>() * ne as u64;
    let n_keys = nl * ne;
    let key_size: Vec<u64> = (0..n_keys).map(|k| sizes[k / ne]).collect();
    let test_tokens: usize = test.iter().map(Trace::n_tokens).sum();
    let k = test[0].k;

    // Frequency statistics.
    let count = |ts: &[Trace]| {
        let mut c = vec![0u64; n_keys];
        for t in ts {
            for (l, e) in t.accesses() {
                c[l * ne + e] += 1;
            }
        }
        c
    };
    let train_c = count(&train);
    let test_c = count(&test);
    let bytes_per_tok: f64 = sizes.iter().map(|&s| (s * k as u64) as f64).sum();

    println!(
        "experts: {nl} layers × {ne}, total {:.2} GiB; {:.1} MB/token; test tokens {test_tokens}",
        total as f64 / (1u64 << 30) as f64,
        bytes_per_tok / 1e6
    );
    // Skew: share of accesses taken by the top x% experts of each layer (test set).
    for frac in [0.05, 0.1, 0.2, 0.5] {
        let mut share = 0.0;
        for l in 0..nl {
            let mut v: Vec<u64> = test_c[l * ne..(l + 1) * ne].to_vec();
            v.sort_unstable_by(|a, b| b.cmp(a));
            let top: u64 = v[..(ne as f64 * frac) as usize].iter().sum();
            share += top as f64 / v.iter().sum::<u64>() as f64;
        }
        println!(
            "top {:>2}% experts per layer → {:.1}% of accesses (mean over layers)",
            frac * 100.0,
            share / nl as f64 * 100.0
        );
    }
    println!();
    println!(
        "| capacity GiB | uniform | static (train) | static (oracle) | LRU | LRU upload MB/tok | LFU-decay | LFU upload MB/tok |"
    );
    println!("|--:|--:|--:|--:|--:|--:|--:|--:|");
    for &cap_gib in &caps {
        let cap = (cap_gib * (1u64 << 30) as f64) as u64;
        // Static: greedy by access count (hit bytes per byte of cache = count).
        let pick = |c: &[u64]| {
            let mut idx: Vec<usize> = (0..n_keys).collect();
            idx.sort_by(|&a, &b| c[b].cmp(&c[a]));
            let mut sel = vec![false; n_keys];
            let mut used = 0;
            for i in idx {
                if used + key_size[i] <= cap {
                    sel[i] = true;
                    used += key_size[i];
                }
            }
            sel
        };
        let (st, _) = run(&mut Static(pick(&train_c)), &test, &sizes, ne);
        let (so, _) = run(&mut Static(pick(&test_c)), &test, &sizes, ne);
        let (lru, lru_up) = run(&mut Lru::new(cap), &test, &sizes, ne);
        // Half-life: 256 tokens worth of accesses.
        let hl = 256.0 * (nl * k) as f64;
        let (lfu, lfu_up) = run(
            &mut DecayLfu::new(cap, n_keys, hl, key_size.clone()),
            &test,
            &sizes,
            ne,
        );
        println!(
            "| {cap_gib:.1} | {:.1}% | {:.1}% | {:.1}% | {:.1}% | {lru_up:.1} | {:.1}% | {lfu_up:.1} |",
            cap as f64 / total as f64 * 100.0,
            st * 100.0,
            so * 100.0,
            lru * 100.0,
            lfu * 100.0
        );
    }
    Ok(())
}
