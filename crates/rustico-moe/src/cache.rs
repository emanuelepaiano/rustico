//! Policy of the VRAM expert cache (APP.md §5.1): per-layer slots (every expert of a layer has the
//! same size), LFU with exponential decay, admission only when the missed expert scores higher
//! than the expert it would evict, frequency statistics persisted between runs.
//!
//! The policy is pure bookkeeping: the backend asks it what is resident, reports uses, and
//! performs the uploads it decides.

use std::io::{Read, Write};
use std::path::Path;

/// One layer: which expert each slot holds and the decayed use count of every expert.
#[derive(Clone, Debug)]
struct Layer {
    slot_of: Vec<Option<u32>>,
    in_slot: Vec<Option<u32>>,
    /// Score at `last[e]` (decayed lazily).
    score: Vec<f32>,
    last: Vec<u64>,
    step: u64,
}

impl Layer {
    fn new(n_expert: usize, slots: usize) -> Self {
        Self {
            slot_of: vec![None; n_expert],
            in_slot: vec![None; slots],
            score: vec![0.0; n_expert],
            last: vec![0; n_expert],
            step: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub hit_bytes: u64,
    pub miss_bytes: u64,
    pub uploads: u64,
    pub upload_bytes: u64,
}

impl CacheStats {
    /// Hit rate in bytes (the CPU time is proportional to the bytes it reads).
    pub fn byte_hit_rate(&self) -> f64 {
        let t = self.hit_bytes + self.miss_bytes;
        if t == 0 {
            0.0
        } else {
            self.hit_bytes as f64 / t as f64
        }
    }
}

/// What the policy decided for a missed expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Admission {
    pub slot: u32,
    /// The expert whose slot is reused.
    pub evicted: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct CachePolicy {
    layers: Vec<Layer>,
    /// Bytes of one expert per layer (statistics only).
    expert_bytes: Vec<u64>,
    /// Per-step decay factor of the scores.
    decay: f32,
    pub stats: CacheStats,
}

/// Magic and version of the statistics file.
const STATS_MAGIC: &[u8; 8] = b"RUSTEXP1";

impl CachePolicy {
    /// `slots[l]` slots for layer `l` of `n_expert` experts of `expert_bytes[l]` bytes; scores
    /// halve every `half_life` steps (tokens).
    pub fn new(n_expert: usize, slots: &[usize], expert_bytes: &[u64], half_life: f32) -> Self {
        assert_eq!(slots.len(), expert_bytes.len());
        Self {
            layers: slots.iter().map(|&s| Layer::new(n_expert, s)).collect(),
            expert_bytes: expert_bytes.to_vec(),
            decay: 0.5f32.powf(1.0 / half_life.max(1e-3)),
            stats: CacheStats::default(),
        }
    }

    /// Sets layer `layer` (adding empty layers up to it) to `slots` slots of `expert_bytes`.
    pub fn set_layer(&mut self, layer: usize, n_expert: usize, slots: usize, expert_bytes: u64) {
        while self.layers.len() <= layer {
            self.layers.push(Layer::new(n_expert, 0));
            self.expert_bytes.push(0);
        }
        self.layers[layer] = Layer::new(n_expert, slots);
        self.expert_bytes[layer] = expert_bytes;
    }

    /// Residency and current scores of the layers that have slots: `(layers, experts, resident,
    /// score)`, row-major.
    pub fn snapshot(&self) -> (usize, usize, Vec<u8>, Vec<f32>) {
        let n = self
            .layers
            .iter()
            .map(|l| l.slot_of.len())
            .max()
            .unwrap_or(0);
        let mut resident = vec![0u8; self.layers.len() * n];
        let mut score = vec![0f32; self.layers.len() * n];
        for (il, l) in self.layers.iter().enumerate() {
            for e in 0..l.slot_of.len() {
                resident[il * n + e] = u8::from(l.slot_of[e].is_some());
                score[il * n + e] = self.score_now(il, e as u32);
            }
        }
        (self.layers.len(), n, resident, score)
    }

    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn slots(&self, layer: usize) -> usize {
        self.layers[layer].in_slot.len()
    }

    /// The slot holding `expert` of `layer`.
    pub fn lookup(&self, layer: usize, expert: u32) -> Option<u32> {
        self.layers[layer].slot_of[expert as usize]
    }

    /// The expert in `slot` of `layer`.
    pub fn expert_in(&self, layer: usize, slot: u32) -> Option<u32> {
        self.layers[layer].in_slot[slot as usize]
    }

    fn score_now(&self, layer: usize, expert: u32) -> f32 {
        let l = &self.layers[layer];
        let e = expert as usize;
        l.score[e] * self.decay.powi((l.step - l.last[e]).min(1 << 20) as i32)
    }

    /// Current decayed score of `expert` in `layer`.
    pub fn score(&self, layer: usize, expert: u32) -> f32 {
        self.score_now(layer, expert)
    }

    /// Next token in `layer`: scores decay by one step.
    pub fn step(&mut self, layer: usize) {
        self.layers[layer].step += 1;
    }

    /// Records a use of `expert` (hit or miss) and returns its slot if resident.
    pub fn touch(&mut self, layer: usize, expert: u32) -> Option<u32> {
        let s = self.score_now(layer, expert) + 1.0;
        let l = &mut self.layers[layer];
        let e = expert as usize;
        l.score[e] = s;
        l.last[e] = l.step;
        let slot = l.slot_of[e];
        let b = self.expert_bytes[layer];
        if slot.is_some() {
            self.stats.hits += 1;
            self.stats.hit_bytes += b;
        } else {
            self.stats.misses += 1;
            self.stats.miss_bytes += b;
        }
        slot
    }

    /// For a missed `expert`: a free slot, or the slot of the lowest-scoring resident if
    /// `expert` now scores higher (by `margin`); `None` keeps it on the CPU. The mapping is
    /// updated at once: the caller uploads the expert and must not use the slot until done.
    pub fn admit(&mut self, layer: usize, expert: u32, margin: f32) -> Option<Admission> {
        self.admit_where(layer, expert, margin, true, |_| true)
    }

    /// Like [`Self::admit`], restricting free slots (`allow_free`) and candidate slots
    /// (`allow_slot`, e.g. to skip slots with an upload already in flight).
    pub fn admit_where(
        &mut self,
        layer: usize,
        expert: u32,
        margin: f32,
        allow_free: bool,
        mut allow_slot: impl FnMut(u32) -> bool,
    ) -> Option<Admission> {
        if self.layers[layer].slot_of[expert as usize].is_some() || self.slots(layer) == 0 {
            return None;
        }
        let free = if allow_free {
            self.layers[layer]
                .in_slot
                .iter()
                .enumerate()
                .find(|&(s, x)| x.is_none() && allow_slot(s as u32))
                .map(|(s, _)| s)
        } else {
            None
        };
        let (slot, evicted) = match free {
            Some(s) => (s as u32, None),
            None => {
                let mut best: Option<(u32, u32, f32)> = None;
                for s in 0..self.slots(layer) as u32 {
                    let Some(v) = self.layers[layer].in_slot[s as usize] else {
                        continue;
                    };
                    if !allow_slot(s) {
                        continue;
                    }
                    let vs = self.score_now(layer, v);
                    if best.is_none_or(|b| vs.total_cmp(&b.2).is_lt()) {
                        best = Some((s, v, vs));
                    }
                }
                let (s, victim, vs) = best?;
                if self.score_now(layer, expert) <= vs + margin {
                    return None;
                }
                (s, Some(victim))
            }
        };
        let l = &mut self.layers[layer];
        if let Some(v) = evicted {
            l.slot_of[v as usize] = None;
        }
        l.in_slot[slot as usize] = Some(expert);
        l.slot_of[expert as usize] = Some(slot);
        self.stats.uploads += 1;
        self.stats.upload_bytes += self.expert_bytes[layer];
        Some(Admission { slot, evicted })
    }

    /// Empties `slot` (an upload that failed).
    pub fn release(&mut self, layer: usize, slot: u32) {
        let l = &mut self.layers[layer];
        if let Some(e) = l.in_slot[slot as usize].take() {
            l.slot_of[e as usize] = None;
        }
    }

    /// Empties the `n` lowest-scoring occupied slots of `layer` (fewer if it has fewer) and
    /// returns them: memory lent to something else, the experts come back through `admit`.
    pub fn evict_coldest(&mut self, layer: usize, n: usize) -> Vec<u32> {
        let mut occ: Vec<(u32, f32)> = (0..self.slots(layer) as u32)
            .filter_map(|s| {
                let e = self.layers[layer].in_slot[s as usize]?;
                Some((s, self.score_now(layer, e)))
            })
            .collect();
        occ.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        occ.truncate(n);
        let freed: Vec<u32> = occ.into_iter().map(|(s, _)| s).collect();
        for &s in &freed {
            self.release(layer, s);
        }
        freed
    }

    /// The experts of `layer` by decreasing current score (ties: lower index first), at most
    /// `n`: the warm-up order.
    pub fn hottest(&self, layer: usize, n: usize) -> Vec<u32> {
        let ne = self.layers[layer].score.len() as u32;
        let mut v: Vec<(u32, f32)> = (0..ne)
            .map(|e| (e, self.score_now(layer, e)))
            .filter(|&(_, s)| s > 0.0)
            .collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        v.into_iter().take(n).map(|(e, _)| e).collect()
    }

    /// Writes the current scores: magic, layers, experts, then f32 scores layer by layer.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        let ne = self.layers.first().map_or(0, |l| l.score.len());
        let mut buf = Vec::with_capacity(16 + 4 * ne * self.layers.len());
        buf.extend_from_slice(STATS_MAGIC);
        buf.extend_from_slice(&(self.layers.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(ne as u32).to_le_bytes());
        for l in 0..self.layers.len() {
            for e in 0..ne as u32 {
                buf.extend_from_slice(&self.score_now(l, e).to_le_bytes());
            }
        }
        let tmp = path.with_extension("tmp");
        std::fs::File::create(&tmp)?.write_all(&buf)?;
        std::fs::rename(tmp, path)
    }

    /// Loads scores saved by [`CachePolicy::save`] for the same shape (tolerating a ±1 layer
    /// count difference for an optional MTP block); returns `false` (and changes nothing) on a
    /// shape mismatch.
    pub fn load(&mut self, path: &Path) -> std::io::Result<bool> {
        let mut buf = Vec::new();
        std::fs::File::open(path)?.read_to_end(&mut buf)?;
        let ne = self.layers.first().map_or(0, |l| l.score.len());
        if buf.len() < 16 || &buf[..8] != STATS_MAGIC {
            return Ok(false);
        }
        let u32_at = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap()) as usize;
        let file_layers = u32_at(8);
        let file_ne = u32_at(12);
        let want = 16 + 4 * file_ne * file_layers;
        if buf.len() != want || file_ne != ne || file_layers.abs_diff(self.layers.len()) > 1 {
            return Ok(false);
        }
        let n_load = file_layers.min(self.layers.len());
        for (li, l) in self.layers.iter_mut().take(n_load).enumerate() {
            for e in 0..ne {
                let o = 16 + 4 * (li * ne + e);
                l.score[e] = f32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
                l.last[e] = l.step;
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evict_coldest_empties_the_lowest_scores_first() {
        let mut p = CachePolicy::new(8, &[3], &[100], 4.0);
        for (e, uses) in [(2u32, 1), (3, 3), (1, 5)] {
            for _ in 0..uses {
                p.step(0);
                p.touch(0, e);
            }
            assert!(p.admit(0, e, 0.0).is_some());
        }
        // Used last and most, 1 is the hottest; 2 (once, longest ago) the coldest, then 3.
        let freed = p.evict_coldest(0, 2);
        assert_eq!(freed.len(), 2);
        assert_eq!(p.lookup(0, 2), None);
        assert_eq!(p.lookup(0, 3), None);
        assert!(p.lookup(0, 1).is_some());
        // Asking for more than is resident frees what there is; slots can be admitted again.
        assert_eq!(p.evict_coldest(0, 9).len(), 1);
        assert!(p.admit(0, 2, 0.0).is_some());
    }

    #[test]
    fn lfu_with_decay_admits_and_evicts() {
        let mut p = CachePolicy::new(8, &[2], &[100], 4.0);
        // Expert 1 used 3 times, expert 2 once: both admitted into free slots.
        for _ in 0..3 {
            p.step(0);
            assert_eq!(p.touch(0, 1), p.lookup(0, 1));
        }
        assert_eq!(
            p.admit(0, 1, 0.0),
            Some(Admission {
                slot: 0,
                evicted: None
            })
        );
        p.step(0);
        assert_eq!(p.touch(0, 2), None);
        assert_eq!(
            p.admit(0, 2, 0.0),
            Some(Admission {
                slot: 1,
                evicted: None
            })
        );
        assert_eq!(p.touch(0, 1), Some(0));
        // Expert 3, used once: scores like expert 2 decayed by one step, so higher → evicts 2.
        p.step(0);
        assert_eq!(p.touch(0, 3), None);
        assert_eq!(
            p.admit(0, 3, 0.0),
            Some(Admission {
                slot: 1,
                evicted: Some(2)
            })
        );
        assert_eq!(p.lookup(0, 2), None);
        // Expert 4 once: not above the residents with a margin of 1.
        p.step(0);
        p.touch(0, 4);
        assert_eq!(p.admit(0, 4, 1.0), None);
        // After a long time the residents' scores decay below a fresh use.
        for _ in 0..40 {
            p.step(0);
        }
        p.touch(0, 5);
        p.touch(0, 5);
        assert!(p.admit(0, 5, 1.0).is_some());
        assert_eq!(p.stats.uploads, 4);
        assert_eq!(p.stats.hits, 1);
        assert!(p.stats.byte_hit_rate() > 0.0);
        p.release(0, p.lookup(0, 5).unwrap());
        assert_eq!(p.lookup(0, 5), None);
    }

    #[test]
    fn stats_round_trip_and_warm_order() {
        let mut p = CachePolicy::new(6, &[3, 3], &[10, 20], 100.0);
        for (l, e, n) in [(0, 4, 5), (0, 2, 3), (1, 0, 2), (1, 5, 7)] {
            for _ in 0..n {
                p.touch(l, e);
            }
        }
        assert_eq!(p.hottest(0, 5), vec![4, 2]);
        assert_eq!(p.hottest(1, 1), vec![5]);
        let dir = std::env::temp_dir().join(format!("rustico-stats-{}", std::process::id()));
        let path = dir.join("s.bin");
        p.save(&path).unwrap();
        let mut q = CachePolicy::new(6, &[], &[], 100.0);
        q.set_layer(1, 6, 1, 20);
        q.set_layer(0, 6, 1, 10);
        assert!(q.load(&path).unwrap());
        assert_eq!(q.hottest(0, 5), vec![4, 2]);
        assert_eq!(q.hottest(1, 5), vec![5, 0]);
        let mut wrong = CachePolicy::new(7, &[1, 1], &[10, 20], 100.0);
        assert!(!wrong.load(&path).unwrap());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
