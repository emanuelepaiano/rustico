//! Which experts deserve a place on the device as the text changes. Every expert has a score: its
//! uses, fading with the tokens, over a floor from the statistics of the previous runs. After a
//! call the experts the host has just run may take the place of the worst of their layer.
//!
//! The constants come from a simulation on recorded routes and from measures on the device
//! (`docs/bench`, NemoChonk, adaptive experts): a swap has to pay for its transfer.

use crate::Usage;

/// Tokens after which a use counts half.
const HALF_LIFE: f32 = 200.0;
/// Tokens of the previous runs' average use an expert's floor is worth.
const PRIOR_TOKENS: f32 = 10.0;
/// Uses by which the newcomer has to beat the expert it replaces. On an Arc Pro B60 behind
/// Thunderbolt a swap costs ~1.5–2 ms (~10–12 uses on the host).
const MARGIN: f32 = 12.0;
/// Most swaps of a single decode token (spreads Thunderbolt transfers so each hides behind CPU
/// experts without stalling a token) and of a prefill call.
const SWAPS_PER_DECODE: usize = 2;
const SWAPS_PER_TOKEN: usize = 8;
const SWAPS_PER_CALL: usize = 64;

/// Expert `incoming` of a layer takes the place of `outgoing`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Swap {
    pub layer: usize,
    pub incoming: usize,
    pub outgoing: usize,
}

pub(crate) struct Adaptive {
    floor: Vec<Vec<f32>>,
    score: Vec<Vec<f32>>,
}

impl Adaptive {
    /// `usage`: the counts of the previous runs; `used`: experts per token and layer.
    pub fn new(usage: &Usage, used: usize) -> Self {
        let floor: Vec<Vec<f32>> = usage
            .iter()
            .map(|layer| {
                let tokens = layer.iter().sum::<u64>() as f32 / used.max(1) as f32;
                let scale = PRIOR_TOKENS / tokens.max(1.0);
                layer.iter().map(|&n| n as f32 * scale).collect()
            })
            .collect();
        Self {
            score: floor.clone(),
            floor,
        }
    }

    /// `tokens` tokens go by.
    pub fn fade(&mut self, tokens: usize) {
        let keep = 0.5f32.powf(tokens as f32 / HALF_LIFE);
        for (score, floor) in self.score.iter_mut().zip(&self.floor) {
            for (s, f) in score.iter_mut().zip(floor) {
                *s = f + (*s - f) * keep;
            }
        }
    }

    pub fn used(&mut self, layer: usize, expert: usize) {
        self.score[layer][expert] += 1.0;
    }

    /// The swaps worth making after a call of `tokens` tokens in which the host ran `candidates`
    /// (layer, expert); `resident` tells who is on the device. The most wanted come first.
    pub fn swaps(
        &self,
        mut candidates: Vec<(usize, usize)>,
        tokens: usize,
        resident: impl Fn(usize, usize) -> bool,
    ) -> Vec<Swap> {
        candidates.sort_unstable();
        candidates.dedup();
        candidates.retain(|&(il, e)| !resident(il, e));
        let score = |il: usize, e: usize| self.score[il][e];
        candidates.sort_by(|&(l, a), &(m, b)| score(m, b).total_cmp(&score(l, a)));
        // the residents of a layer, worst last, listed when the layer first has a candidate
        let mut worst: Vec<Option<Vec<usize>>> = vec![None; self.score.len()];
        let mut out = Vec::new();
        let limit = if tokens == 1 {
            SWAPS_PER_DECODE
        } else {
            (SWAPS_PER_TOKEN * tokens).min(SWAPS_PER_CALL)
        };
        for (il, e) in candidates {
            if out.len() >= limit {
                break;
            }
            let worst = worst[il].get_or_insert_with(|| {
                let mut ids: Vec<usize> = (0..self.score[il].len())
                    .filter(|&e| resident(il, e))
                    .collect();
                ids.sort_by(|&a, &b| score(il, b).total_cmp(&score(il, a)));
                ids
            });
            if let Some(&o) = worst.last()
                && score(il, e) >= score(il, o) + MARGIN
            {
                worst.pop();
                out.push(Swap {
                    layer: il,
                    incoming: e,
                    outgoing: o,
                });
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_device_follows_a_change_of_text() {
        // two layers (one without experts between them) of 8 experts, half of them resident
        let usage = vec![vec![100, 100, 100, 100, 0, 0, 0, 0], vec![], vec![1; 8]];
        let mut a = Adaptive::new(&usage, 4);
        let mut here = [[true, true, true, true, false, false, false, false]; 3];
        let mut call = |a: &mut Adaptive, used: &[(usize, usize)]| {
            a.fade(1);
            used.iter().for_each(|&(il, e)| a.used(il, e));
            let swaps = a.swaps(used.to_vec(), 1, |il, e| here[il][e]);
            for s in &swaps {
                assert!(here[s.layer][s.outgoing] && !here[s.layer][s.incoming]);
                here[s.layer][s.outgoing] = false;
                here[s.layer][s.incoming] = true;
            }
            swaps.len()
        };
        // the usual text: nothing moves
        for _ in 0..50 {
            assert_eq!(call(&mut a, &[(0, 0), (0, 1), (0, 2), (0, 3)]), 0);
        }
        // a stray use does not pay for a swap
        assert_eq!(call(&mut a, &[(0, 6)]), 0);
        // another text: after some uses its experts are all in, and stay
        let other = [(0, 4), (0, 5), (2, 6), (2, 7)];
        let moved: usize = (0..150).map(|_| call(&mut a, &other)).sum();
        assert_eq!(moved, 4);
        assert!(other.iter().all(|&(il, e)| here[il][e]));
        assert!(here.iter().all(|l| l.iter().filter(|&&r| r).count() == 4));
    }

    #[test]
    fn the_most_wanted_come_first_within_the_limit() {
        let mut a = Adaptive::new(&vec![vec![0; 40]], 10);
        for e in 20..40 {
            (0..e).for_each(|_| a.used(0, e));
        }
        let host: Vec<_> = (20..40).flat_map(|e| [(0, e); 2]).collect();
        let swaps = a.swaps(host.clone(), 1, |_, e| e < 20);
        let incoming: Vec<_> = swaps.iter().map(|s| s.incoming).collect();
        assert_eq!(incoming, [39, 38]);
        assert_eq!(a.swaps(host.clone(), 64, |_, e| e < 20).len(), 20);
        // nobody to replace
        assert!(a.swaps(host, 64, |_, _| false).is_empty());
    }
}
