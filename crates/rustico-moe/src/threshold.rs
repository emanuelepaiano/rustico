//! Batch size from which the uncached experts of a layer are better uploaded and run on the GPU
//! than run on the CPU (`prefill_gpu_min_tokens`), from two start-up measurements.
//!
//! For a batch of `n` tokens, routing `k` of `E` experts per token:
//! - CPU: one product per (expert, token) pair: `k·n · t_pair`;
//! - GPU: one upload per distinct expert: `E·(1 − (1 − k/E)ⁿ) · bytes / bandwidth` (uniform
//!   routing; the GPU products themselves are much faster and overlap the copies).
//!
//! The cache hit rate scales both sides alike, so it does not move the crossing.

/// The smallest `n ≤ max_n` for which the GPU path is not slower (`max_n` if none).
pub fn prefill_gpu_threshold(
    n_expert: usize,
    n_used: usize,
    expert_bytes: f64,
    t_pair: f64,
    upload_bytes_per_s: f64,
    max_n: usize,
) -> usize {
    let (e, k) = (n_expert as f64, n_used as f64);
    if e == 0.0 || t_pair <= 0.0 || upload_bytes_per_s <= 0.0 {
        return max_n;
    }
    (1..=max_n)
        .find(|&n| {
            let cpu = k * n as f64 * t_pair;
            let distinct = e * (1.0 - (1.0 - k / e).powi(n as i32));
            distinct * expert_bytes / upload_bytes_per_s <= cpu
        })
        .unwrap_or(max_n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crossing_of_the_two_costs() {
        // The model's numbers: 256 experts, 8 used, 1.13 MiB each; CPU ~113 µs per pair at
        // ~10 GB/s, PCIe 6.3 GB/s: the GPU wins from a few dozen tokens.
        let b = 1.13 * (1 << 20) as f64;
        let n = prefill_gpu_threshold(256, 8, b, 113e-6, 6.3e9, 512);
        assert!((20..=48).contains(&n), "{n}");
        // Faster PCIe: earlier; slower: later; one token is never worth an upload of 8 experts
        // at the CPU's own bandwidth.
        assert!(prefill_gpu_threshold(256, 8, b, 113e-6, 25e9, 512) < n);
        assert!(prefill_gpu_threshold(256, 8, b, 113e-6, 2e9, 512) > n);
        assert_eq!(prefill_gpu_threshold(256, 8, b, 0.0, 6.3e9, 512), 512);
        assert!(prefill_gpu_threshold(256, 8, b, b / 10e9, 6.3e9, 512) > 1);
    }
}
