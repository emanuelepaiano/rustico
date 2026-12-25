//! `CudaBackend::route_logits_gpu` (K2 GPU MoE routing) against `rustico_backend::host::softmax`
//! and `host::route`: checks normal logits, exact ties (lower-index tie-break), extreme magnitudes,
//! small `ne` (< 32, non-multiple of 32), and Qwen4's `(ne=256, nu=8)`.
use rustico_backend::blocks::MoeDims;
use rustico_backend::{Backend, host};
use rustico_cuda::{CudaBackend, Device};

#[test]
fn gpu_moe_route_matches_host() {
    if Device::count() == 0 {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let b = CudaBackend::new(0, 1 << 30).expect("cuda device");

    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u32 = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 32) as u32
    };

    for (n, ne, nu) in [(4, 8, 2), (16, 64, 4), (33, 128, 8), (64, 256, 8)] {
        let mut logits = Vec::with_capacity(n * ne);
        for t in 0..n {
            for e in 0..ne {
                let v = match t {
                    // Exact ties across warps to test lower-index tie-break.
                    0 => ((e % 7) as f32) * 0.5,
                    // All identical logits.
                    1 => 3.25,
                    // Large magnitude shift to test max-subtraction stability.
                    2 => 500.0 + ((next_u32() % 1000) as f32) * 0.01,
                    // Pseudo-random realistic router logits.
                    _ => ((next_u32() as i32) as f32) * (1.0 / (1u64 << 30) as f32) * 3.0,
                };
                logits.push(v);
            }
        }
        let mut dev = b.alloc(n * ne).unwrap();
        b.upload(&logits, &mut dev).unwrap();
        let (got_ids, got_wts) = b.route_logits_gpu(&dev, n, ne, nu).unwrap();
        let d = MoeDims {
            n_expert: ne,
            n_used: nu,
        };
        for t in 0..n {
            let (want_ids, want_wts) =
                host::route(&d, &host::softmax(&logits[t * ne..(t + 1) * ne]));
            let g_ids: Vec<usize> = got_ids[t * nu..(t + 1) * nu]
                .iter()
                .map(|&x| x as usize)
                .collect();
            let g_wts = &got_wts[t * nu..(t + 1) * nu];
            assert_eq!(
                g_ids, want_ids,
                "expert ids mismatch at n={n}, ne={ne}, nu={nu}, t={t}"
            );
            for (r, (&g, &w)) in g_wts.iter().zip(&want_wts).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-5,
                    "weight mismatch at n={n}, ne={ne}, nu={nu}, t={t}, r={r}: got={g}, want={w}"
                );
            }
        }
    }
}
