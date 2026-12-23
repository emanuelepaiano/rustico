//! `cargo test --release -p rustico-cpu --test mxfp4_latent_bench -- --ignored --nocapture`
use std::time::Instant;

use rustico_cpu::kernels::experts::{ExpertTensor, Pair};
use rustico_cpu::kernels::mxfp4::{LatentExperts, implementations};
use rustico_cpu::threads::ThreadPool;
use rustico_gguf::GgmlType;

#[test]
#[ignore = "measurement"]
fn latent_experts_throughput() {
    let (latent, hidden, n_expert) = (768usize, 4096usize, 512usize);
    let matrix = latent * hidden / 32 * 17;
    let mut s = 0x9e37_79b9u32;
    let mut weights = |n: usize| -> Vec<u8> {
        (0..n)
            .map(|i| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                // a moderate scale in every block header
                if i % 17 == 0 { 120 } else { s as u8 }
            })
            .collect()
    };
    let (up, down) = (weights(matrix * n_expert), weights(matrix * n_expert));
    let t = |rows, cols, data| ExpertTensor {
        ty: GgmlType::MXFP4,
        rows,
        cols,
        data,
    };
    let (up, down) = (t(hidden, latent, &up[..]), t(latent, hidden, &down[..]));
    let x: Vec<f32> = (0..latent).map(|i| (i as f32 * 0.37).sin()).collect();

    // one row against the activations, in cache
    let mut q = vec![Default::default(); latent / 32];
    rustico_cpu::kernels::mxfp4::quantize_q8(&x, &mut q);
    for (name, dot) in implementations() {
        let row = &up.data[..latent / 32 * 17];
        let n = 2_000_000;
        let start = Instant::now();
        let mut acc = 0.0;
        for _ in 0..n {
            acc += dot(std::hint::black_box(row), &q);
        }
        std::hint::black_box(acc);
        let secs = start.elapsed().as_secs_f64();
        println!(
            "{name}: {:.1} GB/s on one thread, in cache",
            (n * row.len()) as f64 / secs / 1e9
        );
    }
    for threads in [1usize, 4, 8, 16] {
        for per_call in [2usize, 6] {
            let run = LatentExperts::new(ThreadPool::new(threads, None));
            let calls = 600 / per_call;
            let mut out = vec![0.0; per_call * latent];
            let mut next = 0u32;
            let start = Instant::now();
            for _ in 0..calls {
                let pairs: Vec<Pair> = (0..per_call as u32)
                    .map(|slot| {
                        next = (next + 101) % n_expert as u32;
                        Pair {
                            expert: next,
                            token: 0,
                            slot,
                        }
                    })
                    .collect();
                run.run(&up, &down, 16.0, &x, &pairs, &mut out);
            }
            let secs = start.elapsed().as_secs_f64();
            println!(
                "{threads} thread(s), {per_call} experts a call: {:.1} GB/s, {:.2} ms a call",
                (calls * per_call * 2 * matrix) as f64 / secs / 1e9,
                secs * 1e3 / calls as f64
            );
        }
    }
    // a batch: 128 uses of `unique` experts, each use with its own token
    for unique in [128usize, 32, 8] {
        let run = LatentExperts::new(ThreadPool::new(8, None));
        let xs: Vec<f32> = (0..128 * latent).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut out = vec![0.0; 128 * latent];
        let calls = 6;
        let mut next = 0u32;
        let start = Instant::now();
        for _ in 0..calls {
            next += 131;
            let pairs: Vec<Pair> = (0..128u32)
                .map(|slot| Pair {
                    expert: (next + slot % unique as u32) % n_expert as u32,
                    token: slot,
                    slot,
                })
                .collect();
            run.run(&up, &down, 16.0, &xs, &pairs, &mut out);
        }
        let secs = start.elapsed().as_secs_f64();
        println!(
            "8 threads, 128 uses of {unique} experts: {:.1} GB/s of uses",
            (calls * 128 * 2 * matrix) as f64 / secs / 1e9
        );
    }
}
