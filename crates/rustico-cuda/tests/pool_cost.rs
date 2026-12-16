//! Host cost of a pool hit (the decode takes ~1100 scratch buffers per token, M5 workspace item).
//! `cargo test --release -p rustico-cuda --test pool_cost -- --ignored --nocapture`

use rustico_cuda::{Device, MemPool};

#[test]
#[ignore = "measurement"]
fn pool_hit_cost() {
    let d = Device::new(0).expect("device");
    let s = d.default_stream();
    let pool = MemPool::new(&d, 256 << 20);
    // Warm the size classes the decode uses (a few KB to a few MB).
    let sizes = [4 << 10, 16 << 10, 64 << 10, 256 << 10, 1 << 20, 4 << 20];
    for &b in &sizes {
        drop(pool.alloc(b, &s).unwrap());
    }
    let n = 200_000usize;
    let t = std::time::Instant::now();
    for i in 0..n {
        drop(pool.alloc(sizes[i % sizes.len()], &s).unwrap());
    }
    let ns = t.elapsed().as_nanos() as f64 / n as f64;
    println!("pool alloc+drop (cache hit): {ns:.0} ns");
}
