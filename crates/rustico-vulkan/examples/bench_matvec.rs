//! `cargo run --release -p rustico-vulkan --example bench_matvec`: weight bandwidth of the matvec shaders.
use rustico_vulkan::testutil::{Rng, pick, random_weights};

fn main() {
    let dev = pick().expect("no GPU");
    println!(
        "{} ({} MiB VRAM)",
        dev.info().name,
        dev.info().vram_bytes >> 20
    );
    let mut rng = Rng(42);
    let (rows, cols) = (16384usize, 8192usize);
    let x: Vec<u8> = (0..cols).flat_map(|_| rng.f32().to_le_bytes()).collect();
    let bx = dev.alloc_device(x.len() as u64).unwrap();
    dev.write(&bx, 0, &x).unwrap();
    let by = dev.alloc_device(4 * rows as u64).unwrap();
    for name in ["q8_0", "q4_k", "q5_k", "q6_k", "iq4_xs", "bf16", "f32"] {
        let (w, _, _) = random_weights(name, rows, cols, &mut rng);
        let bw = dev.alloc_device(w.len() as u64).unwrap();
        dev.write(&bw, 0, &w).unwrap();
        let p = dev
            .pipeline(&format!("matvec_{name}"), 3, 8, Some(32))
            .unwrap();
        let mut push = (rows as u32).to_le_bytes().to_vec();
        push.extend_from_slice(&(cols as u32).to_le_bytes());
        let t = p
            .time(&[&bw, &bx, &by], &push, [rows as u32, 1, 1], 30)
            .unwrap();
        println!(
            "{name:7} {rows}x{cols}: {:6.1} MB  {:7.1} us  {:4.0} GB/s  {:5.1} Gweights/s",
            w.len() as f64 / 1e6,
            t * 1e6,
            w.len() as f64 / t / 1e9,
            (rows * cols) as f64 / t / 1e9
        );
    }
}
