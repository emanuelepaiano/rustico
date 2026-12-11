//! `cargo run --release -p rustico-vulkan --example bench_matvec`: weight bandwidth of the matvec shaders.
use rustico_vulkan::testutil::{Rng, pick, random_q8_0};

fn main() {
    let dev = pick().expect("no GPU");
    println!(
        "{} ({} MiB VRAM)",
        dev.info().name,
        dev.info().vram_bytes >> 20
    );
    let mut rng = Rng(42);
    for sg in [32u32] {
        for (rows, cols) in [(4096usize, 4096usize), (8192, 8192), (32768, 8192)] {
            let w = random_q8_0(rows, cols, &mut rng);
            let x: Vec<u8> = (0..cols).flat_map(|_| rng.f32().to_le_bytes()).collect();
            let (bw, bx, by) = (
                dev.alloc_device(w.len() as u64).unwrap(),
                dev.alloc_device(x.len() as u64).unwrap(),
                dev.alloc_device(4 * rows as u64).unwrap(),
            );
            dev.write(&bw, 0, &w).unwrap();
            dev.write(&bx, 0, &x).unwrap();
            let p = match dev.pipeline("matvec_q8_0", 3, 8, Some(sg)) {
                Ok(p) => p,
                Err(e) => {
                    println!("subgroup {sg}: {e}");
                    continue;
                }
            };
            let mut push = (rows as u32).to_le_bytes().to_vec();
            push.extend_from_slice(&(cols as u32).to_le_bytes());
            let t = p
                .time(&[&bw, &bx, &by], &push, [rows as u32, 1, 1], 50)
                .unwrap();
            println!(
                "sg{sg} q8_0 {rows}x{cols}: {:.1} MB, {:.1} us, {:.0} GB/s",
                w.len() as f64 / 1e6,
                t * 1e6,
                w.len() as f64 / t / 1e9
            );
        }
    }
}
