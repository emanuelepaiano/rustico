//! Cost of tiny dispatches in a batch: same pipeline repeated vs alternating pipelines.
use rustico_vulkan::testutil::{Rng, pick, random_weights};
use std::time::Instant;
fn main() {
    let dev = pick().expect("no GPU");
    dev.set_batching(true).unwrap();
    let mut rng = Rng(5);
    let (w, _, _) = random_weights("q8_0", 512, 2048, &mut rng);
    let bw = dev.alloc_device(w.len() as u64).unwrap();
    dev.write(&bw, 0, &w).unwrap();
    let x = dev.alloc_device(2048 * 4).unwrap();
    let y = dev.alloc_device(512 * 4).unwrap();
    dev.write(&x, 0, &vec![0u8; 2048 * 4]).unwrap();
    let nw = dev.alloc_device(2048 * 4).unwrap();
    let out = dev.alloc_device(2048 * 4).unwrap();
    let mv = dev.pipeline("matvec_q8_0", 3, 8, Some(32)).unwrap();
    let rn = dev.pipeline("rms_norm", 3, 12, Some(32)).unwrap();
    let mut push = 512u32.to_le_bytes().to_vec();
    push.extend_from_slice(&2048u32.to_le_bytes());
    let mut pn = 1u32.to_le_bytes().to_vec();
    pn.extend_from_slice(&2048u32.to_le_bytes());
    pn.extend_from_slice(&1e-6f32.to_le_bytes());
    for (label, alt) in [
        ("matvec only", false),
        ("alternating matvec/rms_norm", true),
    ] {
        dev.flush().unwrap();
        let t = Instant::now();
        for _ in 0..500 {
            mv.dispatch(&[&bw, &x, &y], &push, [512, 1, 1]).unwrap();
            if alt {
                rn.dispatch(&[&x, &nw, &out], &pn, [1, 1, 1]).unwrap();
            }
        }
        dev.flush().unwrap();
        let n = if alt { 1000.0 } else { 500.0 };
        println!(
            "{label}: {:.1} us per dispatch",
            t.elapsed().as_secs_f64() / n * 1e6
        );
    }
}
