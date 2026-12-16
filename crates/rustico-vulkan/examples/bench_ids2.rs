//! Cold expert matvec over many large buffers (as the model: 120 buffers of ~115 MB).
use rustico_vulkan::testutil::{Rng, pick, random_weights};
fn main() {
    let dev = pick().expect("no GPU");
    let mut rng = Rng(5);
    let tabs = dev
        .alloc_device(4 * rustico_vulkan::tables::WORDS as u64)
        .unwrap();
    dev.write(&tabs, 0, &rustico_vulkan::tables::iq_tables())
        .unwrap();
    let (w, _, _) = random_weights("iq3_s", 512 * 256, 2048, &mut rng);
    let nbuf: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(120);
    let bufs: Vec<_> = (0..nbuf)
        .map(|_| {
            let b = dev.alloc_device(w.len() as u64).unwrap();
            dev.write(&b, 0, &w).unwrap();
            b
        })
        .collect();
    println!(
        "{} buffers of {} MB = {:.1} GB",
        nbuf,
        w.len() >> 20,
        (nbuf * w.len()) as f64 / 1e9
    );
    let (bx, by) = (
        dev.alloc_device(8 * 2048 * 4).unwrap(),
        dev.alloc_device(8 * 512 * 4).unwrap(),
    );
    dev.write(&bx, 0, &vec![0u8; 8 * 2048 * 4]).unwrap();
    let bi = dev.alloc_device(32).unwrap();
    let p = dev.pipeline("matvec_iq3_s_ids", 5, 12, Some(32)).unwrap();
    let mut push = 512u32.to_le_bytes().to_vec();
    push.extend_from_slice(&2048u32.to_le_bytes());
    push.extend_from_slice(&8u32.to_le_bytes());
    let mut tot = 0.0;
    for k in 0..60usize {
        let ids: Vec<u8> = (0..8u32)
            .flat_map(|i| (((k as u32) * 37 + i * 29) % 256).to_le_bytes())
            .collect();
        dev.write(&bi, 0, &ids).unwrap();
        tot += p
            .time_inner(
                &[&bufs[(k * 7) % nbuf], &bx, &by, &tabs, &bi],
                &push,
                [512, 8, 1],
                1,
            )
            .unwrap();
    }
    println!("cold across buffers: {:.1} us", tot / 60.0 * 1e6);
}
