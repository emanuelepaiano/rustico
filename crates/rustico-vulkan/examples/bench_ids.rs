//! Expert-indexed matvec timing at the shapes of the MoE of the model: `n_used` experts of
//! `rows × cols` out of 256, IQ3_S weights.
use rustico_vulkan::testutil::{Rng, pick, random_weights};

fn main() {
    let dev = pick().expect("no GPU");
    let mut rng = Rng(5);
    let tabs = dev
        .alloc_device(4 * rustico_vulkan::tables::WORDS as u64)
        .unwrap();
    dev.write(&tabs, 0, &rustico_vulkan::tables::iq_tables())
        .unwrap();
    for (name, rows, cols, ex) in [
        ("gate/up", 512usize, 2048usize, 256usize),
        ("down", 2048, 512, 256),
    ] {
        let (w, _, _) = random_weights("iq3_s", rows * ex, cols, &mut rng);
        let bw = dev.alloc_device(w.len() as u64).unwrap();
        dev.write(&bw, 0, &w).unwrap();
        let x: Vec<u8> = (0..8 * cols * 4).map(|_| 0u8).collect();
        let (bx, by) = (
            dev.alloc_device(x.len() as u64).unwrap(),
            dev.alloc_device((8 * rows * 4) as u64).unwrap(),
        );
        dev.write(&bx, 0, &x).unwrap();
        let ids: Vec<u8> = (0..8u32).flat_map(|i| (i * 31).to_le_bytes()).collect();
        let bi = dev.alloc_device(32).unwrap();
        dev.write(&bi, 0, &ids).unwrap();
        let p = dev.pipeline("matvec_iq3_s_ids", 5, 12, Some(32)).unwrap();
        let mut push = (rows as u32).to_le_bytes().to_vec();
        push.extend_from_slice(&(cols as u32).to_le_bytes());
        push.extend_from_slice(&(if name == "down" { 1u32 } else { 8 }).to_le_bytes());
        let t = p
            .time(&[&bw, &bx, &by, &tabs, &bi], &push, [rows as u32, 8, 1], 50)
            .unwrap();
        println!("{name}: {rows}x{cols} x8 experts (warm): {:.1} us", t * 1e6);
        // cold: other experts every time, one dispatch per submission
        let mut tot = 0.0;
        for k in 0..20u32 {
            let ids: Vec<u8> = (0..8u32)
                .flat_map(|i| ((k * 8 + i * 7) % 256).to_le_bytes())
                .collect();
            dev.write(&bi, 0, &ids).unwrap();
            tot += p
                .time_inner(&[&bw, &bx, &by, &tabs, &bi], &push, [rows as u32, 8, 1], 1)
                .unwrap();
        }
        println!("{name}: cold single dispatches: {:.1} us", tot / 20.0 * 1e6);
    }
}
