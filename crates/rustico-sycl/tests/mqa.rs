//! The device indexer and attention of NemoChonk against the CPU reference, and (ignored) what a
//! sparse attention layer takes on the model's sizes.

use std::time::Instant;

use rustico_cpu::reference::nemochonk::{indexer_scores, mqa_attend, top_cells};
use rustico_sycl::{DeviceBuf, SyclDevice, is_stub};
use rustico_vulkan::testutil::Rng;

const HEADS: usize = 16;
const DIM: usize = 256;
const INDEX_HEADS: usize = 4;
const INDEX_DIM: usize = 128;
const TOP_K: usize = 2048;

fn values(rng: &mut Rng, n: usize, amp: f32) -> Vec<f32> {
    (0..n)
        .map(|_| amp * ((rng.next_u64() % 100_000) as f32 / 50_000.0 - 1.0))
        .collect()
}

fn upload(dev: &SyclDevice, data: &[f32]) -> DeviceBuf {
    let b = dev.alloc(4 * data.len()).unwrap();
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    b.write(&bytes).unwrap();
    b
}

fn floats(b: &DeviceBuf, n: usize) -> Vec<f32> {
    let mut raw = vec![0u8; 4 * n];
    b.read(&mut raw).unwrap();
    raw.chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// A layer's cache and one token's queries, on both sides.
struct Layer {
    dev: SyclDevice,
    q: Vec<f32>,
    keys: Vec<f32>,
    vals: Vec<f32>,
    iq: Vec<f32>,
    weights: Vec<f32>,
    index: Vec<f32>,
    bufs: [DeviceBuf; 6],
    score: DeviceBuf,
    ids: DeviceBuf,
    scratch: DeviceBuf,
    out: DeviceBuf,
}

impl Layer {
    fn new(dev: SyclDevice, rng: &mut Rng, cells: usize) -> Self {
        let q = values(rng, HEADS * DIM, 0.6);
        let keys = values(rng, cells * DIM, 0.6);
        let vals = values(rng, cells * DIM, 1.0);
        let iq = values(rng, INDEX_HEADS * INDEX_DIM, 1.0);
        let weights = values(rng, INDEX_HEADS, 1.0);
        let index = values(rng, cells * INDEX_DIM, 1.0);
        let zeros = |n: usize| upload(&dev, &vec![0.0; n]);
        Self {
            bufs: [&q, &keys, &vals, &iq, &weights, &index].map(|v| upload(&dev, v)),
            score: zeros(cells),
            ids: zeros(TOP_K),
            scratch: zeros(HEADS * TOP_K),
            out: zeros(HEADS * DIM),
            dev,
            q,
            keys,
            vals,
            iq,
            weights,
            index,
        }
    }

    /// Scores on the device, selection on the host.
    fn select(&self) -> (Vec<f32>, Vec<u32>) {
        let cells = self.index.len() / INDEX_DIM;
        let [_, _, _, iq, w, index] = &self.bufs;
        self.dev
            .indexer_scores(iq, w, index, &self.score, INDEX_HEADS, INDEX_DIM, cells)
            .unwrap();
        let scores = floats(&self.score, cells);
        let top = top_cells(&scores, TOP_K)
            .iter()
            .map(|&c| c as u32)
            .collect();
        (scores, top)
    }

    fn attend(&self, cells: &[u32]) {
        let [q, k, v, ..] = &self.bufs;
        self.dev
            .mqa_attend(
                q,
                k,
                v,
                cells,
                &self.ids,
                &self.scratch,
                &self.out,
                HEADS,
                DIM,
            )
            .unwrap();
    }
}

fn worst(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    got.iter().zip(want).fold(0f32, |m, (a, b)| {
        assert!(a.is_finite());
        m.max((a - b).abs() / scale)
    })
}

#[test]
fn matches_the_cpu_reference() {
    if is_stub() {
        eprintln!("skipped: built without oneAPI");
        return;
    }
    let dev = SyclDevice::new(0).expect("device 0");
    let mut rng = Rng(0x6d71_6100_0000_0001);
    // one cell, a few, and more than the indexer keeps
    for cells in [1usize, 77, TOP_K, 5000] {
        let l = Layer::new(dev.clone(), &mut rng, cells);
        let (scores, top) = l.select();
        let want_scores = indexer_scores(&l.iq, &l.weights, &l.index, INDEX_DIM);
        let s = worst(&scores, &want_scores);
        let want_top = top_cells(&want_scores, TOP_K);
        assert_eq!(top.len(), cells.min(TOP_K));
        // cells at the edge of the cut may swap on rounding
        let differ = top
            .iter()
            .filter(|&&c| want_top.binary_search(&(c as usize)).is_err())
            .count();
        // the same cells for both, so that the attention is compared on its own
        let list: Vec<usize> = top.iter().map(|&c| c as usize).collect();
        l.attend(&top);
        let o = worst(
            &floats(&l.out, HEADS * DIM),
            &mqa_attend(&l.q, &l.keys, &l.vals, &list, DIM),
        );
        eprintln!("{cells} cells: scores {s:.1e}, {differ} other cells selected, output {o:.1e}");
        assert!(s <= 1e-5 && differ <= 2 && o <= 1e-4);
    }
}

/// `cargo test --release -p rustico-sycl --test mqa -- --ignored --nocapture`
#[test]
#[ignore = "measurement, needs the GPU"]
fn time_of_a_model_layer() {
    assert!(!is_stub(), "built without oneAPI");
    let dev = SyclDevice::new(0).expect("device 0");
    let mut rng = Rng(0x6d71_6100_0000_0002);
    for cells in [256usize, 2048, 8192, 32768] {
        let l = Layer::new(dev.clone(), &mut rng, cells);
        let once = || {
            let all: Vec<u32>;
            let top = if cells > TOP_K {
                all = l.select().1;
                &all
            } else {
                all = (0..cells as u32).collect();
                &all
            };
            l.attend(top);
            l.dev.wait().unwrap();
        };
        for _ in 0..5 {
            once();
        }
        for run in 0..3 {
            let t = Instant::now();
            for _ in 0..100 {
                once();
            }
            println!(
                "run {run}: {cells} cells {:.3} ms a layer",
                t.elapsed().as_secs_f64() * 10.0
            );
        }
    }
}
