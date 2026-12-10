//! Draws identical to llama.cpp's sampler chain on real logits (tools/sampler-ref/build.sh).
#![cfg(feature = "golden")]

use rustico_engine::{Sampler, SamplerParams};
use std::path::PathBuf;

fn p1() -> PathBuf {
    std::env::var("RUSTICO_ACT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap()).join(".cache/rustico/act")
        })
        .join("p1")
}

fn logits() -> (usize, Vec<f32>) {
    let b = std::fs::read(p1().join("logits#0.bin")).expect("run tools/act-dump/dump-m2.sh");
    assert_eq!(&b[..4], b"RXA1");
    let nv = i64::from_le_bytes(b[8..16].try_into().unwrap()) as usize;
    let data = b[40..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    (nv, data)
}

#[test]
#[ignore]
fn sampler_matches_llama_cpp() {
    let (nv, logits) = logits();
    let rows: Vec<&[f32]> = logits.chunks_exact(nv).collect();
    let text =
        std::fs::read_to_string(p1().join("sampler.txt")).expect("run tools/sampler-ref/build.sh");
    let mut lines = text.lines();
    let mut n_cfg = 0;
    while let Some(head) = lines.next() {
        let f: Vec<&str> = head.split_whitespace().collect();
        assert_eq!(f[0], "cfg");
        let params = SamplerParams {
            temperature: f[1].parse().unwrap(),
            top_k: f[2].parse().unwrap(),
            top_p: f[3].parse().unwrap(),
            min_p: f[4].parse().unwrap(),
            min_keep: f[5].parse().unwrap(),
            seed: f[6].parse().unwrap(),
            ..SamplerParams::default()
        };
        let want: Vec<u32> = lines
            .next()
            .unwrap()
            .split_whitespace()
            .map(|t| t.parse().unwrap())
            .collect();
        let mut s = Sampler::new(params);
        let got: Vec<u32> = (0..want.len())
            .map(|i| s.sample(rows[i % rows.len()]))
            .collect();
        let same = got.iter().zip(&want).filter(|(a, b)| a == b).count();
        eprintln!("{params:?}: {same}/{} draws equal", want.len());
        assert_eq!(got, want, "{params:?}");
        n_cfg += 1;
    }
    assert!(n_cfg >= 8);
}
