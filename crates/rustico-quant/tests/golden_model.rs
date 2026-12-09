//! Dequantizes the first and last row of every tensor of the reference model and checks that
//! all values are finite. Run with
//! `RUSTICO_MODELS=… cargo test -p rustico-quant --features golden -- --ignored`.
#![cfg(feature = "golden")]

use std::collections::BTreeMap;

use rustico_gguf::GgufModel;
use rustico_quant::{dequantize, is_supported};

#[test]
#[ignore]
fn every_tensor_of_the_reference_model() {
    let dir = std::env::var("RUSTICO_MODELS").expect("RUSTICO_MODELS not set");
    let path = format!("{dir}/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf");
    let m = GgufModel::open(std::path::Path::new(&path)).unwrap();
    // type -> (tensors, values, sum of squares)
    let mut stats: BTreeMap<String, (usize, usize, f64)> = BTreeMap::new();
    for t in m.tensors() {
        assert!(
            is_supported(t.ty),
            "{}: {} unsupported",
            t.name,
            t.ty.name()
        );
        let data = m.tensor_data(&t.name).unwrap();
        let row_len = t.dims[0] as usize;
        let row_bytes = t.ty.row_bytes(t.dims[0]).unwrap() as usize;
        let n_rows = data.len() / row_bytes;
        assert_eq!(n_rows * row_bytes, data.len(), "{}", t.name);
        let mut y = vec![0.0f32; row_len];
        let e = stats.entry(t.ty.name().to_string()).or_default();
        e.0 += 1;
        for r in [0, n_rows - 1] {
            dequantize(t.ty, &data[r * row_bytes..(r + 1) * row_bytes], &mut y).unwrap();
            for (i, v) in y.iter().enumerate() {
                assert!(v.is_finite(), "{} row {r} [{i}] = {v}", t.name);
            }
            e.1 += y.len();
            e.2 += y.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>();
        }
    }
    for (ty, (n, v, ss)) in stats {
        eprintln!("{ty:8} {n:4} tensors, rms {:.4}", (ss / v as f64).sqrt());
    }
}
