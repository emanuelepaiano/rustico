//! `encode_debug <mmproj.gguf> <gray|white|black|cb|rainbow> <size>`: the synthetic images of
//! llama.cpp's `llama-mtmd-debug -p encode`, fed straight to the encoder (no normalization), and
//! the same summaries (sum, first and last values of some rows) to compare by eye or by script.
use rustico_vision::{VisionConfig, VisionEncoder, synthetic};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let f = rustico_gguf::GgufFile::open(&a[1]).unwrap();
    let cfg = VisionConfig::from_header(&f.header).unwrap();
    let enc = VisionEncoder::load(&f, &cfg).unwrap();
    let n: usize = a[3].parse().unwrap();
    let img = synthetic(&a[2], n);
    let t0 = std::time::Instant::now();
    let e = cfg.n_embd;
    enc.encode_traced(&img, &mut |name, v| {
        if name == "inp_pos_emb" || name == "layer_out-0" || name == "layer_out-26" || name == "out"
        {
            let w = if name == "out" { cfg.proj_dim } else { e };
            let rows: Vec<&[f32]> = v.chunks(w).collect();
            println!(
                "{name}  rows {}  sum = {:.6}",
                rows.len(),
                v.iter().map(|&x| x as f64).sum::<f64>()
            );
            for r in [0, 1, rows.len() - 1] {
                let r = &rows[r];
                println!(
                    "  [{:9.4} {:9.4} {:9.4} ... {:9.4} {:9.4} {:9.4}]",
                    r[0],
                    r[1],
                    r[2],
                    r[w - 3],
                    r[w - 2],
                    r[w - 1]
                );
            }
        }
    })
    .unwrap();
    eprintln!("encoded in {:.1} s", t0.elapsed().as_secs_f32());
}
