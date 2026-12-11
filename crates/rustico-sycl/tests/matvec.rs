//! Q8_0 matvec of the SYCL library against a scalar f64 reference. Runs on the host stub when
//! oneAPI is absent (then it checks the FFI layer and the reference only, see `is_stub`).
use rustico_sycl::{SyclDevice, is_stub};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f32(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
}

fn f16_bits(v: f32) -> u16 {
    // exact for the positive normal values used here: same mantissa top bits, rebiased exponent
    let b = v.to_bits();
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    assert!((1..31).contains(&e));
    ((e as u16) << 10) | ((b >> 13) & 0x3ff) as u16
}

fn f16_to_f32(h: u16) -> f32 {
    let e = ((h >> 10) & 31) as i32;
    let m = (h & 1023) as f32;
    (1.0 + m / 1024.0) * 2f32.powi(e - 15)
}

#[test]
fn q8_0_matvec_matches_the_reference() {
    let dev = SyclDevice::new(0).expect("device 0");
    println!("stub: {}", is_stub());
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for (rows, cols, tokens) in [
        (1usize, 32usize, 1usize),
        (7, 64, 3),
        (100, 2048, 5),
        (513, 96, 2),
    ] {
        let nb = cols / 32;
        let mut w = Vec::with_capacity(rows * nb * 34);
        let mut deq = vec![0f64; rows * cols];
        for r in 0..rows {
            for b in 0..nb {
                let s = 0.01 + (rng.next() % 1000) as f32 / 1000.0 * 0.5;
                let h = f16_bits(s);
                let d = f16_to_f32(h) as f64;
                w.extend_from_slice(&h.to_le_bytes());
                for k in 0..32 {
                    let q = (rng.next() % 256) as u8 as i8;
                    w.push(q as u8);
                    deq[r * cols + b * 32 + k] = d * q as f64;
                }
            }
        }
        let x: Vec<f32> = (0..tokens * cols).map(|_| rng.f32()).collect();
        let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (bw, bx, by) = (
            dev.alloc(w.len()).unwrap(),
            dev.alloc(xb.len()).unwrap(),
            dev.alloc(4 * tokens * rows).unwrap(),
        );
        bw.write(&w).unwrap();
        bx.write(&xb).unwrap();
        dev.matvec_q8_0(&bw, &bx, &by, rows, cols, tokens).unwrap();
        dev.wait().unwrap();
        let mut out = vec![0u8; 4 * tokens * rows];
        by.read(&mut out).unwrap();
        let got: Vec<f32> = out
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut worst = 0f64;
        let mut scale = 1e-9f64;
        for t in 0..tokens {
            for r in 0..rows {
                let want: f64 = (0..cols)
                    .map(|c| deq[r * cols + c] * x[t * cols + c] as f64)
                    .sum();
                worst = worst.max((got[t * rows + r] as f64 - want).abs());
                scale = scale.max(want.abs());
            }
        }
        println!(
            "rows {rows} cols {cols} tokens {tokens}: max relative error {:.2e}",
            worst / scale
        );
        assert!(worst / scale < 1e-4, "error {}", worst / scale);
    }
}
