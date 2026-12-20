//! `CudaBackend::top_k_rows` (GPU argmax and top-k, K1.1) against the host reference
//! `rustico_backend::host::top_k`, including ties across chunk boundaries, single-chunk rows,
//! multi-row verification shapes, all-negative rows, `k > cols`, and full Qwen4 vocab (248,320).
use rustico_backend::{Backend, host};
use rustico_cuda::CudaBackend;

#[test]
fn gpu_argmax_and_topk_match_host_reference() {
    let b = CudaBackend::new(0, 1 << 30).expect("cuda device");

    let mut s = 0x517c_c1b7_2722_0a95u64;
    let mut next_u32 = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 32) as u32
    };

    for (rows, cols, ks) in [
        (1, 1, &[1usize, 4][..]),
        (1, 17, &[1, 5, 17, 40]),
        (3, 256, &[1, 8, 40, 64]),
        (2, 4096, &[1, 8, 40]),
        (4, 4097, &[1, 8, 40]),
        (8, 50_000, &[1, 8, 40]),
        (2, 248_320, &[1, 8, 40, 64]),
    ] {
        let mut data = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                // Row 0: discrete small integers to force frequent ties across chunks.
                // Later rows: all-negative values + varied distribution to check sentinels.
                let v = if r == 0 {
                    ((next_u32() % 29) as f32) - 14.0
                } else {
                    -1000.0 - ((c % 97) as f32) - ((next_u32() % 13) as f32)
                };
                data.push(v);
            }
        }
        let mut buf = b.alloc(rows * cols).unwrap();
        b.upload(&data, &mut buf).unwrap();
        for &k in ks {
            let mut got = vec![Vec::new(); rows];
            b.top_k_rows(&buf, rows, cols, k, &mut got).unwrap();
            for (r, row) in data.chunks_exact(cols).enumerate() {
                let want = host::top_k(row, k);
                assert_eq!(
                    got[r], want,
                    "mismatch at rows={rows}, cols={cols}, k={k}, row={r}"
                );
            }
        }
    }
}
