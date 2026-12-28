//! `CudaBackend::top_k_rows` (GPU argmax and top-k, K1.1) against the host reference
//! `rustico_backend::host::top_k`, including ties across chunk boundaries, single-chunk rows,
//! multi-row verification shapes, all-negative rows, `k > cols`, and full Qwen4 vocab (248,320).
use rustico_backend::{Backend, host};
use rustico_cuda::{CudaBackend, Device};

#[test]
fn gpu_argmax_and_topk_match_host_reference() {
    if Device::count() == 0 {
        eprintln!("no CUDA device: skipped");
        return;
    }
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

#[test]
fn matmul_draft_top_k_matches_sub_vocab_and_special_window() {
    use rustico_backend::QTensor;
    use rustico_gguf::GgmlType;

    if Device::count() == 0 {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let b = CudaBackend::new(0, 1 << 30).expect("cuda device");
    let cols = 256usize;
    let vocab = 80_000usize;
    let dt = 65_536usize;
    let special_base = 75_000u32;

    // F32 weights with known row dot products against `x = [1, 0, ..., 0]`:
    //   - row `i < dt`: w[i, 0] = (i % 97) * 0.01
    //   - row `12_345` (in sub-vocab): 10.0
    //   - row `75_042` (in special window `[75_000, 75_128)`): 15.0 (highest overall!)
    //   - row `78_000` (outside sub-vocab and special window): 25.0 (must be ignored by draft!)
    let mut w_f32 = vec![0.0f32; vocab * cols];
    for r in 0..vocab {
        w_f32[r * cols] = ((r % 97) as f32) * 0.01;
    }
    w_f32[12_345 * cols] = 10.0;
    w_f32[75_042 * cols] = 15.0;
    w_f32[78_000 * cols] = 25.0;
    let w_bytes: Vec<u8> = w_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let qt = QTensor::new("output.weight", GgmlType::F32, [cols, vocab, 1], &w_bytes).unwrap();
    let w = b.prepare_matrix(&qt).unwrap();

    let mut x_host = vec![0.0f32; cols];
    x_host[0] = 1.0;
    let mut x = b.alloc(cols).unwrap();
    b.upload(&x_host, &mut x).unwrap();
    let mut logits = b.alloc(vocab).unwrap();

    // Without special window: row 12_345 (10.0) wins; rows >= dt are excluded.
    let mut out1 = [Vec::new()];
    b.matmul_draft_top_k(&w, &x, &mut logits, 1, vocab, 1, None, &mut out1)
        .unwrap();
    assert_eq!(out1[0], vec![(12_345, 10.0)]);

    // With special window at 75_000: row 75_042 (15.0) is remapped to its real vocab id and beats 12_345;
    // row 78_000 (25.0) outside both windows is still excluded.
    let mut out_k = [Vec::new()];
    b.matmul_draft_top_k(
        &w,
        &x,
        &mut logits,
        1,
        vocab,
        8,
        Some(special_base),
        &mut out_k,
    )
    .unwrap();
    assert_eq!(out_k[0].len(), 8);
    assert_eq!(out_k[0][0], (75_042, 15.0));
    assert_eq!(out_k[0][1], (12_345, 10.0));
    assert!(
        out_k[0]
            .iter()
            .all(|&(id, _)| (id as usize) < dt || (id >= special_base && id < special_base + 128))
    );
}
