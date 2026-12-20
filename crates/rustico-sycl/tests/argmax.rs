//! `SyclBackend::top_k_rows(..., k = 1)` (device PickMerge + single D2H transfer) against the
//! host reference `rustico_backend::host::top_k`, including ties across chunk boundaries, single-
//! chunk rows, multi-row verification shapes, and all-negative rows. Skips on the host stub.
use rustico_backend::{Backend, host};
use rustico_sycl::{SyclBackend, is_stub};

#[test]
fn argmax_rows_matches_host_reference() {
    if is_stub() {
        return;
    }
    let dev: usize = std::env::var("RUSTICO_SYCL_DEVICE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let b = SyclBackend::new(dev).expect("sycl device");

    let mut s = 0x517c_c1b7_2722_0a95u64;
    let mut next_u32 = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 32) as u32
    };

    for (rows, cols) in [
        (1, 1),
        (1, 17),
        (3, 256),
        (2, 16384),
        (4, 16385),
        (8, 50000),
        (2, 248_320),
    ] {
        let mut data = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                // Row 0: discrete small integers to force frequent ties across chunks.
                // Later rows: all-negative values to check sentinel handling.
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
        let mut got = vec![Vec::new(); rows];
        b.top_k_rows(&buf, rows, cols, 1, &mut got).unwrap();
        for (r, row) in data.chunks_exact(cols).enumerate() {
            let want = host::top_k(row, 1);
            assert_eq!(
                got[r], want,
                "mismatch at rows={rows}, cols={cols}, row={r}"
            );
        }
    }
}
