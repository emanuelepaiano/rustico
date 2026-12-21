//! Device, streams, events, pinned memory and the memory pool on the real GPU. Every test is
//! skipped (passes with a note) when there is no CUDA device.

use std::time::Instant;

use rustico_cuda::{CudaError, Device, MemPool, size_class};

fn device() -> Option<Device> {
    if Device::count() == 0 {
        eprintln!("no CUDA device: skipped");
        return None;
    }
    Some(Device::new(0).unwrap())
}

#[test]
fn device_info() {
    let Some(d) = device() else { return };
    let i = d.info();
    assert!(i.compute_capability.0 >= 5 && i.sm_count > 0 && i.total_mem > 0);
    let (free, total) = d.mem_info().unwrap();
    assert!(free <= total && total == i.total_mem);
    assert!(matches!(Device::new(99), Err(CudaError::NoDevice(99))));
}

#[test]
fn transfers_round_trip() {
    let Some(d) = device() else { return };
    let s = d.new_stream().unwrap();
    let pool = MemPool::new(&d, 64 << 20);
    let data: Vec<f32> = (0..10_000).map(|i| i as f32 * 0.5 - 7.0).collect();

    // Pageable.
    let mut a = pool.alloc(data.len() * 4, &s).unwrap();
    a.upload(&data, &s).unwrap();
    let mut back = vec![0.0f32; data.len()];
    a.download(&mut back, &s).unwrap();
    assert_eq!(back, data);

    // Pinned, asynchronous both ways.
    let mut pin = d.alloc_pinned::<f32>(data.len()).unwrap();
    assert!(pin.as_slice().unwrap().iter().all(|&v| v == 0.0));
    pin.as_mut_slice().unwrap().copy_from_slice(&data);
    let mut b = pool.alloc(data.len() * 4, &s).unwrap();
    b.upload_pinned(&pin, &s).unwrap();
    let mut out = d.alloc_pinned::<f32>(data.len()).unwrap();
    b.download_pinned(&mut out, &s).unwrap();
    s.synchronize().unwrap(); // the read does not wait for the copy by itself
    assert_eq!(out.as_slice().unwrap(), &data[..]);

    // Device to device, zeroing, and size checks.
    let mut c = pool.alloc_zeros::<f32>(data.len(), &s).unwrap();
    c.download(&mut back, &s).unwrap();
    assert!(back.iter().all(|&v| v == 0.0));
    c.copy_from(&a, 400, &s).unwrap();
    c.download(&mut back[..200], &s).unwrap();
    assert_eq!(&back[..100], &data[..100]);
    assert_eq!(back[100], 0.0);
    assert!(matches!(
        c.upload(&vec![0.0f32; data.len() + 1], &s),
        Err(CudaError::Size { .. })
    ));
    assert_eq!(c.len_of::<f32>(), data.len());
}

#[test]
fn streams_and_events_order_work() {
    let Some(d) = device() else { return };
    let (s1, s2) = (d.new_stream().unwrap(), d.new_stream().unwrap());
    let pool = MemPool::new(&d, 512 << 20);
    let n = 16 << 20; // 64 MB of f32: long enough for the copy to be in flight
    let mut pin = d.alloc_pinned::<f32>(n).unwrap();
    pin.as_mut_slice()
        .unwrap()
        .iter_mut()
        .enumerate()
        .for_each(|(i, v)| *v = i as f32);
    let (t0, t1, done) = (
        d.new_event(true).unwrap(),
        d.new_event(true).unwrap(),
        d.new_event(false).unwrap(),
    );
    let mut a = pool.alloc(n * 4, &s1).unwrap();
    s1.record(&t0).unwrap();
    a.upload_pinned(&pin, &s1).unwrap();
    s1.record(&t1).unwrap();
    s1.record(&done).unwrap();
    // s2 copies a → b only after the upload on s1.
    s2.wait(&done).unwrap();
    let mut b = pool.alloc(n * 4, &s2).unwrap();
    b.copy_from(&a, n * 4, &s2).unwrap();
    let mut out = vec![0.0f32; n];
    b.download(&mut out, &s2).unwrap();
    assert!(out.iter().enumerate().all(|(i, &v)| v == i as f32));
    assert!(done.is_complete().unwrap());
    let ms = t0.elapsed_ms(&t1).unwrap();
    eprintln!(
        "64 MB H2D pinned: {ms:.2} ms ({:.1} GB/s)",
        (n * 4) as f64 / ms as f64 / 1e6
    );
    assert!(ms > 0.0);
}

#[test]
fn pool_reuses_blocks_and_respects_budget() {
    let Some(d) = device() else { return };
    let s = d.new_stream().unwrap();
    let pool = MemPool::new(&d, 4 << 20);

    let a = pool.alloc(1000, &s).unwrap();
    assert_eq!(pool.stats().in_use, size_class(1000));
    drop(a);
    let st = pool.stats();
    assert_eq!((st.in_use, st.cached, st.misses), (0, 1024, 1));
    let b = pool.alloc(900, &s).unwrap(); // same class: from the cache
    let st = pool.stats();
    assert_eq!(
        (st.hits, st.misses, st.cached, st.reserved),
        (1, 1, 0, 1024)
    );

    // 4 MB block (with K1 64 KiB mid-tier, 3 MB stays 3 MB; 4 MB fills the budget): over budget
    // with the 1 KB block in use.
    assert!(matches!(
        pool.alloc(4 << 20, &s),
        Err(CudaError::OutOfBudget { .. })
    ));
    drop(b);
    // Now the cached 1 KB block is released to make room.
    let big = pool.alloc(4 << 20, &s).unwrap();
    let st = pool.stats();
    assert_eq!((st.reserved, st.cached, st.in_use), (4 << 20, 0, 4 << 20));
    assert!(matches!(
        pool.alloc(1, &s),
        Err(CudaError::OutOfBudget { .. })
    ));
    drop(big);
    // A 1 MB request does not take the cached 4 MB block (small blocks stay small): the cache
    // is released to make room for a new one.
    let small = pool.alloc(1 << 20, &s).unwrap();
    assert_eq!(pool.stats().reserved, 1 << 20);
    drop(small);
    pool.trim();
    let st = pool.stats();
    assert_eq!((st.reserved, st.cached, st.peak_in_use), (0, 0, 4 << 20));
}

/// Cost of an allocation served by the cache versus one from the driver (`cuMemAllocAsync`).
#[test]
#[ignore = "micro-benchmark"]
fn bench_pool_alloc() {
    let Some(d) = device() else { return };
    let s = d.new_stream().unwrap();
    let pool = MemPool::new(&d, 1 << 30);
    const N: usize = 10_000;
    for bytes in [4 << 10, 8 << 20] {
        drop(pool.alloc(bytes, &s).unwrap());
        let t = Instant::now();
        for _ in 0..N {
            drop(pool.alloc(bytes, &s).unwrap());
        }
        let hit = t.elapsed().as_secs_f64() / N as f64;
        let t = Instant::now();
        for _ in 0..N {
            drop(pool.alloc(bytes, &s).unwrap());
            pool.trim();
        }
        s.synchronize().unwrap();
        let miss = t.elapsed().as_secs_f64() / N as f64;
        println!(
            "{:>8} bytes: cache {:.2} µs, driver alloc+free {:.2} µs",
            bytes,
            hit * 1e6,
            miss * 1e6
        );
    }
}
