//! The kernels built by build.rs load and run on the GPU (skipped without a device).
//! With `RUSTICO_NVRTC=1` at build time the same tests exercise the NVRTC fallback.

use rustico_cuda::{Device, KernelBuild, Kernels, MemPool, kernel_build, ops};

fn device() -> Option<Device> {
    if Device::count() == 0 {
        eprintln!("no CUDA device: skipped");
        return None;
    }
    Some(Device::new(0).unwrap())
}

#[test]
fn util_kernels_match_cpu() {
    let Some(d) = device() else { return };
    eprintln!("kernels built as {:?}", kernel_build());
    if let KernelBuild::Fatbin(a) = kernel_build() {
        assert!(!a.is_empty());
    }
    let k = Kernels::load(&d).unwrap();
    let s = d.new_stream().unwrap();
    let pool = MemPool::new(&d, 256 << 20);
    // Not a multiple of the block size, and larger than one grid (grid-stride loop).
    let n = 3 * 8 * 256 * d.info().sm_count as usize + 77;
    let xs: Vec<f32> = (0..n).map(|i| (i % 1000) as f32 * 0.25 - 100.0).collect();

    let mut x = pool.alloc(n * 4, &s).unwrap();
    x.upload(&xs, &s).unwrap();
    let mut y = pool.alloc((n + 5) * 4, &s).unwrap();
    ops::fill_f32(&k, &mut y, 1.5, n + 5, &s).unwrap();
    ops::fill_f32(&k, &mut y, -2.0, n, &s).unwrap();
    ops::axpy_f32(&k, &mut y, &x, 0.5, n, &s).unwrap();

    let mut got = vec![0.0f32; n + 5];
    y.download(&mut got, &s).unwrap();
    for i in 0..n {
        assert_eq!(got[i], 0.5f32.mul_add(xs[i], -2.0), "element {i}");
    }
    assert!(got[n..].iter().all(|&v| v == 1.5));
    // Size checks happen before the launch.
    assert!(ops::axpy_f32(&k, &mut y, &x, 1.0, n + 1, &s).is_err());
}
