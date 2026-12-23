//! The device kernels of NemoChonk's experts against the CPU ones, and (ignored) what a layer
//! split between device and host costs.

use std::time::Instant;

use rustico_cpu::kernels::experts::{ExpertTensor, Pair};
use rustico_cpu::kernels::mxfp4::LatentExperts;
use rustico_cpu::threads::ThreadPool;
use rustico_gguf::GgmlType;
use rustico_sycl::{DeviceBuf, QuantType, SyclDevice, is_stub, mxfp4_scratch_bytes};
use rustico_vulkan::testutil::{Rng, random_weights};

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn upload(dev: &SyclDevice, data: &[u8]) -> DeviceBuf {
    let b = dev.alloc(data.len()).unwrap();
    b.write(data).unwrap();
    b
}

fn floats(b: &DeviceBuf, n: usize) -> Vec<f32> {
    let mut raw = vec![0u8; 4 * n];
    b.read(&mut raw).unwrap();
    raw.chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Random MXFP4 blocks with scales around those of the model.
fn mxfp4(rng: &mut Rng, values: usize) -> Vec<u8> {
    let mut w = Vec::with_capacity(values / 32 * 17);
    for _ in 0..values / 32 {
        w.push(118 + (rng.next_u64() % 6) as u8);
        w.extend((0..16).map(|_| rng.next_u64() as u8));
    }
    w
}

fn activations(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| (rng.next_u64() % 2001) as f32 / 1000.0 - 1.0)
        .collect()
}

#[test]
fn experts_match_the_cpu_kernels() {
    if is_stub() {
        eprintln!("skipped: built without oneAPI");
        return;
    }
    let (latent, hidden, n_expert, limit) = (768usize, 4096usize, 4usize, 16.0f32);
    let mut rng = Rng(0x4d58_4650_3421_0001);
    let up = mxfp4(&mut rng, n_expert * hidden * latent);
    let down = mxfp4(&mut rng, n_expert * hidden * latent);
    let tokens = 3usize;
    let mut x = activations(&mut rng, tokens * latent);
    // a zero block
    x[32..64].fill(0.0);
    let ids = [3u32, 0, 2, 1, 3];
    let of = [0u32, 0, 1, 2, 2];

    let tensor = |rows, cols, data| ExpertTensor {
        ty: GgmlType::MXFP4,
        rows,
        cols,
        data,
    };
    let pairs: Vec<Pair> = ids
        .iter()
        .enumerate()
        .map(|(slot, &expert)| Pair {
            expert,
            token: of[slot],
            slot: slot as u32,
        })
        .collect();
    let mut want = vec![0f32; ids.len() * latent];
    LatentExperts::new(ThreadPool::new(4, None)).run(
        &tensor(hidden, latent, &up[..]),
        &tensor(latent, hidden, &down[..]),
        limit,
        &x,
        &pairs,
        &mut want,
    );

    let dev = SyclDevice::new(0).expect("device 0");
    let (up, down) = (upload(&dev, &up), upload(&dev, &down));
    let xb = upload(&dev, &bytes(&x));
    let out = dev.alloc(4 * ids.len() * latent).unwrap();
    let scratch = dev
        .alloc(mxfp4_scratch_bytes(latent, hidden, ids.len(), tokens))
        .unwrap();
    let pair_buf = dev.alloc(8 * ids.len()).unwrap();
    let list: Vec<(u32, u32)> = ids.iter().copied().zip(of).collect();
    dev.mxfp4_experts(
        &up, &down, latent, hidden, &list, tokens, &xb, &out, &pair_buf, &scratch, limit,
    )
    .unwrap();
    let got = floats(&out, ids.len() * latent);
    // every pair alone, with only its token's vector: the same bits
    for (i, &(e, t)) in list.iter().enumerate() {
        let t = t as usize;
        let one = upload(&dev, &bytes(&x[t * latent..(t + 1) * latent]));
        let alone = dev.alloc(4 * latent).unwrap();
        dev.mxfp4_experts(
            &up,
            &down,
            latent,
            hidden,
            &[(e, 0)],
            1,
            &one,
            &alone,
            &pair_buf,
            &scratch,
            limit,
        )
        .unwrap();
        let same = floats(&alone, latent)
            .iter()
            .zip(&got[i * latent..(i + 1) * latent])
            .all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same, "pair {i} differs in a batch");
    }
    for (i, (g, w)) in got.chunks(latent).zip(want.chunks(latent)).enumerate() {
        let scale = w.iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst = g.iter().zip(w).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(g.iter().all(|v| v.is_finite()));
        eprintln!("expert {}: max |diff| / max {:.1e}", ids[i], worst / scale);
        // the float sums run in another order (and the device's tanh differs), so a hidden
        // activation can round to the next Q8 step
        assert!(
            worst <= 5e-3 * scale,
            "expert {}: {worst} of {scale}",
            ids[i]
        );
    }
}

/// `cargo test --release -p rustico-sycl --test mxfp4_experts -- --ignored --nocapture`
#[test]
#[ignore = "measurement, needs the GPU"]
fn costs_of_a_layer_split_between_device_and_host() {
    assert!(!is_stub(), "built without oneAPI");
    const LAYERS: usize = 28;
    let (n_embd, latent, hidden, n_used) = (3072usize, 768usize, 4096usize, 10usize);
    let mut rng = Rng(0x4d58_4650_3421_0002);
    let dev = SyclDevice::new(0).expect("device 0");
    // the dense matrices around the experts, Q6_K as in the model
    let down_w = upload(&dev, &random_weights("q6_k", latent, n_embd, &mut rng).0);
    let up_w = upload(&dev, &random_weights("q6_k", n_embd, latent, &mut rng).0);
    let x = upload(&dev, &bytes(&activations(&mut rng, n_embd)));
    let l = dev.alloc(4 * latent).unwrap();
    let back = dev.alloc(4 * latent).unwrap();
    back.write(&bytes(&activations(&mut rng, latent))).unwrap();
    let y = dev.alloc(4 * n_embd).unwrap();

    // one token: per layer the latent projection, then the way back from the latent space
    let token = |exchange: bool, host_work: f64| {
        let mut host = vec![0u8; 4 * latent];
        for _ in 0..LAYERS {
            dev.matvec(QuantType::Q6K, &down_w, &x, &l, latent, n_embd, 1, None)
                .unwrap();
            if exchange {
                // the host reads the latent, and writes the experts' sum
                l.read(&mut host).unwrap();
                // the CPU experts' turn: the device has nothing to do meanwhile
                let t = Instant::now();
                while t.elapsed().as_secs_f64() < host_work * 1e-3 {}
                back.write_async(&host).unwrap();
            }
            dev.matvec(QuantType::Q6K, &up_w, &back, &y, n_embd, latent, 1, None)
                .unwrap();
        }
        dev.wait().unwrap();
    };
    let time = |f: &dyn Fn(), n: usize| {
        for _ in 0..5 {
            f();
        }
        let t = Instant::now();
        for _ in 0..n {
            f();
        }
        t.elapsed().as_secs_f64() * 1e3 / n as f64
    };
    for run in 0..3 {
        let without = time(&|| token(false, 0.0), 50);
        let with = time(&|| token(true, 0.0), 50);
        println!(
            "run {run}: {LAYERS} layers without exchange {without:.2} ms, with {with:.2} ms: \
             {:.0} µs per exchange",
            (with - without) * 1e3 / LAYERS as f64
        );
        for host_work in [1.0, 2.5] {
            let busy = time(&|| token(true, host_work), 20);
            println!(
                "run {run}: with {host_work} ms of host work per layer, {:.0} µs per exchange",
                (busy - without - LAYERS as f64 * host_work) * 1e3 / LAYERS as f64
            );
        }
    }

    // ten resident experts on the device, out of 64 so they are not all in its caches
    let n_expert = 64;
    let up = upload(&dev, &mxfp4(&mut rng, n_expert * hidden * latent));
    let down = upload(&dev, &mxfp4(&mut rng, n_expert * hidden * latent));
    let out = dev.alloc(4 * n_used * latent).unwrap();
    let scratch = dev
        .alloc(mxfp4_scratch_bytes(latent, hidden, n_used, 1))
        .unwrap();
    let pair_buf = dev.alloc(8 * n_used).unwrap();
    let next = std::cell::Cell::new(0u32);
    let layer = || {
        let ids: Vec<(u32, u32)> = (0..n_used as u32)
            .map(|i| ((next.get() + i) % n_expert as u32, 0))
            .collect();
        next.set(next.get() + n_used as u32);
        dev.mxfp4_experts(
            &up, &down, latent, hidden, &ids, 1, &back, &out, &pair_buf, &scratch, 16.0,
        )
        .unwrap();
        dev.wait().unwrap();
    };
    let weights = (n_used * 2 * hidden * latent / 32 * 17) as f64;
    for run in 0..3 {
        let ms = time(&layer, 100);
        println!(
            "run {run}: {n_used} experts on the device {ms:.2} ms a layer, {:.1} GB/s",
            weights / ms / 1e6
        );
    }
}
