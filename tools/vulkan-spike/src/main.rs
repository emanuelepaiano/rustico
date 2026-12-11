//! Spike M11 (Vulkan): `y = W x` with W in GGUF Q8_0 layout (blocks of 34 bytes: f16 scale +
//! 32 i8) as a WGSL compute shader, checked against an f32 CPU reference. The weights are read
//! straight from the GGUF layout (no repacking); a workgroup computes one row, reduced through
//! workgroup memory (no subgroup ops, so the shader is portable across vendors and wave sizes).
use std::time::Instant;
use wgpu::util::DeviceExt;

const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
struct P { m: u32, k: u32 }
@group(0) @binding(3) var<uniform> p: P;
var<workgroup> part: array<f32, 32>;

fn byte(i: u32) -> u32 { return (w[i >> 2u] >> ((i & 3u) * 8u)) & 255u; }

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x;
    let nb = p.k / 32u;
    var acc = 0.0;
    // lane l takes blocks l, l+32, ...
    for (var b = lid.x; b < nb; b += 32u) {
        let base = (row * nb + b) * 34u;
        let d = unpack2x16float(byte(base) | (byte(base + 1u) << 8u)).x;
        var s = 0.0;
        for (var i = 0u; i < 32u; i++) {
            let q = byte(base + 2u + i);
            let v = f32(i32(q << 24u) >> 24u);       // sign-extend the i8
            s += v * x[b * 32u + i];
        }
        acc += d * s;
    }
    part[lid.x] = acc;
    workgroupBarrier();
    for (var o = 16u; o > 0u; o >>= 1u) {
        if (lid.x < o) { part[lid.x] += part[lid.x + o]; }
        workgroupBarrier();
    }
    if (lid.x == 0u) { y[row] = part[0]; }
}
"#;

fn f16_bits(f: f32) -> u16 {
    // round-to-nearest-even f32 -> f16 for normal-range scales
    let b = f.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = b & 0x7f_ffff;
    if e <= 0 { return sign; }
    let mut h = ((e as u32) << 10) | (m >> 13);
    let rem = m & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) { h += 1; }
    sign | h as u16
}

fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = (((h >> 15) & 1) as u32, ((h >> 10) & 0x1f) as i32, (h & 0x3ff) as u32);
    let v = if e == 0 { (m as f32) * 2f32.powi(-24) } else { (1.0 + m as f32 / 1024.0) * 2f32.powi(e - 15) };
    if s == 1 { -v } else { v }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn main() {
    let (m, k) = (4096usize, 2048usize);
    let nb = k / 32;
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let mut w = Vec::with_capacity(m * nb * 34);
    let mut want = vec![0f32; m];
    let x: Vec<f32> = (0..k).map(|_| rng.next()).collect();
    for row in 0..m {
        let mut acc = 0f64;
        for b in 0..nb {
            let d = f16_bits(rng.next().abs() * 0.05 + 0.001);
            w.extend_from_slice(&d.to_le_bytes());
            let df = f16_to_f32(d) as f64;
            let mut s = 0f64;
            for i in 0..32 {
                let q = (rng.next() * 127.0) as i8;
                w.push(q as u8);
                s += q as f64 * x[b * 32 + i] as f64;
            }
            acc += df * s;
        }
        want[row] = acc as f32;
    }
    while w.len() % 4 != 0 { w.push(0); }

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).expect("no Vulkan adapter");
    let info = adapter.get_info();
    println!("adapter: {} ({:?}, {:?})", info.name, info.device_type, info.backend);
    let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();

    let buf = |label, data: &[u8], usage| dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: data, usage });
    let st = wgpu::BufferUsages::STORAGE;
    let bw = buf("w", &w, st);
    let bx = buf("x", bytemuck::cast_slice(&x), st);
    let by = buf("y", &vec![0u8; m * 4], st | wgpu::BufferUsages::COPY_SRC);
    let bp = buf("p", bytemuck::cast_slice(&[m as u32, k as u32]), wgpu::BufferUsages::UNIFORM);
    let rb = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: (m * 4) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });

    let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
    let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
    let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &pipe.get_bind_group_layout(0),
        entries: &[0, 1, 2, 3].map(|i| wgpu::BindGroupEntry { binding: i, resource: [&bw, &bx, &by, &bp][i as usize].as_entire_binding() }),
    });
    let run = |copy: bool| {
        let mut enc = dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(m as u32, 1, 1);
        }
        if copy { enc.copy_buffer_to_buffer(&by, 0, &rb, 0, (m * 4) as u64); }
        queue.submit([enc.finish()]);
    };
    run(true);
    let slice = rb.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
    dev.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
    let got: Vec<f32> = bytemuck::cast_slice(&slice.get_mapped_range().unwrap()).to_vec();
    let (mut max_abs, mut max_rel) = (0f32, 0f32);
    for (g, w) in got.iter().zip(&want) {
        let e = (g - w).abs();
        max_abs = max_abs.max(e);
        max_rel = max_rel.max(e / w.abs().max(1.0));
    }
    println!("Q8_0 matvec {m}x{k}: max abs err {max_abs:.3e}, max rel err {max_rel:.3e} (y[0]={} ref {})", got[0], want[0]);
    let t = Instant::now();
    let n = 20;
    for _ in 0..n { run(false); }
    dev.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
    let s = t.elapsed().as_secs_f64() / n as f64;
    println!("{:.2} ms/matvec, {:.2} GB/s of weights", s * 1e3, w.len() as f64 / s / 1e9);
    assert!(max_rel < 1e-3, "result differs from the reference");
}
