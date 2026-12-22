//! The device GDP layer against the CPU reference, one token at a time and many at once, and
//! (ignored) what it takes on the model's sizes.

use std::time::Instant;

use rustico_cpu::reference::nemochonk::{GdpDims, GdpInputs, GdpWeights, gdp_token};
use rustico_sycl::{DeviceBuf, GdpBuffers, SyclDevice, gdp_scratch_len, is_stub};
use rustico_vulkan::testutil::Rng;

/// The released model's GDP layers.
fn model_dims() -> GdpDims {
    GdpDims {
        groups: 24,
        state: 128,
        value: 64,
        steps: 3,
        kernel: 4,
        decay_min: None,
        rms_eps: 1e-5,
    }
}

fn values(rng: &mut Rng, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..n)
        .map(|_| lo + (hi - lo) * (rng.next_u64() % 100_000) as f32 / 100_000.0)
        .collect()
}

fn upload(dev: &SyclDevice, data: &[f32]) -> DeviceBuf {
    let b = dev.alloc(4 * data.len()).unwrap();
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    b.write(&bytes).unwrap();
    b
}

fn floats(b: &DeviceBuf, n: usize) -> Vec<f32> {
    let mut raw = vec![0u8; 4 * n];
    b.read(&mut raw).unwrap();
    raw.chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

struct Weights {
    conv: Vec<f32>,
    dt: Vec<f32>,
    a: Vec<f32>,
    norm: Vec<f32>,
}

impl Weights {
    fn random(rng: &mut Rng, d: &GdpDims) -> Self {
        Self {
            conv: values(rng, d.channels() * d.kernel, -0.6, 0.6),
            dt: values(rng, d.groups, -0.1, 0.1),
            a: values(rng, d.groups, -0.5, -0.1),
            norm: values(rng, d.groups * d.value, 0.8, 1.2),
        }
    }
}

/// The inputs of one token.
struct Token {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    gate: Vec<f32>,
}

impl Token {
    fn random(rng: &mut Rng, d: &GdpDims) -> Self {
        let (g, n, v, s) = (d.groups, d.state, d.value, d.steps);
        Self {
            q: values(rng, g * n, -1.0, 1.0),
            k: values(rng, g * s * n, -1.0, 1.0),
            v: values(rng, g * s * v, -1.0, 1.0),
            alpha: values(rng, g, -1.0, 1.0),
            beta: values(rng, g * s, -2.0, 2.0),
            gate: values(rng, g * v, -2.0, 2.0),
        }
    }
}

/// Device buffers for calls of up to `tokens` tokens.
struct Device {
    dev: SyclDevice,
    d: GdpDims,
    w: [DeviceBuf; 4],
    conv_state: DeviceBuf,
    ssm: DeviceBuf,
    scratch: DeviceBuf,
    out: DeviceBuf,
}

impl Device {
    fn new(dev: SyclDevice, d: GdpDims, w: &Weights, tokens: usize) -> Self {
        let zeros = |n: usize| upload(&dev, &vec![0.0; n]);
        Self {
            w: [&w.conv, &w.dt, &w.a, &w.norm].map(|v| upload(&dev, v)),
            conv_state: zeros(d.channels() * (d.kernel - 1)),
            ssm: zeros(d.groups * d.state * d.state),
            scratch: zeros(gdp_scratch_len(&d, tokens)),
            out: zeros(tokens * d.groups * d.value),
            dev,
            d,
        }
    }

    /// The inputs of several tokens, row after row.
    fn inputs(&self, t: &[Token]) -> [DeviceBuf; 6] {
        let cat = |f: fn(&Token) -> &[f32]| {
            upload(
                &self.dev,
                &t.iter().flat_map(|t| f(t).to_vec()).collect::<Vec<_>>(),
            )
        };
        [
            cat(|t| &t.q),
            cat(|t| &t.k),
            cat(|t| &t.v),
            cat(|t| &t.alpha),
            cat(|t| &t.beta),
            cat(|t| &t.gate),
        ]
    }

    fn run(&self, i: &[DeviceBuf; 6], tokens: usize) {
        let b = GdpBuffers {
            q: &i[0],
            k: &i[1],
            v: &i[2],
            alpha: &i[3],
            beta: &i[4],
            gate: &i[5],
            conv: &self.w[0],
            dt: &self.w[1],
            a: &self.w[2],
            norm: &self.w[3],
            conv_state: &self.conv_state,
            ssm: &self.ssm,
            scratch: &self.scratch,
            out: &self.out,
        };
        self.dev.gdp(&self.d, &b, tokens).unwrap();
    }
}

fn worst(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    got.iter().zip(want).fold(0f32, |m, (a, b)| {
        assert!(a.is_finite());
        m.max((a - b).abs() / scale)
    })
}

#[test]
fn matches_the_cpu_reference_for_any_split_of_the_tokens() {
    if is_stub() {
        eprintln!("skipped: built without oneAPI");
        return;
    }
    // fewer groups than the model, everything else the same
    let d = GdpDims {
        groups: 3,
        ..model_dims()
    };
    let mut rng = Rng(0x6770_6400_0000_0001);
    let w = Weights::random(&mut rng, &d);
    let tokens: Vec<Token> = (0..12).map(|_| Token::random(&mut rng, &d)).collect();

    let mut conv_state = vec![0.0; d.channels() * (d.kernel - 1)];
    let mut ssm = vec![0.0; d.groups * d.state * d.state];
    let weights = GdpWeights {
        conv: &w.conv,
        dt: &w.dt,
        a: &w.a,
        norm: &w.norm,
    };
    let want: Vec<f32> = tokens
        .iter()
        .flat_map(|t| {
            let qkv = [&t.q[..], &t.k, &t.v].concat();
            let inp = GdpInputs {
                qkv: &qkv,
                alpha: &t.alpha,
                beta: &t.beta,
                gate: &t.gate,
            };
            gdp_token(&d, &inp, &weights, &mut conv_state, &mut ssm)
        })
        .collect();

    let dev = SyclDevice::new(0).expect("device 0");
    let width = d.groups * d.value;
    // calls shorter and longer than the convolution history
    for split in [vec![1usize; 12], vec![2, 1, 5, 4], vec![12]] {
        let net = Device::new(dev.clone(), d, &w, 12);
        let mut got = Vec::new();
        let mut at = 0;
        for &n in &split {
            let inputs = net.inputs(&tokens[at..at + n]);
            net.run(&inputs, n);
            got.extend(floats(&net.out, n * width));
            at += n;
        }
        let out = worst(&got, &want);
        let state = worst(&floats(&net.ssm, ssm.len()), &ssm);
        let history = worst(&floats(&net.conv_state, conv_state.len()), &conv_state);
        eprintln!("calls {split:?}: output {out:.1e}, state {state:.1e}, history {history:.1e}");
        assert!(out <= 1e-5 && state <= 1e-5 && history == 0.0);
    }
}

/// `cargo test --release -p rustico-sycl --test gdp -- --ignored --nocapture`
#[test]
#[ignore = "measurement, needs the GPU"]
fn time_of_a_model_layer() {
    assert!(!is_stub(), "built without oneAPI");
    let d = model_dims();
    let mut rng = Rng(0x6770_6400_0000_0002);
    let w = Weights::random(&mut rng, &d);
    let dev = SyclDevice::new(0).expect("device 0");
    for tokens in [1usize, 64, 512] {
        let net = Device::new(dev.clone(), d, &w, tokens);
        let input: Vec<Token> = (0..tokens).map(|_| Token::random(&mut rng, &d)).collect();
        let inputs = net.inputs(&input);
        let once = || {
            net.run(&inputs, tokens);
            net.dev.wait().unwrap();
        };
        let calls = if tokens == 1 { 200 } else { 10 };
        for _ in 0..5 {
            once();
        }
        for run in 0..3 {
            let t = Instant::now();
            for _ in 0..calls {
                once();
            }
            let ms = t.elapsed().as_secs_f64() * 1e3 / calls as f64;
            println!(
                "run {run}: {tokens} tokens {ms:.3} ms a layer, {:.1} µs a token",
                ms * 1e3 / tokens as f64
            );
        }
    }
}
