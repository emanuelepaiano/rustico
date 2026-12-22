//! The small NemoChonk with random weights, for the golden test of the CPU reference and for the
//! device forward.

use rustico_gguf::writer::GgufWriter;
use rustico_gguf::{GgmlType, GgufHeader, Value, ValueType};
use rustico_model::nemochonk::NemoChonkConfig;

const VOCAB: u64 = 64;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Uniform in `[-1, 1)`.
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

fn metadata() -> Vec<(String, Value)> {
    let arr =
        |v: [i32; 4]| Value::Array(ValueType::I32, v.iter().map(|&x| Value::I32(x)).collect());
    let u = Value::U32;
    let mut out = vec![
        (
            "general.architecture".into(),
            Value::String("nemochonk".into()),
        ),
        ("tokenizer.ggml.model".into(), Value::String("none".into())),
    ];
    let keys = [
        ("block_count", u(4)),
        ("context_length", u(256)),
        ("embedding_length", u(64)),
        ("vocab_size", u(VOCAB as u32)),
        ("attention.head_count", u(4)),
        ("attention.head_count_kv", arr([0, 0, 1, 0])),
        ("attention.key_length", u(16)),
        ("attention.value_length", u(16)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("attention.layer_norm_epsilon", Value::F32(1e-6)),
        ("rope.freq_base", Value::F32(10000.0)),
        ("feed_forward_length", arr([128, 0, 0, 0])),
        ("expert_feed_forward_length", arr([0, 0, 64, 64])),
        ("expert_count", u(16)),
        ("expert_used_count", u(4)),
        ("expert_shared_count", u(1)),
        ("expert_weights_scale", Value::F32(3.16)),
        ("expert_weights_norm", Value::Bool(true)),
        ("expert_gating_func", u(2)),
        ("moe_latent_size", u(32)),
        ("router_bias_space", Value::String("score".into())),
        // many heads: with few, some keys score exactly zero (every head negative) and tie at
        // the top-k, where llama.cpp promises no order
        ("attention.indexer.head_count", u(16)),
        ("attention.indexer.key_length", u(16)),
        ("attention.indexer.top_k", u(8)),
        ("ssm.conv_kernel", u(4)),
        ("ssm.group_count", u(2)),
        ("ssm.time_step_rank", u(2)),
        ("ssm.state_size", u(128)),
        ("ssm.inner_size", u(128)),
        ("hyper_connection.count", u(3)),
    ];
    out.extend(keys.map(|(k, v)| (format!("nemochonk.{k}"), v)));
    out
}

/// The toy model. Weights have magnitudes that keep the activations of order one.
pub fn toy(mxfp4_experts: bool) -> Vec<u8> {
    let mut w = GgufWriter::new();
    for (k, v) in metadata() {
        w.add_kv(k, v);
    }
    let probe = w.to_bytes();
    let header = GgufHeader::parse(&probe, probe.len() as u64).unwrap();
    let cfg = NemoChonkConfig::from_header(&header).unwrap();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for (name, dims) in cfg.tensor_shapes() {
        let n: u64 = dims.iter().product();
        if mxfp4_experts && name.ends_with("_exps.weight") {
            let mut data = Vec::new();
            for _ in 0..n / 32 {
                data.push(124);
                data.extend((0..16).map(|_| rng.next() as u8));
            }
            w.add_tensor(name, &dims, GgmlType::MXFP4, data).unwrap();
            continue;
        }
        let spread = 2.0 / (dims[0] as f32).sqrt();
        let has = |s: &str| name.contains(s);
        let values: Vec<f32> = (0..n)
            .map(|i| {
                let r = rng.unit();
                if has("_norm") && name.ends_with(".weight") {
                    1.0 + 0.2 * r
                } else if has("_mix") {
                    if i % 4 == 0 { 0.95 + 0.05 * r } else { 0.0 }
                } else if has("_read") {
                    0.4 + 0.3 * r
                } else if has("_write") {
                    1.0 + 0.5 * r
                } else if has("ssm_a.") {
                    -0.3 + 0.2 * r
                } else if name.ends_with(".bias") {
                    0.1 * r
                } else if has("ssm_conv1d") {
                    0.6 * r
                } else {
                    spread * r
                }
            })
            .collect();
        let data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        w.add_tensor(name, &dims, GgmlType::F32, data).unwrap();
    }
    w.to_bytes()
}
