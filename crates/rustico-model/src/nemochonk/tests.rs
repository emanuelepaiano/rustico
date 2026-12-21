use std::collections::HashSet;

use rustico_gguf::writer::GgufWriter;
use rustico_gguf::{GgufHeader, GgufModel, Value, ValueType};

use super::{Ffn, Mixer, NemoChonkConfig};
use crate::ConfigError;

/// Four layers covering both mixers and the three FFN kinds. `patch` replaces one key.
fn toy(patch: Option<(&str, Value)>) -> Result<NemoChonkConfig, ConfigError> {
    let arr = |v: &[i32]| Value::Array(ValueType::I32, v.iter().map(|&x| Value::I32(x)).collect());
    let u = Value::U32;
    let keys = [
        ("block_count", u(4)),
        ("context_length", u(4096)),
        ("embedding_length", u(64)),
        ("vocab_size", u(100)),
        ("attention.head_count", u(4)),
        ("attention.head_count_kv", arr(&[0, 0, 0, 1])),
        ("attention.key_length", u(16)),
        ("attention.value_length", u(16)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("attention.layer_norm_epsilon", Value::F32(1e-6)),
        ("feed_forward_length", arr(&[128, 0, 0, 0])),
        ("expert_feed_forward_length", arr(&[0, 32, 0, 0])),
        ("expert_count", u(8)),
        ("expert_used_count", u(2)),
        ("expert_shared_count", u(1)),
        ("expert_weights_scale", Value::F32(3.16)),
        ("expert_weights_norm", Value::Bool(true)),
        ("expert_gating_func", u(2)),
        ("moe_latent_size", u(24)),
        ("router_bias_space", Value::String("score".into())),
        ("attention.indexer.head_count", u(2)),
        ("attention.indexer.key_length", u(8)),
        ("attention.indexer.top_k", u(16)),
        ("ssm.conv_kernel", u(4)),
        ("ssm.group_count", u(2)),
        ("ssm.time_step_rank", u(2)),
        ("ssm.state_size", u(128)),
        ("ssm.inner_size", u(128)),
        ("hyper_connection.count", u(3)),
    ];
    let mut w = GgufWriter::new();
    w.add_kv("general.architecture", Value::String("nemochonk".into()));
    for (k, v) in keys {
        let v = match &patch {
            Some((p, new)) if *p == k => new.clone(),
            _ => v,
        };
        w.add_kv(format!("nemochonk.{k}"), v);
    }
    let b = w.to_bytes();
    NemoChonkConfig::from_header(&GgufHeader::parse(&b, b.len() as u64).unwrap())
}

#[test]
fn reads_the_layer_kinds() {
    let c = toy(None).unwrap();
    let got: Vec<_> = c.layers.iter().map(|l| (l.mixer, l.ffn)).collect();
    assert_eq!(
        got,
        [
            (Mixer::Gdp, Ffn::Dense { width: 128 }),
            (Mixer::Gdp, Ffn::Moe { width: 32 }),
            (Mixer::Gdp, Ffn::None),
            (Mixer::Attention, Ffn::None),
        ]
    );
    let shapes = c.tensor_shapes();
    let names: HashSet<_> = shapes.iter().map(|(n, _)| n).collect();
    assert_eq!(names.len(), shapes.len(), "duplicate tensor names");
}

#[test]
fn refuses_unsupported_values() {
    for (key, value) in [
        ("hyper_connection.count", Value::U32(4)),
        ("ssm.inner_size", Value::U32(64)),
        ("expert_gating_func", Value::U32(1)),
        ("router_bias_space", Value::String("other".into())),
        ("attention.value_length", Value::U32(8)),
    ] {
        let err = toy(Some((key, value))).unwrap_err();
        assert!(matches!(err, ConfigError::Invalid { .. }), "{key}: {err}");
    }
}

/// The real file (a header padded to the full size is enough): every expected tensor is there
/// with its shape, and the file holds nothing else.
#[test]
#[ignore = "needs RUSTICO_NEMOCHONK_GGUF"]
fn matches_the_published_gguf() {
    let path = std::env::var("RUSTICO_NEMOCHONK_GGUF").expect("RUSTICO_NEMOCHONK_GGUF");
    let model = GgufModel::open(&path).unwrap();
    let file = rustico_gguf::GgufFile::open(&path).unwrap();
    let cfg = NemoChonkConfig::from_header(&file).unwrap();
    cfg.validate_tensors(&model).unwrap();
    assert_eq!(cfg.tensor_shapes().len(), file.tensors().len());
}
