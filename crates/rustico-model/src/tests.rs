use rustico_gguf::writer::GgufWriter;
use rustico_gguf::{GgufHeader, Value, ValueType};

use crate::{ConfigError, LayerKind, ModelConfig};

/// A small but complete qwen4exp header: 5 layers (4 main + 1 MTP), attention at layer 3 and 4.
fn toy() -> GgufWriter {
    let mut w = GgufWriter::new();
    let a = |k: &str| format!("qwen4exp.{k}");
    let u = |v: u32| Value::U32(v);
    let arr_i32 =
        |v: &[i32]| Value::Array(ValueType::I32, v.iter().map(|&x| Value::I32(x)).collect());
    let arr_u64 =
        |v: &[u64]| Value::Array(ValueType::U64, v.iter().map(|&x| Value::U64(x)).collect());
    w.add_kv("general.architecture", Value::String("qwen4exp".into()))
        .add_kv(a("block_count"), u(5))
        .add_kv(a("nextn_predict_layers"), u(1))
        .add_kv(a("context_length"), u(4096))
        .add_kv(a("embedding_length"), u(64))
        .add_kv(a("attention.head_count"), u(4))
        .add_kv(a("attention.head_count_kv"), u(2))
        .add_kv(a("attention.key_length"), u(16))
        .add_kv(a("attention.value_length"), u(16))
        .add_kv(a("attention.layer_norm_rms_epsilon"), Value::F32(1e-6))
        .add_kv(a("rope.dimension_sections"), arr_i32(&[2, 2, 1, 0]))
        .add_kv(a("rope.dimension_count"), u(8))
        .add_kv(a("rope.freq_base"), Value::F32(1e7))
        .add_kv(a("expert_count"), u(8))
        .add_kv(a("expert_used_count"), u(2))
        .add_kv(a("expert_feed_forward_length"), u(32))
        .add_kv(a("expert_shared_feed_forward_length"), u(32))
        .add_kv(a("ssm.conv_kernel"), u(4))
        .add_kv(a("ssm.state_size"), u(8))
        .add_kv(a("ssm.group_count"), u(2))
        .add_kv(a("ssm.time_step_rank"), u(4))
        .add_kv(a("ssm.inner_size"), u(64))
        .add_kv(a("hyper_connection.count"), u(4))
        .add_kv(a("hyper_connection.low_rank"), u(16))
        .add_kv(a("attention.indexer.head_count"), u(2))
        .add_kv(a("attention.indexer.key_length"), u(8))
        .add_kv(a("attention.indexer.top_k"), u(16))
        .add_kv(
            a("attention.recurrent_layers"),
            Value::Array(
                ValueType::Bool,
                [true, true, true, false, false].map(Value::Bool).to_vec(),
            ),
        )
        .add_kv(a("attention.compress_ratios"), arr_i32(&[0, 0, 0, 4, 4]))
        .add_kv(a("ple.layers"), arr_i32(&[1]))
        .add_kv(a("ple.ngram_size"), u(3))
        .add_kv(a("ple.heads_per_ngram"), u(2))
        .add_kv(a("ple.conv_kernel"), u(4))
        .add_kv(a("ple.eos_token_id"), u(7))
        .add_kv(a("embedding_length_per_layer_input"), u(8))
        .add_kv(a("ple.layer_multipliers"), arr_u64(&[3, 5, 7]))
        .add_kv(a("ple.head_offsets"), arr_u64(&[0, 11, 24, 41]))
        .add_kv(a("ple.head_vocab_sizes"), arr_u64(&[11, 13, 17, 19]))
        .add_kv(
            "tokenizer.ggml.tokens",
            Value::Array(
                ValueType::String,
                (0..100).map(|i| Value::String(format!("t{i}"))).collect(),
            ),
        );
    w
}

fn cfg(w: &GgufWriter) -> Result<ModelConfig, ConfigError> {
    let b = w.to_bytes();
    ModelConfig::from_header(&GgufHeader::parse(&b, b.len() as u64).unwrap())
}

/// Rewrite one key (the writer keeps the first occurrence order; replace by rebuilding).
fn with(key: &str, v: Option<Value>) -> GgufWriter {
    let src = toy().to_bytes();
    let h = GgufHeader::parse(&src, src.len() as u64).unwrap();
    let mut w = GgufWriter::new();
    for (k, old) in h.metadata() {
        if k == key {
            if let Some(v) = &v {
                w.add_kv(k.clone(), v.clone());
            }
        } else {
            w.add_kv(k.clone(), old.clone());
        }
    }
    w
}

#[test]
fn parses_toy_config() {
    let c = cfg(&toy()).unwrap();
    assert_eq!(c.n_layer_all, 5);
    assert_eq!(c.n_layer(), 4);
    assert_eq!(c.n_vocab, 100);
    assert_eq!(c.n_embd_hc(), 256);
    assert_eq!(c.rope.sections, [2, 2, 1, 0]);
    assert_eq!(c.moe.ff_expert, vec![32; 5]);
    assert_eq!(c.indexer.kpool, 4);
    assert_eq!(c.layers[0], LayerKind::Recurrent);
    assert_eq!(
        c.layers[3],
        LayerKind::SparseAttention { compress_ratio: 4 }
    );
    let e = c.engram.as_ref().unwrap();
    assert_eq!((e.layer, e.n_heads, e.head_dim), (1, 4, 8));
    assert_eq!(e.n_rows(), 60);
    assert_eq!(e.embd_token(), 7);
}

#[test]
fn layer_kinds_fall_back_to_interval() {
    let w = with("qwen4exp.attention.recurrent_layers", None);
    let c = cfg(&w).unwrap();
    // interval 4: layer 3 is attention; MTP layer 4 is not recurrent.
    let rec: Vec<bool> = c
        .layers
        .iter()
        .map(|l| *l == LayerKind::Recurrent)
        .collect();
    assert_eq!(rec, [true, true, true, false, false]);
}

#[test]
fn rejects_bad_metadata() {
    assert!(matches!(
        cfg(&with("qwen4exp.ssm.inner_size", None)),
        Err(ConfigError::Missing(_))
    ));
    assert!(matches!(
        cfg(&with(
            "qwen4exp.hyper_connection.count",
            Some(Value::U32(1))
        )),
        Err(ConfigError::Invalid { .. })
    ));
    // Ratio that does not divide the indexer budget.
    let r = Value::Array(ValueType::I32, [0, 0, 0, 3, 3].map(Value::I32).to_vec());
    assert!(cfg(&with("qwen4exp.attention.compress_ratios", Some(r))).is_err());
    // Mixed ratios.
    let r = Value::Array(ValueType::I32, [0, 0, 0, 4, 8].map(Value::I32).to_vec());
    assert!(cfg(&with("qwen4exp.attention.compress_ratios", Some(r))).is_err());
    // Engram on an attention layer.
    let l = Value::Array(ValueType::I32, vec![Value::I32(3)]);
    assert!(cfg(&with("qwen4exp.ple.layers", Some(l))).is_err());
    // Short head table.
    let o = Value::Array(ValueType::U64, vec![Value::U64(0)]);
    assert!(cfg(&with("qwen4exp.ple.head_offsets", Some(o))).is_err());
    // Wrong per-layer array length.
    let ff = Value::Array(ValueType::U32, vec![Value::U32(32); 3]);
    assert!(cfg(&with("qwen4exp.expert_feed_forward_length", Some(ff))).is_err());
    assert!(matches!(
        cfg(&with(
            "general.architecture",
            Some(Value::String("llama".into()))
        )),
        Err(ConfigError::UnsupportedArch(_))
    ));
}

#[test]
fn no_engram_is_fine() {
    let c = cfg(&with("qwen4exp.ple.layers", None)).unwrap();
    assert!(c.engram.is_none());
}

/// Real model: `$RUSTICO_MODELS/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`.
#[test]
#[ignore]
#[cfg(feature = "golden")]
fn real_qwen4_35b_a3b() {
    let dir = std::env::var("RUSTICO_MODELS").expect("RUSTICO_MODELS");
    let p = std::path::Path::new(&dir)
        .join("Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf");
    let m = rustico_gguf::GgufModel::open(&p).unwrap();
    let c = ModelConfig::from_header(m.header()).unwrap();
    assert_eq!(
        (c.n_layer(), c.n_nextn, c.n_embd, c.n_vocab),
        (40, 1, 2048, 248320)
    );
    assert_eq!((c.n_head, c.n_head_kv, c.head_dim_k), (16, 2, 256));
    assert_eq!((c.moe.n_expert, c.moe.n_expert_used), (256, 8));
    let attn: Vec<usize> = c
        .layers
        .iter()
        .enumerate()
        .filter(|(_, l)| matches!(l, LayerKind::SparseAttention { .. }))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(attn, [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40]);
    let e = c.engram.as_ref().unwrap();
    assert_eq!((e.layer, e.n_heads, e.head_dim), (1, 16, 128));
    assert_eq!(e.n_rows(), 160_003_086); // tensor is padded to 160_003_584 rows
    c.validate_tensors(&m).unwrap();
}
