use super::*;
use crate::writer::GgufWriter;

fn sample() -> GgufWriter {
    let mut w = GgufWriter::new();
    w.add_kv("general.architecture", Value::String("toy".into()))
        .add_kv("toy.block_count", Value::U32(2))
        .add_kv("toy.rope.freq_base", Value::F32(10000.0))
        .add_kv("toy.flag", Value::Bool(true))
        .add_kv("toy.big", Value::U64(1 << 40))
        .add_kv("toy.neg", Value::I32(-3))
        .add_kv(
            "tokenizer.ggml.tokens",
            Value::Array(
                ValueType::String,
                vec![Value::String("a".into()), Value::String("ß€".into())],
            ),
        )
        .add_kv("toy.empty", Value::Array(ValueType::I32, vec![]));
    let f32s: Vec<u8> = (0..8).flat_map(|i| (i as f32).to_le_bytes()).collect();
    w.add_tensor("a.weight", &[4, 2], GgmlType::F32, f32s)
        .unwrap();
    // One Q8_0 block (34 bytes) per row, 3 rows: exercises unaligned tensor sizes.
    w.add_tensor("b.weight", &[32, 3], GgmlType::Q8_0, vec![7u8; 34 * 3])
        .unwrap();
    w.add_tensor("c.bias", &[5], GgmlType::F16, vec![1u8; 10])
        .unwrap();
    w
}

fn parse(b: &[u8]) -> Result<GgufHeader> {
    GgufHeader::parse(b, b.len() as u64)
}

#[test]
fn roundtrip_metadata_and_tensors() {
    let bytes = sample().to_bytes();
    let h = parse(&bytes).unwrap();
    assert_eq!(h.version, 3);
    assert_eq!(h.alignment, 32);
    assert_eq!(h.data_offset % 32, 0);
    assert_eq!(h.architecture(), Some("toy"));
    assert_eq!(h.get_u64("toy.block_count"), Some(2));
    assert_eq!(h.get_u64("toy.big"), Some(1 << 40));
    assert_eq!(h.get_u64("toy.neg"), None);
    assert_eq!(h.get("toy.neg").unwrap().as_i64(), Some(-3));
    assert_eq!(h.get_f64("toy.rope.freq_base"), Some(10000.0));
    assert_eq!(h.get_bool("toy.flag"), Some(true));
    let (et, toks) = h.get("tokenizer.ggml.tokens").unwrap().as_array().unwrap();
    assert_eq!(et, ValueType::String);
    assert_eq!(toks[1].as_str(), Some("ß€"));
    assert_eq!(
        h.get("toy.empty"),
        Some(&Value::Array(ValueType::I32, vec![]))
    );
    assert_eq!(h.metadata()[0].0, "general.architecture");

    let names: Vec<&str> = h.tensors().iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["a.weight", "b.weight", "c.bias"]);
    let b = h.tensor("b.weight").unwrap();
    assert_eq!(b.ty, GgmlType::Q8_0);
    assert_eq!(b.n_elements(), 96);
    assert_eq!(b.n_bytes(), 102);
    assert_eq!(b.offset % 32, 0);
    assert_eq!(h.tensor_data_bytes(), 32 + 102 + 10);
}

#[test]
fn mmap_tensor_data() {
    let dir = std::env::temp_dir().join(format!("rustico-gguf-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("toy.gguf");
    std::fs::write(&path, sample().to_bytes()).unwrap();
    let f = GgufFile::open(&path).unwrap();
    let a = f.tensor("a.weight").unwrap();
    let vals: Vec<f32> = f
        .tensor_data(a)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(vals, [0., 1., 2., 3., 4., 5., 6., 7.]);
    assert!(
        f.tensor_data(f.tensor("b.weight").unwrap())
            .iter()
            .all(|&x| x == 7)
    );
    assert_eq!(f.tensor_data(f.tensor("c.bias").unwrap()).len(), 10);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn custom_alignment() {
    let mut w = sample();
    w.add_kv("general.alignment", Value::U32(64));
    let bytes = w.to_bytes();
    let h = parse(&bytes).unwrap();
    assert_eq!(h.alignment, 64);
    assert_eq!(h.data_offset % 64, 0);
    assert!(h.tensors().iter().all(|t| t.offset % 64 == 0));
}

#[test]
fn bad_alignment_rejected() {
    let mut w = sample();
    w.add_kv("general.alignment", Value::U32(48));
    assert!(matches!(
        parse(&w.to_bytes()),
        Err(GgufError::BadMetadata { .. })
    ));
}

#[test]
fn rejects_bad_magic_version_endianness() {
    let mut b = sample().to_bytes();
    b[0] = b'X';
    assert!(matches!(parse(&b), Err(GgufError::BadMagic(_))));

    let mut b = sample().to_bytes();
    b[4..8].copy_from_slice(&1u32.to_le_bytes());
    assert!(matches!(parse(&b), Err(GgufError::UnsupportedVersion(1))));

    let mut b = sample().to_bytes();
    b[4..8].copy_from_slice(&3u32.to_be_bytes());
    assert!(matches!(parse(&b), Err(GgufError::BigEndian)));
}

#[test]
fn every_truncation_is_an_error_not_a_panic() {
    let b = sample().to_bytes();
    for len in 0..b.len() {
        assert!(parse(&b[..len]).is_err(), "prefix of {len} bytes parsed");
    }
}

#[test]
fn rejects_huge_array_count_without_allocating() {
    // Header with one KV: an i32 array claiming 2^60 elements.
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.push(b'k');
    b.extend_from_slice(&(ValueType::Array as u32).to_le_bytes());
    b.extend_from_slice(&(ValueType::I32 as u32).to_le_bytes());
    b.extend_from_slice(&(1u64 << 60).to_le_bytes());
    assert!(matches!(parse(&b), Err(GgufError::Truncated { .. })));
}

#[test]
fn rejects_tensor_past_eof_and_misaligned_rows() {
    let b = sample().to_bytes();
    // Drop the last few data bytes: tensor bounds check must fail.
    assert!(matches!(
        GgufHeader::parse(&b, b.len() as u64 - 4),
        Err(GgufError::BadTensor { .. })
    ));

    let mut w = GgufWriter::new();
    assert!(
        w.add_tensor("x", &[30], GgmlType::Q8_0, vec![0; 34])
            .is_err()
    );
}

#[test]
fn rejects_duplicates() {
    let mut w = sample();
    w.add_kv("toy.flag", Value::Bool(false));
    assert!(matches!(
        parse(&w.to_bytes()),
        Err(GgufError::DuplicateKey(_))
    ));

    let mut w = sample();
    w.add_tensor("c.bias", &[5], GgmlType::F16, vec![0; 10])
        .unwrap();
    assert!(matches!(
        parse(&w.to_bytes()),
        Err(GgufError::DuplicateTensor(_))
    ));
}

#[test]
fn value_display() {
    let v = Value::Array(ValueType::U32, (0..10).map(Value::U32).collect());
    assert_eq!(v.display(3), "[u32; 0, 1, 2, … (10 items)]");
    assert_eq!(v.display(0), "[u32; 10 items]");
    assert_eq!(Value::String("hi".into()).display(3), "\"hi\"");
}
