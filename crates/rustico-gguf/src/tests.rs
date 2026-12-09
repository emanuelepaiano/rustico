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

mod split_tests {
    use super::*;
    use crate::split::{GgufModel, parse_split_path, split_path};
    use std::path::{Path, PathBuf};

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("rustico-split-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn part(no: u16, count: u16, total: i32, tensors: &[&str], with_model_kv: bool) -> Vec<u8> {
        let mut w = GgufWriter::new();
        if with_model_kv {
            w.add_kv("general.architecture", Value::String("toy".into()));
        }
        w.add_kv("split.no", Value::U16(no))
            .add_kv("split.count", Value::U16(count))
            .add_kv("split.tensors.count", Value::I32(total));
        for (i, t) in tensors.iter().enumerate() {
            let data: Vec<u8> = (0..4)
                .flat_map(|_| (i as f32 + no as f32).to_le_bytes())
                .collect();
            w.add_tensor(*t, &[4], GgmlType::F32, data).unwrap();
        }
        w.to_bytes()
    }

    #[test]
    fn split_names() {
        let p = Path::new("/m/Qwen-IQ3-00002-of-00003.gguf");
        assert_eq!(
            parse_split_path(p),
            Some((PathBuf::from("/m/Qwen-IQ3"), 2, 3))
        );
        assert_eq!(parse_split_path(Path::new("/m/model.gguf")), None);
        assert_eq!(
            split_path(Path::new("/m/Qwen-IQ3"), 1, 2),
            PathBuf::from("/m/Qwen-IQ3-00001-of-00002.gguf")
        );
    }

    #[test]
    fn open_by_first_split_and_explicit_files() {
        let d = tmpdir("ok");
        let p1 = split_path(&d.join("toy"), 1, 2);
        let p2 = split_path(&d.join("toy"), 2, 2);
        std::fs::write(&p1, part(0, 2, 3, &["a", "b"], true)).unwrap();
        std::fs::write(&p2, part(1, 2, 3, &["c"], false)).unwrap();

        let m = GgufModel::open(&p1).unwrap();
        assert_eq!(m.n_tensors(), 3);
        assert_eq!(m.header().architecture(), Some("toy"));
        let c = m.tensor_data("c").unwrap();
        assert_eq!(f32::from_le_bytes(c[..4].try_into().unwrap()), 1.0);
        assert_eq!(m.tensors().count(), 3);

        // Explicit list with a non-standard name, in reverse order.
        let odd = d.join("engram.gguf");
        std::fs::copy(&p2, &odd).unwrap();
        let m = GgufModel::open_files(&[&odd, &p1]).unwrap();
        assert_eq!(m.files()[0].path, p1);
        assert!(m.tensor("c").is_some());

        // Opening a later split is refused.
        assert!(GgufModel::open(&p2).is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn inconsistent_splits_rejected() {
        let d = tmpdir("bad");
        let p1 = split_path(&d.join("toy"), 1, 2);
        let p2 = split_path(&d.join("toy"), 2, 2);
        // Wrong total tensor count.
        std::fs::write(&p1, part(0, 2, 5, &["a"], true)).unwrap();
        std::fs::write(&p2, part(1, 2, 5, &["b"], false)).unwrap();
        assert!(GgufModel::open(&p1).is_err());
        // Duplicate tensor across files.
        std::fs::write(&p1, part(0, 2, 2, &["a"], true)).unwrap();
        std::fs::write(&p2, part(1, 2, 2, &["a"], false)).unwrap();
        assert!(matches!(
            GgufModel::open(&p1),
            Err(GgufError::DuplicateTensor(_))
        ));
        // Missing second file.
        std::fs::remove_file(&p2).unwrap();
        assert!(matches!(GgufModel::open(&p1), Err(GgufError::Io { .. })));
        // Same split twice.
        std::fs::write(&p2, part(0, 2, 2, &["b"], false)).unwrap();
        assert!(GgufModel::open_files(&[&p1, &p2]).is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn single_file_model() {
        let d = tmpdir("single");
        let p = d.join("one.gguf");
        std::fs::write(&p, sample().to_bytes()).unwrap();
        let m = GgufModel::open(&p).unwrap();
        assert_eq!(m.n_tensors(), 3);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
