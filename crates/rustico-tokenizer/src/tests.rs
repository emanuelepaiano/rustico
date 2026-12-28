use rustico_gguf::writer::GgufWriter;
use rustico_gguf::{GgufHeader, Value, ValueType};

use super::*;

fn s(v: &str) -> Value {
    Value::String(v.into())
}

fn strs(v: &[&str]) -> Value {
    Value::Array(ValueType::String, v.iter().map(|x| s(x)).collect())
}

/// Toy byte-level vocab: all 256 byte chars, a few merges and special tokens.
fn toy(pre: &str) -> Tokenizer {
    let map = unicode::byte_to_char_table();
    let mut tokens: Vec<String> = map.iter().map(|c| c.to_string()).collect();
    let extra = [
        "he",
        "ll",
        "hell",
        "hello",
        "Ġw",
        "Ġwo",
        "or",
        "Ġwor",
        "ld",
        "Ġworld",
        "<|im_start|>",
        "<|im_end|>",
        "<tool>",
    ];
    tokens.extend(extra.iter().map(|x| x.to_string()));
    let n = tokens.len();
    let mut types = vec![Value::I32(1); n];
    types[n - 3] = Value::I32(3);
    types[n - 2] = Value::I32(3);
    types[n - 1] = Value::I32(4);
    let merges = [
        "h e", "l l", "he ll", "hell o", "Ġ w", "Ġw o", "o r", "Ġwo r", "l d", "Ġwor ld",
    ];
    let tokens: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let bytes = GgufWriter::new()
        .add_kv("general.architecture", s("toy"))
        .add_kv(K_MODEL, s("gpt2"))
        .add_kv(K_PRE, s(pre))
        .add_kv(K_TOKENS, strs(&tokens))
        .add_kv(K_TYPES, Value::Array(ValueType::I32, types))
        .add_kv(K_MERGES, strs(&merges))
        .add_kv("tokenizer.ggml.eos_token_id", Value::U32(n as u32 - 2))
        .to_bytes();
    let h = GgufHeader::parse(&bytes, bytes.len() as u64).unwrap();
    Tokenizer::from_gguf(&h).unwrap()
}

fn words(text: &str) -> Vec<&str> {
    split_qwen35(text).into_iter().map(|r| &text[r]).collect()
}

#[test]
fn pretokenizer_regex_cases() {
    assert_eq!(words("Hello world"), ["Hello", " world"]);
    assert_eq!(
        words("I'm can't WE'LL"),
        ["I", "'m", " can", "'t", " WE", "'LL"]
    );
    assert_eq!(words("x  y"), ["x", " ", " y"]);
    assert_eq!(words("a   \n\n b"), ["a", "   \n\n", " b"]);
    assert_eq!(words("2024!!\n"), ["2", "0", "2", "4", "!!\n"]);
    assert_eq!(words("trailing   "), ["trailing", "   "]);
    assert_eq!(words("( x ) ..."), ["(", " x", " )", " ..."]);
    // \p{M} joins the letter run: e + COMBINING ACUTE, Devanagari with vowel signs.
    assert_eq!(words("cafe\u{301} नमस्ते"), ["cafe\u{301}", " नमस्ते"]);
    assert_eq!(words("你好，世界"), ["你好", "，世界"]);
    assert_eq!(words(""), Vec::<&str>::new());
}

#[test]
fn split_covers_input() {
    let t = "Mixed: 12 ab\r\n\tcd 😀😀  'S x\u{3000}y";
    let r = split_qwen35(t);
    assert_eq!(r.first().unwrap().start, 0);
    assert_eq!(r.last().unwrap().end, t.len());
    assert!(r.windows(2).all(|w| w[0].end == w[1].start));
}

#[test]
fn bpe_merges_by_rank() {
    let t = toy("qwen35");
    let ids = t.encode("hello world", false, false);
    let txt: Vec<&str> = ids.iter().map(|&i| t.token_text(i).unwrap()).collect();
    assert_eq!(txt, ["hello", "Ġworld"]);
    assert_eq!(t.decode(&ids, false), "hello world");
    // Not in merges: falls back to byte tokens.
    let ids = t.encode("zé", false, false);
    assert_eq!(ids.len(), 3);
    assert_eq!(t.decode(&ids, false), "zé");
}

#[test]
fn special_tokens() {
    let t = toy("qwen4");
    let start = t.token_id("<|im_start|>").unwrap();
    let end = t.token_id("<|im_end|>").unwrap();
    let tool = t.token_id("<tool>").unwrap();
    let ids = t.encode("<|im_start|>hello<|im_end|>", false, true);
    assert_eq!(ids, [start, t.token_id("hello").unwrap(), end]);
    // Without parse_special control tokens are plain text, user-defined ones still match.
    let ids = t.encode("<|im_start|><tool>", false, false);
    assert!(!ids.contains(&start));
    assert!(ids.ends_with(&[tool]));
    assert_eq!(t.decode(&[start, tool], false), "<tool>");
    assert_eq!(t.decode(&[start, tool], true), "<|im_start|><tool>");
    assert_eq!(t.eos, Some(end));
    assert!(t.is_eog(end));
    assert!(!t.is_eog(start) && !t.is_eog(tool));
}

#[test]
fn unsupported_pre_tokenizer() {
    let bytes = GgufWriter::new()
        .add_kv(K_MODEL, s("gpt2"))
        .add_kv(K_PRE, s("unknown-future-pre"))
        .to_bytes();
    let h = GgufHeader::parse(&bytes, bytes.len() as u64).unwrap();
    assert!(matches!(
        Tokenizer::from_gguf(&h),
        Err(TokenizerError::Unsupported { .. })
    ));
}
