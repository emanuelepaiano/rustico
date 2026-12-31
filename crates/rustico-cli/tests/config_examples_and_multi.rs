//! Integration tests for `rustico config check` and `rustico serve --config` (multi-model
//! registry, `--port` override, non-Qwen4 architectures publishing to the registry, and
//! validation of all shipped `docs/*example*.yaml` configurations).

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use rustico_gguf::writer::GgufWriter;
use rustico_gguf::{GgmlType, Value, ValueType};

fn rustico_bin() -> &'static str {
    env!("CARGO_BIN_EXE_rustico")
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn f32_bytes(n: usize, val: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 4);
    for _ in 0..n {
        out.extend_from_slice(&val.to_le_bytes());
    }
    out
}

/// Builds a tiny 1-layer dense `llama` GGUF (~25 KB) with a minimal valid GPT-2 tokenizer and
/// chat template so `rustico serve --config` can load it on CPU in milliseconds.
fn write_tiny_llama_gguf(path: &Path) {
    let n_vocab = 32usize;
    let n_embd = 16usize;
    let n_ff = 32usize;
    let n_head = 2usize;
    let n_head_kv = 2usize;

    let mut w = GgufWriter::new();
    w.add_kv("general.architecture", Value::String("llama".into()));
    w.add_kv("llama.block_count", Value::U32(1));
    w.add_kv("llama.embedding_length", Value::U32(n_embd as u32));
    w.add_kv("llama.feed_forward_length", Value::U32(n_ff as u32));
    w.add_kv("llama.attention.head_count", Value::U32(n_head as u32));
    w.add_kv(
        "llama.attention.head_count_kv",
        Value::U32(n_head_kv as u32),
    );
    w.add_kv("llama.context_length", Value::U32(128));
    w.add_kv("llama.attention.layer_norm_rms_epsilon", Value::F32(1e-5));
    w.add_kv("llama.rope.freq_base", Value::F32(10000.0));

    let tokens: Vec<Value> = (0..n_vocab)
        .map(|i| {
            let s = match i {
                0 => "<|endoftext|>".to_owned(),
                1 => " ".to_owned(),
                2..=27 => ((b'a' + (i as u8 - 2)) as char).to_string(),
                _ => format!("t{i}"),
            };
            Value::String(s)
        })
        .collect();
    w.add_kv("tokenizer.ggml.model", Value::String("gpt2".into()));
    w.add_kv("tokenizer.ggml.pre", Value::String("default".into()));
    w.add_kv(
        "tokenizer.ggml.tokens",
        Value::Array(ValueType::String, tokens),
    );
    w.add_kv(
        "tokenizer.ggml.merges",
        Value::Array(ValueType::String, Vec::new()),
    );
    w.add_kv("tokenizer.ggml.eos_token_id", Value::U32(0));
    w.add_kv("tokenizer.ggml.bos_token_id", Value::U32(1));
    w.add_kv(
        "tokenizer.chat_template",
        Value::String("{% for m in messages %}{{ m.content }}{% endfor %}".into()),
    );

    let add_2d = |w: &mut GgufWriter, name: &str, cols: usize, rows: usize, v: f32| {
        w.add_tensor(
            name,
            &[cols as u64, rows as u64],
            GgmlType::F32,
            f32_bytes(cols * rows, v),
        )
        .unwrap();
    };
    let add_1d = |w: &mut GgufWriter, name: &str, len: usize, v: f32| {
        w.add_tensor(name, &[len as u64], GgmlType::F32, f32_bytes(len, v))
            .unwrap();
    };

    add_2d(&mut w, "token_embd.weight", n_embd, n_vocab, 0.05);
    add_1d(&mut w, "output_norm.weight", n_embd, 1.0);
    add_2d(&mut w, "output.weight", n_embd, n_vocab, 0.02);

    add_1d(&mut w, "blk.0.attn_norm.weight", n_embd, 1.0);
    add_2d(&mut w, "blk.0.attn_q.weight", n_embd, n_embd, 0.02);
    add_2d(&mut w, "blk.0.attn_k.weight", n_embd, n_embd, 0.02);
    add_2d(&mut w, "blk.0.attn_v.weight", n_embd, n_embd, 0.02);
    add_2d(&mut w, "blk.0.attn_output.weight", n_embd, n_embd, 0.02);
    add_1d(&mut w, "blk.0.ffn_norm.weight", n_embd, 1.0);
    add_2d(&mut w, "blk.0.ffn_gate.weight", n_embd, n_ff, 0.02);
    add_2d(&mut w, "blk.0.ffn_up.weight", n_embd, n_ff, 0.02);
    add_2d(&mut w, "blk.0.ffn_down.weight", n_ff, n_embd, 0.02);

    std::fs::write(path, w.to_bytes()).unwrap();
}

fn free_port() -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    l.local_addr().unwrap().port()
}

fn http_request(port: u16, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    let payload = body.unwrap_or("");
    let req = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")
    };
    stream.write_all(req.as_bytes()).unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();
    let status = raw
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    let body = raw
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_owned())
        .unwrap_or_default();
    (status, body)
}

#[test]
fn all_example_yaml_configs_validate_without_errors_or_warnings() {
    let docs = repo_root().join("docs");
    let mut checked = 0usize;
    for entry in std::fs::read_dir(&docs).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy();
        if name.ends_with(".example.yaml") {
            checked += 1;
            let out = Command::new(rustico_bin())
                .args(["config", "check", "--no-files", "--config"])
                .arg(&path)
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success(),
                "{name} failed `config check`: stdout={stdout} stderr={stderr}"
            );
            assert!(
                stdout.contains("0 error(s), 0 warning(s)"),
                "{name} had warnings or errors: stdout={stdout} stderr={stderr}"
            );
        }
    }
    assert!(
        checked >= 3,
        "expected at least 3 docs/*.example.yaml files, found {checked}"
    );
}

#[test]
fn config_check_handles_non_qwen4_architectures_and_tilde_flags() {
    let dir = std::env::temp_dir().join(format!("rustico_cfg_chk_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf = dir.join("tiny_llama.gguf");
    write_tiny_llama_gguf(&gguf);
    let yaml = dir.join("models.yaml");
    std::fs::write(
        &yaml,
        format!(
            "server:\n  host: 127.0.0.1\n  port: 8080\ngroups:\n  cpu:\n    swap: true\n    backend: cpu\nmodels:\n  tiny:\n    group: cpu\n    model: {:?}\n    ctx: 64\n",
            gguf.display().to_string()
        ),
    )
    .unwrap();

    let out = Command::new(rustico_bin())
        .args(["config", "check", "--config"])
        .arg(&yaml)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let _ = std::fs::remove_dir_all(&dir);

    assert!(
        out.status.success(),
        "config check failed on non-Qwen4 GGUF: stdout={stdout} stderr={stderr}"
    );
    assert!(
        stdout.contains("0 error(s), 0 warning(s)"),
        "unexpected output: {stdout}"
    );
}

#[test]
fn serve_config_port_override_and_non_qwen4_route_chat_completion() {
    let dir = std::env::temp_dir().join(format!("rustico_serve_cfg_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf = dir.join("tiny_llama.gguf");
    write_tiny_llama_gguf(&gguf);

    // Deliberately set `port: 8080` in YAML and override it with `--port <ephemeral>` on CLI.
    let port = free_port();
    assert_ne!(port, 8080);
    let yaml = dir.join("models.yaml");
    std::fs::write(
        &yaml,
        format!(
            r#"server:
  host: "127.0.0.1"
  port: 8080
groups:
  cpu:
    swap: true
    backend: cpu
models:
  tiny:
    group: cpu
    model: {:?}
    ctx: 64
routes:
  "tiny/chat":
    target: tiny
    defaults:
      temperature: 0.0
"#,
            gguf.display().to_string()
        ),
    )
    .unwrap();

    let mut child = Command::new(rustico_bin())
        .args(["serve", "--config"])
        .arg(&yaml)
        .args(["--port", &port.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    // Wait until the server accepts connections on the overridden `--port`.
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut ready = false;
    while Instant::now() < deadline {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            ready = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(ready, "server did not bind to overridden --port {port}");

    // 1. `/v1/models` lists both the physical model and the route.
    let (st_models, body_models) = http_request(port, "GET", "/v1/models", None);
    assert_eq!(st_models, 200, "GET /v1/models failed: {body_models}");
    assert!(
        body_models.contains("\"tiny/chat\""),
        "route missing from /v1/models: {body_models}"
    );

    // 2. Sending a chat completion to the route triggers on-demand load and publishes the
    // non-Qwen4 model into the multi-model registry (must NOT return 503 "no model is loaded").
    let chat_req = r#"{"model":"tiny/chat","messages":[{"role":"user","content":"abc"}],"max_tokens":4,"stream":false}"#;
    let (st_chat, body_chat) = http_request(port, "POST", "/v1/chat/completions", Some(chat_req));

    let _ = child.kill();
    let _ = child.wait();
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(
        st_chat, 200,
        "POST /v1/chat/completions to non-Qwen4 route failed (regression of publish_or_serve?): status={st_chat} body={body_chat}"
    );
    assert!(
        body_chat.contains("\"choices\""),
        "missing choices in chat completion response: {body_chat}"
    );
}
