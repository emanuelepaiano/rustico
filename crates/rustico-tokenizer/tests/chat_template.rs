//! Renders the Qwen4 chat template on `tests/golden/chat-template/cases.jsonl` and compares with
//! llama.cpp's Jinja engine (`expected.jsonl`, from `tools/chat-template-ref/build.sh`).

use std::path::PathBuf;

use rustico_tokenizer::{ChatTemplate, ChatTemplateError};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/chat-template")
}

#[test]
fn qwen4_template_matches_llama_cpp() {
    let src = std::fs::read_to_string(dir().join("qwen4.jinja")).unwrap();
    let t = ChatTemplate::new(&src, "", "<|im_end|>").unwrap();
    let cases = std::fs::read_to_string(dir().join("cases.jsonl")).unwrap();
    let expected = std::fs::read_to_string(dir().join("expected.jsonl")).unwrap();
    let (mut ok, mut errs, mut fails) = (0, 0, 0);
    for (i, (c, e)) in cases.lines().zip(expected.lines()).enumerate() {
        let vars: serde_json::Value = serde_json::from_str(c).unwrap();
        let want: serde_json::Value = serde_json::from_str(e).unwrap();
        let got = t.render(&vars);
        let good = match (&got, want.get("ok"), want.get("err")) {
            (Ok(g), Some(w), _) => {
                ok += 1;
                g == w.as_str().unwrap()
            }
            // llama.cpp ends its error with "Jinja Exception: <message>".
            (Err(ChatTemplateError::Raised(m)), None, Some(w)) => {
                errs += 1;
                w.as_str()
                    .unwrap()
                    .ends_with(&format!("Jinja Exception: {m}"))
            }
            _ => false,
        };
        if !good {
            fails += 1;
            if fails <= 3 {
                eprintln!("case {i}: {c}\n got:  {got:?}\n want: {want}\n");
            }
        }
    }
    eprintln!("{ok} rendered, {errs} raised, {fails} mismatches");
    assert_eq!(cases.lines().count(), expected.lines().count());
    assert_eq!(fails, 0);
}

/// The four reasoning efforts of the template (`xhigh`, `high`, `low`, `off`) reach the system
/// message, `off` closes the thinking block in the prompt, and the settings that contradict each
/// other are refused (the same messages as the template's `raise_exception`).
#[test]
fn reasoning_efforts_are_rendered_and_conflicts_refused() {
    let src = std::fs::read_to_string(dir().join("qwen4.jinja")).unwrap();
    let t = ChatTemplate::new(&src, "", "<|im_end|>").unwrap();
    let render = |extra: serde_json::Value| {
        let mut v = serde_json::json!({"messages": [{"role": "user", "content": "Hi"}], "add_generation_prompt": true});
        v.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        t.render(&v)
    };
    for e in ["xhigh", "high", "low"] {
        let p = render(serde_json::json!({"reasoning_effort": e})).unwrap();
        assert!(
            p.contains(&format!("Reasoning effort is set to {e}.")),
            "{e}: {p}"
        );
        assert!(p.ends_with("<think>"), "{e}: {p}");
    }
    let off = render(serde_json::json!({"reasoning_effort": "off"})).unwrap();
    assert!(off.contains("Reasoning effort is set to off."));
    assert!(off.ends_with("<think></think>"), "{off}");
    let none = render(serde_json::json!({})).unwrap();
    assert!(
        none.contains("Reasoning effort is set to high."),
        "default is high"
    );
    assert!(render(serde_json::json!({"reasoning_effort": "extreme"})).is_err());
    assert!(
        render(serde_json::json!({"enable_thinking": true, "reasoning_effort": "off"})).is_err()
    );
    assert!(
        render(serde_json::json!({"enable_thinking": false, "reasoning_effort": "low"})).is_err()
    );
}
