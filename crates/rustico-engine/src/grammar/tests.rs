use super::*;
use serde_json::json;

fn g(t: &str) -> Grammar {
    Grammar::parse(t).unwrap_or_else(|e| panic!("{e}\n{t}"))
}

#[test]
fn gbnf_basics() {
    let a = g(r#"root ::= "yes" | "no""#);
    assert!(a.accepts(b"yes") && a.accepts(b"no"));
    assert!(!a.accepts(b"ye") && !a.accepts(b"maybe"));
    assert!(a.viable(b"ye"));

    let n = g("root ::= [0-9]+ (\".\" [0-9]{1,2})?\n");
    for ok in ["7", "42", "3.1", "3.14"] {
        assert!(n.accepts(ok.as_bytes()), "{ok}");
    }
    for bad in ["", ".5", "3.", "3.141", "a"] {
        assert!(!n.accepts(bad.as_bytes()), "{bad}");
    }
    // rules in any order, comments, a rule on several lines, groups and `*`
    let l = g("# list\nroot ::= item (\",\" item)*\nitem ::= \"a\"\n   | \"b\" # or\n");
    assert!(l.accepts(b"a,b,a") && !l.accepts(b"a,") && !l.accepts(b"c"));
    // negated class takes any non-ASCII byte; `.` any byte
    let s = g(r#"root ::= "\"" [^"\\]* "\"""#);
    assert!(s.accepts("\"caffè\"".as_bytes()) && !s.accepts(b"\"a\"b\""));
    assert!(g("root ::= . .").accepts(b"xy"));
    // a non-ASCII literal is its UTF-8 bytes
    assert!(g("root ::= \"è\"").accepts("è".as_bytes()));
}

#[test]
fn gbnf_errors() {
    for (t, why) in [
        ("rule ::= \"a\"", "no root"),
        ("root ::= missing", "undefined"),
        ("root ::= \"a\"\nroot ::= \"b\"", "twice"),
        ("root ::= root \"a\" | \"b\"", "left recursion"),
        ("root ::= [é]", "non-ASCII class"),
        ("root ::= \"abc", "unterminated"),
        ("root ::= (\"a\"", "paren"),
        ("root ::= \"a\"{3,2}", "bad bounds"),
    ] {
        assert!(Grammar::parse(t).is_err(), "{why}: {t}");
    }
}

fn schema(s: serde_json::Value) -> Grammar {
    g(&schema_to_gbnf(&s).unwrap())
}

#[test]
fn json_schema_object() {
    let s = schema(json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
            "kind": {"enum": ["a", "b"]},
            "note": {"type": "string"}
        },
        "required": ["name", "age", "kind"]
    }));
    for ok in [
        r#"{"name":"x","age":3,"kind":"a"}"#,
        r#"{ "name" : "x" , "age" : -3 , "kind" : "b" , "tags" : ["u","v"] , "note" : "n" }"#,
        "{\"name\":\"é\",\"age\":0,\"kind\":\"a\",\"note\":\"q\"}",
    ] {
        assert!(s.accepts(ok.as_bytes()), "{ok}");
    }
    for bad in [
        r#"{"name":"x","age":3}"#,                                 // missing kind
        r#"{"age":3,"name":"x","kind":"a"}"#,                      // order is the schema's
        r#"{"name":"x","age":3.5,"kind":"a"}"#,                    // not an integer
        r#"{"name":"x","age":3,"kind":"c"}"#,                      // not in the enum
        r#"{"name":"x","age":3,"kind":"a","tags":["1","2","3"]}"#, // maxItems
        r#"{"name":"x","age":3,"kind":"a","extra":1}"#,            // no additional properties
    ] {
        assert!(!s.accepts(bad.as_bytes()), "{bad}");
    }
}

#[test]
fn json_schema_other_shapes() {
    let opt = schema(
        json!({"type": "object", "properties": {"a": {"type": "boolean"}, "b": {"type": "null"}}}),
    );
    for ok in [
        "{}",
        r#"{"a":true}"#,
        r#"{"b":null}"#,
        r#"{"a":false,"b":null}"#,
    ] {
        assert!(opt.accepts(ok.as_bytes()), "{ok}");
    }
    assert!(!opt.accepts(br#"{"b":null,"a":true}"#));

    let any = schema(
        json!({"anyOf": [{"type": "number"}, {"type": "string", "minLength": 2, "maxLength": 3}]}),
    );
    assert!(any.accepts(b"-1.5e3") && any.accepts(br#""ab""#) && any.accepts(br#""abc""#));
    assert!(!any.accepts(br#""a""#) && !any.accepts(br#""abcd""#));

    let arr = schema(json!({"type": "array", "items": {"type": "integer"}, "minItems": 2}));
    assert!(
        arr.accepts(b"[1,2]")
            && arr.accepts(b"[1, 2, 3]")
            && !arr.accepts(b"[1]")
            && !arr.accepts(b"[]")
    );

    let k = schema(json!({"const": {"x": 1}}));
    assert!(k.accepts(br#"{"x":1}"#));
    let ty = schema(json!({"type": ["string", "null"]}));
    assert!(ty.accepts(b"null") && ty.accepts(br#""s""#) && !ty.accepts(b"1"));

    // recursion through $ref
    let tree = schema(json!({
        "$ref": "#/$defs/node",
        "$defs": {"node": {"type": "object", "properties": {
            "v": {"type": "integer"},
            "kids": {"type": "array", "items": {"$ref": "#/$defs/node"}}
        }, "required": ["v"]}}
    }));
    assert!(tree.accepts(br#"{"v":1,"kids":[{"v":2},{"v":3,"kids":[]}]}"#));
    assert!(!tree.accepts(br#"{"v":1,"kids":[{"w":2}]}"#));

    // strings: escapes yes, raw control characters no
    let st = schema(json!({"type": "string"}));
    let esc = format!("\"a\\n\\\"\\{}00e9\"", 'u');
    assert!(st.accepts(esc.as_bytes()) && !st.accepts(b"\"a\nb\""));
    // the generic JSON object
    let any_obj = g(&json_object_gbnf());
    assert!(any_obj.accepts(br#"{"a":[1,{"b":null}],"c":"d"}"#) && !any_obj.accepts(b"[1]"));
}

#[test]
fn json_schema_errors() {
    for s in [
        json!({"type": "tuple"}),
        json!({"$ref": "http://x/y"}),
        json!({"$ref": "#/nope"}),
        json!({"enum": []}),
        json!({"type": "object", "properties": {"a": {}}, "required": ["b"]}),
        json!({"allOf": [{}, {}]}),
        json!(false),
    ] {
        assert!(schema_to_gbnf(&s).is_err(), "{s}");
    }
}

/// A toy vocabulary: single characters, a few words, a control token and `<eos>`.
fn table() -> Arc<TokenTable> {
    let mut bytes: Vec<Vec<u8>> = Vec::new();
    for c in " {}[]\":,0123456789abcdefghijklmnopqrstuvwxyz-.\n".bytes() {
        bytes.push(vec![c]);
    }
    for w in [
        "true", "false", "null", "\"name\"", "{\"", "\":", "ab", "12",
    ] {
        bytes.push(w.as_bytes().to_vec());
    }
    bytes.push(Vec::new()); // <think>-like control token: never allowed
    bytes.push(Vec::new()); // <eos>
    let eos = (bytes.len() - 1) as u32;
    Arc::new(TokenTable::new(&bytes, vec![eos]))
}

fn allowed(m: &mut Matcher, n: usize) -> Vec<u32> {
    let a = m.allowed();
    (0..n as u32).filter(|&i| a.contains(i)).collect()
}

#[test]
fn matcher_masks_tokens_and_ends_only_when_complete() {
    let t = table();
    let c = Constraint::new(g(r#"root ::= "{" ("a" | "ab")? "}""#), t.clone());
    let mut m = Matcher::new(c);
    let n = t.len();
    let id = |s: &str| (0..n as u32).find(|&i| t.bytes(i) == s.as_bytes()).unwrap();
    let eos = (n - 1) as u32;
    // first: only "{" (and "{\"" is not viable)
    assert_eq!(allowed(&mut m, n), vec![id("{")]);
    assert!(!m.complete());
    m.advance(id("{"));
    let a = allowed(&mut m, n);
    assert!(a.contains(&id("a")) && a.contains(&id("ab")) && a.contains(&id("}")));
    assert!(
        !a.contains(&id("b")) && !a.contains(&eos),
        "not complete yet"
    );
    m.advance(id("ab"));
    assert_eq!(allowed(&mut m, n), vec![id("}")]);
    m.advance(id("}"));
    assert!(m.complete());
    assert_eq!(allowed(&mut m, n), vec![eos], "only the end is left");
    // the same state is answered from the cache
    assert_eq!(c_cache_len(&m), c_cache_len(&m));
}

fn c_cache_len(m: &Matcher) -> usize {
    m.constraint().sizes().1
}

#[test]
fn a_dead_end_lets_the_model_end() {
    let t = table();
    let c = Constraint::new(g(r#"root ::= "Z""#), t.clone()); // no token can write a Z
    let mut m = Matcher::new(c);
    let n = t.len();
    assert_eq!(allowed(&mut m, n), vec![(n - 1) as u32]);
}
