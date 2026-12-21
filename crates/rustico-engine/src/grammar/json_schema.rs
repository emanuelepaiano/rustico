//! JSON Schema to GBNF, for the part of the schema language that constrains what a model writes:
//! `type` (also a list), `properties` / `required`, `items` with `minItems` / `maxItems`,
//! `enum` / `const`, `anyOf` / `oneOf`, `allOf` with one member, `$ref` into `#/$defs` and
//! `#/definitions` (recursion included), string `minLength` / `maxLength`. `pattern`, `format`
//! and the numeric bounds are not enforced (the value is still a string / number); a keyword
//! that would change what is valid and that is not understood is refused rather than ignored.

use std::collections::HashMap;

use serde_json::Value;

use super::GrammarError;

const PRELUDE: &str = r#"ws ::= | " " | "\n" [ \t]{0,20}
boolean ::= ("true" | "false") ws
null ::= "null" ws
string ::= "\"" ([^"\\\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}))* "\"" ws
number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [0-9]+)? ws
integer ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ws
value ::= object | array | string | number | boolean | null
object ::= "{" ws (string ":" ws value ("," ws string ":" ws value)*)? "}" ws
array ::= "[" ws (value ("," ws value)*)? "]" ws
"#;

/// Any JSON object (`response_format: {"type": "json_object"}`).
pub fn json_object_gbnf() -> String {
    format!("{PRELUDE}root ::= object\n")
}

fn err<T>(m: impl Into<String>) -> Result<T, GrammarError> {
    Err(GrammarError::Schema(m.into()))
}

/// A GBNF literal for `s`.
fn lit(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\x{:02X}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

struct Conv<'a> {
    root: &'a Value,
    rules: Vec<(String, String)>,
    by_body: HashMap<String, String>,
    refs: HashMap<String, String>,
    n: usize,
}

impl<'a> Conv<'a> {
    fn fresh(&mut self) -> String {
        self.n += 1;
        format!("r{}", self.n)
    }

    /// Names `body` (the same body gets the same rule).
    fn add(&mut self, body: String) -> String {
        if let Some(n) = self.by_body.get(&body) {
            return n.clone();
        }
        let n = self.fresh();
        self.by_body.insert(body.clone(), n.clone());
        self.rules.push((n.clone(), body));
        n
    }

    fn json_lit(v: &Value) -> String {
        format!("{} ws", lit(&v.to_string()))
    }

    fn visit(&mut self, sch: &Value, depth: usize) -> Result<String, GrammarError> {
        if depth > 64 {
            return err("schema nesting is too deep");
        }
        let o = match sch {
            Value::Bool(true) => return Ok("value".into()),
            Value::Bool(false) => return err("`false` schema: nothing is valid"),
            Value::Object(o) => o,
            _ => return err("a schema is an object or a boolean"),
        };
        if o.is_empty() {
            return Ok("value".into());
        }
        if let Some(Value::String(r)) = o.get("$ref") {
            if let Some(n) = self.refs.get(r) {
                return Ok(n.clone());
            }
            let Some(path) = r.strip_prefix('#') else {
                return err(format!(
                    "$ref {r}: only references inside the schema (#/...)"
                ));
            };
            let Some(target) = self.root.pointer(path) else {
                return err(format!("$ref {r} does not resolve"));
            };
            // the name exists before the body, so a recursive schema refers to itself
            let name = self.fresh();
            self.refs.insert(r.clone(), name.clone());
            let inner = self.visit(&target.clone(), depth + 1)?;
            self.rules.push((name.clone(), inner));
            return Ok(name);
        }
        if let Some(c) = o.get("const") {
            return Ok(self.add(Self::json_lit(c)));
        }
        if let Some(Value::Array(e)) = o.get("enum") {
            if e.is_empty() {
                return err("empty enum");
            }
            let body = e.iter().map(Self::json_lit).collect::<Vec<_>>().join(" | ");
            return Ok(self.add(body));
        }
        for k in ["anyOf", "oneOf"] {
            if let Some(Value::Array(a)) = o.get(k) {
                let mut names = Vec::new();
                for s in a {
                    names.push(self.visit(s, depth + 1)?);
                }
                if names.is_empty() {
                    return err(format!("empty {k}"));
                }
                return Ok(self.add(names.join(" | ")));
            }
        }
        if let Some(Value::Array(a)) = o.get("allOf") {
            if a.len() == 1 {
                return self.visit(&a[0], depth + 1);
            }
            return err("allOf with several members is not supported");
        }
        match o.get("type") {
            Some(Value::Array(ts)) => {
                let mut names = Vec::new();
                for t in ts {
                    let mut s = o.clone();
                    s.insert("type".into(), t.clone());
                    names.push(self.visit(&Value::Object(s), depth + 1)?);
                }
                Ok(self.add(names.join(" | ")))
            }
            Some(Value::String(t)) => self.typed(t, o, depth),
            None if o.contains_key("properties") => self.typed("object", o, depth),
            None if o.contains_key("items") => self.typed("array", o, depth),
            None => Ok("value".into()),
            _ => err("`type` is a string or a list of strings"),
        }
    }

    fn typed(
        &mut self,
        t: &str,
        o: &serde_json::Map<String, Value>,
        depth: usize,
    ) -> Result<String, GrammarError> {
        match t {
            "boolean" | "null" | "number" | "integer" => Ok(t.to_string()),
            "string" => {
                let (min, max) = (
                    o.get("minLength").and_then(Value::as_u64),
                    o.get("maxLength").and_then(Value::as_u64),
                );
                if min.is_none() && max.is_none() {
                    return Ok("string".into());
                }
                let ch = r#"([^"\\\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}))"#;
                let q = match (min, max) {
                    (Some(a), Some(b)) => format!("{{{a},{b}}}"),
                    (Some(a), None) => format!("{{{a},}}"),
                    (None, Some(b)) => format!("{{0,{b}}}"),
                    (None, None) => unreachable!(),
                };
                Ok(self.add(format!(r#""\"" {ch}{q} "\"" ws"#)))
            }
            "array" => {
                let item = match o.get("items") {
                    Some(s) => self.visit(s, depth + 1)?,
                    None => "value".into(),
                };
                let min = o.get("minItems").and_then(Value::as_u64).unwrap_or(0);
                let max = o.get("maxItems").and_then(Value::as_u64);
                if max.is_some_and(|m| m < min) {
                    return err("maxItems < minItems");
                }
                let rest = |lo: u64, hi: Option<u64>| match hi {
                    Some(h) => format!("(\",\" ws {item}){{{lo},{h}}}"),
                    None => format!("(\",\" ws {item}){{{lo},}}"),
                };
                let body = if min == 0 {
                    match max {
                        Some(0) => r#""[" ws "]" ws"#.to_string(),
                        _ => format!(r#""[" ws ({item} {})? "]" ws"#, rest(0, max.map(|m| m - 1))),
                    }
                } else {
                    format!(
                        r#""[" ws {item} {} "]" ws"#,
                        rest(min - 1, max.map(|m| m - 1))
                    )
                };
                Ok(self.add(body))
            }
            "object" => {
                let props = o.get("properties").and_then(Value::as_object);
                let Some(props) = props else {
                    return Ok("object".into());
                };
                let required: Vec<&str> = o
                    .get("required")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                for r in &required {
                    if !props.contains_key(*r) {
                        return err(format!(
                            "required property {r} has no schema in `properties`"
                        ));
                    }
                }
                let mut req: Vec<String> = Vec::new();
                let mut opt: Vec<String> = Vec::new();
                for (k, s) in props {
                    let v = self.visit(s, depth + 1)?;
                    let kv = self.add(format!("{} ws \":\" ws {v}", lit(&format!("\"{k}\""))));
                    if required.contains(&k.as_str()) {
                        req.push(kv);
                    } else {
                        opt.push(kv);
                    }
                }
                let mut parts = String::new();
                if !req.is_empty() {
                    parts.push_str(&req.join(" \",\" ws "));
                    for k in &opt {
                        parts.push_str(&format!(" (\",\" ws {k})?"));
                    }
                } else if !opt.is_empty() {
                    let alts: Vec<String> = (0..opt.len())
                        .map(|i| {
                            let mut a = opt[i].clone();
                            for k in &opt[i + 1..] {
                                a.push_str(&format!(" (\",\" ws {k})?"));
                            }
                            a
                        })
                        .collect();
                    parts = format!("({})?", alts.join(" | "));
                }
                Ok(self.add(format!("\"{{\" ws {parts} \"}}\" ws")))
            }
            other => err(format!("type {other:?} is not supported")),
        }
    }
}

/// GBNF for a JSON schema; the start rule is `root`.
pub fn schema_to_gbnf(schema: &Value) -> Result<String, GrammarError> {
    let mut c = Conv {
        root: schema,
        rules: Vec::new(),
        by_body: HashMap::new(),
        refs: HashMap::new(),
        n: 0,
    };
    let root = c.visit(schema, 0)?;
    let mut out = String::from(PRELUDE);
    out.push_str(&format!("root ::= {root}\n"));
    for (n, b) in &c.rules {
        out.push_str(&format!("{n} ::= {b}\n"));
    }
    Ok(out)
}

/// A GBNF literal that matches exactly `s`.
pub fn gbnf_literal(s: &str) -> String {
    lit(s)
}

/// GBNF for several schemas at once, for grammars that embed them (tool-call arguments): the
/// prelude and the rules of every schema (names do not collide) without a `root`, plus the rule
/// name that matches each schema, in order.
pub fn schemas_to_gbnf(schemas: &[Value]) -> Result<(String, Vec<String>), GrammarError> {
    let mut out = String::from(PRELUDE);
    let mut roots = Vec::with_capacity(schemas.len());
    let mut n = 0;
    for schema in schemas {
        let mut c = Conv {
            root: schema,
            rules: Vec::new(),
            by_body: HashMap::new(),
            refs: HashMap::new(),
            n,
        };
        roots.push(c.visit(schema, 0)?);
        n = c.n;
        for (name, body) in &c.rules {
            out.push_str(&format!("{name} ::= {body}\n"));
        }
    }
    Ok((out, roots))
}
