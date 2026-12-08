//! Output constrained to JSON, optionally matching a JSON schema. `Guard::check` says whether text is a
//! prefix of a matching document and whether it is one already; the server uses it to keep the
//! sampler to tokens that leave a valid prefix, and to end the output when the document is complete.
//!
//! The schema subset: `type` (one or a list), `properties`, `required`, `additionalProperties` (when
//! an object lists properties and says nothing, no others are allowed), `items`, `minItems`,
//! `maxItems`, `enum`, `const`, `anyOf`/`oneOf`, a one-element `allOf`, and local `$ref`s
//! (`#/$defs/...`). Other keywords (patterns, lengths, numeric bounds) are not enforced. Object keys
//! may come in any order, each at most once.

use serde_json::Value;

/// A run of whitespace longer than this is refused, so the model cannot pad forever.
const MAX_WS: usize = 24;
const MAX_DEPTH: usize = 48;

#[derive(Default)]
struct Out {
    /// positions just after a complete value
    ends: Vec<usize>,
    /// the text ran out inside a value that can still be completed
    partial: bool,
}

impl Out {
    fn partial() -> Out {
        Out {
            ends: vec![],
            partial: true,
        }
    }
    fn end(&mut self, e: usize) {
        if !self.ends.contains(&e) {
            self.ends.push(e);
        }
    }
    fn merge(&mut self, o: Out) {
        self.partial |= o.partial;
        for e in o.ends {
            self.end(e);
        }
    }
}

enum Ws {
    At(usize),
    Eof,
    TooLong,
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub struct Status {
    /// the text can still be continued into a matching document
    pub more: bool,
    /// the text is a matching document (up to trailing whitespace)
    pub complete: bool,
}

impl Status {
    pub fn valid(&self) -> bool {
        self.more || self.complete
    }
}

pub struct Guard {
    root: Value,
}

/// Whitespace at i: spaces, then at most one newline and its indentation (spaces or tabs), at most
/// MAX_WS bytes in all. Anything else (blank lines, stray tabs) is refused, so the model cannot pad.
fn ws(t: &[u8], i: usize) -> Ws {
    let mut j = i;
    while j < t.len() && t[j] == b' ' {
        j += 1;
    }
    if j < t.len() && t[j] == b'\n' {
        j += 1;
        while j < t.len() && matches!(t[j], b' ' | b'\t') {
            j += 1;
        }
    }
    if j - i > MAX_WS || (j < t.len() && matches!(t[j], b' ' | b'\t' | b'\n' | b'\r')) {
        Ws::TooLong
    } else if j == t.len() {
        Ws::Eof
    } else {
        Ws::At(j)
    }
}

/// A string at i (the opening quote): its end, or None when the text runs out (partial) — Err when
/// it cannot be a string.
fn string(t: &[u8], i: usize) -> Result<Option<usize>, ()> {
    if t[i] != b'"' {
        return Err(());
    }
    let mut j = i + 1;
    loop {
        let Some(&c) = t.get(j) else {
            return Ok(None);
        };
        match c {
            b'"' => return Ok(Some(j + 1)),
            b'\\' => {
                let Some(&e) = t.get(j + 1) else {
                    return Ok(None);
                };
                match e {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => j += 2,
                    b'u' => {
                        for k in 0..4 {
                            match t.get(j + 2 + k) {
                                None => return Ok(None),
                                Some(h) if h.is_ascii_hexdigit() => {}
                                Some(_) => return Err(()),
                            }
                        }
                        j += 6;
                    }
                    _ => return Err(()),
                }
            }
            c if c < 0x20 => return Err(()),
            c if c < 0x80 => j += 1,
            c => {
                // a UTF-8 sequence: a lead byte and its continuation bytes
                let n = match c {
                    0xC2..=0xDF => 2,
                    0xE0..=0xEF => 3,
                    0xF0..=0xF4 => 4,
                    _ => return Err(()),
                };
                for k in 1..n {
                    match t.get(j + k) {
                        None => return Ok(None),
                        Some(b) if (0x80..0xC0).contains(b) => {}
                        Some(_) => return Err(()),
                    }
                }
                j += n;
            }
        }
    }
}

fn number(t: &[u8], i: usize, integer: bool) -> Out {
    let mut o = Out::default();
    let n = t.len();
    let digits = |mut j: usize| {
        while j < n && t[j].is_ascii_digit() {
            j += 1;
        }
        j
    };
    let mut j = i;
    if t[j] == b'-' {
        j += 1;
        if j == n {
            return Out::partial();
        }
    }
    match t[j] {
        b'0' => j += 1,
        b'1'..=b'9' => j = digits(j),
        _ => return o,
    }
    if j == n {
        o.partial = true;
        o.end(n);
        return o;
    }
    if !integer && t[j] == b'.' {
        j += 1;
        if j == n {
            return Out::partial();
        }
        if !t[j].is_ascii_digit() {
            return o;
        }
        j = digits(j);
        if j == n {
            o.partial = true;
            o.end(n);
            return o;
        }
    }
    if !integer && (t[j] == b'e' || t[j] == b'E') {
        j += 1;
        if j < n && (t[j] == b'+' || t[j] == b'-') {
            j += 1;
        }
        if j == n {
            return Out::partial();
        }
        if !t[j].is_ascii_digit() {
            return o;
        }
        j = digits(j);
        if j == n {
            o.partial = true;
            o.end(n);
            return o;
        }
    }
    o.end(j);
    o
}

fn literals(t: &[u8], i: usize, lits: &[String]) -> Out {
    let mut o = Out::default();
    let rest = &t[i..];
    for l in lits {
        let l = l.as_bytes();
        if rest.len() < l.len() {
            if l.starts_with(rest) {
                o.partial = true;
            }
        } else if rest.starts_with(l) {
            o.end(i + l.len());
        }
    }
    o
}

const ANY: Value = Value::Bool(true);

impl Guard {
    /// `schema`: None for any JSON value.
    pub fn new(schema: Option<&Value>) -> Guard {
        Guard {
            root: schema.cloned().unwrap_or(Value::Bool(true)),
        }
    }

    pub fn check(&self, t: &[u8]) -> Status {
        let i = match ws(t, 0) {
            Ws::Eof => {
                return Status {
                    more: true,
                    complete: false,
                }
            }
            Ws::TooLong => {
                return Status {
                    more: false,
                    complete: false,
                }
            }
            Ws::At(i) => i,
        };
        let o = self.value(&self.root, t, i, 0);
        let complete = o.ends.iter().any(|&e| matches!(ws(t, e), Ws::Eof));
        Status {
            more: o.partial,
            complete,
        }
    }

    fn resolve<'a>(&'a self, mut s: &'a Value) -> &'a Value {
        for _ in 0..32 {
            match s.get("$ref").and_then(Value::as_str) {
                Some(r) if r.starts_with('#') => match self.root.pointer(&r[1..]) {
                    Some(v) => s = v,
                    None => return &ANY,
                },
                _ => return s,
            }
        }
        s
    }

    fn value(&self, s: &Value, t: &[u8], i: usize, d: usize) -> Out {
        if d > MAX_DEPTH {
            return Out::default();
        }
        if i >= t.len() {
            return Out::partial();
        }
        let s = self.resolve(s);
        let m = match s {
            Value::Bool(false) => return Out::default(),
            Value::Object(m) => m,
            _ => return self.any(t, i, d),
        };
        for k in ["anyOf", "oneOf"] {
            if let Some(alts) = m.get(k).and_then(Value::as_array) {
                let mut o = Out::default();
                for a in alts {
                    o.merge(self.value(a, t, i, d + 1));
                }
                return o;
            }
        }
        if let Some(all) = m.get("allOf").and_then(Value::as_array) {
            if all.len() == 1 {
                return self.value(&all[0], t, i, d + 1);
            }
        }
        if let Some(c) = m.get("const") {
            return literals(t, i, &[c.to_string()]);
        }
        if let Some(e) = m.get("enum").and_then(Value::as_array) {
            let lits: Vec<String> = e.iter().map(Value::to_string).collect();
            return literals(t, i, &lits);
        }
        let types: Vec<&str> = match m.get("type") {
            Some(Value::String(t)) => vec![t.as_str()],
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).collect(),
            _ if m.contains_key("properties") || m.contains_key("additionalProperties") => {
                vec!["object"]
            }
            _ if m.contains_key("items") => vec!["array"],
            _ => return self.any(t, i, d),
        };
        let mut o = Out::default();
        for ty in types {
            o.merge(self.typed(ty, s, t, i, d));
        }
        o
    }

    fn typed(&self, ty: &str, s: &Value, t: &[u8], i: usize, d: usize) -> Out {
        match ty {
            "string" => match string(t, i) {
                Ok(Some(e)) => {
                    let mut o = Out::default();
                    o.end(e);
                    o
                }
                Ok(None) => Out::partial(),
                Err(()) => Out::default(),
            },
            "integer" => number(t, i, true),
            "number" => number(t, i, false),
            "boolean" => literals(t, i, &["true".into(), "false".into()]),
            "null" => literals(t, i, &["null".into()]),
            "array" => self.array(s, t, i, d),
            "object" => self.object(s, t, i, d),
            _ => Out::default(),
        }
    }

    fn any(&self, t: &[u8], i: usize, d: usize) -> Out {
        match t[i] {
            b'"' => self.typed("string", &ANY, t, i, d),
            b'{' => self.typed("object", &Value::Object(Default::default()), t, i, d),
            b'[' => self.typed("array", &ANY, t, i, d),
            b'-' | b'0'..=b'9' => number(t, i, false),
            _ => literals(t, i, &["true".into(), "false".into(), "null".into()]),
        }
    }

    fn array(&self, s: &Value, t: &[u8], i: usize, d: usize) -> Out {
        let mut o = Out::default();
        if t[i] != b'[' {
            return o;
        }
        let items = s.get("items").unwrap_or(&ANY);
        let min = s.get("minItems").and_then(Value::as_u64).unwrap_or(0) as usize;
        let max = s
            .get("maxItems")
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        let j = match ws(t, i + 1) {
            Ws::Eof => return Out::partial(),
            Ws::TooLong => return o,
            Ws::At(j) => j,
        };
        if t[j] == b']' {
            if min == 0 {
                o.end(j + 1);
            }
            return o;
        }
        if max == Some(0) {
            return o;
        }
        let mut frontier = vec![(j, 0usize)];
        while let Some((p, n)) = frontier.pop() {
            let r = self.value(items, t, p, d + 1);
            o.partial |= r.partial;
            for e in r.ends {
                let k = match ws(t, e) {
                    Ws::Eof => {
                        o.partial = true;
                        continue;
                    }
                    Ws::TooLong => continue,
                    Ws::At(k) => k,
                };
                match t[k] {
                    b',' if max.is_none_or(|m| n + 1 < m) => match ws(t, k + 1) {
                        Ws::Eof => o.partial = true,
                        Ws::TooLong => {}
                        Ws::At(q) => frontier.push((q, n + 1)),
                    },
                    b']' if n + 1 >= min => o.end(k + 1),
                    _ => {}
                }
            }
        }
        o
    }

    fn object(&self, s: &Value, t: &[u8], i: usize, d: usize) -> Out {
        let mut o = Out::default();
        if t[i] != b'{' {
            return o;
        }
        let empty = serde_json::Map::new();
        let props = s
            .get("properties")
            .and_then(Value::as_object)
            .unwrap_or(&empty);
        let required: Vec<&str> = s
            .get("required")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let extra = match s.get("additionalProperties") {
            Some(v) => v,
            None if props.is_empty() => &ANY,
            None => &Value::Bool(false),
        };
        let extra_ok = *extra != Value::Bool(false);
        let j = match ws(t, i + 1) {
            Ws::Eof => return Out::partial(),
            Ws::TooLong => return o,
            Ws::At(j) => j,
        };
        if t[j] == b'}' {
            if required.is_empty() {
                o.end(j + 1);
            }
            return o;
        }
        let mut frontier: Vec<(usize, Vec<String>)> = vec![(j, vec![])];
        while let Some((p, seen)) = frontier.pop() {
            let ke = match string(t, p) {
                Err(()) => continue,
                Ok(None) => {
                    let raw = &t[p + 1..];
                    if extra_ok
                        || props
                            .keys()
                            .any(|k| !seen.contains(k) && k.as_bytes().starts_with(raw))
                    {
                        o.partial = true;
                    }
                    continue;
                }
                Ok(Some(e)) => e,
            };
            let key = String::from_utf8_lossy(&t[p + 1..ke - 1]).into_owned();
            if seen.contains(&key) {
                continue;
            }
            let vs = match props.get(&key) {
                Some(v) => v,
                None if extra_ok => extra,
                None => continue,
            };
            let c = match ws(t, ke) {
                Ws::Eof => {
                    o.partial = true;
                    continue;
                }
                Ws::TooLong => continue,
                Ws::At(c) => c,
            };
            if t[c] != b':' {
                continue;
            }
            let v = match ws(t, c + 1) {
                Ws::Eof => {
                    o.partial = true;
                    continue;
                }
                Ws::TooLong => continue,
                Ws::At(v) => v,
            };
            let r = self.value(vs, t, v, d + 1);
            o.partial |= r.partial;
            let mut seen = seen;
            seen.push(key);
            for e in r.ends {
                let k = match ws(t, e) {
                    Ws::Eof => {
                        o.partial = true;
                        continue;
                    }
                    Ws::TooLong => continue,
                    Ws::At(k) => k,
                };
                match t[k] {
                    b',' if extra_ok || props.keys().any(|p| !seen.contains(p)) => {
                        match ws(t, k + 1) {
                            Ws::Eof => o.partial = true,
                            Ws::TooLong => {}
                            Ws::At(q) => frontier.push((q, seen.clone())),
                        }
                    }
                    b'}' if required.iter().all(|r| seen.iter().any(|s| s == r)) => o.end(k + 1),
                    _ => {}
                }
            }
        }
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn st(g: &Guard, t: &str) -> (bool, bool) {
        let s = g.check(t.as_bytes());
        (s.more, s.complete)
    }

    #[test]
    fn any_json() {
        let g = Guard::new(None);
        assert_eq!(st(&g, ""), (true, false));
        assert_eq!(st(&g, "  {\"a\": [1, 2.5e"), (true, false));
        assert_eq!(
            st(&g, "{\"a\": [1, 2.5e3, true, null, \"x\\u00e9\"]}"),
            (false, true)
        );
        assert_eq!(st(&g, "{\"a\": [1, 2.5e3]} \n"), (false, true));
        assert_eq!(st(&g, "12"), (true, true));
        assert_eq!(st(&g, "{\"a\" 1}"), (false, false));
        assert_eq!(st(&g, "{\"a\": 01}"), (false, false));
        assert_eq!(st(&g, "[1,]"), (false, false));
        assert_eq!(st(&g, "{} x"), (false, false));
        assert_eq!(st(&g, "tr"), (true, false));
        assert_eq!(st(&g, "tx"), (false, false));
        assert_eq!(st(&g, &" ".repeat(MAX_WS + 1)), (false, false));
        assert_eq!(st(&g, "{\n    \"a\": 1\n}"), (false, true));
        assert_eq!(st(&g, "{\"a\":  \t1}"), (false, false));
        assert_eq!(st(&g, "{\n\n"), (false, false));
        // strings hold whole UTF-8 sequences
        assert!(g.check(b"\"Lu\xc3").more);
        assert!(g.check(b"\"Lu\xc3\xads\"").complete);
        assert!(!g.check(b"\"Lu\xc3s").valid());
        assert!(!g.check(b"\"Lu\xads").valid());
    }

    #[test]
    fn schema_objects() {
        let g = Guard::new(Some(&json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
                "tags": {"type": "array", "items": {"enum": ["a", "b"]}, "maxItems": 2},
                "pet": {"$ref": "#/$defs/Pet"}
            },
            "required": ["name", "age"],
            "$defs": {"Pet": {"anyOf": [{"type": "null"}, {"type": "object", "properties": {"kind": {"const": "cat"}}}]}}
        })));
        assert_eq!(st(&g, "{\"na"), (true, false));
        assert_eq!(st(&g, "{\"nx"), (false, false));
        assert_eq!(st(&g, "{\"name\": \"Al\", \"age\": 3}"), (false, true));
        assert_eq!(st(&g, "{\"age\": 3, \"name\": \"Al\"}"), (false, true));
        // a required key missing, a float for an integer, a repeated key, an unknown key
        assert_eq!(st(&g, "{\"name\": \"Al\"}"), (false, false));
        assert_eq!(st(&g, "{\"name\": \"Al\", \"age\": 3.5"), (false, false));
        assert_eq!(st(&g, "{\"name\": \"Al\", \"name\""), (false, false));
        assert_eq!(st(&g, "{\"zzz\""), (false, false));
        assert_eq!(
            st(
                &g,
                "{\"name\": \"A\", \"age\": 1, \"tags\": [\"a\", \"b\"]}"
            ),
            (false, true)
        );
        assert_eq!(
            st(&g, "{\"name\": \"A\", \"age\": 1, \"tags\": [\"c\"]"),
            (false, false)
        );
        assert_eq!(
            st(&g, "{\"name\": \"A\", \"age\": 1, \"tags\": [\"a\", \"b\","),
            (false, false)
        );
        assert_eq!(
            st(&g, "{\"name\": \"A\", \"age\": 1, \"pet\": null}"),
            (false, true)
        );
        assert_eq!(
            st(&g, "{\"name\": \"A\", \"age\": 1, \"pet\": {\"kind\": \"c"),
            (true, false)
        );
        assert_eq!(
            st(
                &g,
                "{\"name\": \"A\", \"age\": 1, \"pet\": {\"kind\": \"dog\"}"
            ),
            (false, false)
        );
        // once every key is used, a comma cannot follow
        let one = Guard::new(Some(&json!({"properties": {"a": {"type": "boolean"}}})));
        assert_eq!(st(&one, "{\"a\": true}"), (false, true));
        assert_eq!(st(&one, "{\"a\": true,"), (false, false));
    }
}
