//! Qwen4's chat template, rendered in Rust (the model's own Jinja template, which llama.cpp runs, is the
//! reference), and the parser that turns generated text back into reasoning, content and tool calls.

use serde_json::{Map, Value};

/// Python's `json.dumps` with its default separators, which the template's `tojson` uses: `", "` and
/// `": "`, keys in the order given, non-ASCII kept as is.
pub fn py_json(v: &Value) -> String {
    let mut s = String::new();
    write_py_json(v, &mut s);
    s
}

fn write_py_json(v: &Value, s: &mut String) {
    match v {
        Value::Array(a) => {
            s.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                write_py_json(x, s);
            }
            s.push(']');
        }
        Value::Object(o) => {
            s.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                s.push_str(&serde_json::to_string(k).unwrap());
                s.push_str(": ");
                write_py_json(x, s);
            }
            s.push('}');
        }
        _ => s.push_str(&serde_json::to_string(v).unwrap()),
    }
}

/// The text of a message's `content`: a string, or text parts (images are not supported here).
fn content_text(c: Option<&Value>) -> Result<String, String> {
    match c {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                match p {
                    Value::String(s) => out.push_str(s),
                    Value::Object(o) if o.get("type").and_then(Value::as_str) == Some("text") => {
                        out.push_str(o.get("text").and_then(Value::as_str).unwrap_or(""))
                    }
                    _ => return Err("only text content is supported".into()),
                }
            }
            Ok(out)
        }
        Some(v) => Ok(py_json(v)),
    }
}

/// Reasoning effort as the template names it: from `enable_thinking` and `reasoning_effort`.
pub fn effort(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> Result<String, String> {
    if let Some(e) = reasoning_effort {
        if !["xhigh", "high", "low", "off"].contains(&e) {
            return Err(format!("unexpected reasoning effort {e:?}"));
        }
    }
    Ok(match enable_thinking {
        None => reasoning_effort.unwrap_or("high").to_string(),
        Some(true) => {
            if reasoning_effort == Some("off") {
                return Err("enable_thinking=true conflicts with reasoning_effort=off".into());
            }
            reasoning_effort.unwrap_or("high").to_string()
        }
        Some(false) => {
            if reasoning_effort.is_some_and(|e| e != "off") {
                return Err("enable_thinking=false conflicts with a reasoning effort".into());
            }
            "off".to_string()
        }
    })
}

fn render_tool_calls(calls: &[Value], out: &mut String) -> Result<(), String> {
    for c in calls {
        let f = c.get("function").filter(|f| f.is_object()).unwrap_or(c);
        let name = f.get("name").and_then(Value::as_str).unwrap_or("");
        out.push_str(&format!("<tool_call>\n<function={name}>\n"));
        // OpenAI clients send the arguments as a JSON string; the template reads a mapping
        let args = match f.get("arguments") {
            Some(Value::String(s)) if s.trim().is_empty() => Value::Object(Map::new()),
            Some(Value::String(s)) => {
                serde_json::from_str(s).map_err(|e| format!("tool call arguments: {e}"))?
            }
            Some(v) => v.clone(),
            None => Value::Object(Map::new()),
        };
        let Value::Object(args) = args else {
            return Err("tool call arguments must be an object".into());
        };
        for (k, v) in &args {
            out.push_str(&format!("<parameter={k}>\n"));
            match v {
                Value::String(s) => out.push_str(s),
                v => out.push_str(&py_json(v)),
            }
            out.push_str("\n</parameter>\n");
        }
        out.push_str("</function>\n</tool_call>");
    }
    Ok(())
}

fn flush<'a>(pending: &mut Vec<(Option<usize>, &'a Value)>, out: &mut Vec<&'a Value>) {
    if pending.iter().all(|(p, _)| p.is_some()) {
        pending.sort_by_key(|(p, _)| p.unwrap());
    }
    out.extend(pending.drain(..).map(|(_, m)| m));
}

/// Tool results that follow an assistant turn are put in the order of its calls, when every one of
/// them names a call id of that turn and all are text (as the template does).
fn order_tool_results(messages: &[Value]) -> Vec<&Value> {
    let mut out: Vec<&Value> = vec![];
    let mut call_ids: Vec<String> = vec![];
    let mut pending: Vec<(Option<usize>, &Value)> = vec![];
    for m in messages {
        if m.get("role").and_then(Value::as_str) == Some("tool") {
            let text = matches!(
                m.get("content"),
                None | Some(Value::String(_)) | Some(Value::Null)
            ) || m.get("content").and_then(Value::as_array).is_some_and(|a| {
                a.iter()
                    .all(|p| p.is_string() || p.get("type").and_then(Value::as_str) == Some("text"))
            });
            let cid = m.get("tool_call_id").map(|v| match v {
                Value::String(s) => s.clone(),
                v => v.to_string(),
            });
            let pos = cid
                .and_then(|c| call_ids.iter().position(|x| *x == c))
                .filter(|_| text);
            pending.push((pos, m));
            continue;
        }
        flush(&mut pending, &mut out);
        if m.get("role").and_then(Value::as_str) == Some("assistant") {
            call_ids = m
                .get("tool_calls")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|c| c.get("id"))
                        .map(|v| match v {
                            Value::String(s) => s.clone(),
                            v => v.to_string(),
                        })
                        .collect()
                })
                .unwrap_or_default();
        }
        out.push(m);
    }
    flush(&mut pending, &mut out);
    out
}

/// The prompt for `messages` with `tools`, up to the generation prompt, and the generation prompt
/// (`<|im_start|>assistant\n<think>`, closed at once when effort is off). Two parts because the first
/// one is what the next request in a conversation starts with, so it is where the state is saved.
pub fn render(
    messages: &[Value],
    tools: &[Value],
    effort: &str,
) -> Result<(String, String), String> {
    let mut s = format!("<|im_start|>system\nReasoning effort is set to {effort}.");
    if !tools.is_empty() {
        s.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in tools {
            let t = if t.get("type").and_then(Value::as_str) == Some("function")
                && t.get("function").is_some()
            {
                t.clone()
            } else if let Some(f) = t.get("function") {
                serde_json::json!({"type": "function", "function": f})
            } else {
                serde_json::json!({"type": "function", "function": t})
            };
            s.push_str(&py_json(&t));
            s.push('\n');
        }
        s.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    s.push_str("<|im_end|>\n");
    for m in order_tool_results(messages) {
        let role = match m.get("role").and_then(Value::as_str) {
            Some("developer") => "system",
            Some(r) => r,
            None => return Err("a message has no role".into()),
        };
        match role {
            "system" | "user" => {
                s.push_str(&format!(
                    "<|im_start|>{role}\n{}<|im_end|>\n",
                    content_text(m.get("content"))?
                ));
            }
            "assistant" => {
                let reasoning = match m.get("reasoning_content").or_else(|| m.get("reasoning")) {
                    Some(Value::String(r)) => r.trim().to_string(),
                    Some(Value::Null) | None => String::new(),
                    Some(v) => py_json(v).trim().to_string(),
                };
                let content = content_text(m.get("content"))?;
                s.push_str("<|im_start|>assistant\n<think>");
                if effort == "off" && reasoning.is_empty() {
                    s.push_str("</think>");
                } else {
                    s.push_str(&reasoning);
                    s.push_str("</think>");
                }
                s.push_str(content.trim());
                if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
                    render_tool_calls(calls, &mut s)?;
                }
                s.push_str("<|im_end|>\n");
            }
            "tool" => {
                s.push_str(&format!(
                    "<|im_start|>tool\n{}\n<|im_end|>\n",
                    content_text(m.get("content"))?
                ));
            }
            r => return Err(format!("unexpected message role {r:?}")),
        }
    }
    let gen = if effort == "off" {
        "<|im_start|>assistant\n<think></think>"
    } else {
        "<|im_start|>assistant\n<think>"
    };
    Ok((s, gen.to_string()))
}

/// What the parser recognised in the generated text.
#[derive(Debug, PartialEq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    /// a complete tool call; arguments as a JSON object string
    Call {
        name: String,
        arguments: String,
    },
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Reasoning,
    Content,
    Call,
}

/// Splits generated text as it streams: reasoning until `</think>`, then content, with each
/// `<tool_call>...</tool_call>` block turned into a call. Text that could be the start of a marker is
/// held back until it is clear.
pub struct OutParser {
    mode: Mode,
    buf: String,
    /// nothing visible emitted yet in this mode (leading whitespace is dropped, as the template trims)
    fresh: bool,
    after_call: bool,
    /// parameter types by tool name, from the tools' JSON schemas
    types: std::collections::HashMap<String, Map<String, Value>>,
}

const THINK_END: &str = "</think>";
const CALL_START: &str = "<tool_call>";
const CALL_END: &str = "</tool_call>";

impl OutParser {
    /// `thinking`: the prompt ended inside `<think>`, so the output starts with reasoning.
    pub fn new(thinking: bool, tools: &[Value]) -> OutParser {
        let mut types = std::collections::HashMap::new();
        for t in tools {
            let f = t.get("function").unwrap_or(t);
            if let Some(name) = f.get("name").and_then(Value::as_str) {
                let props = f
                    .pointer("/parameters/properties")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                types.insert(name.to_string(), props);
            }
        }
        OutParser {
            mode: if thinking {
                Mode::Reasoning
            } else {
                Mode::Content
            },
            buf: String::new(),
            fresh: true,
            after_call: false,
            types,
        }
    }

    pub fn push(&mut self, text: &str) -> Vec<Delta> {
        self.buf.push_str(text);
        let mut out = vec![];
        loop {
            match self.mode {
                Mode::Reasoning => {
                    if let Some(i) = self.buf.find(THINK_END) {
                        let r = self.buf[..i].to_string();
                        self.emit(&r, &mut out);
                        self.buf.drain(..i + THINK_END.len());
                        self.mode = Mode::Content;
                        self.fresh = true;
                        continue;
                    }
                    let keep = held_back(&self.buf, THINK_END);
                    let r: String = self.buf.drain(..self.buf.len() - keep).collect();
                    self.emit(&r, &mut out);
                    break;
                }
                Mode::Content => {
                    if let Some(i) = self.buf.find(CALL_START) {
                        let c = self.buf[..i].to_string();
                        self.emit(&c, &mut out);
                        self.buf.drain(..i + CALL_START.len());
                        self.mode = Mode::Call;
                        continue;
                    }
                    let keep = held_back(&self.buf, CALL_START);
                    let c: String = self.buf.drain(..self.buf.len() - keep).collect();
                    self.emit(&c, &mut out);
                    break;
                }
                Mode::Call => {
                    let Some(i) = self.buf.find(CALL_END) else {
                        break;
                    };
                    let block = self.buf[..i].to_string();
                    self.buf.drain(..i + CALL_END.len());
                    out.push(self.parse_call(&block));
                    self.mode = Mode::Content;
                    self.after_call = true;
                }
            }
        }
        out
    }

    /// The end of the output: whatever was held back is text after all (an unfinished call is
    /// returned as content).
    pub fn finish(&mut self) -> Vec<Delta> {
        let rest = std::mem::take(&mut self.buf);
        let mut out = vec![];
        match self.mode {
            Mode::Call => out.push(Delta::Content(format!("{CALL_START}{rest}"))),
            _ => self.emit(&rest, &mut out),
        }
        out
    }

    fn emit(&mut self, text: &str, out: &mut Vec<Delta>) {
        let mut t = text;
        if self.fresh || self.after_call {
            t = t.trim_start();
        }
        if t.is_empty() {
            return;
        }
        self.fresh = false;
        self.after_call = false;
        out.push(match self.mode {
            Mode::Reasoning => Delta::Reasoning(t.to_string()),
            _ => Delta::Content(t.to_string()),
        });
    }

    fn parse_call(&self, block: &str) -> Delta {
        let b = block.trim();
        let name = b
            .strip_prefix("<function=")
            .and_then(|r| r.split_once('>'))
            .map(|(n, _)| n.trim().to_string())
            .unwrap_or_default();
        let props = self.types.get(&name);
        let mut args = Map::new();
        let mut rest = b;
        while let Some(i) = rest.find("<parameter=") {
            rest = &rest[i + "<parameter=".len()..];
            let Some((pname, after)) = rest.split_once('>') else {
                break;
            };
            let (raw, tail) = match after.find("</parameter>") {
                Some(j) => (&after[..j], &after[j + "</parameter>".len()..]),
                None => (after.split("</function>").next().unwrap_or(after), ""),
            };
            let raw = raw.strip_prefix('\n').unwrap_or(raw);
            let raw = raw.strip_suffix('\n').unwrap_or(raw);
            let ty = props
                .and_then(|p| p.get(pname.trim()))
                .and_then(|s| s.get("type"))
                .and_then(Value::as_str);
            let v = if ty == Some("string") {
                Value::String(raw.to_string())
            } else {
                serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
            };
            args.insert(pname.trim().to_string(), v);
            rest = tail;
        }
        Delta::Call {
            name,
            arguments: serde_json::to_string(&Value::Object(args)).unwrap(),
        }
    }
}

/// How many bytes at the end of `buf` could be the start of `marker` (and so must wait).
/// Stop strings in the content. Text that could be the start of one is held back; on a match the
/// content ends just before it and `hit` names the string.
pub struct Stops {
    stops: Vec<String>,
    buf: String,
    pub hit: Option<String>,
}

impl Stops {
    pub fn new(stops: Vec<String>) -> Stops {
        Stops {
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            buf: String::new(),
            hit: None,
        }
    }

    /// The content that can be passed on now.
    pub fn push(&mut self, text: &str) -> String {
        if self.hit.is_some() {
            return String::new();
        }
        if self.stops.is_empty() {
            return text.to_string();
        }
        self.buf.push_str(text);
        let found = self
            .stops
            .iter()
            .filter_map(|s| self.buf.find(s.as_str()).map(|i| (i, s.clone())))
            .min_by_key(|(i, _)| *i);
        if let Some((i, s)) = found {
            let out = self.buf[..i].to_string();
            self.buf.clear();
            self.hit = Some(s);
            return out;
        }
        let keep = self
            .stops
            .iter()
            .map(|s| held_back(&self.buf, s))
            .max()
            .unwrap_or(0);
        self.buf.drain(..self.buf.len() - keep).collect()
    }

    /// What was held back, when no stop string followed it.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.buf)
    }
}

fn held_back(buf: &str, marker: &str) -> usize {
    let mut n = marker.len().min(buf.len());
    while n > 0 {
        if buf.is_char_boundary(buf.len() - n) && marker.starts_with(&buf[buf.len() - n..]) {
            return n;
        }
        n -= 1;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn stop_strings() {
        let mut st = Stops::new(vec!["END".into(), "".into()]);
        assert_eq!(st.push("abc E"), "abc ");
        assert_eq!(st.push("N"), "");
        assert_eq!(st.push("x"), "ENx");
        assert_eq!(st.push("yEN"), "y");
        assert_eq!(st.push("Dzz"), "");
        assert_eq!(st.hit.as_deref(), Some("END"));
        assert_eq!(st.push("more"), "");
        let mut none = Stops::new(vec![]);
        assert_eq!(none.push("END"), "END");
        let mut tail = Stops::new(vec!["

"
        .into()]);
        assert_eq!(
            tail.push(
                "a
"
            ),
            "a"
        );
        assert_eq!(
            tail.finish(),
            "
"
        );
    }

    #[test]
    fn python_json_separators() {
        let v = json!({"b": [1, 2.5, "é\n"], "a": {"x": null}});
        assert_eq!(py_json(&v), r#"{"b": [1, 2.5, "é\n"], "a": {"x": null}}"#);
    }

    #[test]
    fn renders_a_tool_turn() {
        let tools = vec![
            json!({"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}),
        ];
        let msgs = vec![
            json!({"role": "system", "content": "Be brief."}),
            json!({"role": "user", "content": "Hi"}),
            json!({"role": "assistant", "content": "", "reasoning_content": " look ", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.txt\", \"n\": 3}"}}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "data"}),
        ];
        let (p, g) = render(&msgs, &tools, "high").unwrap();
        let want = "<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"read\", \"parameters\": {\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\"}}}}}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>look</think><tool_call>\n<function=read>\n<parameter=path>\na.txt\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\ndata\n<|im_end|>\n";
        assert_eq!(p, want);
        assert_eq!(g, "<|im_start|>assistant\n<think>");
        let (_, g) = render(&msgs, &tools, "off").unwrap();
        assert_eq!(g, "<|im_start|>assistant\n<think></think>");
    }

    #[test]
    fn tool_results_follow_call_order() {
        let msgs = vec![
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "function": {"name": "f", "arguments": "{}"}},
                {"id": "b", "function": {"name": "f", "arguments": "{}"}}]}),
            json!({"role": "tool", "tool_call_id": "b", "content": "B"}),
            json!({"role": "tool", "tool_call_id": "a", "content": "A"}),
        ];
        let (p, _) = render(&msgs, &[], "off").unwrap();
        assert!(p.find("tool\nA").unwrap() < p.find("tool\nB").unwrap());
    }

    #[test]
    fn effort_rules() {
        assert_eq!(effort(None, None).unwrap(), "high");
        assert_eq!(effort(Some(false), None).unwrap(), "off");
        assert_eq!(effort(Some(true), Some("low")).unwrap(), "low");
        assert!(effort(Some(false), Some("high")).is_err());
    }

    #[test]
    fn parses_streamed_output() {
        let tools = vec![
            json!({"type": "function", "function": {"name": "run", "parameters": {"properties": {"cmd": {"type": "string"}, "n": {"type": "integer"}}}}}),
        ];
        let mut p = OutParser::new(true, &tools);
        let text = "\nLet me think.</think>\n\nSure.\n<tool_call>\n<function=run>\n<parameter=cmd>\nls -la\n</parameter>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call>";
        let mut got = vec![];
        // one character at a time, to exercise the hold-back
        for c in text.chars() {
            got.extend(p.push(&c.to_string()));
        }
        got.extend(p.finish());
        let reasoning: String = got
            .iter()
            .filter_map(|d| {
                if let Delta::Reasoning(r) = d {
                    Some(r.as_str())
                } else {
                    None
                }
            })
            .collect();
        let content: String = got
            .iter()
            .filter_map(|d| {
                if let Delta::Content(r) = d {
                    Some(r.as_str())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(reasoning, "Let me think.");
        assert_eq!(content, "Sure.\n");
        let calls: Vec<&Delta> = got
            .iter()
            .filter(|d| matches!(d, Delta::Call { .. }))
            .collect();
        assert_eq!(
            calls,
            vec![&Delta::Call {
                name: "run".into(),
                arguments: r#"{"cmd":"ls -la","n":2}"#.into()
            }]
        );
    }

    #[test]
    fn unfinished_call_comes_back_as_text() {
        let mut p = OutParser::new(false, &[]);
        let mut got = p.push("ok <tool_call>\n<function=x>");
        got.extend(p.finish());
        assert_eq!(
            got,
            vec![
                Delta::Content("ok ".into()),
                Delta::Content("<tool_call>\n<function=x>".into())
            ]
        );
    }
}
