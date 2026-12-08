//! Anthropic's Messages API on the chat server. A request is translated into the OpenAI shape the
//! template renderer takes; the output deltas are put into content blocks (thinking, text, tool_use)
//! and, when streaming, into the Messages stream events.

use crate::chat::Delta;
use serde_json::{json, Value};

/// The text of a `system` value or a `tool_result` content: a string or a list of text blocks.
fn text_of(c: Option<&Value>) -> Result<String, String> {
    match c {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                match p.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if !out.is_empty() {
                            out.push('\n');
                        }
                        out.push_str(p.get("text").and_then(Value::as_str).unwrap_or(""));
                    }
                    Some(t) => return Err(format!("{t} content is not supported")),
                    None => return Err("a content block has no type".into()),
                }
            }
            Ok(out)
        }
        Some(_) => Err("content must be a string or a list of blocks".into()),
    }
}

/// An Anthropic Messages request as an OpenAI chat request. Thinking is off unless the request turns
/// it on, as in the Messages API.
pub fn to_openai(b: &Value) -> Result<Value, String> {
    let mut msgs = vec![];
    let system = text_of(b.get("system"))?;
    if !system.is_empty() {
        msgs.push(json!({"role": "system", "content": system}));
    }
    let messages = b
        .get("messages")
        .and_then(Value::as_array)
        .ok_or("no messages")?;
    for m in messages {
        let role = m
            .get("role")
            .and_then(Value::as_str)
            .ok_or("a message has no role")?;
        let blocks = match m.get("content") {
            Some(Value::String(s)) => vec![json!({"type": "text", "text": s})],
            Some(Value::Array(a)) => a.clone(),
            _ => return Err("a message has no content".into()),
        };
        let kind = |bl: &Value| {
            bl.get("type")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string()
        };
        let text = |bl: &Value| {
            bl.get("text")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string()
        };
        match role {
            "user" => {
                let (mut t, mut results) = (String::new(), 0);
                for bl in &blocks {
                    match kind(bl).as_str() {
                        "text" => t.push_str(&text(bl)),
                        "tool_result" => {
                            let mut c = text_of(bl.get("content"))?;
                            if bl.get("is_error").and_then(Value::as_bool) == Some(true) {
                                c = format!("Error: {c}");
                            }
                            let id = bl.get("tool_use_id").cloned().unwrap_or(Value::Null);
                            msgs.push(json!({"role": "tool", "tool_call_id": id, "content": c}));
                            results += 1;
                        }
                        "" => return Err("a content block has no type".into()),
                        k => return Err(format!("{k} content is not supported")),
                    }
                }
                if !t.is_empty() || results == 0 {
                    msgs.push(json!({"role": "user", "content": t}));
                }
            }
            "assistant" => {
                let (mut t, mut reasoning, mut calls) = (String::new(), String::new(), vec![]);
                for bl in &blocks {
                    match kind(bl).as_str() {
                        "text" => t.push_str(&text(bl)),
                        "thinking" => reasoning
                            .push_str(bl.get("thinking").and_then(Value::as_str).unwrap_or("")),
                        "redacted_thinking" => {}
                        "tool_use" => calls.push(json!({
                            "id": bl.get("id").cloned().unwrap_or(Value::Null),
                            "type": "function",
                            "function": {
                                "name": bl.get("name").and_then(Value::as_str).unwrap_or(""),
                                "arguments": bl.get("input").cloned().unwrap_or(json!({})),
                            },
                        })),
                        "" => return Err("a content block has no type".into()),
                        k => return Err(format!("{k} content is not supported")),
                    }
                }
                let mut o = json!({"role": "assistant", "content": t});
                if !reasoning.is_empty() {
                    o["reasoning_content"] = json!(reasoning);
                }
                if !calls.is_empty() {
                    o["tool_calls"] = json!(calls);
                }
                msgs.push(o);
            }
            r => return Err(format!("unexpected message role {r:?}")),
        }
    }
    let mut out = json!({"messages": msgs});
    if let Some(tools) = b.get("tools").and_then(Value::as_array) {
        let mut ts = vec![];
        for t in tools {
            let name = t
                .get("name")
                .and_then(Value::as_str)
                .ok_or("a tool has no name")?;
            let params = t
                .get("input_schema")
                .cloned()
                .unwrap_or(json!({"type": "object", "properties": {}}));
            let mut f = json!({"name": name, "parameters": params});
            if let Some(d) = t.get("description") {
                f["description"] = d.clone();
            }
            ts.push(json!({"type": "function", "function": f}));
        }
        out["tools"] = json!(ts);
    }
    if b.pointer("/tool_choice/type").and_then(Value::as_str) == Some("none") {
        out["tool_choice"] = json!("none");
    }
    let think = match b.pointer("/thinking/type").and_then(Value::as_str) {
        Some("enabled") => {
            if let Some(n) = b.pointer("/thinking/budget_tokens") {
                out["thinking_budget_tokens"] = n.clone();
            }
            true
        }
        Some("adaptive") => true,
        None | Some("disabled") => false,
        Some(t) => return Err(format!("unexpected thinking type {t:?}")),
    };
    out["chat_template_kwargs"] = json!({"enable_thinking": think});
    for k in ["max_tokens", "temperature", "top_p", "top_k", "stream"] {
        if let Some(v) = b.get(k) {
            out[k] = v.clone();
        }
    }
    // the Messages API samples at temperature 1 unless told otherwise
    if b.get("temperature").is_none() {
        out["temperature"] = json!(1.0);
    }
    if let Some(s) = b.get("stop_sequences") {
        out["stop"] = s.clone();
    }
    // structured outputs: {"type": "json_schema", "schema": {...}}
    if let Some(f) = b.get("output_format").filter(|f| !f.is_null()) {
        out["response_format"] = f.clone();
    }
    Ok(out)
}

#[derive(PartialEq)]
enum Open {
    None,
    Thinking,
    Text,
}

/// Content blocks built from output deltas, and the stream events for each step.
pub struct Blocks {
    pub blocks: Vec<Value>,
    open: Open,
    call_id: String,
}

impl Blocks {
    pub fn new(call_id: String) -> Blocks {
        Blocks {
            blocks: vec![],
            open: Open::None,
            call_id,
        }
    }

    fn close(&mut self, ev: &mut Vec<(&'static str, Value)>) {
        if self.open != Open::None {
            let i = self.blocks.len() - 1;
            ev.push((
                "content_block_stop",
                json!({"type": "content_block_stop", "index": i}),
            ));
            self.open = Open::None;
        }
    }

    fn start(&mut self, block: Value, ev: &mut Vec<(&'static str, Value)>) -> usize {
        let i = self.blocks.len();
        ev.push((
            "content_block_start",
            json!({"type": "content_block_start", "index": i, "content_block": block}),
        ));
        self.blocks.push(block);
        i
    }

    /// The events (name, data) for a delta, which is also added to `blocks`.
    pub fn push(&mut self, d: Delta) -> Vec<(&'static str, Value)> {
        let mut ev = vec![];
        let (want, field, delta_type, piece) = match d {
            Delta::Reasoning(t) => (Open::Thinking, "thinking", "thinking_delta", t),
            Delta::Content(t) => (Open::Text, "text", "text_delta", t),
            Delta::Call { name, arguments } => {
                self.close(&mut ev);
                let id = format!("{}_{}", self.call_id, self.blocks.len());
                let i = self.start(
                    json!({"type": "tool_use", "id": id, "name": name, "input": {}}),
                    &mut ev,
                );
                ev.push((
                    "content_block_delta",
                    json!({"type": "content_block_delta", "index": i,
                           "delta": {"type": "input_json_delta", "partial_json": arguments}}),
                ));
                ev.push((
                    "content_block_stop",
                    json!({"type": "content_block_stop", "index": i}),
                ));
                self.blocks[i]["input"] = serde_json::from_str(&arguments).unwrap_or(json!({}));
                return ev;
            }
        };
        if self.open != want {
            self.close(&mut ev);
            let block = if want == Open::Thinking {
                json!({"type": "thinking", "thinking": "", "signature": ""})
            } else {
                json!({"type": "text", "text": ""})
            };
            self.start(block, &mut ev);
            self.open = want;
        }
        let i = self.blocks.len() - 1;
        let mut acc = self.blocks[i][field].as_str().unwrap_or("").to_string();
        acc.push_str(&piece);
        self.blocks[i][field] = json!(acc);
        ev.push((
            "content_block_delta",
            json!({"type": "content_block_delta", "index": i, "delta": {"type": delta_type, field: piece}}),
        ));
        ev
    }

    /// Closes the open block.
    pub fn finish(&mut self) -> Vec<(&'static str, Value)> {
        let mut ev = vec![];
        self.close(&mut ev);
        ev
    }

    pub fn has_tool_use(&self) -> bool {
        self.blocks.iter().any(|b| b["type"] == "tool_use")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translates_a_tool_conversation() {
        let b = json!({
            "model": "x", "max_tokens": 100, "system": [{"type": "text", "text": "Be brief."}],
            "thinking": {"type": "enabled", "budget_tokens": 64},
            "stop_sequences": ["END"],
            "tools": [{"name": "read", "description": "Read a file",
                       "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}],
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "look", "signature": ""},
                    {"type": "text", "text": "Reading."},
                    {"type": "tool_use", "id": "t1", "name": "read", "input": {"path": "a.txt"}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "data"}]},
                    {"type": "text", "text": "Thanks"}]}
            ]
        });
        let o = to_openai(&b).unwrap();
        assert_eq!(
            o["messages"],
            json!([
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Reading.", "reasoning_content": "look",
                 "tool_calls": [{"id": "t1", "type": "function",
                                 "function": {"name": "read", "arguments": {"path": "a.txt"}}}]},
                {"role": "tool", "tool_call_id": "t1", "content": "data"},
                {"role": "user", "content": "Thanks"}
            ])
        );
        assert_eq!(o["tools"][0]["function"]["name"], "read");
        assert_eq!(o["tools"][0]["function"]["parameters"]["type"], "object");
        assert_eq!(o["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(o["thinking_budget_tokens"], 64);
        assert_eq!(o["stop"], json!(["END"]));
        assert_eq!(o["temperature"], 1.0);
        // the rendered prompt has the same shape as an OpenAI request's
        let tools = o["tools"].as_array().unwrap();
        let (p, _) = crate::chat::render(o["messages"].as_array().unwrap(), tools, "high").unwrap();
        assert!(p.contains("<tool_call>\n<function=read>\n<parameter=path>\na.txt\n</parameter>"));
        assert!(
            p.contains("<|im_start|>tool\ndata\n<|im_end|>\n<|im_start|>user\nThanks<|im_end|>")
        );
    }

    #[test]
    fn thinking_is_off_by_default_and_images_are_refused() {
        let o = to_openai(&json!({"messages": [{"role": "user", "content": "Hi"}]})).unwrap();
        assert_eq!(o["chat_template_kwargs"]["enable_thinking"], false);
        let img =
            json!({"messages": [{"role": "user", "content": [{"type": "image", "source": {}}]}]});
        assert!(to_openai(&img).is_err());
    }

    #[test]
    fn blocks_and_events() {
        let mut b = Blocks::new("toolu_x".into());
        let names =
            |ev: Vec<(&'static str, Value)>| ev.into_iter().map(|e| e.0).collect::<Vec<_>>();
        assert_eq!(
            names(b.push(Delta::Reasoning("hm".into()))),
            ["content_block_start", "content_block_delta"]
        );
        assert_eq!(
            names(b.push(Delta::Reasoning("m".into()))),
            ["content_block_delta"]
        );
        assert_eq!(
            names(b.push(Delta::Content("Hi".into()))),
            [
                "content_block_stop",
                "content_block_start",
                "content_block_delta"
            ]
        );
        let ev = b.push(Delta::Call {
            name: "read".into(),
            arguments: r#"{"path":"a"}"#.into(),
        });
        assert_eq!(
            names(ev),
            [
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop"
            ]
        );
        assert!(b.finish().is_empty());
        assert_eq!(
            b.blocks,
            vec![
                json!({"type": "thinking", "thinking": "hmm", "signature": ""}),
                json!({"type": "text", "text": "Hi"}),
                json!({"type": "tool_use", "id": "toolu_x_2", "name": "read", "input": {"path": "a"}}),
            ]
        );
        assert!(b.has_tool_use());
    }
}
