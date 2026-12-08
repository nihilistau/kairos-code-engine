//! An OpenAI-compatible chat server on the GPU decoder: `/v1/chat/completions` (streaming or not,
//! with tools), `/v1/models` and `/health`. It speaks llama-server's dialect where kc relies on it:
//! `reasoning_content`, `chat_template_kwargs.enable_thinking`, `thinking_budget_tokens`, `timings`.
//!
//! One engine thread owns the GPU (a CUDA context is bound to the thread that made it) and runs one
//! request at a time; connection threads render and tokenize, then stream what it sends back. The
//! state after each prompt (up to its generation prompt) is kept, so the next request of the same
//! conversation only runs what was added.

use crate::chat::{self, Delta, OutParser};
use crate::gpu::GpuModel;
use crate::model::Model;
use crate::sample::Sampler;
use crate::tokenizer::Tokenizer;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub struct Opts {
    pub host: String,
    pub port: u16,
    pub alias: String,
    pub ctx: usize,
    pub expert_mib: usize,
    pub ram_experts: bool,
}

struct Job {
    prefix: Vec<u32>,
    gen: Vec<u32>,
    max_tokens: usize,
    sampler: Sampler,
    stop: Vec<u32>,
    /// the output starts in reasoning; `think_end` is `</think>`
    thinking: bool,
    think_end: u32,
    think_budget: Option<usize>,
    cancel: Arc<AtomicBool>,
    tx: Sender<Ev>,
}

enum Ev {
    Token(u32),
    Done(Done),
    Error(String),
}

struct Done {
    finish: &'static str,
    prompt_n: usize,
    cache_n: usize,
    prompt_ms: f64,
    predicted_n: usize,
    predicted_ms: f64,
}

fn run_job(g: &mut GpuModel, job: Job) {
    let t0 = Instant::now();
    let total = job.prefix.len() + job.gen.len();
    if total >= g.max_ctx {
        let _ = job.tx.send(Ev::Error(format!(
            "the prompt is {total} tokens; the context is {}",
            g.max_ctx
        )));
        return;
    }
    // the saved state is reused when this prompt starts with the prompt it was saved after
    let cached = if !g.saved_tokens.is_empty() && job.prefix.starts_with(&g.saved_tokens) {
        g.restore_state();
        g.saved_tokens.len()
    } else {
        g.reset();
        0
    };
    for &t in &job.prefix[cached..] {
        if job.cancel.load(Ordering::Relaxed) {
            return;
        }
        g.step_inner(t, false);
    }
    if job.prefix.len() > cached || cached == 0 {
        g.save_state();
    }
    let mut logits = vec![];
    for (i, &t) in job.gen.iter().enumerate() {
        if let Some(l) = g.step_inner(t, i + 1 == job.gen.len()) {
            logits = l;
        }
    }
    let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = Instant::now();
    let mut sampler = job.sampler;
    let (mut n, mut in_think, mut think_n) = (0usize, job.thinking, 0usize);
    let finish = loop {
        if n >= job.max_tokens || g.tokens.len() + 1 >= g.max_ctx {
            break "length";
        }
        let mut tok = sampler.sample(&logits);
        if in_think {
            if tok == job.think_end {
                in_think = false;
            } else {
                think_n += 1;
                // out of thinking budget: close the reasoning instead
                if job.think_budget.is_some_and(|b| think_n >= b) {
                    tok = job.think_end;
                    in_think = false;
                }
            }
        }
        if job.stop.contains(&tok) {
            break "stop";
        }
        if job.tx.send(Ev::Token(tok)).is_err() || job.cancel.load(Ordering::Relaxed) {
            break "stop";
        }
        n += 1;
        logits = g.step(tok);
    };
    let _ = job.tx.send(Ev::Done(Done {
        finish,
        prompt_n: total - cached,
        cache_n: cached,
        prompt_ms,
        predicted_n: n,
        predicted_ms: t1.elapsed().as_secs_f64() * 1e3,
    }));
}

struct Shared {
    tk: Arc<Tokenizer>,
    jobs: std::sync::Mutex<Sender<Job>>,
    alias: String,
    eos: Vec<u32>,
    think_end: u32,
}

pub fn serve(m: &'static Model, tk: Tokenizer, o: Opts) {
    let (job_tx, job_rx) = channel::<Job>();
    let (ready_tx, ready_rx) = channel();
    let (ctx, mib, ram) = (o.ctx, o.expert_mib, o.ram_experts);
    std::thread::spawn(move || {
        let t = Instant::now();
        let mut g = GpuModel::new(m, ctx, mib, ram);
        eprintln!(
            "gpu ready in {:.1} s: ctx {ctx}, {} expert slots",
            t.elapsed().as_secs_f32(),
            g.n_slots()
        );
        ready_tx.send(()).unwrap();
        for job in job_rx {
            run_job(&mut g, job);
        }
    });
    ready_rx.recv().expect("the engine thread failed to start");
    let id = |s: &str| tk.id(s).unwrap_or_else(|| panic!("no {s} token"));
    let eos: Vec<u32> = ["<|im_end|>", "<|endoftext|>"]
        .iter()
        .filter_map(|s| tk.id(s))
        .collect();
    let think_end = id("</think>");
    let sh = Arc::new(Shared {
        tk: Arc::new(tk),
        jobs: std::sync::Mutex::new(job_tx),
        alias: o.alias,
        eos,
        think_end,
    });
    let addr = format!("{}:{}", o.host, o.port);
    let l = TcpListener::bind(&addr).unwrap_or_else(|e| panic!("{addr}: {e}"));
    eprintln!("listening on http://{addr}");
    for s in l.incoming().flatten() {
        let sh = sh.clone();
        std::thread::spawn(move || {
            if let Err(e) = handle(s, &sh) {
                eprintln!("connection: {e}");
            }
        });
    }
}

struct Req {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_req(s: &mut BufReader<TcpStream>) -> std::io::Result<Req> {
    let mut line = String::new();
    s.read_line(&mut line)?;
    let mut it = line.split_whitespace();
    let method = it.next().unwrap_or("").to_string();
    let path = it.next().unwrap_or("").to_string();
    let mut len = 0usize;
    loop {
        let mut h = String::new();
        if s.read_line(&mut h)? == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; len];
    s.read_exact(&mut body)?;
    Ok(Req { method, path, body })
}

fn respond(s: &mut TcpStream, code: u16, body: &Value) -> std::io::Result<()> {
    let b = body.to_string();
    let reason = match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Error",
    };
    write!(
        s,
        "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
        b.len()
    )?;
    s.flush()
}

fn error(s: &mut TcpStream, code: u16, msg: &str) -> std::io::Result<()> {
    respond(
        s,
        code,
        &json!({"error": {"message": msg, "type": "invalid_request_error", "code": code}}),
    )
}

fn handle(stream: TcpStream, sh: &Shared) -> std::io::Result<()> {
    let mut r = BufReader::new(stream.try_clone()?);
    let req = read_req(&mut r)?;
    let mut s = stream;
    match (
        req.method.as_str(),
        req.path.split('?').next().unwrap_or(""),
    ) {
        ("GET", "/health") => respond(&mut s, 200, &json!({"status": "ok"})),
        ("GET", "/v1/models") | ("GET", "/models") => respond(
            &mut s,
            200,
            &json!({"object": "list", "data": [{"id": sh.alias, "object": "model", "owned_by": "kairos-code-engine"}]}),
        ),
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return error(&mut s, 400, &format!("bad JSON: {e}")),
            };
            match chat_completion(&mut s, sh, &body) {
                Ok(()) => Ok(()),
                Err(Fail::Bad(m)) => error(&mut s, 400, &m),
                Err(Fail::Io(e)) => Err(e),
            }
        }
        _ => error(&mut s, 404, "not found"),
    }
}

enum Fail {
    Bad(String),
    Io(std::io::Error),
}

impl From<std::io::Error> for Fail {
    fn from(e: std::io::Error) -> Fail {
        Fail::Io(e)
    }
}

/// Bytes of tokens to text, holding back an incomplete UTF-8 sequence.
fn take_utf8(buf: &mut Vec<u8>) -> String {
    match std::str::from_utf8(buf) {
        Ok(t) => {
            let t = t.to_string();
            buf.clear();
            t
        }
        Err(e) if e.error_len().is_none() => {
            let n = e.valid_up_to();
            let t = String::from_utf8(buf[..n].to_vec()).unwrap();
            buf.drain(..n);
            t
        }
        Err(_) => {
            let t = String::from_utf8_lossy(buf).into_owned();
            buf.clear();
            t
        }
    }
}

fn chat_completion(s: &mut TcpStream, sh: &Shared, b: &Value) -> Result<(), Fail> {
    let messages = b
        .get("messages")
        .and_then(Value::as_array)
        .ok_or(Fail::Bad("no messages".into()))?;
    let none = vec![];
    let tools = match b.get("tool_choice").and_then(Value::as_str) {
        Some("none") => &none,
        _ => b.get("tools").and_then(Value::as_array).unwrap_or(&none),
    };
    let kw = b.get("chat_template_kwargs");
    let enable_thinking = kw
        .and_then(|k| k.get("enable_thinking"))
        .and_then(Value::as_bool);
    let effort_req = kw
        .and_then(|k| k.get("reasoning_effort"))
        .or_else(|| b.get("reasoning_effort"))
        .and_then(Value::as_str);
    let effort = chat::effort(enable_thinking, effort_req).map_err(Fail::Bad)?;
    let (prefix, gen) = chat::render(messages, tools, &effort).map_err(Fail::Bad)?;
    let prefix = sh.tk.encode(&prefix);
    let gen = sh.tk.encode(&gen);
    let prompt_tokens = prefix.len() + gen.len();
    let f = |k: &str| b.get(k).and_then(Value::as_f64);
    let max_tokens = f("max_completion_tokens")
        .or_else(|| f("max_tokens"))
        .map(|v| v as usize)
        .unwrap_or(usize::MAX);
    let sampler = Sampler::new(
        f("temperature").unwrap_or(0.8) as f32,
        f("top_k").unwrap_or(40.0) as usize,
        f("top_p").unwrap_or(0.95) as f32,
        f("min_p").unwrap_or(0.05) as f32,
        f("seed").map(|v| v as u64).unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos() as u64
        }),
    );
    let thinking = effort != "off";
    let budget = f("thinking_budget_tokens").map(|v| v as usize);
    let stream = b.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let usage_in_stream = b
        .pointer("/stream_options/include_usage")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let (tx, rx) = channel();
    let cancel = Arc::new(AtomicBool::new(false));
    sh.jobs
        .lock()
        .unwrap()
        .send(Job {
            prefix,
            gen,
            max_tokens,
            sampler,
            stop: sh.eos.clone(),
            thinking,
            think_end: sh.think_end,
            think_budget: budget,
            cancel: cancel.clone(),
            tx,
        })
        .map_err(|_| Fail::Bad("the engine has stopped".into()))?;

    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let id = format!("chatcmpl-{created:x}{:x}", std::process::id());
    let chunk = |delta: Value, finish: Option<&str>| {
        json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": sh.alias,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
    };
    if stream {
        write!(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
    }
    let send = |s: &mut TcpStream, v: &Value| -> std::io::Result<()> {
        write!(s, "data: {v}\n\n")?;
        s.flush()
    };
    if stream {
        send(
            s,
            &chunk(json!({"role": "assistant", "content": null}), None),
        )?;
    }
    let mut parser = OutParser::new(thinking, tools);
    let mut bytes = vec![];
    let (mut content, mut reasoning, mut calls) = (String::new(), String::new(), vec![]);
    let mut done = None;
    let mut deliver =
        |s: &mut TcpStream, ds: Vec<Delta>, calls: &mut Vec<Value>| -> std::io::Result<()> {
            for d in ds {
                let delta = match d {
                    Delta::Reasoning(r) => {
                        reasoning.push_str(&r);
                        json!({"reasoning_content": r})
                    }
                    Delta::Content(c) => {
                        content.push_str(&c);
                        json!({"content": c})
                    }
                    Delta::Call { name, arguments } => {
                        let i = calls.len();
                        let call = json!({"id": format!("call_{created:x}_{i}"), "type": "function",
                                      "function": {"name": name, "arguments": arguments}});
                        calls.push(call.clone());
                        let mut c = call;
                        c["index"] = json!(i);
                        json!({"tool_calls": [c]})
                    }
                };
                if stream {
                    send(s, &chunk(delta, None))?;
                }
            }
            Ok(())
        };
    for ev in rx {
        match ev {
            Ev::Token(t) => {
                bytes.extend(sh.tk.token_bytes(t));
                let text = take_utf8(&mut bytes);
                if !text.is_empty() {
                    if let Err(e) = deliver(s, parser.push(&text), &mut calls) {
                        cancel.store(true, Ordering::Relaxed);
                        return Err(e.into());
                    }
                }
            }
            Ev::Done(d) => {
                done = Some(d);
                break;
            }
            Ev::Error(e) => return Err(Fail::Bad(e)),
        }
    }
    let Some(d) = done else {
        return Err(Fail::Bad("the request was cancelled".into()));
    };
    let tail = String::from_utf8_lossy(&bytes).into_owned();
    let mut ds = parser.push(&tail);
    ds.extend(parser.finish());
    deliver(s, ds, &mut calls)?;
    let finish = if !calls.is_empty() && d.finish == "stop" {
        "tool_calls"
    } else {
        d.finish
    };
    let usage = json!({"prompt_tokens": prompt_tokens, "completion_tokens": d.predicted_n,
                       "total_tokens": prompt_tokens + d.predicted_n,
                       "prompt_tokens_details": {"cached_tokens": d.cache_n}});
    let per = |n: usize, ms: f64| if ms > 0.0 { n as f64 * 1e3 / ms } else { 0.0 };
    let timings = json!({"cache_n": d.cache_n, "prompt_n": d.prompt_n, "prompt_ms": d.prompt_ms,
                         "prompt_per_token_ms": d.prompt_ms / d.prompt_n.max(1) as f64,
                         "prompt_per_second": per(d.prompt_n, d.prompt_ms),
                         "predicted_n": d.predicted_n, "predicted_ms": d.predicted_ms,
                         "predicted_per_token_ms": d.predicted_ms / d.predicted_n.max(1) as f64,
                         "predicted_per_second": per(d.predicted_n, d.predicted_ms)});
    eprintln!(
        "request: prompt {} ({} cached) {:.0} tok/s, {} generated {:.1} tok/s, {finish}",
        d.prompt_n,
        d.cache_n,
        per(d.prompt_n, d.prompt_ms),
        d.predicted_n,
        per(d.predicted_n, d.predicted_ms)
    );
    if stream {
        let mut last = chunk(json!({}), Some(finish));
        last["timings"] = timings.clone();
        send(s, &last)?;
        if usage_in_stream {
            send(
                s,
                &json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": sh.alias,
                            "choices": [], "usage": usage, "timings": timings}),
            )?;
        }
        write!(s, "data: [DONE]\n\n")?;
        s.flush()?;
    } else {
        let mut msg = json!({"role": "assistant", "content": content});
        if !reasoning.is_empty() {
            msg["reasoning_content"] = json!(reasoning);
        }
        if !calls.is_empty() {
            msg["tool_calls"] = json!(calls);
        }
        respond(
            s,
            200,
            &json!({"id": id, "object": "chat.completion", "created": created, "model": sh.alias,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": usage, "timings": timings}),
        )?;
    }
    Ok(())
}
