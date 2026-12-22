//! A chat server on the GPU decoder: OpenAI's `/v1/chat/completions` and Anthropic's `/v1/messages`
//! (both streaming or not, with tools, stop strings and JSON-schema output),
//! `/v1/messages/count_tokens`, `/slots/0?action=save|restore|erase`, `/v1/models` and `/health`. It speaks llama-server's dialect where kc relies on it:
//! `reasoning_content`, `chat_template_kwargs.enable_thinking`, `thinking_budget_tokens`, `timings`.
//!
//! One engine thread owns the GPU (a CUDA context is bound to the thread that made it) and runs one
//! request at a time; connection threads render and tokenize, then stream what it sends back. The
//! state after each prompt (up to its generation prompt) is kept, so the next request of the same
//! conversation only runs what was added.

use crate::anthropic;
use crate::chat::{self, Delta, OutParser, Stops};
use crate::gpu::{GpuModel, Kv};
use crate::json_guard::{Guard, Status};
use crate::model::Model;
use crate::sample::Sampler;
use crate::spec::Spec;
use crate::tokenizer::Tokenizer;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub struct Opts {
    pub host: String,
    pub port: u16,
    pub alias: String,
    pub ctx: usize,
    pub kv: Kv,
    pub expert_mib: usize,
    pub ram_experts: bool,
    /// where `/slots` saves and restores state files
    pub slot_dir: Option<std::path::PathBuf>,
}

/// Work for the engine thread.
enum Task {
    Chat(Box<Job>),
    Slot {
        action: SlotAction,
        path: std::path::PathBuf,
        reply: Sender<Result<Value, String>>,
    },
}

#[derive(Clone, Copy)]
enum SlotAction {
    Save,
    Restore,
    Erase,
}

fn run_slot(g: &mut GpuModel, action: SlotAction, path: &std::path::Path) -> Result<Value, String> {
    let t = Instant::now();
    let file = path
        .file_name()
        .map(|f| f.to_string_lossy().into_owned())
        .unwrap_or_default();
    let ms = || t.elapsed().as_secs_f64() * 1e3;
    Ok(match action {
        SlotAction::Save => {
            let n = g.saved_tokens.len();
            let bytes = g.save_slot(path)?;
            json!({"id_slot": 0, "filename": file, "n_saved": n, "n_written": bytes,
                   "timings": {"save_ms": ms()}})
        }
        SlotAction::Restore => {
            let n = g.restore_slot(path)?;
            let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            json!({"id_slot": 0, "filename": file, "n_restored": n, "n_read": bytes,
                   "timings": {"restore_ms": ms()}})
        }
        SlotAction::Erase => {
            let n = g.saved_tokens.len();
            g.erase_slot();
            json!({"id_slot": 0, "n_erased": n})
        }
    })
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
    /// content kept to JSON (matching a schema)
    json: Option<Constrained>,
    cancel: Arc<AtomicBool>,
    tx: Sender<Ev>,
}

/// The content so far under a JSON guard, and the vocabulary to check tokens against.
struct Constrained {
    guard: Guard,
    vocab: Arc<Vocab>,
    text: Vec<u8>,
}

/// Every token's bytes, with control tokens left empty (never allowed in constrained content).
struct Vocab(Vec<Vec<u8>>);

impl Constrained {
    fn allowed(&self, t: u32, stop: &[u32], now: Status) -> bool {
        if stop.contains(&t) {
            return now.complete;
        }
        match self.vocab.0.get(t as usize) {
            Some(b) if !b.is_empty() => {
                let mut x = self.text.clone();
                x.extend_from_slice(b);
                self.guard.check(&x).valid()
            }
            _ => false,
        }
    }

    /// The token to emit in place of `first` (the unconstrained pick): `first` when the guard allows
    /// it, else a pick from the best allowed tokens; None at a dead end. Only the 4096 likeliest
    /// tokens are checked unless none of them is allowed: the sampler's top-k keeps fewer anyway.
    fn pick(
        &mut self,
        sampler: &mut Sampler,
        logits: &[f32],
        first: u32,
        stop: &[u32],
    ) -> Option<u32> {
        let now = self.guard.check(&self.text);
        if now.complete && !now.more {
            return stop.first().copied();
        }
        if self.allowed(first, stop, now) {
            return Some(first);
        }
        // the bytes that can come next, to skip most of the vocabulary without a full check
        let mut next = [false; 256];
        for (b, ok) in next.iter_mut().enumerate() {
            let mut x = self.text.clone();
            x.push(b as u8);
            *ok = self.guard.check(&x).valid();
        }
        let ok = |t: u32| {
            if stop.contains(&t) {
                now.complete
            } else {
                matches!(self.vocab.0.get(t as usize), Some(b) if !b.is_empty() && next[b[0] as usize])
                    && self.allowed(t, stop, now)
            }
        };
        let k = if sampler.top_k == 0 {
            1000
        } else {
            sampler.top_k
        };
        let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
        let m = 4096.min(idx.len());
        idx.select_nth_unstable_by(m - 1, |a, b| {
            logits[*b as usize].total_cmp(&logits[*a as usize])
        });
        let (head, tail) = idx.split_at_mut(m);
        head.sort_unstable_by(|a, b| logits[*b as usize].total_cmp(&logits[*a as usize]));
        let mut keep: Vec<u32> = head.iter().copied().filter(|&t| ok(t)).take(k).collect();
        if keep.is_empty() {
            keep = tail.iter().copied().filter(|&t| ok(t)).collect();
        }
        if keep.is_empty() {
            return None;
        }
        let mut masked = vec![f32::NEG_INFINITY; logits.len()];
        for t in keep {
            masked[t as usize] = logits[t as usize];
        }
        Some(sampler.sample(&masked))
    }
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
    /// per generated token: time in the model, and `GpuModel::moe_counts`
    step_ms: f64,
    moe: [f64; 4],
    /// tokens drafted, and those the sampler agreed with
    drafted: usize,
    accepted: usize,
    batches: usize,
    batch_s: f64,
}

/// Tokens that have to match for a draft (`QWEN4_DRAFT_MATCH`).
const DRAFT_MATCH: usize = 8;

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
    g.prefill(&job.prefix[cached..], &[]);
    if job.cancel.load(Ordering::Relaxed) {
        return;
    }
    if job.prefix.len() > cached || cached == 0 {
        g.save_state();
    }
    let mut logits = g
        .prefill(&job.gen, &[job.gen.len().saturating_sub(1)])
        .pop()
        .unwrap_or_default();
    let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
    let (moe0, mut step_s) = (g.moe_counts(), 0f64);
    let t1 = Instant::now();
    let mut sampler = job.sampler;
    let mut json = job.json;
    let n_match = std::env::var("QWEN4_DRAFT_MATCH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DRAFT_MATCH);
    let mut spec = Spec::new(g, &g.tokens, n_match);
    let (mut n, mut in_think, mut think_n) = (0usize, job.thinking, 0usize);
    let finish = loop {
        if n >= job.max_tokens || total + n + 1 >= g.max_ctx {
            break "length";
        }
        let mut tok = sampler.sample(&logits);
        if !in_think {
            if let Some(c) = json.as_mut() {
                match c.pick(&mut sampler, &logits, tok, &job.stop) {
                    Some(t) => tok = t,
                    None => break "stop",
                }
            }
        }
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
        if let Some(c) = json.as_mut().filter(|_| !in_think && tok != job.think_end) {
            c.text.extend_from_slice(&c.vocab.0[tok as usize]);
        }
        let t = Instant::now();
        // (the model may already have run drafted tokens past this one, so `g.tokens` can be longer)
        let room = (job.max_tokens - n).min(g.max_ctx - total - n);
        logits = spec.next(g, tok, room);
        step_s += t.elapsed().as_secs_f64();
    };
    let predicted_ms = t1.elapsed().as_secs_f64() * 1e3;
    let (moe1, per) = (g.moe_counts(), 1.0 / n.max(1) as f64);
    let moe = std::array::from_fn(|i| (moe1[i] - moe0[i]) * per);
    let _ = job.tx.send(Ev::Done(Done {
        finish,
        prompt_n: total - cached,
        cache_n: cached,
        prompt_ms,
        predicted_n: n,
        predicted_ms,
        step_ms: step_s * 1e3 * per,
        moe,
        drafted: spec.drafted,
        accepted: spec.accepted,
        batches: spec.batches,
        batch_s: spec.batch_s,
    }));
}

struct Shared {
    tk: Arc<Tokenizer>,
    jobs: std::sync::Mutex<Sender<Task>>,
    slot_dir: Option<std::path::PathBuf>,
    alias: String,
    eos: Vec<u32>,
    think_end: u32,
    vocab: Arc<Vocab>,
}

pub fn serve(m: &'static Model, tk: Tokenizer, o: Opts) {
    let (job_tx, job_rx) = channel::<Task>();
    let (ready_tx, ready_rx) = channel();
    let (ctx, kv, mib, ram) = (o.ctx, o.kv, o.expert_mib, o.ram_experts);
    std::thread::spawn(move || {
        let t = Instant::now();
        let mut g = match GpuModel::new(m, ctx, kv, mib, ram) {
            Ok(g) => g,
            Err(e) => {
                let _ = ready_tx.send(Err(e));
                return;
            }
        };
        eprintln!(
            "gpu ready in {:.1} s: ctx {ctx}, {} expert slots ({} lent by the KV cache)",
            t.elapsed().as_secs_f32(),
            g.n_slots(),
            g.lent_slots().1
        );
        ready_tx.send(Ok(())).unwrap();
        for task in job_rx {
            match task {
                Task::Chat(job) => run_job(&mut g, *job),
                Task::Slot {
                    action,
                    path,
                    reply,
                } => {
                    let _ = reply.send(run_slot(&mut g, action, &path));
                }
            }
        }
    });
    match ready_rx.recv() {
        Ok(Ok(())) => {}
        Ok(Err(e)) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        Err(_) => {
            eprintln!("error: the engine thread failed to start");
            std::process::exit(1);
        }
    }
    let id = |s: &str| tk.id(s).unwrap_or_else(|| panic!("no {s} token"));
    let eos: Vec<u32> = ["<|im_end|>", "<|endoftext|>"]
        .iter()
        .filter_map(|s| tk.id(s))
        .collect();
    let think_end = id("</think>");
    let vocab = Arc::new(Vocab(
        (0..tk.n_tokens() as u32)
            .map(|t| {
                if tk.is_special(t) {
                    vec![]
                } else {
                    tk.token_bytes(t)
                }
            })
            .collect(),
    ));
    let sh = Arc::new(Shared {
        tk: Arc::new(tk),
        jobs: std::sync::Mutex::new(job_tx),
        slot_dir: o.slot_dir,
        alias: o.alias,
        eos,
        think_end,
        vocab,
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

fn anthropic_error(s: &mut TcpStream, code: u16, msg: &str) -> std::io::Result<()> {
    respond(
        s,
        code,
        &json!({"type": "error", "error": {"type": "invalid_request_error", "message": msg}}),
    )
}

fn handle(stream: TcpStream, sh: &Shared) -> std::io::Result<()> {
    let mut r = BufReader::new(stream.try_clone()?);
    let req = read_req(&mut r)?;
    let mut s = stream;
    let path = req.path.split('?').next().unwrap_or("");
    let route = match (req.method.as_str(), path) {
        ("GET", "/health") => return respond(&mut s, 200, &json!({"status": "ok"})),
        ("GET", "/v1/models") | ("GET", "/models") => {
            return respond(
                &mut s,
                200,
                &json!({"object": "list", "data": [{"id": sh.alias, "object": "model", "owned_by": "kairos-code-engine"}]}),
            )
        }
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => Route::Chat,
        ("POST", "/v1/messages") => Route::Messages,
        ("POST", "/v1/messages/count_tokens") => Route::CountTokens,
        ("POST", p) if p.starts_with("/slots/") => Route::Slot,
        _ => return error(&mut s, 404, "not found"),
    };
    let fail = |s: &mut TcpStream, m: &str| match route {
        Route::Chat | Route::Slot => error(s, 400, m),
        _ => anthropic_error(s, 400, m),
    };
    let body: Value = match serde_json::from_slice(&req.body) {
        Ok(v) => v,
        Err(_) if req.body.is_empty() => json!({}),
        Err(e) => return fail(&mut s, &format!("bad JSON: {e}")),
    };
    let res = match route {
        Route::Chat => chat_completion(&mut s, sh, &body),
        Route::Messages => messages(&mut s, sh, &body),
        Route::CountTokens => count_tokens(&mut s, sh, &body),
        Route::Slot => slot(&mut s, sh, &req.path, &body),
    };
    match res {
        Ok(()) => Ok(()),
        Err(Fail::Bad(m)) => fail(&mut s, &m),
        Err(Fail::Io(e)) => Err(e),
    }
}

#[derive(Clone, Copy)]
enum Route {
    Chat,
    Messages,
    CountTokens,
    Slot,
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

/// An OpenAI-shaped request rendered and tokenized.
struct Prompt {
    prefix: Vec<u32>,
    gen: Vec<u32>,
    thinking: bool,
    tools: Vec<Value>,
}

/// `schema`: the output is constrained to it, so the model is told it in a last system message.
fn prompt(sh: &Shared, b: &Value, schema: Option<&Value>) -> Result<Prompt, Fail> {
    let mut messages = b
        .get("messages")
        .and_then(Value::as_array)
        .ok_or(Fail::Bad("no messages".into()))?
        .clone();
    if let Some(s) = schema {
        let note = format!("Respond with a JSON value that matches this JSON schema:\n{s}");
        messages.push(json!({"role": "system", "content": note}));
    }
    let tools = match b.get("tool_choice").and_then(Value::as_str) {
        Some("none") => vec![],
        _ => b
            .get("tools")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default(),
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
    let (prefix, gen) = chat::render(&messages, &tools, &effort).map_err(Fail::Bad)?;
    Ok(Prompt {
        prefix: sh.tk.encode(&prefix),
        gen: sh.tk.encode(&gen),
        thinking: effort != "off",
        tools,
    })
}

/// The JSON schema a request's output must match (`{}` for any JSON), from `response_format` or
/// llama-server's `json_schema`.
fn json_schema(b: &Value) -> Result<Option<Value>, Fail> {
    Ok(match b.get("response_format") {
        None | Some(Value::Null) => b.get("json_schema").cloned(),
        Some(rf) => match rf.get("type").and_then(Value::as_str) {
            Some("text") => None,
            Some("json_object") => Some(
                rf.get("schema")
                    .cloned()
                    .unwrap_or(json!({"type": "object"})),
            ),
            Some("json_schema") => Some(
                rf.pointer("/json_schema/schema")
                    .or_else(|| rf.get("schema"))
                    .cloned()
                    .ok_or(Fail::Bad(
                        "response_format: json_schema has no schema".into(),
                    ))?,
            ),
            _ => return Err(Fail::Bad("response_format: unexpected type".into())),
        },
    })
}

/// A request handed to the engine thread.
struct Run {
    rx: Receiver<Ev>,
    cancel: Arc<AtomicBool>,
    parser: OutParser,
    stops: Stops,
    prompt_tokens: usize,
}

fn submit(sh: &Shared, b: &Value) -> Result<Run, Fail> {
    let schema = json_schema(b)?;
    let p = prompt(sh, b, schema.as_ref())?;
    let json = schema.map(|schema| Constrained {
        guard: Guard::new(Some(&schema)),
        vocab: sh.vocab.clone(),
        text: vec![],
    });
    let prompt_tokens = p.prefix.len() + p.gen.len();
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
    let stops = match b.get("stop") {
        None | Some(Value::Null) => vec![],
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .map(|v| v.as_str().map(String::from))
            .collect::<Option<Vec<_>>>()
            .ok_or(Fail::Bad(
                "stop must be a string or a list of strings".into(),
            ))?,
        Some(_) => {
            return Err(Fail::Bad(
                "stop must be a string or a list of strings".into(),
            ))
        }
    };
    let (tx, rx) = channel();
    let cancel = Arc::new(AtomicBool::new(false));
    sh.jobs
        .lock()
        .unwrap()
        .send(Task::Chat(Box::new(Job {
            prefix: p.prefix,
            gen: p.gen,
            max_tokens,
            sampler,
            stop: sh.eos.clone(),
            thinking: p.thinking,
            think_end: sh.think_end,
            think_budget: f("thinking_budget_tokens").map(|v| v as usize),
            json,
            cancel: cancel.clone(),
            tx,
        })))
        .map_err(|_| Fail::Bad("the engine has stopped".into()))?;
    Ok(Run {
        rx,
        cancel,
        parser: OutParser::new(p.thinking, &p.tools),
        stops: Stops::new(stops),
        prompt_tokens,
    })
}

type Out<'a> = dyn FnMut(Delta) -> std::io::Result<()> + 'a;

/// Passes deltas on, cutting the content at a stop string (and then stopping the engine).
fn pass(ds: Vec<Delta>, run: &mut Run, out: &mut Out) -> std::io::Result<()> {
    for d in ds {
        if run.stops.hit.is_some() {
            break;
        }
        match d {
            Delta::Content(c) => {
                let t = run.stops.push(&c);
                if !t.is_empty() {
                    out(Delta::Content(t))?;
                }
                if run.stops.hit.is_some() {
                    run.cancel.store(true, Ordering::Relaxed);
                }
            }
            d => {
                let t = run.stops.finish();
                if !t.is_empty() {
                    out(Delta::Content(t))?;
                }
                out(d)?;
            }
        }
    }
    Ok(())
}

/// Turns the engine's tokens into deltas for `out` until the request is done.
fn drain(sh: &Shared, run: &mut Run, out: &mut Out) -> Result<Done, Fail> {
    let mut bytes = vec![];
    let mut done = None;
    while let Ok(ev) = run.rx.recv() {
        match ev {
            Ev::Token(t) => {
                if run.stops.hit.is_some() {
                    continue;
                }
                bytes.extend(sh.tk.token_bytes(t));
                let text = take_utf8(&mut bytes);
                if !text.is_empty() {
                    let ds = run.parser.push(&text);
                    if let Err(e) = pass(ds, run, out) {
                        run.cancel.store(true, Ordering::Relaxed);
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
    let d = done.ok_or(Fail::Bad("the request was cancelled".into()))?;
    if run.stops.hit.is_none() {
        let tail = String::from_utf8_lossy(&bytes).into_owned();
        let mut ds = run.parser.push(&tail);
        ds.extend(run.parser.finish());
        pass(ds, run, out)?;
        let t = run.stops.finish();
        if !t.is_empty() {
            out(Delta::Content(t))?;
        }
    }
    let per = |n: usize, ms: f64| if ms > 0.0 { n as f64 * 1e3 / ms } else { 0.0 };
    eprintln!(
        "request: prompt {} ({} cached) {:.0} tok/s, {} generated {:.1} tok/s, {}",
        d.prompt_n,
        d.cache_n,
        per(d.prompt_n, d.prompt_ms),
        d.predicted_n,
        per(d.predicted_n, d.predicted_ms),
        d.finish
    );
    let [miss, moved, busy, wait] = d.moe;
    eprintln!(
        "  per token: {:.1} ms in the model, {miss:.0} expert misses, {moved:.1} moved in, \
         CPU busy {:.1} ms, GPU waiting for it {:.1} ms",
        d.step_ms,
        busy * 1e3,
        wait * 1e3
    );
    if d.drafted > 0 {
        eprintln!(
            "  drafted {} in {} batches of {:.1} ms, accepted {}",
            d.drafted,
            d.batches,
            1e3 * d.batch_s / d.batches as f64,
            d.accepted
        );
    }
    Ok(d)
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

fn chat_completion(s: &mut TcpStream, sh: &Shared, b: &Value) -> Result<(), Fail> {
    let mut run = submit(sh, b)?;
    let stream = b.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let usage_in_stream = b
        .pointer("/stream_options/include_usage")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let created = now_secs();
    let id = format!("chatcmpl-{created:x}{:x}", std::process::id());
    let chunk = |delta: Value, finish: Option<&str>| {
        json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": sh.alias,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
    };
    let send = |s: &mut TcpStream, v: &Value| -> std::io::Result<()> {
        write!(s, "data: {v}\n\n")?;
        s.flush()
    };
    if stream {
        write!(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
        send(
            s,
            &chunk(json!({"role": "assistant", "content": null}), None),
        )?;
    }
    let (mut content, mut reasoning, mut calls) = (String::new(), String::new(), vec![]);
    let d = drain(sh, &mut run, &mut |d| {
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
        Ok(())
    })?;
    let finish = if !calls.is_empty() && d.finish == "stop" && run.stops.hit.is_none() {
        "tool_calls"
    } else {
        d.finish
    };
    let prompt_tokens = run.prompt_tokens;
    let usage = json!({"prompt_tokens": prompt_tokens, "completion_tokens": d.predicted_n,
                       "total_tokens": prompt_tokens + d.predicted_n,
                       "prompt_tokens_details": {"cached_tokens": d.cache_n}});
    let per = |n: usize, ms: f64| if ms > 0.0 { n as f64 * 1e3 / ms } else { 0.0 };
    let mut timings = json!({"cache_n": d.cache_n, "prompt_n": d.prompt_n, "prompt_ms": d.prompt_ms,
                         "prompt_per_token_ms": d.prompt_ms / d.prompt_n.max(1) as f64,
                         "prompt_per_second": per(d.prompt_n, d.prompt_ms),
                         "predicted_n": d.predicted_n, "predicted_ms": d.predicted_ms,
                         "predicted_per_token_ms": d.predicted_ms / d.predicted_n.max(1) as f64,
                         "predicted_per_second": per(d.predicted_n, d.predicted_ms)});
    if d.drafted > 0 {
        timings["draft_n"] = json!(d.drafted);
        timings["draft_n_accepted"] = json!(d.accepted);
    }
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

/// Anthropic's `/v1/messages`, streaming or not.
fn messages(s: &mut TcpStream, sh: &Shared, b: &Value) -> Result<(), Fail> {
    let ob = anthropic::to_openai(b).map_err(Fail::Bad)?;
    let mut run = submit(sh, &ob)?;
    let stream = b.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let t = now_secs();
    let id = format!("msg_{t:x}{:x}", std::process::id());
    let send = |s: &mut TcpStream, name: &str, v: &Value| -> std::io::Result<()> {
        write!(s, "event: {name}\ndata: {v}\n\n")?;
        s.flush()
    };
    if stream {
        write!(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
        send(
            s,
            "message_start",
            &json!({"type": "message_start", "message": {
                "id": id, "type": "message", "role": "assistant", "model": sh.alias, "content": [],
                "stop_reason": null, "stop_sequence": null,
                "usage": {"input_tokens": run.prompt_tokens, "output_tokens": 0}}}),
        )?;
    }
    let mut blocks = anthropic::Blocks::new(format!("toolu_{t:x}"));
    let d = drain(sh, &mut run, &mut |d| {
        for (name, v) in blocks.push(d) {
            if stream {
                send(s, name, &v)?;
            }
        }
        Ok(())
    })?;
    let ev = blocks.finish();
    let stop_sequence = run.stops.hit.clone();
    let stop_reason = if stop_sequence.is_some() {
        "stop_sequence"
    } else if d.finish == "length" {
        "max_tokens"
    } else if blocks.has_tool_use() {
        "tool_use"
    } else {
        "end_turn"
    };
    let usage = json!({"input_tokens": run.prompt_tokens - d.cache_n,
                       "cache_read_input_tokens": d.cache_n, "cache_creation_input_tokens": 0,
                       "output_tokens": d.predicted_n});
    if stream {
        for (name, v) in ev {
            send(s, name, &v)?;
        }
        send(
            s,
            "message_delta",
            &json!({"type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": stop_sequence},
                    "usage": usage}),
        )?;
        send(s, "message_stop", &json!({"type": "message_stop"}))?;
    } else {
        respond(
            s,
            200,
            &json!({"id": id, "type": "message", "role": "assistant", "model": sh.alias,
                    "content": blocks.blocks, "stop_reason": stop_reason,
                    "stop_sequence": stop_sequence, "usage": usage}),
        )?;
    }
    Ok(())
}

/// Anthropic's `/v1/messages/count_tokens`: the prompt's length in tokens.
fn count_tokens(s: &mut TcpStream, sh: &Shared, b: &Value) -> Result<(), Fail> {
    let ob = anthropic::to_openai(b).map_err(Fail::Bad)?;
    let p = prompt(sh, &ob, json_schema(&ob)?.as_ref())?;
    respond(
        s,
        200,
        &json!({"input_tokens": p.prefix.len() + p.gen.len()}),
    )?;
    Ok(())
}

/// llama-server's slot API for the one slot: `POST /slots/0?action=save|restore` with
/// `{"filename": name}` (a plain name in `--slot-save-path`), and `action=erase`.
fn slot(s: &mut TcpStream, sh: &Shared, path: &str, b: &Value) -> Result<(), Fail> {
    let (p, query) = path.split_once('?').unwrap_or((path, ""));
    if p != "/slots/0" {
        return Err(Fail::Bad("there is one slot, 0".into()));
    }
    let action = match query.split('&').find_map(|kv| kv.strip_prefix("action=")) {
        Some("save") => SlotAction::Save,
        Some("restore") => SlotAction::Restore,
        Some("erase") => SlotAction::Erase,
        _ => return Err(Fail::Bad("action must be save, restore or erase".into())),
    };
    let file = match action {
        SlotAction::Erase => std::path::PathBuf::new(),
        _ => {
            let dir = sh.slot_dir.as_ref().ok_or(Fail::Bad(
                "slot saving is off: start with --slot-save-path".into(),
            ))?;
            let name = b
                .get("filename")
                .and_then(Value::as_str)
                .ok_or(Fail::Bad("no filename".into()))?;
            let plain =
                !name.is_empty() && !name.contains(['/', '\\', ':']) && name != "." && name != "..";
            if !plain {
                return Err(Fail::Bad("filename must be a plain file name".into()));
            }
            dir.join(name)
        }
    };
    let (tx, rx) = channel();
    sh.jobs
        .lock()
        .unwrap()
        .send(Task::Slot {
            action,
            path: file,
            reply: tx,
        })
        .map_err(|_| Fail::Bad("the engine has stopped".into()))?;
    let v = rx
        .recv()
        .map_err(|_| Fail::Bad("the engine has stopped".into()))?
        .map_err(Fail::Bad)?;
    respond(s, 200, &v)?;
    Ok(())
}
