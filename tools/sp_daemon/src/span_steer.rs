//! SPAN STEERING (Gemma4-Research A02 -> K01, 2026-11-30) — the daemon half.
//!
//! A request may ask the global-attention heads to attend harder to marked spans of its own
//! prompt: keys inside a span get `+beta` on their post-scale attention logit from every query
//! after the span (the engine side is `g4_sb_add` in cuda_forward.cu). A02 measured it on her
//! persona: beta 2 over all 10 global heads follows the persona file's conventions harder and
//! stays coherent; beta 4 collapses into copying. So beta is CAPPED here, before the engine.
//!
//! THE WIRE (`/v1/chat`, both fields optional, both default empty = off):
//!
//! ```json
//! "attn_spans": [{"marker": "persona", "beta": 2.0}, {"start": 12, "end": 900, "beta": 1.0}],
//! "attn_span_heads": [0, 1, 2]
//! ```
//!
//! A span is named either by a MARKER the caller wrapped around text inside a message
//! (`\u{E000}span:NAME\u{E001}` ... `\u{E000}/span:NAME\u{E001}`; private-use code points, so
//! they never occur in real text) or by explicit token offsets `[start, end)` into the prompt
//! (for `prompt_tokens` callers). `attn_span_heads` lists the query heads that take the bias;
//! empty = all of them (the global layers' heads; the SWA layers never take it).
//!
//! The markers are STRIPPED before tokenization; each marked message is encoded piece by piece,
//! which can tokenize a seam differently from encoding the message whole. That is the price of
//! exact offsets, it is paid only by a request that sends `attn_spans`, and it is constant from
//! turn to turn (same markers, same pieces), so the persist-KV prefix keeps matching.

use serde::Deserialize;

/// Opens a marker name, and closes it: `\u{E000}span:NAME\u{E001}`.
pub const MARK_OPEN: char = '\u{E000}';
pub const MARK_CLOSE: char = '\u{E001}';
/// The engine's span table holds eight.
pub const MAX_SPANS: usize = 8;
/// A02: beta 4 over the 10 global heads broke (channel tokens leaked, loops, the persona pasted
/// into replies). No configuration may go past it.
pub const BETA_HARD_MAX: f32 = 4.0;
/// The default cap: above the useful setting (2), below the measured breakdown (4).
pub const BETA_DEFAULT_MAX: f32 = 3.0;

#[derive(Deserialize, Clone, Debug, Default)]
pub struct AttnSpan {
    #[serde(default)]
    pub marker: Option<String>,
    #[serde(default)]
    pub start: Option<i64>,
    #[serde(default)]
    pub end: Option<i64>,
    #[serde(default)]
    pub beta: f32,
}

/// One piece of a marked message.
#[derive(Debug, PartialEq, Eq, Clone)]
pub enum Seg {
    Text(String),
    Open(String),
    Close(String),
}

#[allow(dead_code)] // the harness builds these in Python; kept as the spec and for the tests
pub fn open_marker(name: &str) -> String { format!("{MARK_OPEN}span:{name}{MARK_CLOSE}") }
#[allow(dead_code)]
pub fn close_marker(name: &str) -> String { format!("{MARK_OPEN}/span:{name}{MARK_CLOSE}") }

/// Does this text carry any marker at all? (A message without one encodes whole, as before.)
pub fn has_marks(s: &str) -> bool { s.contains(MARK_OPEN) }

/// Split `content` into text and marker pieces. Anything between MARK_OPEN and MARK_CLOSE that
/// is not `span:NAME` or `/span:NAME` is kept as text (it is not ours to delete).
pub fn segment(content: &str) -> Vec<Seg> {
    let mut out = Vec::new();
    let mut text = String::new();
    let mut rest = content;
    while let Some(i) = rest.find(MARK_OPEN) {
        let after = &rest[i + MARK_OPEN.len_utf8()..];
        let Some(j) = after.find(MARK_CLOSE) else { break };
        let inner = &after[..j];
        let seg = if let Some(n) = inner.strip_prefix("/span:") {
            Some(Seg::Close(n.to_string()))
        } else {
            inner.strip_prefix("span:").map(|n| Seg::Open(n.to_string()))
        };
        match seg {
            Some(s) => {
                text.push_str(&rest[..i]);
                if !text.is_empty() { out.push(Seg::Text(std::mem::take(&mut text))); }
                out.push(s);
            }
            None => text.push_str(&rest[..i + MARK_OPEN.len_utf8() + j + MARK_CLOSE.len_utf8()]),
        }
        rest = &after[j + MARK_CLOSE.len_utf8()..];
    }
    text.push_str(rest);
    if !text.is_empty() { out.push(Seg::Text(text)); }
    out
}

/// The message with every span marker removed — what every consumer other than the tokenizer
/// sees (the recall rebuild, the conversation dump, the nightshift capture).
pub fn strip(content: &str) -> String {
    if !has_marks(content) { return content.to_string(); }
    segment(content).into_iter().filter_map(|s| match s { Seg::Text(t) => Some(t), _ => None })
        .collect()
}

/// The cap in force: SP_ATTN_SPAN_BETA_MAX, default 3, never above the measured breakdown.
pub fn beta_cap() -> f32 {
    let v = std::env::var("SP_ATTN_SPAN_BETA_MAX").ok()
        .and_then(|s| s.trim().parse::<f32>().ok()).unwrap_or(BETA_DEFAULT_MAX);
    if v.is_finite() { v.clamp(0.0, BETA_HARD_MAX) } else { BETA_DEFAULT_MAX }
}

/// Query heads -> the engine's bit mask. Empty = 0 = every head.
pub fn head_mask(heads: &[u32]) -> u64 {
    heads.iter().filter(|&&h| h < 64).fold(0u64, |m, &h| m | (1u64 << h))
}

/// Resolve the request's spans against the marker offsets the tokenizer found, clamp beta to
/// the cap, and drop what cannot be honoured — each drop is a note, never a failed turn.
/// `marks` are (name, start, end) token offsets; `n_tokens` bounds explicit offsets.
pub fn resolve(reqs: &[AttnSpan], marks: &[(String, usize, usize)], n_tokens: usize, cap: f32)
    -> (Vec<(i32, i32, f32)>, Vec<String>) {
    let mut out = Vec::new();
    let mut notes = Vec::new();
    for r in reqs {
        if out.len() >= MAX_SPANS {
            notes.push(format!("more than {MAX_SPANS} spans: the rest dropped"));
            break;
        }
        if !r.beta.is_finite() { notes.push("non-finite beta: span dropped".into()); continue; }
        let beta = r.beta.clamp(-cap, cap);
        if beta != r.beta { notes.push(format!("beta {} capped to {}", r.beta, beta)); }
        let range = match (&r.marker, r.start, r.end) {
            (Some(m), _, _) => match marks.iter().find(|(n, _, _)| n == m) {
                Some((_, a, b)) => Some((*a as i64, *b as i64)),
                None => { notes.push(format!("marker '{m}' not found in the prompt: dropped")); None }
            },
            (None, Some(a), Some(b)) => Some((a, b)),
            _ => { notes.push("span needs a marker or start+end: dropped".into()); None }
        };
        let Some((a, b)) = range else { continue };
        let b = b.min(n_tokens as i64);
        if a < 0 || b <= a { notes.push(format!("empty or invalid span [{a},{b}): dropped")); continue; }
        out.push((a as i32, b as i32, beta));
    }
    (out, notes)
}

/// The persist-KV RESEAM respells the prompt as `committed[..cl] ++ tokens[lcp + j..]`, which
/// moves every position at or past `lcp + j` by `cl - (lcp + j)`. Positions before `lcp` do not
/// move; one inside the respelled seam lands on its edge.
pub fn remap(spans: &[(i32, i32, f32)], lcp: usize, lcp_j: usize, cl: usize) -> Vec<(i32, i32, f32)> {
    let f = |p: i32| -> i32 {
        let p = p as i64;
        let (lcp, lj, cl) = (lcp as i64, lcp_j as i64, cl as i64);
        (if p <= lcp { p } else if p >= lj { p + cl - lj } else { cl }) as i32
    };
    spans.iter().filter_map(|&(a, b, beta)| {
        let (a, b) = (f(a), f(b));
        (b > a).then_some((a, b, beta))
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_and_strip() {
        let s = format!("A{}persona text{}B", open_marker("persona"), close_marker("persona"));
        assert_eq!(segment(&s), vec![Seg::Text("A".into()), Seg::Open("persona".into()),
            Seg::Text("persona text".into()), Seg::Close("persona".into()), Seg::Text("B".into())]);
        assert_eq!(strip(&s), "Apersona textB");
        // no markers: untouched, one piece
        assert_eq!(segment("plain"), vec![Seg::Text("plain".into())]);
        assert_eq!(strip("plain"), "plain");
        // a stray private-use pair that is not ours stays as text
        let odd = format!("x{MARK_OPEN}other{MARK_CLOSE}y");
        assert_eq!(strip(&odd), odd);
    }

    #[test]
    fn resolve_caps_and_drops() {
        let marks = vec![("persona".to_string(), 3usize, 40usize)];
        let reqs = vec![
            AttnSpan { marker: Some("persona".into()), beta: 9.0, ..Default::default() },
            AttnSpan { marker: Some("memory".into()), beta: 1.0, ..Default::default() },
            AttnSpan { start: Some(50), end: Some(500), beta: -1.0, ..Default::default() },
        ];
        let (spans, notes) = resolve(&reqs, &marks, 100, 3.0);
        assert_eq!(spans, vec![(3, 40, 3.0), (50, 100, -1.0)]);
        assert!(notes.iter().any(|n| n.contains("capped")));
        assert!(notes.iter().any(|n| n.contains("'memory' not found")));
    }

    #[test]
    fn cap_never_passes_the_breakdown() {
        std::env::set_var("SP_ATTN_SPAN_BETA_MAX", "10");
        assert_eq!(beta_cap(), BETA_HARD_MAX);
        std::env::remove_var("SP_ATTN_SPAN_BETA_MAX");
        assert_eq!(beta_cap(), BETA_DEFAULT_MAX);
    }

    #[test]
    fn heads_and_remap() {
        assert_eq!(head_mask(&[]), 0);
        assert_eq!(head_mask(&[0, 2, 70]), 0b101);
        // a span before lcp does not move; one in the suffix shifts by cl - (lcp + j)
        let s = vec![(0, 10, 2.0), (120, 130, 1.0)];
        assert_eq!(remap(&s, 100, 104, 102), vec![(0, 10, 2.0), (118, 128, 1.0)]);
    }
}
