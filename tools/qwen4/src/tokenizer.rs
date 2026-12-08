//! Byte-level BPE for Qwen4 GGUFs (`tokenizer.ggml.model = gpt2`, `pre = qwen4`), as llama.cpp's
//! llama-vocab.cpp does it: control tokens split out first, then the Qwen3.5 pre-tokenizer regex, then
//! each piece looked up whole (`ignore_merges`) before falling back to ranked merges.

use crate::gguf::{Gguf, Val};
use fancy_regex::Regex;
use std::collections::HashMap;

const PRE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    tokens: Vec<String>,
    ids: HashMap<String, u32>,
    ranks: HashMap<(String, String), usize>,
    special: Vec<(String, u32)>, // longest first
    special_first: [bool; 256],  // bytes a special token can start with
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
    re: Regex,
}

/// GPT-2's map from bytes to printable characters.
fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32)
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs) {
        out[*b as usize] = char::from_u32(c).unwrap();
    }
    out
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Tokenizer {
        let strs = |k: &str| -> Vec<String> {
            g.kv[k]
                .arr()
                .iter()
                .map(|v| match v {
                    Val::S(s) => s.clone(),
                    _ => panic!("{k}: not strings"),
                })
                .collect()
        };
        let tokens = strs("tokenizer.ggml.tokens");
        let types: Vec<u64> = g.kv["tokenizer.ggml.token_type"]
            .arr()
            .iter()
            .map(|v| v.u())
            .collect();
        let merges = strs("tokenizer.ggml.merges");
        let ids = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let ranks = merges
            .iter()
            .enumerate()
            .filter_map(|(r, m)| {
                m.split_once(' ')
                    .map(|(a, b)| ((a.to_string(), b.to_string()), r))
            })
            .collect();
        // control (3) and user-defined (4) tokens are matched in text as themselves
        let mut special: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(i, _)| types[*i] == 3 || types[*i] == 4)
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        special.sort_by_key(|(t, _)| std::cmp::Reverse(t.len()));
        let mut special_first = [false; 256];
        for (s, _) in &special {
            special_first[s.as_bytes()[0] as usize] = true;
        }
        let byte_enc = bytes_to_unicode();
        let byte_dec = byte_enc
            .iter()
            .enumerate()
            .map(|(b, c)| (*c, b as u8))
            .collect();
        Tokenizer {
            tokens,
            ids,
            ranks,
            special,
            special_first,
            byte_enc,
            byte_dec,
            re: Regex::new(PRE).unwrap(),
        }
    }

    /// The id of a token written exactly so (control tokens included).
    #[cfg(feature = "cuda")]
    pub fn id(&self, tok: &str) -> Option<u32> {
        self.ids.get(tok).copied()
    }

    /// Encode text; control tokens written in the text (`<|im_start|>`) become their ids.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = vec![];
        let b = text.as_bytes();
        let (mut start, mut p) = (0, 0);
        while p < b.len() {
            // specials are sorted longest first, so the first that matches here is the longest
            let hit = if self.special_first[b[p] as usize] {
                self.special
                    .iter()
                    .find(|(s, _)| b[p..].starts_with(s.as_bytes()))
            } else {
                None
            };
            match hit {
                Some((s, id)) => {
                    self.encode_plain(&text[start..p], &mut out);
                    out.push(*id);
                    p += s.len();
                    start = p;
                }
                None => p += 1,
            }
        }
        self.encode_plain(&text[start..], &mut out);
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        for m in self.re.find_iter(text) {
            let piece: String = m
                .unwrap()
                .as_str()
                .bytes()
                .map(|b| self.byte_enc[b as usize])
                .collect();
            if let Some(id) = self.ids.get(&piece) {
                out.push(*id);
                continue;
            }
            let mut parts: Vec<String> = piece.chars().map(|c| c.to_string()).collect();
            loop {
                let best = parts
                    .windows(2)
                    .enumerate()
                    .filter_map(|(i, w)| {
                        self.ranks
                            .get(&(w[0].clone(), w[1].clone()))
                            .map(|r| (*r, i))
                    })
                    .min();
                let Some((_, i)) = best else { break };
                let merged = format!("{}{}", parts[i], parts[i + 1]);
                parts.splice(i..i + 2, [merged]);
            }
            for p in parts {
                match self.ids.get(&p) {
                    Some(id) => out.push(*id),
                    // every single byte is in a byte-level vocab, so this is a broken file
                    None => panic!("piece {p:?} not in the vocabulary"),
                }
            }
        }
    }

    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub fn n_tokens(&self) -> usize {
        self.tokens.len()
    }

    /// Control tokens (`<|im_end|>`, `<think>`, ...): split out of text before BPE.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub fn is_special(&self, id: u32) -> bool {
        self.special.iter().any(|(_, s)| *s == id)
    }

    /// The bytes a token stands for (control tokens as their text).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let t = &self.tokens[id as usize];
        if self.special.iter().any(|(_, s)| *s == id) {
            return t.as_bytes().to_vec();
        }
        t.chars()
            .map(|c| self.byte_dec.get(&c).copied().unwrap_or(b'?'))
            .collect()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|i| self.token_bytes(*i)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
