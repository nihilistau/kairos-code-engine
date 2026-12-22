//! N-gram drafting: when the text being generated repeats something already in the context (a file
//! being rewritten, a quoted passage), the tokens that followed there are guessed to follow here too,
//! run through the model in one batch and checked against what the sampler picks after each. Every
//! emitted token is still sampled from the model's own logits, one draw per token, so drafting changes
//! the speed and not the distribution.

use std::collections::HashMap;

/// What drafting needs from the model.
pub trait Lm {
    /// Run one token; its logits.
    fn step(&mut self, tok: u32) -> Vec<f32>;
    /// The most tokens `run` takes (0: no drafting).
    fn run_max(&self) -> usize;
    /// Run several tokens at once.
    fn run(&mut self, toks: &[u32]);
    /// The logits after token i of the last `run`.
    fn row(&mut self, i: usize) -> Vec<f32>;
    /// Go back to the state after the first n tokens of the last `run`.
    fn keep(&mut self, n: usize);
}

/// A shorter draft than this is not worth a batch.
const MIN_DRAFT: usize = 3;
/// The first draft's length; full acceptance doubles it.
const FIRST_DRAFT: usize = 16;
/// The longest match asked for, after drafts that were wrong from the start.
const MAX_MATCH: usize = 64;

/// The context, with the last place each n-gram of `n` tokens was seen.
struct Index {
    n: usize,
    toks: Vec<u32>,
    /// hash of n tokens -> the position after them
    last: HashMap<u64, u32>,
}

fn hash(t: &[u32]) -> u64 {
    t.iter().fold(0xcbf2_9ce4_8422_2325, |h, &x| {
        (h ^ x as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(29)
    })
}

impl Index {
    fn new(n: usize) -> Index {
        Index {
            n,
            toks: vec![],
            last: HashMap::new(),
        }
    }

    fn tail(&self) -> Option<u64> {
        let at = self.toks.len().checked_sub(self.n)?;
        Some(hash(&self.toks[at..]))
    }

    fn push(&mut self, tok: u32) {
        // the tail is entered only once something follows it, so a lookup never finds itself
        if let Some(h) = self.tail() {
            self.last.insert(h, self.toks.len() as u32);
        }
        self.toks.push(tok);
    }

    /// Up to `k` tokens that followed the last place the context's end was seen before, if at least
    /// `need` tokens match there. A repeat that runs into the end goes on with its own guesses.
    fn draft(&self, k: usize, need: usize) -> Vec<u32> {
        let t = &self.toks;
        let Some(&p) = self.tail().and_then(|h| self.last.get(&h)) else {
            return vec![];
        };
        let p = p as usize;
        let same = (0..need.min(p))
            .take_while(|i| t[p - 1 - i] == t[t.len() - 1 - i])
            .count();
        if same < need {
            return vec![];
        }
        let mut d: Vec<u32> = Vec::with_capacity(k);
        for i in p..p + k {
            d.push(if i < t.len() { t[i] } else { d[i - t.len()] });
        }
        d
    }
}

/// Drafting for one request.
pub struct Spec {
    index: Index,
    /// tokens per draft at most (0: off), and now
    max: usize,
    size: usize,
    /// matching tokens asked for now
    need: usize,
    /// the draft being checked, and how many of its tokens the sampler has picked so far
    ahead: Vec<u32>,
    at: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// batches run, and the seconds they took
    pub batches: usize,
    pub batch_s: f64,
}

impl Spec {
    /// `context`: the tokens the model has run. `n`: how many tokens have to match for a draft.
    pub fn new(m: &impl Lm, context: &[u32], n: usize) -> Spec {
        let max = m.run_max().saturating_sub(1);
        let mut index = Index::new(n.max(1));
        if max > 0 {
            context.iter().for_each(|&t| index.push(t));
        }
        Spec {
            max,
            size: FIRST_DRAFT.min(max),
            need: index.n,
            index,
            ahead: vec![],
            at: 0,
            drafted: 0,
            accepted: 0,
            batches: 0,
            batch_s: 0.0,
        }
    }

    /// The logits after `tok`, the token just picked. At most `room` tokens are drafted past it.
    pub fn next(&mut self, m: &mut impl Lm, tok: u32, room: usize) -> Vec<f32> {
        if self.max == 0 {
            return m.step(tok);
        }
        self.index.push(tok);
        if let Some(&guess) = self.ahead.get(self.at) {
            if guess == tok {
                self.at += 1;
                self.accepted += 1;
                if self.at == self.ahead.len() {
                    self.size = (self.size * 2).min(self.max);
                    self.need = self.index.n;
                }
                return m.row(self.at);
            }
            m.keep(self.at + 1);
            // draft about as much as was right; a guess wrong from the start (rather than an edit in a
            // passage that otherwise repeats) asks for a longer match next time
            self.size = (self.at + 1).next_power_of_two().clamp(4, self.max.max(4));
            self.need = if self.at < MIN_DRAFT {
                (self.need * 2).min(MAX_MATCH.max(self.index.n))
            } else {
                self.index.n
            };
        }
        self.ahead.clear();
        self.at = 0;
        let d = self
            .index
            .draft(self.size.min(self.max).min(room), self.need);
        if d.len() < MIN_DRAFT {
            return m.step(tok);
        }
        let mut batch = vec![tok];
        batch.extend(&d);
        let t = std::time::Instant::now();
        m.run(&batch);
        let l = m.row(0);
        self.batch_s += t.elapsed().as_secs_f64();
        self.batches += 1;
        self.drafted += d.len();
        self.ahead = d;
        l
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VOCAB: usize = 50;

    /// A "model" whose next token depends on its whole state, so running a wrong token and not going
    /// back shows. It copies `script` while its state is on track.
    struct Fake {
        script: Vec<u32>,
        toks: Vec<u32>,
        max: usize,
        ran: Vec<u32>,
        base: usize,
        passes: usize,
    }

    impl Fake {
        fn logits(&self, toks: &[u32]) -> Vec<f32> {
            let next = if self.script.starts_with(toks) && toks.len() < self.script.len() {
                self.script[toks.len()]
            } else {
                (hash(toks) % VOCAB as u64) as u32
            };
            (0..VOCAB as u32)
                .map(|i| (i == next) as u8 as f32)
                .collect()
        }
    }

    impl Lm for Fake {
        fn step(&mut self, tok: u32) -> Vec<f32> {
            self.passes += 1;
            self.toks.push(tok);
            self.logits(&self.toks)
        }
        fn run_max(&self) -> usize {
            self.max
        }
        fn run(&mut self, toks: &[u32]) {
            assert!(toks.len() <= self.max);
            self.passes += 1;
            self.base = self.toks.len();
            self.ran = toks.to_vec();
            self.toks.extend(toks);
        }
        fn row(&mut self, i: usize) -> Vec<f32> {
            self.logits(&self.toks[..self.base + i + 1])
        }
        fn keep(&mut self, n: usize) {
            self.toks.truncate(self.base + n);
        }
    }

    /// Greedy tokens after `prompt`, and the model passes they took.
    fn generate(script: &[u32], prompt: usize, n: usize, max: usize) -> (Vec<u32>, usize) {
        let mut m = Fake {
            script: script.to_vec(),
            toks: script[..prompt].to_vec(),
            max,
            ran: vec![],
            base: 0,
            passes: 0,
        };
        let mut l = m.logits(&m.toks);
        let mut s = Spec::new(&m, &m.toks, 6);
        let mut out = vec![];
        while out.len() < n {
            let t = l.iter().position(|&v| v == 1.0).unwrap() as u32;
            out.push(t);
            let room = n - out.len();
            l = s.next(&mut m, t, room);
            assert!(m.toks.len() <= prompt + n);
        }
        assert!(s.accepted <= s.drafted);
        (out, m.passes)
    }

    #[test]
    fn a_rewrite_with_edits_is_the_same_in_fewer_passes() {
        let file: Vec<u32> = (0..600u32).map(|i| hash(&[i]) as u32 % 50).collect();
        let mut script = file.clone();
        for (i, &t) in file.iter().enumerate() {
            match i % 97 {
                40 => script.push((t + 1) % 50),
                70 => script.extend([t, 3, 4]),
                90 => {}
                _ => script.push(t),
            }
        }
        // past the end of the script the fake goes on with noise
        let n = script.len() - 600 + 50;
        let (plain, p0) = generate(&script, 600, n, 0);
        assert_eq!(p0, n);
        for max in [2, 5, 17, 32, 64] {
            let (got, p) = generate(&script, 600, n, max);
            assert_eq!(got, plain, "run_max {max}");
            assert!(p <= p0);
            if max == 32 {
                assert!(p * 3 < p0, "{p} passes against {p0}");
            }
        }
    }

    #[test]
    fn a_loop_drafts_past_the_end_of_the_context() {
        let mut x = Index::new(4);
        for i in 0..11 {
            x.push(i % 3);
        }
        assert_eq!(x.draft(8, 4), [2, 0, 1, 2, 0, 1, 2, 0]);
        // no earlier place matches that far back
        assert!(x.draft(8, 9).is_empty());
        x.push(7);
        assert!(x.draft(8, 4).is_empty());
    }
}
