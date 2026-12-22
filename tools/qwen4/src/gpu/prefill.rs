//! Batched prefill: a chunk of prompt tokens goes through each layer together. The matrix products
//! read each weight once per chunk (int8 dp4a against the chunk's quantised activations), the
//! recurrences (conv, Gated DeltaNet, PLE conv) walk the chunk in order inside one kernel, attention is
//! causal over the chunk with a running softmax and QSA selection on the GPU, and the routed experts
//! are grouped so each one used by the chunk is read once: from its VRAM slot when it has one, else
//! straight from page-locked RAM. Needs the device expert cache (`--ram-experts`).
//!
//! A prompt longer than one chunk runs layer by layer over a super-chunk of several chunks: each
//! layer's experts that are not in VRAM are copied to a staging area once, and every chunk of the
//! super-chunk then runs through that layer. The staging area is a ring: the next layer's experts are
//! copied into the slots this layer does not use while it runs, and the rest once it is done. Only the residual streams of the whole super-chunk are
//! kept between layers. The staging area and those residual streams (past the first chunk's) live in
//! the arena: expert-cache slots that decode uses, emptied before a long prefill borrows them.

use super::{ty_id, GpuModel, W};
use crate::cuda::{Arg, Buf, DevPtr, Gpu};
use crate::gguf::Ty;
use crate::model::Hp;
use std::cell::Cell;

/// Per-token buffers for a chunk of up to `tb` tokens, the residual streams and positions of a
/// super-chunk of up to `sb` tokens, and the staging area for one layer's experts.
pub(super) struct Bat {
    /// Q8_0 products on the tensor cores (off with `QWEN4_NO_MMA`)
    mma: bool,
    /// the main stream waits for each layer's staging copies before running it
    /// (`QWEN4_SERIAL_STAGING`): repeatable results, a slower prefill
    serial: bool,
    tb: usize,
    sb: usize,
    /// floats per token of the residual streams
    row: usize,
    /// the first chunk's residual streams; the later chunks' are in the arena from `res_rest`
    res0: Buf,
    res_rest: DevPtr,
    pos_all: Buf,
    /// the current chunk's residual streams and positions
    res: Cell<DevPtr>,
    pos: Cell<DevPtr>,
    staging: DevPtr,
    stage_stride: usize,
    /// experts the staging area holds; a layer's missing experts past that are read from host memory
    stage_cap: usize,
    /// per layer and expert: its staging address, or 0
    stage_ptr: Buf,
    /// whether this layer's missing experts are in staging (else they are read from host memory)
    staged: Cell<bool>,
    /// main stream: the previous layer is done with staging; side stream: this layer's experts are in
    ev_free: crate::cuda::CuEvent,
    ev_staged: crate::cuda::CuEvent,
    xn: Buf,
    lo: Buf,
    gate: Buf,
    x: Buf,
    out: Buf,
    big: Buf,
    small: Buf,
    y: Buf,
    o: Buf,
    q: Buf,
    agate: Buf,
    idx_k: Buf,
    idx_q: Buf,
    scores: Buf,
    smax: usize,
    sel: Buf,
    ple_emb: Buf,
    // the PLE block's buffers share the expert buffers' memory (the PLE block runs before the
    // layer's experts)
    ple_key: DevPtr,
    ple_val: DevPtr,
    ple_gated: DevPtr,
    ple_normed: DevPtr,
    ids: Buf,
    /// per layer, the expert ids of the last `WARM` tokens seen (to warm the cache with afterwards),
    /// and how many tokens that is
    warm_ids: Buf,
    warm_n: Cell<usize>,
    wts: Buf,
    shg: Buf,
    shg_out: Buf,
    _moe: Buf,
    eg: DevPtr,
    eu: DevPtr,
    eh: DevPtr,
    ey: DevPtr,
    sh: Buf,
    xq: Buf,
    list: Buf,
    off: Buf,
    uexp: Buf,
    ptrs: Buf,
}

/// The widest matrix input (the hyper-connection down projections read all streams).
fn max_in(hp: &Hp) -> usize {
    (hp.hc * hp.n_embd).max(2 * hp.d_state * hp.n_group + hp.d_state * hp.dt_rank)
}

fn stage_cap(hp: &Hp) -> usize {
    hp.n_expert
}

fn round_sb(tb: usize, sb: usize) -> usize {
    sb.max(tb).div_ceil(tb) * tb
}

/// Bytes per quantised row of n values: n int8 then n/32 scales.
/// Prompt tokens at the end of a prefill whose experts are brought into the cache, as decode would have
/// (decode's next tokens tend to use the same ones).
const WARM: usize = 4;

fn qrow(n: usize) -> usize {
    n + n / 8
}

impl Bat {
    /// The arena a long prefill borrows: staging for one layer's experts, and the residual streams of
    /// every chunk of a super-chunk but the first.
    pub(super) fn arena_bytes(hp: &Hp, tb: usize, sb: usize, expert_bytes: usize) -> usize {
        stage_cap(hp) * expert_bytes + (round_sb(tb, sb) - tb) * hp.hc * hp.n_embd * 4
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        g: &Gpu,
        hp: &Hp,
        tb: usize,
        sb: usize,
        max_ctx: usize,
        nff: usize,
        expert_bytes: usize,
        arena: DevPtr,
    ) -> Bat {
        assert!(
            tb + hp.kpool <= super::IDX_RING,
            "QWEN4_BATCH {tb}: chunks are limited to {} tokens",
            super::IDX_RING - hp.kpool
        );
        let (n, hc, k) = (hp.n_embd, hp.hc, hp.n_used);
        let sb = round_sb(tb, sb);
        let f = |per: usize| g.alloc(tb * per * 4);
        let moe_per = 3 * k * nff + k * n;
        assert!(
            moe_per >= 3 * hc * n + n,
            "PLE buffers do not fit the expert buffers"
        );
        let moe = f(moe_per);
        let at = |floats: usize| moe.ptr + (4 * tb * floats) as u64;
        let res0 = g.alloc(tb * hc * n * 4);
        let ch = 2 * hp.d_state * hp.n_group + hp.d_state * hp.dt_rank;
        let smax = max_ctx / hp.kpool.max(1) + 1;
        let n_top = hp.top_k.checked_div(hp.kpool).unwrap_or(1);
        let ple_heads = (hp.ple_ngram.max(1) - 1) * hp.ple_per_gram;
        Bat {
            mma: std::env::var_os("QWEN4_NO_MMA").is_none(),
            serial: std::env::var_os("QWEN4_SERIAL_STAGING").is_some(),
            tb,
            sb,
            row: hc * n,
            res: Cell::new(res0.ptr),
            res0,
            res_rest: arena + (stage_cap(hp) * expert_bytes) as u64,
            pos_all: g.alloc(sb * 4),
            pos: Cell::new(0),
            staging: arena,
            stage_stride: expert_bytes,
            stage_cap: stage_cap(hp),
            stage_ptr: g.alloc(hp.n_layer * hp.n_expert * 8),
            staged: Cell::new(false),
            ev_free: g.event(),
            ev_staged: g.event(),
            xn: f(hc * n),
            lo: f(1024),
            gate: f(hc * n),
            x: f(n),
            out: f(n),
            big: f((ch + hp.dt_rank * hp.d_state).max(2 * hp.n_head * hp.head_dim)),
            small: f(1024.max(hp.n_expert)),
            y: f(ch),
            o: f((hp.dt_rank * hp.d_state).max(hp.n_head * hp.head_dim)),
            q: f(hp.n_head * hp.head_dim),
            agate: f(hp.n_head * hp.head_dim),
            idx_k: f(hp.idx_dim.max(1)),
            idx_q: f(hp.idx_heads * hp.idx_dim.max(1)),
            scores: f(smax),
            smax,
            sel: f(n_top),
            ple_emb: f((ple_heads * hp.ple_dim).max(1)),
            ple_key: at(0),
            ple_gated: at(hc * n),
            ple_normed: at(2 * hc * n),
            ple_val: at(3 * hc * n),
            ids: f(k),
            warm_ids: g.alloc(hp.n_layer * WARM * k * 4),
            warm_n: Cell::new(0),
            wts: f(k),
            shg: f(1),
            shg_out: f(1),
            eg: at(0),
            eu: at(k * nff),
            eh: at(2 * k * nff),
            ey: at(3 * k * nff),
            _moe: moe,
            sh: f(n),
            xq: g.alloc(tb * (k * qrow(nff)).max(qrow(max_in(hp)))),
            list: f(k),
            off: g.alloc((hp.n_expert + 1) * 4),
            uexp: g.alloc(hp.n_expert * 4),
            ptrs: g.alloc(3 * hp.n_expert * 8),
        }
    }
}

/// Running drafted tokens as one batch, and going back to any of them (`--draft`). The recurrent states
/// are copied before the batch, and the batch keeps what its recurrences read; going back restores the
/// copies and runs only the recurrences again. What is indexed by position (KV rows, the indexer's
/// keys) needs nothing: later tokens write over it, and the raw keys' ring is longer than a batch and
/// the block being pooled together.
pub(super) struct Draft {
    /// tokens per batch
    pub(super) max: usize,
    /// a batch is running: keep what its recurrences read
    running: Cell<bool>,
    /// tokens in the last batch
    t: usize,
    /// copies of `recur_bufs`
    snap: Vec<Buf>,
    /// per recurrent layer, the projections `gdn_recur` reads
    big: Vec<Buf>,
    ba: Vec<Buf>,
    /// what the PLE block's conv reads
    normed: Buf,
    /// a row of logits per token
    logits: Buf,
    /// where a layer's missing experts are copied for the batch, how many, and their host addresses
    fetch: Buf,
    n_fetch: usize,
    from: Buf,
    /// with `--cpu-experts`: batches so far, and whether the CPU had anything to add
    batch: usize,
    go: Buf,
}

/// Missing experts a drafted batch copies into VRAM per layer. Without `--cpu-experts` any more than that
/// are read over the bus as they are used, which is far slower. With it the CPU computes them all: copying
/// even the 4 most used made a file rewrite slower (90 tok/s against 102).
const FETCH: usize = 64;
const FETCH_CPU: usize = 0;

impl Draft {
    /// The number of layer il's CPU job in this batch.
    fn seq(&self, il: usize) -> i32 {
        ((self.batch as i32) << 8) | (il as i32 + 1)
    }

    /// None when there is no room in VRAM.
    pub(super) fn new(gm: &GpuModel, max: usize) -> Option<Draft> {
        let hp = &gm.m.hp;
        let max = max.min(gm.b().tb);
        assert!(hp.n_expert <= 256, "draft_resolve is built for 256 experts");
        let n_fetch = std::env::var("QWEN4_DRAFT_FETCH")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if super::cpu_experts() > 0 {
                FETCH_CPU
            } else {
                FETCH
            })
            .min(hp.n_expert);
        let f = |per: usize| gm.g.try_alloc(4 * max * per);
        let per_layer = |name: &str| -> Option<Vec<Buf>> {
            (0..hp.n_layer)
                .filter(|&il| hp.recurrent[il])
                .map(|il| f(gm.wt(&format!("blk.{il}.{name}")).n_out))
                .collect()
        };
        Some(Draft {
            max,
            running: Cell::new(false),
            t: 0,
            snap: gm
                .recur_bufs()
                .iter()
                .map(|&(_, bytes)| gm.g.try_alloc(bytes))
                .collect::<Option<_>>()?,
            big: per_layer("attn_qkv_gate.weight")?,
            ba: per_layer("ssm_beta_alpha.weight")?,
            normed: f(hp.hc * hp.n_embd)?,
            logits: f(hp.n_vocab)?,
            fetch: gm.g.try_alloc(n_fetch * gm.b().stage_stride)?,
            n_fetch,
            from: gm.g.try_alloc(8 * n_fetch)?,
            batch: 0,
            go: gm.g.try_alloc(4)?,
        })
    }
}

impl crate::spec::Lm for GpuModel<'_> {
    fn step(&mut self, tok: u32) -> Vec<f32> {
        GpuModel::step(self, tok)
    }

    fn run_max(&self) -> usize {
        self.draft.as_ref().map_or(0, |d| d.max)
    }

    fn run(&mut self, toks: &[u32]) {
        let (pos0, t) = (self.tokens.len(), toks.len());
        assert!(t <= self.run_max() && pos0 + t <= self.max_ctx);
        self.lend_fit(pos0 + t, 0);
        self.tokens.extend_from_slice(toks);
        self.cpu_check();
        self.cpu_wake();
        let d = self.draft.as_mut().unwrap();
        d.t = t;
        d.batch += 1;
        d.running.set(true);
        for ((p, bytes), s) in self
            .recur_bufs()
            .into_iter()
            .zip(&self.draft.as_ref().unwrap().snap)
        {
            self.g.copy(s.ptr, p, bytes);
        }
        self.super_chunk(pos0, t);
        // the output head on every row
        let hp = &self.m.hp;
        let (b, d) = (self.b(), self.draft.as_ref().unwrap());
        d.running.set(false);
        self.set_chunk(0);
        self.hc_mix_b("output_hc", t);
        self.mmn(
            "output.weight",
            b.x.ptr,
            hp.n_embd,
            d.logits.ptr,
            hp.n_vocab,
            t,
            true,
        );
        // keep the expert cache following the text, as a decoded token does
        if self.cpu_on() {
            self.start_moves();
            self.g.sync();
            self.cpu_check();
            self.cpu_moves_next();
        } else {
            self.warm_cache();
        }
    }

    fn row(&mut self, i: usize) -> Vec<f32> {
        let nv = self.m.hp.n_vocab;
        let d = self.draft.as_ref().unwrap();
        assert!(i < d.t);
        // SAFETY: page-locked, of this size, and waited for before it is read
        unsafe {
            self.g.download_pinned_on(
                self.g.stream,
                self.io.logits.ptr as usize,
                d.logits.ptr + (4 * i * nv) as u64,
                4 * nv,
            );
        }
        self.g.sync();
        self.io.logits.as_slice::<f32>()[..nv].to_vec()
    }

    fn keep(&mut self, n: usize) {
        let hp = &self.m.hp;
        let d = self.draft.as_ref().unwrap();
        assert!(n > 0 && n <= d.t);
        if n == d.t {
            return;
        }
        for ((p, bytes), s) in self.recur_bufs().into_iter().zip(&d.snap) {
            self.g.copy(p, s.ptr, bytes);
        }
        let mut ri = 0;
        for il in 0..hp.n_layer {
            if Some(il) == hp.ple_layer {
                // (the residual streams it adds to are done with)
                self.ple_recur(il, d.normed.ptr, n);
            }
            if hp.recurrent[il] {
                self.gdn_recur(il, ri, d.big[ri].ptr, d.ba[ri].ptr, n);
                ri += 1;
            }
        }
        let back = d.t - n;
        self.tokens.truncate(self.tokens.len() - back);
        self.draft.as_mut().unwrap().t = n;
    }
}

impl Bat {
    /// Chunk c's residual streams.
    fn res_of(&self, c: usize) -> DevPtr {
        if c == 0 {
            self.res0.ptr
        } else {
            self.res_rest + (4 * (c - 1) * self.tb * self.row) as u64
        }
    }
}

impl GpuModel<'_> {
    /// Run `toks` after the tokens so far; the logits after each position in `want` (indices into
    /// `toks`), in order. Batched when the device expert cache is on, else token by token.
    pub fn prefill(&mut self, toks: &[u32], want: &[usize]) -> Vec<Vec<f32>> {
        let mut out = vec![];
        let Some(sb) = self.bat.as_ref().map(|b| b.sb) else {
            for (i, &t) in toks.iter().enumerate() {
                if let Some(l) = self.step_inner(t, want.contains(&i)) {
                    out.push(l);
                }
            }
            return out;
        };
        assert!(
            self.tokens.len() + toks.len() <= self.max_ctx,
            "context full ({} tokens)",
            self.max_ctx
        );
        self.cpu_moves_settle();
        self.lend_fit(self.tokens.len() + toks.len(), 0);
        for (si, sc) in toks.chunks(sb).enumerate() {
            let pos0 = self.tokens.len();
            self.tokens.extend_from_slice(sc);
            self.super_chunk(pos0, sc.len());
            for i in 0..sc.len() {
                if want.contains(&(si * sb + i)) {
                    out.push(self.head_of_row(i));
                }
            }
        }
        self.warm_cache();
        out
    }

    /// Bring the experts the prompt's last tokens chose into the cache, layer by layer. A prefill reads
    /// experts without touching the cache (and a long one empties the arena's slots), so without this
    /// the first decoded tokens miss more.
    fn warm_cache(&self) {
        let b = self.b();
        let (nl, k) = (self.m.hp.n_layer, self.m.hp.n_used);
        let n = b.warm_n.get();
        for il in 0..nl {
            for j in 0..n {
                let ids = b.warm_ids.ptr + (4 * (il * WARM + j) * k) as u64;
                // The first call doesn't wait on ev_wb. The last write-back was already joined into the
                // stream, and ev_wb may have been recorded inside the decode graph's capture, where
                // waiting on it fails.
                let first = il == 0 && j == 0;
                self.cache_in(il, ids, !first, il + 1 == nl && j + 1 == n);
            }
        }
    }

    fn b(&self) -> &Bat {
        self.bat.as_ref().unwrap()
    }

    /// The output head on row i of the last super-chunk.
    fn head_of_row(&mut self, i: usize) -> Vec<f32> {
        let hp = &self.m.hp;
        let row = hp.hc * hp.n_embd;
        let tb = self.b().tb;
        self.g.copy(
            self.res.ptr,
            self.b().res_of(i / tb) + (4 * (i % tb) * row) as u64,
            4 * row,
        );
        self.xq_src.set(None);
        self.hc_mix("output_hc");
        self.gemv("output.weight", self.x.ptr, self.logits.ptr, false);
        self.g.download(self.logits.ptr, hp.n_vocab)
    }

    /// Point the chunk buffers at chunk c (of t tokens) of the super-chunk.
    fn set_chunk(&self, c: usize) {
        let b = self.b();
        b.res.set(b.res_of(c));
        b.pos.set(b.pos_all.ptr + (4 * c * b.tb) as u64);
    }

    /// s tokens at positions pos0.. (already pushed onto self.tokens), layer by layer over chunks.
    fn super_chunk(&mut self, pos0: usize, s: usize) {
        let m = self.m;
        let hp = &m.hp;
        let (n, hc) = (hp.n_embd, hp.hc);
        let tb = self.b().tb;
        self.xq_src.set(None);
        let pos: Vec<i32> = (pos0..pos0 + s).map(|p| p as i32).collect();
        self.g.upload(self.b().pos_all.ptr, &pos);
        // embeddings into the residual streams
        let emb = m.w("token_embd.weight");
        let rb = emb.row_bytes();
        let chunks: Vec<(usize, usize)> =
            (0..s).step_by(tb).map(|c0| (c0, tb.min(s - c0))).collect();
        if chunks.len() > 1 {
            self.take_arena();
        }
        for (c, &(c0, t)) in chunks.iter().enumerate() {
            let mut host = vec![0f32; t * n];
            for (i, &tok) in self.tokens[pos0 + c0..pos0 + c0 + t].iter().enumerate() {
                crate::quant::dequant(
                    emb.ty,
                    &emb.data[tok as usize * rb..(tok as usize + 1) * rb],
                    &mut host[i * n..(i + 1) * n],
                );
            }
            self.g.upload(self.b().x.ptr, &host);
            self.set_chunk(c);
            let b = self.b();
            self.ewt(
                "hc_init",
                n * hc,
                t,
                &[
                    Arg::P(b.res.get()),
                    Arg::P(b.x.ptr),
                    Arg::I(n as i32),
                    Arg::I(hc as i32),
                ],
            );
        }
        // with more than one chunk, each layer's missing experts are staged once for all of them
        self.b().staged.set(chunks.len() > 1);
        let loc: Vec<i32> = if self.b().staged.get() {
            let d = self.dev.as_ref().unwrap();
            self.g.download(d.loc.ptr, hp.n_layer * hp.n_expert)
        } else {
            vec![]
        };
        let (mut ai, mut ri) = (0, 0);
        // the staging ring: every layer's slots, planned up front (the placement does not change
        // during a prefill); then the side stream copies each layer's experts that fit in the slots
        // the layer before leaves free while that layer runs, and the rest once it is done
        let plans = if self.b().staged.get() {
            self.stage_plans(&loc)
        } else {
            vec![]
        };
        let mut pending: &[(usize, DevPtr)] = &[];
        for il in 0..hp.n_layer {
            let staged = self.b().staged.get();
            if staged {
                // the side stream goes on once the previous layer is done: the rest of this layer's
                // experts (they overwrite the previous layer's slots), then the part of the next
                // layer's that fits in the slots this one leaves free, while this one runs
                let b = self.b();
                self.g.record(b.ev_free, self.g.stream);
                self.g.wait(self.g.side, b.ev_free);
                if il == 0 {
                    pending = &plans[0];
                }
                self.stage_copy(il, pending);
                self.g.record(b.ev_staged, self.g.side);
                if il + 1 < hp.n_layer {
                    let next = &plans[il + 1];
                    let free = b.stage_cap - plans[il].len();
                    let (now, later) = next.split_at(next.len().min(free));
                    self.stage_copy(il + 1, now);
                    pending = later;
                }
                // With the copy engine streaming into VRAM while a layer's kernels run, a few results
                // come out different from run to run on the RTX 2060 (an element of a block's output
                // or of the residual stream, in a different place each time, with the same inputs;
                // also with a dummy copy into memory nothing reads). Waiting for the copies makes
                // prefill repeatable, at about 14% of its speed at 4k.
                if b.serial {
                    self.g.record(b.ev_staged, self.g.side);
                    self.g.wait(self.g.stream, b.ev_staged);
                }
            }
            for (c, &(c0, t)) in chunks.iter().enumerate() {
                self.set_chunk(c);
                if Some(il) == hp.ple_layer {
                    self.ple_upload_b(pos0 + c0, t);
                    self.ple_b(il, t);
                }
                let (n_lo, ls) = self.hc_mix_b(&format!("blk.{il}.hc_attn"), t);
                if hp.recurrent[il] {
                    self.gdn_b(il, ri, t);
                } else {
                    self.attn_b(il, ai, pos0 + c0, t);
                }
                self.hc_post_b(n_lo, ls, t);
            }
            if staged {
                self.g.wait(self.g.stream, self.b().ev_staged);
            }
            for (c, &(_, t)) in chunks.iter().enumerate() {
                self.set_chunk(c);
                let (n_lo, ls) = self.hc_mix_b(&format!("blk.{il}.hc_ffn"), t);
                self.moe_b(il, t);
                self.hc_post_b(n_lo, ls, t);
            }
            if hp.recurrent[il] {
                ri += 1;
            } else {
                ai += 1;
            }
        }
    }

    /// Empty the arena's expert slots (their experts go to spare host spots) so the prefill can use
    /// the memory. All on the GPU.
    fn take_arena(&self) {
        self.empty_slots(0, self.n_arena, false);
    }

    /// The PLE rows of the t tokens from position p0.
    fn ple_upload_b(&self, p0: usize, t: usize) {
        let m = self.m;
        let hp = &m.hp;
        let lo = p0.saturating_sub(hp.ple_ngram - 1);
        let rows = m.ple_rows(&self.tokens[lo..p0 + t]);
        let n_heads = (hp.ple_ngram - 1) * hp.ple_per_gram;
        let rows = &rows[(p0 - lo) * n_heads..];
        let mut e = vec![0f32; t * n_heads * hp.ple_dim];
        m.ple_embed(rows, &mut e);
        self.g.upload(self.b().ple_emb.ptr, &e);
    }

    /// Staging slots for every layer's experts that have no VRAM slot, in ring order: per layer
    /// (host copy, staging address); also writes the layers' pointer tables. Past the ring's capacity
    /// a layer's other experts are read from host memory. `loc` is the cache's placement.
    fn stage_plans(&self, loc: &[i32]) -> Vec<Vec<(usize, DevPtr)>> {
        let (nl, ne) = (self.m.hp.n_layer, self.m.hp.n_expert);
        let b = self.b();
        let d = self.dev.as_ref().unwrap();
        let mut table = vec![0u64; nl * ne];
        let mut head = 0;
        let mut plans = vec![];
        for il in 0..nl {
            let mut out = vec![];
            for e in 0..ne {
                let l = loc[il * ne + e];
                if l < 0 && out.len() < b.stage_cap {
                    let dst =
                        b.staging + (((head + out.len()) % b.stage_cap) * b.stage_stride) as u64;
                    table[il * ne + e] = dst;
                    out.push((d.spot_host[(-l - 1) as usize], dst));
                }
            }
            head = (head + out.len()) % b.stage_cap;
            plans.push(out);
        }
        self.g.upload(b.stage_ptr.ptr, &table);
        plans
    }

    /// Copy experts of layer il from their host copies into staging, by the copy engine on the side
    /// stream.
    fn stage_copy(&self, il: usize, copies: &[(usize, DevPtr)]) {
        let m = self.m;
        let bytes: usize = [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ]
        .iter()
        .map(|p| {
            let t = m.wl(il, p);
            t.row_bytes() * t.ne[1]
        })
        .sum();
        for &(src, dst) in copies {
            // the host copies are page-locked for the model's lifetime
            unsafe { self.g.upload_pinned_on(self.g.side, dst, src, bytes) };
        }
    }

    /// x rows (xs floats apart) of length n quantised into the chunk's xq.
    fn quant(&self, x: DevPtr, xs: usize, n: usize, t: usize) {
        assert!(n.is_multiple_of(32));
        assert!(t * qrow(n) <= self.b().xq.bytes, "xq too small");
        self.g.launch(
            "quant_rows_q8",
            ((n / 32).div_ceil(8) as u32, t as u32, 1),
            (256, 1, 1),
            0,
            &[
                Arg::P(x),
                Arg::I(xs as i32),
                Arg::P(self.b().xq.ptr),
                Arg::I(qrow(n) as i32),
                Arg::I(n as i32),
            ],
        );
    }

    /// y rows (ys apart) = W . x rows (xs apart), for t tokens. With `requant` false the quantised x
    /// from the previous call is reused (same x).
    #[allow(clippy::too_many_arguments)]
    fn mm(
        &self,
        w: &W,
        x: DevPtr,
        xs: usize,
        y: DevPtr,
        ys: usize,
        t: usize,
        acc: bool,
        requant: bool,
    ) {
        let rows = w.n_out.div_ceil(8) as u32;
        if matches!(w.ty, Ty::F32 | Ty::Bf16) {
            self.g.launch(
                &format!("mmf_{}", ty_id(w.ty)),
                (rows, t as u32, 1),
                (256, 1, 1),
                0,
                &[
                    Arg::P(w.buf.ptr),
                    Arg::I(w.rb as i32),
                    Arg::P(x),
                    Arg::I(xs as i32),
                    Arg::P(y),
                    Arg::I(ys as i32),
                    Arg::I(w.n_in as i32),
                    Arg::I(w.n_out as i32),
                    Arg::I(acc as i32),
                ],
            );
            return;
        }
        if requant {
            self.quant(x, xs, w.n_in, t);
        }
        if w.ty == Ty::Q8_0 && w.n_in.is_multiple_of(128) && self.b().mma {
            self.g.launch(
                if t <= 32 { "mmq_q8_0_t32" } else { "mmq_q8_0" },
                if t <= 32 {
                    (w.n_out.div_ceil(128) as u32, 1, 1)
                } else {
                    (w.n_out.div_ceil(64) as u32, t.div_ceil(64) as u32, 1)
                },
                (128, 1, 1),
                0,
                &[
                    Arg::P(w.buf.ptr),
                    Arg::I(w.rb as i32),
                    Arg::P(self.b().xq.ptr),
                    Arg::I(qrow(w.n_in) as i32),
                    Arg::P(y),
                    Arg::I(ys as i32),
                    Arg::I(w.n_in as i32),
                    Arg::I(w.n_out as i32),
                    Arg::I(t as i32),
                    Arg::I(acc as i32),
                ],
            );
            return;
        }
        let tpb = 64;
        self.g.launch(
            &format!("mm_{}", ty_id(w.ty)),
            (rows, t.div_ceil(tpb) as u32, 1),
            (256, 1, 1),
            0,
            &[
                Arg::P(w.buf.ptr),
                Arg::I(w.rb as i32),
                Arg::P(self.b().xq.ptr),
                Arg::I(qrow(w.n_in) as i32),
                Arg::P(y),
                Arg::I(ys as i32),
                Arg::I(w.n_in as i32),
                Arg::I(w.n_out as i32),
                Arg::I(t as i32),
                Arg::I(tpb as i32),
                Arg::I(acc as i32),
            ],
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn mmn(&self, name: &str, x: DevPtr, xs: usize, y: DevPtr, ys: usize, t: usize, requant: bool) {
        self.mm(self.wt(name), x, xs, y, ys, t, false, requant);
    }

    /// Elementwise launch over n per token, for t tokens (grid.y).
    fn ewt(&self, name: &str, n: usize, t: usize, args: &[Arg]) {
        self.g.launch(
            name,
            (n.div_ceil(256) as u32, t as u32, 1),
            (256, 1, 1),
            0,
            args,
        );
    }

    /// Batched hc mixer: res -> x; returns where the scatter logits start in each lo row, and the row.
    fn hc_mix_b(&self, pre: &str, t: usize) -> (usize, usize) {
        let hp = &self.m.hp;
        let (n, hc) = (hp.n_embd, hp.hc);
        let b = self.b();
        self.g.launch(
            "rms_norm_rows",
            (hc as u32, t as u32, 1),
            (512, 1, 1),
            0,
            &[
                Arg::P(b.res.get()),
                Arg::P(self.wt(&format!("{pre}_norm.weight")).buf.ptr),
                Arg::I(n as i32),
                Arg::P(b.xn.ptr),
                Arg::I(n as i32),
                Arg::F(hp.eps),
                Arg::P(0),
            ],
        );
        let di = self
            .w
            .get(&format!("{pre}_down_inject.weight"))
            .unwrap_or_else(|| self.wt(&format!("{pre}_down.weight")));
        let has_inject = self.w.contains_key(&format!("{pre}_down_inject.weight"));
        let ls = di.n_out;
        self.mm(di, b.xn.ptr, hc * n, b.lo.ptr, ls, t, false, true);
        let n_lo = if has_inject { di.n_out - hc } else { di.n_out };
        self.ewt(
            "hc_lo",
            ls,
            t,
            &[
                Arg::P(b.lo.ptr),
                Arg::I(n_lo as i32),
                Arg::I((ls - n_lo) as i32),
                Arg::I(hc as i32),
                Arg::P(0),
            ],
        );
        self.mmn(
            &format!("{pre}_up.weight"),
            b.lo.ptr,
            ls,
            b.gate.ptr,
            hc * n,
            t,
            true,
        );
        self.ewt(
            "hc_pre",
            n,
            t,
            &[
                Arg::P(b.xn.ptr),
                Arg::P(b.gate.ptr),
                Arg::P(b.x.ptr),
                Arg::I(n as i32),
                Arg::I(hc as i32),
                Arg::P(0),
            ],
        );
        (n_lo, ls)
    }

    fn hc_post_b(&self, n_lo: usize, ls: usize, t: usize) {
        let hp = &self.m.hp;
        let b = self.b();
        self.ewt(
            "hc_post",
            hp.n_embd * hp.hc,
            t,
            &[
                Arg::P(b.res.get()),
                Arg::P(b.out.ptr),
                Arg::P(b.lo.ptr + 4 * n_lo as u64),
                Arg::I(hp.n_embd as i32),
                Arg::I(hp.hc as i32),
                Arg::I(ls as i32),
            ],
        );
    }

    fn ple_b(&self, il: usize, t: usize) {
        let hp = &self.m.hp;
        let (n, hc) = (hp.n_embd, hp.hc);
        let b = self.b();
        let w = |s: &str| self.wt(&format!("blk.{il}.{s}"));
        let pe = w("ple_key.weight").n_in;
        self.mm(
            w("ple_key.weight"),
            b.ple_emb.ptr,
            pe,
            b.ple_key,
            hc * n,
            t,
            false,
            true,
        );
        self.mm(
            w("ple_value.weight"),
            b.ple_emb.ptr,
            pe,
            b.ple_val,
            n,
            t,
            false,
            true,
        );
        self.g.launch(
            "ple_gate",
            (hc as u32, t as u32, 1),
            (1024, 1, 1),
            0,
            &[
                Arg::P(b.ple_key),
                Arg::P(b.res.get()),
                Arg::P(w("ple_norm_key.weight").buf.ptr),
                Arg::P(w("ple_norm_query.weight").buf.ptr),
                Arg::P(b.ple_val),
                Arg::P(w("ple_norm_conv.weight").buf.ptr),
                Arg::P(b.ple_gated),
                Arg::P(b.ple_normed),
                Arg::I(n as i32),
                Arg::F(hp.eps),
            ],
        );
        if let Some(d) = self.draft.as_ref().filter(|d| d.running.get()) {
            self.g.copy(d.normed.ptr, b.ple_normed, 4 * t * hc * n);
        }
        self.ple_recur(il, b.ple_normed, t);
    }

    /// The part of `ple_b` that carries state, from the normed values of t tokens; adds to the residual
    /// streams.
    fn ple_recur(&self, il: usize, normed: DevPtr, t: usize) {
        let hp = &self.m.hp;
        let (n, hc) = (hp.n_embd, hp.hc);
        let b = self.b();
        self.ew(
            "ple_conv_seq",
            n * hc,
            &[
                Arg::P(b.res.get()),
                Arg::P(b.ple_gated),
                Arg::P(normed),
                Arg::P(self.ple_state.ptr),
                Arg::P(self.wt(&format!("blk.{il}.ple_conv1d.weight")).buf.ptr),
                Arg::I((n * hc) as i32),
                Arg::I(hp.ple_conv_k as i32),
                Arg::I(hp.ple_ngram as i32),
                Arg::I(t as i32),
            ],
        );
    }

    fn gdn_b(&self, il: usize, ri: usize, t: usize) {
        let hp = &self.m.hp;
        let n = hp.n_embd;
        let ds = hp.d_state;
        assert_eq!(ds, 128, "gdn_seq is built for d_state 128");
        let nv = hp.dt_rank;
        let b = self.b();
        let w = |s: &str| self.wt(&format!("blk.{il}.{s}"));
        let qkvz = w("attn_qkv_gate.weight");
        let bs = qkvz.n_out;
        self.mm(qkvz, b.x.ptr, n, b.big.ptr, bs, t, false, true);
        let ba = w("ssm_beta_alpha.weight");
        self.mm(ba, b.x.ptr, n, b.small.ptr, ba.n_out, t, false, false);
        if let Some(d) = self.draft.as_ref().filter(|d| d.running.get()) {
            self.g.copy(d.big[ri].ptr, b.big.ptr, 4 * t * bs);
            self.g.copy(d.ba[ri].ptr, b.small.ptr, 4 * t * ba.n_out);
        }
        self.gdn_recur(il, ri, b.big.ptr, b.small.ptr, t);
        let so = w("ssm_out.weight");
        self.mm(so, b.o.ptr, nv * ds, b.out.ptr, n, t, false, true);
    }

    /// The part of `gdn_b` that carries state: from the projections (`big`, `ba`) of t tokens to `o`.
    fn gdn_recur(&self, il: usize, ri: usize, big: DevPtr, ba: DevPtr, t: usize) {
        let hp = &self.m.hp;
        let ds = hp.d_state;
        let (nk, nv) = (hp.n_group, hp.dt_rank);
        let ch = 2 * ds * nk + ds * nv;
        let b = self.b();
        let w = |s: &str| self.wt(&format!("blk.{il}.{s}"));
        let bs = w("attn_qkv_gate.weight").n_out;
        self.ew(
            "gdn_conv_seq",
            ch,
            &[
                Arg::P(big),
                Arg::I(bs as i32),
                Arg::P(self.conv[ri].ptr),
                Arg::P(w("ssm_conv1d.weight").buf.ptr),
                Arg::P(b.y.ptr),
                Arg::I(ch as i32),
                Arg::I(hp.conv_k as i32),
                Arg::I(t as i32),
            ],
        );
        self.g.launch(
            "l2_norm_rows",
            ((2 * nk) as u32, t as u32, 1),
            (ds as u32, 1, 1),
            0,
            &[
                Arg::P(b.y.ptr),
                Arg::I(ds as i32),
                Arg::I(ch as i32),
                Arg::F(hp.eps),
            ],
        );
        self.g.launch(
            "gdn_seq_128",
            (nv as u32, 1, 1),
            (ds as u32, 1, 1),
            0,
            &[
                Arg::P(b.y.ptr),
                Arg::I(ch as i32),
                Arg::P(ba),
                Arg::I(w("ssm_beta_alpha.weight").n_out as i32),
                Arg::P(w("ssm_dt.bias").buf.ptr),
                Arg::P(w("ssm_a").buf.ptr),
                Arg::P(self.ssm[ri].ptr),
                Arg::P(big + 4 * ch as u64),
                Arg::I(bs as i32),
                Arg::P(w("ssm_norm.weight").buf.ptr),
                Arg::P(b.o.ptr),
                Arg::I((nv * ds) as i32),
                Arg::I(nk as i32),
                Arg::I(nv as i32),
                Arg::I(t as i32),
                Arg::F(hp.eps),
            ],
        );
    }

    fn attn_b(&self, il: usize, ai: usize, pos0: usize, t: usize) {
        let hp = &self.m.hp;
        let n = hp.n_embd;
        let (nh, nkv, hd) = (hp.n_head, hp.n_head_kv, hp.head_dim);
        let b = self.b();
        let w = |s: &str| self.wt(&format!("blk.{il}.{s}"));
        let kv = nkv * hd;
        let kbuf = b.small.ptr;
        let vbuf = b.small.ptr + 4 * (t * kv) as u64;
        assert!(2 * kv <= 1024.max(hp.n_expert));
        self.mm(
            w("attn_q.weight"),
            b.x.ptr,
            n,
            b.big.ptr,
            2 * nh * hd,
            t,
            false,
            true,
        );
        self.mm(w("attn_k.weight"), b.x.ptr, n, kbuf, kv, t, false, false);
        self.mm(w("attn_v.weight"), b.x.ptr, n, vbuf, kv, t, false, false);
        self.g.launch(
            "attn_prep",
            ((nh + nkv) as u32, t as u32, 1),
            (hd as u32, 1, 1),
            0,
            &[
                Arg::P(b.big.ptr),
                Arg::P(kbuf),
                Arg::P(vbuf),
                Arg::P(w("attn_q_norm.weight").buf.ptr),
                Arg::P(w("attn_k_norm.weight").buf.ptr),
                Arg::P(b.q.ptr),
                Arg::P(b.agate.ptr),
                Arg::P(self.kc[ai].ptr),
                Arg::P(self.vc[ai].ptr),
                Arg::I(self.kv.id()),
                Arg::I(nh as i32),
                Arg::I(nkv as i32),
                Arg::I(hd as i32),
                Arg::I(hp.n_rot as i32),
                Arg::P(b.pos.get()),
                Arg::F(hp.rope_base),
                Arg::F(hp.eps),
            ],
        );
        let mut sel: DevPtr = 0;
        let (kp, n_top) = (hp.kpool, hp.top_k.checked_div(hp.kpool).unwrap_or(0));
        if kp > 0 {
            let id = hp.idx_dim;
            self.mm(
                w("indexer.k_proj.weight"),
                b.x.ptr,
                n,
                b.idx_k.ptr,
                id,
                t,
                false,
                false,
            );
            self.mm(
                w("indexer.q_proj.weight"),
                b.x.ptr,
                n,
                b.idx_q.ptr,
                hp.idx_heads * id,
                t,
                false,
                false,
            );
            for phase in [1, 2] {
                self.g.launch(
                    "qsa_prep",
                    (t as u32, 1, 1),
                    (id as u32, 1, 1),
                    0,
                    &[
                        Arg::P(b.idx_k.ptr),
                        Arg::P(self.idx_raw[ai].ptr),
                        Arg::P(self.idx_pool[ai].ptr),
                        Arg::P(w("indexer.k_norm.weight").buf.ptr),
                        Arg::P(b.idx_q.ptr),
                        Arg::P(w("indexer.q_norm.weight").buf.ptr),
                        Arg::I(hp.idx_heads as i32),
                        Arg::I(id as i32),
                        Arg::I(kp as i32),
                        Arg::P(b.pos.get()),
                        Arg::I(hp.n_rot as i32),
                        Arg::F(hp.rope_base),
                        Arg::F(hp.eps),
                        Arg::I(phase),
                        Arg::I(super::IDX_RING as i32),
                    ],
                );
            }
            // selection only matters once the last token's whole blocks outnumber the budget
            let nv_max = (pos0 + t) / kp;
            if nv_max > n_top {
                self.g.launch(
                    "qsa_score_rows",
                    ((nv_max * 32).div_ceil(256) as u32, t as u32, 1),
                    (256, 1, 1),
                    0,
                    &[
                        Arg::P(b.idx_q.ptr),
                        Arg::P(self.idx_pool[ai].ptr),
                        Arg::P(b.scores.ptr),
                        Arg::I(b.smax as i32),
                        Arg::P(b.pos.get()),
                        Arg::I(kp as i32),
                        Arg::I(hp.idx_heads as i32),
                        Arg::I(id as i32),
                        Arg::F(1.0 / (id as f32).sqrt()),
                    ],
                );
                self.g.launch(
                    "qsa_select",
                    (t as u32, 1, 1),
                    (1024, 1, 1),
                    0,
                    &[
                        Arg::P(b.scores.ptr),
                        Arg::I(b.smax as i32),
                        Arg::P(b.pos.get()),
                        Arg::I(kp as i32),
                        Arg::I(n_top as i32),
                        Arg::P(b.sel.ptr),
                    ],
                );
                sel = b.sel.ptr;
            }
        }
        // on the tensor cores where the shapes fit (8 query heads per KV head, hd 256)
        let tc = nh == 8 * nkv && hd == 256 && std::env::var_os("QWEN4_NO_TC_ATTN").is_none();
        let mut args = vec![
            Arg::P(b.q.ptr),
            Arg::P(b.agate.ptr),
            Arg::P(self.kc[ai].ptr),
            Arg::P(self.vc[ai].ptr),
            Arg::I(self.kv.id()),
            Arg::P(b.pos.get()),
            Arg::P(sel),
            Arg::I(n_top as i32),
            Arg::I(kp as i32),
            Arg::P(b.o.ptr),
            Arg::I(nh as i32),
            Arg::I(nkv as i32),
        ];
        if tc {
            self.g.launch(
                "attn_prefill_tc",
                (nkv as u32, t as u32, 1),
                (128, 1, 1),
                0,
                &args,
            );
        } else {
            args.push(Arg::I(hd as i32));
            self.g.launch(
                "attn_prefill",
                (nh as u32, t as u32, 1),
                (hd as u32, 1, 1),
                (hd * 4) as u32,
                &args,
            );
        }
        self.mm(
            w("attn_output.weight"),
            b.o.ptr,
            nh * hd,
            b.out.ptr,
            n,
            t,
            false,
            true,
        );
    }

    fn moe_b(&self, il: usize, t: usize) {
        let m = self.m;
        let hp = &m.hp;
        let (n, k, ne) = (hp.n_embd, hp.n_used, hp.n_expert);
        let b = self.b();
        let w = |s: &str| self.wt(&format!("blk.{il}.{s}"));
        self.mm(
            w("ffn_gate_inp.weight"),
            b.x.ptr,
            n,
            b.small.ptr,
            ne,
            t,
            false,
            false,
        );
        self.mm(
            w("ffn_gate_inp_shexp.weight"),
            b.x.ptr,
            n,
            b.shg.ptr,
            1,
            t,
            false,
            false,
        );
        self.g.launch(
            "moe_route",
            (t as u32, 1, 1),
            (ne as u32, 1, 1),
            0,
            &[
                Arg::P(b.small.ptr),
                Arg::I(ne as i32),
                Arg::I(k as i32),
                Arg::P(b.ids.ptr),
                Arg::P(b.wts.ptr),
                Arg::P(b.shg.ptr),
                Arg::P(b.shg_out.ptr),
            ],
        );
        // keep the last tokens' choices for warming the cache once the prompt is done
        let wn = WARM.min(t);
        self.g.copy(
            b.warm_ids.ptr + (4 * il * WARM * k) as u64,
            b.ids.ptr + (4 * (t - wn) * k) as u64,
            4 * wn * k,
        );
        b.warm_n.set(wn);
        // group the (token, slot) pairs by expert, on the device: group u is expert u
        self.g.launch(
            "moe_group",
            (1, 1, 1),
            (1024, 1, 1),
            0,
            &[
                Arg::P(b.ids.ptr),
                Arg::I((t * k) as i32),
                Arg::I(ne as i32),
                Arg::P(b.uexp.ptr),
                Arg::P(b.off.ptr),
                Arg::P(b.list.ptr),
            ],
        );
        self.cpu_heat_prefill(il, b.off.ptr, t);
        let nu = ne;
        let gt = *m.wl(il, "ffn_gate_exps.weight");
        let dt = *m.wl(il, "ffn_down_exps.weight");
        let gate_bytes = gt.row_bytes() * gt.ne[1];
        let d = self.dev.as_ref().unwrap();
        if let Some(dr) = self.draft.as_ref().filter(|d| d.running.get()) {
            let job = self.cpu_batch();
            let jp = |at: usize| Arg::P(job.map_or(0, |j| j.dev + at as u64));
            self.g.launch(
                "draft_resolve",
                (1, 1, 1),
                (1024, 1, 1),
                0,
                &[
                    Arg::P(b.off.ptr),
                    Arg::P(b.list.ptr),
                    Arg::P(b.wts.ptr),
                    Arg::P(b.x.ptr),
                    Arg::I(n as i32),
                    Arg::I(t as i32),
                    Arg::I(k as i32),
                    Arg::I(il as i32),
                    Arg::I(ne as i32),
                    Arg::P(d.loc.ptr),
                    Arg::P(d.slot_ptr.ptr),
                    Arg::P(d.spot_ptr.ptr),
                    Arg::P(dr.fetch.ptr),
                    Arg::L(b.stage_stride as i64),
                    Arg::I(dr.n_fetch as i32),
                    Arg::P(dr.from.ptr),
                    Arg::P(b.ptrs.ptr),
                    Arg::I(gate_bytes as i32),
                    Arg::P(d.state.ptr),
                    jp(0),
                    Arg::I(dr.seq(il)),
                    Arg::I(job.map_or(0, |j| j.pairs) as i32),
                    Arg::I(job.map_or(0, |j| j.x_at) as i32),
                ],
            );
            if dr.n_fetch > 0 {
                self.g.launch(
                    "expert_fetch",
                    (64, dr.n_fetch as u32, 1),
                    (256, 1, 1),
                    0,
                    &[
                        Arg::P(dr.from.ptr),
                        Arg::P(dr.fetch.ptr),
                        Arg::L(b.stage_stride as i64),
                        Arg::I(d.eb_host[il] as i32),
                    ],
                );
            }
        } else {
            self.g.launch(
                "expert_resolve",
                (nu.div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                0,
                &[
                    Arg::P(b.uexp.ptr),
                    Arg::I(nu as i32),
                    Arg::I(il as i32),
                    Arg::I(ne as i32),
                    Arg::P(d.loc.ptr),
                    Arg::P(d.slot_ptr.ptr),
                    Arg::P(d.spot_ptr.ptr),
                    Arg::P(if b.staged.get() {
                        b.stage_ptr.ptr + (8 * il * ne) as u64
                    } else {
                        0
                    }),
                    Arg::P(b.ptrs.ptr),
                    Arg::I(gate_bytes as i32),
                ],
            );
        }
        // shared expert
        let nsh = w("ffn_gate_shexp.weight").n_out;
        self.mm(
            w("ffn_gate_shexp.weight"),
            b.x.ptr,
            n,
            b.eg,
            nsh,
            t,
            false,
            true,
        );
        self.mm(
            w("ffn_up_shexp.weight"),
            b.x.ptr,
            n,
            b.eu,
            nsh,
            t,
            false,
            false,
        );
        self.ew(
            "swiglu",
            t * nsh,
            &[
                Arg::P(b.eg),
                Arg::P(b.eu),
                Arg::P(b.eh),
                Arg::I((t * nsh) as i32),
                Arg::P(0),
            ],
        );
        self.mm(
            w("ffn_down_shexp.weight"),
            b.eh,
            nsh,
            b.sh.ptr,
            n,
            t,
            false,
            true,
        );
        let nff = gt.ne[1];
        let emm =
            |ty: Ty, rb: usize, ptrs: DevPtr, xdiv: usize, y: DevPtr, n_in: usize, n_out: usize| {
                let mma = b.mma && n_in.is_multiple_of(128);
                self.g.launch(
                    &if mma {
                        format!("mmq_moe_{}", ty_id(ty))
                    } else {
                        format!("moe_mm_{}", ty_id(ty))
                    },
                    if mma {
                        (n_out.div_ceil(128) as u32, nu as u32, 1)
                    } else {
                        (n_out.div_ceil(8) as u32, nu as u32, 1)
                    },
                    (if mma { 128 } else { 256 }, 1, 1),
                    0,
                    &[
                        Arg::P(ptrs),
                        Arg::I(rb as i32),
                        Arg::P(b.xq.ptr),
                        Arg::I(qrow(n_in) as i32),
                        Arg::P(b.list.ptr),
                        Arg::P(b.off.ptr),
                        Arg::I(xdiv as i32),
                        Arg::P(y),
                        Arg::I(n_out as i32),
                        Arg::I(n_in as i32),
                        Arg::I(n_out as i32),
                    ],
                );
            };
        self.quant(b.x.ptr, n, n, t);
        emm(gt.ty, gt.row_bytes(), b.ptrs.ptr, k, b.eg, n, nff);
        emm(
            gt.ty,
            gt.row_bytes(),
            b.ptrs.ptr + 8 * nu as u64,
            k,
            b.eu,
            n,
            nff,
        );
        self.ew(
            "swiglu",
            t * k * nff,
            &[
                Arg::P(b.eg),
                Arg::P(b.eu),
                Arg::P(b.eh),
                Arg::I((t * k * nff) as i32),
                Arg::P(0),
            ],
        );
        self.quant(b.eh, nff, nff, t * k);
        emm(
            dt.ty,
            dt.row_bytes(),
            b.ptrs.ptr + 16 * nu as u64,
            1,
            b.ey,
            nff,
            n,
        );
        self.ewt(
            "moe_combine",
            n,
            t,
            &[
                Arg::P(b.ey),
                Arg::P(b.wts.ptr),
                Arg::I(k as i32),
                Arg::P(b.sh.ptr),
                Arg::P(b.shg_out.ptr),
                Arg::P(b.out.ptr),
                Arg::I(n as i32),
            ],
        );
        let running = self.draft.as_ref().filter(|d| d.running.get());
        if let (Some(dr), Some(j), Some(c)) = (running, self.cpu_batch(), &self.cpu) {
            self.g.launch(
                "draft_wait",
                (1, 1, 1),
                (1, 1, 1),
                0,
                &[
                    Arg::P(j.dev),
                    Arg::I(dr.seq(il)),
                    Arg::P(dr.go.ptr),
                    Arg::P(c.jobs_dev + c.err_off as u64),
                    Arg::P(c.waited.ptr),
                ],
            );
            self.ewt(
                "draft_add",
                n,
                t,
                &[
                    Arg::P(dr.go.ptr),
                    Arg::P(j.dev + j.y_at as u64),
                    Arg::P(b.out.ptr),
                    Arg::I(n as i32),
                ],
            );
        }
    }
}
