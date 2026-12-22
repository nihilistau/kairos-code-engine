//! Qwen4 decode on the GPU, one token per step. Non-expert weights live on the GPU in their GGUF
//! formats; the routed experts are copied in on demand into a fixed set of VRAM slots (LRU). The
//! CPU does the token embedding row, the PLE hash and gather, and the QSA top-k.

use crate::cuda::{Arg, Buf, DevPtr, Gpu, Pinned};
use crate::gguf::{Tensor, Ty};
use crate::model::Model;
use std::collections::HashMap;

mod prefill;

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/qwen4.ptx"));

fn ty_id(t: Ty) -> &'static str {
    match t {
        Ty::F32 => "f32",
        Ty::Bf16 => "bf16",
        Ty::Q8_0 => "q8_0",
        Ty::Q4K => "q4_k",
        Ty::Q5K => "q5_k",
        Ty::Iq4Xs => "iq4_xs",
        _ => panic!("no GPU kernel for {t:?}"),
    }
}

/// A weight on the GPU.
struct W {
    buf: Buf,
    ty: Ty,
    n_in: usize,
    n_out: usize,
    rb: usize,
}

/// A vector's quantised copy, written by the kernel that makes the vector (see `quant_put` in qwen4.cu).
struct Xq {
    of: DevPtr,
    buf: Buf,
    /// the length last written; 0: the copy does not stand for the vector now
    n: std::cell::Cell<usize>,
}

/// What the host sends for a token, page-locked: the embedding row, the PLE rows, the position; and the
/// logits it gets back.
struct TokenIo {
    emb: Pinned,
    ple: Pinned,
    pos: Pinned,
    logits: Pinned,
}

/// The expert cache on the GPU (`expert_lookup`, `expert_swap` in qwen4.cu): every routed expert is
/// in a VRAM slot or a page-locked host spot, and a miss swaps the newcomer with the least recently
/// used slot's expert. The victim's write-back to host runs on the side stream.
struct DevCache {
    loc: Buf,
    slot_ptr: Buf,
    slot_key: Buf,
    slot_tick: Buf,
    /// size class per slot and per layer, and the stride of the per-class free-spot stacks
    slot_cls: Buf,
    lcls: Buf,
    cap: usize,
    spot_ptr: Buf,
    /// bytes per expert, per layer
    eb: Buf,
    eb_host: Vec<usize>,
    state: Buf,
    /// where `state` keeps the --cpu-experts words (the token counter, then moves)
    extra_at: usize,
    swap: Buf,
    tmp: Buf,
    /// recorded on the main stream once a layer's newcomers are in
    ev_in: crate::cuda::CuEvent,
    /// recorded on the side stream once a layer's write-back is done
    ev_wb: crate::cuda::CuEvent,
    /// host address of each spot
    spot_host: Vec<usize>,
    /// spots no expert uses (one per arena slot), as a stack per class (class c's at c * cap, its
    /// depth in state[3 + c]); and the eviction plan (spot, key) per arena slot
    free_spots: Buf,
    plan: Buf,
    _spots: Vec<Pinned>,
}

/// Expert slots lent from the part of the KV cache the context has not reached: row r is one slot in
/// each attention layer's K and V buffer, at byte `start[r]` of each. Rows below `retired` are back with
/// the KV cache; the rest hold experts. The slots of row r are `base + r * per_row ..`.
#[derive(Default)]
struct Lend {
    base: usize,
    per_row: usize,
    start: Vec<usize>,
    /// bytes per KV cell in one buffer
    stride: usize,
    retired: usize,
}

struct Slot {
    ptr: DevPtr,
    /// the size class of the experts it holds (see `Classes`; 0 without the device cache)
    cls: usize,
    key: Option<(usize, usize)>,
    used: u64,
}

#[derive(Default)]
pub struct Stats {
    pub hits: u64,
    pub misses: u64,
    /// seconds spent copying missed experts into staging (page faults included)
    pub copy_s: f64,
    /// seconds waiting on the GPU inside moe (router ids and the end-of-layer sync)
    pub wait_s: f64,
}

pub struct GpuModel<'m> {
    pub m: &'m Model,
    w: HashMap<String, W>,
    // state
    res: Buf,
    xn: Buf,
    lo: Buf,
    gate: Buf,
    x: Buf,
    out: Buf,
    big: Buf,   // qkvz / q_full scratch
    small: Buf, // ba, k, v, router logits
    y: Buf,
    o: Buf,
    q: Buf,
    agate: Buf,
    conv: Vec<Buf>,
    ssm: Vec<Buf>,
    /// how the KV cache stores its values
    kv: Kv,
    kc: Vec<Buf>,
    vc: Vec<Buf>,
    idx_raw: Vec<Buf>,
    idx_pool: Vec<Buf>,
    idx_q: Buf,
    idx_k: Buf,
    scores: Buf,
    cells: Buf,
    attn_scr: Buf,
    /// split decode attention: per head and split, the output then the running max and sum
    attn_part: Buf,
    ple_emb: Buf,
    ple_key: Buf,
    ple_val: Buf,
    ple_gated: Buf,
    ple_normed: Buf,
    ple_state: Buf,
    ids: Buf,
    wts: Buf,
    shg: Buf,
    shg_out: Buf,
    ptrs: Buf,
    eg: Buf,
    eu: Buf,
    eh: Buf,
    ey: Buf,
    sh: Buf,
    logits: Buf,
    /// the position of the token being run, read by the kernels (so a captured graph replays)
    pos_dev: Buf,
    /// x quantised for the Q8_0 matvecs, and which vector (and length) it holds
    xq: Buf,
    xq_src: std::cell::Cell<Option<DevPtr>>,
    xq_n: std::cell::Cell<usize>,
    /// quantised copies written by the kernels that make the vectors
    xqs: Vec<Xq>,
    graph: Option<crate::cuda::Graph>,
    use_graph: bool,
    io: TokenIo,
    /// a token was started without waiting for its logits, so `io` may still be read
    io_busy: bool,
    slots: Vec<Slot>,
    slot_chunks: Vec<Buf>,
    slot_of: HashMap<(usize, usize), usize>,
    staging: Vec<Pinned>,
    /// the trunk GGUF, read with positioned reads for expert misses and the start-up expert load:
    /// faster than faulting the mapping's pages in
    file: TrunkFile,
    /// with `--cpu-experts`: the CPU side of the missed experts (before `dev`, so its thread is gone
    /// before the host spots it reads are freed)
    cpu: Option<CpuMoe>,
    /// with `ram_experts`: the expert cache kept on the GPU
    dev: Option<DevCache>,
    tick: u64,
    pub stats: Stats,
    /// copies of the recurrent state (conv, ssm, PLE) at the end of `saved_tokens`
    snap: Vec<Buf>,
    pub saved_tokens: Vec<u32>,
    /// buffers for batched prefill (with the device expert cache)
    bat: Option<prefill::Bat>,
    /// with `--draft`: running drafted tokens in a batch and going back
    draft: Option<prefill::Draft>,
    /// the first `n_arena` expert slots are also the memory long prefills borrow (staging and
    /// residual streams): the experts in them are written back to host spots first
    n_arena: usize,
    lend: Lend,
    pub max_ctx: usize,
    pub tokens: Vec<u32>,
    /// (free, total) VRAM once the weights were loaded, before the context
    pub vram_after_weights: (usize, usize),
    /// declared last, so the context is destroyed after everything allocated in it
    pub g: Gpu,
}

impl<'m> GpuModel<'m> {
    /// `max_ctx` tokens of KV; `expert_mib` of VRAM for the expert cache (0: what is left, less 512 MiB).
    /// Fails, before allocating the context, when the context and a minimal expert cache would not fit
    /// in the VRAM left after the weights.
    pub fn new(
        m: &'m Model,
        max_ctx: usize,
        kv_type: Kv,
        expert_mib: usize,
        ram_experts: bool,
    ) -> Result<GpuModel<'m>, String> {
        let g = Gpu::new(PTX);
        let hp = &m.hp;
        let mut w = HashMap::new();
        for (name, t) in &m.t {
            if name.contains("_exps.")
                || name.starts_with("token_embd")
                || name.starts_with("per_layer_token_embd")
            {
                continue;
            }
            if name.starts_with(&format!("blk.{}.", hp.n_layer)) {
                continue; // the MTP block
            }
            w.insert(
                name.clone(),
                W {
                    buf: g.buf_from(t.data),
                    ty: t.ty,
                    n_in: t.ne[0],
                    n_out: t.ne[1],
                    rb: t.row_bytes(),
                },
            );
        }
        let expert_bytes_max = (0..hp.n_layer)
            .map(|il| {
                let rb = |n: &str| m.wl(il, n).row_bytes() * m.wl(il, n).ne[1];
                2 * rb("ffn_gate_exps.weight") + rb("ffn_down_exps.weight")
            })
            .max()
            .unwrap();
        let vram_after_weights = g.mem_info();
        fit(hp, max_ctx, kv_type, expert_bytes_max, vram_after_weights)?;
        let n = hp.n_embd;
        let hc = hp.hc;
        let f = |k: usize| g.alloc(k * 4);
        let ds = hp.d_state;
        let ch = 2 * ds * hp.n_group + ds * hp.dt_rank;
        let mut conv = vec![];
        let mut ssm = vec![];
        let mut kc = vec![];
        let mut vc = vec![];
        let mut idx_raw = vec![];
        let mut idx_pool = vec![];
        for il in 0..hp.n_layer {
            if hp.recurrent[il] {
                conv.push(f((hp.conv_k - 1) * ch));
                ssm.push(f(hp.dt_rank * ds * ds));
            } else {
                let kv = max_ctx * hp.n_head_kv * kv_type.row_bytes(hp.head_dim);
                kc.push(g.alloc(kv));
                vc.push(g.alloc(kv));
                idx_raw.push(f(IDX_RING * hp.idx_dim));
                idx_pool.push(f(max_ctx / hp.kpool.max(1) * hp.idx_dim + hp.idx_dim));
            }
        }
        let attn_n_max = if hp.kpool > 0 {
            (hp.top_k + hp.kpool).min(max_ctx)
        } else {
            max_ctx
        };
        let gate_rb = |il: usize| {
            m.wl(il, "ffn_gate_exps.weight").row_bytes() * m.wl(il, "ffn_gate_exps.weight").ne[1]
        };
        let down_rb = |il: usize| {
            m.wl(il, "ffn_down_exps.weight").row_bytes() * m.wl(il, "ffn_down_exps.weight").ne[1]
        };
        let expert_bytes = (0..hp.n_layer)
            .map(|il| 2 * gate_rb(il) + down_rb(il))
            .max()
            .unwrap();
        let ple_ch = hc * n;
        let mut gm = GpuModel {
            res: f(hc * n),
            xn: f(hc * n),
            lo: f(1024),
            gate: f(hc * n),
            x: f(n),
            out: f(n),
            big: f(16384),
            small: f(4096),
            y: f(ch),
            o: f(8192),
            q: f(hp.n_head * hp.head_dim),
            agate: f(hp.n_head * hp.head_dim),
            conv,
            ssm,
            kv: kv_type,
            kc,
            vc,
            idx_raw,
            idx_pool,
            idx_q: f(hp.idx_heads * hp.idx_dim.max(1)),
            idx_k: f(hp.idx_dim.max(1)),
            scores: f(max_ctx / hp.kpool.max(1) + 1),
            cells: g.alloc(attn_n_max * 4),
            attn_scr: f(hp.n_head * attn_n_max),
            attn_part: f(hp.n_head * attn_splits() * (hp.head_dim + 2)),
            ple_emb: f(4096),
            ple_key: f(ple_ch),
            ple_val: f(n),
            ple_gated: f(ple_ch),
            ple_normed: f(ple_ch),
            ple_state: f(((hp.ple_conv_k.max(1)) - 1) * hp.ple_ngram.max(1) * ple_ch + 1),
            ids: g.alloc(64),
            wts: f(16),
            shg: f(1),
            shg_out: f(1),
            ptrs: g.alloc(3 * 16 * 8),
            // the routed experts' gate and up outputs, one after the other
            eg: f(2 * hp.n_used * 1024),
            eu: f(hp.n_used * 1024),
            eh: f(hp.n_used * 1024),
            ey: f(hp.n_used * n),
            sh: f(n),
            logits: f(hp.n_vocab),
            pos_dev: g.alloc(4),
            xq: g.alloc(16384 + 16384 / 8),
            xq_src: Default::default(),
            xq_n: Default::default(),
            xqs: vec![],
            graph: None,
            // time stamps cannot go into a graph
            use_graph: std::env::var_os("QWEN4_NO_GRAPH").is_none()
                && std::env::var_os("QWEN4_KERNEL_TIMES").is_none(),
            io_busy: false,
            io: TokenIo {
                emb: g.pinned(4 * n),
                ple: g.pinned(4 * 4096),
                pos: g.pinned(4),
                logits: g.pinned(4 * hp.n_vocab),
            },
            slots: vec![],
            slot_chunks: vec![],
            slot_of: HashMap::new(),
            staging: (0..hp.n_used).map(|_| g.pinned(expert_bytes)).collect(),
            file: TrunkFile::open(&m.trunk.0),
            cpu: None,
            dev: None,
            tick: 0,
            stats: Stats::default(),
            snap: vec![],
            saved_tokens: vec![],
            vram_after_weights,
            bat: None,
            draft: None,
            n_arena: 0,
            lend: Lend::default(),
            max_ctx,
            tokens: vec![],
            m,
            g,
            w,
        };
        gm.xqs = [&gm.x, &gm.xn, &gm.lo, &gm.o, &gm.eh]
            .map(|v| Xq {
                of: v.ptr,
                buf: gm.g.alloc(v.bytes / 4 / 8 * 9),
                n: Default::default(),
            })
            .into();
        if ram_experts && std::env::var_os("QWEN4_NO_BATCH").is_none() {
            let tb = std::env::var("QWEN4_BATCH")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(256);
            let nff = m.wl(0, "ffn_gate_exps.weight").ne[1];
            let sb = std::env::var("QWEN4_SUPER")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(4096);
            // the arena, carved into expert slots like the rest of the cache
            let arena_bytes = prefill::Bat::arena_bytes(hp, tb, sb, expert_bytes);
            let n_arena = arena_bytes.div_ceil(expert_bytes);
            if let Some(arena) = gm.g.try_alloc(n_arena * expert_bytes) {
                gm.bat = Some(prefill::Bat::new(
                    &gm.g,
                    hp,
                    tb,
                    sb,
                    max_ctx,
                    nff,
                    expert_bytes,
                    arena.ptr,
                ));
                let lcls = Classes::new(m).lcls;
                for i in 0..n_arena {
                    gm.slots.push(Slot {
                        ptr: arena.ptr + (i * expert_bytes) as u64,
                        // the arena's slots are shared out over the classes like the layers are
                        cls: lcls[i % hp.n_layer],
                        key: None,
                        used: 0,
                    });
                }
                gm.slot_chunks.push(arena);
                gm.n_arena = n_arena;
            }
        }
        // room for one saved state, before the expert cache takes the rest
        gm.snap = gm
            .state_bufs()
            .iter()
            .map(|&(_, b)| gm.g.alloc(b))
            .collect();
        let draft = DRAFT.load(std::sync::atomic::Ordering::Relaxed);
        if draft > 0 {
            // a batch is the drafted tokens and the one they follow
            gm.draft = gm
                .bat
                .is_some()
                .then(|| prefill::Draft::new(&gm, draft + 1))
                .flatten();
            if gm.draft.is_none() {
                eprintln!("qwen4: --draft off: it needs batched prefill (--ram-experts) and VRAM");
            }
        }
        gm.g.sync();
        let (free, _) = gm.g.mem_info();
        let budget = if expert_mib > 0 {
            expert_mib << 20
        } else {
            free.saturating_sub(512 << 20)
        };
        if ram_experts {
            // each size class gets slots in proportion to its layers, so every layer can keep about
            // the same share of its experts in VRAM; the arena's slots count towards that
            let cl = Classes::new(m);
            let nc = cl.size.len();
            let mut have = vec![0usize; nc];
            for sl in &gm.slots {
                have[sl.cls] += 1;
            }
            let layer_bytes: usize = (0..nc).map(|c| cl.layers[c] * cl.size[c]).sum();
            let have_bytes: usize = (0..nc).map(|c| have[c] * cl.size[c]).sum();
            let x = (budget + have_bytes) as f64 / layer_bytes as f64;
            for (c, &h) in have.iter().enumerate() {
                let want = ((x * cl.layers[c] as f64) as usize).min(cl.layers[c] * hp.n_expert);
                gm.carve_slots(c, cl.size[c], want.saturating_sub(h));
            }
        } else {
            let n_slots = (budget / expert_bytes).max(hp.n_used);
            gm.carve_slots(0, expert_bytes, n_slots);
        }
        if gm.slots.len() < hp.n_used {
            return Err(format!(
                "no room for the expert cache: {} slots of {} needed",
                gm.slots.len(),
                hp.n_used
            ));
        }
        if ram_experts && std::env::var_os("QWEN4_NO_LEND").is_none() {
            gm.lend_kv_tail(expert_bytes);
        }
        if ram_experts {
            gm.dev = Some(match gm.build_dev_cache(expert_bytes) {
                Ok(d) => d,
                // the lent slots' spare host spots did not fit: start without them
                Err(e) if !gm.lend.start.is_empty() => {
                    eprintln!("qwen4: not lending the KV tail to the expert cache: {e}");
                    gm.slots.truncate(gm.lend.base);
                    gm.lend = Lend::default();
                    gm.build_dev_cache(expert_bytes)?
                }
                Err(e) => return Err(e),
            });
            let threads = CPU_EXPERTS.load(std::sync::atomic::Ordering::Relaxed);
            if threads > 0 {
                match gm.cpu_moe(threads) {
                    Ok(c) => gm.cpu = Some(c),
                    Err(e) => eprintln!("qwen4: --cpu-experts off: {e}"),
                }
            }
        }
        gm.reset();
        Ok(gm)
    }

    /// Lend the KV cache's tail (past the first `LEND_RESERVE` cells) to the expert cache: the KV memory
    /// a long context needs sits unused until the context gets there, and expert slots are what decode
    /// speed depends on. `lend_fit` takes rows back before the context reaches them.
    fn lend_kv_tail(&mut self, expert_bytes: usize) {
        let hp = &self.m.hp;
        let stride = hp.n_head_kv * self.kv.row_bytes(hp.head_dim);
        let start = (LEND_RESERVE.min(self.max_ctx) * stride).next_multiple_of(256);
        let bytes = self.max_ctx * stride;
        let rows = bytes.saturating_sub(start) / expert_bytes;
        if rows == 0 || self.kc.is_empty() {
            return;
        }
        let lcls = Classes::new(self.m).lcls;
        let bufs: Vec<DevPtr> = self
            .kc
            .iter()
            .zip(&self.vc)
            .flat_map(|(k, v)| [k.ptr, v.ptr])
            .collect();
        self.lend = Lend {
            base: self.slots.len(),
            per_row: bufs.len(),
            start: (0..rows).map(|r| start + r * expert_bytes).collect(),
            stride,
            retired: 0,
        };
        for r in 0..rows {
            for (b, &p) in bufs.iter().enumerate() {
                self.slots.push(Slot {
                    ptr: p + (start + r * expert_bytes) as u64,
                    // shared out over the classes like the layers are
                    cls: lcls[(r * bufs.len() + b) % hp.n_layer],
                    key: None,
                    used: 0,
                });
            }
        }
    }

    /// (lent slots holding experts, lent slots in all)
    pub fn lent_slots(&self) -> (usize, usize) {
        let l = &self.lend;
        (
            (l.start.len() - l.retired) * l.per_row,
            l.start.len() * l.per_row,
        )
    }

    /// Make the first `need` KV cells the KV cache's again: retire the lent rows they reach (their
    /// experts go to spare host spots). With `slack`, also lend back rows that start more than `slack`
    /// cells past `need`. Runs on the main stream, outside graph capture.
    fn lend_fit(&mut self, need: usize, slack: usize) {
        let l = &self.lend;
        if l.start.is_empty() {
            return;
        }
        let busy = |cells: usize| rows_reached(&l.start, l.stride, cells);
        let want = busy(need);
        let (have, per, base) = (l.retired, l.per_row, l.base);
        if want > have {
            self.empty_slots(base + have * per, (want - have) * per, true);
            self.lend.retired = want;
        } else if slack > 0 {
            let keep = busy(need + slack);
            if keep < have {
                let (j0, j1) = (base + keep * per, base + have * per);
                let cls: Vec<i32> = self.slots[j0..j1].iter().map(|s| s.cls as i32).collect();
                if let Some(d) = &self.dev {
                    self.g.upload(d.slot_cls.ptr + (4 * j0) as u64, &cls);
                }
                self.lend.retired = keep;
            }
        }
    }

    /// Empty slots j0 .. j0 + n, all on the GPU: their experts go to spare host spots. With `retire` the
    /// slots also leave their classes, so no miss fills them again.
    fn empty_slots(&self, j0: usize, n: usize, retire: bool) {
        let Some(d) = self.dev.as_ref() else {
            return;
        };
        if n == 0 {
            return;
        }
        self.cpu_moves_settle();
        self.g.launch(
            "arena_plan",
            (1, 1, 1),
            (1, 1, 1),
            0,
            &[
                Arg::I(j0 as i32),
                Arg::I(n as i32),
                Arg::P(d.slot_key.ptr),
                Arg::P(d.slot_tick.ptr),
                Arg::P(d.loc.ptr),
                Arg::P(d.free_spots.ptr),
                Arg::P(d.state.ptr),
                Arg::P(d.plan.ptr),
                Arg::P(d.lcls.ptr),
                Arg::I(self.m.hp.n_expert as i32),
                Arg::I(d.cap as i32),
                Arg::P(d.slot_cls.ptr),
                Arg::I(retire as i32),
            ],
        );
        self.g.launch(
            "arena_evict",
            (32, n as u32, 1),
            (256, 1, 1),
            0,
            &[
                Arg::P(d.plan.ptr),
                Arg::P(d.slot_ptr.ptr),
                Arg::P(d.spot_ptr.ptr),
                Arg::P(d.eb.ptr),
                Arg::I(self.m.hp.n_expert as i32),
                Arg::I(j0 as i32),
            ],
        );
    }

    /// Add n slots of `bytes` for class c, carved out of large allocations (thousands of separate ~2 MB
    /// ones fail early under WDDM); fewer if VRAM runs out.
    fn carve_slots(&mut self, c: usize, bytes: usize, n: usize) {
        let per_chunk = ((256usize << 20) / bytes).max(1);
        let mut left = n;
        while left > 0 {
            let k = left.min(per_chunk);
            let Some(buf) = self.g.try_alloc(k * bytes) else {
                break;
            };
            for i in 0..k {
                self.slots.push(Slot {
                    ptr: buf.ptr + (i * bytes) as u64,
                    cls: c,
                    key: None,
                    used: 0,
                });
            }
            self.slot_chunks.push(buf);
            left -= k;
        }
    }

    /// Place every routed expert: in each size class, the first ones (interleaved across the class's
    /// layers) in the class's VRAM slots, the rest in page-locked host spots of the class's size, all
    /// read from the model file. Each class also gets a spare spot per arena slot it owns, for that
    /// slot's expert while a prefill borrows the slot.
    fn build_dev_cache(&mut self, expert_bytes: usize) -> Result<DevCache, String> {
        use rayon::prelude::*;
        let m = self.m;
        let (nl, ne, k) = (m.hp.n_layer, m.hp.n_expert, m.hp.n_used);
        let cl = Classes::new(m);
        let nc = cl.size.len();
        assert!(
            cl.size.iter().all(|b| b % 16 == 0) && expert_bytes.is_multiple_of(16),
            "expert sizes must be multiples of 16 bytes"
        );
        let file = &self.file;
        let read = |il: usize, e: usize, dst: usize| {
            let buf = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, cl.eb[il]) };
            Self::read_expert(m, file, il, e, buf);
        };
        let mut loc = vec![0i32; nl * ne];
        let mut slot_key = vec![-1i32; self.slots.len()];
        let mut spots = vec![];
        let mut spot_host: Vec<usize> = vec![];
        let mut spot_dev: Vec<u64> = vec![];
        // a spare spot per slot that can be emptied: the arena's and the lent ones
        let lent = self.lend.base..self.lend.base + self.lend.start.len() * self.lend.per_row;
        let arena_of = |c: usize| {
            (0..self.n_arena)
                .chain(lent.clone())
                .filter(|&j| self.slots[j].cls == c)
                .count()
        };
        // and, for the background moves of --cpu-experts, one per move a token can make
        let moves = if CPU_EXPERTS.load(std::sync::atomic::Ordering::Relaxed) > 0 {
            k
        } else {
            0
        };
        let cap = (0..nc).map(arena_of).max().unwrap_or(0) + moves + 1;
        let mut free = vec![0i32; nc * cap];
        let mut depth = vec![0u32; nc];
        const BATCH: usize = 32;
        let mut bounce = self.g.pinned(BATCH * expert_bytes);
        let bb = bounce.as_mut_slice::<u8>().as_mut_ptr() as usize;
        for c in 0..nc {
            let sz = cl.size[c];
            let slots: Vec<usize> = (0..self.slots.len())
                .filter(|&s| self.slots[s].cls == c)
                .collect();
            // expert order: layer fastest, so every layer starts with some experts in VRAM
            let layers: Vec<usize> = (0..nl).filter(|&il| cl.lcls[il] == c).collect();
            let order: Vec<(usize, usize)> = (0..ne)
                .flat_map(|e| layers.iter().map(move |&il| (il, e)))
                .collect();
            let n_slots = slots.len().min(order.len());
            let n_home = order.len() - n_slots;
            let n_spots = n_home + arena_of(c) + moves;
            // host spots in 256 MiB page-locked pieces
            let first = spot_host.len();
            let per = ((256usize << 20) / sz).max(1);
            while spot_host.len() - first < n_spots {
                let n = per.min(n_spots - (spot_host.len() - first));
                let Some((p, d)) = self.g.try_pinned_mapped(n * sz) else {
                    return Err(format!(
                        "--ram-experts: could not page-lock the experts outside VRAM: {} MiB so \
                         far, {} MiB more wanted. A smaller context leaves more of them in VRAM.",
                        spots.iter().map(|p: &Pinned| p.bytes).sum::<usize>() >> 20,
                        ((n_spots - (spot_host.len() - first)) * sz) >> 20
                    ));
                };
                for i in 0..n {
                    spot_host.push(p.ptr as usize + i * sz);
                    spot_dev.push(d + (i * sz) as u64);
                }
                spots.push(p);
            }
            // VRAM: through a page-locked bounce buffer, a batch at a time
            for (b, chunk) in order[..n_slots].chunks(BATCH).enumerate() {
                chunk
                    .par_iter()
                    .enumerate()
                    .for_each(|(i, &(il, e))| read(il, e, bb + i * expert_bytes));
                for (i, &(il, e)) in chunk.iter().enumerate() {
                    let s = slots[b * BATCH + i];
                    self.g.upload(
                        self.slots[s].ptr,
                        &bounce.as_slice::<u8>()[i * expert_bytes..i * expert_bytes + sz],
                    );
                    loc[il * ne + e] = s as i32;
                    slot_key[s] = (il * ne + e) as i32;
                }
                self.g.sync();
            }
            // host spots: straight from the file
            let sh = &spot_host[first..];
            order[n_slots..]
                .par_iter()
                .enumerate()
                .for_each(|(h, &(il, e))| read(il, e, sh[h]));
            for (h, &(il, e)) in order[n_slots..].iter().enumerate() {
                loc[il * ne + e] = -((first + h) as i32 + 1);
            }
            for h in n_home..n_spots {
                free[c * cap + depth[c] as usize] = (first + h) as i32;
                depth[c] += 1;
            }
        }
        let slot_ptr: Vec<u64> = self.slots.iter().map(|s| s.ptr).collect();
        let slot_cls: Vec<i32> = self.slots.iter().map(|s| s.cls as i32).collect();
        let lcls: Vec<i32> = cl.lcls.iter().map(|&c| c as i32).collect();
        let ebi: Vec<i32> = cl.eb.iter().map(|&b| b as i32).collect();
        let mut state = vec![0u32; 3];
        state.extend(&depth);
        // then, for --cpu-experts: the token counter, background moves so far
        let extra_at = state.len();
        state.extend([0u32; 2]);
        let g = &self.g;
        let dc = DevCache {
            loc: g.buf_from(&loc),
            slot_ptr: g.buf_from(&slot_ptr),
            slot_key: g.buf_from(&slot_key),
            slot_tick: g.buf_from(&vec![0u32; self.slots.len()]),
            slot_cls: g.buf_from(&slot_cls),
            lcls: g.buf_from(&lcls),
            cap,
            spot_ptr: g.buf_from(&spot_dev),
            eb: g.buf_from(&ebi),
            eb_host: cl.eb.clone(),
            state: g.buf_from(&state),
            extra_at,
            swap: g.buf_from(&vec![0u64; 4 * k]),
            tmp: g.alloc(k * expert_bytes),
            ev_in: g.event(),
            ev_wb: g.event(),
            spot_host,
            free_spots: g.buf_from(&free),
            plan: g.alloc(2 * 4 * self.n_arena.max(lent.len()).max(1)),
            _spots: spots,
        };
        g.sync();
        Ok(dc)
    }

    /// Expert-cache hits and misses so far.
    pub fn hit_miss(&self) -> (u64, u64) {
        match &self.dev {
            Some(d) => {
                let st: Vec<u32> = self.g.download(d.state.ptr, 4);
                (st[1] as u64, st[2] as u64)
            }
            None => (self.stats.hits, self.stats.misses),
        }
    }

    /// With `--cpu-experts` on: experts moved into VRAM so far.
    pub fn cpu_moved(&self) -> Option<u64> {
        let d = self.dev.as_ref()?;
        if !self.cpu_on() {
            return None;
        }
        let st: Vec<u32> = self.g.download(d.state.ptr, d.extra_at + 2);
        Some(st[d.extra_at + 1] as u64)
    }

    /// QWEN4_KERNEL_TIMES: each kernel's launches and total ms since the last call.
    pub fn kernel_times(&self) -> Vec<(String, usize, f64)> {
        self.g.kernel_times()
    }

    /// Running totals for the log: expert misses, experts moved into VRAM in the background, seconds the
    /// CPU spent on experts, seconds the GPU waited for them (the last three with `--cpu-experts`).
    pub fn moe_counts(&self) -> [f64; 4] {
        let (busy, wait) = self.cpu_times().unwrap_or_default();
        let moved = self.cpu_moved().unwrap_or(0);
        [self.hit_miss().1 as f64, moved as f64, busy, wait]
    }

    /// QWEN4_CHECK_CACHE: read every expert back from where the cache says it is and compare it with the
    /// model file. Returns (experts in VRAM, in RAM, wrong ones).
    pub fn check_cache(&self) -> Option<(usize, usize, usize)> {
        use rayon::prelude::*;
        let d = self.dev.as_ref()?;
        self.cpu_moves_settle();
        let (m, file) = (self.m, &self.file);
        let (nl, ne) = (m.hp.n_layer, m.hp.n_expert);
        let loc: Vec<i32> = self.g.download(d.loc.ptr, nl * ne);
        let (eb, spots) = (&d.eb_host, &d.spot_host);
        let mut bad = 0;
        for keys in (0..nl * ne).collect::<Vec<_>>().chunks(64) {
            let got: Vec<Vec<u8>> = keys
                .iter()
                .map(|&key| match loc[key] {
                    l if l >= 0 => self
                        .g
                        .download(self.slots[l as usize].ptr, d.eb_host[key / ne]),
                    _ => vec![],
                })
                .collect();
            bad += keys
                .par_iter()
                .zip(&got)
                .filter(|&(&key, got)| {
                    let mut want = vec![0u8; eb[key / ne]];
                    Self::read_expert(m, file, key / ne, key % ne, &mut want);
                    if loc[key] >= 0 {
                        return *got != want;
                    }
                    // page-locked for the model's lifetime, and nothing is running
                    let at = spots[(-loc[key] - 1) as usize] as *const u8;
                    unsafe { std::slice::from_raw_parts(at, want.len()) != want }
                })
                .count();
        }
        let vram = loc.iter().filter(|&&l| l >= 0).count();
        Some((vram, nl * ne - vram, bad))
    }

    /// Expert e of layer il from the model file: gate, up, down.
    fn read_expert(m: &Model, file: &TrunkFile, il: usize, e: usize, buf: &mut [u8]) {
        let mut rest = buf;
        for p in [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ] {
            let t = m.wl(il, p);
            let bytes = t.row_bytes() * t.ne[1];
            let at = t.data.as_ptr() as usize - m.trunk.1 + e * bytes;
            let (b, r) = rest.split_at_mut(bytes);
            file.read(b, at as u64);
            rest = r;
        }
    }

    pub fn n_slots(&self) -> usize {
        self.slots.len()
    }

    /// The buffers that carry state from token to token and are not indexed by position (the KV
    /// cache and the pooled indexer keys are, so a shorter sequence just ignores what lies past its
    /// end; the raw indexer keys are a ring that later tokens overwrite).
    fn state_bufs(&self) -> Vec<(DevPtr, usize)> {
        self.conv
            .iter()
            .chain(&self.ssm)
            .chain(&self.idx_raw)
            .chain(std::iter::once(&self.ple_state))
            .map(|b| (b.ptr, b.bytes))
            .collect()
    }

    /// The state that has to be put back to forget the last few tokens: `state_bufs` without the raw
    /// indexer keys, whose ring still holds every key an earlier position needs.
    fn recur_bufs(&self) -> Vec<(DevPtr, usize)> {
        self.conv
            .iter()
            .chain(&self.ssm)
            .chain(std::iter::once(&self.ple_state))
            .map(|b| (b.ptr, b.bytes))
            .collect()
    }

    /// The recurrent state's bytes, for checks.
    pub fn recur_state(&self) -> Vec<u8> {
        self.recur_bufs()
            .into_iter()
            .flat_map(|(p, n)| self.g.download::<u8>(p, n))
            .collect()
    }

    /// Remember the state after the tokens run so far.
    pub fn save_state(&mut self) {
        for ((p, n), s) in self.state_bufs().into_iter().zip(&self.snap) {
            self.g.copy(s.ptr, p, n);
        }
        self.saved_tokens = self.tokens.clone();
    }

    /// Go back to the saved state.
    pub fn restore_state(&mut self) {
        for ((p, n), s) in self.state_bufs().into_iter().zip(&self.snap) {
            self.g.copy(p, s.ptr, n);
        }
        self.tokens = self.saved_tokens.clone();
    }

    /// The buffer ranges a slot file holds for `n` tokens, in file order: the saved recurrent state,
    /// then per attention layer the KV rows and pooled index keys of those tokens.
    fn slot_parts(&self, n: usize) -> Vec<(DevPtr, usize)> {
        let hp = &self.m.hp;
        let rows = n * hp.n_head_kv * self.kv.row_bytes(hp.head_dim);
        let pool = (n / hp.kpool.max(1) + 1) * hp.idx_dim * 4;
        let mut parts: Vec<(DevPtr, usize)> = self.snap.iter().map(|b| (b.ptr, b.bytes)).collect();
        for ai in 0..self.kc.len() {
            parts.push((self.kc[ai].ptr, rows));
            parts.push((self.vc[ai].ptr, rows));
            parts.push((self.idx_pool[ai].ptr, pool.min(self.idx_pool[ai].bytes)));
        }
        parts
    }

    fn slot_header(&self, n: usize) -> [u64; 6] {
        let hp = &self.m.hp;
        [
            hp.n_layer as u64,
            hp.n_embd as u64,
            hp.n_vocab as u64,
            self.kv.id() as u64,
            hp.head_dim as u64,
            n as u64,
        ]
    }

    /// Write the saved state (after `saved_tokens`) to a file; returns its size in bytes.
    pub fn save_slot(&mut self, path: &std::path::Path) -> Result<usize, String> {
        use std::io::Write;
        let n = self.saved_tokens.len();
        if n == 0 {
            return Err("nothing to save: no prompt has run".into());
        }
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let e = |e: std::io::Error| format!("{name}: {e}");
        let mut f = std::io::BufWriter::new(std::fs::File::create(path).map_err(e)?);
        let mut put = |b: &[u8]| f.write_all(b).map_err(e);
        put(SLOT_MAGIC)?;
        let mut total = SLOT_MAGIC.len();
        for v in self.slot_header(n) {
            put(&v.to_le_bytes())?;
            total += 8;
        }
        for t in &self.saved_tokens {
            put(&t.to_le_bytes())?;
            total += 4;
        }
        for (p, bytes) in self.slot_parts(n) {
            let data: Vec<u8> = self.g.download(p, bytes);
            put(&data)?;
            total += bytes;
        }
        f.flush().map_err(e)?;
        Ok(total)
    }

    /// Read a slot file into the saved state and make it current; returns the tokens restored.
    pub fn restore_slot(&mut self, path: &std::path::Path) -> Result<usize, String> {
        use std::io::Read;
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let e = |e: std::io::Error| format!("{name}: {e}");
        let mut f = std::io::BufReader::new(std::fs::File::open(path).map_err(e)?);
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).map_err(e)?;
        if &magic != SLOT_MAGIC {
            return Err("not a slot file".into());
        }
        let mut head = [0u64; 6];
        for v in head.iter_mut() {
            let mut b = [0u8; 8];
            f.read_exact(&mut b).map_err(e)?;
            *v = u64::from_le_bytes(b);
        }
        let n = head[5] as usize;
        if head != self.slot_header(n) {
            return Err("the slot was saved with another model or KV type".into());
        }
        if n + 1 >= self.max_ctx {
            return Err(format!(
                "the slot holds {n} tokens; the context is {}",
                self.max_ctx
            ));
        }
        let mut tb = vec![0u8; 4 * n];
        f.read_exact(&mut tb).map_err(e)?;
        let tokens: Vec<u32> = tb
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        // read everything before touching the device, so a short file changes nothing
        let mut data = vec![];
        for (p, bytes) in self.slot_parts(n) {
            let mut b = vec![0u8; bytes];
            f.read_exact(&mut b).map_err(e)?;
            data.push((p, b));
        }
        self.lend_fit(n, 0);
        for (p, b) in data {
            self.g.upload(p, &b);
        }
        self.saved_tokens = tokens;
        self.restore_state();
        self.g.sync();
        Ok(n)
    }

    /// Forget the saved state.
    pub fn erase_slot(&mut self) {
        self.saved_tokens.clear();
    }

    /// Forget the sequence: zero the recurrent and conv states.
    pub fn reset(&mut self) {
        for b in self.conv.iter().chain(&self.ssm) {
            self.g.zero(b.ptr, b.bytes);
        }
        self.g.zero(self.ple_state.ptr, self.ple_state.bytes);
        self.tokens.clear();
        self.lend_fit(self.saved_tokens.len(), LEND_SLACK);
        self.g.sync();
    }

    fn wt(&self, name: &str) -> &W {
        self.w
            .get(name)
            .unwrap_or_else(|| panic!("no GPU weight {name}"))
    }

    fn gemv(&self, name: &str, x: DevPtr, y: DevPtr, acc: bool) {
        let w = self.wt(name);
        self.gemv_w(w, x, y, acc);
    }

    /// Any kernel but a Q8_0 matvec: it may write the vector `xq` holds a quantised copy of.
    fn launch(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared: u32,
        args: &[Arg],
    ) {
        self.xq_src.set(None);
        self.g.launch(name, grid, block, shared, args);
    }

    /// For a kernel that writes vector v (n long): where to put its quantised copy (null: nowhere).
    fn xq_put(&self, v: DevPtr, n: usize) -> Arg {
        let q = self.xqs.iter().find(|q| q.of == v).unwrap();
        let fits = n.is_multiple_of(32) && n / 8 * 9 <= q.buf.bytes;
        q.n.set(if fits { n } else { 0 });
        Arg::P(if fits { q.buf.ptr } else { 0 })
    }

    /// Vector v was written without its quantised copy.
    fn xq_stale(&self, v: DevPtr) {
        self.xqs
            .iter()
            .filter(|q| q.of == v)
            .for_each(|q| q.n.set(0));
    }

    /// The quantised copy of x (n long) if the kernel that made x wrote one.
    fn xq_get(&self, x: DevPtr, n: usize) -> Option<DevPtr> {
        let q = self.xqs.iter().find(|q| q.of == x && q.n.get() == n)?;
        Some(q.buf.ptr)
    }

    /// Two or three matrices on the same x: one launch if they are alike, so that they overlap.
    fn gemvs(&self, x: DevPtr, ms: &[(&str, DevPtr)]) {
        let w: Vec<&W> = ms.iter().map(|(name, _)| self.wt(name)).collect();
        let alike = |o: &&W| (o.ty, o.n_in, o.rb) == (w[0].ty, w[0].n_in, w[0].rb);
        let xq = self.xq_get(x, w[0].n_in);
        let (name, x1) = match (w[0].ty, xq) {
            (Ty::F32, _) => ("gemv3_f32", x),
            (Ty::Bf16, _) => ("gemv3_bf16", x),
            (Ty::Q8_0, Some(xq)) => ("gemv3_q8_0_dp4a", xq),
            _ => ("", x),
        };
        if name.is_empty() || !w.iter().all(alike) {
            for (name, y) in ms {
                self.gemv(name, x, *y, false);
            }
            return;
        }
        let mut args = vec![Arg::I(w[0].rb as i32), Arg::P(x1), Arg::I(w[0].n_in as i32)];
        args.extend(
            w.iter()
                .zip(ms)
                .flat_map(|(w, (_, y))| [Arg::P(w.buf.ptr), Arg::P(*y), Arg::I(w.n_out as i32)]),
        );
        args.extend((w.len()..3).flat_map(|_| [Arg::P(0), Arg::P(0), Arg::I(0)]));
        let blocks: usize = w.iter().map(|w| w.n_out.div_ceil(8)).sum();
        self.launch(name, (blocks as u32, 1, 1), (256, 1, 1), 0, &args);
    }

    fn gemv_w(&self, w: &W, x: DevPtr, y: DevPtr, acc: bool) {
        let rows_per_block = 8;
        // Q8_0 weights: x quantised to int8 per 32 (as llama.cpp does) and dp4a, ~40% faster. The kernel
        // that made x usually wrote the copy; one made here is reused while nothing else has run since
        let made = self.xq_get(x, w.n_in).filter(|_| w.ty == Ty::Q8_0);
        let (name, x) = if let Some(xq) = made {
            ("gemv_q8_0_dp4a".to_string(), xq)
        } else if w.ty == Ty::Q8_0 {
            if self.xq_src.get() != Some(x) {
                self.g.launch(
                    "quant_x_q8",
                    ((w.n_in / 32).div_ceil(8) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &[Arg::P(x), Arg::P(self.xq.ptr), Arg::I(w.n_in as i32)],
                );
                self.xq_src.set(Some(x));
                self.xq_n.set(w.n_in);
            }
            assert_eq!(self.xq_n.get(), w.n_in, "quantised x of another length");
            ("gemv_q8_0_dp4a".to_string(), self.xq.ptr)
        } else {
            self.xq_src.set(None);
            (format!("gemv_{}", ty_id(w.ty)), x)
        };
        if self.xq_src.get() == Some(y) {
            self.xq_src.set(None);
        }
        self.g.launch(
            &name,
            (w.n_out.div_ceil(rows_per_block) as u32, 1, 1),
            (256, 1, 1),
            0,
            &[
                Arg::P(w.buf.ptr),
                Arg::I(w.rb as i32),
                Arg::P(x),
                Arg::P(y),
                Arg::I(w.n_in as i32),
                Arg::I(w.n_out as i32),
                Arg::I(acc as i32),
            ],
        );
    }

    fn rms_rows(&self, x: DevPtr, w: DevPtr, w_stride: usize, y: DevPtr, n: usize, groups: usize) {
        self.launch(
            "rms_norm_rows",
            (groups as u32, 1, 1),
            (512, 1, 1),
            0,
            &[
                Arg::P(x),
                Arg::P(w),
                Arg::I(w_stride as i32),
                Arg::P(y),
                Arg::I(n as i32),
                Arg::F(self.m.hp.eps),
                self.xq_put(y, n * groups),
            ],
        );
    }

    fn ew(&self, name: &str, n: usize, args: &[Arg]) {
        self.g
            .launch(name, (n.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, args);
    }

    /// hc mixer: res -> self.x (mixed), self.lo[n_lo..] holds the scatter logits.
    fn hc_mix(&self, pre: &str) -> usize {
        let hp = &self.m.hp;
        let (n, hc) = (hp.n_embd, hp.hc);
        self.rms_rows(
            self.res.ptr,
            self.wt(&format!("{pre}_norm.weight")).buf.ptr,
            n,
            self.xn.ptr,
            n,
            hc,
        );
        let di = self
            .w
            .get(&format!("{pre}_down_inject.weight"))
            .unwrap_or_else(|| self.wt(&format!("{pre}_down.weight")));
        let has_inject = self.w.contains_key(&format!("{pre}_down_inject.weight"));
        self.gemv_w(di, self.xn.ptr, self.lo.ptr, false);
        let n_lo = if has_inject { di.n_out - hc } else { di.n_out };
        let n_inj = di.n_out - n_lo;
        self.ew(
            "hc_lo",
            di.n_out,
            &[
                Arg::P(self.lo.ptr),
                Arg::I(n_lo as i32),
                Arg::I(n_inj as i32),
                Arg::I(hc as i32),
                self.xq_put(self.lo.ptr, n_lo),
            ],
        );
        self.gemv(
            &format!("{pre}_up.weight"),
            self.lo.ptr,
            self.gate.ptr,
            false,
        );
        self.ew(
            "hc_pre",
            n,
            &[
                Arg::P(self.xn.ptr),
                Arg::P(self.gate.ptr),
                Arg::P(self.x.ptr),
                Arg::I(n as i32),
                Arg::I(hc as i32),
                self.xq_put(self.x.ptr, n),
            ],
        );
        n_lo
    }

    fn hc_post(&self, n_lo: usize) {
        let hp = &self.m.hp;
        self.ew(
            "hc_post",
            hp.n_embd * hp.hc,
            &[
                Arg::P(self.res.ptr),
                Arg::P(self.out.ptr),
                Arg::P(self.lo.ptr + 4 * n_lo as u64),
                Arg::I(hp.n_embd as i32),
                Arg::I(hp.hc as i32),
                Arg::I(0),
            ],
        );
    }

    /// Run one token at position self.tokens.len(); returns its logits.
    pub fn step(&mut self, token: u32) -> Vec<f32> {
        self.step_inner(token, true).unwrap()
    }

    pub fn step_inner(&mut self, token: u32, want_logits: bool) -> Option<Vec<f32>> {
        let m = self.m;
        let hp = &m.hp;
        let pos = self.tokens.len();
        assert!(pos < self.max_ctx, "context full ({} tokens)", self.max_ctx);
        self.lend_fit(pos + 1, 0);
        self.tokens.push(token);
        self.cpu_check();
        self.cpu_wake();
        // the uploads below rewrite vectors a quantised copy may stand for
        self.xq_src.set(None);

        // inputs: the embedding row, the position, the PLE rows, from page-locked memory and not waited
        // for. The last token is done with that memory if its logits came back.
        if self.io_busy {
            self.g.sync();
        }
        self.io_busy = true;
        let emb = m.w("token_embd.weight");
        let rb = emb.row_bytes();
        crate::quant::dequant(
            emb.ty,
            &emb.data[token as usize * rb..(token as usize + 1) * rb],
            self.io.emb.as_mut_slice(),
        );
        self.io.pos.as_mut_slice::<i32>()[0] = pos as i32;
        self.xq_stale(self.x.ptr);
        self.send(self.x.ptr, &self.io.emb, 4 * hp.n_embd);
        self.send(self.pos_dev.ptr, &self.io.pos, 4);
        if hp.ple_layer.is_some() {
            self.ple_upload();
        }
        self.g.stamp("-");

        // With the expert cache on the GPU, a token is the same kernels with the same arguments every
        // time (the position and the QSA selection live on the device): record them once and replay.
        let graphable = self.dev.is_some() && self.use_graph;
        if graphable {
            if self.graph.is_none() {
                self.g.begin_capture();
                self.body();
                self.graph = Some(self.g.end_capture());
            }
            self.g.launch_graph(self.graph.as_ref().unwrap());
        } else {
            self.body();
        }
        self.start_moves();
        self.trace_routes();
        if !want_logits {
            self.cpu_moves_next();
        }
        if !want_logits {
            return None;
        }
        self.hc_mix("output_hc");
        self.gemv("output.weight", self.x.ptr, self.logits.ptr, false);
        // SAFETY: page-locked, of this size, and waited for before it is read
        unsafe {
            let to = self.io.logits.ptr as usize;
            self.g
                .download_pinned_on(self.g.stream, to, self.logits.ptr, 4 * hp.n_vocab);
        }
        self.g.sync();
        self.io_busy = false;
        let logits = self.io.logits.as_slice::<f32>()[..hp.n_vocab].to_vec();
        self.cpu_check();
        self.cpu_moves_next();
        Some(logits)
    }

    /// Every layer, from the embedding in self.x to the residual streams.
    fn body(&mut self) {
        let hp = &self.m.hp;
        let (n, hc) = (hp.n_embd, hp.hc);
        if self.cpu_on() {
            // a new token counter, so the CPU jobs of this token are told from the last one's
            let d = self.dev.as_ref().unwrap();
            self.launch(
                "tok_inc",
                (1, 1, 1),
                (1, 1, 1),
                0,
                &[Arg::P(d.state.ptr), Arg::I(d.extra_at as i32)],
            );
        }
        self.ew(
            "hc_init",
            n * hc,
            &[
                Arg::P(self.res.ptr),
                Arg::P(self.x.ptr),
                Arg::I(n as i32),
                Arg::I(hc as i32),
            ],
        );
        let mut ai = 0; // attention layer index
        let mut ri = 0; // recurrent layer index
        for il in 0..hp.n_layer {
            if Some(il) == hp.ple_layer {
                self.ple_block(il);
            }
            let n_lo = self.hc_mix(&format!("blk.{il}.hc_attn"));
            if hp.recurrent[il] {
                self.gdn(il, ri);
                ri += 1;
            } else {
                self.attn(il, ai);
                ai += 1;
            }
            self.hc_post(n_lo);
            let n_lo = self.hc_mix(&format!("blk.{il}.hc_ffn"));
            self.moe(il);
            self.hc_post(n_lo);
        }
    }

    fn ple_upload(&mut self) {
        let m = self.m;
        let hp = &m.hp;
        let pos = self.tokens.len() - 1;
        // rows for the newest token, from its own n-gram window
        let lo = pos.saturating_sub(hp.ple_ngram - 1);
        let window = &self.tokens[lo..=pos];
        let rows = m.ple_rows(window);
        let n_heads = (hp.ple_ngram - 1) * hp.ple_per_gram;
        let rows = &rows[(window.len() - 1) * n_heads..];
        let len = n_heads * hp.ple_dim;
        m.ple_embed(rows, &mut self.io.ple.as_mut_slice()[..len]);
        self.send(self.ple_emb.ptr, &self.io.ple, 4 * len);
    }

    /// Queue a copy of page-locked token input; the memory must stay as it is until the copy has run.
    fn send(&self, dst: DevPtr, src: &Pinned, bytes: usize) {
        assert!(bytes <= src.bytes);
        // SAFETY: src is page-locked and lives as long as the model; `io_busy` keeps it unchanged
        unsafe {
            self.g
                .upload_pinned_on(self.g.stream, dst, src.ptr as usize, bytes)
        };
    }

    fn ple_block(&self, il: usize) {
        let hp = &self.m.hp;
        let (n, hc) = (hp.n_embd, hp.hc);
        let b = |s: &str| format!("blk.{il}.{s}");
        self.gemv(
            &b("ple_key.weight"),
            self.ple_emb.ptr,
            self.ple_key.ptr,
            false,
        );
        self.gemv(
            &b("ple_value.weight"),
            self.ple_emb.ptr,
            self.ple_val.ptr,
            false,
        );
        self.launch(
            "ple_gate",
            (hc as u32, 1, 1),
            (1024, 1, 1),
            0,
            &[
                Arg::P(self.ple_key.ptr),
                Arg::P(self.res.ptr),
                Arg::P(self.wt(&b("ple_norm_key.weight")).buf.ptr),
                Arg::P(self.wt(&b("ple_norm_query.weight")).buf.ptr),
                Arg::P(self.ple_val.ptr),
                Arg::P(self.wt(&b("ple_norm_conv.weight")).buf.ptr),
                Arg::P(self.ple_gated.ptr),
                Arg::P(self.ple_normed.ptr),
                Arg::I(n as i32),
                Arg::F(hp.eps),
            ],
        );
        self.ew(
            "ple_conv",
            n * hc,
            &[
                Arg::P(self.res.ptr),
                Arg::P(self.ple_gated.ptr),
                Arg::P(self.ple_normed.ptr),
                Arg::P(self.ple_state.ptr),
                Arg::P(self.wt(&b("ple_conv1d.weight")).buf.ptr),
                Arg::I((n * hc) as i32),
                Arg::I(hp.ple_conv_k as i32),
                Arg::I(hp.ple_ngram as i32),
            ],
        );
    }

    fn gdn(&self, il: usize, ri: usize) {
        let hp = &self.m.hp;
        let ds = hp.d_state;
        let (nk, nv) = (hp.n_group, hp.dt_rank);
        let ch = 2 * ds * nk + ds * nv;
        let b = |s: &str| format!("blk.{il}.{s}");
        self.gemvs(
            self.x.ptr,
            &[
                (&b("attn_qkv_gate.weight"), self.big.ptr),
                (&b("ssm_beta_alpha.weight"), self.small.ptr),
            ],
        );
        self.ew(
            "gdn_conv",
            ch,
            &[
                Arg::P(self.big.ptr),
                Arg::P(self.conv[ri].ptr),
                Arg::P(self.wt(&b("ssm_conv1d.weight")).buf.ptr),
                Arg::P(self.y.ptr),
                Arg::I(ch as i32),
                Arg::I(hp.conv_k as i32),
            ],
        );
        self.launch(
            "l2_norm_rows",
            ((2 * nk) as u32, 1, 1),
            (ds as u32, 1, 1),
            0,
            &[
                Arg::P(self.y.ptr),
                Arg::I(ds as i32),
                Arg::I(0),
                Arg::F(hp.eps),
            ],
        );
        self.launch(
            "gdn_step",
            (nv as u32, 1, 1),
            (ds as u32, 1, 1),
            (2 * ds * 4) as u32,
            &[
                Arg::P(self.y.ptr),
                Arg::P(self.small.ptr),
                Arg::P(self.wt(&b("ssm_dt.bias")).buf.ptr),
                Arg::P(self.wt(&b("ssm_a")).buf.ptr),
                Arg::P(self.ssm[ri].ptr),
                Arg::P(self.big.ptr + 4 * ch as u64),
                Arg::P(self.wt(&b("ssm_norm.weight")).buf.ptr),
                Arg::P(self.o.ptr),
                Arg::I(ds as i32),
                Arg::I(nk as i32),
                Arg::I(nv as i32),
                Arg::F(hp.eps),
                self.xq_put(self.o.ptr, ds * nv),
            ],
        );
        self.gemv(&b("ssm_out.weight"), self.o.ptr, self.out.ptr, false);
    }

    fn attn(&self, il: usize, ai: usize) {
        let hp = &self.m.hp;
        let (nh, nkv, hd) = (hp.n_head, hp.n_head_kv, hp.head_dim);
        let b = |s: &str| format!("blk.{il}.{s}");
        let kbuf = self.small.ptr;
        let vbuf = self.small.ptr + 4 * (nkv * hd) as u64;
        self.gemvs(
            self.x.ptr,
            &[
                (&b("attn_q.weight"), self.big.ptr),
                (&b("attn_k.weight"), kbuf),
                (&b("attn_v.weight"), vbuf),
            ],
        );
        self.launch(
            "attn_prep",
            ((nh + nkv) as u32, 1, 1),
            (hd as u32, 1, 1),
            0,
            &[
                Arg::P(self.big.ptr),
                Arg::P(kbuf),
                Arg::P(vbuf),
                Arg::P(self.wt(&b("attn_q_norm.weight")).buf.ptr),
                Arg::P(self.wt(&b("attn_k_norm.weight")).buf.ptr),
                Arg::P(self.q.ptr),
                Arg::P(self.agate.ptr),
                Arg::P(self.kc[ai].ptr),
                Arg::P(self.vc[ai].ptr),
                Arg::I(self.kv.id()),
                Arg::I(nh as i32),
                Arg::I(nkv as i32),
                Arg::I(hd as i32),
                Arg::I(hp.n_rot as i32),
                Arg::P(self.pos_dev.ptr),
                Arg::F(hp.rope_base),
                Arg::F(hp.eps),
            ],
        );
        // QSA: the indexer keys are kept from the first token; selection starts once a token's
        // visible blocks outnumber the budget
        if hp.kpool > 0 {
            let id = hp.idx_dim;
            self.gemvs(
                self.x.ptr,
                &[
                    (&b("indexer.k_proj.weight"), self.idx_k.ptr),
                    (&b("indexer.q_proj.weight"), self.idx_q.ptr),
                ],
            );
            self.launch(
                "qsa_prep",
                (1, 1, 1),
                (id as u32, 1, 1),
                0,
                &[
                    Arg::P(self.idx_k.ptr),
                    Arg::P(self.idx_raw[ai].ptr),
                    Arg::P(self.idx_pool[ai].ptr),
                    Arg::P(self.wt(&b("indexer.k_norm.weight")).buf.ptr),
                    Arg::P(self.idx_q.ptr),
                    Arg::P(self.wt(&b("indexer.q_norm.weight")).buf.ptr),
                    Arg::I(hp.idx_heads as i32),
                    Arg::I(id as i32),
                    Arg::I(hp.kpool as i32),
                    Arg::P(self.pos_dev.ptr),
                    Arg::I(hp.n_rot as i32),
                    Arg::F(hp.rope_base),
                    Arg::F(hp.eps),
                    Arg::I(0),
                    Arg::I(IDX_RING as i32),
                ],
            );
            // score the pooled blocks and pick the top ones, on the device; both return at once
            // while every block fits the budget
            let kp = hp.kpool;
            let smax = self.scores.bytes / 4;
            self.launch(
                "qsa_score_rows",
                ((smax * 32).div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                0,
                &[
                    Arg::P(self.idx_q.ptr),
                    Arg::P(self.idx_pool[ai].ptr),
                    Arg::P(self.scores.ptr),
                    Arg::I(smax as i32),
                    Arg::P(self.pos_dev.ptr),
                    Arg::I(kp as i32),
                    Arg::I(hp.idx_heads as i32),
                    Arg::I(id as i32),
                    Arg::F(1.0 / (id as f32).sqrt()),
                ],
            );
            self.launch(
                "qsa_select",
                (1, 1, 1),
                (1024, 1, 1),
                0,
                &[
                    Arg::P(self.scores.ptr),
                    Arg::I(smax as i32),
                    Arg::P(self.pos_dev.ptr),
                    Arg::I(kp as i32),
                    Arg::I((hp.top_k / kp) as i32),
                    Arg::P(self.cells.ptr),
                ],
            );
        }
        // the scratch holds every cell up to max_ctx, or with QSA the budget and one more block
        let n_max = self.attn_scr.bytes / 4 / nh;
        let sp = attn_splits();
        self.launch(
            "attn_split",
            (nh as u32, sp as u32, 1),
            (hd as u32, 1, 1),
            (hd * 4) as u32,
            &[
                Arg::P(self.q.ptr),
                Arg::P(self.kc[ai].ptr),
                Arg::P(self.vc[ai].ptr),
                Arg::I(self.kv.id()),
                Arg::P(self.cells.ptr),
                Arg::I(hp.top_k.checked_div(hp.kpool).unwrap_or(0) as i32),
                Arg::I(hp.kpool as i32),
                Arg::P(self.pos_dev.ptr),
                Arg::P(self.attn_scr.ptr),
                Arg::I(n_max as i32),
                Arg::P(self.attn_part.ptr),
                Arg::I(nh as i32),
                Arg::I(nkv as i32),
                Arg::I(hd as i32),
            ],
        );
        self.launch(
            "attn_combine",
            (nh as u32, 1, 1),
            (hd as u32, 1, 1),
            0,
            &[
                Arg::P(self.attn_part.ptr),
                Arg::I(sp as i32),
                Arg::P(self.agate.ptr),
                Arg::P(self.o.ptr),
                Arg::I(hd as i32),
                self.xq_put(self.o.ptr, nh * hd),
            ],
        );
        self.gemv(&b("attn_output.weight"), self.o.ptr, self.out.ptr, false);
    }

    /// Bring the k experts of layer il named by `ids` (on the device) into VRAM slots, LRU victims going
    /// back to host memory on the side stream. `after_prev`: wait for the previous call's write-back
    /// (it used tmp and the host spots this one may swap); `join`: bring that write-back into the main
    /// stream at the end (a captured graph has to end with the side stream joined back).
    fn cache_in(&self, il: usize, ids: DevPtr, after_prev: bool, join: bool) {
        let m = self.m;
        let hp = &m.hp;
        let k = hp.n_used;
        let d = self.dev.as_ref().unwrap();
        let gt = *m.wl(il, "ffn_gate_exps.weight");
        let gate_bytes = gt.row_bytes() * gt.ne[1];
        if after_prev {
            self.g.wait(self.g.stream, d.ev_wb);
        }
        self.launch(
            "expert_lookup",
            (1, 1, 1),
            (1024, 1, 1),
            0,
            &[
                Arg::P(ids),
                Arg::I(k as i32),
                Arg::I(il as i32),
                Arg::I(hp.n_expert as i32),
                Arg::P(d.loc.ptr),
                Arg::P(d.slot_ptr.ptr),
                Arg::P(d.slot_key.ptr),
                Arg::P(d.slot_tick.ptr),
                Arg::I(self.slots.len() as i32),
                Arg::P(d.spot_ptr.ptr),
                Arg::P(d.eb.ptr),
                Arg::P(d.state.ptr),
                Arg::P(d.swap.ptr),
                Arg::P(self.ptrs.ptr),
                Arg::I(gate_bytes as i32),
                Arg::P(d.free_spots.ptr),
                Arg::P(d.slot_cls.ptr),
                Arg::P(d.lcls.ptr),
                Arg::I(d.cap as i32),
            ],
        );
        let stride = (d.tmp.bytes / k) as i64;
        let swap = |s, phase| {
            self.g.launch_on(
                s,
                "expert_swap",
                (128, k as u32, 1),
                (256, 1, 1),
                0,
                &[
                    Arg::P(d.swap.ptr),
                    Arg::P(d.tmp.ptr),
                    Arg::L(stride),
                    Arg::I(phase),
                ],
            );
        };
        // QWEN4_NO_SWAP (measurement only, wrong output): the cache bookkeeping runs but no expert
        // is copied, which bounds what hiding the miss copies could gain
        let copy = std::env::var_os("QWEN4_NO_SWAP").is_none();
        if copy {
            swap(self.g.stream, 0);
            swap(self.g.stream, 1);
        }
        self.g.record(d.ev_in, self.g.stream);
        self.g.wait(self.g.side, d.ev_in);
        if copy {
            swap(self.g.side, 2);
        }
        self.g.record(d.ev_wb, self.g.side);
        if join {
            self.g.wait(self.g.stream, d.ev_wb);
        }
    }

    /// The slot for expert e of layer il, and whether it has to be filled (a miss).
    fn expert_slot(&mut self, il: usize, e: usize) -> (DevPtr, bool) {
        self.tick += 1;
        if let Some(&s) = self.slot_of.get(&(il, e)) {
            self.slots[s].used = self.tick;
            self.stats.hits += 1;
            return (self.slots[s].ptr, false);
        }
        self.stats.misses += 1;
        // least recently used slot; the experts of this layer were all touched later, so it is
        // never one of them
        let s = (0..self.slots.len())
            .min_by_key(|i| self.slots[*i].used)
            .unwrap();
        if let Some(old) = self.slots[s].key.take() {
            self.slot_of.remove(&old);
        }
        self.slots[s].key = Some((il, e));
        self.slots[s].used = self.tick;
        self.slot_of.insert((il, e), s);
        (self.slots[s].ptr, true)
    }

    /// Copy the missed experts (staging index, expert, slot) of layer il in, the host copies in parallel.
    fn fill_slots(&mut self, il: usize, misses: &[(usize, usize, DevPtr)]) {
        use rayon::prelude::*;
        let m = self.m;
        let parts = [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ];
        let t0 = std::time::Instant::now();
        // a layer usually misses one or two experts: split the reads into pieces so every core
        // helps (one thread copies out of the file cache at only ~3 GB/s)
        const PIECE: usize = 128 << 10;
        let mut pieces = vec![]; // (staging address, file offset, bytes)
        let mut sizes = vec![0usize; self.staging.len()];
        for &(j, e, _) in misses {
            let base = self.staging[j].ptr as usize;
            let mut off = 0;
            for p in parts {
                let t = m.wl(il, p);
                let bytes = t.row_bytes() * t.ne[1];
                let at = t.data.as_ptr() as usize - m.trunk.1 + e * bytes;
                for c in (0..bytes).step_by(PIECE) {
                    pieces.push((base + off + c, (at + c) as u64, PIECE.min(bytes - c)));
                }
                off += bytes;
            }
            sizes[j] = off;
        }
        let file = &self.file;
        pieces.par_iter().for_each(|&(dst, at, n)| {
            // the pieces are disjoint ranges of the staging buffers
            let buf = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, n) };
            file.read(buf, at);
        });
        self.stats.copy_s += t0.elapsed().as_secs_f64();
        for &(j, _, dst) in misses {
            self.g
                .upload(dst, &self.staging[j].as_slice::<u8>()[..sizes[j]]);
        }
    }

    /// Set up `--cpu-experts` on `threads` CPU threads (the device expert cache must exist).
    fn cpu_moe(&mut self, threads: usize) -> Result<CpuMoe, String> {
        let m = self.m;
        let hp = &m.hp;
        let (nl, n) = (hp.n_layer, hp.n_embd);
        let d = self.dev.as_ref().ok_or("needs --ram-experts")?;
        let env = |k: &str, def: usize| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(def)
        };
        let moves = env("QWEN4_MOVES", 8).min(hp.n_used);
        let margin = env("QWEN4_MOVE_MARGIN", 1) as u32;
        let fade = env("QWEN4_MOVE_FADE", 8).clamp(1, 30) as i32;
        let mut layers = vec![];
        let mut nff = 0;
        for il in 0..nl {
            let gt = *m.wl(il, "ffn_gate_exps.weight");
            let ut = *m.wl(il, "ffn_up_exps.weight");
            let dt = *m.wl(il, "ffn_down_exps.weight");
            for t in [&gt, &ut, &dt] {
                if !crate::cpu_moe::supported(t.ty) {
                    return Err(format!("layer {il}: no CPU kernel for {:?}", t.ty));
                }
            }
            if ut.ty != gt.ty {
                return Err(format!("layer {il}: gate and up types differ"));
            }
            if !n.is_multiple_of(256) || !gt.ne[1].is_multiple_of(256) {
                return Err("sizes are not multiples of 256".into());
            }
            nff = gt.ne[1];
            layers.push((gt.ty, dt.ty, gt.row_bytes() * gt.ne[1]));
        }
        let stride = (JOB_X + 8 * n).next_multiple_of(256);
        let err_off = nl * stride;
        let (jobs, jobs_dev) = self
            .g
            .try_pinned_mapped(err_off + 256)
            .ok_or("could not page-lock the job memory")?;
        unsafe { std::ptr::write_bytes(jobs.ptr, 0, err_off + 256) };
        let mail_bytes = 4 * (1 + PLAN * moves);
        let (mail, mail_dev) = self
            .g
            .try_pinned_mapped(mail_bytes)
            .ok_or("could not page-lock the move list")?;
        unsafe { std::ptr::write_bytes(mail.ptr, 0, mail_bytes) };
        let batch = match &self.draft {
            Some(d) => {
                let pairs = d.max * hp.n_used;
                let x_at = (4 * (DJ_PAIR + 2 * pairs)).next_multiple_of(256);
                let y_at = x_at + 4 * d.max * n;
                let (mem, dev) = self
                    .g
                    .try_pinned_mapped(y_at + 4 * d.max * n)
                    .ok_or("could not page-lock the drafted batches' job memory")?;
                unsafe { std::ptr::write_bytes(mem.ptr, 0, mem.bytes) };
                Some(BatchJob {
                    mem,
                    dev,
                    pairs,
                    x_at,
                    y_at,
                })
            }
            None => None,
        };
        let quit = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let busy = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let disp = Disp {
            base: jobs.ptr as usize,
            stride,
            nl,
            n,
            nff,
            layers,
            spot_host: d.spot_host.clone(),
            threads,
            batch: batch
                .as_ref()
                .map(|b| (b.mem.ptr as usize, b.pairs, b.x_at, b.y_at)),
            quit: quit.clone(),
            busy: busy.clone(),
        };
        let thread = std::thread::Builder::new()
            .name("cpu-experts".into())
            .spawn(move || cpu_dispatch(disp))
            .map_err(|e| e.to_string())?;
        eprintln!(
            "qwen4: missed experts on {threads} CPU threads, up to {moves} hot ones moved into VRAM \
             per token"
        );
        Ok(CpuMoe {
            batch,
            jobs,
            jobs_dev,
            stride,
            err_off,
            ev_in: self.g.event(),
            ev_out: self.g.event(),
            step: std::cell::Cell::new(Moves::Idle),
            seq: std::cell::Cell::new(0),
            mail,
            mail_dev,
            moves,
            margin,
            fade,
            plan: self.g.buf_from(&vec![-1i32; PLAN * moves.max(1)]),
            heat: self.g.buf_from(&vec![0u32; nl * hp.n_expert]),
            waited: self.g.buf_from(&[0u64]),
            busy,
            routes: std::env::var("QWEN4_ROUTES").ok().map(|p| Routes {
                f: std::io::BufWriter::new(std::fs::File::create(p).expect("QWEN4_ROUTES")),
                heat: vec![0; nl * hp.n_expert],
                len: 0,
            }),
            on: true,
            quit,
            thread: Some(thread),
        })
    }

    /// The CPU thread may have parked since the last token.
    fn cpu_wake(&self) {
        if let Some(t) = self.cpu.as_ref().and_then(|c| c.thread.as_ref()) {
            t.thread().unpark();
        }
    }

    /// The job memory drafted batches post their missing experts to, while the CPU takes them.
    fn cpu_batch(&self) -> Option<&BatchJob> {
        self.cpu
            .as_ref()
            .filter(|c| c.on)
            .and_then(|c| c.batch.as_ref())
    }

    fn cpu_on(&self) -> bool {
        self.cpu.as_ref().is_some_and(|c| c.on)
    }

    /// After a token: if a layer gave up waiting for the CPU, its experts counted as zero, so go
    /// back to copying misses over PCIe from the next token on.
    fn cpu_check(&mut self) {
        let Some(c) = self.cpu.as_mut() else { return };
        if !c.on {
            return;
        }
        let err = unsafe { std::ptr::read_volatile(c.jobs.ptr.add(c.err_off) as *const u32) };
        if err != 0 {
            eprintln!(
                "qwen4: the CPU did not answer layer {} in time; --cpu-experts off",
                (err & 0xff) as i32 - 1
            );
            c.on = false;
            self.graph = None;
            // from here on misses are copied in, which changes the cache as well
            self.cpu_moves_settle();
        }
    }

    /// (CPU busy, GPU waiting for it) in seconds so far, with `--cpu-experts` on.
    pub fn cpu_times(&self) -> Option<(f64, f64)> {
        let c = self.cpu.as_ref().filter(|c| c.on)?;
        let w: Vec<u64> = self.g.download(c.waited.ptr, 1);
        let b = c.busy.load(std::sync::atomic::Ordering::Relaxed);
        Some((b as f64 * 1e-9, w[0] as f64 * 1e-9))
    }

    /// QWEN4_ROUTES=file (use with QWEN4_MOVES=0): append the experts this token used, to try
    /// placement rules offline. Records of i32: -1 then every expert's location (>= 0: in VRAM), when a
    /// decode starts; else a count and that many keys (layer * experts + expert).
    fn trace_routes(&mut self) {
        use std::io::Write;
        let Some(mut r) = self.cpu.as_mut().and_then(|c| c.routes.take()) else {
            return;
        };
        let n = r.heat.len();
        let c = self.cpu.as_ref().unwrap();
        let heat: Vec<u32> = self.g.download(c.heat.ptr, n);
        let mut put = |v: &[i32]| {
            for x in v {
                r.f.write_all(&x.to_le_bytes()).expect("QWEN4_ROUTES");
            }
        };
        if self.tokens.len() != r.len + 1 {
            let loc: Vec<i32> = self.g.download(self.dev.as_ref().unwrap().loc.ptr, n);
            put(&[-1]);
            put(&loc);
        }
        let keys: Vec<i32> = (0..n)
            .filter(|&i| heat[i] != r.heat[i])
            .map(|i| i as i32)
            .collect();
        put(&[keys.len() as i32]);
        put(&keys);
        r.f.flush().expect("QWEN4_ROUTES");
        r.heat = heat;
        r.len = self.tokens.len();
        self.cpu.as_mut().unwrap().routes = Some(r);
    }

    /// --cpu-experts, once a token is done: if the last background moves have arrived put them in place,
    /// and pick the next ones. Never waits.
    fn cpu_moves_next(&self) {
        let Some(c) = self.cpu.as_ref().filter(|c| c.on && c.moves > 0) else {
            return;
        };
        match c.step.get() {
            Moves::Flying if self.g.event_done(c.ev_in) && self.g.event_done(c.ev_out) => {
                self.cpu_moves_land();
            }
            Moves::Idle => {}
            _ => return,
        }
        let hp = &self.m.hp;
        let d = self.dev.as_ref().unwrap();
        c.seq.set(c.seq.get() + 1);
        self.launch(
            "expert_plan",
            (1, 1, 1),
            (1024, 1, 1),
            0,
            &[
                Arg::P(c.heat.ptr),
                Arg::P(d.loc.ptr),
                Arg::P(d.slot_key.ptr),
                Arg::P(d.slot_cls.ptr),
                Arg::I(self.slots.len() as i32),
                Arg::P(d.lcls.ptr),
                Arg::I(hp.n_expert as i32),
                Arg::I((hp.n_layer * hp.n_expert) as i32),
                Arg::P(d.state.ptr),
                Arg::P(d.free_spots.ptr),
                Arg::I(d.cap as i32),
                Arg::P(c.plan.ptr),
                Arg::I(c.moves as i32),
                Arg::I((c.margin * HEAT_ONE) as i32),
                Arg::I(c.fade),
                Arg::P(c.mail_dev),
                Arg::I(c.seq.get()),
            ],
        );
        // have the driver submit it now, while the host picks the next token
        self.g.stream_done(self.g.stream);
        c.step.set(Moves::Planned);
    }

    /// Start the planned moves once a token (or a drafted batch) is queued. The plan was queued before
    /// its layers, so it is there in no time; copying while the token runs costs it nothing.
    fn start_moves(&self) {
        let t0 = std::time::Instant::now();
        while !self.cpu_moves_start() && t0.elapsed().as_millis() < 2 {
            std::hint::spin_loop();
        }
    }

    /// Start the copies of the planned moves, if the plan is here (false: not yet).
    fn cpu_moves_start(&self) -> bool {
        let Some(c) = self.cpu.as_ref() else {
            return true;
        };
        if !matches!(c.step.get(), Moves::Planned) {
            return true;
        }
        let mail = c.mail.ptr as *const std::sync::atomic::AtomicI32;
        let word = |i: usize| unsafe { &*mail.add(i) }.load(std::sync::atomic::Ordering::Acquire);
        if word(0) != c.seq.get() {
            return false;
        }
        let d = self.dev.as_ref().unwrap();
        let stride = d.tmp.bytes / self.m.hp.n_used;
        let bytes = |key: i32| d.eb_host[key as usize / self.m.hp.n_expert];
        for a in 0..c.moves {
            let p = |i: usize| word(1 + PLAN * a + i);
            if p(0) < 0 {
                break;
            }
            // the spots are page-locked for the model's lifetime; the token only reads the newcomer's,
            // and nothing uses the spare one
            unsafe {
                self.g.upload_pinned_on(
                    self.g.side,
                    d.tmp.ptr + (a * stride) as u64,
                    d.spot_host[p(2) as usize],
                    bytes(p(1)),
                );
                if p(4) >= 0 {
                    self.g.download_pinned_on(
                        self.g.out,
                        d.spot_host[p(3) as usize],
                        self.slots[p(0) as usize].ptr,
                        bytes(p(4)),
                    );
                }
            }
        }
        self.g.record(c.ev_in, self.g.side);
        self.g.record(c.ev_out, self.g.out);
        self.g.stream_done(self.g.side);
        self.g.stream_done(self.g.out);
        c.step.set(Moves::Flying);
        true
    }

    /// Put the moves whose copies were started in place (after the copies, on the main stream).
    fn cpu_moves_land(&self) {
        let hp = &self.m.hp;
        let (c, d) = (self.cpu.as_ref().unwrap(), self.dev.as_ref().unwrap());
        self.g.wait(self.g.stream, c.ev_in);
        self.g.wait(self.g.stream, c.ev_out);
        self.launch(
            "expert_commit",
            (1, 1, 1),
            (1, 1, 1),
            0,
            &[
                Arg::P(c.plan.ptr),
                Arg::I(c.moves as i32),
                Arg::P(d.loc.ptr),
                Arg::P(d.slot_key.ptr),
                Arg::P(d.slot_tick.ptr),
                Arg::P(d.lcls.ptr),
                Arg::I(hp.n_expert as i32),
                Arg::P(d.state.ptr),
                Arg::P(d.free_spots.ptr),
                Arg::I(d.cap as i32),
                Arg::I(d.extra_at as i32 + 1),
            ],
        );
        self.launch(
            "expert_arrive",
            (64, c.moves as u32, 1),
            (256, 1, 1),
            0,
            &[
                Arg::P(c.plan.ptr),
                Arg::P(d.slot_ptr.ptr),
                Arg::P(d.eb.ptr),
                Arg::I(hp.n_expert as i32),
                Arg::P(d.tmp.ptr),
                Arg::L((d.tmp.bytes / hp.n_used) as i64),
            ],
        );
        c.step.set(Moves::Idle);
    }

    /// Finish any background moves: before anything but a decode token changes the cache.
    fn cpu_moves_settle(&self) {
        let Some(c) = self.cpu.as_ref() else {
            return;
        };
        if !self.cpu_moves_start() {
            self.g.sync();
            assert!(self.cpu_moves_start(), "the plan has run");
        }
        if matches!(c.step.get(), Moves::Flying) {
            self.cpu_moves_land();
        }
    }

    /// --cpu-experts, in a prefill chunk of t tokens: count layer il's uses, so that decode brings in what
    /// the prompt used most.
    fn cpu_heat_prefill(&self, il: usize, off: DevPtr, t: usize) {
        let Some(c) = self.cpu.as_ref().filter(|c| c.on && c.moves > 0) else {
            return;
        };
        let ne = self.m.hp.n_expert;
        let f = 0.5f64.powi(c.fade);
        let keep = (1.0 - f).powi(t as i32);
        let gain = (1.0 - keep) / (f * t as f64);
        self.ew(
            "heat_prefill",
            ne,
            &[
                Arg::P(c.heat.ptr + (4 * il * ne) as u64),
                Arg::P(off),
                Arg::I(ne as i32),
                Arg::F(keep as f32),
                Arg::F(gain as f32),
            ],
        );
    }

    /// --cpu-experts, layer il: hits get their slots, misses are posted to the CPU.
    fn cpu_lookup(&self, il: usize) {
        let m = self.m;
        let hp = &m.hp;
        let d = self.dev.as_ref().unwrap();
        let c = self.cpu.as_ref().unwrap();
        let gt = *m.wl(il, "ffn_gate_exps.weight");
        self.launch(
            "expert_lookup_cpu",
            (1, 1, 1),
            (1024, 1, 1),
            0,
            &[
                Arg::P(self.ids.ptr),
                Arg::P(self.wts.ptr),
                Arg::P(self.x.ptr),
                Arg::I(hp.n_embd as i32),
                Arg::I(hp.n_used as i32),
                Arg::I(il as i32),
                Arg::I(hp.n_expert as i32),
                Arg::P(d.loc.ptr),
                Arg::P(d.slot_ptr.ptr),
                Arg::P(d.slot_tick.ptr),
                Arg::P(d.state.ptr),
                Arg::P(self.ptrs.ptr),
                Arg::I((gt.row_bytes() * gt.ne[1]) as i32),
                Arg::P(c.jobs_dev + (il * c.stride) as u64),
                Arg::I(d.extra_at as i32),
                Arg::P(c.heat.ptr),
            ],
        );
    }

    /// --cpu-experts, after the GPU's experts of layer il: add the CPU's sum in.
    fn cpu_finish(&self, il: usize) {
        let hp = &self.m.hp;
        let n = hp.n_embd;
        let d = self.dev.as_ref().unwrap();
        let c = self.cpu.as_ref().unwrap();
        self.launch(
            "cpu_job_wait",
            (1, 1, 1),
            (256, 1, 1),
            0,
            &[
                Arg::P(c.jobs_dev + (il * c.stride) as u64),
                Arg::P(d.state.ptr),
                Arg::I(d.extra_at as i32),
                Arg::I(il as i32),
                Arg::P(self.out.ptr),
                Arg::I(n as i32),
                Arg::P(c.jobs_dev + c.err_off as u64),
                Arg::P(c.waited.ptr),
            ],
        );
    }

    fn moe(&mut self, il: usize) {
        let m = self.m;
        let hp = &m.hp;
        let n = hp.n_embd;
        let k = hp.n_used;
        let b = |s: &str| format!("blk.{il}.{s}");
        self.gemvs(
            self.x.ptr,
            &[
                (&b("ffn_gate_inp.weight"), self.small.ptr),
                (&b("ffn_gate_inp_shexp.weight"), self.shg.ptr),
            ],
        );
        self.launch(
            "moe_route",
            (1, 1, 1),
            (hp.n_expert as u32, 1, 1),
            0,
            &[
                Arg::P(self.small.ptr),
                Arg::I(hp.n_expert as i32),
                Arg::I(k as i32),
                Arg::P(self.ids.ptr),
                Arg::P(self.wts.ptr),
                Arg::P(self.shg.ptr),
                Arg::P(self.shg_out.ptr),
            ],
        );
        let gt = *m.wl(il, "ffn_gate_exps.weight");
        let dt = *m.wl(il, "ffn_down_exps.weight");
        let gate_bytes = gt.row_bytes() * gt.ne[1];
        let cpu = self.cpu_on();
        if cpu {
            self.cpu_lookup(il);
        } else if self.dev.is_some() {
            self.cache_in(il, self.ids.ptr, il > 0, il + 1 == hp.n_layer);
        }
        // shared expert while the ids come back
        self.gemvs(
            self.x.ptr,
            &[
                (&b("ffn_gate_shexp.weight"), self.eg.ptr),
                (&b("ffn_up_shexp.weight"), self.eu.ptr),
            ],
        );
        let nsh = self.wt(&b("ffn_gate_shexp.weight")).n_out;
        self.ew(
            "swiglu",
            nsh,
            &[
                Arg::P(self.eg.ptr),
                Arg::P(self.eu.ptr),
                Arg::P(self.eh.ptr),
                Arg::I(nsh as i32),
                self.xq_put(self.eh.ptr, nsh),
            ],
        );
        self.gemv(&b("ffn_down_shexp.weight"), self.eh.ptr, self.sh.ptr, false);
        if self.dev.is_none() {
            let t0 = std::time::Instant::now();
            let ids: Vec<i32> = self.g.download(self.ids.ptr, k);
            self.stats.wait_s += t0.elapsed().as_secs_f64();
            let mut ptrs = vec![0u64; 3 * k];
            let mut misses = vec![];
            for (j, &e) in ids.iter().enumerate() {
                let (p, miss) = self.expert_slot(il, e as usize);
                if miss {
                    misses.push((j, e as usize, p));
                }
                ptrs[j] = p;
                ptrs[k + j] = p + gate_bytes as u64;
                ptrs[2 * k + j] = p + 2 * gate_bytes as u64;
            }
            self.fill_slots(il, &misses);
            self.g.upload(self.ptrs.ptr, &ptrs);
        }
        let nff = gt.ne[1];
        // the matrices at the k (or 2k) pointers from pt on
        let launch = |ty: Ty,
                      rb: usize,
                      pt: DevPtr,
                      k: usize,
                      x: DevPtr,
                      xs: usize,
                      y: DevPtr,
                      n_in,
                      n_out| {
            self.launch(
                &format!("moe_gemv_{}", ty_id(ty)),
                (usize::div_ceil(n_out, 8) as u32, k as u32, 1),
                (256, 1, 1),
                0,
                &[
                    Arg::P(pt),
                    Arg::I(rb as i32),
                    Arg::P(x),
                    Arg::I(xs as i32),
                    Arg::P(y),
                    Arg::I(n_in as i32),
                    Arg::I(n_out as i32),
                ],
            );
        };
        // gate and up together: their pointers follow each other, and so do the outputs
        launch(
            gt.ty,
            gt.row_bytes(),
            self.ptrs.ptr,
            2 * k,
            self.x.ptr,
            0,
            self.eg.ptr,
            n,
            nff,
        );
        self.ew(
            "swiglu",
            k * nff,
            &[
                Arg::P(self.eg.ptr),
                Arg::P(self.eg.ptr + 4 * (k * nff) as u64),
                Arg::P(self.eh.ptr),
                Arg::I((k * nff) as i32),
                Arg::P(0),
            ],
        );
        self.xq_stale(self.eh.ptr);
        launch(
            dt.ty,
            dt.row_bytes(),
            self.ptrs.ptr + 16 * k as u64,
            k,
            self.eh.ptr,
            nff,
            self.ey.ptr,
            nff,
            n,
        );
        self.ew(
            "moe_combine",
            n,
            &[
                Arg::P(self.ey.ptr),
                Arg::P(self.wts.ptr),
                Arg::I(k as i32),
                Arg::P(self.sh.ptr),
                Arg::P(self.shg_out.ptr),
                Arg::P(self.out.ptr),
                Arg::I(n as i32),
            ],
        );
        if cpu {
            self.cpu_finish(il);
        }
        // no sync here: the staging buffers are next written after the next layer's router ids
        // come back, and that download waits for everything queued before it
    }
}

/// Matrix-vector kernels on random Q8_0 weights of the model's shapes, in GB/s of weights read.
pub fn bench_kernels() {
    if let Ok(t) = std::env::var("QWEN4_BENCH_T") {
        return bench_mm(t.parse().unwrap());
    }
    let g = Gpu::new(PTX);
    let shapes: Vec<(usize, usize)> = std::env::var("QWEN4_SHAPES")
        .map(|v| {
            v.split(',')
                .map(|p| {
                    let (a, b) = p.split_once('x').unwrap();
                    (a.parse().unwrap(), b.parse().unwrap())
                })
                .collect()
        })
        .unwrap_or(vec![
            (2048, 12288),
            (2048, 8192),
            (4096, 2048),
            (8192, 260),
            (2048, 248320),
        ]);
    let mut seed = 1u64;
    let mut rnd = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    for (n_in, n_out) in shapes {
        let rb = n_in / 32 * 34;
        let mut w = vec![0u8; rb * n_out];
        for blk in w.chunks_mut(34) {
            blk[0] = 0x00;
            blk[1] = 0x20; // d = 2^-7
            for q in &mut blk[2..] {
                *q = rnd() as u8;
            }
        }
        let x: Vec<f32> = (0..n_in)
            .map(|_| (rnd() % 1000) as f32 / 1000.0 - 0.5)
            .collect();
        let (wb, xb, yb) = (g.buf_from(&w), g.buf_from(&x), g.alloc(n_out * 4));
        // the dp4a kernels take x quantised: int8 values then a scale per 32
        let xq = g.alloc(n_in + n_in / 8);
        g.launch(
            "quant_x_q8",
            ((n_in / 32).div_ceil(8) as u32, 1, 1),
            (256, 1, 1),
            0,
            &[Arg::P(xb.ptr), Arg::P(xq.ptr), Arg::I(n_in as i32)],
        );
        let names: Vec<String> = std::env::var("QWEN4_BENCH")
            .unwrap_or_else(|_| "gemv_q8_0".into())
            .split(',')
            .map(String::from)
            .collect();
        for name in &names {
            let run = |reps: usize| {
                for _ in 0..reps {
                    g.launch(
                        name,
                        (n_out.div_ceil(8) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &[
                            Arg::P(wb.ptr),
                            Arg::I(rb as i32),
                            Arg::P(if name.ends_with("dp4a") {
                                xq.ptr
                            } else {
                                xb.ptr
                            }),
                            Arg::P(yb.ptr),
                            Arg::I(n_in as i32),
                            Arg::I(n_out as i32),
                            Arg::I(0),
                        ],
                    );
                }
                g.sync();
            };
            run(5);
            let reps = (2_000_000_000 / w.len()).clamp(10, 2000);
            let t = std::time::Instant::now();
            run(reps);
            let dt = t.elapsed().as_secs_f64() / reps as f64;
            let y: Vec<f32> = g.download(yb.ptr, 4);
            println!(
                "{name:14} {n_in:5} x {n_out:6}: {:7.1} us  {:6.1} GB/s  y0 {:.4}",
                dt * 1e6,
                w.len() as f64 / dt / 1e9,
                y[0]
            );
        }
    }
}

static LOAD_DIRECT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// `--load-mode direct|buffered`: how the routed experts are read from the trunk file (the start-up
/// load with `--ram-experts`, cache misses without it). Direct (the default) reads unbuffered, so the
/// model file never fills the OS file cache: on a machine with little free RAM that cache would push
/// out other memory, and with `--ram-experts` the experts are in page-locked RAM anyway.
pub fn set_load_direct(direct: bool) {
    LOAD_DIRECT.store(direct, std::sync::atomic::Ordering::Relaxed);
}

static CPU_EXPERTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `--cpu-experts N`: with `--ram-experts`, compute the experts a token misses in VRAM on N CPU
/// threads, from the page-locked host copies, instead of copying them over PCIe (0: off).
pub fn set_cpu_experts(threads: usize) {
    CPU_EXPERTS.store(threads, std::sync::atomic::Ordering::Relaxed);
}

/// The threads `--cpu-experts` asks for.
fn cpu_experts() -> usize {
    CPU_EXPERTS.load(std::sync::atomic::Ordering::Relaxed)
}

static DRAFT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `--draft N`: keep room to run up to N drafted tokens in one batch (0: off).
pub fn set_draft(tokens: usize) {
    DRAFT.store(tokens, std::sync::atomic::Ordering::Relaxed);
}

/// Byte offsets in one layer's job (`CpuJob` in qwen4.cu).
const JOB_SEQ: usize = 0;
const JOB_N: usize = 4;
const JOB_SPOT: usize = 8;
const JOB_W: usize = 40;
const JOB_DONE: usize = 72;
const JOB_X: usize = 128;
/// One use of an expert in `CpuMoe::heat` (as in qwen4.cu).
const HEAT_ONE: u32 = 65536;

/// Ints per move in a plan (as in qwen4.cu).
const PLAN: usize = 5;

/// Where the background moves are: none, picked on the GPU, or being copied.
#[derive(Clone, Copy)]
enum Moves {
    Idle,
    Planned,
    Flying,
}

/// The CPU half of `--cpu-experts`: per layer a job in page-locked memory both sides address, a
/// thread that serves them, and the background moves that bring the most used experts into VRAM.
struct CpuMoe {
    /// with `--draft`
    batch: Option<BatchJob>,
    jobs: Pinned,
    jobs_dev: DevPtr,
    stride: usize,
    /// offset in `jobs` of the word `cpu_job_wait` sets when the CPU did not answer in time
    err_off: usize,
    /// background moves: how many a token at most, how many more uses than its victim a newcomer needs, and
    /// how fast uses fade (by 1/2^fade a token)
    moves: usize,
    margin: u32,
    fade: i32,
    /// uses per expert (HEAT_ONE each, fading)
    heat: Buf,
    /// the moves under way (`expert_plan` in qwen4.cu), and the page-locked copy the host reads (a
    /// sequence number, then the plan)
    plan: Buf,
    mail: Pinned,
    mail_dev: DevPtr,
    seq: std::cell::Cell<i32>,
    step: std::cell::Cell<Moves>,
    ev_in: crate::cuda::CuEvent,
    ev_out: crate::cuda::CuEvent,
    /// ns the GPU has waited for the CPU, and ns the CPU has spent on jobs
    waited: Buf,
    busy: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// QWEN4_ROUTES=file: see `trace_routes`
    routes: Option<Routes>,
    on: bool,
    quit: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for CpuMoe {
    fn drop(&mut self) {
        self.quit.store(true, std::sync::atomic::Ordering::Release);
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            let _ = t.join();
        }
    }
}

/// The job a drafted batch's layers take turns with (`draft_resolve` in qwen4.cu): room for `pairs`
/// (token, expert) pairs, the layer's input at byte x_at and the CPU's output at y_at.
struct BatchJob {
    mem: Pinned,
    dev: DevPtr,
    pairs: usize,
    x_at: usize,
    y_at: usize,
}

/// Word offsets in it (as in qwen4.cu).
const DJ_DONE: usize = 4;
const DJ_SPOT: usize = 16;
const DJ_OFF: usize = 272;
const DJ_PAIR: usize = 544;

/// The file `trace_routes` writes and the use counts it last saw.
struct Routes {
    f: std::io::BufWriter<std::fs::File>,
    heat: Vec<u32>,
    len: usize,
}

/// What the CPU thread needs to serve the jobs.
struct Disp {
    base: usize,
    stride: usize,
    nl: usize,
    n: usize,
    nff: usize,
    /// per layer: gate/up type, down type, bytes of the gate (and of the up) matrix
    layers: Vec<(Ty, Ty, usize)>,
    spot_host: Vec<usize>,
    threads: usize,
    /// a `BatchJob`'s address, pairs, x_at and y_at
    batch: Option<(usize, usize, usize, usize)>,
    quit: std::sync::Arc<std::sync::atomic::AtomicBool>,
    busy: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

/// Serve the layers' jobs in order: wait for a new seq, compute the posted experts from their host
/// spots, write y and set done = seq. Spins while tokens come; parks once idle for a while (the host
/// unparks it at each token, and a park never outlasts a few milliseconds anyway).
fn cpu_dispatch(c: Disp) {
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::{Duration, Instant};
    let pool = crate::cpu_moe::Pool::new(c.threads.saturating_sub(1));
    let word =
        |il: usize, off: usize| unsafe { &*((c.base + il * c.stride + off) as *const AtomicU32) };
    let mut last = vec![0u32; c.nl];
    let mut il = 0;
    let mut idle = Instant::now();
    let mut spins = 0u32;
    let mut x = vec![0f32; c.n];
    let mut y = vec![0f32; c.n];
    let mut sc = crate::cpu_moe::Scratch::default();
    let expert = |il: usize, spot: usize| {
        let (gt, dt, gb) = c.layers[il];
        let b = c.spot_host[spot] as *const u8;
        crate::cpu_moe::Expert {
            gate: (gt, b),
            up: (gt, unsafe { b.add(gb) }),
            down: (dt, unsafe { b.add(2 * gb) }),
        }
    };
    let mut last_batch = 0u32;
    loop {
        if c.quit.load(Ordering::Acquire) {
            return;
        }
        if let Some((base, pairs, x_at, y_at)) = c.batch {
            let word = |i: usize| unsafe { &*((base + 4 * i) as *const AtomicU32) };
            let seq = word(0).load(Ordering::Acquire);
            if seq != last_batch {
                let t0 = Instant::now();
                let get = |i: usize| word(i).load(Ordering::Relaxed) as usize;
                let (ne, t, il) = (get(1), get(2), get(3));
                let es: Vec<_> = (0..ne).map(|i| expert(il, get(DJ_SPOT + i))).collect();
                let off: Vec<usize> = (0..=ne).map(|i| get(DJ_OFF + i)).collect();
                let np = off[ne];
                // SAFETY: the GPU has written these before seq, and touches none until done is set
                let (tok, w, x, y) = unsafe {
                    let at = |b: usize| (base + b) as *const f32;
                    (
                        std::slice::from_raw_parts(at(4 * DJ_PAIR) as *const u32, np),
                        std::slice::from_raw_parts(at(4 * (DJ_PAIR + pairs)), np),
                        std::slice::from_raw_parts(at(x_at), t * c.n),
                        std::slice::from_raw_parts_mut(at(y_at) as *mut f32, t * c.n),
                    )
                };
                let job = crate::cpu_moe::Batch {
                    es: &es,
                    off: &off,
                    tok,
                    w,
                };
                crate::cpu_moe::experts_batch(&pool, &mut sc, x, &job, c.n, c.nff, y);
                word(DJ_DONE).store(seq, Ordering::Release);
                last_batch = seq;
                spins = 0;
                idle = Instant::now();
                c.busy
                    .fetch_add((idle - t0).as_nanos() as u64, Ordering::Relaxed);
                continue;
            }
        }
        let seq = word(il, JOB_SEQ).load(Ordering::Acquire);
        if seq == last[il] {
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(4096) {
                // the GPU posts the layers in order, but never stay stuck on one if not
                if let Some(j) =
                    (0..c.nl).find(|&j| word(j, JOB_SEQ).load(Ordering::Acquire) != last[j])
                {
                    il = j;
                    continue;
                }
                if idle.elapsed() > Duration::from_millis(20) {
                    std::thread::park_timeout(Duration::from_millis(2));
                }
            }
            std::hint::spin_loop();
            continue;
        }
        spins = 0;
        let t0 = Instant::now();
        let job = c.base + il * c.stride;
        let nm = (word(il, JOB_N).load(Ordering::Acquire) as usize).min(8);
        let mut es = Vec::with_capacity(nm);
        let mut w = Vec::with_capacity(nm);
        for i in 0..nm {
            let h =
                unsafe { std::ptr::read_volatile((job + JOB_SPOT + 4 * i) as *const i32) } as usize;
            es.push(expert(il, h));
            w.push(unsafe { std::ptr::read_volatile((job + JOB_W + 4 * i) as *const f32) });
        }
        if nm > 0 {
            for (i, v) in x.iter_mut().enumerate() {
                *v = unsafe { std::ptr::read_volatile((job + JOB_X + 4 * i) as *const f32) };
            }
            crate::cpu_moe::experts(&pool, &mut sc, &x, &es, &w, c.n, c.nff, &mut y);
            let jy = (job + JOB_X + 4 * c.n) as *mut f32;
            for (i, v) in y.iter().enumerate() {
                unsafe { std::ptr::write_volatile(jy.add(i), *v) };
            }
        }
        word(il, JOB_DONE).store(seq, Ordering::Release);
        last[il] = seq;
        il = (il + 1) % c.nl;
        idle = Instant::now();
        c.busy
            .fetch_add((idle - t0).as_nanos() as u64, Ordering::Relaxed);
    }
}

/// The trunk GGUF for expert reads, unbuffered when the load mode is direct and the file system
/// allows it.
struct TrunkFile {
    f: std::fs::File,
    direct: bool,
}

impl TrunkFile {
    fn open(path: &str) -> TrunkFile {
        if LOAD_DIRECT.load(std::sync::atomic::Ordering::Relaxed) {
            match crate::model::open_file(path, true) {
                Ok(f) => return TrunkFile { f, direct: true },
                Err(e) => eprintln!(
                    "qwen4: {path}: no unbuffered reads ({e}), reading through the file cache"
                ),
            }
        }
        TrunkFile {
            f: std::fs::File::open(path).unwrap_or_else(|e| panic!("{path}: {e}")),
            direct: false,
        }
    }

    /// Fill buf from offset `at`. Unbuffered reads need sector-aligned offsets, lengths and buffers,
    /// so they go through a per-thread aligned scratch buffer.
    fn read(&self, buf: &mut [u8], at: u64) {
        if !self.direct {
            return read_at(&self.f, buf, at);
        }
        thread_local! {
            static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        use crate::model::SECTOR;
        SCRATCH.with(|s| {
            let mut s = s.borrow_mut();
            let need = buf.len() + 3 * SECTOR;
            if s.len() < need {
                s.resize(need, 0);
            }
            let n = buf.len();
            buf.copy_from_slice(crate::model::read_direct(&self.f, &mut s, at, n));
        });
    }
}

fn read_at(f: &std::fs::File, mut buf: &mut [u8], mut at: u64) {
    while !buf.is_empty() {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(f, buf, at).unwrap();
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(f, buf, at).unwrap();
        assert!(n > 0, "short read of the model file");
        buf = &mut buf[n..];
        at += n as u64;
    }
}

#[allow(dead_code)]
fn _unused(_: Tensor) {}

/// Prefill Q8_0 products for t tokens: the dp4a kernel against the tensor-core one, on random weights,
/// in effective TOPS, with the largest difference between them.
fn bench_mm(t: usize) {
    let g = Gpu::new(PTX);
    let mut seed = 7u64;
    let mut rnd = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    for (n_in, n_out) in [
        (2048, 12288),
        (2048, 8192),
        (4096, 2048),
        (2048, 4096),
        (2048, 512),
    ] {
        let rb = n_in / 32 * 34;
        let mut w = vec![0u8; rb * n_out];
        for blk in w.chunks_mut(34) {
            // f16 scales between 2^-9 and 2^-8
            blk[0] = rnd() as u8;
            blk[1] = 0x18 + (rnd() % 4) as u8;
            for q in &mut blk[2..] {
                *q = rnd() as u8;
            }
        }
        let x: Vec<f32> = (0..n_in * t)
            .map(|_| (rnd() % 1000) as f32 / 1000.0 - 0.5)
            .collect();
        let qs = n_in + n_in / 8;
        let (wb, xb, xq) = (g.buf_from(&w), g.buf_from(&x), g.alloc(qs * t));
        let (y0, y1) = (g.alloc(n_out * t * 4), g.alloc(n_out * t * 4));
        g.launch(
            "quant_rows_q8",
            ((n_in / 32).div_ceil(8) as u32, t as u32, 1),
            (256, 1, 1),
            0,
            &[
                Arg::P(xb.ptr),
                Arg::I(n_in as i32),
                Arg::P(xq.ptr),
                Arg::I(qs as i32),
                Arg::I(n_in as i32),
            ],
        );
        let ops = 2.0 * (n_in * n_out * t) as f64;
        let time = |f: &dyn Fn()| {
            f();
            g.sync();
            let reps = 20;
            let s = std::time::Instant::now();
            for _ in 0..reps {
                f();
            }
            g.sync();
            s.elapsed().as_secs_f64() / reps as f64
        };
        let tpb = 64;
        let a = time(&|| {
            g.launch(
                "mm_q8_0",
                (n_out.div_ceil(8) as u32, t.div_ceil(tpb) as u32, 1),
                (256, 1, 1),
                0,
                &[
                    Arg::P(wb.ptr),
                    Arg::I(rb as i32),
                    Arg::P(xq.ptr),
                    Arg::I(qs as i32),
                    Arg::P(y0.ptr),
                    Arg::I(n_out as i32),
                    Arg::I(n_in as i32),
                    Arg::I(n_out as i32),
                    Arg::I(t as i32),
                    Arg::I(tpb as i32),
                    Arg::I(0),
                ],
            )
        });
        let b = time(&|| {
            g.launch(
                "mmq_q8_0",
                (n_out.div_ceil(64) as u32, t.div_ceil(64) as u32, 1),
                (128, 1, 1),
                0,
                &[
                    Arg::P(wb.ptr),
                    Arg::I(rb as i32),
                    Arg::P(xq.ptr),
                    Arg::I(qs as i32),
                    Arg::P(y1.ptr),
                    Arg::I(n_out as i32),
                    Arg::I(n_in as i32),
                    Arg::I(n_out as i32),
                    Arg::I(t as i32),
                    Arg::I(0),
                ],
            )
        });
        let (ya, yb): (Vec<f32>, Vec<f32>) =
            (g.download(y0.ptr, n_out * t), g.download(y1.ptr, n_out * t));
        let (mut dmax, mut amax) = (0f32, 0f32);
        for (p, q) in ya.iter().zip(&yb) {
            dmax = dmax.max((p - q).abs());
            amax = amax.max(p.abs());
        }
        println!(
            "{n_in:5} x {n_out:6} x {t}: dp4a {:7.1} us {:5.2} TOPS | mma {:7.1} us {:5.2} TOPS | max diff {dmax:.2e} of {amax:.2e}",
            a * 1e6,
            ops / a / 1e12,
            b * 1e6,
            ops / b / 1e12
        );
    }
}

/// How many blocks per head split the cells of decode attention (8, 16 and 32 time the same at 2k).
fn attn_splits() -> usize {
    16
}

/// How the KV cache stores its values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kv {
    F16,
    /// int8 values and an f16 scale per 32
    Q8,
    /// 4-bit values and an f16 scale per 32
    Q4,
}

impl std::fmt::Display for Kv {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(match self {
            Kv::F16 => "f16",
            Kv::Q8 => "q8",
            Kv::Q4 => "q4",
        })
    }
}

impl Kv {
    pub fn parse(s: &str) -> Option<Kv> {
        match s {
            "f16" => Some(Kv::F16),
            "q8" | "q8_0" => Some(Kv::Q8),
            "q4" | "q4_0" => Some(Kv::Q4),
            _ => None,
        }
    }

    /// the kernels' `kvt`
    fn id(self) -> i32 {
        match self {
            Kv::F16 => 0,
            Kv::Q8 => 8,
            Kv::Q4 => 4,
        }
    }

    fn row_bytes(self, hd: usize) -> usize {
        match self {
            Kv::F16 => 2 * hd,
            Kv::Q8 => hd + hd / 16,
            Kv::Q4 => hd / 2 + hd / 16,
        }
    }
}

const SLOT_MAGIC: &[u8; 8] = b"KCSLOT01";

/// VRAM kept free beyond what is counted (activations, the prefill arena's minimum, the driver).
const VRAM_SLACK: usize = 768 << 20;

/// How many lent rows (starting at the byte offsets `start`, ascending) the first `cells` KV cells of
/// `stride` bytes reach.
fn rows_reached(start: &[usize], stride: usize, cells: usize) -> usize {
    start.iter().take_while(|&&b| cells * stride > b).count()
}

/// KV cells never lent to the expert cache, so short chats don't move experts back and forth.
const LEND_RESERVE: usize = 4096;
/// A fresh sequence lends back the rows that start this many cells past what it keeps.
const LEND_SLACK: usize = 16384;

/// VRAM per token of context: the KV rows of every attention layer, the pooled index keys and the
/// selection scores.
fn ctx_bytes_per_token(hp: &crate::model::Hp, kv: Kv) -> f64 {
    let n_attn = hp.recurrent.iter().filter(|r| !**r).count();
    let kv_row = 2 * hp.n_head_kv * kv.row_bytes(hp.head_dim);
    let pool = (hp.idx_dim * 4 + 4) as f64 / hp.kpool.max(1) as f64;
    n_attn as f64 * (kv_row as f64 + pool)
}

/// Whether `max_ctx` tokens of `kv` and a minimal expert cache (one token's experts in every layer)
/// fit in the free VRAM; the error says how much is missing and the largest context that fits.
fn fit(
    hp: &crate::model::Hp,
    max_ctx: usize,
    kv: Kv,
    expert_bytes: usize,
    (free, total): (usize, usize),
) -> Result<(), String> {
    let gib = |b: f64| b / (1u64 << 30) as f64;
    let per = ctx_bytes_per_token(hp, kv);
    let ctx = per * max_ctx as f64;
    let cache = (hp.n_layer * hp.n_used * expert_bytes) as f64;
    let room = free as f64 - cache - VRAM_SLACK as f64;
    if ctx <= room {
        return Ok(());
    }
    let fits = (room.max(0.0) / per) as usize / 256 * 256;
    Err(format!(
        "the context does not fit in VRAM: {max_ctx} tokens of {kv} KV need {:.2} GiB, and a \
         minimal expert cache {:.2} GiB more, but {:.2} GiB of {:.2} GiB is free after the \
         weights. The largest context that fits with {kv} KV is about {fits} tokens{}",
        gib(ctx),
        gib(cache),
        gib(free as f64),
        gib(total as f64),
        match kv {
            Kv::F16 => "; --kv q8 or --kv q4 store it in less.",
            Kv::Q8 => "; --kv q4 stores it in less.",
            Kv::Q4 => ".",
        }
    ))
}

/// Positions of raw indexer keys kept: they are only read to pool the block being completed, and a
/// prefill chunk writes all of its tokens' keys before pooling, so the ring holds a chunk and a block.
pub(crate) const IDX_RING: usize = 2048 + 64;

/// The routed experts' size classes: layers whose experts take the same bytes share a class.
struct Classes {
    /// bytes of one expert (gate, up and down), per layer
    eb: Vec<usize>,
    /// class of each layer
    lcls: Vec<usize>,
    /// bytes of one expert, per class
    size: Vec<usize>,
    /// layers in each class
    layers: Vec<usize>,
}

impl Classes {
    fn new(m: &Model) -> Classes {
        let parts = [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ];
        let eb: Vec<usize> = (0..m.hp.n_layer)
            .map(|il| {
                parts
                    .iter()
                    .map(|p| m.wl(il, p).row_bytes() * m.wl(il, p).ne[1])
                    .sum()
            })
            .collect();
        let mut size = eb.clone();
        size.sort_unstable();
        size.dedup();
        let lcls: Vec<usize> = eb
            .iter()
            .map(|b| size.iter().position(|s| s == b).unwrap())
            .collect();
        let mut layers = vec![0; size.len()];
        for &c in &lcls {
            layers[c] += 1;
        }
        Classes {
            eb,
            lcls,
            size,
            layers,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::rows_reached;

    #[test]
    fn lent_rows_come_back_before_the_context_reaches_them() {
        // rows at bytes 100, 200, 300 of a buffer with 10-byte cells
        let start = [100, 200, 300];
        assert_eq!(rows_reached(&start, 10, 0), 0);
        assert_eq!(rows_reached(&start, 10, 10), 0); // cells 0..10 end at byte 100
        assert_eq!(rows_reached(&start, 10, 11), 1); // cell 10 is row 0's first byte
        assert_eq!(rows_reached(&start, 10, 25), 2);
        assert_eq!(rows_reached(&start, 10, 1000), 3);
    }
}
