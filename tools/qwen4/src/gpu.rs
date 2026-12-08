//! Qwen4 decode on the GPU, one token per step. Non-expert weights live on the GPU in their GGUF
//! formats; the routed experts are copied in on demand into a fixed set of VRAM slots (LRU). The
//! CPU does the token embedding row, the PLE hash and gather, and the QSA top-k.

use crate::cuda::{Arg, Buf, DevPtr, Gpu, Pinned};
use crate::gguf::{Tensor, Ty};
use crate::model::Model;
use std::collections::HashMap;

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

/// One layer's experts in RAM: page-locked while the driver allows it, then ordinary memory (a
/// miss there is copied through the staging buffers).
enum RamExperts {
    Pinned(Pinned),
    Heap(Vec<u8>),
}

impl RamExperts {
    fn as_mut_ptr(&mut self) -> *mut u8 {
        match self {
            RamExperts::Pinned(p) => p.ptr,
            RamExperts::Heap(v) => v.as_mut_ptr(),
        }
    }
}

struct Slot {
    buf: Buf,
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
    pub g: Gpu,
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
    kc: Vec<Buf>,
    vc: Vec<Buf>,
    idx_raw: Vec<Buf>,
    idx_pool: Vec<Buf>,
    idx_q: Buf,
    idx_k: Buf,
    scores: Buf,
    cells: Buf,
    attn_scr: Buf,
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
    emb_host: Vec<f32>,
    slots: Vec<Slot>,
    slot_of: HashMap<(usize, usize), usize>,
    staging: Vec<Pinned>,
    /// the trunk GGUF, read with positioned reads for expert misses: faster than faulting the
    /// mapping's pages in
    file: std::fs::File,
    /// with `ram_experts`: every layer's experts in page-locked RAM, [expert][gate|up|down], so a
    /// miss is one DMA
    ram: Vec<RamExperts>,
    tick: u64,
    pub stats: Stats,
    pub max_ctx: usize,
    pub tokens: Vec<u32>,
}

impl<'m> GpuModel<'m> {
    /// `max_ctx` tokens of KV; `expert_mib` of VRAM for the expert cache (0: what is left, less 512 MiB).
    pub fn new(m: &'m Model, max_ctx: usize, expert_mib: usize, ram_experts: bool) -> GpuModel<'m> {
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
                let kv = max_ctx * hp.n_head_kv * hp.head_dim * 2;
                kc.push(g.alloc(kv));
                vc.push(g.alloc(kv));
                idx_raw.push(f(max_ctx * hp.idx_dim));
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
            kc,
            vc,
            idx_raw,
            idx_pool,
            idx_q: f(hp.idx_heads * hp.idx_dim.max(1)),
            idx_k: f(hp.idx_dim.max(1)),
            scores: f(max_ctx / hp.kpool.max(1) + 1),
            cells: g.alloc(attn_n_max * 4),
            attn_scr: f(hp.n_head * attn_n_max),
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
            eg: f(hp.n_used * 1024),
            eu: f(hp.n_used * 1024),
            eh: f(hp.n_used * 1024),
            ey: f(hp.n_used * n),
            sh: f(n),
            logits: f(hp.n_vocab),
            emb_host: vec![0.0; n],
            slots: vec![],
            slot_of: HashMap::new(),
            staging: (0..hp.n_used).map(|_| g.pinned(expert_bytes)).collect(),
            file: std::fs::File::open(&m.trunk.0).unwrap(),
            ram: vec![],
            tick: 0,
            stats: Stats::default(),
            max_ctx,
            tokens: vec![],
            m,
            g,
            w,
        };
        if ram_experts {
            gm.load_ram_experts();
        }
        gm.g.sync();
        let (free, _) = gm.g.mem_info();
        let budget = if expert_mib > 0 {
            expert_mib << 20
        } else {
            free.saturating_sub(512 << 20)
        };
        let n_slots = (budget / expert_bytes).max(hp.n_used);
        for _ in 0..n_slots {
            match gm.g.try_alloc(expert_bytes) {
                Some(buf) => gm.slots.push(Slot {
                    buf,
                    key: None,
                    used: 0,
                }),
                None => break,
            }
        }
        assert!(gm.slots.len() >= hp.n_used, "no room for the expert cache");
        gm.reset();
        gm
    }

    /// Read every layer's routed experts into page-locked RAM.
    fn load_ram_experts(&mut self) {
        use rayon::prelude::*;
        let m = self.m;
        let parts = [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ];
        for il in 0..m.hp.n_layer {
            let sizes: Vec<usize> = parts
                .iter()
                .map(|p| m.wl(il, p).row_bytes() * m.wl(il, p).ne[1])
                .collect();
            let eb: usize = sizes.iter().sum();
            let n = eb * m.hp.n_expert;
            let mut buf = match self.g.try_pinned(n) {
                Some(p) => RamExperts::Pinned(p),
                None => RamExperts::Heap(vec![0u8; n]),
            };
            let base = buf.as_mut_ptr() as usize;
            let file = &self.file;
            (0..m.hp.n_expert).into_par_iter().for_each(|e| {
                let mut off = 0;
                for (p, &bytes) in parts.iter().zip(&sizes) {
                    let at = m.wl(il, p).data.as_ptr() as usize - m.trunk.1 + e * bytes;
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((base + e * eb + off) as *mut u8, bytes)
                    };
                    read_at(file, dst, at as u64);
                    off += bytes;
                }
            });
            self.ram.push(buf);
        }
    }

    pub fn n_slots(&self) -> usize {
        self.slots.len()
    }

    /// Forget the sequence: zero the recurrent and conv states.
    pub fn reset(&mut self) {
        for b in self.conv.iter().chain(&self.ssm) {
            self.g.zero(b.ptr, b.bytes);
        }
        self.g.zero(self.ple_state.ptr, self.ple_state.bytes);
        self.tokens.clear();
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

    fn gemv_w(&self, w: &W, x: DevPtr, y: DevPtr, acc: bool) {
        let rows_per_block = 8;
        self.g.launch(
            &format!("gemv_{}", ty_id(w.ty)),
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
        self.g.launch(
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
        let (n, hc) = (hp.n_embd, hp.hc);
        let pos = self.tokens.len();
        assert!(pos < self.max_ctx, "context full ({} tokens)", self.max_ctx);
        self.tokens.push(token);

        let emb = m.w("token_embd.weight");
        let rb = emb.row_bytes();
        crate::quant::dequant(
            emb.ty,
            &emb.data[token as usize * rb..(token as usize + 1) * rb],
            &mut self.emb_host,
        );
        self.g.upload(self.x.ptr, &self.emb_host);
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

        let mut ple_ready = false;
        let mut ai = 0; // attention layer index
        let mut ri = 0; // recurrent layer index
        for il in 0..hp.n_layer {
            let bl = |s: &str| format!("blk.{il}.{s}");
            if Some(il) == hp.ple_layer {
                if !ple_ready {
                    self.ple_upload();
                    ple_ready = true;
                }
                self.ple_block(il);
            }
            let n_lo = self.hc_mix(&format!("blk.{il}.hc_attn"));
            if hp.recurrent[il] {
                self.gdn(il, ri);
                ri += 1;
            } else {
                self.attn(il, ai, pos);
                ai += 1;
            }
            self.hc_post(n_lo);
            let n_lo = self.hc_mix(&format!("blk.{il}.hc_ffn"));
            self.moe(il);
            let _ = bl;
            self.hc_post(n_lo);
        }
        if !want_logits {
            return None;
        }
        self.hc_mix("output_hc");
        self.gemv("output.weight", self.x.ptr, self.logits.ptr, false);
        Some(self.g.download(self.logits.ptr, hp.n_vocab))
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
        let tab = m.w("per_layer_token_embd.weight");
        let rb = tab.row_bytes();
        let mut emb = vec![0f32; n_heads * hp.ple_dim];
        for (k, &r) in rows.iter().enumerate() {
            crate::quant::dequant(
                tab.ty,
                &tab.data[r * rb..(r + 1) * rb],
                &mut emb[k * hp.ple_dim..(k + 1) * hp.ple_dim],
            );
        }
        self.g.upload(self.ple_emb.ptr, &emb);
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
        self.g.launch(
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
        self.gemv(&b("attn_qkv_gate.weight"), self.x.ptr, self.big.ptr, false);
        self.gemv(
            &b("ssm_beta_alpha.weight"),
            self.x.ptr,
            self.small.ptr,
            false,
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
        self.g.launch(
            "l2_norm_rows",
            ((2 * nk) as u32, 1, 1),
            (ds as u32, 1, 1),
            0,
            &[Arg::P(self.y.ptr), Arg::I(ds as i32), Arg::F(hp.eps)],
        );
        self.g.launch(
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
            ],
        );
        self.gemv(&b("ssm_out.weight"), self.o.ptr, self.out.ptr, false);
    }

    fn attn(&self, il: usize, ai: usize, pos: usize) {
        let hp = &self.m.hp;
        let (nh, nkv, hd) = (hp.n_head, hp.n_head_kv, hp.head_dim);
        let b = |s: &str| format!("blk.{il}.{s}");
        let kbuf = self.small.ptr;
        let vbuf = self.small.ptr + 4 * (nkv * hd) as u64;
        self.gemv(&b("attn_q.weight"), self.x.ptr, self.big.ptr, false);
        self.gemv(&b("attn_k.weight"), self.x.ptr, kbuf, false);
        self.gemv(&b("attn_v.weight"), self.x.ptr, vbuf, false);
        self.g.launch(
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
                Arg::I(nh as i32),
                Arg::I(nkv as i32),
                Arg::I(hd as i32),
                Arg::I(hp.n_rot as i32),
                Arg::I(pos as i32),
                Arg::F(hp.rope_base),
                Arg::F(hp.eps),
            ],
        );
        // QSA: the indexer keys are kept from the first token; selection starts once a token's
        // visible blocks outnumber the budget
        let mut cells: (DevPtr, usize) = (0, pos + 1);
        if hp.kpool > 0 {
            let id = hp.idx_dim;
            self.gemv(
                &b("indexer.k_proj.weight"),
                self.x.ptr,
                self.idx_k.ptr,
                false,
            );
            self.gemv(
                &b("indexer.q_proj.weight"),
                self.x.ptr,
                self.idx_q.ptr,
                false,
            );
            self.g.launch(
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
                    Arg::I(pos as i32),
                    Arg::I(hp.n_rot as i32),
                    Arg::F(hp.rope_base),
                    Arg::F(hp.eps),
                ],
            );
            let kp = hp.kpool;
            let nv = (pos + 1) / kp;
            let n_top = hp.top_k / kp;
            if nv > n_top {
                self.g.launch(
                    "qsa_score",
                    ((nv * 32).div_ceil(256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &[
                        Arg::P(self.idx_q.ptr),
                        Arg::P(self.idx_pool[ai].ptr),
                        Arg::P(self.scores.ptr),
                        Arg::I(nv as i32),
                        Arg::I(hp.idx_heads as i32),
                        Arg::I(id as i32),
                        Arg::F(1.0 / (id as f32).sqrt()),
                    ],
                );
                let sc: Vec<f32> = self.g.download(self.scores.ptr, nv);
                let mut idx: Vec<usize> = (0..nv).collect();
                idx.select_nth_unstable_by(n_top - 1, |a, b| sc[*b].partial_cmp(&sc[*a]).unwrap());
                let mut sel: Vec<i32> = idx[..n_top]
                    .iter()
                    .flat_map(|&b| (b * kp) as i32..((b + 1) * kp) as i32)
                    .collect();
                sel.sort_unstable();
                sel.extend((nv * kp) as i32..=pos as i32);
                self.g.upload(self.cells.ptr, &sel);
                self.g.sync(); // `sel` is a temporary
                cells = (self.cells.ptr, sel.len());
            }
        }
        let n_max = self.attn_scr.bytes / 4 / nh;
        assert!(
            cells.0 != 0 || cells.1 <= n_max || hp.kpool == 0,
            "attention scratch too small"
        );
        let scratch_ok = cells.1 <= n_max;
        assert!(
            scratch_ok,
            "attention scratch too small for {} cells",
            cells.1
        );
        self.g.launch(
            "attn_decode",
            (nh as u32, 1, 1),
            (hd as u32, 1, 1),
            (hd * 4) as u32,
            &[
                Arg::P(self.q.ptr),
                Arg::P(self.agate.ptr),
                Arg::P(self.kc[ai].ptr),
                Arg::P(self.vc[ai].ptr),
                Arg::P(cells.0),
                Arg::I(cells.1 as i32),
                Arg::P(self.attn_scr.ptr),
                Arg::I(n_max as i32),
                Arg::P(self.o.ptr),
                Arg::I(nh as i32),
                Arg::I(nkv as i32),
                Arg::I(hd as i32),
            ],
        );
        self.gemv(&b("attn_output.weight"), self.o.ptr, self.out.ptr, false);
    }

    /// The slot for expert e of layer il, and whether it has to be filled (a miss).
    fn expert_slot(&mut self, il: usize, e: usize) -> (DevPtr, bool) {
        self.tick += 1;
        if let Some(&s) = self.slot_of.get(&(il, e)) {
            self.slots[s].used = self.tick;
            self.stats.hits += 1;
            return (self.slots[s].buf.ptr, false);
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
        (self.slots[s].buf.ptr, true)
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
        let eb: usize = parts
            .iter()
            .map(|p| m.wl(il, p).row_bytes() * m.wl(il, p).ne[1])
            .sum();
        match self.ram.get(il) {
            Some(RamExperts::Pinned(p)) => {
                for &(_, e, dst) in misses {
                    self.g
                        .upload(dst, &p.as_slice::<u8>()[e * eb..(e + 1) * eb]);
                }
                return;
            }
            Some(RamExperts::Heap(v)) => {
                let t0 = std::time::Instant::now();
                for &(j, e, dst) in misses {
                    self.staging[j].as_mut_slice::<u8>()[..eb]
                        .copy_from_slice(&v[e * eb..(e + 1) * eb]);
                    self.g.upload(dst, &self.staging[j].as_slice::<u8>()[..eb]);
                }
                self.stats.copy_s += t0.elapsed().as_secs_f64();
                return;
            }
            None => {}
        }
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
            read_at(file, buf, at);
        });
        self.stats.copy_s += t0.elapsed().as_secs_f64();
        for &(j, _, dst) in misses {
            self.g
                .upload(dst, &self.staging[j].as_slice::<u8>()[..sizes[j]]);
        }
    }

    fn moe(&mut self, il: usize) {
        let m = self.m;
        let hp = &m.hp;
        let n = hp.n_embd;
        let k = hp.n_used;
        let b = |s: &str| format!("blk.{il}.{s}");
        self.gemv(&b("ffn_gate_inp.weight"), self.x.ptr, self.small.ptr, false);
        self.gemv(
            &b("ffn_gate_inp_shexp.weight"),
            self.x.ptr,
            self.shg.ptr,
            false,
        );
        self.g.launch(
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
        // shared expert while the ids come back
        self.gemv(&b("ffn_gate_shexp.weight"), self.x.ptr, self.eg.ptr, false);
        self.gemv(&b("ffn_up_shexp.weight"), self.x.ptr, self.eu.ptr, false);
        let nsh = self.wt(&b("ffn_gate_shexp.weight")).n_out;
        self.ew(
            "swiglu",
            nsh,
            &[
                Arg::P(self.eg.ptr),
                Arg::P(self.eu.ptr),
                Arg::P(self.eh.ptr),
                Arg::I(nsh as i32),
            ],
        );
        self.gemv(&b("ffn_down_shexp.weight"), self.eh.ptr, self.sh.ptr, false);
        let t0 = std::time::Instant::now();
        let ids: Vec<i32> = self.g.download(self.ids.ptr, k);
        self.stats.wait_s += t0.elapsed().as_secs_f64();

        let gt = *m.wl(il, "ffn_gate_exps.weight");
        let dt = *m.wl(il, "ffn_down_exps.weight");
        let gate_bytes = gt.row_bytes() * gt.ne[1];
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
        let nff = gt.ne[1];
        let launch = |name: &str,
                      ty: Ty,
                      rb: usize,
                      pt: DevPtr,
                      x: DevPtr,
                      xs: usize,
                      y: DevPtr,
                      n_in: usize,
                      n_out: usize| {
            self.g.launch(
                &format!("moe_gemv_{}", ty_id(ty)),
                (n_out.div_ceil(8) as u32, k as u32, 1),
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
            let _ = name;
        };
        launch(
            "gate",
            gt.ty,
            gt.row_bytes(),
            self.ptrs.ptr,
            self.x.ptr,
            0,
            self.eg.ptr,
            n,
            nff,
        );
        launch(
            "up",
            gt.ty,
            gt.row_bytes(),
            self.ptrs.ptr + 8 * k as u64,
            self.x.ptr,
            0,
            self.eu.ptr,
            n,
            nff,
        );
        self.ew(
            "swiglu",
            k * nff,
            &[
                Arg::P(self.eg.ptr),
                Arg::P(self.eu.ptr),
                Arg::P(self.eh.ptr),
                Arg::I((k * nff) as i32),
            ],
        );
        launch(
            "down",
            dt.ty,
            dt.row_bytes(),
            self.ptrs.ptr + 16 * k as u64,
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
        // no sync here: the staging buffers are next written after the next layer's router ids
        // come back, and that download waits for everything queued before it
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
