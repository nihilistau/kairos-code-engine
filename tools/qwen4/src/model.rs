//! Qwen4 (`qwen4exp`) forward, one sequence at a time, written to follow llama.cpp b13024
//! `src/models/qwen4exp.cpp` step for step. Hyper-connections keep `hc` residual streams per token;
//! 30 Gated DeltaNet layers and 10 gated full-attention layers; 256-expert MoE with a shared expert;
//! an n-gram hash embedding (PLE) added at one layer; sparse attention (QSA) on the full-attention
//! layers once a token's past outgrows the indexer budget.

use crate::gguf::{Gguf, Tensor};
use crate::ops::*;
use rayon::prelude::*;

pub struct Hp {
    pub n_embd: usize,
    pub hc: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub n_expert: usize,
    pub n_used: usize,
    pub d_state: usize,
    pub n_group: usize,
    pub dt_rank: usize,
    pub conv_k: usize,
    pub recurrent: Vec<bool>,
    pub top_k: usize,
    pub kpool: usize,
    pub idx_dim: usize,
    pub idx_heads: usize,
    pub ple_layer: Option<usize>,
    pub ple_ngram: usize,
    pub ple_per_gram: usize,
    pub ple_conv_k: usize,
    pub ple_eos: i64,
    pub ple_mult: Vec<u64>,
    pub ple_off: Vec<u64>,
    pub ple_vocab: Vec<u64>,
    pub ple_dim: usize,
    pub n_vocab: usize,
}

/// With QWEN4_TRACE set, print a tensor the way llama.cpp's eval-callback samples it: up to the
/// first and last three indices along each of (ne0, ne1, ne2), then the sum of everything.
pub fn trace(name: &str, il: isize, x: &[f32], ne0: usize, ne1: usize) {
    if std::env::var_os("QWEN4_TRACE").is_none() {
        return;
    }
    let ne2 = x.len() / (ne0 * ne1);
    let sel = |n: usize| -> Vec<usize> {
        if n > 6 {
            vec![0, 1, 2, n - 3, n - 2, n - 1]
        } else {
            (0..n).collect()
        }
    };
    let mut vals = vec![];
    for i2 in sel(ne2) {
        for i1 in sel(ne1) {
            for i0 in sel(ne0) {
                vals.push(format!("{:.6}", x[(i2 * ne1 + i1) * ne0 + i0]));
            }
        }
    }
    let sum: f64 = x.iter().map(|v| *v as f64).sum();
    eprintln!("TRACE {name}-{il} {} | {sum:.6}", vals.join(" "));
}

pub struct Model {
    pub hp: Hp,
    pub t: std::collections::HashMap<String, Tensor>,
    /// the trunk file and its mapping's start (the experts are read from the file directly)
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub trunk: (String, usize),
    /// where the PLE table's rows come from (see `PleMode`), the file holding it and that file's
    /// mapping start
    ple_src: Option<(std::sync::RwLock<PleSrc>, String, usize)>,
}

/// How PLE rows are read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PleMode {
    /// positioned reads through several handles, served from the OS file cache when it has them
    Read,
    /// unbuffered reads of the sectors holding each row: no OS cache, no RAM taken
    Direct,
    /// copies from the file mapping (a page fault on each first touch)
    Mmap,
    /// the whole table read into memory at start
    Ram,
}

impl PleMode {
    pub const ALL: [PleMode; 4] = [PleMode::Read, PleMode::Direct, PleMode::Mmap, PleMode::Ram];

    pub fn parse(s: &str) -> Option<PleMode> {
        PleMode::ALL.into_iter().find(|m| m.name() == s)
    }

    pub fn name(self) -> &'static str {
        match self {
            PleMode::Read => "read",
            PleMode::Direct => "direct",
            PleMode::Mmap => "mmap",
            PleMode::Ram => "ram",
        }
    }
}

enum PleSrc {
    /// several handles: Windows serialises the reads of a handle opened for synchronous I/O
    Read(Vec<std::fs::File>),
    Direct(Vec<std::fs::File>),
    Mmap,
    Ram(Vec<u8>),
}

impl PleSrc {
    fn mode(&self) -> PleMode {
        match self {
            PleSrc::Read(_) => PleMode::Read,
            PleSrc::Direct(_) => PleMode::Direct,
            PleSrc::Mmap => PleMode::Mmap,
            PleSrc::Ram(_) => PleMode::Ram,
        }
    }
}

impl Model {
    pub fn load(trunk: &str, ple: Option<&str>) -> Model {
        let g = Gguf::open(trunk);
        let trunk = (g.path.clone(), g.base);
        let mut t = g.tensors;
        let ple_name = "per_layer_token_embd.weight";
        let handles =
            |p: &str| std::sync::RwLock::new(PleSrc::Read(open_handles(p, false).unwrap()));
        let mut ple_src = t
            .contains_key(ple_name)
            .then(|| (handles(&g.path), g.path.clone(), g.base));
        if let Some(p) = ple {
            let pg = Gguf::open(p);
            if pg.tensors.contains_key(ple_name) {
                ple_src = Some((handles(p), p.to_string(), pg.base));
            }
            t.extend(pg.tensors);
        }
        let kv = &g.kv;
        let a = kv["general.architecture"].clone();
        let arch = match a {
            crate::gguf::Val::S(s) => s,
            _ => unreachable!(),
        };
        assert_eq!(arch, "qwen4exp", "not a Qwen4 GGUF");
        let k = |s: &str| &kv[&format!("{arch}.{s}")];
        let ku = |s: &str| k(s).u() as usize;
        let nextn = kv
            .get(&format!("{arch}.nextn_predict_layers"))
            .map(|v| v.u() as usize)
            .unwrap_or(0);
        let n_layer = ku("block_count") - nextn;
        let ple_layer = kv
            .get(&format!("{arch}.ple.layers"))
            .map(|v| v.arr()[0].u() as usize);
        let arr = |s: &str| -> Vec<u64> { k(s).arr().iter().map(|v| v.u()).collect() };
        let hp = Hp {
            n_embd: ku("embedding_length"),
            hc: ku("hyper_connection.count"),
            n_layer,
            n_head: ku("attention.head_count"),
            n_head_kv: ku("attention.head_count_kv"),
            head_dim: ku("attention.key_length"),
            n_rot: ku("rope.dimension_count"),
            rope_base: k("rope.freq_base").f() as f32,
            eps: k("attention.layer_norm_rms_epsilon").f() as f32,
            n_expert: ku("expert_count"),
            n_used: ku("expert_used_count"),
            d_state: ku("ssm.state_size"),
            n_group: ku("ssm.group_count"),
            dt_rank: ku("ssm.time_step_rank"),
            conv_k: ku("ssm.conv_kernel"),
            recurrent: k("attention.recurrent_layers")
                .arr()
                .iter()
                .map(|v| v.u() != 0)
                .collect(),
            top_k: ku("attention.indexer.top_k"),
            kpool: k("attention.compress_ratios")
                .arr()
                .iter()
                .map(|v| v.u() as usize)
                .max()
                .unwrap_or(0),
            idx_dim: ku("attention.indexer.key_length"),
            idx_heads: ku("attention.indexer.head_count"),
            ple_layer,
            ple_ngram: if ple_layer.is_some() {
                ku("ple.ngram_size")
            } else {
                0
            },
            ple_per_gram: if ple_layer.is_some() {
                ku("ple.heads_per_ngram")
            } else {
                0
            },
            ple_conv_k: if ple_layer.is_some() {
                ku("ple.conv_kernel")
            } else {
                0
            },
            ple_eos: if ple_layer.is_some() {
                ku("ple.eos_token_id") as i64
            } else {
                0
            },
            ple_mult: if ple_layer.is_some() {
                arr("ple.layer_multipliers")
            } else {
                vec![]
            },
            ple_off: if ple_layer.is_some() {
                arr("ple.head_offsets")
            } else {
                vec![]
            },
            ple_vocab: if ple_layer.is_some() {
                arr("ple.head_vocab_sizes")
            } else {
                vec![]
            },
            ple_dim: if ple_layer.is_some() {
                ku("embedding_length_per_layer_input")
            } else {
                0
            },
            n_vocab: t["token_embd.weight"].ne[1],
        };
        if hp.ple_layer.is_some() {
            assert!(
                t.contains_key("per_layer_token_embd.weight"),
                "the PLE table is in a separate file: pass --ple"
            );
        }
        Model {
            hp,
            t,
            trunk,
            ple_src,
        }
    }

    /// Bytes of the PLE table (what `PleMode::Ram` holds in memory).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub fn ple_table_bytes(&self) -> u64 {
        self.t
            .get("per_layer_token_embd.weight")
            .map_or(0, |t| t.data.len() as u64)
    }

    pub fn ple_mode(&self) -> Option<PleMode> {
        self.ple_src
            .as_ref()
            .map(|(s, _, _)| s.read().unwrap().mode())
    }

    /// Switch how PLE rows are read (also while a GPU model uses this one). `Ram` reads the whole
    /// table now (several GB).
    pub fn set_ple_mode(&self, mode: PleMode) -> Result<(), String> {
        let tab = self.w("per_layer_token_embd.weight");
        let (len, ptr) = (tab.data.len(), tab.data.as_ptr() as usize);
        let Some((src, path, base)) = self.ple_src.as_ref() else {
            return Err("the model has no PLE table".into());
        };
        let off0 = (ptr - *base) as u64;
        // drop the old source first, so a table in RAM is not held twice
        *src.write().unwrap() = PleSrc::Mmap;
        let new = match mode {
            PleMode::Read => PleSrc::Read(open_handles(path, false)?),
            PleMode::Direct => PleSrc::Direct(open_handles(path, true)?),
            PleMode::Mmap => PleSrc::Mmap,
            PleMode::Ram => {
                let f = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
                let mut v = vec![0u8; len];
                v.par_chunks_mut(64 << 20)
                    .enumerate()
                    .for_each(|(i, c)| read_at(&f, c, off0 + (i * (64 << 20)) as u64));
                PleSrc::Ram(v)
            }
        };
        *src.write().unwrap() = new;
        Ok(())
    }

    /// Dequantised PLE table rows, `ple_dim` floats each, into out, from the source `PleMode` names.
    /// The default is positioned reads, not the mapping: the rows are scattered over a file of several
    /// GB, and a page fault per row costs far more than a read the OS serves from its cache.
    pub fn ple_embed(&self, rows: &[usize], out: &mut [f32]) {
        let tab = self.w("per_layer_token_embd.weight");
        let rb = tab.row_bytes();
        let (src, _, base) = self.ple_src.as_ref().expect("no PLE table");
        let src = &*src.read().unwrap();
        let off0 = (tab.data.as_ptr() as usize - base) as u64;
        let d = self.hp.ple_dim;
        let ty = tab.ty;
        match src {
            PleSrc::Read(files) | PleSrc::Direct(files) => {
                let direct = matches!(src, PleSrc::Direct(_));
                // one piece of rows per handle, the pieces in parallel
                let per = rows.len().div_ceil(files.len()).max(1);
                out.par_chunks_mut(per * d)
                    .zip(rows.par_chunks(per))
                    .zip(files.par_iter())
                    .for_each(|((out, rows), f)| {
                        let mut buf = vec![0u8; if direct { 3 * SECTOR } else { rb }];
                        for (dst, &r) in out.chunks_mut(d).zip(rows) {
                            let at = off0 + (r * rb) as u64;
                            if direct {
                                let row = read_direct(f, &mut buf, at, rb);
                                crate::quant::dequant(ty, row, dst);
                            } else {
                                read_at(f, &mut buf, at);
                                crate::quant::dequant(ty, &buf, dst);
                            }
                        }
                    });
            }
            PleSrc::Mmap | PleSrc::Ram(_) => {
                let data: &[u8] = match src {
                    PleSrc::Ram(v) => v,
                    _ => tab.data,
                };
                out.par_chunks_mut(d)
                    .zip(rows.par_iter())
                    .with_min_len(64)
                    .for_each(|(dst, &r)| crate::quant::dequant(ty, &data[r * rb..][..rb], dst));
            }
        }
    }

    /// Seconds per `ple_embed` call of `n` random rows, over `reps` calls (fresh rows each call).
    pub fn bench_ple(&self, n: usize, reps: usize, seed: u64) -> f64 {
        let n_rows = self.w("per_layer_token_embd.weight").ne[1];
        let mut x = seed | 1;
        let mut out = vec![0f32; n * self.hp.ple_dim];
        let t = std::time::Instant::now();
        for _ in 0..reps {
            let rows: Vec<usize> = (0..n)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x % n_rows as u64) as usize
                })
                .collect();
            self.ple_embed(&rows, &mut out);
        }
        t.elapsed().as_secs_f64() / reps as f64
    }

    pub fn w(&self, name: &str) -> &Tensor {
        self.t
            .get(name)
            .unwrap_or_else(|| panic!("missing tensor {name}"))
    }
    pub fn wl(&self, il: usize, name: &str) -> &Tensor {
        self.w(&format!("blk.{il}.{name}"))
    }
    fn v(&self, name: &str) -> Vec<f32> {
        vec_of(self.w(name))
    }
    fn vl(&self, il: usize, name: &str) -> Vec<f32> {
        vec_of(self.wl(il, name))
    }

    /// Logits for the positions in `want` (each < tokens.len()), as rows of n_vocab.
    pub fn forward(&self, tokens: &[u32], want: &[usize]) -> Vec<Vec<f32>> {
        let hp = &self.hp;
        let (n, hc, t) = (hp.n_embd, hp.hc, tokens.len());

        // residual: [t][hc][n], every stream starts as the token embedding
        let emb = self.w("token_embd.weight");
        let mut res = vec![0f32; t * hc * n];
        let mut row = vec![0f32; n];
        for (i, &tok) in tokens.iter().enumerate() {
            let rb = emb.row_bytes();
            crate::quant::dequant(
                emb.ty,
                &emb.data[tok as usize * rb..(tok as usize + 1) * rb],
                &mut row,
            );
            for s in 0..hc {
                res[(i * hc + s) * n..(i * hc + s + 1) * n].copy_from_slice(&row);
            }
        }

        for il in 0..hp.n_layer {
            let li = il as isize;
            if Some(il) == hp.ple_layer {
                self.ple(tokens, &mut res);
                trace("ple_out", li, &res, n, hc);
            }
            let (x, inject) = self.hc_mix(&res, t, &format!("blk.{il}.hc_attn"));
            trace("hc_mixed", li, &x, n, t);
            trace("hc_inject", li, &inject, hc, t);
            let out = if hp.recurrent[il] {
                self.gdn(il, &x, t)
            } else {
                self.attn(il, &x, t)
            };
            trace(
                if hp.recurrent[il] {
                    "linear_attn_out"
                } else {
                    "attn_output"
                },
                li,
                &out,
                n,
                t,
            );
            self.hc_combine(&mut res, &out, &inject, t);
            trace("hc_combine", li, &res, n, hc);
            let (x, inject) = self.hc_mix(&res, t, &format!("blk.{il}.hc_ffn"));
            let out = self.moe(il, &x, t);
            trace("ffn_out", li, &out, n, t);
            self.hc_combine(&mut res, &out, &inject, t);
            trace("l_last", li, &res, n, hc);
        }

        // the final hyper-connection mixer is the output norm
        let mut sel = vec![0f32; want.len() * hc * n];
        for (j, &p) in want.iter().enumerate() {
            sel[j * hc * n..(j + 1) * hc * n].copy_from_slice(&res[p * hc * n..(p + 1) * hc * n]);
        }
        let (x, _) = self.hc_mix(&sel, want.len(), "output_hc");
        let logits = matmul(self.w("output.weight"), &x, want.len());
        logits.chunks(hp.n_vocab).map(|c| c.to_vec()).collect()
    }

    /// Grouped RMSNorm, low-rank sigmoid gate, mean over the streams. Returns the [t][n] block input
    /// and the [t][hc] scatter logits (empty for the output mixer, which has none).
    fn hc_mix(&self, res: &[f32], t: usize, pre: &str) -> (Vec<f32>, Vec<f32>) {
        let hp = &self.hp;
        let (n, hc) = (hp.n_embd, hp.hc);
        let norm = self.v(&format!("{pre}_norm.weight"));
        let mut xn = res.to_vec();
        for (k, chunk) in xn.chunks_mut(n).enumerate() {
            let s = k % hc;
            rms_norm(chunk, Some(&norm[s * n..(s + 1) * n]), hp.eps);
        }
        let (lo_w, has_inject) = match self.t.get(&format!("{pre}_down_inject.weight")) {
            Some(w) => (w, true),
            None => (self.w(&format!("{pre}_down.weight")), false),
        };
        let lo_inj = matmul(lo_w, &xn, t);
        let w_out = lo_w.n_out();
        let n_lo = if has_inject { w_out - hc } else { w_out };
        let mut lo = vec![0f32; t * n_lo];
        let mut inject = vec![0f32; if has_inject { t * hc } else { 0 }];
        for i in 0..t {
            for j in 0..n_lo {
                lo[i * n_lo + j] = silu(lo_inj[i * w_out + j] / hc as f32);
            }
            if has_inject {
                for s in 0..hc {
                    inject[i * hc + s] = lo_inj[i * w_out + n_lo + s] / hc as f32;
                }
            }
        }
        let gate = matmul(self.w(&format!("{pre}_up.weight")), &lo, t);
        let mut mixed = vec![0f32; t * n];
        for i in 0..t {
            for s in 0..hc {
                let o = (i * hc + s) * n;
                for d in 0..n {
                    mixed[i * n + d] += xn[o + d] * sigmoid(gate[o + d]);
                }
            }
            mixed[i * n..(i + 1) * n]
                .iter_mut()
                .for_each(|v| *v /= hc as f32);
        }
        (mixed, inject)
    }

    /// Every stream adds the block output, weighted by 2*sigmoid(its scatter logit).
    fn hc_combine(&self, res: &mut [f32], out: &[f32], inject: &[f32], t: usize) {
        let (n, hc) = (self.hp.n_embd, self.hp.hc);
        for i in 0..t {
            for s in 0..hc {
                let w = 2.0 * sigmoid(inject[i * hc + s]);
                let r = &mut res[(i * hc + s) * n..(i * hc + s + 1) * n];
                r.iter_mut()
                    .zip(&out[i * n..(i + 1) * n])
                    .for_each(|(a, b)| *a += b * w);
            }
        }
    }

    /// Gated full attention with partial NeoX RoPE (all M-RoPE sections share the text position).
    fn attn(&self, il: usize, x: &[f32], t: usize) -> Vec<f32> {
        let hp = &self.hp;
        let (nh, nkv, hd) = (hp.n_head, hp.n_head_kv, hp.head_dim);
        let qf = matmul(self.wl(il, "attn_q.weight"), x, t);
        let mut k = matmul(self.wl(il, "attn_k.weight"), x, t);
        let v = matmul(self.wl(il, "attn_v.weight"), x, t);
        let qn = self.vl(il, "attn_q_norm.weight");
        let kn = self.vl(il, "attn_k_norm.weight");
        let mut q = vec![0f32; t * nh * hd];
        let mut gate = vec![0f32; t * nh * hd];
        for i in 0..t {
            for h in 0..nh {
                let src = &qf[i * nh * 2 * hd + h * 2 * hd..];
                let dq = &mut q[(i * nh + h) * hd..(i * nh + h + 1) * hd];
                dq.copy_from_slice(&src[..hd]);
                rms_norm(dq, Some(&qn), hp.eps);
                self.rope(dq, i);
                gate[(i * nh + h) * hd..(i * nh + h + 1) * hd].copy_from_slice(&src[hd..2 * hd]);
            }
            for g in 0..nkv {
                let dk = &mut k[(i * nkv + g) * hd..(i * nkv + g + 1) * hd];
                rms_norm(dk, Some(&kn), hp.eps);
                self.rope(dk, i);
            }
        }
        let sel = self.qsa_select(il, x, t);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut o = vec![0f32; t * nh * hd];
        o.par_chunks_mut(nh * hd).enumerate().for_each(|(i, oi)| {
            let cells: Vec<usize> = match &sel {
                Some(s) => s[i].clone(),
                None => (0..=i).collect(),
            };
            let mut sc = vec![0f32; cells.len()];
            for h in 0..nh {
                let g = h / (nh / nkv);
                let qh = &q[(i * nh + h) * hd..(i * nh + h + 1) * hd];
                let mut mx = f32::NEG_INFINITY;
                for (s, &j) in sc.iter_mut().zip(&cells) {
                    *s = dot(qh, &k[(j * nkv + g) * hd..(j * nkv + g + 1) * hd]) * scale;
                    mx = mx.max(*s);
                }
                let mut sum = 0.0;
                for s in sc.iter_mut() {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                let oh = &mut oi[h * hd..(h + 1) * hd];
                for (s, &j) in sc.iter().zip(&cells) {
                    let vj = &v[(j * nkv + g) * hd..(j * nkv + g + 1) * hd];
                    oh.iter_mut().zip(vj).for_each(|(a, b)| *a += s / sum * b);
                }
                let gh = &gate[(i * nh + h) * hd..(i * nh + h + 1) * hd];
                oh.iter_mut().zip(gh).for_each(|(a, g)| *a *= sigmoid(*g));
            }
        });
        matmul(self.wl(il, "attn_output.weight"), &o, t)
    }

    /// Qwen sparse attention (QSA): the cells each token attends to, or None when every token's
    /// budget covers all of its past. Blocks of `kpool` cells are scored by one pooled key (the mean
    /// of their raw indexer keys, normed, rotated to the block's first position); a token sees the
    /// blocks that end at or before it, keeps the top `top_k / kpool` and its incomplete tail.
    fn qsa_select(&self, il: usize, x: &[f32], t: usize) -> Option<Vec<Vec<usize>>> {
        let hp = &self.hp;
        let kp = hp.kpool;
        // QWEN4_DENSE turns the selection off, to measure what it changes
        if kp == 0 || t / kp <= hp.top_k / kp || std::env::var_os("QWEN4_DENSE").is_some() {
            return None;
        }
        let n_top = hp.top_k / kp;
        let id = hp.idx_dim;
        let nih = hp.idx_heads;
        let k_raw = matmul(self.wl(il, "indexer.k_proj.weight"), x, t);
        let mut qi = matmul(self.wl(il, "indexer.q_proj.weight"), x, t);
        let kn = self.vl(il, "indexer.k_norm.weight");
        let qn = self.vl(il, "indexer.q_norm.weight");
        let n_pool = t / kp;
        let mut pooled = vec![0f32; n_pool * id];
        for b in 0..n_pool {
            let pk = &mut pooled[b * id..(b + 1) * id];
            for m in 0..kp {
                pk.iter_mut()
                    .zip(&k_raw[(b * kp + m) * id..(b * kp + m + 1) * id])
                    .for_each(|(a, v)| *a += v / kp as f32);
            }
            rms_norm(pk, Some(&kn), hp.eps);
            self.rope(pk, b * kp);
        }
        for i in 0..t {
            for h in 0..nih {
                let qh = &mut qi[(i * nih + h) * id..(i * nih + h + 1) * id];
                rms_norm(qh, Some(&qn), hp.eps);
                self.rope(qh, i);
            }
        }
        let w = 1.0 / (id as f32).sqrt();
        Some(
            (0..t)
                .into_par_iter()
                .map(|i| {
                    let nv = (i + 1) / kp;
                    let mut cells: Vec<usize> = if nv <= n_top {
                        (0..nv * kp).collect()
                    } else {
                        let mut sc: Vec<(f32, usize)> = (0..nv)
                            .map(|b| {
                                let pk = &pooled[b * id..(b + 1) * id];
                                let s: f32 = (0..nih)
                                    .map(|h| {
                                        dot(&qi[(i * nih + h) * id..(i * nih + h + 1) * id], pk)
                                            .max(0.0)
                                    })
                                    .sum();
                                (s * w, b)
                            })
                            .collect();
                        sc.select_nth_unstable_by(n_top - 1, |a, b| b.0.partial_cmp(&a.0).unwrap());
                        let mut c: Vec<usize> = sc[..n_top]
                            .iter()
                            .flat_map(|&(_, b)| b * kp..(b + 1) * kp)
                            .collect();
                        c.sort_unstable();
                        c
                    };
                    cells.extend(nv * kp..=i); // the tail, at most kpool - 1 cells
                    cells
                })
                .collect(),
        )
    }

    fn rope(&self, x: &mut [f32], pos: usize) {
        let nr = self.hp.n_rot;
        for i in 0..nr / 2 {
            let theta = pos as f32 * self.hp.rope_base.powf(-((2 * i) as f32) / nr as f32);
            let (s, c) = theta.sin_cos();
            let (a, b) = (x[i], x[i + nr / 2]);
            x[i] = a * c - b * s;
            x[i + nr / 2] = a * s + b * c;
        }
    }

    /// Gated DeltaNet: causal conv, l2-normed q/k, delta-rule state per value head, gated RMSNorm.
    fn gdn(&self, il: usize, x: &[f32], t: usize) -> Vec<f32> {
        let hp = &self.hp;
        let (ds, nk, nv) = (hp.d_state, hp.n_group, hp.dt_rank);
        let key_dim = ds * nk;
        let val_dim = ds * nv;
        let ch = 2 * key_dim + val_dim;
        let qkvz = matmul(self.wl(il, "attn_qkv_gate.weight"), x, t);
        let wz = ch + val_dim;
        let ba = matmul(self.wl(il, "ssm_beta_alpha.weight"), x, t);
        let dt = self.vl(il, "ssm_dt.bias");
        let a = self.vl(il, "ssm_a");
        let cw = self.vl(il, "ssm_conv1d.weight"); // [k, ch]: w[c*K + k]
        let kk = hp.conv_k;

        // conv over time per channel, then silu
        let mut y = vec![0f32; t * ch];
        for i in 0..t {
            for c in 0..ch {
                let mut s = 0.0;
                for k in 0..kk {
                    let ti = i as isize - (kk - 1) as isize + k as isize;
                    if ti >= 0 {
                        s += cw[c * kk + k] * qkvz[ti as usize * wz + c];
                    }
                }
                y[i * ch + c] = silu(s);
            }
        }
        // l2 norm of each q and k head: x / sqrt(sum x^2 + eps)
        for i in 0..t {
            for hh in 0..2 * nk {
                let v = &mut y[i * ch + hh * ds..i * ch + (hh + 1) * ds];
                let s = 1.0 / (v.iter().map(|a| a * a).sum::<f32>() + hp.eps).sqrt();
                v.iter_mut().for_each(|a| *a *= s);
            }
        }

        let scale = 1.0 / (ds as f32).sqrt();
        let norm = self.vl(il, "ssm_norm.weight");
        let mut o = vec![0f32; t * val_dim];
        // one value head per task; o is written per (token, head), so collect then scatter
        let heads: Vec<Vec<f32>> = (0..nv)
            .into_par_iter()
            .map(|h| {
                let kh = h % nk;
                let mut m = vec![0f32; ds * ds]; // m[j*ds + i] = S[i][j]
                let mut out = vec![0f32; t * ds];
                let mut delta = vec![0f32; ds];
                for i in 0..t {
                    let q = &y[i * ch + kh * ds..i * ch + (kh + 1) * ds];
                    let k = &y[i * ch + key_dim + kh * ds..i * ch + key_dim + (kh + 1) * ds];
                    let v = &y[i * ch + 2 * key_dim + h * ds..i * ch + 2 * key_dim + (h + 1) * ds];
                    let beta = sigmoid(ba[i * 2 * nv + h]);
                    let g = softplus(ba[i * 2 * nv + nv + h] + dt[h]) * a[h];
                    let decay = g.exp();
                    m.iter_mut().for_each(|s| *s *= decay);
                    for j in 0..ds {
                        delta[j] = (v[j] - dot(&m[j * ds..(j + 1) * ds], k)) * beta;
                    }
                    for j in 0..ds {
                        let d = delta[j];
                        m[j * ds..(j + 1) * ds]
                            .iter_mut()
                            .zip(k)
                            .for_each(|(s, kv)| *s += kv * d);
                    }
                    for j in 0..ds {
                        out[i * ds + j] = dot(&m[j * ds..(j + 1) * ds], q) * scale;
                    }
                }
                out
            })
            .collect();
        for i in 0..t {
            for (h, hv) in heads.iter().enumerate() {
                let dst = &mut o[i * val_dim + h * ds..i * val_dim + (h + 1) * ds];
                dst.copy_from_slice(&hv[i * ds..(i + 1) * ds]);
                rms_norm(dst, Some(&norm), hp.eps);
                let z = &qkvz[i * wz + ch + h * ds..i * wz + ch + (h + 1) * ds];
                dst.iter_mut().zip(z).for_each(|(a, z)| *a *= sigmoid(*z));
            }
        }
        trace("final_output", il as isize, &o, val_dim, t);
        matmul(self.wl(il, "ssm_out.weight"), &o, t)
    }

    /// Softmax router, top-k renormalised, SwiGLU experts, plus a sigmoid-gated shared expert.
    fn moe(&self, il: usize, x: &[f32], t: usize) -> Vec<f32> {
        let hp = &self.hp;
        let n = hp.n_embd;
        let logits = matmul(self.wl(il, "ffn_gate_inp.weight"), x, t);
        let mut by_expert: Vec<Vec<(usize, f32)>> = vec![vec![]; hp.n_expert];
        for i in 0..t {
            let l = &logits[i * hp.n_expert..(i + 1) * hp.n_expert];
            let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let p: Vec<f32> = l.iter().map(|v| (v - mx).exp()).collect();
            let sum: f32 = p.iter().sum();
            let mut idx: Vec<usize> = (0..hp.n_expert).collect();
            idx.sort_by(|a, b| p[*b].partial_cmp(&p[*a]).unwrap());
            let top = &idx[..hp.n_used];
            let wsum: f32 = top
                .iter()
                .map(|e| p[*e] / sum)
                .sum::<f32>()
                .max(6.103_515_6e-5);
            for &e in top {
                by_expert[e].push((i, p[e] / sum / wsum));
            }
        }
        let gate = self.wl(il, "ffn_gate_exps.weight");
        let up = self.wl(il, "ffn_up_exps.weight");
        let down = self.wl(il, "ffn_down_exps.weight");
        let parts: Vec<(usize, Vec<f32>)> = by_expert
            .par_iter()
            .enumerate()
            .filter(|(_, toks)| !toks.is_empty())
            .map(|(e, toks)| {
                let te = toks.len();
                let mut xe = vec![0f32; te * n];
                for (j, (i, _)) in toks.iter().enumerate() {
                    xe[j * n..(j + 1) * n].copy_from_slice(&x[i * n..(i + 1) * n]);
                }
                let g = matmul_slice(gate, e, &xe, te);
                let u = matmul_slice(up, e, &xe, te);
                let hdn: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
                (e, matmul_slice(down, e, &hdn, te))
            })
            .collect();
        let mut out = vec![0f32; t * n];
        for (e, y) in parts {
            for (j, (i, w)) in by_expert[e].iter().enumerate() {
                out[i * n..(i + 1) * n]
                    .iter_mut()
                    .zip(&y[j * n..(j + 1) * n])
                    .for_each(|(a, b)| *a += w * b);
            }
        }
        trace("ffn_moe_out", il as isize, &out, n, t);
        // shared expert
        let g = matmul(self.wl(il, "ffn_gate_shexp.weight"), x, t);
        let u = matmul(self.wl(il, "ffn_up_shexp.weight"), x, t);
        let hdn: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
        let sh = matmul(self.wl(il, "ffn_down_shexp.weight"), &hdn, t);
        let sg = self.vl(il, "ffn_gate_inp_shexp.weight");
        for i in 0..t {
            let w = sigmoid(dot(&sg, &x[i * n..(i + 1) * n]));
            out[i * n..(i + 1) * n]
                .iter_mut()
                .zip(&sh[i * n..(i + 1) * n])
                .for_each(|(a, b)| *a += w * b);
        }
        out
    }

    /// Table rows for each token: n-gram hashes over the token and its predecessors, EOS cuts.
    pub fn ple_rows(&self, tokens: &[u32]) -> Vec<usize> {
        let hp = &self.hp;
        let n_heads = (hp.ple_ngram - 1) * hp.ple_per_gram;
        let mut rows = vec![0usize; tokens.len() * n_heads];
        for i in 0..tokens.len() {
            let mut ctx = vec![0i64; hp.ple_ngram];
            ctx[0] = tokens[i] as i64;
            let mut cut = false;
            for s in 1..hp.ple_ngram {
                let tk: i64 = if cut || i < s {
                    -1
                } else {
                    tokens[i - s] as i64
                };
                cut = cut || tk < 0 || tk == hp.ple_eos;
                ctx[s] = if cut { hp.ple_eos } else { tk };
            }
            for ng in 2..=hp.ple_ngram {
                let mut mixed = (ctx[0] as u64).wrapping_mul(hp.ple_mult[0]);
                for (c, mu) in ctx[1..ng].iter().zip(&hp.ple_mult[1..ng]) {
                    mixed ^= (*c as u64).wrapping_mul(*mu);
                }
                for g in 0..hp.ple_per_gram {
                    let h = (ng - 2) * hp.ple_per_gram + g;
                    rows[i * n_heads + h] = (mixed % hp.ple_vocab[h] + hp.ple_off[h]) as usize;
                }
            }
        }
        rows
    }

    /// The PLE block: gather, key/value projections, a per-stream sigmoid gate against the residual,
    /// and a dilated causal depthwise conv over the gated value.
    fn ple(&self, tokens: &[u32], res: &mut [f32]) {
        let hp = &self.hp;
        let il = hp.ple_layer.unwrap();
        let (n, hc, t) = (hp.n_embd, hp.hc, tokens.len());
        let hcd = n * hc;
        let rows = self.ple_rows(tokens);
        let n_heads = rows.len() / t;
        let ed = n_heads * hp.ple_dim;
        let mut emb = vec![0f32; t * ed];
        self.ple_embed(&rows, &mut emb);
        trace("ple_embd", -1, &emb, ed, t);
        let key = matmul(self.wl(il, "ple_key.weight"), &emb, t);
        let value = matmul(self.wl(il, "ple_value.weight"), &emb, t);
        let nk = self.vl(il, "ple_norm_key.weight");
        let nq = self.vl(il, "ple_norm_query.weight");
        let nc = self.vl(il, "ple_norm_conv.weight");
        let cw = self.vl(il, "ple_conv1d.weight"); // [K, 1, hcd]: w[c*K + k]
        let kk = hp.ple_conv_k;
        let dil = hp.ple_ngram;

        let mut gates = vec![0f32; t * hc];
        let mut gated = vec![0f32; t * hcd];
        let mut normed = vec![0f32; t * hcd];
        for i in 0..t {
            for s in 0..hc {
                let mut kv = key[i * hcd + s * n..i * hcd + (s + 1) * n].to_vec();
                rms_norm(&mut kv, Some(&nk[s * n..(s + 1) * n]), hp.eps);
                let mut qv = res[i * hcd + s * n..i * hcd + (s + 1) * n].to_vec();
                rms_norm(&mut qv, Some(&nq[s * n..(s + 1) * n]), hp.eps);
                let sc = dot(&kv, &qv) / (n as f32).sqrt();
                let mag = sc.abs().max(1e-6).sqrt();
                let sgn = if sc > 0.0 {
                    1.0
                } else if sc < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let g = sigmoid(sgn * mag);
                gates[i * hc + s] = g;
                let dst = &mut gated[i * hcd + s * n..i * hcd + (s + 1) * n];
                dst.iter_mut()
                    .zip(&value[i * n..(i + 1) * n])
                    .for_each(|(a, v)| *a = v * g);
                let nd = &mut normed[i * hcd + s * n..i * hcd + (s + 1) * n];
                nd.copy_from_slice(dst);
                rms_norm(nd, Some(&nc[s * n..(s + 1) * n]), hp.eps);
            }
        }
        trace("ple_gate", il as isize, &gates, 1, hc);
        trace("ple_gated_value", il as isize, &gated, n, hc);
        let mut conv = vec![0f32; t * hcd];
        for i in 0..t {
            for c in 0..hcd {
                let mut s = 0.0;
                for k in 0..kk {
                    let back = (kk - 1 - k) * dil;
                    if i >= back {
                        s += cw[c * kk + k] * normed[(i - back) * hcd + c];
                    }
                }
                conv[i * hcd + c] = silu(s);
                res[i * hcd + c] += gated[i * hcd + c] + conv[i * hcd + c];
            }
        }
        trace("ple_conv_out", il as isize, &conv, n, hc);
    }
}

/// Handles the PLE table is read through at once.
const PLE_HANDLES: usize = 16;

/// The alignment unbuffered reads need (offset, length and buffer): 4096 covers 512-byte and 4K
/// sectors.
pub(crate) const SECTOR: usize = 4096;

/// The file opened for reading, unbuffered (FILE_FLAG_NO_BUFFERING / O_DIRECT) when `direct`: reads
/// then go straight from the disk to the buffer and leave nothing in the OS file cache.
pub(crate) fn open_file(path: &str, direct: bool) -> std::io::Result<std::fs::File> {
    let mut o = std::fs::OpenOptions::new();
    o.read(true);
    if direct {
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            o.custom_flags(0x2000_0000); // FILE_FLAG_NO_BUFFERING
        }
        #[cfg(all(unix, any(target_arch = "x86_64", target_arch = "x86")))]
        {
            use std::os::unix::fs::OpenOptionsExt;
            o.custom_flags(0o40000); // O_DIRECT
        }
        #[cfg(not(any(windows, all(unix, any(target_arch = "x86_64", target_arch = "x86")))))]
        return Err(std::io::Error::other("direct reads are not supported here"));
    }
    o.open(path)
}

/// PLE_HANDLES handles on the file, unbuffered when `direct`.
fn open_handles(path: &str, direct: bool) -> Result<Vec<std::fs::File>, String> {
    (0..PLE_HANDLES)
        .map(|_| open_file(path, direct).map_err(|e| format!("{path}: {e}")))
        .collect()
}

/// The `len` bytes at `at`, read unbuffered: the aligned sectors that hold them go into `buf`
/// (3 sectors, so an aligned window of two fits whatever buf's address). In general buf needs
/// `len + 3 * SECTOR` bytes.
pub(crate) fn read_direct<'a>(
    f: &std::fs::File,
    buf: &'a mut [u8],
    at: u64,
    len: usize,
) -> &'a [u8] {
    let a = buf.as_ptr().align_offset(SECTOR);
    let start = at & !(SECTOR as u64 - 1);
    let skip = (at - start) as usize;
    let span = (skip + len).div_ceil(SECTOR) * SECTOR;
    let win = &mut buf[a..a + span];
    let mut done = 0;
    while done < skip + len {
        #[cfg(windows)]
        let n = {
            use std::os::windows::fs::FileExt;
            f.seek_read(&mut win[done..], start + done as u64)
        };
        #[cfg(unix)]
        let n = {
            use std::os::unix::fs::FileExt;
            f.read_at(&mut win[done..], start + done as u64)
        };
        let n = n.expect("unbuffered read");
        assert!(n > 0, "unbuffered read past the end of the file");
        done += n;
    }
    &win[skip..skip + len]
}

/// Fill buf from the file at offset `at`.
fn read_at(f: &std::fs::File, buf: &mut [u8], at: u64) {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < buf.len() {
            let n = f
                .seek_read(&mut buf[done..], at + done as u64)
                .expect("reading the PLE table");
            assert!(n > 0, "the PLE table is cut short");
            done += n;
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        f.read_exact_at(buf, at).expect("reading the PLE table");
    }
}
