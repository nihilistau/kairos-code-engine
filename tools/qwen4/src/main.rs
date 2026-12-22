//! qwen4: the Qwen4 forward pass, as a CPU reference and a CUDA decoder, checked against llama.cpp.
//!
//!   qwen4 --model trunk.gguf --ple ple.gguf --kl-base logits.bin [--chunks N]
//!       compares with the log-probs `llama-perplexity --kl-divergence-base` saved, chunk by chunk
//!   qwen4 --model trunk.gguf --ple ple.gguf --tokens 1,2,3
//!       prints the top next tokens after a token sequence
//!   qwen4 --model trunk.gguf --tokenize "text"
//!       prints the token ids, to check the tokenizer against llama-tokenize
//!
//!   qwen4 serve --model trunk.gguf --ple ple.gguf [--ram-experts] [--ctx N] [--kv q8] [--port 8090]
//!               [--slot-save-path dir] [--profile file [--preset name]]
//!   qwen4 tune --model trunk.gguf --ple ple.gguf [--out file]
//!       measures this machine and writes a run profile (default: next to the model,
//!       `<trunk>.profile.json`) with compact (32k), balanced (128k) and ultra (256k) presets
//!       a chat server with OpenAI and Anthropic endpoints (built with `--features cuda`; see server.rs)
//!
//! With `--gpu` (built with `--features cuda`) the same checks run on the GPU decoder, one token at a
//! time; `--decode N` then also times N greedy tokens after the prompt (`--force ids`: those tokens
//! instead, for comparing runs). GPU options: `--ctx N` (KV
//! cells, default 8192), `--kv f16|q8|q4` (how the KV cache stores values, default f16), `--expert-mib N` (VRAM for the expert cache, default all that is left less
//! 512 MiB), `--ram-experts` (read every routed expert into RAM at start, page-locked where the driver
//! allows; without it a cache miss reads the model file; `--no-ram-experts` overrides a profile),
//! `--load-mode direct|buffered` (how routed experts are read from the trunk: unbuffered, the default,
//! or through the OS file cache), `--cpu-experts N` (with `--ram-experts`: compute the experts a token
//! misses in VRAM on N CPU threads instead of waiting for them to be copied in; the most used ones
//! still move into VRAM in the background), `--ple-mode read|direct|mmap|ram` (how PLE rows are read), `--profile file [--preset name]`
//! (settings from `qwen4 tune`; flags override them). `--bench-ple` times the PLE modes.

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
mod anthropic;
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
mod chat;
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
mod cpu_moe;
#[cfg(feature = "cuda")]
mod cuda;
mod gguf;
#[cfg(feature = "cuda")]
mod gpu;
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
mod json_guard;
mod model;
mod ops;
mod quant;
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
mod sample;
#[cfg(feature = "cuda")]
mod server;
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
mod spec;
mod tokenizer;
#[cfg(feature = "cuda")]
mod tune;

use std::time::Instant;

/// Run settings: a profile's preset (`--profile file [--preset name]`, as `qwen4 tune` writes it),
/// then the flags, which win.
#[derive(Default)]
struct Settings {
    ctx: Option<usize>,
    kv: Option<String>,
    ram_experts: Option<bool>,
    expert_mib: Option<usize>,
    ple_mode: Option<String>,
}

fn settings(args: &[String]) -> Result<Settings, String> {
    let mut s = Settings::default();
    if let Some(path) = arg(args, "--profile") {
        let v: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?,
        )
        .map_err(|e| format!("{path}: {e}"))?;
        let name = arg(args, "--preset")
            .or_else(|| v["default"].as_str().map(String::from))
            .ok_or(format!("{path}: no --preset and no default"))?;
        let p = &v["presets"][&name];
        if p.get("kv").is_none() {
            return Err(format!(
                "{path}: no preset {name:?} that starts on this machine"
            ));
        }
        s.ctx = p["ctx"].as_u64().map(|v| v as usize);
        s.kv = p["kv"].as_str().map(String::from);
        s.ram_experts = p["ram_experts"].as_bool();
        s.expert_mib = p["expert_mib"].as_u64().map(|v| v as usize);
        s.ple_mode = p["ple_mode"].as_str().map(String::from);
    }
    let num = |k: &str| -> Result<Option<usize>, String> {
        arg(args, k)
            .map(|v| v.parse().map_err(|_| format!("{k} {v}: not a number")))
            .transpose()
    };
    if let Some(v) = num("--ctx")? {
        s.ctx = Some(v);
    }
    if let Some(v) = num("--expert-mib")? {
        s.expert_mib = Some(v);
    }
    if let Some(v) = arg(args, "--kv") {
        s.kv = Some(v);
    }
    if let Some(v) = arg(args, "--ple-mode") {
        s.ple_mode = Some(v);
    }
    if args.iter().any(|a| a == "--ram-experts") {
        s.ram_experts = Some(true);
    }
    if args.iter().any(|a| a == "--no-ram-experts") {
        s.ram_experts = Some(false);
    }
    Ok(s)
}

#[cfg(feature = "cuda")]
fn kv_of(s: &Settings) -> gpu::Kv {
    s.kv.as_deref().map_or(gpu::Kv::F16, |v| {
        gpu::Kv::parse(v).unwrap_or_else(|| panic!("--kv {v}: expected f16, q8 or q4"))
    })
}

fn fail(e: String) -> ! {
    eprintln!("error: {e}");
    std::process::exit(1)
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn log_softmax(l: &[f32]) -> Vec<f64> {
    let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = l.iter().map(|v| (*v as f64 - mx).exp()).sum::<f64>().ln() + mx;
    l.iter().map(|v| *v as f64 - lse).collect()
}

fn top(lp: &[f64], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..lp.len()).collect();
    idx.select_nth_unstable_by(k, |a, b| lp[*b].partial_cmp(&lp[*a]).unwrap());
    idx.truncate(k);
    idx.sort_by(|a, b| lp[*b].partial_cmp(&lp[*a]).unwrap());
    idx
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model_path = arg(&args, "--model").unwrap_or_default();
    let ple = arg(&args, "--ple");
    if let Some(text) = arg(&args, "--tokenize") {
        let tk = tokenizer::Tokenizer::from_gguf(&gguf::Gguf::open(&model_path));
        let ids = tk.encode(&text);
        println!("{ids:?}");
        assert_eq!(tk.decode(&ids), text, "decode does not round-trip");
        return;
    }
    if let Some(f) = arg(&args, "--render") {
        // {"messages": [...], "tools": [...], "effort": "high"} -> the prompt with its generation prompt
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(f).unwrap()).unwrap();
        let none = vec![];
        let (p, g) = chat::render(
            v["messages"].as_array().unwrap(),
            v.get("tools").and_then(|t| t.as_array()).unwrap_or(&none),
            v["effort"].as_str().unwrap_or("high"),
        )
        .unwrap();
        print!("{p}{g}");
        return;
    }
    #[cfg(feature = "cuda")]
    if args.iter().any(|a| a == "--bench-kernels") {
        gpu::bench_kernels();
        return;
    }
    let t0 = Instant::now();
    let m = model::Model::load(&model_path, ple.as_deref());
    if args.iter().any(|a| a == "--bench-cpu-moe") {
        let threads: usize = arg(&args, "--threads").map_or(6, |v| v.parse().unwrap());
        bench_cpu_moe(&m, threads);
        return;
    }
    if args.iter().any(|a| a == "--bench-ple") {
        // rows per call: one decode token, one 256-token prefill chunk
        // fresh rows for each mode, so none is served from what another one read into the OS cache
        for (i, mode) in model::PleMode::ALL.into_iter().enumerate() {
            let t = Instant::now();
            if let Err(e) = m.set_ple_mode(mode) {
                println!("{:7} {e}", mode.name());
                continue;
            }
            let setup = t.elapsed().as_secs_f64();
            let seed = 1000 * (i as u64 + 1) + std::process::id() as u64;
            let dec = m.bench_ple(16, 2000, seed);
            let pre = m.bench_ple(256 * 16, 20, seed + 1);
            println!(
                "{:7} setup {setup:6.2} s, 16 rows {:8.1} us, 4096 rows {:7.2} ms",
                mode.name(),
                dec * 1e6,
                pre * 1e3
            );
        }
        return;
    }
    #[cfg(feature = "cuda")]
    if args.get(1).map(String::as_str) == Some("tune") {
        let tk = tokenizer::Tokenizer::from_gguf(&gguf::Gguf::open(&model_path));
        let out = arg(&args, "--out").unwrap_or_else(|| {
            let p = std::path::Path::new(&model_path);
            p.with_extension("profile.json")
                .to_string_lossy()
                .into_owned()
        });
        tune::run(&m, &tk, &out).unwrap_or_else(|e| fail(e));
        return;
    }
    let st = settings(&args).unwrap_or_else(|e| fail(e));
    if let Some(mode) = &st.ple_mode {
        let mode = model::PleMode::parse(mode).unwrap_or_else(|| {
            fail(format!(
                "--ple-mode {mode}: expected read, direct, mmap or ram"
            ))
        });
        m.set_ple_mode(mode).unwrap_or_else(|e| fail(e));
    }
    #[cfg(feature = "cuda")]
    if let Some(mode) = arg(&args, "--load-mode") {
        match mode.as_str() {
            "direct" => gpu::set_load_direct(true),
            "buffered" => gpu::set_load_direct(false),
            _ => fail(format!("--load-mode {mode}: expected direct or buffered")),
        }
    }
    #[cfg(feature = "cuda")]
    if let Some(v) = arg(&args, "--cpu-experts").or_else(|| std::env::var("QWEN4_CPU_EXPERTS").ok())
    {
        match v.parse() {
            Ok(n) => gpu::set_cpu_experts(n),
            Err(_) => fail(format!("--cpu-experts {v}: expected a thread count")),
        }
    }
    #[cfg(feature = "cuda")]
    if let Some(v) = arg(&args, "--draft") {
        match v.parse() {
            Ok(n) => gpu::set_draft(n),
            Err(_) => fail(format!("--draft {v}: expected a number of tokens")),
        }
    }
    #[cfg(feature = "cuda")]
    if args.get(1).map(String::as_str) == Some("serve") {
        let tk = tokenizer::Tokenizer::from_gguf(&gguf::Gguf::open(&model_path));
        let m: &'static model::Model = Box::leak(Box::new(m));
        let num = |k: &str, d: usize| arg(&args, k).map(|s| s.parse().unwrap()).unwrap_or(d);
        server::serve(
            m,
            tk,
            server::Opts {
                host: arg(&args, "--host").unwrap_or("127.0.0.1".into()),
                port: num("--port", 8090) as u16,
                alias: arg(&args, "--alias").unwrap_or("qwen4-35b".into()),
                ctx: st.ctx.unwrap_or(32768),
                kv: kv_of(&st),
                expert_mib: st.expert_mib.unwrap_or(0),
                ram_experts: st.ram_experts.unwrap_or(false),
                slot_dir: arg(&args, "--slot-save-path").map(Into::into),
            },
        );
        return;
    }
    eprintln!(
        "loaded in {:.1} s: {} layers, vocab {}, PLE {}",
        t0.elapsed().as_secs_f32(),
        m.hp.n_layer,
        m.hp.n_vocab,
        m.ple_mode().map_or("none", |p| p.name())
    );

    let use_gpu = args.iter().any(|a| a == "--gpu");
    #[cfg(feature = "cuda")]
    let mut gm = use_gpu.then(|| {
        let ctx = st.ctx.unwrap_or(8192);
        let mib = st.expert_mib.unwrap_or(0);
        let t = Instant::now();
        let g = gpu::GpuModel::new(&m, ctx, kv_of(&st), mib, st.ram_experts.unwrap_or(false))
            .unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1)
            });
        eprintln!(
            "gpu ready in {:.1} s: ctx {ctx}, {} expert slots ({} lent by the KV cache)",
            t.elapsed().as_secs_f32(),
            g.n_slots(),
            g.lent_slots().1
        );
        g
    });
    #[cfg(not(feature = "cuda"))]
    assert!(!use_gpu, "built without the cuda feature");
    // logits at positions `want` of a fresh sequence
    #[allow(unused_mut)]
    let mut run = |toks: &[u32], want: &[usize]| -> Vec<Vec<f32>> {
        #[cfg(feature = "cuda")]
        if let Some(g) = gm.as_mut() {
            g.reset();
            return g.prefill(toks, want);
        }
        m.forward(toks, want)
    };

    if let Some(toks) = arg(&args, "--tokens") {
        let toks: Vec<u32> = toks.split(',').map(|s| s.trim().parse().unwrap()).collect();
        let t1 = Instant::now();
        let l = run(&toks, &[toks.len() - 1]);
        let lp = log_softmax(&l[0]);
        eprintln!(
            "{} tokens in {:.1} s",
            toks.len(),
            t1.elapsed().as_secs_f32()
        );
        for i in top(&lp, 10) {
            println!("{i}\t{:.4}", lp[i].exp());
        }
        #[cfg(feature = "cuda")]
        if args.iter().any(|a| a == "--check-draft") {
            let g = gm.as_mut().expect("--check-draft needs --gpu");
            let next = arg(&args, "--force").expect("--check-draft needs --force");
            let next: Vec<u32> = next.split(',').map(|s| s.trim().parse().unwrap()).collect();
            check_draft(g, &toks, &next);
            return;
        }
        #[cfg(feature = "cuda")]
        if let (Some(g), Some(nd)) = (gm.as_mut(), arg(&args, "--decode")) {
            let nd: usize = nd.parse().unwrap();
            // `--force a,b,c`: decode these tokens instead of the greedy choice, so that runs being
            // compared do the same work
            let force: Vec<u32> = arg(&args, "--force")
                .map(|f| f.split(',').map(|s| s.trim().parse().unwrap()).collect())
                .unwrap_or_default();
            let mut next = force.first().copied().unwrap_or(top(&lp, 1)[0] as u32);
            let mut gen = vec![next];
            let ((h0, m0), c0, w0) = (g.hit_miss(), g.stats.copy_s, g.stats.wait_s);
            let (a0, ct0) = (g.cpu_moved(), g.cpu_times());
            g.kernel_times();
            let t2 = Instant::now();
            // QWEN4_DUMP_LOGITS=file saves each decode step's log-probs; QWEN4_CMP_LOGITS=file
            // compares this run's against such a file (same --force tokens): KL and top-1 agreement
            let dump = std::env::var("QWEN4_DUMP_LOGITS").ok();
            let cmp = std::env::var("QWEN4_CMP_LOGITS")
                .ok()
                .map(|f| std::fs::read(f).expect("QWEN4_CMP_LOGITS"));
            let mut dumped: Vec<u8> = vec![];
            let (mut kl_sum, mut kl_max, mut agree, mut nk) = (0f64, 0f64, 0usize, 0usize);
            for i in 1..nd {
                let l = g.step(next);
                if dump.is_some() || cmp.is_some() {
                    let lo = log_softmax(&l);
                    if dump.is_some() {
                        dumped.extend(lo.iter().flat_map(|v| (*v as f32).to_le_bytes()));
                    }
                    if let Some(b) = &cmp {
                        let nvb = lo.len() * 4;
                        if let Some(rec) = b.get((i - 1) * nvb..i * nvb) {
                            let lb: Vec<f64> = rec
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .map(|c| f32::from_le_bytes(*c) as f64)
                                .collect();
                            let kl: f64 = lb
                                .iter()
                                .zip(&lo)
                                .filter(|(b, _)| **b > -30.0)
                                .map(|(b, o)| b.exp() * (b - o))
                                .sum();
                            if i <= 12 || kl > 0.1 {
                                eprintln!("  step {i}: KL {kl:.5}");
                            }
                            kl_sum += kl;
                            kl_max = kl_max.max(kl);
                            agree += (top(&lb, 1)[0] == top(&lo, 1)[0]) as usize;
                            nk += 1;
                        }
                    }
                }
                next = force.get(i).copied().unwrap_or_else(|| {
                    l.iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                        .unwrap()
                        .0 as u32
                });
                gen.push(next);
            }
            let dt = t2.elapsed().as_secs_f32();
            let (h1, m1) = g.hit_miss();
            let (h, mi) = (h1 - h0, m1 - m0);
            eprintln!(
                "decode: {} tokens in {:.2} s = {:.2} tok/s; expert cache hits {:.1}%",
                nd - 1,
                dt,
                (nd - 1) as f32 / dt,
                100.0 * h as f32 / (h + mi).max(1) as f32
            );
            eprintln!(
                "  per token: {:.1} misses, {:.1} ms copying experts, {:.1} ms waiting on the GPU",
                mi as f64 / (nd - 1) as f64,
                1e3 * (g.stats.copy_s - c0) / (nd - 1) as f64,
                1e3 * (g.stats.wait_s - w0) / (nd - 1) as f64
            );
            if let Some(f) = &dump {
                std::fs::write(f, &dumped).expect("QWEN4_DUMP_LOGITS");
            }
            if nk > 0 {
                eprintln!(
                    "  vs QWEN4_CMP_LOGITS over {nk} steps: mean KL {:.6}, max KL {:.6}, top-1 same {:.1}%",
                    kl_sum / nk as f64,
                    kl_max,
                    100.0 * agree as f64 / nk as f64
                );
            }
            if let (Some(a0), Some(a1)) = (a0, g.cpu_moved()) {
                eprintln!(
                    "  misses computed on the CPU; {:.1} per token moved into VRAM",
                    (a1 - a0) as f64 / (nd - 1) as f64
                );
            }
            if let (Some((b0, w0)), Some((b1, w1))) = (ct0, g.cpu_times()) {
                let ms = |s: f64| 1e3 * s / (nd - 1) as f64;
                eprintln!(
                    "  per token: CPU busy {:.2} ms, GPU waiting for it {:.2} ms",
                    ms(b1 - b0),
                    ms(w1 - w0)
                );
            }
            for (name, k, ms) in g.kernel_times() {
                let t = (nd - 1) as f64;
                eprintln!(
                    "  {name:24} {:6.1} a token {:8.3} ms a token {:7.1} us each",
                    k as f64 / t,
                    ms / t,
                    1e3 * ms / k as f64
                );
            }
            if std::env::var_os("QWEN4_CHECK_CACHE").is_some() {
                if let Some((v, r, bad)) = g.check_cache() {
                    eprintln!("  cache check: {v} experts in VRAM, {r} in RAM, {bad} wrong");
                }
            }
            println!("{gen:?}");
        }
        return;
    }

    let base = arg(&args, "--kl-base").expect("--kl-base logits.bin or --tokens");
    let b = std::fs::read(&base).unwrap();
    assert_eq!(&b[0..8], b"_logits_");
    let rd = |o: usize| i32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let n_ctx = rd(8) as usize;
    let n_vocab = rd(12) as usize;
    let n_chunk = rd(16) as usize;
    assert_eq!(n_vocab, m.hp.n_vocab);
    let toks: Vec<u32> = (0..n_chunk * n_ctx)
        .map(|i| rd(20 + 4 * i) as u32)
        .collect();
    let nv = 2 * n_vocab.div_ceil(2) + 4;
    let first = n_ctx / 2;
    let per_chunk = n_ctx - 1 - first;
    let mut off = 20 + 4 * n_chunk * n_ctx;
    let chunks = arg(&args, "--chunks")
        .map(|s| s.parse().unwrap())
        .unwrap_or(n_chunk)
        .min(n_chunk);

    let (mut nll, mut nll_b, mut kl_sum, mut kl_max, mut same, mut n) =
        (0f64, 0f64, 0f64, 0f64, 0usize, 0usize);
    for c in 0..chunks {
        let tk = &toks[c * n_ctx..(c + 1) * n_ctx];
        let want: Vec<usize> = (first..n_ctx - 1).collect();
        let t1 = Instant::now();
        let logits = run(tk, &want);
        let (mut c_nll, mut c_kl) = (0f64, 0f64);
        for (j, &p) in want.iter().enumerate() {
            let rec = &b[off + j * nv * 2..off + (j + 1) * nv * 2];
            let scale = f32::from_le_bytes(rec[0..4].try_into().unwrap()) as f64;
            let min_lp = f32::from_le_bytes(rec[4..8].try_into().unwrap()) as f64;
            let lb: Vec<f64> = (0..n_vocab)
                .map(|i| {
                    min_lp + scale * u16::from_le_bytes([rec[8 + 2 * i], rec[9 + 2 * i]]) as f64
                })
                .collect();
            let lo = log_softmax(&logits[j]);
            let next = tk[p + 1] as usize;
            // as llama-perplexity: the base entries below -16 are what the compression dropped
            let kl: f64 = lb
                .iter()
                .zip(&lo)
                .filter(|(b, _)| **b > -16.0)
                .map(|(b, o)| b.exp() * (b - o))
                .sum();
            nll -= lo[next];
            nll_b -= lb[next];
            c_nll -= lo[next];
            c_kl += kl;
            kl_sum += kl;
            kl_max = kl_max.max(kl);
            if top(&lb, 1)[0] == top(&lo, 1)[0] {
                same += 1;
            }
            n += 1;
        }
        off += per_chunk * nv * 2;
        eprintln!(
            "chunk {}: ppl {:.4}, mean KL {:.5}, {:.1} s",
            c + 1,
            (c_nll / per_chunk as f64).exp(),
            c_kl / per_chunk as f64,
            t1.elapsed().as_secs_f32()
        );
    }
    println!("positions      {n}");
    println!(
        "ppl            {:.4} (llama.cpp {:.4})",
        (nll / n as f64).exp(),
        (nll_b / n as f64).exp()
    );
    println!("mean KL        {:.6}", kl_sum / n as f64);
    println!("max KL         {:.6}", kl_max);
    println!("top-1 agree    {:.2}%", 100.0 * same as f64 / n as f64);
}

/// Drafted batches against single steps, on given tokens: the logits after each token (KL), with a
/// wrong token in most batches so that going back is part of it; and the recurrent state after going
/// back to token n against a batch of just those n tokens. The two are the same to the bit when every
/// expert is computed in the same place both times: with `--cpu-experts` that takes QWEN4_MOVES=0 (nothing
/// moves into VRAM between them) and QWEN4_DRAFT_FETCH=0 (the CPU takes every expert outside it).
/// QWEN4_KERNEL_TIMES adds the kernels' times per batch.
#[cfg(feature = "cuda")]
fn check_draft(g: &mut gpu::GpuModel, prompt: &[u32], next: &[u32]) {
    use spec::Lm;
    let max = g.run_max();
    assert!(max > 1, "--check-draft needs --draft");
    let kl = |a: &[f64], b: &[f64]| -> f64 {
        a.iter()
            .zip(b)
            .filter(|(a, _)| **a > -30.0)
            .map(|(a, b)| a.exp() * (a - b))
            .sum()
    };
    let score = |what: &str, k: &[(f64, bool)]| {
        let n = k.len().max(1) as f64;
        println!(
            "{what}: {} positions, mean KL {:.5}, max {:.5}, top-1 same {:.1}%",
            k.len(),
            k.iter().map(|x| x.0).sum::<f64>() / n,
            k.iter().map(|x| x.0).fold(0.0, f64::max),
            100.0 * k.iter().filter(|x| x.1).count() as f64 / n
        );
    };
    let steps = |g: &mut gpu::GpuModel| -> Vec<Vec<f64>> {
        g.reset();
        g.prefill(prompt, &[]);
        next.iter().map(|&t| log_softmax(&g.step(t))).collect()
    };
    let base = steps(g);
    let cmp = |i: usize, l: &[f32]| {
        let lp = log_softmax(l);
        (kl(&base[i], &lp), top(&base[i], 1)[0] == top(&lp, 1)[0])
    };
    let again = steps(g);
    let floor: Vec<(f64, bool)> = (0..next.len())
        .map(|i| {
            (
                kl(&base[i], &again[i]),
                top(&base[i], 1)[0] == top(&again[i], 1)[0],
            )
        })
        .collect();
    score("steps, run twice  ", &floor);

    g.reset();
    g.prefill(prompt, &[]);
    let (mut batch, mut after) = (vec![], vec![]);
    let mut times: std::collections::HashMap<String, (usize, f64)> = Default::default();
    let mut batches = 0;
    let (mut i, mut r) = (0, 0usize);
    while i + 2 < next.len() {
        let t = max.min(next.len() - 1 - i);
        let good = 1 + (r * 7 + 3) % t;
        let mut toks = next[i..i + t].to_vec();
        for x in toks[good..].iter_mut() {
            *x = (*x + 1000) % base[0].len() as u32;
        }
        g.kernel_times();
        g.run(&toks);
        batches += 1;
        for (name, k, ms) in g.kernel_times() {
            let e = times.entry(name).or_default();
            (e.0, e.1) = (e.0 + k, e.1 + ms);
        }
        for j in 0..good {
            let l = g.row(j);
            batch.push(cmp(i + j, &l));
        }
        g.keep(good);
        i += good;
        let l = g.step(next[i]);
        after.push(cmp(i, &l));
        i += 1;
        r += 1;
    }
    score("drafted batches   ", &batch);
    score("step after going back", &after);
    let mut times: Vec<_> = times.into_iter().collect();
    times.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
    for (name, (k, ms)) in times {
        let n = batches as f64;
        println!(
            "  {name:20} {:6.1} a batch {:8.3} ms a batch",
            k as f64 / n,
            ms / n
        );
    }

    g.reset();
    g.prefill(prompt, &[]);
    g.save_state();
    let t = max.min(next.len());
    let mut differ = 0;
    for n in [1, 2, t / 2, t - 1] {
        let mut toks = next[..t].to_vec();
        for x in toks[n..].iter_mut() {
            *x = (*x + 1000) % base[0].len() as u32;
        }
        g.restore_state();
        g.run(&toks);
        g.keep(n);
        let a = g.recur_state();
        g.restore_state();
        g.run(&next[..n]);
        let b = g.recur_state();
        let bad = a.iter().zip(&b).filter(|(a, b)| a != b).count();
        println!(
            "state after going back to token {n} of {t}: {bad} of {} bytes differ",
            a.len()
        );
        differ += bad;
    }
    println!(
        "{}",
        if differ == 0 {
            "same state"
        } else {
            "DIFFERENT"
        }
    );
}

/// Routed experts on the CPU (cpu_moe) against a dequantised f32 reference, then timed: m experts of a
/// layer at a time, cycling through all 256 so each call reads fresh weights from RAM.
fn bench_cpu_moe(m: &model::Model, threads: usize) {
    use cpu_moe::Expert;
    let hp = &m.hp;
    let n = hp.n_embd;
    let part = |il: usize, p: &str, e: usize| {
        let t = m.wl(il, p);
        let bytes = t.row_bytes() * t.ne[1];
        (t.ty, t.data[e * bytes..].as_ptr(), t.ne[1], bytes)
    };
    let nff = m.wl(0, "ffn_gate_exps.weight").ne[1];
    let expert = |il: usize, e: usize| Expert {
        gate: (
            part(il, "ffn_gate_exps.weight", e).0,
            part(il, "ffn_gate_exps.weight", e).1,
        ),
        up: (
            part(il, "ffn_up_exps.weight", e).0,
            part(il, "ffn_up_exps.weight", e).1,
        ),
        down: (
            part(il, "ffn_down_exps.weight", e).0,
            part(il, "ffn_down_exps.weight", e).1,
        ),
    };
    let mut seed = 7u64;
    let mut rnd = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    };
    let x: Vec<f32> = (0..n).map(|_| rnd()).collect();
    let pool = cpu_moe::Pool::new(threads.saturating_sub(1));
    let mut sc = cpu_moe::Scratch::default();
    println!("kernels: {:?}", cpu_moe::simd());
    let mut layers = vec![];
    for il in 0..hp.n_layer {
        let ty = |p: &str| format!("{:?}", m.wl(il, p).ty);
        let k = (ty("ffn_gate_exps.weight"), ty("ffn_down_exps.weight"));
        if !layers
            .iter()
            .any(|(_, kk): &(usize, (String, String))| *kk == k)
        {
            layers.push((il, k));
        }
    }
    for (il, (tg, td)) in &layers {
        let il = *il;
        // reference: dequantise, f32 products
        let deq = |p: &str, e: usize, rows: usize, cols: usize| {
            let (ty, ptr, _, bytes) = part(il, p, e);
            let src = unsafe { std::slice::from_raw_parts(ptr, bytes) };
            let mut w = vec![0f32; rows * cols];
            for r in 0..rows {
                let rb = bytes / rows;
                quant::dequant(
                    ty,
                    &src[r * rb..(r + 1) * rb],
                    &mut w[r * cols..(r + 1) * cols],
                );
            }
            w
        };
        let e = 3;
        let g = deq("ffn_gate_exps.weight", e, nff, n);
        let u = deq("ffn_up_exps.weight", e, nff, n);
        let d = deq("ffn_down_exps.weight", e, n, nff);
        let mv = |w: &[f32], v: &[f32], rows: usize| -> Vec<f32> {
            (0..rows)
                .map(|r| {
                    w[r * v.len()..(r + 1) * v.len()]
                        .iter()
                        .zip(v)
                        .map(|(a, b)| a * b)
                        .sum()
                })
                .collect()
        };
        let gg = mv(&g, &x, nff);
        let uu = mv(&u, &x, nff);
        let hid: Vec<f32> = gg.iter().zip(&uu).map(|(a, b)| ops::silu(*a) * b).collect();
        let want = mv(&d, &hid, n);
        let mut got = vec![0f32; n];
        cpu_moe::experts(
            &pool,
            &mut sc,
            &x,
            &[expert(il, e)],
            &[1.0],
            n,
            nff,
            &mut got,
        );
        let num: f32 = got.iter().zip(&want).map(|(a, b)| (a - b) * (a - b)).sum();
        let den: f32 = want.iter().map(|b| b * b).sum();
        println!(
            "layer {il} ({tg} gate/up, {td} down): relL2 vs f32 {:.2e}",
            (num / den).sqrt()
        );
        for mm in [1usize, 2, 4] {
            let mut ei = 0;
            let mut out = vec![0f32; n];
            let w = vec![0.25f32; mm];
            let iters = 256;
            // touch every expert once first
            for e in 0..hp.n_expert {
                cpu_moe::experts(
                    &pool,
                    &mut sc,
                    &x,
                    &[expert(il, e)],
                    &[1.0],
                    n,
                    nff,
                    &mut out,
                );
            }
            let t = Instant::now();
            for _ in 0..iters {
                let es: Vec<Expert> = (0..mm)
                    .map(|_| {
                        ei = (ei + 37) % hp.n_expert;
                        expert(il, ei)
                    })
                    .collect();
                cpu_moe::experts(&pool, &mut sc, &x, &es, &w, n, nff, &mut out);
            }
            let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let (_, _, _, b) = part(il, "ffn_gate_exps.weight", 0);
            let (_, _, _, bd) = part(il, "ffn_down_exps.weight", 0);
            let gb = (mm * (2 * b + bd)) as f64 / (us * 1e-6) / 1e9;
            println!("  {mm} experts, {threads} threads: {us:7.1} us ({gb:.1} GB/s)");
        }
    }
}
