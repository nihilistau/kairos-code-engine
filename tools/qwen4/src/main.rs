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
//!               [--slot-save-path dir]
//!       a chat server with OpenAI and Anthropic endpoints (built with `--features cuda`; see server.rs)
//!
//! With `--gpu` (built with `--features cuda`) the same checks run on the GPU decoder, one token at a
//! time; `--decode N` then also times N greedy tokens after the prompt (`--force ids`: those tokens
//! instead, for comparing runs). GPU options: `--ctx N` (KV
//! cells, default 8192), `--kv f16|q8|q4` (how the KV cache stores values, default f16), `--expert-mib N` (VRAM for the expert cache, default all that is left less
//! 512 MiB), `--ram-experts` (read every routed expert into RAM at start, page-locked where the driver
//! allows; without it a cache miss reads the model file).

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
mod anthropic;
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
mod chat;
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
mod tokenizer;

use std::time::Instant;

#[cfg(feature = "cuda")]
fn kv_arg(args: &[String]) -> gpu::Kv {
    arg(args, "--kv").map_or(gpu::Kv::F16, |s| {
        gpu::Kv::parse(&s).unwrap_or_else(|| panic!("--kv {s}: expected f16, q8 or q4"))
    })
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
                ctx: num("--ctx", 32768),
                kv: kv_arg(&args),
                expert_mib: num("--expert-mib", 0),
                ram_experts: args.iter().any(|a| a == "--ram-experts"),
                slot_dir: arg(&args, "--slot-save-path").map(Into::into),
            },
        );
        return;
    }
    eprintln!(
        "loaded in {:.1} s: {} layers, vocab {}",
        t0.elapsed().as_secs_f32(),
        m.hp.n_layer,
        m.hp.n_vocab
    );

    let use_gpu = args.iter().any(|a| a == "--gpu");
    #[cfg(feature = "cuda")]
    let mut gm = use_gpu.then(|| {
        let ctx = arg(&args, "--ctx")
            .map(|s| s.parse().unwrap())
            .unwrap_or(8192);
        let mib = arg(&args, "--expert-mib")
            .map(|s| s.parse().unwrap())
            .unwrap_or(0);
        let t = Instant::now();
        let g = gpu::GpuModel::new(
            &m,
            ctx,
            kv_arg(&args),
            mib,
            args.iter().any(|a| a == "--ram-experts"),
        )
        .unwrap_or_else(|e| {
            eprintln!("error: {e}");
            std::process::exit(1)
        });
        eprintln!(
            "gpu ready in {:.1} s: ctx {ctx}, {} expert slots",
            t.elapsed().as_secs_f32(),
            g.n_slots()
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
            let t2 = Instant::now();
            for i in 1..nd {
                let l = g.step(next);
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
