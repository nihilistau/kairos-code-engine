//! `qwen4 tune`: measure this machine and write a run profile next to the model. Three presets differ
//! in context (compact 32k, balanced 128k, ultra 256k). For each one the tool chooses:
//!
//! - the KV type: q8 if it fits, else q4. f16 is never picked: at 4k q8 costs no measurable KL, and
//!   it leaves more VRAM for expert slots.
//! - whether routed experts are kept page-locked in RAM: yes when the driver allows it.
//! - how PLE rows are read: the mode with the fastest decode, measured end to end.
//!
//! Every choice is made by building the model as it would run, or by timing it, not by formula. The
//! profile keeps the numbers and a reason for each setting. `serve --profile` (and `--gpu`) read it,
//! and flags override it.

use crate::gpu::{GpuModel, Kv};
use crate::model::{Model, PleMode};
use crate::tokenizer::Tokenizer;
use serde_json::{json, Value};
use std::time::Instant;

const PRESETS: [(&str, usize); 3] = [("compact", 32768), ("balanced", 131072), ("ultra", 262144)];

/// (total, available) host RAM in bytes.
pub fn host_ram() -> (u64, u64) {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemStatus {
            len: u32,
            load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page: u64,
            avail_page: u64,
            total_virt: u64,
            avail_virt: u64,
            avail_ext: u64,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GlobalMemoryStatusEx(m: *mut MemStatus) -> i32;
        }
        let mut m = MemStatus {
            len: std::mem::size_of::<MemStatus>() as u32,
            load: 0,
            total_phys: 0,
            avail_phys: 0,
            total_page: 0,
            avail_page: 0,
            total_virt: 0,
            avail_virt: 0,
            avail_ext: 0,
        };
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 {
            return (m.total_phys, m.avail_phys);
        }
        (0, 0)
    }
    #[cfg(not(windows))]
    {
        let s = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let kb = |k: &str| {
            s.lines()
                .find(|l| l.starts_with(k))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0)
                * 1024
        };
        (kb("MemTotal:"), kb("MemAvailable:"))
    }
}

fn gib(b: u64) -> f64 {
    (b as f64 / (1u64 << 30) as f64 * 100.0).round() / 100.0
}

/// Ordinary tokens from a fixed seed: every PLE row and most expert choices differ from token to
/// token, the hard case for both caches.
fn random_tokens(tk: &Tokenizer, n: usize, seed: u64) -> Vec<u32> {
    let mut x = seed | 1;
    let mut out = vec![];
    while out.len() < n {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let t = (1000 + x % 100_000) as u32;
        if (t as usize) < tk.n_tokens() && !tk.is_special(t) {
            out.push(t);
        }
    }
    out
}

/// Prefill seconds for `prompt` and decode tok/s over `forced`.
fn time_run(g: &mut GpuModel, prompt: &[u32], forced: &[u32]) -> (f64, f64) {
    g.reset();
    let t = Instant::now();
    g.prefill(prompt, &[prompt.len() - 1]);
    let pre = t.elapsed().as_secs_f64();
    let t = Instant::now();
    for &tok in forced {
        g.step(tok);
    }
    (pre, forced.len() as f64 / t.elapsed().as_secs_f64())
}

/// Build the model for a preset: q8, then q4, each with experts page-locked in RAM and then without.
/// Returns the model and the reasons the other options were passed over.
fn build<'m>(
    m: &'m Model,
    ctx: usize,
    want_ram: bool,
) -> (Option<(GpuModel<'m>, Kv, bool)>, Vec<String>) {
    let mut why = vec![];
    for kv in [Kv::Q8, Kv::Q4] {
        for ram in [true, false] {
            if ram && !want_ram {
                continue;
            }
            eprintln!("tune: building {ctx} tokens, {kv} KV, ram_experts {ram}");
            match GpuModel::new(m, ctx, kv, 0, ram) {
                Ok(g) => return (Some((g, kv, ram)), why),
                Err(e) => why.push(format!("{kv} KV, ram_experts {ram}: {e}")),
            }
        }
    }
    (None, why)
}

pub fn run(m: &Model, tk: &Tokenizer, out: &str) -> Result<(), String> {
    let t0 = Instant::now();
    let (ram_total, ram_avail) = host_ram();
    let prompt = random_tokens(tk, 512, 7);
    let forced = random_tokens(tk, 96, 11);
    let table = m.ple_table_bytes();
    let mut presets = serde_json::Map::new();
    let mut ple_result = json!({});
    let mut ple_mode = PleMode::Read;
    let mut vram = (0usize, 0usize);
    for (i, (name, ctx)) in PRESETS.into_iter().enumerate() {
        let (built, mut why) = build(m, ctx, true);
        let Some((mut g, kv, ram)) = built else {
            why.push("no setting starts at this context".into());
            presets.insert(name.into(), json!({"ctx": ctx, "fits": false, "why": why}));
            continue;
        };
        vram = g.vram_after_weights;
        if i == 0 {
            // PLE modes, on the first preset that starts: a warm-up run, then every mode twice in
            // opposite orders, so warming the expert cache favours none
            let (_, avail) = host_ram();
            let mut modes = vec![PleMode::Read, PleMode::Mmap, PleMode::Direct];
            if avail > table + (4u64 << 30) {
                modes.push(PleMode::Ram);
            }
            m.set_ple_mode(PleMode::Read)?;
            time_run(&mut g, &prompt, &forced);
            // per mode, both passes: (prefill s, decode tok/s)
            let mut runs: Vec<Vec<(f64, f64)>> = vec![vec![]; modes.len()];
            let order: Vec<usize> = (0..modes.len()).chain((0..modes.len()).rev()).collect();
            for k in order {
                m.set_ple_mode(modes[k])?;
                let (p, d) = time_run(&mut g, &prompt, &forced);
                runs[k].push((p, d));
                eprintln!(
                    "tune: ple {}: prefill {p:.2} s, decode {d:.1} tok/s",
                    modes[k].name()
                );
            }
            // Read is kept unless another mode's slower pass beats read's faster one: decode varies
            // by several percent from run to run, more than the modes differ.
            let lo = |k: usize| runs[k].iter().map(|r| r.1).fold(f64::INFINITY, f64::min);
            let hi = |k: usize| runs[k].iter().map(|r| r.1).fold(0.0, f64::max);
            let pick = (1..modes.len())
                .filter(|&k| lo(k) > hi(0))
                .max_by(|&a, &b| lo(a).total_cmp(&lo(b)))
                .unwrap_or(0);
            ple_mode = modes[pick];
            m.set_ple_mode(ple_mode)?;
            let round = |v: f64, f: f64| (v * f).round() / f;
            let mut r = serde_json::Map::new();
            for (k, mode) in modes.iter().enumerate() {
                let pre: Vec<f64> = runs[k].iter().map(|x| round(x.0, 100.0)).collect();
                let dec: Vec<f64> = runs[k].iter().map(|x| round(x.1, 10.0)).collect();
                r.insert(
                    mode.name().into(),
                    json!({"prefill_512_s": pre, "decode_tps": dec}),
                );
            }
            ple_result = Value::Object(r);
        }
        let (p, d) = time_run(&mut g, &prompt, &forced);
        why.insert(
            0,
            format!(
                "{kv} KV: {}",
                if kv == Kv::Q8 {
                    "fits, and costs no measurable KL against f16 while leaving more expert slots"
                } else {
                    "q8 did not start (below)"
                }
            ),
        );
        why.insert(
            1,
            if ram {
                "routed experts page-locked in RAM: the driver allowed it".to_string()
            } else {
                "routed experts read from the model file on a miss: page-locking them failed".into()
            },
        );
        presets.insert(
            name.into(),
            json!({"ctx": ctx, "kv": kv.to_string(), "ram_experts": ram, "expert_mib": 0,
                   "ple_mode": ple_mode.name(), "expert_slots": g.n_slots(),
                   "measured": {"prefill_512_random_tokens_s": (p * 100.0).round() / 100.0,
                                "decode_96_random_tokens_tps": (d * 10.0).round() / 10.0},
                   "why": why}),
        );
        drop(g);
    }
    let default = ["balanced", "compact", "ultra"]
        .into_iter()
        .find(|n| presets.get(*n).is_some_and(|p| p.get("kv").is_some()))
        .ok_or("no preset starts on this machine")?;
    let v = json!({
        "model": m.trunk.0,
        "default": default,
        "machine": {
            "vram_total_gib": gib(vram.1 as u64),
            "vram_free_after_weights_gib": gib(vram.0 as u64),
            "ram_total_gib": gib(ram_total),
            "ram_available_gib": gib(ram_avail),
            "ple_table_gib": gib(table),
        },
        "ple_modes": ple_result,
        "ple_mode_why": format!(
            "{}: read is kept unless another mode's slower decode pass beats read's faster one \
             (timed end to end on random tokens, two passes in opposite orders)",
            ple_mode.name()
        ),
        "presets": presets,
        "tuned_in_s": t0.elapsed().as_secs(),
    });
    std::fs::write(out, serde_json::to_string_pretty(&v).unwrap() + "\n")
        .map_err(|e| format!("{out}: {e}"))?;
    eprintln!("tune: wrote {out} in {} s", t0.elapsed().as_secs());
    Ok(())
}
