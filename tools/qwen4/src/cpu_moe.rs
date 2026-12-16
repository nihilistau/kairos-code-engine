//! Routed experts computed on the CPU, from the expert's bytes in RAM (the page-locked host spots of
//! `--ram-experts`). A missed expert's weights are read once from RAM, which on this kind of machine is
//! several times faster than moving them over a PCIe 3.0 x8 link to the GPU (llama.cpp's `-ncmoe`
//! split). Activations are quantised to Q8_K (256 values, one f32 scale, ggml's layout), and the dots
//! follow ggml's AVX2 kernels for IQ4_XS, Q4_K and Q5_K, with a scalar fallback for everything.

use crate::gguf::Ty;
use crate::quant::f16;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

pub const QK: usize = 256;

/// ggml's block_q8_K: 256 int8 values, their f32 scale, and the sum of each 16.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q8K {
    pub d: f32,
    pub qs: [i8; QK],
    pub bsums: [i16; 16],
}

impl Default for Q8K {
    fn default() -> Q8K {
        Q8K {
            d: 0.0,
            qs: [0; QK],
            bsums: [0; 16],
        }
    }
}

/// Quantise x (a multiple of 256 long) to Q8_K blocks.
pub fn quant_q8k(x: &[f32], out: &mut [Q8K]) {
    for (b, o) in x.chunks_exact(QK).zip(out.iter_mut()) {
        let amax = b.iter().fold(0f32, |a, v| a.max(v.abs()));
        if amax == 0.0 {
            *o = Q8K::default();
            continue;
        }
        let id = 127.0 / amax;
        for (q, v) in o.qs.iter_mut().zip(b) {
            *q = (v * id).round().clamp(-127.0, 127.0) as i8;
        }
        for (j, s) in o.bsums.iter_mut().enumerate() {
            *s = o.qs[16 * j..16 * j + 16].iter().map(|&q| q as i16).sum();
        }
        o.d = amax / 127.0;
    }
}

const IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn h16(b: &[u8], i: usize) -> f32 {
    f16(u16::from_le_bytes([b[i], b[i + 1]]))
}

fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// The types `dot` handles.
pub fn supported(ty: Ty) -> bool {
    matches!(ty, Ty::Iq4Xs | Ty::Q4K | Ty::Q5K | Ty::Q8_0)
}

fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static A: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *A.get_or_init(|| {
            std::env::var_os("QWEN4_CPU_SCALAR").is_none()
                && is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// One row (`row`, of type ty) dotted with the Q8_K activations q.
pub fn dot(ty: Ty, row: &[u8], q: &[Q8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        unsafe {
            match ty {
                Ty::Iq4Xs => return avx2::dot_iq4xs(row, q),
                Ty::Q4K => return avx2::dot_q4k(row, q),
                Ty::Q5K => return avx2::dot_q5k(row, q),
                _ => {}
            }
        }
    }
    dot_scalar(ty, row, q)
}

pub fn dot_scalar(ty: Ty, row: &[u8], q: &[Q8K]) -> f32 {
    let mut acc = 0f32;
    match ty {
        Ty::Iq4Xs => {
            for (blk, y) in row.chunks_exact(136).zip(q) {
                let d = h16(blk, 0);
                let sh = u16::from_le_bytes([blk[2], blk[3]]);
                let sl = &blk[4..8];
                let qs = &blk[8..136];
                let mut s = 0i32;
                for ib in 0..8 {
                    let ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xf) as i32
                        | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                    let qq = &qs[16 * ib..16 * ib + 16];
                    let yy = &y.qs[32 * ib..32 * ib + 32];
                    let mut si = 0i32;
                    for j in 0..16 {
                        si += IQ4NL[(qq[j] & 0xf) as usize] as i32 * yy[j] as i32;
                        si += IQ4NL[(qq[j] >> 4) as usize] as i32 * yy[j + 16] as i32;
                    }
                    s += si * (ls - 32);
                }
                acc += d * y.d * s as f32;
            }
        }
        Ty::Q4K | Ty::Q5K => {
            let bs = if ty == Ty::Q4K { 144 } else { 176 };
            for (blk, y) in row.chunks_exact(bs).zip(q) {
                let d = h16(blk, 0);
                let dmin = h16(blk, 2);
                let sc = &blk[4..16];
                let (qh, ql) = if ty == Ty::Q4K {
                    (&blk[0..0], &blk[16..144])
                } else {
                    (&blk[16..48], &blk[48..176])
                };
                let (mut sumi, mut summ) = (0i32, 0i32);
                for j in 0..4 {
                    let (s1, m1) = scale_min_k4(2 * j, sc);
                    let (s2, m2) = scale_min_k4(2 * j + 1, sc);
                    let qq = &ql[32 * j..32 * j + 32];
                    let (mut a, mut b) = (0i32, 0i32);
                    for l in 0..32 {
                        let mut lo = (qq[l] & 0xf) as i32;
                        let mut hi = (qq[l] >> 4) as i32;
                        if !qh.is_empty() {
                            lo += (((qh[l] >> (2 * j)) & 1) as i32) << 4;
                            hi += (((qh[l] >> (2 * j + 1)) & 1) as i32) << 4;
                        }
                        a += lo * y.qs[64 * j + l] as i32;
                        b += hi * y.qs[64 * j + 32 + l] as i32;
                    }
                    sumi += a * s1 as i32 + b * s2 as i32;
                    let bsum = |k: usize| (y.bsums[2 * k] + y.bsums[2 * k + 1]) as i32;
                    summ += m1 as i32 * bsum(2 * j) + m2 as i32 * bsum(2 * j + 1);
                }
                acc += y.d * (d * sumi as f32 - dmin * summ as f32);
            }
        }
        Ty::Q8_0 => {
            // 8 Q8_0 blocks of 32 per Q8_K block
            for (b8, y) in row.chunks_exact(34 * 8).zip(q) {
                for (i, blk) in b8.chunks_exact(34).enumerate() {
                    let d = h16(blk, 0);
                    let s: i32 = (0..32)
                        .map(|j| (blk[2 + j] as i8) as i32 * y.qs[32 * i + j] as i32)
                        .sum();
                    acc += d * y.d * s as f32;
                }
            }
        }
        _ => panic!("cpu_moe: no dot for {ty:?}"),
    }
    acc
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_movehdup_ps(s));
        _mm_cvtss_f32(s)
    }

    /// signed x signed int8 pairs summed to int16 (maddubs needs one unsigned side)
    #[inline(always)]
    unsafe fn mul_add_epi8(x: __m256i, y: __m256i) -> __m256i {
        let ax = _mm256_sign_epi8(x, x);
        let sy = _mm256_sign_epi8(y, x);
        _mm256_maddubs_epi16(ax, sy)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_iq4xs(row: &[u8], q: &[Q8K]) -> f32 {
        let values = _mm_loadu_si128(IQ4NL.as_ptr() as *const __m128i);
        let m4 = _mm_set1_epi8(0x0f);
        let mut acc = _mm256_setzero_ps();
        for (blk, y) in row.chunks_exact(136).zip(q) {
            let d = h16(blk, 0) * y.d;
            let mut sh = u16::from_le_bytes([blk[2], blk[3]]) as i32;
            let sl = &blk[4..8];
            let mut qs = blk.as_ptr().add(8);
            let mut q8 = y.qs.as_ptr();
            let mut s1 = _mm256_setzero_si256();
            let mut s2 = _mm256_setzero_si256();
            for ib in (0..8).step_by(2) {
                let b1 = _mm_loadu_si128(qs as *const __m128i);
                let b2 = _mm_loadu_si128(qs.add(16) as *const __m128i);
                qs = qs.add(32);
                let y1 = _mm256_loadu_si256(q8 as *const __m256i);
                let y2 = _mm256_loadu_si256(q8.add(32) as *const __m256i);
                q8 = q8.add(64);
                let w1 = _mm256_set_m128i(
                    _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(b1, 4), m4)),
                    _mm_shuffle_epi8(values, _mm_and_si128(b1, m4)),
                );
                let w2 = _mm256_set_m128i(
                    _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(b2, 4), m4)),
                    _mm_shuffle_epi8(values, _mm_and_si128(b2, m4)),
                );
                let p1 = mul_add_epi8(w1, y1);
                let p2 = mul_add_epi8(w2, y2);
                let ls1 = ((sl[ib / 2] & 0xf) as i32 | ((sh << 4) & 0x30)) - 32;
                let ls2 = ((sl[ib / 2] >> 4) as i32 | ((sh << 2) & 0x30)) - 32;
                sh >>= 4;
                s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(p1, _mm256_set1_epi16(ls1 as i16)));
                s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(p2, _mm256_set1_epi16(ls2 as i16)));
            }
            acc = _mm256_fmadd_ps(
                _mm256_set1_ps(d),
                _mm256_cvtepi32_ps(_mm256_add_epi32(s1, s2)),
                acc,
            );
        }
        hsum(acc)
    }

    /// Q4_K and Q5_K (with `q5`): scales and mins in scalar, the nibble dots in AVX2.
    #[inline(always)]
    unsafe fn dot_k<const Q5: bool>(row: &[u8], q: &[Q8K]) -> f32 {
        let bs = if Q5 { 176 } else { 144 };
        let m4 = _mm256_set1_epi8(0x0f);
        let one = _mm256_set1_epi8(1);
        let mut acc = 0f32;
        for (blk, y) in row.chunks_exact(bs).zip(q) {
            let d = h16(blk, 0) * y.d;
            let dmin = h16(blk, 2) * y.d;
            let sc = &blk[4..16];
            let ql = if Q5 {
                blk.as_ptr().add(48)
            } else {
                blk.as_ptr().add(16)
            };
            let hbits = if Q5 {
                _mm256_loadu_si256(blk.as_ptr().add(16) as *const __m256i)
            } else {
                _mm256_setzero_si256()
            };
            let mut sumi = _mm256_setzero_si256();
            let mut summ = 0i32;
            for j in 0..4 {
                let (s1, m1) = scale_min_k4(2 * j, sc);
                let (s2, m2) = scale_min_k4(2 * j + 1, sc);
                let bits = _mm256_loadu_si256(ql.add(32 * j) as *const __m256i);
                let mut lo = _mm256_and_si256(bits, m4);
                let mut hi = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
                if Q5 {
                    let sh = _mm_cvtsi32_si128(2 * j as i32);
                    let sh1 = _mm_cvtsi32_si128(2 * j as i32 + 1);
                    let hl = _mm256_and_si256(_mm256_srl_epi16(hbits, sh), one);
                    let hh = _mm256_and_si256(_mm256_srl_epi16(hbits, sh1), one);
                    lo = _mm256_or_si256(lo, _mm256_slli_epi16(hl, 4));
                    hi = _mm256_or_si256(hi, _mm256_slli_epi16(hh, 4));
                }
                let y1 = _mm256_loadu_si256(y.qs.as_ptr().add(64 * j) as *const __m256i);
                let y2 = _mm256_loadu_si256(y.qs.as_ptr().add(64 * j + 32) as *const __m256i);
                let p1 =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(lo, y1), _mm256_set1_epi16(s1 as i16));
                let p2 =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(hi, y2), _mm256_set1_epi16(s2 as i16));
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p1, p2));
                let bsum = |k: usize| (y.bsums[2 * k] + y.bsums[2 * k + 1]) as i32;
                summ += m1 as i32 * bsum(2 * j) + m2 as i32 * bsum(2 * j + 1);
            }
            let v = _mm256_cvtepi32_ps(sumi);
            acc += d * hsum(v) - dmin * summ as f32;
        }
        acc
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q4k(row: &[u8], q: &[Q8K]) -> f32 {
        dot_k::<false>(row, q)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q5k(row: &[u8], q: &[Q8K]) -> f32 {
        dot_k::<true>(row, q)
    }
}

/// A pool of threads that spin for work, so a layer's experts start within microseconds. The caller
/// takes part too.
pub struct Pool {
    shared: Arc<Shared>,
    threads: usize,
}

struct Shared {
    /// bumped for each job; workers spin until it changes
    gen: AtomicUsize,
    job: std::sync::Mutex<Option<Job>>,
    next: AtomicUsize,
    done: AtomicUsize,
    /// workers holding the current job: `run` waits for none before the next job can reuse the
    /// counters (a slow worker must never apply an old job to new indices)
    active: AtomicUsize,
    quit: AtomicBool,
}

#[derive(Clone, Copy)]
struct Job {
    f: *const (dyn Fn(usize) + Sync),
    n: usize,
}

unsafe impl Send for Job {}

impl Pool {
    /// `threads` workers besides the caller.
    pub fn new(threads: usize) -> Pool {
        let shared = Arc::new(Shared {
            gen: AtomicUsize::new(0),
            job: std::sync::Mutex::new(None),
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
            quit: AtomicBool::new(false),
        });
        for _ in 0..threads {
            let s = shared.clone();
            std::thread::spawn(move || {
                let mut seen = 0;
                loop {
                    let mut spins = 0u32;
                    let mut since = None;
                    while s.gen.load(Ordering::Acquire) == seen {
                        if s.quit.load(Ordering::Relaxed) {
                            return;
                        }
                        spins += 1;
                        if spins < 200_000 {
                            std::hint::spin_loop();
                        } else if since
                            .get_or_insert_with(std::time::Instant::now)
                            .elapsed()
                            .as_millis()
                            < 20
                        {
                            std::thread::yield_now();
                        } else {
                            // idle (between requests): stop burning a core; the caller does the
                            // work alone until this wakes
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                    }
                    seen = s.gen.load(Ordering::Acquire);
                    let job = {
                        let g = s.job.lock().unwrap();
                        if g.is_some() {
                            s.active.fetch_add(1, Ordering::AcqRel);
                        }
                        *g
                    };
                    if let Some(job) = job {
                        Pool::work(&s, job);
                        s.active.fetch_sub(1, Ordering::AcqRel);
                    }
                }
            });
        }
        Pool { shared, threads }
    }

    pub fn threads(&self) -> usize {
        self.threads + 1
    }

    fn work(s: &Shared, job: Job) {
        let f = unsafe { &*job.f };
        loop {
            let i = s.next.fetch_add(1, Ordering::AcqRel);
            if i >= job.n {
                break;
            }
            f(i);
            s.done.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Run f(0..n) over the pool and the caller; returns when all are done.
    pub fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        let s = &*self.shared;
        // the pointer is only used until every task is done, before this returns
        let f: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(f) };
        let job = Job { f, n };
        s.next.store(0, Ordering::Release);
        s.done.store(0, Ordering::Release);
        *s.job.lock().unwrap() = Some(job);
        s.gen.fetch_add(1, Ordering::AcqRel);
        Pool::work(s, job);
        while s.done.load(Ordering::Acquire) < n {
            std::hint::spin_loop();
        }
        *s.job.lock().unwrap() = None;
        while s.active.load(Ordering::Acquire) > 0 {
            std::hint::spin_loop();
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.quit.store(true, Ordering::Relaxed);
    }
}

/// One expert's three matrices: gate and up (nff rows of n), down (n rows of nff).
#[derive(Clone, Copy)]
pub struct Expert {
    pub gate: (Ty, *const u8),
    pub up: (Ty, *const u8),
    pub down: (Ty, *const u8),
}

unsafe impl Send for Expert {}
unsafe impl Sync for Expert {}

/// out = sum over i of w[i] * expert_i(x), for experts of one layer (n inputs, nff hidden).
pub fn experts(
    pool: &Pool,
    x: &[f32],
    es: &[Expert],
    w: &[f32],
    n: usize,
    nff: usize,
    out: &mut [f32],
) {
    let m = es.len();
    out.iter_mut().for_each(|o| *o = 0.0);
    if m == 0 {
        return;
    }
    let mut xq = vec![Q8K::default(); n / QK];
    quant_q8k(x, &mut xq);
    // QWEN4_CPU_EXACT (checking only, slow): f32 activations against dequantised rows
    let exact = std::env::var_os("QWEN4_CPU_EXACT").is_some();
    let dot_f = |ty: Ty, row: &[u8], v: &[f32]| -> f32 {
        let mut w = vec![0f32; v.len()];
        crate::quant::dequant(ty, row, &mut w);
        w.iter().zip(v).map(|(a, b)| a * b).sum()
    };
    let rb = |ty: Ty, k: usize| ty.row_bytes(k);
    // gate and up: 32-row tasks
    const RG: usize = 32;
    let per = nff.div_ceil(RG);
    let mut gu = vec![0f32; m * 2 * nff];
    {
        let gup = SendPtr(gu.as_mut_ptr());
        let xq = &xq;
        pool.run(m * 2 * per, &|t| {
            let (e, rest) = (t / (2 * per), t % (2 * per));
            let (which, c) = (rest / per, rest % per);
            let (ty, base) = if which == 0 { es[e].gate } else { es[e].up };
            let r = rb(ty, n);
            for row in c * RG..((c + 1) * RG).min(nff) {
                let src = unsafe { std::slice::from_raw_parts(base.add(row * r), r) };
                let v = if exact {
                    dot_f(ty, src, x)
                } else {
                    dot(ty, src, xq)
                };
                unsafe { *gup.get().add((e * 2 + which) * nff + row) = v };
            }
        });
    }
    // hidden = silu(gate) * up, quantised per expert
    let nb = nff / QK;
    let mut hq = vec![Q8K::default(); m * nb];
    let mut hid = vec![0f32; nff];
    let mut hf = vec![0f32; m * nff];
    for e in 0..m {
        let g = &gu[e * 2 * nff..e * 2 * nff + nff];
        let u = &gu[e * 2 * nff + nff..(e + 1) * 2 * nff];
        for i in 0..nff {
            hid[i] = crate::ops::silu(g[i]) * u[i];
        }
        quant_q8k(&hid, &mut hq[e * nb..(e + 1) * nb]);
        hf[e * nff..(e + 1) * nff].copy_from_slice(&hid);
    }
    // down: 64-row tasks, each expert's rows into its own output
    const RD: usize = 64;
    let perd = n.div_ceil(RD);
    let mut ys = vec![0f32; m * n];
    {
        let yp = SendPtr(ys.as_mut_ptr());
        let hq = &hq;
        let hf = &hf;
        pool.run(m * perd, &|t| {
            let (e, c) = (t / perd, t % perd);
            let (ty, base) = es[e].down;
            let r = rb(ty, nff);
            for row in c * RD..((c + 1) * RD).min(n) {
                let src = unsafe { std::slice::from_raw_parts(base.add(row * r), r) };
                let v = if exact {
                    dot_f(ty, src, &hf[e * nff..(e + 1) * nff])
                } else {
                    dot(ty, src, &hq[e * nb..(e + 1) * nb])
                };
                unsafe { *yp.get().add(e * n + row) = v };
            }
        });
    }
    for e in 0..m {
        for (o, y) in out.iter_mut().zip(&ys[e * n..(e + 1) * n]) {
            *o += w[e] * y;
        }
    }
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
impl SendPtr {
    fn get(self) -> *mut f32 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }

    /// random bytes are valid blocks for these types once the f16 scales are sane
    fn row(ty: Ty, n: usize, seed: &mut u64) -> Vec<u8> {
        let mut b: Vec<u8> = (0..ty.row_bytes(n))
            .map(|_| (rnd(seed) * 512.0) as i32 as u8)
            .collect();
        let (bs, sz) = match ty {
            Ty::Iq4Xs => (256, 136),
            Ty::Q4K => (256, 144),
            Ty::Q5K => (256, 176),
            Ty::Q8_0 => (32, 34),
            _ => unreachable!(),
        };
        for blk in b.chunks_exact_mut(sz) {
            blk[0..2].copy_from_slice(&0x2c00u16.to_le_bytes()); // 1/16
            if matches!(ty, Ty::Q4K | Ty::Q5K) {
                blk[2..4].copy_from_slice(&0x2800u16.to_le_bytes());
            }
        }
        let _ = bs;
        b
    }

    #[test]
    fn dots_match_dequantised_rows() {
        let mut seed = 1u64;
        let n = 1024;
        let x: Vec<f32> = (0..n).map(|_| rnd(&mut seed)).collect();
        let mut q = vec![Q8K::default(); n / QK];
        quant_q8k(&x, &mut q);
        let xd: Vec<f32> = q
            .iter()
            .flat_map(|b| b.qs.iter().map(move |&v| v as f32 * b.d))
            .collect();
        for ty in [Ty::Iq4Xs, Ty::Q4K, Ty::Q5K, Ty::Q8_0] {
            for _ in 0..5 {
                let r = row(ty, n, &mut seed);
                let mut w = vec![0f32; n];
                crate::quant::dequant(ty, &r, &mut w);
                let want: f32 = w.iter().zip(&xd).map(|(a, b)| a * b).sum();
                let s = dot_scalar(ty, &r, &q);
                let v = dot(ty, &r, &q);
                let tol = 1e-3 * want.abs().max(1.0);
                assert!((s - want).abs() < tol, "{ty:?} scalar {s} want {want}");
                assert!((v - want).abs() < tol, "{ty:?} simd {v} want {want}");
            }
        }
    }

    #[test]
    fn pool_runs_every_task_once() {
        let p = Pool::new(3);
        for n in [0, 1, 7, 1000] {
            let c: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            p.run(n, &|i| {
                c[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(c.iter().all(|v| v.load(Ordering::Relaxed) == 1));
        }
    }
}
