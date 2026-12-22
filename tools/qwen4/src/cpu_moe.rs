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
    #[cfg(target_arch = "x86_64")]
    if simd() >= Simd::Avx2 {
        return unsafe { avx2::quant_q8k(x, out) };
    }
    for (b, o) in x.as_chunks::<QK>().0.iter().zip(out.iter_mut()) {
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

#[derive(Clone, Copy, PartialEq, PartialOrd, Debug)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub enum Simd {
    Scalar,
    Avx2,
    /// AVX-512 with VNNI
    Vnni,
}

/// The best kernels this CPU has; QWEN4_CPU_SIMD=scalar|avx2 (checking only) caps it.
pub fn simd() -> Simd {
    static S: std::sync::OnceLock<Simd> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let cap = match std::env::var("QWEN4_CPU_SIMD").as_deref() {
            Ok("scalar") => Simd::Scalar,
            Ok("avx2") => Simd::Avx2,
            _ => Simd::Vnni,
        };
        #[cfg(target_arch = "x86_64")]
        {
            let avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
            let vnni = avx2
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx512vnni")
                && is_x86_feature_detected!("bmi2");
            if vnni && cap >= Simd::Vnni {
                return Simd::Vnni;
            }
            if avx2 && cap >= Simd::Avx2 {
                return Simd::Avx2;
            }
        }
        let _ = cap;
        Simd::Scalar
    })
}

/// One row (`row`, of type ty) dotted with the Q8_K activations q.
#[inline]
pub fn dot(ty: Ty, row: &[u8], q: &[Q8K]) -> f32 {
    dot_with(simd(), ty, row, q)
}

/// `dot` with the kernels of `s`, which this CPU must have.
#[inline]
fn dot_with(s: Simd, ty: Ty, row: &[u8], q: &[Q8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        match (s, ty) {
            (Simd::Vnni, Ty::Iq4Xs) => return vnni::dot_iq4xs(row, q),
            (Simd::Vnni, Ty::Q4K) => return vnni::dot_q4k(row, q),
            (Simd::Vnni, Ty::Q5K) => return vnni::dot_q5k(row, q),
            (Simd::Avx2, Ty::Iq4Xs) => return avx2::dot_iq4xs(row, q),
            (Simd::Avx2, Ty::Q4K) => return avx2::dot_q4k(row, q),
            (Simd::Avx2, Ty::Q5K) => return avx2::dot_q5k(row, q),
            _ => {}
        }
    }
    let _ = s;
    dot_scalar(ty, row, q)
}

pub fn dot_scalar(ty: Ty, row: &[u8], q: &[Q8K]) -> f32 {
    let mut acc = 0f32;
    match ty {
        Ty::Iq4Xs => {
            for (blk, y) in row.as_chunks::<136>().0.iter().zip(q) {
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
            for (b8, y) in row.as_chunks::<{ 34 * 8 }>().0.iter().zip(q) {
                for (i, blk) in b8.as_chunks::<34>().0.iter().enumerate() {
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
    pub unsafe fn quant_q8k(x: &[f32], out: &mut [Q8K]) {
        let sign = _mm256_set1_ps(-0.0);
        for (b, o) in x.as_chunks::<QK>().0.iter().zip(out.iter_mut()) {
            let p = b.as_ptr();
            let mut mx = _mm256_setzero_ps();
            for i in (0..QK).step_by(8) {
                mx = _mm256_max_ps(mx, _mm256_andnot_ps(sign, _mm256_loadu_ps(p.add(i))));
            }
            let mut m = [0f32; 8];
            _mm256_storeu_ps(m.as_mut_ptr(), mx);
            let amax = m.iter().fold(0f32, |a, v| a.max(*v));
            if amax == 0.0 {
                *o = Q8K::default();
                continue;
            }
            let id = _mm256_set1_ps(127.0 / amax);
            let one = _mm256_set1_epi16(1);
            for j in 0..16 {
                let q = |i: usize| {
                    _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p.add(16 * j + i)), id))
                };
                // packs works per 128-bit lane; the permute puts the halves back in order
                let w = _mm256_permute4x64_epi64(_mm256_packs_epi32(q(0), q(8)), 0xd8);
                let b8 = _mm_packs_epi16(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1));
                _mm_storeu_si128(o.qs.as_mut_ptr().add(16 * j) as *mut __m128i, b8);
                let s = _mm256_madd_epi16(w, one);
                let s = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
                let s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
                let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 1));
                o.bsums[j] = _mm_cvtsi128_si32(s) as i16;
            }
            o.d = amax / 127.0;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_iq4xs(row: &[u8], q: &[Q8K]) -> f32 {
        let values = _mm_loadu_si128(IQ4NL.as_ptr() as *const __m128i);
        let m4 = _mm_set1_epi8(0x0f);
        let mut acc = _mm256_setzero_ps();
        for (blk, y) in row.as_chunks::<136>().0.iter().zip(q) {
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

/// The same dots with 512-bit vectors and VNNI: `vpdpbusd` sums four u8 x i8 products into each i32,
/// so one zmm covers 64 weights (two 32-weight sub-blocks, low half and high half).
#[cfg(target_arch = "x86_64")]
mod vnni {
    use super::*;
    use std::arch::x86_64::*;

    /// IQ4NL + 128, so the weights are the unsigned operand; 128 * (sum of y) is taken off after
    const IQ4NL_U: [u8; 16] = {
        let mut t = [0u8; 16];
        let mut i = 0;
        while i < 16 {
            t[i] = (IQ4NL[i] as i32 + 128) as u8;
            i += 1;
        }
        t
    };

    /// Which of eight i32 (one per 32-weight sub-block) scales each lane of zmm j.
    const LANES: [[i32; 16]; 4] = {
        let mut t = [[0i32; 16]; 4];
        let mut i = 0;
        while i < 64 {
            t[i / 16][i % 16] = (i / 8) as i32;
            i += 1;
        }
        t
    };

    /// s8 (eight scales as i32) spread over the lanes of zmm j
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,bmi2")]
    unsafe fn spread(s8: __m256i, j: usize) -> __m512i {
        let idx = _mm512_loadu_si512(LANES[j].as_ptr() as *const __m512i);
        _mm512_permutexvar_epi32(idx, _mm512_castsi256_si512(s8))
    }

    /// sum over the eight sub-blocks of s8 * (sum of the sub-block's y), left in eight lanes
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,bmi2")]
    unsafe fn with_sums(s8: __m256i, y: &Q8K) -> __m512i {
        // each scale as two i16, one per 16-value sum
        let two = _mm256_or_si256(
            _mm256_and_si256(s8, _mm256_set1_epi32(0xffff)),
            _mm256_slli_epi32(s8, 16),
        );
        let bs = _mm256_loadu_si256(y.bsums.as_ptr() as *const __m256i);
        _mm512_zextsi256_si512(_mm256_madd_epi16(two, bs))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,bmi2")]
    pub unsafe fn dot_iq4xs(row: &[u8], q: &[Q8K]) -> f32 {
        let tab = _mm512_broadcast_i32x4(_mm_loadu_si128(IQ4NL_U.as_ptr() as *const __m128i));
        let m4 = _mm512_set1_epi8(0x0f);
        // each 16-byte group twice: its low nibbles are the first 16 weights, its high ones the next
        let twice = _mm512_setr_epi64(0, 1, 0, 1, 2, 3, 2, 3);
        let hi = _mm512_setr_epi64(0, 0, 4, 4, 0, 0, 4, 4);
        let mut acc = _mm512_setzero_ps();
        for (blk, y) in row.as_chunks::<136>().0.iter().zip(q) {
            let d = h16(blk, 0) * y.d;
            let sh = u16::from_le_bytes([blk[2], blk[3]]) as u64;
            let sl = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]) as u64;
            // eight 6-bit scales (low nibbles in sl, high bit pairs in sh), offset by 32
            let ls = _pdep_u64(sl, 0x0f0f0f0f0f0f0f0f) | _pdep_u64(sh, 0x3030303030303030);
            let ls = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(ls as i64));
            let ls = _mm256_sub_epi32(ls, _mm256_set1_epi32(32));
            let mut s = _mm512_setzero_si512();
            for j in 0..4 {
                let b = _mm256_loadu_si256(blk.as_ptr().add(8 + 32 * j) as *const __m256i);
                let b = _mm512_permutexvar_epi64(twice, _mm512_castsi256_si512(b));
                let w = _mm512_shuffle_epi8(tab, _mm512_and_si512(_mm512_srlv_epi64(b, hi), m4));
                let yv = _mm512_loadu_si512(y.qs.as_ptr().add(64 * j) as *const __m512i);
                let p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, yv);
                s = _mm512_add_epi32(s, _mm512_mullo_epi32(p, spread(ls, j)));
            }
            // the weights' offset
            let s = _mm512_sub_epi32(s, _mm512_slli_epi32(with_sums(ls, y), 7));
            acc = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(s), acc);
        }
        _mm512_reduce_add_ps(acc)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,bmi2")]
    unsafe fn dot_k<const Q5: bool>(row: &[u8], q: &[Q8K]) -> f32 {
        let bs = if Q5 { 176 } else { 144 };
        let m4 = _mm512_set1_epi8(0x0f);
        let bit4 = _mm512_set1_epi8(0x10);
        let hi = _mm512_setr_epi64(0, 0, 0, 0, 4, 4, 4, 4);
        let mut acc = _mm512_setzero_ps();
        for (blk, y) in row.chunks_exact(bs).zip(q) {
            let d = h16(blk, 0) * y.d;
            let dmin = h16(blk, 2) * y.d;
            // eight 6-bit scales then eight 6-bit mins, packed in three u32
            let u = |i: usize| u32::from_le_bytes([blk[i], blk[i + 1], blk[i + 2], blk[i + 3]]);
            let (a, b, c) = (u(4), u(8), u(12));
            const K1: u32 = 0x3f3f3f3f;
            const K2: u32 = 0x0f0f0f0f;
            const K3: u32 = 0x03030303;
            let bytes = |lo: u32, hi: u32| {
                let v = (lo as u64 | ((hi as u64) << 32)) as i64;
                _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(v))
            };
            let sc = bytes(a & K1, (c & K2) | (((a >> 6) & K3) << 4));
            let mn = bytes(b & K1, ((c >> 4) & K2) | (((b >> 6) & K3) << 4));
            let ql = blk.as_ptr().add(if Q5 { 48 } else { 16 });
            let hbits = if Q5 {
                let h = _mm256_loadu_si256(blk.as_ptr().add(16) as *const __m256i);
                _mm512_broadcast_i64x4(h)
            } else {
                _mm512_setzero_si512()
            };
            let mut s = _mm512_setzero_si512();
            for j in 0..4 {
                let b = _mm256_loadu_si256(ql.add(32 * j) as *const __m256i);
                let b = _mm512_broadcast_i64x4(b);
                let mut w = _mm512_and_si512(_mm512_srlv_epi64(b, hi), m4);
                if Q5 {
                    // bit 2j of hbits for the low half, 2j + 1 for the high one, rotated to bit 4
                    let k = 4 - 2 * j as i64;
                    let r = _mm512_mask_set1_epi64(_mm512_set1_epi64(k), 0xf0, k - 1);
                    // w | (rotated & 0x10)
                    w = _mm512_ternarylogic_epi64(w, _mm512_rolv_epi64(hbits, r), bit4, 0xf8);
                }
                let yv = _mm512_loadu_si512(y.qs.as_ptr().add(64 * j) as *const __m512i);
                let p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, yv);
                s = _mm512_add_epi32(s, _mm512_mullo_epi32(p, spread(sc, j)));
            }
            let mins = with_sums(mn, y);
            acc = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(s), acc);
            acc = _mm512_fnmadd_ps(_mm512_set1_ps(dmin), _mm512_cvtepi32_ps(mins), acc);
        }
        _mm512_reduce_add_ps(acc)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,bmi2")]
    pub unsafe fn dot_q4k(row: &[u8], q: &[Q8K]) -> f32 {
        dot_k::<false>(row, q)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,bmi2")]
    pub unsafe fn dot_q5k(row: &[u8], q: &[Q8K]) -> f32 {
        dot_k::<true>(row, q)
    }
}

/// A pool of threads that spin for work, so a layer's experts start within microseconds. The caller
/// takes part too.
pub struct Pool {
    shared: Arc<Shared>,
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
        Pool { shared }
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

/// Buffers `experts` keeps from call to call.
#[derive(Default)]
pub struct Scratch {
    xq: Vec<Q8K>,
    /// each expert's hidden vector, and it quantised
    hid: Vec<f32>,
    hq: Vec<Q8K>,
}

/// out = sum over i of w[i] * expert_i(x), for experts of one layer (n inputs, nff hidden).
#[allow(clippy::too_many_arguments)]
pub fn experts(
    pool: &Pool,
    sc: &mut Scratch,
    x: &[f32],
    es: &[Expert],
    w: &[f32],
    n: usize,
    nff: usize,
    out: &mut [f32],
) {
    let m = es.len();
    if m == 0 {
        out.fill(0.0);
        return;
    }
    // QWEN4_CPU_EXACT (checking only, slow): f32 activations against dequantised rows
    static EXACT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let exact = *EXACT.get_or_init(|| std::env::var_os("QWEN4_CPU_EXACT").is_some());
    let dot_f = |ty: Ty, row: &[u8], v: &[f32]| -> f32 {
        let mut w = vec![0f32; v.len()];
        crate::quant::dequant(ty, row, &mut w);
        w.iter().zip(v).map(|(a, b)| a * b).sum()
    };
    let nb = nff / QK;
    sc.xq.resize(n / QK, Q8K::default());
    sc.hid.resize(m * nff, 0.0);
    sc.hq.resize(m * nb, Q8K::default());
    quant_q8k(x, &mut sc.xq);
    let row = |(ty, base): (Ty, *const u8), r: usize, len: usize| {
        let b = ty.row_bytes(len);
        (ty, unsafe {
            std::slice::from_raw_parts(base.add(r * b), b)
        })
    };
    // hidden = silu(gate x) * (up x), 16 rows of one expert a task
    const RG: usize = 16;
    let per = nff.div_ceil(RG);
    {
        let hp = SendPtr(sc.hid.as_mut_ptr());
        let xq = &sc.xq;
        pool.run(m * per, &|t| {
            let (e, c) = (t / per, t % per);
            let v = |mat: (Ty, *const u8), r: usize| {
                let (ty, src) = row(mat, r, n);
                if exact {
                    dot_f(ty, src, x)
                } else {
                    dot(ty, src, xq)
                }
            };
            let (r0, r1) = (c * RG, ((c + 1) * RG).min(nff));
            let mut g = [0f32; RG];
            for r in r0..r1 {
                g[r - r0] = v(es[e].gate, r);
            }
            for r in r0..r1 {
                let h = crate::ops::silu(g[r - r0]) * v(es[e].up, r);
                unsafe { *hp.get().add(e * nff + r) = h };
            }
        });
    }
    quant_q8k(&sc.hid, &mut sc.hq);
    // down: 64 output rows a task, every expert's weighted share
    const RD: usize = 64;
    {
        let op = SendPtr(out.as_mut_ptr());
        let (hq, hid) = (&sc.hq, &sc.hid);
        pool.run(n.div_ceil(RD), &|t| {
            let r0 = t * RD;
            let mut acc = [0f32; RD];
            let len = RD.min(n - r0);
            for (e, ex) in es.iter().enumerate() {
                for (i, a) in acc[..len].iter_mut().enumerate() {
                    let (ty, src) = row(ex.down, r0 + i, nff);
                    let v = if exact {
                        dot_f(ty, src, &hid[e * nff..(e + 1) * nff])
                    } else {
                        dot(ty, src, &hq[e * nb..(e + 1) * nb])
                    };
                    *a += w[e] * v;
                }
            }
            unsafe { std::ptr::copy_nonoverlapping(acc.as_ptr(), op.get().add(r0), len) };
        });
    }
}

/// A layer's experts over several tokens: expert i takes the pairs off[i]..off[i + 1], each a token (a row
/// of x) and the expert's weight for it.
pub struct Batch<'a> {
    pub es: &'a [Expert],
    pub off: &'a [usize],
    pub tok: &'a [u32],
    pub w: &'a [f32],
}

/// out row t = sum over token t's pairs of w * expert(x row t). Like `experts`, but each weight row is read
/// from RAM once for all the tokens that use it.
pub fn experts_batch(
    pool: &Pool,
    sc: &mut Scratch,
    x: &[f32],
    b: &Batch,
    n: usize,
    nff: usize,
    out: &mut [f32],
) {
    let (m, np, nt) = (b.es.len(), b.tok.len(), x.len() / n);
    let (nx, nb) = (n / QK, nff / QK);
    sc.xq.resize(nt * nx, Q8K::default());
    sc.hid.resize(np * nff, 0.0);
    sc.hq.resize(np * nb, Q8K::default());
    {
        let q = SendPtr(sc.xq.as_mut_ptr());
        pool.run(nt, &|t| {
            let to = unsafe { std::slice::from_raw_parts_mut(q.get().add(t * nx), nx) };
            quant_q8k(&x[t * n..(t + 1) * n], to);
        });
    }
    let row = |(ty, base): (Ty, *const u8), r: usize, len: usize| {
        let b = ty.row_bytes(len);
        (ty, unsafe {
            std::slice::from_raw_parts(base.add(r * b), b)
        })
    };
    const RG: usize = 16;
    let per = nff.div_ceil(RG);
    {
        let hp = SendPtr(sc.hid.as_mut_ptr());
        let xq = &sc.xq;
        pool.run(m * per, &|t| {
            let (e, c) = (t / per, t % per);
            for r in c * RG..((c + 1) * RG).min(nff) {
                let (ty, g) = row(b.es[e].gate, r, n);
                let (_, u) = row(b.es[e].up, r, n);
                let pairs = b.off[e]..b.off[e + 1];
                for (p, &v) in pairs.clone().zip(&b.tok[pairs]) {
                    let v = v as usize;
                    let xr = &xq[v * nx..(v + 1) * nx];
                    let h = crate::ops::silu(dot(ty, g, xr)) * dot(ty, u, xr);
                    unsafe { *hp.get().add(p * nff + r) = h };
                }
            }
        });
    }
    {
        let q = SendPtr(sc.hq.as_mut_ptr());
        let hid = &sc.hid;
        pool.run(np, &|p| {
            let to = unsafe { std::slice::from_raw_parts_mut(q.get().add(p * nb), nb) };
            quant_q8k(&hid[p * nff..(p + 1) * nff], to);
        });
    }
    const RD: usize = 64;
    let op = SendPtr(out.as_mut_ptr());
    let hq = &sc.hq;
    pool.run(n.div_ceil(RD), &|c| {
        let (r0, r1) = (c * RD, ((c + 1) * RD).min(n));
        // these rows of every token are this task's alone
        let at = |t: usize, r: usize| unsafe { &mut *op.get().add(t * n + r) };
        for t in 0..nt {
            (r0..r1).for_each(|r| *at(t, r) = 0.0);
        }
        for (e, ex) in b.es.iter().enumerate() {
            for r in r0..r1 {
                let (ty, d) = row(ex.down, r, nff);
                for p in b.off[e]..b.off[e + 1] {
                    *at(b.tok[p] as usize, r) += b.w[p] * dot(ty, d, &hq[p * nb..(p + 1) * nb]);
                }
            }
        }
    });
}

struct SendPtr<T>(*mut T);
impl<T> Clone for SendPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SendPtr<T> {}
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    fn get(self) -> *mut T {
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
                let tol = 1e-3 * want.abs().max(1.0);
                assert!((s - want).abs() < tol, "{ty:?} scalar {s} want {want}");
                for k in [Simd::Avx2, Simd::Vnni] {
                    if k <= simd() {
                        let v = dot_with(k, ty, &r, &q);
                        assert!((v - want).abs() < tol, "{ty:?} {k:?} {v} want {want}");
                    }
                }
            }
        }
    }

    /// `cargo test --release bench_simd -- --ignored --nocapture`: one thread, one expert
    #[test]
    #[ignore]
    fn bench_simd() {
        let mut seed = 3u64;
        let (n, nff) = (2048, 512);
        let x: Vec<f32> = (0..n).map(|_| rnd(&mut seed)).collect();
        let mut q = vec![Q8K::default(); n / QK];
        let t = std::time::Instant::now();
        for _ in 0..1000 {
            quant_q8k(std::hint::black_box(&x), &mut q);
        }
        println!("quantise x: {:.2} us", t.elapsed().as_secs_f64() * 1e3);
        for ty in [Ty::Iq4Xs, Ty::Q4K, Ty::Q5K] {
            let rows: Vec<u8> = (0..nff).flat_map(|_| row(ty, n, &mut seed)).collect();
            for k in [Simd::Scalar, Simd::Avx2, Simd::Vnni] {
                if k > simd() {
                    continue;
                }
                let t = std::time::Instant::now();
                let mut s = 0f32;
                for _ in 0..20 {
                    for r in rows.chunks_exact(ty.row_bytes(n)) {
                        s += dot_with(k, ty, r, &q);
                    }
                }
                let us = t.elapsed().as_secs_f64() / 20.0 * 1e6;
                std::hint::black_box(s);
                println!(
                    "{ty:?} {k:?}: {us:.1} us, {:.1} GB/s",
                    rows.len() as f64 / us / 1e3
                );
            }
        }
    }

    #[test]
    fn a_batch_matches_its_tokens_one_by_one() {
        let (n, nff, nt) = (512, 256, 5);
        let mut seed = 5;
        let mats: Vec<[Vec<u8>; 3]> = (0..4)
            .map(|_| {
                let mut mat = |ty: Ty, rows: usize, len: usize| -> Vec<u8> {
                    (0..rows).flat_map(|_| row(ty, len, &mut seed)).collect()
                };
                [
                    mat(Ty::Iq4Xs, nff, n),
                    mat(Ty::Iq4Xs, nff, n),
                    mat(Ty::Q4K, n, nff),
                ]
            })
            .collect();
        let es: Vec<Expert> = mats
            .iter()
            .map(|[g, u, d]| Expert {
                gate: (Ty::Iq4Xs, g.as_ptr()),
                up: (Ty::Iq4Xs, u.as_ptr()),
                down: (Ty::Q4K, d.as_ptr()),
            })
            .collect();
        let x: Vec<f32> = (0..nt * n).map(|_| rnd(&mut seed)).collect();
        // token 3 uses no expert
        let users: [&[u32]; 4] = [&[0, 1, 2, 4], &[1], &[4, 0], &[2, 1, 0]];
        let mut off = vec![0];
        let (mut tok, mut w) = (vec![], vec![]);
        for u in users {
            tok.extend_from_slice(u);
            w.extend(u.iter().map(|_| rnd(&mut seed)));
            off.push(tok.len());
        }
        let pool = Pool::new(3);
        let mut out = vec![7f32; nt * n];
        let job = Batch {
            es: &es,
            off: &off,
            tok: &tok,
            w: &w,
        };
        experts_batch(&pool, &mut Scratch::default(), &x, &job, n, nff, &mut out);
        for t in 0..nt {
            let mine: Vec<(Expert, f32)> = (0..4)
                .flat_map(|e| (off[e]..off[e + 1]).map(move |p| (e, p)))
                .filter(|&(_, p)| tok[p] as usize == t)
                .map(|(e, p)| (es[e], w[p]))
                .collect();
            let (e1, w1): (Vec<_>, Vec<_>) = mine.into_iter().unzip();
            let mut one = vec![0f32; n];
            let xt = &x[t * n..(t + 1) * n];
            experts(
                &pool,
                &mut Scratch::default(),
                xt,
                &e1,
                &w1,
                n,
                nff,
                &mut one,
            );
            for (a, b) in one.iter().zip(&out[t * n..(t + 1) * n]) {
                assert!(
                    (a - b).abs() <= 1e-5 * (1.0 + a.abs()),
                    "token {t}: {a} {b}"
                );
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
