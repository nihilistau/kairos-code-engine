//! Row dequantisation for the ggml formats this model uses (layouts as in ggml-quants.c).

use crate::gguf::Ty;

pub fn f16(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            // subnormal: renormalise
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            (s << 31) | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        (s << 31) | 0x7f80_0000 | (m << 13)
    } else {
        (s << 31) | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

fn h(b: &[u8], i: usize) -> f32 {
    f16(u16::from_le_bytes([b[i], b[i + 1]]))
}

const IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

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

/// Dequantise one row of `out.len()` elements from `src`.
pub fn dequant(ty: Ty, src: &[u8], out: &mut [f32]) {
    let n = out.len();
    match ty {
        Ty::F32 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f32::from_le_bytes(src[4 * i..4 * i + 4].try_into().unwrap());
            }
        }
        Ty::F16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = h(src, 2 * i);
            }
        }
        Ty::Bf16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o =
                    f32::from_bits((u16::from_le_bytes([src[2 * i], src[2 * i + 1]]) as u32) << 16);
            }
        }
        Ty::Q8_0 => {
            for (bi, blk) in src.as_chunks::<34>().0.iter().take(n / 32).enumerate() {
                let d = h(blk, 0);
                let y = &mut out[bi * 32..bi * 32 + 32];
                for j in 0..32 {
                    y[j] = d * (blk[2 + j] as i8) as f32;
                }
            }
        }
        Ty::Q4_1 => {
            for (bi, blk) in src.as_chunks::<20>().0.iter().take(n / 32).enumerate() {
                let d = h(blk, 0);
                let m = h(blk, 2);
                let qs = &blk[4..20];
                let y = &mut out[bi * 32..bi * 32 + 32];
                for j in 0..16 {
                    y[j] = (qs[j] & 0xf) as f32 * d + m;
                    y[j + 16] = (qs[j] >> 4) as f32 * d + m;
                }
            }
        }
        Ty::Q4K => {
            for (bi, blk) in src.as_chunks::<144>().0.iter().take(n / 256).enumerate() {
                let d = h(blk, 0);
                let dmin = h(blk, 2);
                let sc = &blk[4..16];
                let mut q = &blk[16..144];
                let y = &mut out[bi * 256..bi * 256 + 256];
                let mut is = 0;
                let mut o = 0;
                for _ in 0..4 {
                    let (s1, m1) = scale_min_k4(is, sc);
                    let (s2, m2) = scale_min_k4(is + 1, sc);
                    let (d1, m1) = (d * s1 as f32, dmin * m1 as f32);
                    let (d2, m2) = (d * s2 as f32, dmin * m2 as f32);
                    for l in 0..32 {
                        y[o + l] = d1 * (q[l] & 0xf) as f32 - m1;
                    }
                    for l in 0..32 {
                        y[o + 32 + l] = d2 * (q[l] >> 4) as f32 - m2;
                    }
                    q = &q[32..];
                    is += 2;
                    o += 64;
                }
            }
        }
        Ty::Q5K => {
            for (bi, blk) in src.as_chunks::<176>().0.iter().take(n / 256).enumerate() {
                let d = h(blk, 0);
                let dmin = h(blk, 2);
                let sc = &blk[4..16];
                let qh = &blk[16..48];
                let mut ql = &blk[48..176];
                let y = &mut out[bi * 256..bi * 256 + 256];
                let (mut is, mut o) = (0, 0);
                let (mut u1, mut u2) = (1u8, 2u8);
                for _ in 0..4 {
                    let (s1, m1) = scale_min_k4(is, sc);
                    let (s2, m2) = scale_min_k4(is + 1, sc);
                    let (d1, m1) = (d * s1 as f32, dmin * m1 as f32);
                    let (d2, m2) = (d * s2 as f32, dmin * m2 as f32);
                    for l in 0..32 {
                        let v = (ql[l] & 0xf) + if qh[l] & u1 != 0 { 16 } else { 0 };
                        y[o + l] = d1 * v as f32 - m1;
                    }
                    for l in 0..32 {
                        let v = (ql[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
                        y[o + 32 + l] = d2 * v as f32 - m2;
                    }
                    ql = &ql[32..];
                    is += 2;
                    o += 64;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        Ty::Iq4Xs => {
            for (bi, blk) in src.as_chunks::<136>().0.iter().take(n / 256).enumerate() {
                let d = h(blk, 0);
                let sh = u16::from_le_bytes([blk[2], blk[3]]);
                let sl = &blk[4..8];
                let qs = &blk[8..136];
                let y = &mut out[bi * 256..bi * 256 + 256];
                for ib in 0..8 {
                    let ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xf) as i32
                        | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                    let dl = d * (ls - 32) as f32;
                    let q = &qs[16 * ib..16 * ib + 16];
                    for j in 0..16 {
                        y[32 * ib + j] = dl * IQ4NL[(q[j] & 0xf) as usize] as f32;
                        y[32 * ib + j + 16] = dl * IQ4NL[(q[j] >> 4) as usize] as f32;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_values() {
        assert_eq!(f16(0x3c00), 1.0);
        assert_eq!(f16(0xc000), -2.0);
        assert_eq!(f16(0x0001), 5.960_464_5e-8);
        assert_eq!(f16(0x7bff), 65504.0);
    }

    #[test]
    fn q8_0_block() {
        let mut b = vec![0u8; 34];
        b[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // 0.5
        for j in 0..32 {
            b[2 + j] = (j as i8 - 16) as u8;
        }
        let mut out = [0f32; 32];
        dequant(Ty::Q8_0, &b, &mut out);
        assert_eq!(out[0], -8.0);
        assert_eq!(out[31], 7.5);
    }
}
