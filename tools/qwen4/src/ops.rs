//! f32 building blocks. Matmuls dequantise each weight row once and dot it with every token.

use crate::gguf::{Tensor, Ty};
use crate::quant::dequant;
use rayon::prelude::*;

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

/// y[t][r] = W[r] . x[t], for `rows` rows of `n_in` starting at byte `data`.
pub fn matmul_raw(ty: Ty, data: &[u8], n_in: usize, rows: usize, x: &[f32], t: usize) -> Vec<f32> {
    assert_eq!(x.len(), n_in * t);
    let rb = ty.row_bytes(n_in);
    const R: usize = 8;
    let mut yt = vec![0f32; rows * t];
    yt.par_chunks_mut(R * t)
        .enumerate()
        .for_each(|(ci, chunk)| {
            let mut row = vec![0f32; n_in];
            let r0 = ci * R;
            for r in 0..chunk.len() / t {
                dequant(ty, &data[(r0 + r) * rb..(r0 + r + 1) * rb], &mut row);
                for tt in 0..t {
                    chunk[r * t + tt] = dot(&row, &x[tt * n_in..(tt + 1) * n_in]);
                }
            }
        });
    let mut y = vec![0f32; rows * t];
    for r in 0..rows {
        for tt in 0..t {
            y[tt * rows + r] = yt[r * t + tt];
        }
    }
    y
}

pub fn matmul(w: &Tensor, x: &[f32], t: usize) -> Vec<f32> {
    matmul_raw(w.ty, w.data, w.n_in(), w.n_out(), x, t)
}

/// Rows [r0, r0+n) of a 2D weight, or of the matrix `e` of a 3D one (experts).
pub fn matmul_slice(w: &Tensor, e: usize, x: &[f32], t: usize) -> Vec<f32> {
    let rb = w.row_bytes();
    let rows = w.ne[1];
    let off = e * rows * rb;
    matmul_raw(w.ty, &w.data[off..off + rows * rb], w.n_in(), rows, x, t)
}

pub fn vec_of(w: &Tensor) -> Vec<f32> {
    let n = w.ne.iter().product();
    let mut v = vec![0f32; n];
    dequant(w.ty, w.data, &mut v);
    v
}

pub fn rms_norm(x: &mut [f32], w: Option<&[f32]>, eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ms + eps).sqrt();
    match w {
        Some(w) => x.iter_mut().zip(w).for_each(|(v, g)| *v *= s * g),
        None => x.iter_mut().for_each(|v| *v *= s),
    }
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}
