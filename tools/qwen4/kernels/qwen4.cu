// Qwen4 decode kernels (one token at a time). Weights stay in their GGUF block formats and are
// dequantised inside the matrix-vector products. Everything is f32 except the KV cache (f16).
// Compiled to PTX by build.rs; launched through the driver API from gpu.rs.

#include <cuda_fp16.h>
#include <stdint.h>

#define WARP 32
#define NEG_INF __int_as_float(0xff800000)

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
// sum over a block of up to 1024 threads; every thread gets the result
__device__ float block_sum(float v) {
    __shared__ float s[32];
    __syncthreads();
    v = warp_sum(v);
    int w = threadIdx.x / WARP, l = threadIdx.x % WARP;
    if (l == 0) s[w] = v;
    __syncthreads();
    int nw = (blockDim.x + WARP - 1) / WARP;
    v = l < nw ? s[l] : 0.f;
    v = warp_sum(v);
    return v;
}
__device__ float block_max(float v) {
    __shared__ float s[32];
    __syncthreads();
    v = warp_max(v);
    int w = threadIdx.x / WARP, l = threadIdx.x % WARP;
    if (l == 0) s[w] = v;
    __syncthreads();
    int nw = (blockDim.x + WARP - 1) / WARP;
    v = l < nw ? s[l] : NEG_INF;
    return warp_max(v);
}

__device__ __forceinline__ float sigmoidf(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x * sigmoidf(x); }
__device__ __forceinline__ float h2f(const uint8_t* p) {
    return __half2float(__ushort_as_half((uint16_t)(p[0] | (p[1] << 8))));
}

__constant__ int8_t IQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// IQ4_NL value of a 4-bit index without a memory lookup (a warp reading different __constant__
// addresses is serialised): the table packed into four words, one byte picked with __byte_perm
__device__ __forceinline__ int iq4nl(uint32_t i) {
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    uint32_t b = i < 8 ? __byte_perm(t0, t1, i) : __byte_perm(t2, t3, i - 8);
    return (int)(int8_t)(b & 0xff);
}

// ---------------------------------------------------------------------------------------------
// Matrix-vector products. One warp per output row. The lanes of a warp read neighbouring bytes of
// the row (8-byte loads), so a warp's loads are contiguous; x is read through the read-only cache.
// fmt: 0 F32, 1 BF16, 8 Q8_0, 12 Q4_K, 13 Q5_K, 23 IQ4_XS (ggml type ids)

__device__ __forceinline__ void ld_x8(const float* x, float* v) {
    float4 a = __ldg((const float4*)x), b = __ldg((const float4*)x + 1);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

// K-quant 6-bit scale and min of sub-block j
__device__ __forceinline__ void k_scale_min(const uint8_t* sc, int j, int& s, int& m) {
    if (j < 4) {
        s = sc[j] & 63;
        m = sc[j + 4] & 63;
    } else {
        s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
        m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
}

template <int FMT>
__device__ float row_dot(const uint8_t* row, const float* x, int n, int lane) {
    float acc = 0.f;
    float xv[8], xw[8];
    if (FMT == 0) {
        const float* r = (const float*)row;
        int i = 4 * lane;
        for (; i + 3 < n; i += 4 * WARP) {
            float4 w = *(const float4*)(r + i);
            float4 v = __ldg((const float4*)(x + i));
            acc += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
        }
        for (; i < n; i++) acc += r[i] * x[i];
    } else if (FMT == 1) {
        const uint16_t* r = (const uint16_t*)row;
        int i = 4 * lane;
        for (; i + 3 < n; i += 4 * WARP) {
            uint2 w = *(const uint2*)(r + i);
            float4 v = __ldg((const float4*)(x + i));
            acc += __uint_as_float(w.x << 16) * v.x + __uint_as_float(w.x & 0xffff0000u) * v.y +
                   __uint_as_float(w.y << 16) * v.z + __uint_as_float(w.y & 0xffff0000u) * v.w;
        }
        for (; i < n; i++) acc += __uint_as_float(((uint32_t)r[i]) << 16) * x[i];
    } else if (FMT == 8) {
        // 4 lanes per 34-byte block, 8 quants each; a warp covers 8 blocks
        int part = lane % 4;
#pragma unroll 4
        for (int b = lane / 4; b < n / 32; b += 8) {
            const uint8_t* blk = row + b * 34;
            float d = h2f(blk);
            const uint16_t* q2 = (const uint16_t*)(blk + 2 + 8 * part);
            ld_x8(x + b * 32 + 8 * part, xv);
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                uint16_t w = q2[j];
                s += (float)(int8_t)(w & 0xff) * xv[2 * j] + (float)(int8_t)(w >> 8) * xv[2 * j + 1];
            }
            acc += d * s;
        }
    } else if (FMT == 23) {
        // 16 lanes per 136-byte super-block: lane u takes 8 bytes of sub-block u/2 (16 quants)
        int u = lane % 16, j = u / 2, h = u % 2;
        for (int ib = lane / 16; ib < n / 256; ib += 2) {
            const uint8_t* blk = row + ib * 136;
            float d = h2f(blk);
            uint16_t sh = blk[2] | (blk[3] << 8);
            int ls = ((blk[4 + j / 2] >> (4 * (j % 2))) & 0xF) | (((sh >> (2 * j)) & 3) << 4);
            uint2 q = *(const uint2*)(blk + 8 + 16 * j + 8 * h);
            const float* xb = x + ib * 256 + 32 * j + 8 * h;
            ld_x8(xb, xv);
            ld_x8(xb + 16, xw);
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                uint32_t byte = ((i < 4 ? q.x : q.y) >> (8 * (i % 4))) & 0xff;
                s += iq4nl(byte & 0xF) * xv[i] + iq4nl(byte >> 4) * xw[i];
            }
            acc += d * (ls - 32) * s;
        }
    } else if (FMT == 12 || FMT == 13) {
        // 16 lanes per super-block: lane u takes 8 bytes of qs pair p = u/4 (sub-blocks 2p, 2p+1)
        const int bs = FMT == 12 ? 144 : 176;
        int u = lane % 16, p = u / 4, c = u % 4;
        for (int ib = lane / 16; ib < n / 256; ib += 2) {
            const uint8_t* blk = row + ib * bs;
            float d = h2f(blk), dmin = h2f(blk + 2);
            int s0, m0, s1, m1;
            k_scale_min(blk + 4, 2 * p, s0, m0);
            k_scale_min(blk + 4, 2 * p + 1, s1, m1);
            uint2 q = *(const uint2*)(blk + (FMT == 12 ? 16 : 48) + 32 * p + 8 * c);
            uint2 qh = make_uint2(0, 0);
            if (FMT == 13) qh = *(const uint2*)(blk + 16 + 8 * c);
            const float* xb = x + ib * 256 + 64 * p + 8 * c;
            ld_x8(xb, xv);
            ld_x8(xb + 32, xw);
            float sq0 = 0.f, sx0 = 0.f, sq1 = 0.f, sx1 = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                uint32_t byte = ((i < 4 ? q.x : q.y) >> (8 * (i % 4))) & 0xff;
                int lo = byte & 0xF, hi = byte >> 4;
                if (FMT == 13) {
                    uint32_t hb = ((i < 4 ? qh.x : qh.y) >> (8 * (i % 4))) & 0xff;
                    lo += ((hb >> (2 * p)) & 1) << 4;
                    hi += ((hb >> (2 * p + 1)) & 1) << 4;
                }
                sq0 += lo * xv[i];
                sx0 += xv[i];
                sq1 += hi * xw[i];
                sx1 += xw[i];
            }
            acc += d * (s0 * sq0 + s1 * sq1) - dmin * (m0 * sx0 + m1 * sx1);
        }
    }
    return warp_sum(acc);
}

// x quantised for the dp4a kernels: xq[n] int8, then n/32 float scales (one per 32 values).
// One warp per 32 values.
extern "C" __global__ void quant_x_q8(const float* x, int8_t* xq, int n) {
    int b = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP, lane = threadIdx.x % WARP;
    if (b >= n / 32) return;
    float v = x[b * 32 + lane];
    float amax = warp_max(fabsf(v));
    float d = amax / 127.f;
    xq[b * 32 + lane] = (int8_t)(d > 0.f ? __float2int_rn(v / d) : 0);
    if (lane == 0) ((float*)(xq + n))[b] = d;
}

// Q8_0 row . quantised x with dp4a: 4 lanes per 34-byte block, 8 quants each
__device__ __forceinline__ float row_dot_q8_dp4a(const uint8_t* row, const int8_t* xq, int n, int lane) {
    const float* xd = (const float*)(xq + n);
    int part = lane % 4;
    float acc = 0.f;
#pragma unroll 2
    for (int b = lane / 4; b < n / 32; b += 8) {
        const uint8_t* blk = row + b * 34;
        float d = h2f(blk);
        const uint16_t* q2 = (const uint16_t*)(blk + 2 + 8 * part);
        int w0 = q2[0] | (q2[1] << 16), w1 = q2[2] | (q2[3] << 16);
        int2 xv = __ldg((const int2*)(xq + b * 32 + 8 * part));
        int sum = __dp4a(w0, xv.x, __dp4a(w1, xv.y, 0));
        acc += d * __ldg(xd + b) * (float)sum;
    }
    return warp_sum(acc);
}

extern "C" __global__ void gemv_q8_0_dp4a(const uint8_t* W, int row_bytes, const int8_t* xq, float* y, int n_in,
                                          int n_out, int acc) {
    int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    int r = blockIdx.x * (blockDim.x / WARP) + warp;
    if (r >= n_out) return;
    float v = row_dot_q8_dp4a(W + (size_t)r * row_bytes, xq, n_in, lane);
    if (lane == 0) y[r] = acc ? y[r] + v : v;
}

// y[r] = W[r] . x  (+ y[r] if accumulate), rows [0, n_out). blockDim = 256 (8 rows per block).
template <int FMT>
__device__ void gemv_body(const uint8_t* W, int row_bytes, const float* x, float* y, int n_in, int n_out, int acc) {
    int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    int r = blockIdx.x * (blockDim.x / WARP) + warp;
    if (r >= n_out) return;
    float v = row_dot<FMT>(W + (size_t)r * row_bytes, x, n_in, lane);
    if (lane == 0) y[r] = acc ? y[r] + v : v;
}

#define GEMV(NAME, FMT)                                                                                         \
    extern "C" __global__ void NAME(const uint8_t* W, int row_bytes, const float* x, float* y, int n_in,        \
                                    int n_out, int acc) {                                                       \
        gemv_body<FMT>(W, row_bytes, x, y, n_in, n_out, acc);                                                   \
    }
GEMV(gemv_f32, 0)
GEMV(gemv_bf16, 1)
GEMV(gemv_q8_0, 8)
GEMV(gemv_q4_k, 12)
GEMV(gemv_q5_k, 13)
GEMV(gemv_iq4_xs, 23)

// Several experts at once: W_e = ptrs[e], x_e = x + e*x_stride, y_e = y + e*n_out. grid.y = expert.
template <int FMT>
__device__ void moe_gemv_body(const uint64_t* ptrs, int row_bytes, const float* x, int x_stride, float* y, int n_in,
                              int n_out) {
    int e = blockIdx.y;
    const float* xe = x + (size_t)e * x_stride;
    int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    int r = blockIdx.x * (blockDim.x / WARP) + warp;
    if (r >= n_out) return;
    const uint8_t* W = (const uint8_t*)ptrs[e];
    float v = row_dot<FMT>(W + (size_t)r * row_bytes, xe, n_in, lane);
    if (lane == 0) y[(size_t)e * n_out + r] = v;
}
#define MOE_GEMV(NAME, FMT)                                                                                     \
    extern "C" __global__ void NAME(const uint64_t* ptrs, int row_bytes, const float* x, int x_stride, float* y, \
                                    int n_in, int n_out) {                                                      \
        moe_gemv_body<FMT>(ptrs, row_bytes, x, x_stride, y, n_in, n_out);                                       \
    }
MOE_GEMV(moe_gemv_q8_0, 8)
MOE_GEMV(moe_gemv_q4_k, 12)
MOE_GEMV(moe_gemv_q5_k, 13)
MOE_GEMV(moe_gemv_iq4_xs, 23)

// ---------------------------------------------------------------------------------------------
// Small elementwise pieces.

// RMSNorm of each of `groups` rows of n, times w (n*groups, or n if w_stride is 0). grid = groups.
extern "C" __global__ void rms_norm_rows(const float* x, const float* w, int w_stride, float* y, int n, float eps) {
    const float* xr = x + (size_t)blockIdx.x * n;
    float* yr = y + (size_t)blockIdx.x * n;
    const float* wr = w ? w + (size_t)blockIdx.x * w_stride : nullptr;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss);
    float s = rsqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * s * (wr ? wr[i] : 1.f);
}

// hyper-connection: lo_inject[n_lo + n_inj] -> lo = silu(v/hc), inject = v/hc
extern "C" __global__ void hc_lo(float* v, int n_lo, int n_inj, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_lo) v[i] = siluf(v[i] / hc);
    else if (i < n_lo + n_inj) v[i] = v[i] / hc;
}

// mixed[d] = mean_s xn[s][d] * sigmoid(gate[s][d])
extern "C" __global__ void hc_pre(const float* xn, const float* gate, float* mixed, int n, int hc) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n) return;
    float s = 0.f;
    for (int k = 0; k < hc; k++) s += xn[k * n + d] * sigmoidf(gate[k * n + d]);
    mixed[d] = s / hc;
}

// res[s][d] += out[d] * 2*sigmoid(inject[s])
extern "C" __global__ void hc_post(float* res, const float* out, const float* inject, int n, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    int s = i / n, d = i % n;
    res[i] += out[d] * 2.f * sigmoidf(inject[s]);
}

// res[s][:] = emb for every stream
extern "C" __global__ void hc_init(float* res, const float* emb, int n, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * hc) res[i] = emb[i % n];
}

extern "C" __global__ void add_scaled(float* y, const float* x, const float* scale_ptr, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i] * (scale_ptr ? *scale_ptr : 1.f);
}

// h[i] = silu(g[i]) * u[i]
extern "C" __global__ void swiglu(const float* g, const float* u, float* h, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = siluf(g[i]) * u[i];
}

// ---------------------------------------------------------------------------------------------
// MoE routing: softmax over n_exp logits, top-k, renormalised. One block of n_exp threads.
// Writes ids (int) and weights (float). Also the shared-expert gate: sigmoid(shg).
extern "C" __global__ void moe_route(const float* logits, int n_exp, int k, int* ids, float* wts, const float* shg,
                                     float* shg_out) {
    __shared__ float p[512];
    __shared__ int taken[512];
    int t = threadIdx.x;
    float l = t < n_exp ? logits[t] : NEG_INF;
    float mx = block_max(l);
    float e = t < n_exp ? __expf(l - mx) : 0.f;
    float sum = block_sum(e);
    if (t < n_exp) {
        p[t] = e / sum;
        taken[t] = 0;
    }
    __syncthreads();
    // top-k by the first warp: each lane keeps its best candidates, k rounds of a warp argmax
    if (t < WARP) {
        float ws = 0.f;
        for (int j = 0; j < k; j++) {
            float bv = -1.f;
            int best = n_exp;
            for (int i = t; i < n_exp; i += WARP)
                if (!taken[i] && p[i] > bv) { bv = p[i]; best = i; }
            for (int o = 16; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffff, bv, o);
                int oi = __shfl_xor_sync(0xffffffff, best, o);
                if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
            }
            if (t == 0) {
                taken[best] = 1;
                ids[j] = best;
                wts[j] = bv;
            }
            ws += bv;
            __syncwarp();
        }
        ws = fmaxf(ws, 6.103515625e-5f);
        if (t < k) wts[t] /= ws;
        if (t == 0 && shg) *shg_out = sigmoidf(*shg);
    }
}

// out[d] = sum_e w[e] * y[e][d] + shw * sh[d]
extern "C" __global__ void moe_combine(const float* y, const float* w, int k, const float* sh, const float* shw,
                                       float* out, int n) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n) return;
    float s = 0.f;
    for (int e = 0; e < k; e++) s += w[e] * y[e * n + d];
    out[d] = s + (sh ? *shw * sh[d] : 0.f);
}

// ---------------------------------------------------------------------------------------------
// Gated DeltaNet, one token.
// conv: x[ch] new column; state[(K-1)][ch] the previous columns (oldest first); w[ch][K].
// y = silu(conv), then q and k heads (the first 2*nk heads of ds) are l2-normed.
extern "C" __global__ void gdn_conv(const float* x, float* state, const float* w, float* y, int ch, int K) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float s = w[c * K + K - 1] * x[c];
    for (int k = 0; k < K - 1; k++) s += w[c * K + k] * state[k * ch + c];
    for (int k = 0; k < K - 2; k++) state[k * ch + c] = state[(k + 1) * ch + c];
    state[(K - 2) * ch + c] = x[c];
    y[c] = siluf(s);
}

// l2-normalise each of `heads` rows of ds: x / sqrt(sum x^2 + eps). grid = heads, block = ds.
extern "C" __global__ void l2_norm_rows(float* x, int ds, float eps) {
    float* r = x + (size_t)blockIdx.x * ds;
    float v = threadIdx.x < ds ? r[threadIdx.x] : 0.f;
    float ss = block_sum(v * v);
    if (threadIdx.x < ds) r[threadIdx.x] = v * rsqrtf(ss + eps);
}

// One value head per block, ds threads; thread j owns column j of the state S[i][j].
// y holds q | k | v (after conv); ba holds beta | alpha logits; out[h][ds] the attention output,
// then gated RMSNorm with z and norm weight.
extern "C" __global__ void gdn_step(const float* y, const float* ba, const float* dt, const float* a, float* S,
                                    const float* z, const float* norm_w, float* out, int ds, int nk, int nv,
                                    float eps) {
    extern __shared__ float sh[];  // q[ds] k[ds]
    int h = blockIdx.x, j = threadIdx.x;
    int kh = h % nk;
    const float* q = y + kh * ds;
    const float* k = y + nk * ds + kh * ds;
    const float* v = y + 2 * nk * ds + h * ds;
    float* qs = sh;
    float* ks = sh + ds;
    qs[j] = q[j];
    ks[j] = k[j];
    __syncthreads();
    float beta = sigmoidf(ba[h]);
    float al = ba[nv + h] + dt[h];
    float g = (al > 20.f ? al : log1pf(__expf(al))) * a[h];
    float decay = __expf(g);
    // S[i][j] at Sh[i*ds + j]: thread j walks column j, so a warp reads consecutive floats
    float* m = S + (size_t)h * ds * ds + j;
    float dot = 0.f;
    for (int i = 0; i < ds; i++) {
        float s = m[(size_t)i * ds] * decay;
        m[(size_t)i * ds] = s;
        dot += s * ks[i];
    }
    float delta = (v[j] - dot) * beta;
    float o = 0.f;
    for (int i = 0; i < ds; i++) {
        float s = m[(size_t)i * ds] + ks[i] * delta;
        m[(size_t)i * ds] = s;
        o += s * qs[i];
    }
    o *= rsqrtf((float)ds);
    // gated RMSNorm over the head
    float ss = block_sum(o * o);
    float r = o * rsqrtf(ss / ds + eps) * norm_w[j];
    out[h * ds + j] = r * sigmoidf(z[h * ds + j]);
}

// ---------------------------------------------------------------------------------------------
// Full attention, one token.

// partial NeoX RoPE on the first n_rot dims of a head
__device__ void rope_head(float* x, int n_rot, int pos, float base) {
    for (int i = threadIdx.x; i < n_rot / 2; i += blockDim.x) {
        float th = pos * powf(base, -2.f * i / n_rot);
        float s, c;
        sincosf(th, &s, &c);
        float a = x[i], b = x[i + n_rot / 2];
        x[i] = a * c - b * s;
        x[i + n_rot / 2] = a * s + b * c;
    }
}

// q_full [nh][2*hd] (q | gate per head) -> q [nh][hd] normed + roped; gate [nh][hd]
// k [nkv][hd], v [nkv][hd] -> normed + roped k, both stored at cache slot *pos_p (f16)
// grid = nh + nkv, block = hd
extern "C" __global__ void attn_prep(const float* qf, const float* k, const float* v, const float* qn, const float* kn,
                                     float* q, float* gate, __half* kc, __half* vc, int nh, int nkv, int hd,
                                     int n_rot, const int* pos_p, float base, float eps) {
    __shared__ float buf[512];
    int pos = *pos_p;
    int b = blockIdx.x, t = threadIdx.x;
    const float* src = b < nh ? qf + b * 2 * hd : k + (b - nh) * hd;
    const float* w = b < nh ? qn : kn;
    float x = src[t];
    float ss = block_sum(x * x);
    buf[t] = x * rsqrtf(ss / hd + eps) * w[t];
    __syncthreads();
    rope_head(buf, n_rot, pos, base);
    __syncthreads();
    if (b < nh) {
        q[b * hd + t] = buf[t];
        gate[b * hd + t] = qf[b * 2 * hd + hd + t];
    } else {
        int g = b - nh;
        kc[((size_t)pos * nkv + g) * hd + t] = __float2half(buf[t]);
        vc[((size_t)pos * nkv + g) * hd + t] = __float2half(v[g * hd + t]);
    }
}

// One block per query head (block = hd threads): scores over cells, softmax, weighted v, sigmoid gate.
// cells: list of n_cells cache slots, or null for 0..n_cells-1. Scores go through global scratch
// (per head n_max floats) since a 256k context does not fit in shared memory.
extern "C" __global__ void attn_decode(const float* q, const float* gate, const __half* kc, const __half* vc,
                                       const int* cells, int n_cells, const int* pos_p, float* scratch, int n_max,
                                       float* out, int nh, int nkv, int hd) {
    extern __shared__ float qs[];
    // without a cell list: every cell up to the current position
    if (!cells) n_cells = *pos_p + 1;
    int h = blockIdx.x, t = threadIdx.x;
    int g = h / (nh / nkv);
    qs[t] = q[h * hd + t];
    __syncthreads();
    float* sc = scratch + (size_t)h * n_max;
    float scale = rsqrtf((float)hd);
    int warp = t / WARP, lane = t % WARP, nw = blockDim.x / WARP;
    // one warp per cell
    float mx = NEG_INF;
    for (int c = warp; c < n_cells; c += nw) {
        int cell = cells ? cells[c] : c;
        const __half* kr = kc + ((size_t)cell * nkv + g) * hd;
        float s = 0.f;
        for (int i = lane; i < hd; i += WARP) s += qs[i] * __half2float(kr[i]);
        s = warp_sum(s) * scale;
        if (lane == 0) sc[c] = s;
        mx = fmaxf(mx, s);
    }
    mx = block_max(mx);
    float sum = 0.f;
    __syncthreads();
    for (int c = t; c < n_cells; c += blockDim.x) {
        float e = __expf(sc[c] - mx);
        sc[c] = e;
        sum += e;
    }
    sum = block_sum(sum);
    __syncthreads();
    float o = 0.f;
    for (int c = 0; c < n_cells; c++) {
        int cell = cells ? cells[c] : c;
        o += sc[c] * __half2float(vc[((size_t)cell * nkv + g) * hd + t]);
    }
    out[h * hd + t] = o / sum * sigmoidf(gate[h * hd + t]);
}

// ---------------------------------------------------------------------------------------------
// QSA indexer, one token (pos read from pos_p). k_raw[idim] is stored at raw[pos]; when pos completes a block of kp,
// that block's pooled key (mean, normed, roped to the block's first position) goes to pooled[b].
// q [nih][idim] is normed and roped in place. block = idim.
extern "C" __global__ void qsa_prep(const float* k_raw, float* raw, float* pooled, const float* kn, float* q,
                                    const float* qn, int nih, int idim, int kp, const int* pos_p, int n_rot,
                                    float base, float eps) {
    __shared__ float buf[256];
    int pos = *pos_p;
    int t = threadIdx.x;
    raw[(size_t)pos * idim + t] = k_raw[t];
    for (int h = 0; h < nih; h++) {
        float x = q[h * idim + t];
        float ss = block_sum(x * x);
        buf[t] = x * rsqrtf(ss / idim + eps) * qn[t];
        __syncthreads();
        rope_head(buf, n_rot, pos, base);
        __syncthreads();
        q[h * idim + t] = buf[t];
        __syncthreads();
    }
    if ((pos + 1) % kp == 0) {
        int b = pos / kp;
        __threadfence_block();
        float m = 0.f;
        for (int i = 0; i < kp; i++) m += (i == kp - 1 ? k_raw[t] : raw[(size_t)(b * kp + i) * idim + t]);
        m /= kp;
        float ss = block_sum(m * m);
        buf[t] = m * rsqrtf(ss / idim + eps) * kn[t];
        __syncthreads();
        rope_head(buf, n_rot, b * kp, base);
        __syncthreads();
        pooled[(size_t)b * idim + t] = buf[t];
    }
}

// score[b] = sum_h relu(q_h . pooled_b) * w, for b < n_pool. One warp per pool.
extern "C" __global__ void qsa_score(const float* q, const float* pooled, float* score, int n_pool, int nih, int idim,
                                     float w) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / WARP, lane = threadIdx.x % WARP;
    if (warp >= n_pool) return;
    const float* pk = pooled + (size_t)warp * idim;
    float s = 0.f;
    for (int h = 0; h < nih; h++) {
        float d = 0.f;
        for (int i = lane; i < idim; i += WARP) d += q[h * idim + i] * pk[i];
        d = warp_sum(d);
        s += fmaxf(d, 0.f);
    }
    if (lane == 0) score[warp] = s * w;
}

// ---------------------------------------------------------------------------------------------
// PLE block, one token. key[hc*n], value[n] from the projections; res[hc][n] the residual.
// gate_s = sigmoid(signed sqrt(normed key . normed query / sqrt n)); gated = value * gate_s;
// normed = rmsnorm(gated_s) * nc_s; conv over the last K inputs dilated by dil (state holds the
// (K-1)*dil previous `normed`, oldest first); res += gated + silu(conv).
// grid = hc, block = 1024.
extern "C" __global__ void ple_gate(const float* key, const float* res, const float* nk, const float* nq,
                                    const float* value, const float* nc, float* gated, float* normed, int n,
                                    float eps) {
    int s = blockIdx.x;
    const float* kr = key + s * n;
    const float* qr = res + s * n;
    float kk = 0.f, qq = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        kk += kr[i] * kr[i];
        qq += qr[i] * qr[i];
    }
    kk = block_sum(kk);
    qq = block_sum(qq);
    float ks = rsqrtf(kk / n + eps), qsc = rsqrtf(qq / n + eps);
    float d = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) d += kr[i] * ks * nk[s * n + i] * qr[i] * qsc * nq[s * n + i];
    d = block_sum(d) * rsqrtf((float)n);
    float mag = sqrtf(fmaxf(fabsf(d), 1e-6f));
    float sg = d > 0.f ? 1.f : (d < 0.f ? -1.f : 0.f);
    float g = sigmoidf(sg * mag);
    float vv = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float x = value[i] * g;
        gated[s * n + i] = x;
        vv += x * x;
    }
    vv = block_sum(vv);
    float vs = rsqrtf(vv / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) normed[s * n + i] = gated[s * n + i] * vs * nc[s * n + i];
}

// w is BF16 [ch][K]; state [(K-1)*dil][ch], oldest first.
extern "C" __global__ void ple_conv(float* res, const float* gated, const float* normed, float* state,
                                    const uint16_t* w, int ch, int K, int dil) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    int hist = (K - 1) * dil;
    float s = __uint_as_float(((uint32_t)w[c * K + K - 1]) << 16) * normed[c];
    for (int k = 0; k < K - 1; k++) {
        int back = (K - 1 - k) * dil;  // positions back
        s += __uint_as_float(((uint32_t)w[c * K + k]) << 16) * state[(hist - back) * ch + c];
    }
    for (int i = 0; i < hist - 1; i++) state[i * ch + c] = state[(i + 1) * ch + c];
    state[(hist - 1) * ch + c] = normed[c];
    res[c] += gated[c] + siluf(s);
}

// ---------------------------------------------------------------------------------------------
// Device-side expert cache (with --ram-experts). Every routed expert is either in a VRAM slot or in
// a page-locked host spot; loc[key] (key = il*n_exp + e) is the slot, or -(spot+1). A miss swaps the
// expert with the least recently used slot's: the newcomer comes into the slot, the victim goes to
// the host spot the newcomer left. (Page-locked memory is capped at about half of RAM on Windows,
// too little to give every expert a permanent home, but enough for the ones not in VRAM.) Nothing
// here waits on the CPU.
// state: [0] tick, [1] hits, [2] misses. swap[4j..]: slot ptr (0: nothing to do), host ptr,
// victim bytes, newcomer bytes. ptrs gets gate, up, down pointers per chosen expert.
extern "C" __global__ void expert_lookup(const int* ids, int k, int il, int n_exp, int* loc,
                                         const unsigned long long* slot_ptr, int* slot_key,
                                         unsigned* slot_tick, int n_slots,
                                         const unsigned long long* spot_ptr, const int* eb,
                                         unsigned* state, unsigned long long* swap,
                                         unsigned long long* ptrs, int gate_bytes) {
    __shared__ unsigned bv[32];
    __shared__ int bi[32];
    __shared__ int chosen;
    int t = threadIdx.x, lane = t % WARP, w = t / WARP, nw = (blockDim.x + WARP - 1) / WARP;
    unsigned tick = state[0] + 1;
    // touch the hits first, so a miss never evicts an expert this layer uses
    if (t < k) {
        int L = loc[il * n_exp + ids[t]];
        if (L >= 0) slot_tick[L] = tick;
    }
    __syncthreads();
    for (int j = 0; j < k; j++) {
        int key = il * n_exp + ids[j];
        int L = loc[key];
        if (L >= 0) {
            if (t == 0) {
                swap[4 * j] = 0;
                ptrs[j] = slot_ptr[L];
                state[1]++;
            }
            continue;
        }
        // least recently used slot
        unsigned best = 0xffffffffu;
        int bs = n_slots;
        for (int s = t; s < n_slots; s += blockDim.x) {
            unsigned v = slot_tick[s];
            if (v < best) { best = v; bs = s; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            unsigned ov = __shfl_xor_sync(0xffffffff, best, o);
            int os = __shfl_xor_sync(0xffffffff, bs, o);
            if (ov < best || (ov == best && os < bs)) { best = ov; bs = os; }
        }
        if (lane == 0) { bv[w] = best; bi[w] = bs; }
        __syncthreads();
        if (w == 0) {
            best = lane < nw ? bv[lane] : 0xffffffffu;
            bs = lane < nw ? bi[lane] : n_slots;
            for (int o = 16; o > 0; o >>= 1) {
                unsigned ov = __shfl_xor_sync(0xffffffff, best, o);
                int os = __shfl_xor_sync(0xffffffff, bs, o);
                if (ov < best || (ov == best && os < bs)) { best = ov; bs = os; }
            }
            if (lane == 0) chosen = bs;
        }
        __syncthreads();
        if (t == 0) {
            int s = chosen, h = -L - 1, vkey = slot_key[s];
            swap[4 * j] = slot_ptr[s];
            swap[4 * j + 1] = spot_ptr[h];
            swap[4 * j + 2] = vkey >= 0 ? (unsigned long long)eb[vkey / n_exp] : 0ull;
            swap[4 * j + 3] = (unsigned long long)eb[il];
            if (vkey >= 0) loc[vkey] = -(h + 1);
            loc[key] = s;
            slot_key[s] = key;
            slot_tick[s] = tick;
            ptrs[j] = slot_ptr[s];
            state[2]++;
        }
        __syncthreads();
    }
    __syncthreads();
    if (t < k) {
        unsigned long long p = ptrs[t];
        ptrs[k + t] = p + gate_bytes;
        ptrs[2 * k + t] = p + 2ull * gate_bytes;
    }
    if (t == 0) state[0] = tick;
}

// The swaps expert_lookup decided. Phase 0: victim slot -> tmp[j]; phase 1: newcomer host -> slot;
// phase 2: tmp[j] -> host, the write-back, which runs on a second stream alongside the next layer. grid.y = j. Sizes are multiples of 16.
extern "C" __global__ void expert_swap(const unsigned long long* swap, uint8_t* tmp, long long stride,
                                       int phase) {
    const unsigned long long* sw = swap + 4 * blockIdx.y;
    if (sw[0] == 0) return;
    uint4* slot = (uint4*)sw[0];
    uint4* host = (uint4*)sw[1];
    uint4* tp = (uint4*)(tmp + stride * blockIdx.y);
    long long nv = (long long)sw[2] / 16, nn = (long long)sw[3] / 16;
    long long i0 = blockIdx.x * (long long)blockDim.x + threadIdx.x, step = (long long)gridDim.x * blockDim.x;
    if (phase == 0) {
        // the victim has to be out of the slot before the newcomer goes in
        for (long long i = i0; i < nv; i += step) tp[i] = slot[i];
    } else if (phase == 1) {
        for (long long i = i0; i < nn; i += step) slot[i] = host[i];
    } else {
        for (long long i = i0; i < nv; i += step) host[i] = tp[i];
    }
}
