// Qwen4 kernels: decode (one token at a time) and batched prefill (see the end of the file). Weights stay in their GGUF block formats and are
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
// The same from inside the kernel that makes x, which saves a launch: v = x[i], called by every lane of a
// warp with consecutive i from a multiple of 32. xq null: x is not wanted quantised.
__device__ __forceinline__ void quant_put(int8_t* xq, int n, int i, float v) {
    if (!xq) return;
    float d = warp_max(fabsf(v)) / 127.f;
    xq[i] = (int8_t)(d > 0.f ? __float2int_rn(v / d) : 0);
    if (i % WARP == 0) ((float*)(xq + n))[i / WARP] = d;
}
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

// Up to three matrices with the same x, row type and row length in one launch: small ones overlap
// instead of running one after the other. n1, n2: rows of the second and third (0: none). grid = the sum
// of each one's blocks.
#define GEMV3(NAME, X, DOT)                                                                                      \
    extern "C" __global__ void NAME(int row_bytes, const X* x, int n_in, const uint8_t* W0, float* y0, int n0,   \
                                    const uint8_t* W1, float* y1, int n1, const uint8_t* W2, float* y2,          \
                                    int n2) {                                                                    \
        int rows = blockDim.x / WARP, b = blockIdx.x, n = n0;                                                    \
        const uint8_t* W = W0;                                                                                   \
        float* y = y0;                                                                                           \
        if (b >= (n0 + rows - 1) / rows) {                                                                       \
            b -= (n0 + rows - 1) / rows, W = W1, y = y1, n = n1;                                                 \
            if (b >= (n1 + rows - 1) / rows) b -= (n1 + rows - 1) / rows, W = W2, y = y2, n = n2;                \
        }                                                                                                        \
        int r = b * rows + threadIdx.x / WARP, lane = threadIdx.x % WARP;                                        \
        if (r >= n) return;                                                                                      \
        float v = DOT(W + (size_t)r * row_bytes, x, n_in, lane);                                                 \
        if (lane == 0) y[r] = v;                                                                                 \
    }
GEMV3(gemv3_f32, float, row_dot<0>)
GEMV3(gemv3_bf16, float, row_dot<1>)
GEMV3(gemv3_q8_0_dp4a, int8_t, row_dot_q8_dp4a)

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
    if (!W) {
        // an expert the CPU computes (--cpu-experts): no contribution here
        if (lane == 0) y[(size_t)e * n_out + r] = 0.f;
        return;
    }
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

// RMSNorm of each of `groups` rows of n, times w (n*groups, or n if w_stride is 0). grid = (groups,
// tokens): row blockIdx.x of token blockIdx.y; the weight row is blockIdx.x's.
extern "C" __global__ void rms_norm_rows(const float* x, const float* w, int w_stride, float* y, int n, float eps,
                                         int8_t* xq) {
    size_t row = (size_t)blockIdx.y * gridDim.x + blockIdx.x;
    const float* xr = x + row * n;
    float* yr = y + row * n;
    const float* wr = w ? w + (size_t)blockIdx.x * w_stride : nullptr;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss);
    float s = rsqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = xr[i] * s * (wr ? wr[i] : 1.f);
        yr[i] = v;
        quant_put(xq, n * gridDim.x, (int)row * n + i, v);
    }
}

// hyper-connection: lo_inject[n_lo + n_inj] -> lo = silu(v/hc), inject = v/hc
// grid.y = token, rows of n_lo + n_inj
extern "C" __global__ void hc_lo(float* v, int n_lo, int n_inj, int hc, int8_t* xq) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    v += (size_t)blockIdx.y * (n_lo + n_inj);
    if (i < n_lo) {
        float lo = siluf(v[i] / hc);
        v[i] = lo;
        quant_put(xq, n_lo, i, lo);
    }
    else if (i < n_lo + n_inj) v[i] = v[i] / hc;
}

// mixed[d] = mean_s xn[s][d] * sigmoid(gate[s][d])
extern "C" __global__ void hc_pre(const float* xn, const float* gate, float* mixed, int n, int hc,
                                  int8_t* xq) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n) return;
    size_t tb = blockIdx.y;  // token
    xn += tb * hc * n;
    gate += tb * hc * n;
    mixed += tb * n;
    float s = 0.f;
    for (int k = 0; k < hc; k++) s += xn[k * n + d] * sigmoidf(gate[k * n + d]);
    mixed[d] = s / hc;
    quant_put(xq, n, d, s / hc);
}

// res[s][d] += out[d] * 2*sigmoid(inject[s]); grid.y = token, inject rows istride apart
extern "C" __global__ void hc_post(float* res, const float* out, const float* inject, int n, int hc, int istride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    size_t tb = blockIdx.y;
    res += tb * hc * n;
    out += tb * n;
    inject += tb * istride;
    int s = i / n, d = i % n;
    res[i] += out[d] * 2.f * sigmoidf(inject[s]);
}

// res[s][:] = emb for every stream
extern "C" __global__ void hc_init(float* res, const float* emb, int n, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    res += (size_t)blockIdx.y * hc * n;
    emb += (size_t)blockIdx.y * n;
    if (i < n * hc) res[i] = emb[i % n];
}

extern "C" __global__ void add_scaled(float* y, const float* x, const float* scale_ptr, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i] * (scale_ptr ? *scale_ptr : 1.f);
}

// h[i] = silu(g[i]) * u[i]
extern "C" __global__ void swiglu(const float* g, const float* u, float* h, int n, int8_t* xq) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = siluf(g[i]) * u[i];
    h[i] = v;
    quant_put(xq, n, i, v);
}

// ---------------------------------------------------------------------------------------------
// MoE routing: softmax over n_exp logits, top-k, renormalised. One block of n_exp threads per token.
// Writes ids (int) and weights (float). Also the shared-expert gate: sigmoid(shg).
extern "C" __global__ void moe_route(const float* logits, int n_exp, int k, int* ids, float* wts, const float* shg,
                                     float* shg_out) {
    logits += (size_t)blockIdx.x * n_exp;
    ids += blockIdx.x * k;
    wts += blockIdx.x * k;
    if (shg) {
        shg += blockIdx.x;
        shg_out += blockIdx.x;
    }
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
// grid.y = token
extern "C" __global__ void moe_combine(const float* y, const float* w, int k, const float* sh, const float* shw,
                                       float* out, int n) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n) return;
    size_t tb = blockIdx.y;
    y += tb * k * n;
    w += tb * k;
    out += tb * n;
    if (sh) {
        sh += tb * n;
        shw += tb;
    }
    float s = 0.f;
    for (int e = 0; e < k; e++)
        if (w[e] != 0.f) s += w[e] * y[e * n + d];  // 0: not computed here (draft_resolve)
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

// l2-normalise each of `heads` rows of ds: x / sqrt(sum x^2 + eps). grid = (heads, tokens), block = ds;
// tokens are `stride` floats apart.
extern "C" __global__ void l2_norm_rows(float* x, int ds, int stride, float eps) {
    float* r = x + (size_t)blockIdx.y * stride + (size_t)blockIdx.x * ds;
    float v = threadIdx.x < ds ? r[threadIdx.x] : 0.f;
    float ss = block_sum(v * v);
    if (threadIdx.x < ds) r[threadIdx.x] = v * rsqrtf(ss + eps);
}

// One value head per block, ds threads; thread j owns column j of the state S[i][j].
// y holds q | k | v (after conv); ba holds beta | alpha logits; out[h][ds] the attention output,
// then gated RMSNorm with z and norm weight.
extern "C" __global__ void gdn_step(const float* y, const float* ba, const float* dt, const float* a, float* S,
                                    const float* z, const float* norm_w, float* out, int ds, int nk, int nv,
                                    float eps, int8_t* xq) {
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
    r *= sigmoidf(z[h * ds + j]);
    out[h * ds + j] = r;
    quant_put(xq, ds * nv, h * ds + j, r);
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
// k [nkv][hd], v [nkv][hd] -> normed + roped k, both stored at cache slot pos_p[token] (f16)
// KV cache rows of hd values. kvt 0: f16. 8: int8 values then one f16 scale per 32. 4: 4-bit values
// (two per byte, offset 8) then one f16 scale per 32.
__device__ __forceinline__ size_t kv_row(int kvt, int hd) {
    return kvt == 0 ? 2 * hd : (kvt == 8 ? hd : hd / 2) + hd / 16;
}
__device__ __forceinline__ float kv_get(const uint8_t* r, int kvt, int hd, int i) {
    if (kvt == 0) return __half2float(((const __half*)r)[i]);
    float d = __half2float(((const __half*)(r + (kvt == 8 ? hd : hd / 2)))[i / 32]);
    if (kvt == 8) return d * (float)((const int8_t*)r)[i];
    int b = r[i / 2];
    return d * (float)(((i & 1) ? b >> 4 : b & 15) - 8);
}
// Value i of a row, x, from thread i of a block whose warps each hold one aligned block of 32.
__device__ __forceinline__ void kv_put(uint8_t* r, int kvt, int hd, int i, float x) {
    if (kvt == 0) {
        ((__half*)r)[i] = __float2half(x);
        return;
    }
    float amax = warp_max(fabsf(x));
    __half dh = __float2half(amax / (kvt == 8 ? 127.f : 7.f));
    float d = __half2float(dh);
    if (i % 32 == 0) ((__half*)(r + (kvt == 8 ? hd : hd / 2)))[i / 32] = dh;
    if (kvt == 8) {
        ((int8_t*)r)[i] = (int8_t)(d > 0.f ? __float2int_rn(x / d) : 0);
    } else {
        int q = d > 0.f ? min(15, max(0, __float2int_rn(x / d) + 8)) : 8;
        int q1 = __shfl_down_sync(0xffffffff, q, 1);
        if ((i & 1) == 0) r[i / 2] = (uint8_t)(q | (q1 << 4));
    }
}

// grid = (nh + nkv, tokens), block = hd
extern "C" __global__ void attn_prep(const float* qf, const float* k, const float* v, const float* qn, const float* kn,
                                     float* q, float* gate, uint8_t* kc, uint8_t* vc, int kvt, int nh, int nkv,
                                     int hd, int n_rot, const int* pos_p, float base, float eps) {
    __shared__ float buf[512];
    size_t tb = blockIdx.y;
    int pos = pos_p[tb];
    qf += tb * nh * 2 * hd;
    k += tb * nkv * hd;
    v += tb * nkv * hd;
    q += tb * nh * hd;
    gate += tb * nh * hd;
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
        size_t rb = kv_row(kvt, hd), row = (size_t)pos * nkv + g;
        kv_put(kc + row * rb, kvt, hd, t, buf[t]);
        kv_put(vc + row * rb, kvt, hd, t, v[g * hd + t]);
    }
}

// ---------------------------------------------------------------------------------------------
// QSA indexer (pos read from pos_p[token], grid = tokens). k_raw[idim] is stored at raw[pos]; when pos
// completes a block of kp, that block's pooled key (mean, normed, roped to the block's first position)
// goes to pooled[b]. q [nih][idim] is normed and roped in place. block = idim.
// phase 0 does everything (one token); with a batch, phase 1 stores the keys and the queries and phase 2,
// once every key is stored, pools.
// Split decode attention: block (h, s) takes split s of the cells, an equal share of the current count,
// and writes its running max, sum and unnormalised output to part[(h * S + s) * (hd + 2)]; attn_combine
// then merges the splits. The cells are every one up to the position, or with QSA (kp > 0) once more
// than n_top blocks of kp are visible, the n_top blocks qsa_select picked (sel, ascending) then the
// incomplete last block. All of it is read on the device, so the launch fits a captured graph.
// hd threads.
extern "C" __global__ void attn_split(const float* q, const uint8_t* kc, const uint8_t* vc, int kvt, const int* sel,
                                      int n_top, int kp, const int* pos_p, float* scratch, int n_max, float* part,
                                      int nh, int nkv, int hd) {
    extern __shared__ float qs[];
    int pos = *pos_p, nv = kp ? (pos + 1) / kp : 0;
    bool qsa = kp && nv > n_top;
    int nsel = qsa ? n_top * kp : 0;
    int n_cells = qsa ? nsel + (pos + 1 - nv * kp) : pos + 1;
#define CELL(c) (qsa ? ((c) < nsel ? sel[(c) / kp] * kp + (c) % kp : nv * kp + (c) - nsel) : (c))
    int h = blockIdx.x, s = blockIdx.y, S = gridDim.y, t = threadIdx.x;
    int per = (n_cells + S - 1) / S, c0 = s * per, c1 = min(n_cells, c0 + per);
    int g = h / (nh / nkv);
    qs[t] = q[h * hd + t];
    __syncthreads();
    float* sc = scratch + (size_t)h * n_max;
    float scale = rsqrtf((float)hd);
    int warp = t / WARP, lane = t % WARP, nw = blockDim.x / WARP;
    float mx = NEG_INF;
    for (int c = c0 + warp; c < c1; c += nw) {
        int cell = CELL(c);
        const uint8_t* kr = kc + ((size_t)cell * nkv + g) * kv_row(kvt, hd);
        float v = 0.f;
        for (int i = lane; i < hd; i += WARP) v += qs[i] * kv_get(kr, kvt, hd, i);
        v = warp_sum(v) * scale;
        if (lane == 0) sc[c] = v;
        mx = fmaxf(mx, v);
    }
    mx = block_max(mx);
    float* pr = part + ((size_t)h * S + s) * (hd + 2);
    if (c0 >= c1) {
        pr[t] = 0.f;
        if (t == 0) {
            pr[hd] = NEG_INF;
            pr[hd + 1] = 0.f;
        }
        return;
    }
    __syncthreads();
    float sum = 0.f;
    for (int c = c0 + t; c < c1; c += blockDim.x) {
        float e = __expf(sc[c] - mx);
        sc[c] = e;
        sum += e;
    }
    sum = block_sum(sum);
    __syncthreads();
    float o = 0.f;
    for (int c = c0; c < c1; c++) {
        int cell = CELL(c);
        o += sc[c] * kv_get(vc + ((size_t)cell * nkv + g) * kv_row(kvt, hd), kvt, hd, t);
    }
    pr[t] = o;
    if (t == 0) {
        pr[hd] = mx;
        pr[hd + 1] = sum;
    }
#undef CELL
}

// Merge the S splits of attn_split per head, then the output gate. grid = nh, hd threads.
extern "C" __global__ void attn_combine(const float* part, int S, const float* gate, float* out, int hd,
                                       int8_t* xq) {
    int h = blockIdx.x, t = threadIdx.x;
    const float* pr = part + (size_t)h * S * (hd + 2);
    float M = NEG_INF;
    for (int s = 0; s < S; s++) M = fmaxf(M, pr[s * (hd + 2) + hd]);
    float L = 0.f, o = 0.f;
    for (int s = 0; s < S; s++) {
        const float* p = pr + s * (hd + 2);
        float w = p[hd + 1] > 0.f ? __expf(p[hd] - M) : 0.f;
        L += w * p[hd + 1];
        o += w * p[t];
    }
    float v = o / L * sigmoidf(gate[h * hd + t]);
    out[h * hd + t] = v;
    quant_put(xq, gridDim.x * hd, h * hd + t, v);
}

extern "C" __global__ void qsa_prep(const float* k_raw, float* raw, float* pooled, const float* kn, float* q,
                                    const float* qn, int nih, int idim, int kp, const int* pos_p, int n_rot,
                                    float base, float eps, int phase, int ring) {
    // raw keys are kept in a ring of `ring` positions: only the block being completed reads them
    __shared__ float buf[256];
    size_t tb = blockIdx.x;
    int pos = pos_p[tb];
    k_raw += tb * idim;
    q += tb * nih * idim;
    int t = threadIdx.x;
    if (phase != 2) raw[(size_t)(pos % ring) * idim + t] = k_raw[t];
    for (int h = 0; h < nih && phase != 2; h++) {
        float x = q[h * idim + t];
        float ss = block_sum(x * x);
        buf[t] = x * rsqrtf(ss / idim + eps) * qn[t];
        __syncthreads();
        rope_head(buf, n_rot, pos, base);
        __syncthreads();
        q[h * idim + t] = buf[t];
        __syncthreads();
    }
    if ((pos + 1) % kp == 0 && phase != 1) {
        int b = pos / kp;
        __threadfence_block();
        float m = 0.f;
        for (int i = 0; i < kp; i++) m += (i == kp - 1 && phase == 0 ? k_raw[t] : raw[(size_t)((b * kp + i) % ring) * idim + t]);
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
// grid = (hc, tokens), block = 1024.
extern "C" __global__ void ple_gate(const float* key, const float* res, const float* nk, const float* nq,
                                    const float* value, const float* nc, float* gated, float* normed, int n,
                                    float eps) {
    int s = blockIdx.x;
    size_t tb = blockIdx.y, hcn = (size_t)gridDim.x * n;
    key += tb * hcn;
    res += tb * hcn;
    value += tb * n;
    gated += tb * hcn;
    normed += tb * hcn;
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
// Layers whose experts differ in size are in different classes (lcls[il]); each class has its own
// slots (slot_cls) and spots, sized for it, and a miss only evicts a slot of its own class, so the
// victim always fits the spot the newcomer left.
// state: [0] tick, [1] hits, [2] misses, [3 + c] depth of class c's stack of free spots
// (free_spots[c * cap ..]). swap[4j..]: slot ptr (0: nothing to do), host ptr, victim bytes,
// newcomer bytes. ptrs gets gate, up, down pointers per chosen expert.
extern "C" __global__ void expert_lookup(const int* ids, int k, int il, int n_exp, int* loc,
                                         const unsigned long long* slot_ptr, int* slot_key,
                                         unsigned* slot_tick, int n_slots,
                                         const unsigned long long* spot_ptr, const int* eb,
                                         unsigned* state, unsigned long long* swap,
                                         unsigned long long* ptrs, int gate_bytes, int* free_spots,
                                         const int* slot_cls, const int* lcls, int cap) {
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
        // least recently used slot of the layer's class
        int cl = lcls[il];
        unsigned best = 0xffffffffu;
        int bs = n_slots;
        for (int s = t; s < n_slots; s += blockDim.x) {
            unsigned v = slot_tick[s];
            if (slot_cls[s] == cl && v < best) { best = v; bs = s; }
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
            else free_spots[cl * cap + state[3 + cl]++] = h;  // an empty slot: the newcomer's spot is free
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

// ---------------------------------------------------------------------------------------------
// Missed experts on the CPU (--cpu-experts). Per layer a job in page-locked host memory the GPU can
// address (CpuJob below, `job` points at this layer's): the GPU posts the missed experts (their host
// spots and routing weights) and the layer's input, the CPU computes their weighted sum into y and
// sets done. Meanwhile the GPU runs the experts it holds; `cpu_job_wait` then waits for done and
// brings y over (adding the time it waited, in ns, to *waited). The cache does not change during a
// token, except for the background moves below, which take effect at its end.
// seq = (token counter << 8) | (il + 1); state[tok_at] is the token counter.
struct CpuJob {
    unsigned seq;
    unsigned n;
    int spot[8];
    float w[8];
    unsigned done;
    unsigned pad[13];
    // then x[n_embd], y[n_embd]
};
#define JOB_X(j) ((float*)((char*)(j) + 128))
// one use of an expert, in `heat`
#define HEAT_ONE 65536u

extern "C" __global__ void tok_inc(unsigned* state, int tok_at) { state[tok_at]++; }

extern "C" __global__ void expert_lookup_cpu(const int* ids, const float* wts, const float* x, int n_embd, int k,
                                             int il, int n_exp, const int* loc, const unsigned long long* slot_ptr,
                                             unsigned* slot_tick, unsigned* state, unsigned long long* ptrs,
                                             int gate_bytes, CpuJob* job, int tok_at, unsigned* heat) {
    int t = threadIdx.x;
    unsigned tick = state[0] + 1;
    if (t < k) {
        int key = il * n_exp + ids[t], L = loc[key];
        unsigned long long p = L >= 0 ? slot_ptr[L] : 0ull;
        if (L >= 0) slot_tick[L] = tick;
        heat[key] += HEAT_ONE;
        ptrs[t] = p;
        ptrs[k + t] = p ? p + gate_bytes : 0ull;
        ptrs[2 * k + t] = p ? p + 2ull * gate_bytes : 0ull;
    }
    for (int i = t; i < n_embd; i += blockDim.x) ((volatile float*)JOB_X(job))[i] = x[i];
    __threadfence_system();
    __syncthreads();
    if (t == 0) {
        volatile CpuJob* vj = (volatile CpuJob*)job;
        int nm = 0;
        for (int j = 0; j < k; j++) {
            int L = loc[il * n_exp + ids[j]];
            if (L >= 0) continue;
            vj->spot[nm] = -L - 1;
            vj->w[nm] = wts[j];
            nm++;
        }
        state[0] = tick;
        state[1] += k - nm;
        state[2] += nm;
        vj->n = nm;
        __threadfence_system();
        vj->seq = (state[tok_at] << 8) | (unsigned)(il + 1);
        __threadfence_system();
    }
}

// Background moves (--cpu-experts): between tokens up to m of the most used experts in host spots are
// paired with the least used ones in VRAM, and the copy engines bring the first in and the second out
// while the next token runs on the cache as it is. `heat` holds each expert's uses, fading by 1/2^shift a
// plan. expert_plan picks the pairs and hands them to the host (`mail`, page-locked), which starts the
// copies: the newcomer from its host spot to tmp, its victim from its slot to a spare spot; both are only
// read by the token. Once they are done expert_commit switches the tables over and expert_arrive copies
// tmp to the slot.
// plan: {slot or -1, newcomer's key, newcomer's spot, spare spot, victim's key or -1} per move.
#define PLAN 5

__device__ void block_best(unsigned& v, int& i, bool want_max, unsigned* sv, int* si, int nw) {
    int lane = threadIdx.x % WARP, w = threadIdx.x / WARP;
    for (int o = 16; o > 0; o >>= 1) {
        unsigned ov = __shfl_xor_sync(0xffffffff, v, o);
        int oi = __shfl_xor_sync(0xffffffff, i, o);
        bool better = want_max ? (ov > v || (ov == v && oi < i)) : (ov < v || (ov == v && oi < i));
        if (better) { v = ov; i = oi; }
    }
    if (lane == 0) { sv[w] = v; si[w] = i; }
    __syncthreads();
    if (w == 0) {
        v = lane < nw ? sv[lane] : (want_max ? 0u : 0xffffffffu);
        i = lane < nw ? si[lane] : 0x7fffffff;
        for (int o = 16; o > 0; o >>= 1) {
            unsigned ov = __shfl_xor_sync(0xffffffff, v, o);
            int oi = __shfl_xor_sync(0xffffffff, i, o);
            bool better = want_max ? (ov > v || (ov == v && oi < i)) : (ov < v || (ov == v && oi < i));
            if (better) { v = ov; i = oi; }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) { sv[0] = v; si[0] = i; }
    __syncthreads();
    v = sv[0];
    i = si[0];
    __syncthreads();
}

extern "C" __global__ void expert_plan(unsigned* heat, const int* loc, const int* slot_key,
                                       const int* slot_cls, int n_slots, const int* lcls, int n_exp,
                                       int n_keys, unsigned* state, int* free_spots, int cap, int* plan, int m,
                                       unsigned margin, int shift, int* mail, int seq) {
    __shared__ unsigned sv[32];
    __shared__ int si[32];
    int t = threadIdx.x, nw = (blockDim.x + WARP - 1) / WARP;
    if (t < m) plan[PLAN * t] = -1;
    for (int key = t; key < n_keys; key += blockDim.x) heat[key] -= heat[key] >> shift;
    __syncthreads();
    int a = 0;
    unsigned closed = 0;  // classes with nothing (more) worth moving
    while (a < m) {
        unsigned hn = 0;
        int kn = 0x7fffffff;
        for (int key = t; key < n_keys; key += blockDim.x) {
            if (loc[key] >= 0 || heat[key] <= hn || (closed >> lcls[key / n_exp]) & 1) continue;
            bool taken = false;
            for (int b = 0; b < a; b++) taken |= plan[PLAN * b + 1] == key;
            if (!taken) { hn = heat[key]; kn = key; }
        }
        block_best(hn, kn, true, sv, si, nw);
        if (kn >= n_keys || hn <= margin) break;
        int cl = lcls[kn / n_exp];
        unsigned hv = 0xffffffffu;
        int s = 0x7fffffff;
        for (int j = t; j < n_slots; j += blockDim.x) {
            if (slot_cls[j] != cl) continue;
            unsigned v = slot_key[j] >= 0 ? heat[slot_key[j]] : 0u;
            if (v >= hv) continue;
            bool taken = false;
            for (int b = 0; b < a; b++) taken |= plan[PLAN * b] == j;
            if (!taken) { hv = v; s = j; }
        }
        block_best(hv, s, false, sv, si, nw);
        bool no = s >= n_slots || hn <= margin + hv || state[3 + cl] == 0;
        __syncthreads();
        if (no) {
            closed |= 1u << cl;
            continue;
        }
        if (t == 0) {
            int* p = plan + PLAN * a;
            p[0] = s;
            p[1] = kn;
            p[2] = -loc[kn] - 1;
            p[3] = free_spots[cl * cap + --state[3 + cl]];
            p[4] = slot_key[s];
        }
        a++;
        __syncthreads();
    }
    if (t == 0) {
        volatile int* v = mail;
        for (int i = 0; i < PLAN * m; i++) v[1 + i] = plan[i];
        __threadfence_system();
        v[0] = seq;
        __threadfence_system();
    }
}

// One thread.
extern "C" __global__ void expert_commit(const int* plan, int m, int* loc, int* slot_key, unsigned* slot_tick,
                                         const int* lcls, int n_exp, unsigned* state, int* free_spots, int cap,
                                         int moved_at) {
    for (int a = 0; a < m && plan[PLAN * a] >= 0; a++) {
        int s = plan[PLAN * a], kn = plan[PLAN * a + 1], cl = lcls[kn / n_exp], vkey = slot_key[s];
        int* fr = free_spots + cl * cap;
        if (vkey >= 0) loc[vkey] = -(plan[PLAN * a + 3] + 1);
        else fr[state[3 + cl]++] = plan[PLAN * a + 3];
        fr[state[3 + cl]++] = plan[PLAN * a + 2];
        loc[kn] = s;
        slot_key[s] = kn;
        slot_tick[s] = state[0];
        state[moved_at]++;
    }
}

// grid = (any, m)
extern "C" __global__ void expert_arrive(const int* plan, const unsigned long long* slot_ptr, const int* eb, int n_exp,
                                         const uint8_t* tmp, long long stride) {
    const int* p = plan + PLAN * blockIdx.y;
    if (p[0] < 0) return;
    long long n = eb[p[1] / n_exp] / 16, step = (long long)gridDim.x * blockDim.x;
    uint4* to = (uint4*)slot_ptr[p[0]];
    const uint4* from = (const uint4*)(tmp + stride * blockIdx.y);
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += step) to[i] = from[i];
}

// A prefill chunk's uses of one layer's experts (off: moe_group's offsets), as if its tokens had been
// decoded one by one: what was there fades to `keep`, each use counts `gain` on average.
extern "C" __global__ void heat_prefill(unsigned* heat, const int* off, int n_exp, float keep, float gain) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n_exp) heat[e] = (unsigned)(heat[e] * keep + (off[e + 1] - off[e]) * gain * (float)HEAT_ONE);
}

// Wait for the CPU's part of layer il (if it had any) and add it to out; after about a second without an
// answer, give up, flag *err and add nothing, so the GPU can never hang on it.
extern "C" __global__ void cpu_job_wait(const CpuJob* job, const unsigned* state, int tok_at, int il, float* out,
                                        int n_embd, unsigned* err, unsigned long long* waited) {
    __shared__ int ok;
    unsigned seq = (state[tok_at] << 8) | (unsigned)(il + 1);
    volatile const CpuJob* vj = (volatile const CpuJob*)job;
    if (threadIdx.x == 0) {
        ok = 1;
        if (vj->n > 0) {
            long long t0 = clock64();
            unsigned long long n0, n1;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(n0));
            while (vj->done != seq) {
                if (clock64() - t0 > 2000000000ll) {
                    ok = 0;
                    *err = seq;
                    break;
                }
                __nanosleep(200);
            }
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(n1));
            *waited += n1 - n0;
        } else {
            ok = 2;
        }
        __threadfence_system();
    }
    __syncthreads();
    if (ok != 1) return;
    const volatile float* jy = (const volatile float*)((const char*)job + 128) + n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) out[i] += jy[i];
}

// Empty slots j0 .. j0 + n: each expert in one gets a free spot (plan[2j] = spot, plan[2j+1] = key, or -1;
// j counted from j0), and the slot is emptied (and oldest, so decode fills it first afterwards). Used before
// a long prefill borrows the arena (the first n_arena slots), and to retire slots lent from the KV cache
// (retire: the slot also leaves its class, so expert_lookup never picks it). One thread.
extern "C" __global__ void arena_plan(int j0, int n, int* slot_key, unsigned* slot_tick, int* loc, int* free_spots,
                                      unsigned* state, int* plan, const int* lcls, int n_exp, int cap,
                                      int* slot_cls, int retire) {
    for (int j = 0; j < n; j++) {
        int s = j0 + j, key = slot_key[s];
        plan[2 * j] = -1;
        if (retire) slot_cls[s] = -1;
        if (key < 0) continue;
        int cl = lcls[key / n_exp];
        int h = free_spots[cl * cap + --state[3 + cl]];
        plan[2 * j] = h;
        plan[2 * j + 1] = key;
        loc[key] = -(h + 1);
        slot_key[s] = -1;
        slot_tick[s] = 0;
    }
}

// The copies arena_plan decided: slot j0 + j -> its spot. grid.y = j.
extern "C" __global__ void arena_evict(const int* plan, const unsigned long long* slot_ptr,
                                       const unsigned long long* spot_ptr, const int* eb, int n_exp, int j0) {
    int j = blockIdx.y, h = plan[2 * j];
    if (h < 0) return;
    const uint4* src = (const uint4*)slot_ptr[j0 + j];
    uint4* dst = (uint4*)spot_ptr[h];
    long long n = eb[plan[2 * j + 1] / n_exp] / 16;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        dst[i] = src[i];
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

// =============================================================================================
// Batched prefill. A chunk of T prompt tokens goes through each layer together, so each weight is
// read once per chunk rather than once per token.

// Rows of x quantised for the dp4a products: row t of xq (qs bytes apart) holds n int8 then n/32
// float scales. grid = (n/32/8, T), one warp per 32 values.
extern "C" __global__ void quant_rows_q8(const float* x, int xs, int8_t* xq, int qs, int n) {
    int b = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP, lane = threadIdx.x % WARP;
    if (b >= n / 32) return;
    const float* xr = x + (size_t)blockIdx.y * xs;
    int8_t* q = xq + (size_t)blockIdx.y * qs;
    float v = xr[b * 32 + lane];
    float amax = warp_max(fabsf(v));
    float d = amax / 127.f;
    q[b * 32 + lane] = (int8_t)(d > 0.f ? __float2int_rn(v / d) : 0);
    if (lane == 0) ((float*)(q + n))[b] = d;
}

__device__ __forceinline__ int pack4(int a, int b, int c, int d) {
    return (a & 0xff) | ((b & 0xff) << 8) | ((c & 0xff) << 16) | ((unsigned)(d & 0xff) << 24);
}
__device__ __forceinline__ int iq4_lo4(uint32_t w) {
    return pack4(iq4nl(w & 15), iq4nl((w >> 8) & 15), iq4nl((w >> 16) & 15), iq4nl((w >> 24) & 15));
}
__device__ __forceinline__ int iq4_hi4(uint32_t w) {
    return pack4(iq4nl((w >> 4) & 15), iq4nl((w >> 12) & 15), iq4nl((w >> 20) & 15), iq4nl((w >> 28) & 15));
}

// One weight row against C quantised x rows: the lane layout of row_dot, with the weights turned into
// int8 once and dp4a'd against every row. xr[c] are the x rows (int8 then scales).
template <int FMT, int C>
__device__ __forceinline__ void row_dot_rows(const uint8_t* row, const int8_t* const* xr, int n, int lane, float* a) {
#pragma unroll
    for (int c = 0; c < C; c++) a[c] = 0.f;
    if (FMT == 8) {
        int part = lane % 4;
        for (int b = lane / 4; b < n / 32; b += 8) {
            const uint8_t* blk = row + b * 34;
            float d = h2f(blk);
            const uint16_t* q2 = (const uint16_t*)(blk + 2 + 8 * part);
            int w0 = (int)(q2[0] | ((uint32_t)q2[1] << 16)), w1 = (int)(q2[2] | ((uint32_t)q2[3] << 16));
#pragma unroll
            for (int c = 0; c < C; c++) {
                int2 xv = *(const int2*)(xr[c] + b * 32 + 8 * part);
                float dx = ((const float*)(xr[c] + n))[b];
                a[c] += d * dx * (float)__dp4a(w0, xv.x, __dp4a(w1, xv.y, 0));
            }
        }
    } else if (FMT == 23) {
        int u = lane % 16, j = u / 2, h = u % 2;
        for (int ib = lane / 16; ib < n / 256; ib += 2) {
            const uint8_t* blk = row + ib * 136;
            float d = h2f(blk);
            uint16_t sh = blk[2] | (blk[3] << 8);
            int ls = ((blk[4 + j / 2] >> (4 * (j % 2))) & 0xF) | (((sh >> (2 * j)) & 3) << 4);
            uint2 q = *(const uint2*)(blk + 8 + 16 * j + 8 * h);
            int lo0 = iq4_lo4(q.x), lo1 = iq4_lo4(q.y), hi0 = iq4_hi4(q.x), hi1 = iq4_hi4(q.y);
            float f = d * (ls - 32);
            int xo = ib * 256 + 32 * j + 8 * h, g = ib * 8 + j;
#pragma unroll
            for (int c = 0; c < C; c++) {
                int2 xv = *(const int2*)(xr[c] + xo), xw = *(const int2*)(xr[c] + xo + 16);
                int s = __dp4a(lo0, xv.x, __dp4a(lo1, xv.y, __dp4a(hi0, xw.x, __dp4a(hi1, xw.y, 0))));
                a[c] += f * ((const float*)(xr[c] + n))[g] * (float)s;
            }
        }
    } else if (FMT == 12 || FMT == 13) {
        const int bs = FMT == 12 ? 144 : 176;
        int u = lane % 16, p = u / 4, c4 = u % 4;
        for (int ib = lane / 16; ib < n / 256; ib += 2) {
            const uint8_t* blk = row + ib * bs;
            float d = h2f(blk), dmin = h2f(blk + 2);
            int s0, m0, s1, m1;
            k_scale_min(blk + 4, 2 * p, s0, m0);
            k_scale_min(blk + 4, 2 * p + 1, s1, m1);
            uint2 q = *(const uint2*)(blk + (FMT == 12 ? 16 : 48) + 32 * p + 8 * c4);
            int lo0 = q.x & 0x0F0F0F0F, lo1 = q.y & 0x0F0F0F0F;
            int hi0 = (q.x >> 4) & 0x0F0F0F0F, hi1 = (q.y >> 4) & 0x0F0F0F0F;
            if (FMT == 13) {
                uint2 qh = *(const uint2*)(blk + 16 + 8 * c4);
                lo0 |= ((qh.x >> (2 * p)) & 0x01010101) << 4;
                lo1 |= ((qh.y >> (2 * p)) & 0x01010101) << 4;
                hi0 |= ((qh.x >> (2 * p + 1)) & 0x01010101) << 4;
                hi1 |= ((qh.y >> (2 * p + 1)) & 0x01010101) << 4;
            }
            float A0 = d * s0, B0 = dmin * m0, A1 = d * s1, B1 = dmin * m1;
            int xo = ib * 256 + 64 * p + 8 * c4, g = ib * 8 + 2 * p;
#pragma unroll
            for (int c = 0; c < C; c++) {
                int2 x0 = *(const int2*)(xr[c] + xo), x1 = *(const int2*)(xr[c] + xo + 32);
                const float* dx = (const float*)(xr[c] + n);
                int sq0 = __dp4a(lo0, x0.x, __dp4a(lo1, x0.y, 0));
                int sx0 = __dp4a(0x01010101, x0.x, __dp4a(0x01010101, x0.y, 0));
                int sq1 = __dp4a(hi0, x1.x, __dp4a(hi1, x1.y, 0));
                int sx1 = __dp4a(0x01010101, x1.x, __dp4a(0x01010101, x1.y, 0));
                a[c] += dx[g] * (A0 * sq0 - B0 * sx0) + dx[g + 1] * (A1 * sq1 - B1 * sx1);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < C; c++) a[c] = warp_sum(a[c]);
}

#define MM_C 8

// y[yrow][r] (=, or += with acc) = W[r] . x[xrow] for tokens i in [t0, t1): xrow = xi ? xi[i]/xdiv : i,
// yrow = yi ? yi[i] : i. One warp per weight row, 8 rows per block.
template <int FMT>
__device__ void mm_body(const uint8_t* W, int rb, const int8_t* xq, int qs, const int* xi, int xdiv, int t0, int t1,
                        float* y, int ys, const int* yi, int n_in, int n_out, int acc) {
    int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    int r = blockIdx.x * (blockDim.x / WARP) + warp;
    if (r >= n_out) return;
    const uint8_t* row = W + (size_t)r * rb;
    for (int c0 = t0; c0 < t1; c0 += MM_C) {
        int nc = min(MM_C, t1 - c0);
        const int8_t* xr[MM_C];
#pragma unroll
        for (int c = 0; c < MM_C; c++) {
            int i = c0 + (c < nc ? c : 0);
            xr[c] = xq + (size_t)(xi ? xi[i] / xdiv : i) * qs;
        }
        float a[MM_C];
        row_dot_rows<FMT, MM_C>(row, xr, n_in, lane, a);
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < MM_C; c++) {
                if (c < nc) {
                    int i = c0 + c;
                    float* p = y + (size_t)(yi ? yi[i] : i) * ys + r;
                    *p = acc ? *p + a[c] : a[c];
                }
            }
        }
    }
}

// Dense: grid = (n_out/8, T/tpb), each block takes tpb tokens.
#define MM(NAME, FMT)                                                                                             \
    extern "C" __global__ void NAME(const uint8_t* W, int rb, const int8_t* xq, int qs, float* y, int ys,        \
                                    int n_in, int n_out, int T, int tpb, int acc) {                               \
        int t0 = blockIdx.y * tpb;                                                                                \
        mm_body<FMT>(W, rb, xq, qs, nullptr, 1, t0, min(T, t0 + tpb), y, ys, nullptr, n_in, n_out, acc);          \
    }
MM(mm_q8_0, 8)
MM(mm_q4_k, 12)
MM(mm_q5_k, 13)
MM(mm_iq4_xs, 23)

// Q8_0 on the tensor cores (sm_75 mma m8n8k16, int8). A block takes 64 weight rows x 64 tokens with 4
// warps, each warp 32 x 32; K goes 128 at a time through shared memory. Inside a 32-value Q8_0 block a
// lane takes 8 consecutive bytes for both operands (the k order inside an mma does not matter as long
// as A and B agree), so every fragment is one 64-bit shared load. The int32 sums of a block are scaled
// by d_w * d_x into float accumulators. grid = (n_out/64, T/64); n_in % 128 == 0.
#define MQ_M 64
#define MQ_N 64
#define MQ_K 128
__device__ __forceinline__ void mma_s8(int* c, int a, int b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a), "r"(b));
}
template <int M, int N>
__device__ __forceinline__ void mmq_q8_body(const uint8_t* W, int rb, const int8_t* xq, int qs, float* y, int ys,
                                            int n_in, int n_out, int T, int acc) {
    __shared__ __align__(16) int8_t sw[M * MQ_K];
    __shared__ __align__(16) int8_t sx[N * MQ_K];
    __shared__ float dw[M * (MQ_K / 32)], dx[N * (MQ_K / 32)];
    int tid = threadIdx.x, warp = tid / WARP, lane = tid % WARP;
    int r0 = blockIdx.x * M, t0 = blockIdx.y * N;
    int wm = warp / (N / 32) * 32, wn = warp % (N / 32) * 32;
    int qr = lane / 4, qk = (lane % 4) * 8;
    float accf[4][4][2] = {};
    for (int k0 = 0; k0 < n_in; k0 += MQ_K) {
        // weights: 64 rows x 4 blocks, two (row, block) pairs per thread
        for (int p = tid; p < M * (MQ_K / 32); p += 128) {
            int r = p / (MQ_K / 32), b = p % (MQ_K / 32);
            const uint8_t* blk = W + (size_t)min(r0 + r, n_out - 1) * rb + (k0 / 32 + b) * 34;
            dw[p] = h2f(blk);
            const uint16_t* q2 = (const uint16_t*)(blk + 2);
            uint32_t* dst = (uint32_t*)(sw + r * MQ_K + b * 32);
#pragma unroll
            for (int i = 0; i < 8; i++) dst[i] = q2[2 * i] | ((uint32_t)q2[2 * i + 1] << 16);
        }
        // tokens: 64 rows x 128 bytes as int4, then the scales
        for (int p = tid; p < N * (MQ_K / 16); p += 128) {
            int t = p / (MQ_K / 16), c = p % (MQ_K / 16);
            const int8_t* xr = xq + (size_t)min(t0 + t, T - 1) * qs;
            *(int4*)(sx + t * MQ_K + c * 16) = *(const int4*)(xr + k0 + c * 16);
        }
        for (int p = tid; p < N * (MQ_K / 32); p += 128) {
            int t = p / (MQ_K / 32), b = p % (MQ_K / 32);
            dx[p] = ((const float*)(xq + (size_t)min(t0 + t, T - 1) * qs + n_in))[k0 / 32 + b];
        }
        __syncthreads();
#pragma unroll
        for (int b = 0; b < MQ_K / 32; b++) {
            int2 a[4], bb[4];
#pragma unroll
            for (int i = 0; i < 4; i++) a[i] = *(const int2*)(sw + (wm + 8 * i + qr) * MQ_K + b * 32 + qk);
#pragma unroll
            for (int j = 0; j < 4; j++) bb[j] = *(const int2*)(sx + (wn + 8 * j + qr) * MQ_K + b * 32 + qk);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float sa = dw[(wm + 8 * i + qr) * (MQ_K / 32) + b];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    int c[2] = {0, 0};
                    mma_s8(c, a[i].x, bb[j].x);
                    mma_s8(c, a[i].y, bb[j].y);
                    int tc = wn + 8 * j + (lane % 4) * 2;
                    accf[i][j][0] += sa * dx[tc * (MQ_K / 32) + b] * (float)c[0];
                    accf[i][j][1] += sa * dx[(tc + 1) * (MQ_K / 32) + b] * (float)c[1];
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int r = r0 + wm + 8 * i + qr;
        if (r >= n_out) continue;
#pragma unroll
        for (int j = 0; j < 4; j++) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                int t = t0 + wn + 8 * j + (lane % 4) * 2 + h;
                if (t < T) {
                    float* p = y + (size_t)t * ys + r;
                    *p = acc ? *p + accf[i][j][h] : accf[i][j][h];
                }
            }
        }
    }
}
extern "C" __global__ void __launch_bounds__(128) mmq_q8_0(const uint8_t* W, int rb, const int8_t* xq, int qs,
                                                           float* y, int ys, int n_in, int n_out, int T, int acc) {
    mmq_q8_body<MQ_M, MQ_N>(W, rb, xq, qs, y, ys, n_in, n_out, T, acc);
}
// Up to 32 tokens (T <= 32, a drafted batch): the same products from 128 rows x 32 tokens a block, half
// the work. grid = (n_out/128, 1)
extern "C" __global__ void __launch_bounds__(128) mmq_q8_0_t32(const uint8_t* W, int rb, const int8_t* xq, int qs,
                                                               float* y, int ys, int n_in, int n_out, int T,
                                                               int acc) {
    mmq_q8_body<128, 32>(W, rb, xq, qs, y, ys, n_in, n_out, T, acc);
}

// Experts: grid = (n_out/8, groups). Group u is expert ptrs[u] applied to the (token, slot) pairs
// list[off[u]..off[u+1]]; x row = pair / xdiv (xdiv = k: the token's x; 1: the pair's own row),
// y row = pair.
#define MOE_MM(NAME, FMT)                                                                                         \
    extern "C" __global__ void NAME(const uint64_t* ptrs, int rb, const int8_t* xq, int qs, const int* list,     \
                                    const int* off, int xdiv, float* y, int ys, int n_in, int n_out) {           \
        int u = blockIdx.y;                                                                                       \
        if (!ptrs[u]) return;                                                                                     \
        mm_body<FMT>((const uint8_t*)ptrs[u], rb, xq, qs, list, xdiv, off[u], off[u + 1], y, ys, list, n_in,     \
                     n_out, 0);                                                                                   \
    }
MOE_MM(moe_mm_q8_0, 8)
MOE_MM(moe_mm_q4_k, 12)
MOE_MM(moe_mm_q5_k, 13)
MOE_MM(moe_mm_iq4_xs, 23)

// The 32 weights of a row from k (k % 32 == 0) as int8 into dst (4-byte aligned), with the block's scale
// sa and min term sb: weight = sa * q - sb.
template <int FMT>
__device__ __forceinline__ void wsub(const uint8_t* row, int k, int8_t* dst, float& sa, float& sb) {
    uint32_t* d32 = (uint32_t*)dst;
    if (FMT == 8) {
        const uint8_t* blk = row + (k / 32) * 34;
        sa = h2f(blk);
        sb = 0.f;
        const uint16_t* q2 = (const uint16_t*)(blk + 2);
#pragma unroll
        for (int i = 0; i < 8; i++) d32[i] = q2[2 * i] | ((uint32_t)q2[2 * i + 1] << 16);
    } else if (FMT == 12 || FMT == 13) {
        const int bs = FMT == 12 ? 144 : 176;
        const uint8_t* blk = row + (k / 256) * bs;
        int j = (k % 256) / 32, s, m;
        k_scale_min(blk + 4, j, s, m);
        sa = h2f(blk) * s;
        sb = h2f(blk + 2) * m;
        const uint32_t* q = (const uint32_t*)(blk + (FMT == 12 ? 16 : 48) + 32 * (j / 2));
        const uint32_t* qh = (const uint32_t*)(blk + 16);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            uint32_t v = (q[i] >> (4 * (j % 2))) & 0x0F0F0F0F;
            if (FMT == 13) v |= ((qh[i] >> j) & 0x01010101) << 4;
            d32[i] = v;
        }
    } else if (FMT == 23) {
        const uint8_t* blk = row + (k / 256) * 136;
        int j = (k % 256) / 32;
        uint16_t sh = blk[2] | (blk[3] << 8);
        int ls = ((blk[4 + j / 2] >> (4 * (j % 2))) & 0xF) | (((sh >> (2 * j)) & 3) << 4);
        sa = h2f(blk) * (ls - 32);
        sb = 0.f;
        const uint32_t* q = (const uint32_t*)(blk + 8 + 16 * j);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            d32[i] = iq4_lo4(q[i]);
            d32[4 + i] = iq4_hi4(q[i]);
        }
    }
}

// Experts on the tensor cores: the moe_mm layout (group u = expert ptrs[u] over the pairs
// list[off[u]..off[u+1]]), a block taking 128 weight rows x 16 pairs at a time, 4 warps of 32 rows.
// grid = (n_out/128, groups); n_in % 128 == 0.
template <int FMT>
__device__ void mmq_moe_body(const uint8_t* W, int rb, const int8_t* xq, int qs, const int* list, int xdiv,
                             int i0, int i1, float* y, int ys, int n_in, int n_out) {
    __shared__ __align__(16) int8_t sw[128 * MQ_K];
    __shared__ __align__(16) int8_t sx[16 * MQ_K];
    __shared__ float sa[128 * 4], sb[128 * 4], dx[16 * 4], px[16 * 4];
    int tid = threadIdx.x, warp = tid / WARP, lane = tid % WARP;
    int r0 = blockIdx.x * 128, wm = warp * 32;
    int qr = lane / 4, qk = (lane % 4) * 8;
    for (int c0 = i0; c0 < i1; c0 += 16) {
        float accf[4][2][2] = {};
        for (int k0 = 0; k0 < n_in; k0 += MQ_K) {
            for (int p = tid; p < 128 * 4; p += 128) {
                int r = p / 4, b = p % 4;
                wsub<FMT>(W + (size_t)min(r0 + r, n_out - 1) * rb, k0 + 32 * b, sw + r * MQ_K + 32 * b, sa[p], sb[p]);
            }
            {
                int t = tid / 8, c = tid % 8;
                const int8_t* xr = xq + (size_t)(list[min(c0 + t, i1 - 1)] / xdiv) * qs;
                *(int4*)(sx + t * MQ_K + c * 16) = *(const int4*)(xr + k0 + c * 16);
                if (tid < 64) {
                    int tt = tid / 4, b = tid % 4;
                    dx[tid] = ((const float*)(xq + (size_t)(list[min(c0 + tt, i1 - 1)] / xdiv) * qs + n_in))[k0 / 32 + b];
                }
            }
            __syncthreads();
            if (tid < 64) {
                const int* v = (const int*)(sx + (tid / 4) * MQ_K + 32 * (tid % 4));
                int sum = 0;
#pragma unroll
                for (int i = 0; i < 8; i++) sum = __dp4a(v[i], 0x01010101, sum);
                px[tid] = dx[tid] * (float)sum;
            }
            __syncthreads();
#pragma unroll
            for (int b = 0; b < 4; b++) {
                int2 a[4], bb[2];
#pragma unroll
                for (int i = 0; i < 4; i++) a[i] = *(const int2*)(sw + (wm + 8 * i + qr) * MQ_K + b * 32 + qk);
#pragma unroll
                for (int j = 0; j < 2; j++) bb[j] = *(const int2*)(sx + (8 * j + qr) * MQ_K + b * 32 + qk);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    int r = wm + 8 * i + qr;
                    float fa = sa[r * 4 + b], fb = sb[r * 4 + b];
#pragma unroll
                    for (int j = 0; j < 2; j++) {
                        int c[2] = {0, 0};
                        mma_s8(c, a[i].x, bb[j].x);
                        mma_s8(c, a[i].y, bb[j].y);
                        int tc = 8 * j + (lane % 4) * 2;
                        accf[i][j][0] += fa * dx[tc * 4 + b] * (float)c[0] - fb * px[tc * 4 + b];
                        accf[i][j][1] += fa * dx[(tc + 1) * 4 + b] * (float)c[1] - fb * px[(tc + 1) * 4 + b];
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int r = r0 + wm + 8 * i + qr;
            if (r >= n_out) continue;
#pragma unroll
            for (int j = 0; j < 2; j++) {
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    int t = c0 + 8 * j + (lane % 4) * 2 + h;
                    if (t < i1) y[(size_t)list[t] * ys + r] = accf[i][j][h];
                }
            }
        }
    }
}
#define MMQ_MOE(NAME, FMT)                                                                                        \
    extern "C" __global__ void __launch_bounds__(128)                                                             \
        NAME(const uint64_t* ptrs, int rb, const int8_t* xq, int qs, const int* list, const int* off, int xdiv,  \
             float* y, int ys, int n_in, int n_out) {                                                             \
        int u = blockIdx.y;                                                                                       \
        if (!ptrs[u]) return;                                                                                     \
        mmq_moe_body<FMT>((const uint8_t*)ptrs[u], rb, xq, qs, list, xdiv, off[u], off[u + 1], y, ys, n_in,     \
                          n_out);                                                                                 \
    }
MMQ_MOE(mmq_moe_q8_0, 8)
MMQ_MOE(mmq_moe_q4_k, 12)
MMQ_MOE(mmq_moe_q5_k, 13)
MMQ_MOE(mmq_moe_iq4_xs, 23)

// Float weights (the router, the indexer): one warp per (row, token). grid = (n_out/8, T).
#define MMF(NAME, FMT)                                                                                            \
    extern "C" __global__ void NAME(const uint8_t* W, int rb, const float* x, int xs, float* y, int ys, int n_in, \
                                    int n_out, int acc) {                                                         \
        int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;                                                 \
        int r = blockIdx.x * (blockDim.x / WARP) + warp;                                                          \
        if (r >= n_out) return;                                                                                   \
        size_t t = blockIdx.y;                                                                                    \
        float v = row_dot<FMT>(W + (size_t)r * rb, x + t * xs, n_in, lane);                                       \
        if (lane == 0) y[t * ys + r] = acc ? y[t * ys + r] + v : v;                                               \
    }
MMF(mmf_f32, 0)
MMF(mmf_bf16, 1)

// Group the n (token, slot) pairs by expert on the device: group u is expert u (uexp[u] = u), its pairs
// list[off[u]..off[u+1]]; unused experts get empty groups. The order inside a group does not change any
// result. One block of 1024 threads, n_exp <= 1024.
extern "C" __global__ void moe_group(const int* ids, int n, int n_exp, int* uexp, int* off, int* list) {
    __shared__ int cnt[1024], start[1025];
    int tid = threadIdx.x;
    for (int e = tid; e < n_exp; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int p = tid; p < n; p += blockDim.x) atomicAdd(&cnt[ids[p]], 1);
    __syncthreads();
    if (tid == 0) {
        int s = 0;
        for (int e = 0; e < n_exp; e++) {
            start[e] = s;
            s += cnt[e];
        }
        start[n_exp] = s;
    }
    __syncthreads();
    for (int e = tid; e <= n_exp; e += blockDim.x) {
        off[e] = start[e];
        if (e < n_exp) uexp[e] = e;
    }
    __syncthreads();
    for (int p = tid; p < n; p += blockDim.x) list[atomicAdd(&start[ids[p]], 1)] = p;
}

// The expert pointers for a chunk: resident experts from their VRAM slot, the rest from staging
// (stage_ptr[e], when the layer was staged and e fit) or else straight from the page-locked host copy
// (read over the bus once per chunk). The cache is left alone.
extern "C" __global__ void expert_resolve(const int* uexp, int U, int il, int n_exp, const int* loc,
                                          const unsigned long long* slot_ptr, const unsigned long long* spot_ptr,
                                          const unsigned long long* stage_ptr, unsigned long long* ptrs,
                                          int gate_bytes) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= U) return;
    int e = uexp[u];
    int L = loc[il * n_exp + e];
    unsigned long long p = L >= 0 ? slot_ptr[L] : (stage_ptr && stage_ptr[e]) ? stage_ptr[e] : spot_ptr[-L - 1];
    ptrs[u] = p;
    ptrs[U + u] = p + gate_bytes;
    ptrs[2 * U + u] = p + 2ull * gate_bytes;
}

// A drafted batch's missing experts on the CPU (--cpu-experts): as CpuJob, but one job for a whole layer of
// the batch, in memory the layers take turns with. Words: seq, experts, tokens, layer, done, 11 unused;
// then per expert its host spot (DJ_SPOT) and where its pairs start (DJ_OFF, one more than experts); then
// the pairs' tokens and weights (DJ_PAIR, `cap_pairs` of each); x (tokens x n) and y are at x_at and y_at
// bytes. The CPU adds each expert's weighted output to its tokens' rows of y.
#define DJ_SPOT 16
#define DJ_OFF 272
#define DJ_PAIR 544

// expert_resolve for a drafted batch, whose experts are not staged. Of the used experts that are not in
// VRAM, the `cap` with the most uses get a place in `area` (`stride` apart) and are listed in from (cap host
// addresses, 0: none) for expert_fetch. The rest go to the CPU: their pointers are 0 and their pairs'
// weights move from wts to the job. Without a job they are read from host memory, slowly. Counts in state
// like expert_lookup. One block of 1024 threads, n_exp <= 256.
extern "C" __global__ void draft_resolve(const int* off, const int* list, float* wts, const float* x, int n_embd,
                                         int T, int k, int il, int n_exp, const int* loc,
                                         const unsigned long long* slot_ptr, const unsigned long long* spot_ptr,
                                         unsigned long long area, long long stride, int cap,
                                         unsigned long long* from, unsigned long long* ptrs, int gate_bytes,
                                         unsigned* state, unsigned* job, unsigned seq, int cap_pairs, int x_at) {
    __shared__ int use[256], at[256], idx[256], start[256];
    __shared__ int hits, misses, nj, np;
    int e = threadIdx.x;
    if (e == 0) hits = misses = nj = np = 0;
    __syncthreads();
    int L = 0;
    if (e < n_exp) {
        L = loc[il * n_exp + e];
        int u = off[e + 1] - off[e];
        use[e] = L < 0 ? u : 0;
        if (u) atomicAdd(L < 0 ? &misses : &hits, 1);
    }
    if (e < cap) from[e] = 0;
    __syncthreads();
    if (e < n_exp) {
        int r = use[e] ? 0 : -1;
        for (int i = 0; i < n_exp && r >= 0; i++) r += use[i] > use[e] || (use[i] == use[e] && i < e);
        at[e] = r;
    }
    __syncthreads();
    if (e == 0) {
        for (int i = 0; i < n_exp; i++) {
            if (at[i] < cap) continue;
            idx[i] = nj++;
            start[i] = np;
            np += use[i];
        }
        state[1] += hits;
        state[2] += misses;
    }
    __syncthreads();
    if (e < n_exp) {
        unsigned long long p = L >= 0 ? slot_ptr[L] : spot_ptr[-L - 1];
        if (at[e] >= 0 && at[e] < cap) {
            from[at[e]] = p;
            p = area + stride * at[e];
        } else if (at[e] >= cap && job) {
            volatile int* v = (volatile int*)job;
            v[DJ_SPOT + idx[e]] = -L - 1;
            v[DJ_OFF + idx[e]] = start[e];
            for (int i = 0; i < use[e]; i++) {
                int pair = list[off[e] + i];
                v[DJ_PAIR + start[e] + i] = pair / k;
                ((volatile float*)v)[DJ_PAIR + cap_pairs + start[e] + i] = wts[pair];
                wts[pair] = 0.f;
            }
            p = 0;
        }
        ptrs[e] = p;
        ptrs[n_exp + e] = p ? p + gate_bytes : 0;
        ptrs[2 * n_exp + e] = p ? p + 2ull * gate_bytes : 0;
    }
    if (!job) return;
    if (nj > 0) {
        volatile float* jx = (volatile float*)((char*)job + x_at);
        for (int i = e; i < T * n_embd; i += blockDim.x) jx[i] = x[i];
    }
    __threadfence_system();
    __syncthreads();
    if (e == 0) {
        volatile unsigned* v = job;
        v[1] = nj;
        // with nothing to do the CPU is not told, so it never reads a job that is being written
        if (nj > 0) {
            v[2] = T;
            v[3] = il;
            v[DJ_OFF + nj] = np;
            __threadfence_system();
            v[0] = seq;
        }
        __threadfence_system();
    }
}

// Wait for the CPU's part of a drafted batch's layer, as cpu_job_wait does; *go: whether there is any to add.
// One thread.
extern "C" __global__ void draft_wait(const unsigned* job, unsigned seq, int* go, unsigned* err,
                                      unsigned long long* waited) {
    volatile const unsigned* v = job;
    *go = 0;
    if (v[1] == 0) return;
    long long t0 = clock64();
    unsigned long long n0, n1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(n0));
    while (v[4] != seq) {
        if (clock64() - t0 > 2000000000ll) {
            *err = seq;
            return;
        }
        __nanosleep(200);
    }
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(n1));
    *waited += n1 - n0;
    *go = 1;
    __threadfence_system();
}

// out rows += the CPU's. grid = (n/256, T)
extern "C" __global__ void draft_add(const int* go, const float* y, float* out, int n) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n || !*go) return;
    size_t i = (size_t)blockIdx.y * n + d;
    out[i] += ((const volatile float*)y)[i];
}

// Copy the experts draft_resolve listed out of host memory, `bytes` each. grid = (any, cap)
extern "C" __global__ void expert_fetch(const unsigned long long* from, uint8_t* area, long long stride, int bytes) {
    const uint4* src = (const uint4*)from[blockIdx.y];
    if (!src) return;
    uint4* dst = (uint4*)(area + stride * blockIdx.y);
    int n = bytes / 16;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}

// GDN conv over T tokens in order: x rows xs apart (the first ch values), y rows ch apart.
extern "C" __global__ void gdn_conv_seq(const float* x, int xs, float* state, const float* w, float* y, int ch, int K,
                                        int T) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float hist[8];
    for (int k = 0; k < K - 1; k++) hist[k] = state[k * ch + c];
    for (int t = 0; t < T; t++) {
        float xv = x[(size_t)t * xs + c];
        float s = w[c * K + K - 1] * xv;
        for (int k = 0; k < K - 1; k++) s += w[c * K + k] * hist[k];
        for (int k = 0; k < K - 2; k++) hist[k] = hist[k + 1];
        hist[K - 2] = xv;
        y[(size_t)t * ch + c] = siluf(s);
    }
    for (int k = 0; k < K - 1; k++) state[k * ch + c] = hist[k];
}

// gdn_step over T tokens in order, the state column held in registers. One value head per block,
// DS threads. y rows ys apart (q | k | v), ba rows bas apart, z rows zs apart, out rows os apart.
template <int DS>
__device__ void gdn_seq_body(const float* y, int ys, const float* ba, int bas, const float* dt, const float* a,
                             float* S, const float* z, int zs, const float* norm_w, float* out, int os, int nk,
                             int nv, int T, float eps) {
    __shared__ float qs[DS], ks[DS];
    int h = blockIdx.x, j = threadIdx.x;
    int kh = h % nk;
    float s[DS];
    float* m = S + (size_t)h * DS * DS + j;
#pragma unroll
    for (int i = 0; i < DS; i++) s[i] = m[(size_t)i * DS];
    float nw = norm_w[j];
    for (int t = 0; t < T; t++) {
        const float* yt = y + (size_t)t * ys;
        __syncthreads();
        qs[j] = yt[kh * DS + j];
        ks[j] = yt[nk * DS + kh * DS + j];
        __syncthreads();
        const float* bt = ba + (size_t)t * bas;
        float beta = sigmoidf(bt[h]);
        float al = bt[nv + h] + dt[h];
        float decay = __expf((al > 20.f ? al : log1pf(__expf(al))) * a[h]);
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < DS; i++) {
            s[i] *= decay;
            dot += s[i] * ks[i];
        }
        float delta = (yt[2 * nk * DS + h * DS + j] - dot) * beta;
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < DS; i++) {
            s[i] += ks[i] * delta;
            o += s[i] * qs[i];
        }
        o *= rsqrtf((float)DS);
        float ss = block_sum(o * o);
        float r = o * rsqrtf(ss / DS + eps) * nw;
        out[(size_t)t * os + h * DS + j] = r * sigmoidf(z[(size_t)t * zs + h * DS + j]);
    }
#pragma unroll
    for (int i = 0; i < DS; i++) m[(size_t)i * DS] = s[i];
}
extern "C" __global__ void gdn_seq_128(const float* y, int ys, const float* ba, int bas, const float* dt,
                                       const float* a, float* S, const float* z, int zs, const float* norm_w,
                                       float* out, int os, int nk, int nv, int T, float eps) {
    gdn_seq_body<128>(y, ys, ba, bas, dt, a, S, z, zs, norm_w, out, os, nk, nv, T, eps);
}

// ple_conv over T tokens in order (rows of ch).
extern "C" __global__ void ple_conv_seq(float* res, const float* gated, const float* normed, float* state,
                                        const uint16_t* w, int ch, int K, int dil, int T) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    int hist = (K - 1) * dil;
    for (int t = 0; t < T; t++) {
        size_t o = (size_t)t * ch + c;
        float s = __uint_as_float(((uint32_t)w[c * K + K - 1]) << 16) * normed[o];
        for (int k = 0; k < K - 1; k++) {
            int back = (K - 1 - k) * dil;
            s += __uint_as_float(((uint32_t)w[c * K + k]) << 16) * state[(hist - back) * ch + c];
        }
        for (int i = 0; i < hist - 1; i++) state[i * ch + c] = state[(i + 1) * ch + c];
        state[(hist - 1) * ch + c] = normed[o];
        res[o] += gated[o] + siluf(s);
    }
}

// QSA block scores for each token of a chunk: score[t][b] for the blocks b < (pos_t+1)/kp.
// grid = (blocks*32/256, T).
extern "C" __global__ void qsa_score_rows(const float* q, const float* pooled, float* score, int smax,
                                          const int* pos_p, int kp, int nih, int idim, float w) {
    int tb = blockIdx.y;
    int b = (blockIdx.x * blockDim.x + threadIdx.x) / WARP, lane = threadIdx.x % WARP;
    int nv = (pos_p[tb] + 1) / kp;
    if (b >= nv) return;
    const float* qt = q + (size_t)tb * nih * idim;
    const float* pk = pooled + (size_t)b * idim;
    float s = 0.f;
    for (int h = 0; h < nih; h++) {
        float d = 0.f;
        for (int i = lane; i < idim; i += WARP) d += qt[h * idim + i] * pk[i];
        s += fmaxf(warp_sum(d), 0.f);
    }
    if (lane == 0) score[(size_t)tb * smax + b] = s * w;
}

// The n_top best blocks of each token's scores, in block order, to sel[t][n_top] (tokens with no more
// than n_top blocks attend to everything and are skipped). The n_top-th largest score is found by
// bisection on its bits (scores are >= 0, so their bits order as they do); ties at it go by index.
// grid = T, block = 1024.
extern "C" __global__ void qsa_select(const float* score, int smax, const int* pos_p, int kp, int n_top, int* sel) {
    int tb = blockIdx.x, t = threadIdx.x, lane = t % WARP;
    int nv = (pos_p[tb] + 1) / kp;
    if (nv <= n_top) return;
    const unsigned* s = (const unsigned*)(score + (size_t)tb * smax);
    unsigned prefix = 0;
    for (int bit = 31; bit >= 0; bit--) {
        unsigned cand = prefix | (1u << bit);
        float cnt = 0.f;
        for (int i = t; i < nv; i += blockDim.x) cnt += s[i] >= cand;
        if (block_sum(cnt) >= (float)n_top) prefix = cand;
    }
    float gt = 0.f;
    for (int i = t; i < nv; i += blockDim.x) gt += s[i] > prefix;
    int quota = n_top - (int)block_sum(gt);
    if (t >= WARP) return;
    int* out = sel + (size_t)tb * n_top;
    int n_out = 0, eq_seen = 0;
    unsigned below = (1u << lane) - 1;
    for (int base = 0; base < nv; base += WARP) {
        int i = base + lane;
        bool g = i < nv && s[i] > prefix, e = i < nv && s[i] == prefix;
        unsigned em = __ballot_sync(0xffffffff, e);
        bool take = g || (e && eq_seen + __popc(em & below) < quota);
        unsigned tm = __ballot_sync(0xffffffff, take);
        if (take) out[n_out + __popc(tm & below)] = i;
        n_out += __popc(tm);
        eq_seen += __popc(em);
    }
}

// Two neighbouring values (d even) of a KV row as f16x2.
__device__ __forceinline__ uint32_t kv_get2(const uint8_t* r, int kvt, int hd, int d) {
    if (kvt == 0) return *(const uint32_t*)(r + 2 * d);
    float s = __half2float(((const __half*)(r + (kvt == 8 ? hd : hd / 2)))[d / 32]);
    float a, b;
    if (kvt == 8) {
        a = s * (float)((const int8_t*)r)[d];
        b = s * (float)((const int8_t*)r)[d + 1];
    } else {
        int v = r[d / 2];
        a = s * (float)((v & 15) - 8);
        b = s * (float)((v >> 4) - 8);
    }
    __half2 h = __floats2half2_rn(a, b);
    return *(uint32_t*)&h;
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *(uint32_t*)&h;
}
__device__ __forceinline__ void mma_h(float* c, uint32_t a0, uint32_t a1, uint32_t b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b));
}
// The transpose of an 8x8 f16 matrix held as an mma fragment (lane l: row l/4, columns 2(l%4) and +1), by
// two shuffles. Not movmatrix.trans: on sm_75 (RTX 2060) it gave lanes 12-15 (row 3 of the result) values
// that changed from launch to launch on the same input, so prefill was not repeatable.
__device__ __forceinline__ uint32_t trans8(uint32_t x) {
    int lane = threadIdx.x % WARP, r = lane / 4, c = lane % 4;
    uint32_t a = __shfl_sync(0xffffffff, x, 8 * c + r / 2), b = __shfl_sync(0xffffffff, x, 8 * c + 4 + r / 2);
    int sh = 16 * (r & 1);
    return ((a >> sh) & 0xffffu) | (((b >> sh) & 0xffffu) << 16);
}

// Prefill attention on the tensor cores, for 8 query heads per KV head and hd = 256. One block per
// (KV head, token); its 4 warps take every 4th tile of 16 cells and merge at the end. In a warp,
// S^T = K Q^T is an m16n8k8 product with the 16 cells as rows and the 8 heads as columns, so nothing is
// padded; then O^T = V^T P^T, the transposes of P and of each V block done with trans8. K and V are
// dequantised to f16 in registers. The cells are as in attn_prefill.
extern "C" __global__ void __launch_bounds__(128) attn_prefill_tc(const float* q, const float* gate,
                                                                  const uint8_t* kc, const uint8_t* vc, int kvt,
                                                                  const int* pos_p, const int* sel, int n_top,
                                                                  int kp, float* out, int nh, int nkv) {
    const int HD = 256, G = 8;
    __shared__ float sm[4][2 * G];
    __shared__ float so[4][G][HD + 1];
    int g = blockIdx.x, tb = blockIdx.y, warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    int qr = lane / 4, qc = lane % 4;
    int pos = pos_p[tb];
    int nvb = kp > 0 ? (pos + 1) / kp : 0;
    bool use_sel = sel && nvb > n_top;
    const int* sl = sel + (size_t)tb * n_top;
    int nsel = n_top * kp;
    int n_cells = use_sel ? nsel + (pos + 1 - nvb * kp) : pos + 1;
    size_t rb = kv_row(kvt, HD);
    const uint8_t* kg = kc + (size_t)g * rb;
    const uint8_t* vg = vc + (size_t)g * rb;
    size_t rs = (size_t)nkv * rb;  // bytes from one cell to the next
    // Q^T fragments, pre-scaled: k = dims 8ks + 2qc .. +1, n = head qr
    const float* qh = q + ((size_t)tb * nh + g * G + qr) * HD;
    float scale = rsqrtf((float)HD);
    uint32_t qb[HD / 8];
#pragma unroll
    for (int ks = 0; ks < HD / 8; ks++) {
        float2 v = *(const float2*)(qh + ks * 8 + 2 * qc);
        qb[ks] = pack_h2(v.x * scale, v.y * scale);
    }
    float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;
    float o[HD / 16][4];
#pragma unroll
    for (int i = 0; i < HD / 16; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    for (int c0 = warp * 16; c0 < n_cells; c0 += 64) {
        int ca = c0 + qr, cb = c0 + qr + 8;
        bool va = ca < n_cells, vb = cb < n_cells;
#define CELLID(c) (!use_sel ? (c) : ((c) < nsel ? sl[(c) / kp] * kp + (c) % kp : nvb * kp + (c) - nsel))
        const uint8_t* ka = kg + (size_t)CELLID(va ? ca : c0) * rs;
        const uint8_t* kb = kg + (size_t)CELLID(vb ? cb : c0) * rs;
        float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 8
        for (int ks = 0; ks < HD / 8; ks++) {
            int d = ks * 8 + 2 * qc;
            mma_h(s, kv_get2(ka, kvt, HD, d), kv_get2(kb, kvt, HD, d), qb[ks]);
        }
        if (!va) s[0] = s[1] = NEG_INF;
        if (!vb) s[2] = s[3] = NEG_INF;
        // per head (columns 2qc, 2qc + 1): the tile's max over the 16 cells (rows)
        float x0 = fmaxf(s[0], s[2]), x1 = fmaxf(s[1], s[3]);
        for (int o2 = 4; o2 < 32; o2 <<= 1) {
            x0 = fmaxf(x0, __shfl_xor_sync(0xffffffff, x0, o2));
            x1 = fmaxf(x1, __shfl_xor_sync(0xffffffff, x1, o2));
        }
        float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
        float k0 = __expf(m0 - n0), k1 = __expf(m1 - n1);
        m0 = n0;
        m1 = n1;
        float p0 = __expf(s[0] - n0), p1 = __expf(s[1] - n1), p2 = __expf(s[2] - n0), p3 = __expf(s[3] - n1);
        float r0 = p0 + p2, r1 = p1 + p3;
        for (int o2 = 4; o2 < 32; o2 <<= 1) {
            r0 += __shfl_xor_sync(0xffffffff, r0, o2);
            r1 += __shfl_xor_sync(0xffffffff, r1, o2);
        }
        l0 = l0 * k0 + r0;
        l1 = l1 * k1 + r1;
#pragma unroll
        for (int i = 0; i < HD / 16; i++) {
            o[i][0] *= k0;
            o[i][1] *= k1;
            o[i][2] *= k0;
            o[i][3] *= k1;
        }
        // P^T fragments for the two k-steps (cells 0-7, 8-15)
        uint32_t pb0 = trans8(pack_h2(p0, p1)), pb1 = trans8(pack_h2(p2, p3));
        // V rows of this lane's cells (zero past the end: the cache there is not initialised)
        const uint8_t* va_r = vg + (size_t)CELLID(va ? ca : c0) * rs;
        const uint8_t* vb_r = vg + (size_t)CELLID(vb ? cb : c0) * rs;
#undef CELLID
#pragma unroll 4
        for (int i = 0; i < HD / 16; i++) {
            int d = i * 16 + 2 * qc;
            uint32_t ya0 = va ? kv_get2(va_r, kvt, HD, d) : 0u, ya1 = va ? kv_get2(va_r, kvt, HD, d + 8) : 0u;
            uint32_t yb0 = vb ? kv_get2(vb_r, kvt, HD, d) : 0u, yb1 = vb ? kv_get2(vb_r, kvt, HD, d + 8) : 0u;
            mma_h(o[i], trans8(ya0), trans8(ya1), pb0);
            mma_h(o[i], trans8(yb0), trans8(yb1), pb1);
        }
    }
    // merge the warps
    if (qr == 0) {
        sm[warp][2 * qc] = m0;
        sm[warp][2 * qc + 1] = m1;
        sm[warp][G + 2 * qc] = l0;
        sm[warp][G + 2 * qc + 1] = l1;
    }
#pragma unroll
    for (int i = 0; i < HD / 16; i++) {
        so[warp][2 * qc][i * 16 + qr] = o[i][0];
        so[warp][2 * qc + 1][i * 16 + qr] = o[i][1];
        so[warp][2 * qc][i * 16 + qr + 8] = o[i][2];
        so[warp][2 * qc + 1][i * 16 + qr + 8] = o[i][3];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < G * HD; e += blockDim.x) {
        int h = e / HD, d = e % HD;
        float M = NEG_INF;
        for (int w = 0; w < 4; w++) M = fmaxf(M, sm[w][h]);
        float L = 0.f, O = 0.f;
        for (int w = 0; w < 4; w++) {
            float f = sm[w][G + h] > 0.f ? __expf(sm[w][h] - M) : 0.f;
            L += f * sm[w][G + h];
            O += f * so[w][h][d];
        }
        size_t oi = ((size_t)tb * nh + g * G + h) * HD + d;
        out[oi] = O / L * sigmoidf(gate[oi]);
    }
}

// Causal attention for each token of a chunk, with a running softmax (no score scratch). One block
// per (query head, token), hd threads; a warp scores one cell at a time. A token attends to every
// cell up to its position, or, past the QSA budget, to its selected blocks and the tail after the
// last whole block.
extern "C" __global__ void attn_prefill(const float* q, const float* gate, const uint8_t* kc, const uint8_t* vc,
                                        int kvt, const int* pos_p, const int* sel, int n_top, int kp, float* out, int nh,
                                        int nkv, int hd) {
    extern __shared__ float qs[];
    __shared__ float sc[32];
    __shared__ int cid[32];
    int h = blockIdx.x, tb = blockIdx.y, t = threadIdx.x;
    int warp = t / WARP, lane = t % WARP, nw = blockDim.x / WARP;
    int pos = pos_p[tb];
    int g = h / (nh / nkv);
    size_t qo = ((size_t)tb * nh + h) * hd;
    qs[t] = q[qo + t];
    int nvb = kp > 0 ? (pos + 1) / kp : 0;
    bool use_sel = sel && nvb > n_top;
    const int* sl = sel + (size_t)tb * n_top;
    int n_cells = use_sel ? n_top * kp + (pos + 1 - nvb * kp) : pos + 1;
    __syncthreads();
    float scale = rsqrtf((float)hd);
    float m = NEG_INF, l = 0.f, o = 0.f;
    for (int base = 0; base < n_cells; base += nw) {
        int c = base + warp;
        if (c < n_cells) {
            int cell = !use_sel ? c : (c < n_top * kp ? sl[c / kp] * kp + c % kp : nvb * kp + (c - n_top * kp));
            const uint8_t* kr = kc + ((size_t)cell * nkv + g) * kv_row(kvt, hd);
            float s = 0.f;
            for (int i = lane; i < hd; i += WARP) s += qs[i] * kv_get(kr, kvt, hd, i);
            s = warp_sum(s) * scale;
            if (lane == 0) {
                sc[warp] = s;
                cid[warp] = cell;
            }
        } else if (lane == 0) {
            sc[warp] = NEG_INF;
        }
        __syncthreads();
        float mx = m;
        for (int i = 0; i < nw; i++) mx = fmaxf(mx, sc[i]);
        float corr = __expf(m - mx);
        l *= corr;
        o *= corr;
        for (int i = 0; i < nw && base + i < n_cells; i++) {
            float p = __expf(sc[i] - mx);
            l += p;
            o += p * kv_get(vc + ((size_t)cid[i] * nkv + g) * kv_row(kvt, hd), kvt, hd, t);
        }
        m = mx;
        __syncthreads();
    }
    out[qo + t] = o / l * sigmoidf(gate[qo + t]);
}
