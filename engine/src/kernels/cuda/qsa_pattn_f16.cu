// src/kernels/cuda/qsa_pattn_f16.cu - the prompt path's QSA attention on the sm_6x score / value kernels for an
// **fp16 KV cache** (qsa_pattn.cu's kernels are int8-only: they stage int8 codes and a per-64 scale).
//
// Same structure, same order, same scratch layout as qsa_pattn.cu -- one block per (chunk, KV head, query) for the
// scores and one block per (KV head, query) for the value fold -- but the K rows are staged as halves and the dot is
// `(float) k * q`, and the value fold reads four halves a thread. Nothing is quantized: the arithmetic is the fp16
// cache's own values in fp32, exactly what the decode kernel does, so accuracy does not move.
#include "strata/kernels/qsa_pattn.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"   // STRATA_PATTN_F16_CHECK: the reference the fp16 kernels are compared with
#include "strata/kernels/kv_q8.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cmath>

#if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)
#define STRATA_PATTN_F16_BUILT 1
#include <cuda_fp16.h>
#else
#define STRATA_PATTN_F16_BUILT 0
#endif

namespace strata::kernels {

#if STRATA_PATTN_F16_BUILT
namespace {

constexpr int HD = 256;
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;
constexpr int CHUNK = 64;
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int PS_BLK = G * CHUNK + 2 * CHUNK + 2 * G;   // must match qsa_pattn.cu
constexpr int NCM = 33;

__device__ __forceinline__ float warp_sum_x(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16); v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4); v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}
__device__ __forceinline__ float warp_max_x(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16)); v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4)); v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ long long cell_row(const QsaAttnPools& p, const int32_t* __restrict__ ids, int c0, int t,
                                              int n_here, int n_kv_heads, int kvh, int page_size) {
    long long r = -1;
    if (t < n_here) {
        const int cell = __ldg(ids + c0 + t);
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
    }
    return r;
}

// the chunk's K rows as halves into shared memory; masked / absent cells read row 0
__device__ __forceinline__ void stage_rows_f16(const uint16_t* __restrict__ pool, const long long* srow, int n_here,
                                               int t, __half (*sk)[HD]) {
    constexpr int PER_ROW = HD / 8;                    // uint4 per row (8 halves each)
    constexpr int ROWS_PER_PASS = THREADS / PER_ROW;   // 8
    const int part = t % PER_ROW;
    const int lane_row = t / PER_ROW;
#pragma unroll
    for (int base = 0; base < CHUNK; base += ROWS_PER_PASS) {
        const int c = base + lane_row;
        const long long row = srow[c];
        const long long rr = (c < n_here && row >= 0) ? row : 0;
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(pool + rr * HD) + part);
        reinterpret_cast<uint4*>(&sk[0][0])[c * PER_ROW + part] = v;
    }
}

__device__ __forceinline__ int px_head(int i, int lane) {
    if constexpr (G == 8) return i ^ ((lane >> 1) & 7);
    const int b3 = (lane >> 3) & 1, b2 = (lane >> 2) & 1;
    return 6 * ((i / 6) ^ b3) + ((i % 6 + 3 * b2) % 6);
}
__device__ __forceinline__ void load_q_perm(const float* __restrict__ qh, int lane, float4 (&qa)[G], float4 (&qb)[G]) {
#pragma unroll
    for (int i = 0; i < G; ++i) {
        const float4* p4 = reinterpret_cast<const float4*>(qh + (size_t) px_head(i, lane) * HD + lane * 8);
        qa[i] = __ldg(p4);
        qb[i] = __ldg(p4 + 1);
    }
}
// eight halves of one K row at this lane's dims, as floats (no scale: the cache is fp16)
__device__ __forceinline__ void load8_f16(const __half (*sk)[HD], int c, int lane, float (&k8)[8]) {
    const uint4 raw = *reinterpret_cast<const uint4*>(sk[c] + lane * 8);
    const __half* h = reinterpret_cast<const __half*>(&raw);
#pragma unroll
    for (int e = 0; e < 8; ++e) k8[e] = __half2float(h[e]);
}
__device__ __forceinline__ float dot8(const float (&k8)[8], const float4& qa, const float4& qb) {
    return k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w + k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z +
           k8[7] * qb.w;
}

// qsa_pattn.cu's score_chunk_x on halves: the same permutation, the same shuffle tree, so every score is the decode
// kernel's sum (eight partial products a lane, warps reduced in pairs)
__device__ __forceinline__ void score_chunk_f16(const float4 (&qa)[G], const float4 (&qb)[G], const __half (*sk)[HD],
                                                const long long* srow, float (*sp)[CHUNK], int n_here, float scale,
                                                int warp, int lane) {
    const bool h16 = (lane & 16) != 0, even = (lane & 1) == 0;
#pragma unroll
    for (int i = 0; i < CHUNK / WARPS; i += 2) {
        const int ca = warp + WARPS * i, cb = warp + WARPS * (i + 1);
        const bool va = ca < n_here && srow[ca] >= 0, vb = cb < n_here && srow[cb] >= 0;
        if (!va && !vb) {
            if (lane < G) { sp[lane][ca] = -FLT_MAX; sp[lane][cb] = -FLT_MAX; }
            continue;
        }
        const int c1 = h16 ? cb : ca, c2 = h16 ? ca : cb;
        float r[G];
        {
            float k8[8];
            load8_f16(sk, c2, lane, k8);
            float p2[G];
#pragma unroll
            for (int s = 0; s < G; ++s) p2[s] = dot8(k8, qa[s], qb[s]);
            load8_f16(sk, c1, lane, k8);
#pragma unroll
            for (int s = 0; s < G; ++s) r[s] = dot8(k8, qa[s], qb[s]) + __shfl_xor_sync(0xffffffffu, p2[s], 16);
        }
        const bool vmine = h16 ? vb : va;
        if constexpr (G == 8) {
            float r4[4], r2[2];
#pragma unroll
            for (int s = 0; s < 4; ++s) r4[s] = r[s] + __shfl_xor_sync(0xffffffffu, r[s + 4], 8);
#pragma unroll
            for (int s = 0; s < 2; ++s) r2[s] = r4[s] + __shfl_xor_sync(0xffffffffu, r4[s + 2], 4);
            const float o0 = r2[0] + __shfl_xor_sync(0xffffffffu, r2[1], 2);
            const float o1 = r2[1] + __shfl_xor_sync(0xffffffffu, r2[0], 2);
            if (even && vmine) { sp[px_head(0, lane)][c1] = o0 * scale; sp[px_head(1, lane)][c1] = o1 * scale; }
        } else {
            const bool h2 = (lane & 2) != 0;
            const int hb = px_head(0, lane);
            const int h0 = hb + (h2 ? 2 : 0), h1 = hb + 1;
            float r6[6];
#pragma unroll
            for (int s = 0; s < 6; ++s) r6[s] = r[s] + __shfl_xor_sync(0xffffffffu, r[s + 6], 8);
            float r3[3];
#pragma unroll
            for (int s = 0; s < 3; ++s) r3[s] = r6[s] + __shfl_xor_sync(0xffffffffu, r6[s + 3], 4);
            const float x0 = (h2 ? r3[2] : r3[0]) + __shfl_xor_sync(0xffffffffu, h2 ? r3[0] : r3[2], 2);
            const float x1 = r3[1] + __shfl_xor_sync(0xffffffffu, r3[1], 2);
            const float o0 = x0 + __shfl_xor_sync(0xffffffffu, x0, 1);
            const float o1 = x1 + __shfl_xor_sync(0xffffffffu, x1, 1);
            if (even && vmine) {
                sp[h0][c1] = o0 * scale;
                if (!h2) sp[h1][c1] = o1 * scale;
            }
        }
        if (lane < G) {
            if (!va) sp[lane][ca] = -FLT_MAX;
            if (!vb) sp[lane][cb] = -FLT_MAX;
        }
    }
}

__global__ void __launch_bounds__(THREADS) ps_score_f16_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                              const int32_t* __restrict__ ids,
                                                              const int32_t* __restrict__ step, int n_kv_heads,
                                                              int page_size, float scale, float* __restrict__ blocks,
                                                              int n_chunks, int cap) {
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    float* const blk = blocks + (((size_t) blockIdx.z * n_kv_heads + kvh) * n_chunks + chunk) * PS_BLK;
    __shared__ __align__(16) __half sk[CHUNK][HD];
    __shared__ float sp[G][CHUNK];
    __shared__ long long srow[CHUNK];
    const int n_ids = __ldg(step + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    if (n_here <= 0) {
        if (t < G) { blk[G * CHUNK + 2 * CHUNK + t] = -FLT_MAX; blk[G * CHUNK + 2 * CHUNK + G + t] = 0.0f; }
        return;
    }
    if (t < CHUNK) {
        const long long r = cell_row(p, ids, c0, t, n_here, n_kv_heads, kvh, page_size);
        srow[t] = r;
        reinterpret_cast<long long*>(blk + G * CHUNK)[t] = r;
    }
    float4 qa[G], qb[G];
    load_q_perm(q + (size_t) (kvh * G) * HD, lane, qa, qb);
    __syncthreads();
    stage_rows_f16(p.k_pool, srow, n_here, t, sk);
    __syncthreads();
    score_chunk_f16(qa, qb, sk, srow, sp, n_here, scale, warp, lane);
    __syncthreads();
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max_x(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        blk[h * CHUNK + lane] = ea;
        blk[h * CHUNK + lane + 32] = eb;
        const float l = warp_sum_x(ea + eb);
        if (lane == 0) { blk[G * CHUNK + 2 * CHUNK + h] = m; blk[G * CHUNK + 2 * CHUNK + G + h] = l; }
    }
}

// the value fold, four dims a thread (64 threads, one block per (KV head, query)): qsa_pattn.cu's ps_value_d4_kernel
// with the four values read as halves instead of int8 codes and a scale
__global__ void __launch_bounds__(64) ps_value_d4_f16_kernel(QsaAttnPools p, const int32_t* __restrict__ steps,
                                                             const float* __restrict__ blocks, int n_kv_heads,
                                                             int n_chunks, float* __restrict__ attn) {
    constexpr int NT = 64;
    const int kvh = blockIdx.x, z = blockIdx.y;
    const int t = threadIdx.x;
    const float* const blk0 = blocks + ((size_t) z * n_kv_heads + kvh) * n_chunks * PS_BLK;
    __shared__ float sm_m[NCM][G], sm_w[NCM][G], sm_l[NCM][G];
    __shared__ float sL[G];
    __shared__ __align__(16) float spt[CHUNK][G];
    __shared__ long long srow[CHUNK];
    const int width = __ldg(steps + (size_t) z * kStepCount + kStepWidth);
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK + 1) : 0;
    for (int i = t; i < n_act * G; i += NT) {
        const int c = i / G, h = i % G;
        sm_m[c][h] = __ldg(blk0 + (size_t) c * PS_BLK + G * CHUNK + 2 * CHUNK + h);
        sm_l[c][h] = __ldg(blk0 + (size_t) c * PS_BLK + G * CHUNK + 2 * CHUNK + G + h);
    }
    __syncthreads();
    if (t < G) {
        float M = -FLT_MAX;
        for (int c = 0; c < n_act; ++c) M = fmaxf(M, sm_m[c][t]);
        float L = 0.0f;
        for (int c = 0; c < n_act; ++c) {
            const float m = sm_m[c][t];
            const float w = __expf(m - M);
            sm_w[c][t] = w;
            const float L_next = fmaf(sm_l[c][t], w, L);
            L = (m == -FLT_MAX) ? L : L_next;
        }
        sL[t] = L;
    }
    const int d0 = 4 * t;
    float acc[4][G];
#pragma unroll
    for (int h = 0; h < G; ++h)
#pragma unroll
        for (int d = 0; d < 4; ++d) acc[d][h] = 0.0f;
    for (int c = 0; c < n_act; ++c) {
        const float* blk = blk0 + (size_t) c * PS_BLK;
        const int n_here = min(CHUNK, width - c * CHUNK);
        __syncthreads();
        const long long row = __ldg(reinterpret_cast<const long long*>(blk + G * CHUNK) + t);
        srow[t] = row;
#pragma unroll
        for (int j = 0; j < G * CHUNK / NT; ++j) {
            const int idx = t + NT * j, h = idx / CHUNK, cell = idx % CHUNK;
            spt[cell][h] = __ldg(blk + idx);
        }
        const bool masked = __syncthreads_or(t < n_here && row < 0);
        float a[4][G];
#pragma unroll
        for (int h = 0; h < G; ++h)
#pragma unroll
            for (int d = 0; d < 4; ++d) a[d][h] = 0.0f;
        for (int cl = 0; cl < n_here; ++cl) {
            const long long r = srow[cl];
            if (masked && r < 0) continue;
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(p.v_pool + (r >= 0 ? r : 0) * HD + d0));
            const __half* hh = reinterpret_cast<const __half*>(&raw);
            const float v[4] = {__half2float(hh[0]), __half2float(hh[1]), __half2float(hh[2]), __half2float(hh[3])};
            const float4* w4 = reinterpret_cast<const float4*>(spt[cl]);
#pragma unroll
            for (int h = 0; h < G; h += 4) {
                const float4 w = w4[h / 4];
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    a[d][h]     = fmaf(w.x, v[d], a[d][h]);
                    a[d][h + 1] = fmaf(w.y, v[d], a[d][h + 1]);
                    a[d][h + 2] = fmaf(w.z, v[d], a[d][h + 2]);
                    a[d][h + 3] = fmaf(w.w, v[d], a[d][h + 3]);
                }
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const bool live = !(sm_m[c][h] == -FLT_MAX);
            const float w = sm_w[c][h];
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                const float acc_next = fmaf(a[d][h], w, acc[d][h]);
                acc[d][h] = live ? acc_next : acc[d][h];
            }
        }
    }
    __syncthreads();
    float* out = attn + ((size_t) z * n_kv_heads + kvh) * G * HD;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float L = sL[h];
        *reinterpret_cast<float4*>(out + (size_t) h * HD + d0) =
            make_float4(L > 0.0f ? acc[0][h] / L : 0.0f, L > 0.0f ? acc[1][h] / L : 0.0f,
                        L > 0.0f ? acc[2][h] / L : 0.0f, L > 0.0f ? acc[3][h] / L : 0.0f);
    }
}


// ---------------------------------------------------------------------------------------------------------------------
// STRATA_PATTN_F16_CHECK=1: run the decode kernel on the same pools and selection and report where the fp16 kernels
// differ. One line a call: the largest |difference|, its position, and how many of the values differ at all. The
// decode kernel's result is what the run keeps, so a check run is also a normal run.
__global__ void f16_vs_ref_kernel(const float* __restrict__ a, const float* __restrict__ b, int64_t n, float* __restrict__ out,
                                  int64_t* __restrict__ at) {
    __shared__ float smax[256];
    __shared__ int64_t sidx[256];
    float m = 0.0f;
    int64_t mi = -1;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float d = fabsf(a[i] - b[i]);
        if (d > m) { m = d; mi = i; }
    }
    smax[threadIdx.x] = m;
    sidx[threadIdx.x] = mi;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (threadIdx.x < st && smax[threadIdx.x + st] > smax[threadIdx.x]) {
            smax[threadIdx.x] = smax[threadIdx.x + st];
            sidx[threadIdx.x] = sidx[threadIdx.x + st];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && smax[0] > out[0]) { out[0] = smax[0]; at[0] = sidx[0]; }
}
__global__ void f16_vs_ref_count_kernel(const float* __restrict__ a, const float* __restrict__ b, int64_t n,
                                        int* __restrict__ cnt, float tol) {
    int c = 0;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        if (fabsf(a[i] - b[i]) > tol) ++c;
    atomicAdd(cnt, c);
}
}  // namespace

bool qsa_pattn_batch_f16(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                         int64_t cap, const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn,
                         int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    if constexpr (G != 8 && G != 12) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        !pools.page_table || pools.k_pool == nullptr || pools.v_pool == nullptr)
        return false;
    const cudaStream_t st = (cudaStream_t) stream;
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const float scale = 1.0f / sqrtf((float) HD);
    if (n_chunks > NCM) return false;
    const uint64_t per_q = (uint64_t) s.n_head_kv * (uint64_t) n_chunks * PS_BLK;
    const int64_t max_batch = (int64_t) (scratch_floats / per_q);
    if (max_batch < 1) return false;
    const int64_t n_batches = (n_q + max_batch - 1) / max_batch;
    // NOTE (measured): pinning this to the engine's attn_batch (32) does NOT make the model's output agree with the
    // decode fallback, and it costs 191 ms (433 vs 242 ms): qsa_decode_attn_batch's own answer depends on how many
    // queries one call carries, so this path is bit-exact only against the same query batch (see the check below).
    const int64_t batch = (n_q + n_batches - 1) / n_batches;
    {   // once: what this path was asked for (STRATA_PATTN_F16_TRACE=1)
        static const bool tr = [] { const char* v = std::getenv("STRATA_PATTN_F16_TRACE"); return v && v[0] == '1'; }();
        static bool said = false;
        if (tr && !said) {
            said = true;
            std::fprintf(stderr, "pattn f16: n_q %lld chunks %d per_q %llu max_batch %lld batch %lld scratch %llu\n",
                         (long long) n_q, n_chunks, (unsigned long long) per_q, (long long) max_batch, (long long) batch,
                         (unsigned long long) scratch_floats);
        }
    }
    for (int64_t t0 = 0; t0 < n_q; t0 += batch) {
        const int64_t nb = n_q - t0 < batch ? n_q - t0 : batch;
        const dim3 g1((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) nb);
        const dim3 g2((unsigned) s.n_head_kv, (unsigned) nb);
        const float* qb = q + (size_t) t0 * s.n_head * HD;
        const int32_t* ib = ids + (size_t) t0 * cap;
        const int32_t* sb = steps + (size_t) t0 * kStepCount;
        ps_score_f16_kernel<<<g1, THREADS, 0, st>>>(qb, pools, ib, sb, (int) s.n_head_kv, (int) s.page_size, scale,
                                                    scratch, n_chunks, (int) cap);
        ps_value_d4_f16_kernel<<<g2, 64, 0, st>>>(pools, sb, scratch, (int) s.n_head_kv, n_chunks,
                                                  attn + (size_t) t0 * s.n_head * HD);
    }
    {   // STRATA_PATTN_F16_ZERO=1: leave the scratch zeroed. If a later stage reads it without writing first, this
        // changes the run's output - which says the divergence is that reader, not this kernel.
        static const bool zero = [] { const char* v = std::getenv("STRATA_PATTN_F16_ZERO"); return v && v[0] == '1'; }();
        if (zero) cudaMemsetAsync(scratch, 0, (size_t) scratch_floats * sizeof(float), st);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr, "strata pattn f16: launch failed (%s); the usual attention runs instead\n",
                         cudaGetErrorString(e));
        }
        return false;
    }
    {   // STRATA_PATTN_F16_CHECK=1: the same queries through qsa_decode_attn_batch, then |difference| over all values
        static const bool check = [] { const char* v = std::getenv("STRATA_PATTN_F16_CHECK"); return v && v[0] == '1'; }();
        if (check) {
            const size_t n = (size_t) n_q * (size_t) s.n_head * (size_t) HD;
            static float* d_mine = nullptr;
            static float* d_max = nullptr;
            static int* d_cnt = nullptr;
            static int64_t* d_at = nullptr;
            if (d_mine == nullptr) {
                cudaMalloc(&d_mine, n * sizeof(float));
                cudaMalloc(&d_max, sizeof(float));
                cudaMalloc(&d_cnt, sizeof(int));
                cudaMalloc(&d_at, sizeof(int64_t));
            }
            cudaMemcpyAsync(d_mine, attn, n * sizeof(float), cudaMemcpyDeviceToDevice, st);
            // the ENGINE's own batching (prefill.cpp's attn_batch = 32), not this path's: the comparison must be
            // against the kernel configuration the run would otherwise use
            for (int64_t t0 = 0; t0 < n_q; t0 += 32) {
                const int64_t nb = n_q - t0 < 32 ? n_q - t0 : 32;
                qsa_decode_attn_batch(q + (size_t) t0 * s.n_head * HD, pools, ids + (size_t) t0 * cap,
                                      steps + (size_t) t0 * kStepCount, cap, s, scratch, attn + (size_t) t0 * s.n_head * HD,
                                      nb, stream);
            }
            float zero = 0.0f;
            cudaMemcpy(d_max, &zero, sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_cnt, &zero, sizeof(int), cudaMemcpyHostToDevice);
            f16_vs_ref_kernel<<<64, 256, 0, st>>>(d_mine, attn, (int64_t) n, d_max, d_at);
            f16_vs_ref_count_kernel<<<64, 256, 0, st>>>(d_mine, attn, (int64_t) n, d_cnt, 1e-5f);
            float mx = 0.0f;
            int cnt = 0;
            int64_t at = -1;
            cudaMemcpy(&mx, d_max, sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&cnt, d_cnt, sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(&at, d_at, sizeof(int64_t), cudaMemcpyDeviceToHost);
            const int64_t per_q = (int64_t) s.n_head * HD;
            // the engine's stream is non-blocking: a legacy-stream D2H copy does not order against it (the first version
            // of this check read 0 for every layer because of exactly that)
            (void) cudaStreamSynchronize(st);
            {   // host-side comparison: no kernel, no race - the one number this check is trusted for
                static float* h_a = nullptr;
                static float* h_b = nullptr;
                static size_t h_cap = 0;
                if (h_cap < n) {
                    if (h_a) std::free(h_a);
                    if (h_b) std::free(h_b);
                    h_a = (float*) std::malloc(n * sizeof(float));
                    h_b = (float*) std::malloc(n * sizeof(float));
                    h_cap = n;
                }
                (void) cudaStreamSynchronize(st);
                cudaMemcpy(h_a, d_mine, n * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_b, attn, n * sizeof(float), cudaMemcpyDeviceToHost);
                float hm = 0.0f;
                size_t hi = 0;
                for (size_t i = 0; i < n; ++i) {
                    const float d = fabsf(h_a[i] - h_b[i]);
                    if (d > hm) { hm = d; hi = i; }
                }
                const int64_t pq = (int64_t) s.n_head * HD;
                std::fprintf(stderr,
                             "pattn f16 host check: max |diff| %.9g at %zu (query %lld head %lld dim %lld): mine %.9g decode %.9g\n",
                             (double) hm, hi, (long long) (hi / pq), (long long) ((hi % pq) / HD), (long long) (hi % HD),
                             (double) h_a[hi], (double) h_b[hi]);
                // the pattern: mismatches per dimension block (which 32-dim slice) and per head, and per query parity
                long long bd[8] = {}, bh[8] = {}, qodd = 0, qeven = 0, nbad = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (fabsf(h_a[i] - h_b[i]) <= 1e-3f) continue;
                    ++nbad;
                    bd[(i % HD) / 32] += 1;
                    bh[((i % pq) / HD)] += 1;
                    if ((i / pq) & 1) ++qodd; else ++qeven;
                }
                {   // where does this value live in the reference? (a permutation shows up as a clean offset)
                    const size_t q = hi / pq, h = (hi % pq) / HD, d = hi % HD;
                    const float mine = h_a[hi];
                    size_t best = 0;
                    float bd2 = 1e30f;
                    for (size_t i = q * pq; i < (q + 1) * pq; ++i) {
                        const float dd = fabsf(h_b[i] - mine);
                        if (dd < bd2) { bd2 = dd; best = i; }
                    }
                    std::fprintf(stderr,
                                 "pattn f16 locate: mine[q %zu h %zu d %zu] %.9g == decode[q %zu h %zu d %zu] %.9g (|d| %.3g)\n",
                                 q, h, d, (double) mine, q, (best % pq) / HD, best % HD, (double) h_b[best], (double) bd2);
                }
                std::fprintf(stderr, "pattn f16 pattern: %lld bad of %lld | per dim32 %lld %lld %lld %lld %lld %lld %lld %lld | per head %lld %lld %lld %lld %lld %lld %lld %lld | q even/odd %lld %lld\n",
                             nbad, (long long) n, bd[0], bd[1], bd[2], bd[3], bd[4], bd[5], bd[6], bd[7], bh[0], bh[1],
                             bh[2], bh[3], bh[4], bh[5], bh[6], bh[7], qeven, qodd);
            }
            float a4[4] = {}, b4[4] = {};
            cudaMemcpy(a4, d_mine, 4 * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(b4, attn, 4 * sizeof(float), cudaMemcpyDeviceToHost);
            std::fprintf(stderr, "pattn f16 check: first values mine %.9g %.9g %.9g %.9g | decode %.9g %.9g %.9g %.9g\n",
                         (double) a4[0], (double) a4[1], (double) a4[2], (double) a4[3], (double) b4[0], (double) b4[1],
                         (double) b4[2], (double) b4[3]);
            std::fprintf(stderr,
                         "pattn f16 check: %lld values, max |diff| %.9g, %d above 1e-5, worst at query %lld head %lld dim %lld\n",
                         (long long) n, (double) mx, cnt, (long long) (at / per_q), (long long) ((at % per_q) / HD),
                         (long long) (at % HD));
        }
    }
    return true;
}

#else  // not the experimental sm_60 CUDA build

bool qsa_pattn_batch_f16(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&,
                         float*, uint64_t, float*, int64_t, void*) {
    return false;
}

#endif

}  // namespace strata::kernels
