// tools/dp4a_probe.cu - what does this card's int8 dp4a path actually deliver?
//
// Two kernels, both sm_61:
//   peak  : register-only __dp4a, no memory in the loop -> the card's real int8 ceiling (counts MACs, so it can be
//           compared with the theoretical 2560 lanes x 4 MAC x clock).
//   gemm  : C[m][n] = sum_k A[m][k] * W[n][k], int8 in, int32 accumulate, both operands laid out along K - which is
//           the GGML weight layout (a quantized row is contiguous in K) and the shape the dense projections use
//           (2300 x 2048 -> 8192). If this reaches ~2x the engine's measured dense rate, the engine's MMQ is not at the
//           card's limit; if it lands on it, the 18-31 % of peak figures are the hardware's answer for this class.
//
// Build: nvcc -O3 -arch=sm_61 -o dp4a_probe tools/dp4a_probe.cu
// Run:   ./dp4a_probe [M N K] [--check]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>
#include <random>
#include <algorithm>

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define CK(x)                                                                                                              \
    do {                                                                                                                   \
        const cudaError_t e_ = (x);                                                                                        \
        if (e_ != cudaSuccess) {                                                                                           \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));                               \
            std::exit(1);                                                                                                  \
        }                                                                                                                  \
    } while (0)

__global__ void __launch_bounds__(256) peak_kernel(int iters, int* __restrict__ out) {
    int a = threadIdx.x * 7 + 3, b = threadIdx.x * 13 + 5;
    int c0 = 0, c1 = 1, c2 = 2, c3 = 3, c4 = 4, c5 = 5, c6 = 6, c7 = 7;
    for (int i = 0; i < iters; ++i) {
        c0 = __dp4a(a, b, c0);
        c1 = __dp4a(a, b, c1);
        c2 = __dp4a(a, b, c2);
        c3 = __dp4a(a, b, c3);
        c4 = __dp4a(a, b, c4);
        c5 = __dp4a(a, b, c5);
        c6 = __dp4a(a, b, c6);
        c7 = __dp4a(a, b, c7);
    }
    out[threadIdx.x] = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7;
}

// Tiled int8 GEMM, 128x128 tile, 256 threads, 8x8 a thread, double buffered through registers.
//
// Bank conflicts were the first cut's problem and they are structural, not accidental: with W stored as [row][k] and a
// thread owning 8 CONSECUTIVE columns, every thread of a warp reads the same bank - (row*BK + k)/4 mod 32 depends on the
// row group alone - so all 16 were served one at a time (16-way). Two changes remove it:
//   * W is transposed into k-groups in shared memory: Ws4[k4][n] holds the 4 int8 of group k4 for column n, so the word
//     a thread wants is indexed by its column.
//   * each thread's 8 columns are STRIDED (tx + j*16, j = 0..7) instead of consecutive, so the 16 threads of a warp
//     read 16 consecutive words - one bank each.
constexpr int BM = 128, BN = 128, BK = 32, NT = 256;
__global__ void __launch_bounds__(NT) gemm_kernel(const int8_t* __restrict__ A, const int8_t* __restrict__ W,
                                                 int32_t* __restrict__ C, int M, int N, int K) {
    __shared__ __align__(16) int8_t As[2][BM][BK];
    __shared__ int32_t Ws4[2][BK / 4][BN];
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;   // 16 x 16 threads, 8 x 8 outputs each
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;

    const int ar = threadIdx.x / 2, ak = (threadIdx.x % 2) * 16;   // A: 128 rows x 32 B = 256 chunks of 16 B
    const int gr = row0 + ar, gc = col0 + ar;

    int4 pa, pw;
    pa = gr < M ? *reinterpret_cast<const int4*>(&A[(size_t) gr * K + ak]) : make_int4(0, 0, 0, 0);
    pw = gc < N ? *reinterpret_cast<const int4*>(&W[(size_t) gc * K + ak]) : make_int4(0, 0, 0, 0);
    *reinterpret_cast<int4*>(&As[0][ar][ak]) = pa;
    {
        const int* const v = reinterpret_cast<const int*>(&pw);
        for (int g = 0; g < 4; ++g) Ws4[0][ak / 4 + g][ar] = v[g];
    }

    int32_t acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;
    __syncthreads();

    int buf = 0;
    for (int k0 = 0;; k0 += BK) {
        const bool more = k0 + BK < K;
        if (more) {   // the next tile's loads, issued before this step computes
            pa = gr < M ? *reinterpret_cast<const int4*>(&A[(size_t) gr * K + k0 + BK + ak]) : make_int4(0, 0, 0, 0);
            pw = gc < N ? *reinterpret_cast<const int4*>(&W[(size_t) gc * K + k0 + BK + ak]) : make_int4(0, 0, 0, 0);
        }
#pragma unroll
        for (int k4 = 0; k4 < BK / 4; ++k4) {
            int a[8], w[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = *reinterpret_cast<const int*>(&As[buf][ty * 8 + i][k4 * 4]);
#pragma unroll
            for (int j = 0; j < 8; ++j) w[j] = Ws4[buf][k4][tx + j * 16];
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = __dp4a(a[i], w[j], acc[i][j]);
        }
        if (!more) break;
        __syncthreads();
        buf ^= 1;
        *reinterpret_cast<int4*>(&As[buf][ar][ak]) = pa;
        {
            const int* const v = reinterpret_cast<const int*>(&pw);
            for (int g = 0; g < 4; ++g) Ws4[buf][ak / 4 + g][ar] = v[g];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = row0 + ty * 8 + i;
        if (r >= M) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = col0 + tx + j * 16;
            if (c < N) C[(size_t) r * N + c] = acc[i][j];
        }
    }
}

// Same tiling, but every 32-value K block is scaled separately - the structure Q4_K/IQ1_S impose (one scale, and for
// K-quants a second min term, per 32 values per output). This is the honest rate: the int32 partial is reset each block
// and applied with one FMA, which is what a quantized format costs and what raw int8 above does not pay.
__global__ void __launch_bounds__(NT) gemm_kernel_scaled(const int8_t* __restrict__ A, const int8_t* __restrict__ W,
                                                         float* __restrict__ C, int M, int N, int K,
                                                         const float* __restrict__ scale) {
    __shared__ __align__(16) int8_t As[2][BM][BK];
    __shared__ int32_t Ws4[2][BK / 4][BN];
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    const int ar = threadIdx.x / 2, ak = (threadIdx.x % 2) * 16;
    const int gr = row0 + ar, gc = col0 + ar;
    int4 pa = gr < M ? *reinterpret_cast<const int4*>(&A[(size_t) gr * K + ak]) : make_int4(0, 0, 0, 0);
    int4 pw = gc < N ? *reinterpret_cast<const int4*>(&W[(size_t) gc * K + ak]) : make_int4(0, 0, 0, 0);
    *reinterpret_cast<int4*>(&As[0][ar][ak]) = pa;
    { const int* const v = reinterpret_cast<const int*>(&pw); for (int g = 0; g < 4; ++g) Ws4[0][ak / 4 + g][ar] = v[g]; }
    float facc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) facc[i][j] = 0.0f;
    __syncthreads();
    int buf = 0;
    for (int k0 = 0;; k0 += BK) {
        const bool more = k0 + BK < K;
        if (more) {
            pa = gr < M ? *reinterpret_cast<const int4*>(&A[(size_t) gr * K + k0 + BK + ak]) : make_int4(0, 0, 0, 0);
            pw = gc < N ? *reinterpret_cast<const int4*>(&W[(size_t) gc * K + k0 + BK + ak]) : make_int4(0, 0, 0, 0);
        }
        int32_t part[8][8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) part[i][j] = 0;
#pragma unroll
        for (int k4 = 0; k4 < BK / 4; ++k4) {
            int a[8], w[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = *reinterpret_cast<const int*>(&As[buf][ty * 8 + i][k4 * 4]);
#pragma unroll
            for (int j = 0; j < 8; ++j) w[j] = Ws4[buf][k4][tx + j * 16];
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) part[i][j] = __dp4a(a[i], w[j], part[i][j]);
        }
        const float s = scale[(k0 / BK) & 7];   // one scale a 32-value block, as a quantized format has
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) facc[i][j] += (float) part[i][j] * s;
        if (!more) break;
        __syncthreads();
        buf ^= 1;
        *reinterpret_cast<int4*>(&As[buf][ar][ak]) = pa;
        { const int* const v = reinterpret_cast<const int*>(&pw); for (int g = 0; g < 4; ++g) Ws4[buf][ak / 4 + g][ar] = v[g]; }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = row0 + ty * 8 + i;
        if (r >= M) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = col0 + tx + j * 16;
            if (c < N) C[(size_t) r * N + c] = facc[i][j];
        }
    }
}

// ---- IQ1_S: does the expert format's DECODE survive the probe's tiling? ---------------------------------------------
// block_iq1_s = { half d; uint8 qs[32]; uint16 qh[8] } per 256 values. A 32-value sub-block is four grid lookups:
//   idx_l = qs32.byte[l] | ((qh >> 3*l) & 7) << 8     (l = 0..3, one uint64 each = 8 four-bit values)
// and the value is v = d * sc * (nibble + delta) with sc = 2*((qh>>12)&7)+1 and delta = +-(1 -+ IQ1S_DELTA).
// The dot sum(v*a) = d*sc * ( sum(nibble*a) + delta*sum(a) ), so the int8 tile carries the nibbles and the two
// corrections are one scale and one delta*suma per sub-block - the same shape as hc_i8 with a decode in the load.
// The grid is the real one, shared with the engine's ggml-common.h.
constexpr int IQ_S = 256;   // super-block
struct IqBlock { uint16_t d; uint8_t qs[32]; uint16_t qh[8]; };   // 50 bytes, 256 values

__global__ void __launch_bounds__(NT) gemm_kernel_iq1s(const int8_t* __restrict__ A, const float* __restrict__ Sa,
                                                       const IqBlock* __restrict__ W, float* __restrict__ C,
                                                       int M, int N, int K, const float* __restrict__ suma,
                                                       const unsigned long long* __restrict__ dgrid) {
    __shared__ __align__(16) int8_t As[2][BM][BK];
    __shared__ __align__(16) int8_t Ws[2][BN][BK];
    __shared__ float Wsc[2][BN], Wdl[2][BN];
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    const int nb = K / IQ_S;                      // super-blocks a row
    const int ns = K / BK;                        // 32-value sub-blocks a row

    // decode sub-block `blk` of column c into Ws[buf][?][0..31]; 8 threads a block (4 grid lookups each pair)
    auto decode = [&](int buf, int blk) {
        {
            const int ar = threadIdx.x / 2, ak = (threadIdx.x % 2) * 16;
            const int gr = row0 + ar;
            if (gr < M)
                *reinterpret_cast<int4*>(&As[buf][ar][ak]) =
                    *reinterpret_cast<const int4*>(&A[(size_t) gr * K + blk * BK + ak]);
            else
                *reinterpret_cast<int4*>(&As[buf][ar][ak]) = make_int4(0, 0, 0, 0);
        }
        // 128 columns x 4 lookups = 512 units for 256 threads: two units a thread
        for (int u = threadIdx.x; u < BN * 4; u += NT) {
            const int c = u >> 2, l = u & 3;
            const int col = col0 + c;
            if (col >= N) continue;
            const IqBlock& b = W[(size_t) col * nb + (blk / (IQ_S / BK))];
            const int sub = blk % (IQ_S / BK);            // which 32-value sub-block inside the 256
            // the block is 50 bytes with 2-byte alignment: a uint32 read of qs is misaligned when sub is odd
            const uint32_t qs32 = (uint32_t) b.qs[sub * 4] | ((uint32_t) b.qs[sub * 4 + 1] << 8) |
                                  ((uint32_t) b.qs[sub * 4 + 2] << 16) | ((uint32_t) b.qs[sub * 4 + 3] << 24);
            const uint16_t qh = b.qh[sub / 2];            // two sub-blocks a qh
            const int shift = 3 * (l + 4 * (sub & 1));
            const int idx = (int) ((qs32 >> (8 * l)) & 0xFF) | (((qh >> shift) & 7) << 8);
            const uint64_t g = dgrid[idx];
            for (int i = 0; i < 4; ++i) Ws[buf][c][l * 4 + i] = (int8_t) ((g >> (8 * i)) & 0xF);
            for (int i = 0; i < 4; ++i) Ws[buf][c][16 + l * 4 + i] = (int8_t) ((g >> (32 + 8 * i)) & 0xF);
            if (l == 0) {
                const uint16_t q = b.qh[sub / 2];
                const float d = __half2float(*reinterpret_cast<const __half*>(&b.d));
                Wsc[buf][c] = d * (float) (2 * ((q >> 12) & 7) + 1);
                Wdl[buf][c] = (q & 0x8000) ? -(1.0f + 0.125f) : -(1.0f - 0.125f);
            }
        }
    };
    decode(0, 0);
    __syncthreads();

    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
    int buf = 0;
    for (int blk = 0; blk < ns; ++blk) {
        const bool more = blk + 1 < ns;
        if (more) decode(buf ^ 1, blk + 1);           // the next tile decodes under this one's arithmetic
        int32_t part[8][8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) part[i][j] = 0;
#pragma unroll
        for (int k4 = 0; k4 < BK / 4; ++k4) {
            int a[8], w[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = *reinterpret_cast<const int*>(&As[buf][ty * 8 + i][k4 * 4]);
#pragma unroll
            for (int j = 0; j < 8; ++j) w[j] = *reinterpret_cast<const int*>(&Ws[buf][tx + j * 16][k4 * 4]);
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) part[i][j] = __dp4a(a[i], w[j], part[i][j]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float su = suma[(size_t) (row0 + ty * 8 + i) * ns + blk];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float s = Wsc[buf][tx + j * 16];
                acc[i][j] += s * ((float) part[i][j] + Wdl[buf][tx + j * 16] * su);
            }
        }
        // A tile is loaded once for the whole layer (it does not change per block): keep it resident.
        if (more) {
            __syncthreads();
            buf ^= 1;
            __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = row0 + ty * 8 + i;
        if (r >= M) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = col0 + tx + j * 16;
            if (c < N) C[(size_t) r * N + c] = acc[i][j];
        }
    }
}

// ---- Q4_K: the dense format's own structure ----------------------------------------------------------------------
// block_q4_K = { half d; half dmin; uint8 scales[12]; uint8 qs[128] } per 256 values: 8 sub-blocks of 32, each with a
// 6-bit scale and a 6-bit min, and value = d*sc*q - dmin*m. The dot folds to
//   sum(v*a) = d*sc * sum(q*a) - dmin*m * sum(a)
// so the tile carries the nibbles and each 32-value block costs two scale multiplies plus the delta correction - the
// structure that makes a per-32 format slower than raw int8, and the number this measures.
struct Q4Block { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; };   // 144 bytes, 256 values

__device__ __forceinline__ void q4k_scale_min(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__global__ void __launch_bounds__(NT) gemm_kernel_q4k(const int8_t* __restrict__ A, const Q4Block* __restrict__ W,
                                                      float* __restrict__ C, int M, int N, int K,
                                                      const float* __restrict__ suma) {
    __shared__ __align__(16) int8_t As[2][BM][BK];
    __shared__ __align__(16) int8_t Ws[2][BN][BK];
    __shared__ float Wsc[2][BN], Wmn[2][BN];
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    const int nb = K / 256, ns = K / BK;

    auto stage = [&](int buf, int blk) {
        {
            const int ar = threadIdx.x / 2, ak = (threadIdx.x % 2) * 16;
            const int gr = row0 + ar;
            if (gr < M)
                *reinterpret_cast<int4*>(&As[buf][ar][ak]) = *reinterpret_cast<const int4*>(&A[(size_t) gr * K + blk * BK + ak]);
            else
                *reinterpret_cast<int4*>(&As[buf][ar][ak]) = make_int4(0, 0, 0, 0);
        }
        for (int u = threadIdx.x; u < BN; u += NT) {   // a thread a column: one sub-block of 32 values
            const int col = col0 + u;
            if (col >= N) continue;
            const Q4Block& b = W[(size_t) col * nb + (blk / 8)];
            const int j = blk & 7;
            const uint8_t* q = b.qs + (j >> 1) * 32;
            const int shift = (j & 1) ? 4 : 0;
            int sc = 0, mn = 0;
            q4k_scale_min(j, b.scales, sc, mn);
            const float d = __half2float(*reinterpret_cast<const __half*>(&b.d));
            const float dm = __half2float(*reinterpret_cast<const __half*>(&b.dmin));
            Wsc[buf][u] = d * (float) sc;
            Wmn[buf][u] = dm * (float) mn;
            for (int l = 0; l < 32; l += 4) {
                int packed = 0;
                for (int t = 0; t < 4; ++t) packed |= (int) ((q[l + t] >> shift) & 0xF) << (8 * t);
                *reinterpret_cast<int*>(&Ws[buf][u][l]) = packed;
            }
        }
    };
    stage(0, 0);
    __syncthreads();

    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
    int buf = 0;
    for (int blk = 0; blk < ns; ++blk) {
        const bool more = blk + 1 < ns;
        if (more) stage(buf ^ 1, blk + 1);
        int32_t part[8][8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) part[i][j] = 0;
#pragma unroll
        for (int k4 = 0; k4 < BK / 4; ++k4) {
            int a[8], w[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = *reinterpret_cast<const int*>(&As[buf][ty * 8 + i][k4 * 4]);
#pragma unroll
            for (int j = 0; j < 8; ++j) w[j] = *reinterpret_cast<const int*>(&Ws[buf][tx + j * 16][k4 * 4]);
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) part[i][j] = __dp4a(a[i], w[j], part[i][j]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float su = suma[(size_t) (row0 + ty * 8 + i) * ns + blk];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[i][j] += Wsc[buf][tx + j * 16] * (float) part[i][j] - Wmn[buf][tx + j * 16] * su;
        }
        if (more) {
            __syncthreads();
            buf ^= 1;
            __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = row0 + ty * 8 + i;
        if (r >= M) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = col0 + tx + j * 16;
            if (c < N) C[(size_t) r * N + c] = acc[i][j];
        }
    }
}

int main(int argc, char** argv) {
    int M = 2300, N = 8192, K = 2048;
    bool check = false;
    int pos = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--check") == 0) { check = true; continue; }
        const int v = std::atoi(argv[i]);
        if (v > 0) { if (pos == 0) M = v; else if (pos == 1) N = v; else if (pos == 2) K = v; ++pos; }
    }

    int dev = 0, sms = 0, clk_khz = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("device %s, %d SMs, %d MHz max clock, dp4a capable: %d\n", prop.name, sms, clk_khz / 1000,
                prop.major >= 6 && (prop.major > 6 || prop.minor >= 1));

    const double lanes = (double) sms * 128.0;   // 128 lanes an SM on this generation
    {
        const int iters = 20000, blocks = sms * 8;
        int* out = nullptr;
        CK(cudaMalloc(&out, 256 * sizeof(int)));
        peak_kernel<<<blocks, 256>>>(iters, out);
        CK(cudaDeviceSynchronize());
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 3; ++r) peak_kernel<<<blocks, 256>>>(iters, out);
        CK(cudaDeviceSynchronize());
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 3.0;
        const double macs = (double) blocks * 256.0 * iters * 8.0 * 4.0;   // 8 dp4a an iteration, 4 MAC each
        std::printf("peak   : %.2f TMAC/s over %d blocks x 256 threads (%.1f %% of %.2f TMAC/s at %d MHz)\n",
                    macs / s / 1e12, blocks, 100.0 * (macs / s / 1e12) / (lanes * 4.0 * clk_khz * 1e3 / 1e12),
                    lanes * 4.0 * clk_khz * 1e3 / 1e12, clk_khz / 1000);
        cudaFree(out);
    }

    {
        int8_t *A = nullptr, *W = nullptr;
        int32_t* C = nullptr;
        CK(cudaMalloc(&A, (size_t) M * K));
        CK(cudaMalloc(&W, (size_t) N * K));
        CK(cudaMalloc(&C, (size_t) M * N * sizeof(int32_t)));
        std::mt19937 rng(1234);
        std::uniform_int_distribution<int> d(-127, 127);
        std::vector<int8_t> ha((size_t) M * K), hw((size_t) N * K);
        for (auto& v : ha) v = (int8_t) d(rng);
        for (auto& v : hw) v = (int8_t) (d(rng) >> 1);   // weights a little smaller, as in a quant
        CK(cudaMemcpy(A, ha.data(), ha.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(W, hw.data(), hw.size(), cudaMemcpyHostToDevice));

        const dim3 grid((unsigned) ((N + BN - 1) / BN), (unsigned) ((M + BM - 1) / BM));
        gemm_kernel<<<grid, NT>>>(A, W, C, M, N, K);
        CK(cudaDeviceSynchronize());
        const auto t0 = std::chrono::steady_clock::now();
        const int reps = 3;
        for (int r = 0; r < reps; ++r) gemm_kernel<<<grid, NT>>>(A, W, C, M, N, K);
        CK(cudaDeviceSynchronize());
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
        const double macs = (double) M * N * K;
        std::printf("gemm   : %d x %d x %d, %.2f ms, %.2f TMAC/s (%.1f %% of the peak above)\n", M, N, K, s * 1e3,
                    macs / s / 1e12, 100.0 * (macs / s) / (lanes * 4.0 * clk_khz * 1e3));

        {
            float* Cf = nullptr;
            CK(cudaMalloc(&Cf, (size_t) M * N * sizeof(float)));
            float hscale[8] = {0.5f, 0.25f, 0.125f, 0.0625f, 0.5f, 0.25f, 0.125f, 0.0625f};
            float* dsc = nullptr;
            CK(cudaMalloc(&dsc, sizeof(hscale)));
            CK(cudaMemcpy(dsc, hscale, sizeof(hscale), cudaMemcpyHostToDevice));
            gemm_kernel_scaled<<<grid, NT>>>(A, W, Cf, M, N, K, dsc);
            CK(cudaDeviceSynchronize());
            const auto t1 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) gemm_kernel_scaled<<<grid, NT>>>(A, W, Cf, M, N, K, dsc);
            CK(cudaDeviceSynchronize());
            const double s2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() / reps;
            std::printf("scaled : %d x %d x %d, %.2f ms, %.2f TMAC/s (%.1f %% of the peak above)\n", M, N, K, s2 * 1e3,
                        macs / s2 / 1e12, 100.0 * (macs / s2) / (lanes * 4.0 * clk_khz * 1e3));
            cudaFree(Cf);
            cudaFree(dsc);
        }

        if (std::getenv("DP4A_Q4K") != nullptr) {
            const int ns = K / 32;
            Q4Block* Wq = nullptr;
            float* suma = nullptr;
            CK(cudaMalloc(&Wq, (size_t) N * (K / 256) * sizeof(Q4Block)));
            CK(cudaMalloc(&suma, (size_t) M * ns * sizeof(float)));
            {
                std::vector<Q4Block> hwq((size_t) N * (K / 256));
                for (auto& b : hwq) {
                    const __half d = __float2half(0.002f + 0.0005f * (float) (rng() % 100));
                    const __half dm = __float2half(0.001f + 0.0005f * (float) (rng() % 100));
                    std::memcpy(&b.d, &d, 2);
                    std::memcpy(&b.dmin, &dm, 2);
                    for (int i = 0; i < 12; ++i) b.scales[i] = (uint8_t) (rng() & 0xFF);
                    for (int i = 0; i < 128; ++i) b.qs[i] = (uint8_t) (rng() & 0xFF);
                }
                std::vector<float> hs((size_t) M * ns);
                for (auto& v : hs) v = (float) (int) (rng() % 2000) - 1000.0f;
                CK(cudaMemcpy(Wq, hwq.data(), hwq.size() * sizeof(Q4Block), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(suma, hs.data(), hs.size() * sizeof(float), cudaMemcpyHostToDevice));
            }
            float* Cq = nullptr;
            CK(cudaMalloc(&Cq, (size_t) M * N * sizeof(float)));
            gemm_kernel_q4k<<<grid, NT>>>(A, Wq, Cq, M, N, K, suma);
            CK(cudaDeviceSynchronize());
            const auto t3 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) gemm_kernel_q4k<<<grid, NT>>>(A, Wq, Cq, M, N, K, suma);
            CK(cudaDeviceSynchronize());
            const double s4 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t3).count() / reps;
            std::printf("q4k    : %d x %d x %d, %.2f ms, %.2f TMAC/s (%.1f %% of the peak above)\n", M, N, K, s4 * 1e3,
                        macs / s4 / 1e12, 100.0 * (macs / s4) / (lanes * 4.0 * clk_khz * 1e3));
            cudaFree(Wq);
            cudaFree(suma);
            cudaFree(Cq);
        }

        if (std::getenv("DP4A_IQ1S") != nullptr) {
            const int ns = K / 32;
            IqBlock* Wq = nullptr;
            float* suma = nullptr;
            unsigned long long* dgrid = nullptr;
            CK(cudaMalloc(&Wq, (size_t) N * (K / IQ_S) * sizeof(IqBlock)));
            CK(cudaMalloc(&suma, (size_t) M * ns * sizeof(float)));
            CK(cudaMalloc(&dgrid, 2048 * sizeof(unsigned long long)));
            {
                std::vector<IqBlock> hwq((size_t) N * (K / IQ_S));
                for (auto& b : hwq) {
                    uint16_t d = 0;
                    const float df = 0.001f + 0.001f * (float) (rng() % 100);
                    __half hd = __float2half(df);
                    std::memcpy(&d, &hd, 2);
                    b.d = d;
                    for (int i = 0; i < 32; ++i) b.qs[i] = (uint8_t) (rng() & 0xFF);
                    for (int i = 0; i < 8; ++i) b.qh[i] = (uint16_t) (rng() & 0xFFFF);
                }
                std::vector<float> hs((size_t) M * ns);
                for (auto& v : hs) v = (float) (int) (rng() % 2000) - 1000.0f;
                std::vector<unsigned long long> hg(2048);
                for (auto& v : hg) v = ((unsigned long long) rng() << 32) ^ rng();
                CK(cudaMemcpy(Wq, hwq.data(), hwq.size() * sizeof(IqBlock), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(suma, hs.data(), hs.size() * sizeof(float), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dgrid, hg.data(), hg.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));
            }
            float* Ciq = nullptr;
            CK(cudaMalloc(&Ciq, (size_t) M * N * sizeof(float)));
            gemm_kernel_iq1s<<<grid, NT>>>(A, nullptr, Wq, Ciq, M, N, K, suma, dgrid);
            CK(cudaDeviceSynchronize());
            const auto t2 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) gemm_kernel_iq1s<<<grid, NT>>>(A, nullptr, Wq, Ciq, M, N, K, suma, dgrid);
            CK(cudaDeviceSynchronize());
            const double s3 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count() / reps;
            std::printf("iq1s   : %d x %d x %d, %.2f ms, %.2f TMAC/s (%.1f %% of the peak above)\n", M, N, K, s3 * 1e3,
                        macs / s3 / 1e12, 100.0 * (macs / s3) / (lanes * 4.0 * clk_khz * 1e3));
            cudaFree(Wq);
            cudaFree(suma);
            cudaFree(dgrid);
            cudaFree(Ciq);
        }

        if (check) {
            std::vector<int32_t> hc((size_t) M * N);
            CK(cudaMemcpy(hc.data(), C, hc.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            long long bad = 0;
            for (int t = 0; t < 8; ++t) {
                const int m = (int) ((long long) t * (M - 1) / 7), n = (int) ((long long) t * (N - 1) / 7);
                int32_t ref = 0;
                for (int k = 0; k < K; ++k) ref += (int32_t) ha[(size_t) m * K + k] * (int32_t) hw[(size_t) n * K + k];
                if (ref != hc[(size_t) m * N + n]) {
                    ++bad;
                    std::printf("  check (%d,%d): kernel %d reference %d\n", m, n, hc[(size_t) m * N + n], ref);
                }
            }
            std::printf("check  : %s\n", bad == 0 ? "8 sampled outputs exact" : "MISMATCH");
        }
        cudaFree(A);
        cudaFree(W);
        cudaFree(C);
    }
    return 0;
}
