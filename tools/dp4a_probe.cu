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

// Tiled int8 GEMM, 128x128 tile, 256 threads, 8x8 a thread, double buffered through registers: the next k-step's
// global loads are issued before the current one is computed, so the latency is covered by arithmetic.
constexpr int BM = 128, BN = 128, BK = 32, NT = 256;
__global__ void __launch_bounds__(NT) gemm_kernel(const int8_t* __restrict__ A, const int8_t* __restrict__ W,
                                                 int32_t* __restrict__ C, int M, int N, int K) {
    __shared__ __align__(16) int8_t As[2][BM][BK];
    __shared__ __align__(16) int8_t Ws[2][BN][BK];
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;   // 16 x 16 threads, 8 x 8 outputs each
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;

    // one 16-byte chunk a thread: A is 128 rows x 32 B = 256 chunks, W the same
    const int ar = threadIdx.x / 2, ak = (threadIdx.x % 2) * 16;
    const int gr = row0 + ar, gc = col0 + ar;

    int4 pa, pw;
    if (gr < M) pa = *reinterpret_cast<const int4*>(&A[(size_t) gr * K + ak]);
    else pa = make_int4(0, 0, 0, 0);
    if (gc < N) pw = *reinterpret_cast<const int4*>(&W[(size_t) gc * K + ak]);
    else pw = make_int4(0, 0, 0, 0);
    *reinterpret_cast<int4*>(&As[0][ar][ak]) = pa;
    *reinterpret_cast<int4*>(&Ws[0][ar][ak]) = pw;

    int32_t acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;
    __syncthreads();

    int buf = 0;
    for (int k0 = 0; k0 + BK < K + BK; k0 += BK) {
        const bool more = k0 + BK < K;
        if (more) {   // issue the next tile's loads; they land while this step computes
            const size_t off = (size_t) gr * K + k0 + BK + ak;
            pa = gr < M ? *reinterpret_cast<const int4*>(&A[off]) : make_int4(0, 0, 0, 0);
            const size_t woff = (size_t) gc * K + k0 + BK + ak;
            pw = gc < N ? *reinterpret_cast<const int4*>(&W[woff]) : make_int4(0, 0, 0, 0);
        }
#pragma unroll
        for (int kb = 0; kb < BK; kb += 4) {
            int a[8], w[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = *reinterpret_cast<const int*>(&As[buf][ty * 8 + i][kb]);
#pragma unroll
            for (int j = 0; j < 8; ++j) w[j] = *reinterpret_cast<const int*>(&Ws[buf][tx * 8 + j][kb]);
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = __dp4a(a[i], w[j], acc[i][j]);
        }
        if (!more) break;
        __syncthreads();
        buf ^= 1;
        *reinterpret_cast<int4*>(&As[buf][ar][ak]) = pa;
        *reinterpret_cast<int4*>(&Ws[buf][ar][ak]) = pw;
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = row0 + ty * 8 + i;
        if (r >= M) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = col0 + tx * 8 + j;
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
