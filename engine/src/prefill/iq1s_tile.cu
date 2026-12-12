// src/prefill/iq1s_tile.cu - the sm_61 IQ1_S gate/up path built on src/prefill/iq1s.cu's verified kernels
// (dequant bit-exact against ggml's dequantize_row_iq1_s; dot within 1e-5 of vec_dot_iq1_s_q8_1).
#include "strata/kernels/iq1s_tile.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdlib>

#include "strata/qwen4/iq1s.hpp"

namespace strata::kernels {
namespace {
using namespace strata::qwen4::iq1s;

bool tile_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_IQ1S_TILE");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

template <class T>
T* grow(T*& p, size_t& cap, size_t n) {
    if (cap < n) {
        if (p) cudaFree(p);
        p = nullptr;
        cudaMalloc((void**) &p, n * sizeof(T));
        cap = p ? n : 0;
    }
    return p;
}

float* g_xf = nullptr;
size_t g_xf_cap = 0;
int8_t* g_aq = nullptr;
size_t g_aq_cap = 0;
act_block* g_ads = nullptr;
size_t g_ads_cap = 0;
float* g_out = nullptr;
size_t g_out_cap = 0;

__global__ void f16_to_f32_k(const uint16_t* __restrict__ x, float* __restrict__ y, long n) {
    const long i = blockIdx.x * (long) blockDim.x + threadIdx.x;
    if (i < n) y[i] = __half2float(__ushort_as_half(x[i]));
}
// gate rows [0, nff) and up rows [nff, 2*nff) of the tile's row-major [row][token] output -> hh[token][row]
__global__ void swiglu_k(const float* __restrict__ gu, uint16_t* __restrict__ hh, long ntok, long nff) {
    const long i = blockIdx.x * (long) blockDim.x + threadIdx.x;
    if (i >= ntok * nff) return;
    const long t = i / nff, r = i % nff;
    const float g = gu[r * ntok + t];
    const float u = gu[(r + nff) * ntok + t];
    const float s = g / (1.0f + expf(-g));
    hh[i] = __half_as_ushort(__float2half(s * u));
}
}  // namespace

bool iq1s_tile_wanted(int gu_type) noexcept { return tile_on() && gu_type == 19; }

void iq1s_gate_up_tile(const void* blob, int64_t up_off, const uint16_t* xs, int64_t ntok, uint16_t* hh,
                       int64_t n_embd, int64_t n_ff, void* stream) noexcept {
    (void) up_off;   // gate and up are contiguous in the blob: rows [0, 2*n_ff) are exactly the gate/up matrix
    cudaStream_t st = (cudaStream_t) stream;
    const int J = ntok >= 16 ? 64 : 8;
    const long n1 = (long) (ntok * n_embd), n2 = (long) (ntok * n_ff);
    const unsigned b1 = (unsigned) ((n1 + 255) / 256), b2 = (unsigned) ((n2 + 255) / 256);

    float* xf = grow(g_xf, g_xf_cap, (size_t) n1);
    f16_to_f32_k<<<b1, 256, 0, st>>>(xs, xf, n1);
    int8_t* aq = grow(g_aq, g_aq_cap, (size_t) n1);
    act_block* ads = grow(g_ads, g_ads_cap, (size_t) (ntok * (n_embd / 32)));
    quantize_act(xf, aq, ads, ntok, n_embd, st);
    float* out = grow(g_out, g_out_cap, (size_t) (2 * n_ff * ntok));
    prefill((const block*) blob, aq, ads, out, (int) (2 * n_ff), (int) (n_embd / 256), (int) ntok, J, st);
    swiglu_k<<<b2, 256, 0, st>>>(out, hh, ntok, n_ff);
}
}  // namespace strata::kernels
