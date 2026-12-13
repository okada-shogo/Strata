// engine/src/prefill/mmq_link_shim.cu - the symbols v0.2.15's MMQ launcher (src/prefill/moe_mmq.cu) needs that the
// current tree does not carry.
//
// Two groups:
//  1. four ggml type helpers. The current tree vendors ggml 0.24.0 warning-free but links no ggml library, and its own
//     strata::quant table is the same GGUF type table (id -> name, block size, bytes per block), so it answers them.
//  2. the NVFP4 MMQ entry points. FP4 MMA exists only on Blackwell (sm_120a), where v0.2.15 built them in their own
//     target. On every other arch they must report unavailable so the prompt plan never picks them.
#include "common.cuh"
#include "mmq.cuh"

#include "strata/quant/types.hpp"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>

extern "C" int64_t ggml_blck_size(enum ggml_type type) {
    const strata::quant::TypeInfo* i = strata::quant::type_info((int) type);
    return i ? (int64_t) i->blck : 0;
}

extern "C" size_t ggml_type_size(enum ggml_type type) {
    const strata::quant::TypeInfo* i = strata::quant::type_info((int) type);
    return i ? i->bytes : 0;
}

extern "C" const char* ggml_type_name(enum ggml_type type) {
    const strata::quant::TypeInfo* i = strata::quant::type_info((int) type);
    return i ? i->name : "unknown";
}

extern "C" void ggml_abort(const char* file, int line, const char* fmt, ...) {
    std::fprintf(stderr, "ggml_abort: %s:%d: ", file, line);
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fputc('\n', stderr);
    std::fflush(stderr);
    std::abort();
}

namespace strata::prefill::mmq {
namespace {
[[noreturn]] void nvfp4_absent(const char* what) {
    std::fprintf(stderr,
                 "strata: internal error: %s was reached on an architecture without FP4 MMA (NVFP4 MMQ is Blackwell only)\n",
                 what);
    std::fflush(stderr);
    std::abort();
}
}  // namespace

bool w4a4_available() { return false; }

void run_nvfp4_w4a4(ggml_backend_cuda_context&, const mmq_args&, cudaStream_t) { nvfp4_absent("run_nvfp4_w4a4"); }

void run_nvfp4_w4a8(ggml_backend_cuda_context&, const mmq_args&, cudaStream_t) { nvfp4_absent("run_nvfp4_w4a8"); }

void quantize_nvfp4_w4a4(const float*, const int32_t*, void*, float*, bool, int64_t, int64_t, int64_t, int64_t,
                         cudaStream_t) {
    nvfp4_absent("quantize_nvfp4_w4a4");
}
}  // namespace strata::prefill::mmq
