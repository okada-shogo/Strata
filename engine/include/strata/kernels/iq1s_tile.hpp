#pragma once
// sm_61 (Pascal) expert gate/up path for IQ1_S experts on the dp4a prefill tile (strata/qwen4/iq1s.hpp),
// instead of dequantising gate/up to fp16 and running a cuBLAS GEMM.
//
// The UD-IQ1_S build stores routed experts as IQ1_S gate/up (ggml type 19) and IQ2_XXS down (type 16), so only
// the gate/up half has a tile here; the down projection stays on the engine's dequantise + GEMM path.
#include <cstdint>

namespace strata::kernels {

/// True when this gate/up type is IQ1_S and STRATA_IQ1S_TILE=1 asked for the tile.
bool iq1s_tile_wanted(int gu_type) noexcept;

/// gate/up (tile rows [0, n_ff) gate, [n_ff, 2*n_ff) up) then SwiGLU into hh[t*n_ff + r] (fp16).
/// blob: the expert's [gate|up|down] blocks; gate starts at 0, up at up_off bytes.
void iq1s_gate_up_tile(const void* blob, int64_t up_off, const uint16_t* xs, int64_t ntok, uint16_t* hh,
                       int64_t n_embd, int64_t n_ff, void* stream) noexcept;

}  // namespace strata::kernels
