// engine/src/prefill/mmq-instance-iq1_s.cu - mul_mat_q_case<GGML_TYPE_IQ1_S>, the TU llama.cpp's mmq.cuh declares
// (extern DECL_MMQ_CASE(GGML_TYPE_IQ1_S)) but that v0.2.15 did not ship, and that its supported() therefore never listed.
// The pascal dp4a config table already carries the IQ1_S tiles (J = 8/16/32/64), so this is all UD-IQ1_S needs to run
// its expert gate/up product through dp4a on sm_61 instead of the dequantize + FP16 GEMM path.
#include "mmq.cuh"

DECL_MMQ_CASE(GGML_TYPE_IQ1_S);
