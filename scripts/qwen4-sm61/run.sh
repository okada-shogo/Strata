#!/bin/bash
# Qwen4-35B-A3B IQ1_S on the GTX 1080 (sm_61): engine + native IQ pack.
# See README.md in this directory for the build and conversion steps.
set -u
B=${B:-$HOME/strata-src/build-sm61g/strata}
PACK=${PACK:-$HOME/pack-iq1s}
TRUNK=${TRUNK:-$HOME/qwen4-iq1s-trunk40.gguf}
PLE=${PLE:-$HOME/bench/models/qwen4-iq1s/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf}
PROFILE=${PROFILE:-$HOME/expert-profile.bin}
TOKENS=${TOKENS:-$HOME/bench/ab-gdn/ids767.txt}

cd "$HOME"
export CUDA_DEVICE_ORDER=PCI_BUS_ID STRATA_NO_ARENA_THP=1
# The grouped quantized expert kernels: on sm_61 they beat the dequantise-to-fp16 path for wide groups.
export STRATA_PF_FEWROWS=1
# The dense projections (gdn qkv/gate, qsa proj, ssm_out) are Q4_K in a UD pack: dp4a MMQ instead of
# dequantise-to-FP16 + cuBLAS.  Measured 2300 tok, chunk 8192: 658 -> 817 tok/s, same output ids.
export STRATA_DENSE_MMQ=1 STRATA_MMQ_KQ=1
# The sm_6x prompt attention on an fp16 KV cache (qsa_pattn_f16.cu): bit-identical to the decode kernel
# (host-check max |diff| 0), 314 -> 239 ms. Measured 836-841 tok/s at 2300 tokens.
export STRATA_PATTN_SM60=1
# The hyper-connection inject as a purpose-built bf16 GEMV (Gemm::hc_inject): cuBLAS runs that N=4 product at
# 17 GB/s; the kernel does 90 -> 44 ms with the same output ids.
export STRATA_HC_INJECT_KERNEL=1
# The tiled NT GEMM for the down projection (Gemm::hc_down, 128x64 tile, 8x4 a thread, BF16x2 folded in
# smem so the inner loop is one FMA): 184 -> 157 ms, ids identical.
export STRATA_HC_DOWN_KERNEL=1
# Resident experts in GPUOS readiness-tier + row-count order, so each MMQ group's rows are contiguous: gate/up
# 531 -> 489 ms, down 260 -> 237 ms, prefill 849-853 -> 858-863, ids identical.
export STRATA_MMQ_TIER_SORT=1
# Shotgun A/B winners (2 runs each, ids identical): fusing the MoE combine with the hyper-connection write
# takes combine 36-40 ms -> 5 and hc write 109 -> 100; the four small ones add ~3 more.
export STRATA_PF_FUSE_COMBINE_WRITE=1
export STRATA_PREFILL_ISSUER=0
export STRATA_PREFILL_COPY_EVENT_EVERY=4
export STRATA_PF_SG_DOT=1
export STRATA_PLE_COMPACT=1

# STRATA_HC_REQ8 + STRATA_HC_I8: the hyper-connection projections are kept as int8 codes with one fp32 scale per 32
# values (REQ8) and consumed by a dp4a GEMM on int8 activations (I8) instead of being expanded to bf16 for an FP32
# product. Same batch: base 900.11/896.11, REQ8 alone 887.76 (the expand path is slower than the fp32 kernel it
# displaces), REQ8+I8 928.24/927.42 with ids identical - hc read: down+silu 157 -> 121, hc read: up 118 -> 76 ms.
export STRATA_HC_REQ8=1
export STRATA_HC_I8=1

# --kv int8 (KV=int8, the default here): prompt attention 241 -> 184 ms and prefill 877.51/874.14 ->
# 894.82/898.25 tok/s with the SAME output ids (653 357 22 22 15 16401); decode 65.48 -> 66.37/66.59. It is a
# narrower KV cache, so a quality-sensitive run should check KL rather than only the ids; --kv fp16 is the
# numerically exact path. --kv q4_0 measured WORSE (842.55 tok/s, attention 320 ms).
# A native (IQ) pack is refused unless --native, --spec >= 2, --expert-profile and --prefill are given.
exec "$B" --pack "$PACK" \
  --native "$TRUNK" --native-dense-gguf "$TRUNK" --ple-gguf "$PLE" \
  --expert-profile "$PROFILE" --spec "${SPEC:-2}" --expert-cache auto \
  --prefill "${CHUNK:-8192}" --max-context "${CTX:-8192}" --kv "${KV:-int8}" \
  --vram-reserve-mib 512 \
  --tokens-file "$TOKENS" --max-new "${N:-64}" "$@"
