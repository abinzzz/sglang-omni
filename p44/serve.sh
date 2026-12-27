#!/bin/bash
# serve.sh ARM LOG: one PersonaPlex session server in the precision ARM on the visible GPU. CKPT, PORT and SESSIONS come from the environment.
# Every arm gets the same number of KV positions, so that peak memory shows what FP8 saves.
set -euo pipefail
ARM=$1 LOG=$2
case $ARM in
  bf16)            FLAGS=() ;;
  bf16-flashinfer) FLAGS=(--lm.engine.attention_backend flashinfer) ;;  # the backend that an FP8 cache selects by itself on SM89
  weights)         FLAGS=(--lm.engine.quantization fp8) ;;
  kv)              FLAGS=(--lm.engine.kv_cache_dtype fp8_e4m3) ;;
  both)            FLAGS=(--lm.engine.quantization fp8 --lm.engine.kv_cache_dtype fp8_e4m3) ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac
OMP_NUM_THREADS=8 exec python -m sglang_omni.cli serve --model-path "$CKPT" --variant session --enable-realtime \
  --port "$PORT" --max_sessions "$SESSIONS" --sampling.seed 7 \
  --lm.engine.mem_fraction_static 0.7 --lm.engine.max_total_tokens "$((4096 * (SESSIONS + 1)))" "${FLAGS[@]}" > "$LOG" 2>&1
