#!/bin/bash
# arm.sh ARM OUT LEVELS: fresh server, one cold and one warm call, then each concurrency of LEVELS (as in "1 2 3 4") until one has more late units than LATE_LIMIT, by default the target of 0.01.
# Needs CKPT, MODEL (its Hugging Face name), FDB (folder with the four v1.5 subsets), FDB_REVISION, PORT, SESSIONS, PAIRS (per subset) and CUDA_VISIBLE_DEVICES.
set -euo pipefail
cd "$(dirname "$0")/.."
ARM=$1 OUT=$2 LEVELS=$3; mkdir "$OUT"
REV=$(git rev-parse HEAD) URL=ws://127.0.0.1:$PORT/v1/realtime
COMMON=(--url "$URL" --profile personaplex --server-revision "$REV" --model "$MODEL")
START=$(date +%s)
setsid p44/serve.sh "$ARM" "$OUT/server.log" & SERVER=$!; echo "$SERVER" > "$OUT/server.pid"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,clocks.sm,temperature.gpu --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" -lms 200 > "$OUT/gpu.csv" & MONITOR=$!
stop() {  # only the server with its workers, which setsid put into a group of their own, and the monitor
  kill -- "-$SERVER" 2>/dev/null || true; kill "$MONITOR" 2>/dev/null || true; wait 2>/dev/null || true
  for _ in $(seq 30); do kill -0 -- "-$SERVER" 2>/dev/null || return 0; sleep 1; done
  echo "$ARM: processes of group $SERVER are still alive"
}
trap stop EXIT
until curl -sf "http://127.0.0.1:$PORT/v1/realtime/capabilities" > "$OUT/capabilities.json"; do
  kill -0 "$SERVER" || { echo "$ARM: the server ended"; tail -30 "$OUT/server.log"; exit 1; }; sleep 2; done
echo "$ARM ready after $(($(date +%s) - START)) s"
for call in cold warm; do
  python -m benchmarks.eval.benchmark_duplex "${COMMON[@]}" --audio "$FDB/user_backchannel/1/input.wav" --timeout 120 --output "$OUT/$call"; done
for level in $LEVELS; do
  python -m benchmarks.eval.benchmark_duplex_serving sweep --dataset v1.5 --concurrency "$level" --output "$OUT/c$level" -- \
    "${COMMON[@]}" --dataset-root "$FDB" --dataset-revision "$FDB_REVISION" --max-per-subset "$PAIRS" --timeout "${TIMEOUT:-600}"
  python - "$OUT/c$level/serving.json" "${LATE_LIMIT:-0.01}" <<'P' || break
import json, sys
level = json.load(open(sys.argv[1]))["levels"][0]
print(level["concurrency"], "miss", level["unit_miss_rate"], "lag", level["unit_lag_s"], "failed", level["sessions_failed"])
sys.exit(level["unit_miss_rate"] > float(sys.argv[2]))
P
done
grep -i "attention.backend\|quantiz\|kv.cache.dtype\|max_total_num_tokens\|KV Cache is allocated\|Load weight end\|FP8\|scal" "$OUT/server.log" | cut -c1-400 | sort -u | head -40 || true
