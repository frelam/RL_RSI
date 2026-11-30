#!/usr/bin/env bash
# Serve one HF checkpoint on :8300, score the fixed val set through the real
# agent loop (passk_filter at k rollouts/prompt), then stop the server.
#
# This is the RSI benchmark command: RSI treats the endpoint as external
# (infer.launch.enabled=false) and this script owns the whole serve lifecycle,
# including the HBM handover that a bare `terminate` would leak.
#
# usage: rsi_eval_val.sh <hf dir> <out root> <k> <val parquet> <tag>
#
# Environment:
#   VERL_REPO         the verl checkout            (required)
#   AGENTIC_DATA_DIR  dir with serve_checkpoint.sh and passk_filter.py
#                     (default: the parent of this script's directory)
#   RSI_PYTHON        interpreter                  (default: python3)
set -uo pipefail

HF=${1:?usage: rsi_eval_val.sh <hf dir> <out root> <k> <val parquet> <tag>}
ROOT=${2:?usage: rsi_eval_val.sh <hf dir> <out root> <k> <val parquet> <tag>}
K=${3:-2}
VAL=${4:?val parquet is required}
TAG=${5:-eval}
REPO=${VERL_REPO:?set VERL_REPO to the verl checkout}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# serve_checkpoint.sh and passk_filter.py live one level up, in agentic_data/.
AGENTIC_DATA=${AGENTIC_DATA_DIR:-$(cd "$HERE/.." && pwd)}
PY=${RSI_PYTHON:-python3}
PORT=${PORT:-8300}
# Do not read $NAME: the shell environment already carries a NAME used by other
# tooling, and serve_checkpoint.sh would silently serve under that id.
SERVED=${RSI_SERVED_NAME:-rsi_eval}

# One directory per checkpoint: progress.jsonl can then be resumed after a
# crash without ever mixing two policies' rollouts.
OUT=$ROOT/$TAG
LOG=$OUT/serve.log
mkdir -p "$OUT"
if [ -f "$OUT/scores.jsonl" ]; then
  echo "[rsi-eval] already scored: $OUT/scores.jsonl"
  exit 0
fi

hbm_busy() {
  npu-smi info 2>/dev/null | grep -oE '[0-9]+[ ]*/[ ]*65536' \
    | awk -F/ '{gsub(/ /,"",$1); if ($1+0 > 8000) c++} END {print c+0}'
}

stop_server() {
  pkill -f "[v]llm serve" 2>/dev/null || true
  for _ in $(seq 1 40); do
    [ "$(hbm_busy)" -eq 0 ] && return 0
    sleep 15
  done
  echo "[rsi-eval] WARNING: HBM still held after 600s" >&2
}
trap 'stop_server' EXIT
trap 'stop_server; exit 143' INT TERM

echo "[rsi-eval] $(date '+%F %T') scoring $HF (k=$K) on $VAL"
stop_server

PORT=$PORT LOG=$LOG GPU_MEM=${GPU_MEM:-0.9} MAX_SEQS=${MAX_SEQS:-64} \
  bash "$AGENTIC_DATA/serve_checkpoint.sh" "$HF" "$SERVED" &
SERVER_PID=$!

ready=0
for _ in $(seq 1 440); do
  if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then ready=1; break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then break; fi
  sleep 15
done
if [ "$ready" != "1" ]; then
  echo "[rsi-eval] ERROR: server did not become ready; last log lines:" >&2
  tail -40 "$LOG" >&2 || true
  exit 1
fi
echo "[rsi-eval] server ready $(date '+%F %T')"

cd "$REPO"
# RSI_DUMP_ROLLOUTS=1 keeps the rollout text (prompt + final answer) next to the
# scores so the RSI LLM judge can read failing cases. Off by default: it costs
# disk write time and a few hundred MB of memory during the eval.
DUMP_ARGS=()
if [ "${RSI_DUMP_ROLLOUTS:-0}" = "1" ]; then
  DUMP_ARGS=(--dump-jsonl "$OUT/rollouts.jsonl" --dump-n "${RSI_DUMP_N:-100000}")
fi
PYTHONPATH="$REPO" "$PY" -u "$AGENTIC_DATA/passk_filter.py" \
  --parquet "$VAL" \
  --out "$OUT/passk" \
  --base-url "http://127.0.0.1:$PORT/v1" --model "$SERVED" \
  --k "$K" --concurrency "${CONCURRENCY:-192}" --band 0.125 0.875 \
  --max-tokens-per-turn "${MAX_TOKENS_PER_TURN:-4096}" \
  --progress-jsonl "$OUT/progress.jsonl" --resume-jsonl "$OUT/progress.jsonl" \
  ${DUMP_ARGS[@]+"${DUMP_ARGS[@]}"} \
  --timeout-s 1800
rc=$?
stop_server
[ "$rc" -eq 0 ] || { echo "[rsi-eval] ERROR: passk_filter exited $rc" >&2; exit "$rc"; }

TEXT_ARGS=()
if [ "${RSI_DUMP_ROLLOUTS:-0}" = "1" ]; then
  TEXT_ARGS=(--dump "$OUT/rollouts.jsonl" --max-chars "${RSI_CASE_CHARS:-4000}")
fi
"$PY" "$HERE/rsi_scores.py" --val "$VAL" --progress "$OUT/progress.jsonl" \
  --out "$OUT/scores.jsonl" --k "$K" ${TEXT_ARGS[@]+"${TEXT_ARGS[@]}"}
echo "[rsi-eval] done $(date '+%F %T')"
