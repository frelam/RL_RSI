#!/usr/bin/env bash
# After the loop stops: re-score the base checkpoint at the same k as the
# candidates (k=4), then print the cumulative verdict with a paired bootstrap.
#
#   finish_check.sh [run dir]
#
# Environment:
#   RSI_POOL_DIR    gated pool directory        (required)
#   RSI_BASE_MODEL  prepared HF base dir        (required)
#   RSI_PYTHON      interpreter                 (default: python3)
#   VERL_REPO       the verl checkout           (required by rsi_eval_val.sh)
#
# Costs one 40-minute eval on 16 NPUs; run it only when the trainer is stopped.
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RUN=${1:-${RSI_RUN_DIR:-}}
POOL=${RSI_POOL_DIR:?set RSI_POOL_DIR to the gated pool directory}
BASE_HF=${RSI_BASE_MODEL:?set RSI_BASE_MODEL to the prepared HF base}
PY=${RSI_PYTHON:-python3}

if [ -z "$RUN" ]; then
  echo "usage: finish_check.sh <run dir>  (or set RSI_RUN_DIR)" >&2
  exit 2
fi
OUT=$RUN/base_k4

if pgrep -f "fully_async_[m]ain" >/dev/null; then
  echo "ERROR: a trainer is still running; stop it first" >&2
  exit 1
fi

if [ ! -f "$OUT/ckpt_v000/scores.jsonl" ]; then
  echo "[finish] re-scoring the base at k=4 -> $OUT/ckpt_v000/scores.jsonl"
  bash "$HERE/rsi_eval_val.sh" "$BASE_HF" "$OUT" 4 "$POOL/heldout.parquet" ckpt_v000 || exit 1
fi

"$PY" "$HERE/rsi_final_check.py" "$RUN" --base-scores "$OUT/ckpt_v000/scores.jsonl"
