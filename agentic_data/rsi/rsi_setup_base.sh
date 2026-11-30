#!/usr/bin/env bash
# One-time: turn the tool_rl round-6 final checkpoint into the HF directory RSI
# serves as the initial policy, and record the verl checkpoint to resume from.
#
# usage: rsi_setup_base.sh <global_step_N> <hf out dir>
set -euo pipefail

CKPT=${1:?usage: rsi_setup_base.sh <global_step_N dir> <hf out dir>}
OUT=${2:?usage: rsi_setup_base.sh <global_step_N dir> <hf out dir>}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

if [ -f "$OUT/config.json" ] && [ -f "$OUT/rsi_source.json" ]; then
  echo "[rsi-base] already prepared: $OUT"
  cat "$OUT/rsi_source.json"
  exit 0
fi
bash "$HERE/rsi_export.sh" "$CKPT" "$OUT"
du -sh "$OUT"
