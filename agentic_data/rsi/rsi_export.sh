#!/usr/bin/env bash
# Merge a verl FSDP checkpoint into an HF directory vLLM can serve, then leave
# a sidecar that maps the HF dir back to the checkpoint the next round resumes
# from (RSI sees only the HF path after export).
#
# usage: rsi_export.sh <global_step_N dir> <export_dir>
#
# Environment:
#   VERL_REPO   the verl checkout   (required)
#   RSI_PYTHON  interpreter         (default: python3)
set -euo pipefail

CKPT=${1:?usage: rsi_export.sh <ckpt dir> <export dir>}
OUT=${2:?usage: rsi_export.sh <ckpt dir> <export dir>}
REPO=${VERL_REPO:?set VERL_REPO to the verl checkout}
PY=${RSI_PYTHON:-python3}

[ -d "$CKPT/actor" ] || { echo "ERROR: $CKPT/actor is missing" >&2; exit 1; }
mkdir -p "$OUT"
echo "[rsi-export] merging $CKPT/actor -> $OUT $(date '+%F %T')"
cd "$REPO"
PYTHONPATH="$REPO" "$PY" -m verl.model_merger merge --backend fsdp \
  --local_dir "$CKPT/actor" --target_dir "$OUT"

HF=$OUT
if [ -f "$OUT/huggingface/config.json" ]; then
  HF=$OUT/huggingface
fi
[ -f "$HF/config.json" ] || { echo "ERROR: no config.json under $OUT" >&2; exit 1; }

"$PY" - "$CKPT" "$HF" <<'PYEOF'
import json, sys, time
from pathlib import Path

ckpt, hf = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
sidecar = {
    "verl_checkpoint": str(ckpt),
    "hf_dir": str(hf),
    "merged_at": time.strftime("%FT%T%z"),
}
for target in {hf, hf.parent}:
    (target / "rsi_source.json").write_text(json.dumps(sidecar, indent=2) + "\n")
print(f"[rsi-export] wrote {hf / 'rsi_source.json'}")
PYEOF
echo "[rsi-export] done $(date '+%F %T')"
