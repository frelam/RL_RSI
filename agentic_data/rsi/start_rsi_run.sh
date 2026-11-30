#!/usr/bin/env bash
# Start (or resume) the RSI x tool_rl loop detached from the calling shell.
#
#   start_rsi_run.sh [run-id] [--resume]
#
# Environment (the deployment sets these in the env file below):
#   RSI_RUNTIME_ROOT  run/checkpoint root       (default: $HOME/rsi_runtime)
#   RSI_BASE_MODEL    prepared HF base dir      (required)
#   RSI_REPO          the RSI checkout          (default: this script's repo)
#   RSI_PYTHON        interpreter               (default: python3)
#   RSI_ENV_FILE      keys + experiment env     (default: $HOME/.config/rsi/env)
#
# The run dir lives on the job volume: each round writes 8 x 17 GB checkpoints
# plus one 8 GB HF export, and the dataset volume is the shared quota.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# Secrets/experiment env (the judge API key, RSI_DUMP_ROLLOUTS=1 so eval keeps
# the rollout text the judge reads, and the RSI_* paths). Kept outside both
# repos; sourced first so it can supply every variable below.
ENV_FILE=${RSI_ENV_FILE:-$HOME/.config/rsi/env}
if [ -f "$ENV_FILE" ]; then
  set -a
  # shellcheck disable=SC1090
  . "$ENV_FILE"
  set +a
fi

RUNS=${RSI_RUNTIME_ROOT:-$HOME/rsi_runtime}
RUN_ID=${1:-rsi-toolrl}
MODE=${2:-}
REPO=${RSI_REPO:-$(cd "$HERE/../.." && pwd)}
PY=${RSI_PYTHON:-python3}
BASE=${RSI_BASE_MODEL:?set RSI_BASE_MODEL to the prepared HF base (rsi_setup_base.sh)}

mkdir -p "$RUNS/runs" "$RUNS/logs" "$RUNS/cache"
cd "$REPO"
[ -f "$BASE/rsi_source.json" ] || { echo "base HF is not prepared: $BASE" >&2; exit 1; }

args=(--config configs/tool_rl_agentic.yaml --model "$BASE" --round "${ROUNDS:-4}"
      --run-id "$RUN_ID" --runs-dir "$RUNS/runs")
if [ "$MODE" = "--resume" ]; then
  args+=(--resume)
else
  [ -f "$RUNS/runs/$RUN_ID/state.json" ] && { echo "run exists: $RUNS/runs/$RUN_ID (pass --resume)" >&2; exit 1; }
fi

PYTHONPATH=src setsid nohup "$PY" -m rsi run "${args[@]}" \
  >> "$RUNS/logs/$RUN_ID.log" 2>&1 < /dev/null &
echo "started $RUN_ID pid $! log=$RUNS/logs/$RUN_ID.log"
