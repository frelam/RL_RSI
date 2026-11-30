#!/usr/bin/env bash
# Real RL-RSI training: vLLM serving + verl GRPO on one node.
#
# Prerequisites:
#   - vLLM and verl are installed in this environment.
#   - configs/default.yaml is the real starter (vLLM + verl + benchmarks).
#   - configs/datasets.yaml points at real local rows for TASK.
#   - MATH_BENCH / CODE_BENCH point at real benchmark JSONL files.
#   - Export judge/model endpoints if you use the LLM analyzer and filters:
#       ENV_FILE=.env bash examples/run_rsi.sh
#
# Usage:
#   MODEL_PATH=/models/Qwen3-8B bash examples/run_rsi.sh
#   DRY_RUN=1 bash examples/run_rsi.sh
#   bash examples/run_rsi.sh verl.trainer.total_epochs=20
#
# Every setting below is a CLI override, and "$@" is appended last so it wins.
set -xeuo pipefail

########################### model / run ###########################
MODEL_PATH=${MODEL_PATH:-/models/Qwen3-8B}
TASK=${TASK:-reasoning}
ROUNDS=${ROUNDS:-3}
RUN_ID=${RUN_ID:-rsi-$(date +%Y%m%d_%H%M)}
RUNS_DIR=${RUNS_DIR:-runs}
CONFIG=${CONFIG:-}
ENV_FILE=${ENV_FILE:-}
DRY_RUN=${DRY_RUN:-0}

########################### inference service ###########################
TRAIN_BACKEND=${TRAIN_BACKEND:-verl}
INFER_BACKEND=${INFER_BACKEND:-vllm}
ROLLOUT_BACKEND=${ROLLOUT_BACKEND:-vllm}

INFER_MODEL=${INFER_MODEL:-policy}
INFER_PORT=${INFER_PORT:-8000}
INFER_BASE_URL=${INFER_BASE_URL:-http://127.0.0.1:${INFER_PORT}/v1}
INFER_API_KEY_ENV=${INFER_API_KEY_ENV:-OPENAI_API_KEY}
INFER_TIMEOUT_S=${INFER_TIMEOUT_S:-300}
INFER_MAX_RETRIES=${INFER_MAX_RETRIES:-2}
INFER_FOLLOW_CHECKPOINTS=${INFER_FOLLOW_CHECKPOINTS:-True}
INFER_LAUNCH_ENABLED=${INFER_LAUNCH_ENABLED:-True}
INFER_STARTUP_TIMEOUT_S=${INFER_STARTUP_TIMEOUT_S:-1800}
VLLM_TP=${VLLM_TP:-1}
VLLM_GPU_MEM=${VLLM_GPU_MEM:-0.9}

# Optional full launch command as a YAML list; quote placeholders, e.g.
# INFER_LAUNCH_CMD='[python, -m, vllm.entrypoints.openai.api_server, --model, "{model_path}", --port, "{port}"]'
INFER_LAUNCH_CMD=${INFER_LAUNCH_CMD:-}
# Optional release probe (for example an NPU memory check).
INFER_STOP_PROBE_CMD=${INFER_STOP_PROBE_CMD:-}
INFER_STOP_PROBE_INTERVAL_S=${INFER_STOP_PROBE_INTERVAL_S:-15}
INFER_STOP_PROBE_TIMEOUT_S=${INFER_STOP_PROBE_TIMEOUT_S:-600}
RELEASE_INFERENCE=${RELEASE_INFERENCE:-True}

########################### training ###########################
NGPUS=${NGPUS:-8}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-1024}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-256}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-2048}
ACTOR_LR=${ACTOR_LR:-1e-6}
KL_LOSS_COEF=${KL_LOSS_COEF:-0.001}
ROLLOUT_N=${ROLLOUT_N:-5}
ROLLOUT_TP=${ROLLOUT_TP:-2}
ROLLOUT_GPU_MEM=${ROLLOUT_GPU_MEM:-0.6}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-15}
SAVE_FREQ=${SAVE_FREQ:-20}
TEST_FREQ=${TEST_FREQ:-5}
PROJECT_NAME=${PROJECT_NAME:-rsi}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-$RUN_ID}

########################### data ###########################
DATA_COUNT=${DATA_COUNT:-2048}
VAL_RATIO=${VAL_RATIO:-0.05}
DATASETS=${DATASETS:-}                              # e.g. "[math_word_problems, code_debugging]"

########################### benchmark / validation ###########################
COLLECT_BENCHMARK_ENABLED=${COLLECT_BENCHMARK_ENABLED:-True}
COLLECT_SAVE_ITEMS=${COLLECT_SAVE_ITEMS:-True}
COLLECT_SAVE_TRAJECTORIES=${COLLECT_SAVE_TRAJECTORIES:-True}

BENCHMARKS=${BENCHMARKS:-"[math, code_debugging]"}  # YAML list of benchmark names
BENCHMARK_PRIMARY_METRIC=${BENCHMARK_PRIMARY_METRIC:-mean_score}
MATH_BENCH=${MATH_BENCH:-examples/benchmark_math.jsonl}
CODE_BENCH=${CODE_BENCH:-examples/benchmark_code_debugging.jsonl}
MATH_SCORER=${MATH_SCORER:-numeric}
CODE_SCORER=${CODE_SCORER:-contains}

BENCH_MAX_ITEMS=${BENCH_MAX_ITEMS:-0}               # 0 => all items
BENCH_SAMPLES_PER_ITEM=${BENCH_SAMPLES_PER_ITEM:-1}
BENCH_K=${BENCH_K:-1}
BENCH_TEMPERATURE=${BENCH_TEMPERATURE:-0.7}
BENCH_MAX_TOKENS=${BENCH_MAX_TOKENS:-1024}
BENCH_PASS_THRESHOLD=${BENCH_PASS_THRESHOLD:-0.5}
BENCH_STORE_RESPONSES=${BENCH_STORE_RESPONSES:-False}

VALIDATE_MODE=${VALIDATE_MODE:-benchmark}
VALIDATE_METRIC=${VALIDATE_METRIC:-mean_score}
VALIDATE_MIN_DELTA=${VALIDATE_MIN_DELTA:-0.0}
VALIDATE_TARGET_MIN_DELTA=${VALIDATE_TARGET_MIN_DELTA:-0.0}
VALIDATE_MAX_OTHER_REGRESSION=${VALIDATE_MAX_OTHER_REGRESSION:-0.01}
VALIDATE_ALLOW_REGRESSION=${VALIDATE_ALLOW_REGRESSION:-False}
VALIDATE_FORCE_BENCHMARK=${VALIDATE_FORCE_BENCHMARK:-False}
VALIDATE_BENCHMARKS=${VALIDATE_BENCHMARKS:-}       # YAML list; empty => collect names

########################### derived args ###########################
CONFIG_ARGS=()
if [ -n "$CONFIG" ]; then
    CONFIG_ARGS=(config="$CONFIG")
fi
ENV_ARGS=()
if [ -n "$ENV_FILE" ]; then
    ENV_ARGS=(--env-file "$ENV_FILE")
fi
DRY_ARGS=()
if [ "$DRY_RUN" = "1" ]; then
    DRY_ARGS=(--dry-run)
fi
DATASET_ARGS=()
if [ -n "$DATASETS" ]; then
    DATASET_ARGS=(data.strategy.task.datasets="$DATASETS")
fi
VALIDATE_BENCH_ARGS=()
if [ -n "$VALIDATE_BENCHMARKS" ]; then
    VALIDATE_BENCH_ARGS=(validate.benchmark.names="$VALIDATE_BENCHMARKS")
fi

# real.yaml's vLLM launch command reads these env vars.
export RSI_VLLM_TP="${VLLM_TP}"
export RSI_VLLM_GPU_MEM="${VLLM_GPU_MEM}"

########################### RSI settings ###########################
RSI=(
    data.strategy.enabled=True
    "data.strategy.count=${DATA_COUNT}"
    data.build.type=verl_parquet
    data.build.schema=verl_jsonl
    data.build.format=parquet
    "data.build.val_ratio=${VAL_RATIO}"
    "train.release_inference=${RELEASE_INFERENCE}"

    # Inference service
    "infer.model=${INFER_MODEL}"
    "infer.base_url=${INFER_BASE_URL}"
    "infer.api_key_env=${INFER_API_KEY_ENV}"
    "infer.timeout_s=${INFER_TIMEOUT_S}"
    "infer.max_retries=${INFER_MAX_RETRIES}"
    "infer.follow_checkpoints=${INFER_FOLLOW_CHECKPOINTS}"
    "infer.launch.enabled=${INFER_LAUNCH_ENABLED}"
    "infer.launch.port=${INFER_PORT}"
    "infer.launch.startup_timeout_s=${INFER_STARTUP_TIMEOUT_S}"

    # Benchmark collection
    "collect.benchmark.enabled=${COLLECT_BENCHMARK_ENABLED}"
    "collect.benchmark.names=${BENCHMARKS}"
    "collect.save_items=${COLLECT_SAVE_ITEMS}"
    "collect.save_trajectories=${COLLECT_SAVE_TRAJECTORIES}"
    "benchmark.primary_metric=${BENCHMARK_PRIMARY_METRIC}"
    "benchmark.benchmarks.math.path=${MATH_BENCH}"
    "benchmark.benchmarks.code_debugging.path=${CODE_BENCH}"
    "benchmark.benchmarks.math.scorer=${MATH_SCORER}"
    "benchmark.benchmarks.code_debugging.scorer=${CODE_SCORER}"

    # Validation gate
    "validate.mode=${VALIDATE_MODE}"
    "validate.metric=${VALIDATE_METRIC}"
    "validate.min_delta=${VALIDATE_MIN_DELTA}"
    "validate.target_min_delta=${VALIDATE_TARGET_MIN_DELTA}"
    "validate.max_other_regression=${VALIDATE_MAX_OTHER_REGRESSION}"
    "validate.allow_regression=${VALIDATE_ALLOW_REGRESSION}"
    "validate.force_benchmark=${VALIDATE_FORCE_BENCHMARK}"

    # Trainer bookkeeping
    "trainer.gpu_count=${NGPUS}"
    # real.yaml runs torchrun with --nproc_per_node "8"; index 2 is that value.
    "trainer.command.2='${NGPUS}'"
)

# JSONL benchmark knobs shared by the default math/code entries.
for bench in math code_debugging; do
    RSI+=(
        "benchmark.benchmarks.${bench}.max_items=${BENCH_MAX_ITEMS}"
        "benchmark.benchmarks.${bench}.samples_per_item=${BENCH_SAMPLES_PER_ITEM}"
        "benchmark.benchmarks.${bench}.k=${BENCH_K}"
        "benchmark.benchmarks.${bench}.temperature=${BENCH_TEMPERATURE}"
        "benchmark.benchmarks.${bench}.max_tokens=${BENCH_MAX_TOKENS}"
        "benchmark.benchmarks.${bench}.pass_threshold=${BENCH_PASS_THRESHOLD}"
        "benchmark.benchmarks.${bench}.store_responses=${BENCH_STORE_RESPONSES}"
        "benchmark.benchmarks.${bench}.primary_metric=${BENCHMARK_PRIMARY_METRIC}"
    )
done

if [ -n "$INFER_LAUNCH_CMD" ]; then
    RSI+=("infer.launch.command=${INFER_LAUNCH_CMD}")
fi
if [ -n "$INFER_STOP_PROBE_CMD" ]; then
    RSI+=(
        "infer.launch.stop_probe.command=${INFER_STOP_PROBE_CMD}"
        "infer.launch.stop_probe.interval_s=${INFER_STOP_PROBE_INTERVAL_S}"
        "infer.launch.stop_probe.timeout_s=${INFER_STOP_PROBE_TIMEOUT_S}"
    )
fi

########################### trainer overrides ###########################
# `verl.<key>=<value>` is appended to trainer.command after `verl.` is stripped.
TRAINER=(
    verl.algorithm.adv_estimator=grpo
    verl.algorithm.use_kl_in_reward=False
    "verl.data.train_batch_size=${TRAIN_BATCH_SIZE}"
    "verl.data.max_prompt_length=${MAX_PROMPT_LENGTH}"
    "verl.data.max_response_length=${MAX_RESPONSE_LENGTH}"
    verl.data.filter_overlong_prompts=True
    verl.data.truncation=error
    "verl.actor_rollout_ref.actor.optim.lr=${ACTOR_LR}"
    "verl.actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}"
    verl.actor_rollout_ref.actor.use_kl_loss=True
    "verl.actor_rollout_ref.actor.kl_loss_coef=${KL_LOSS_COEF}"
    "verl.actor_rollout_ref.rollout.name=${ROLLOUT_BACKEND}"
    "verl.actor_rollout_ref.rollout.n=${ROLLOUT_N}"
    "verl.actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP}"
    "verl.actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM}"
    verl.trainer.nnodes=1
    "verl.trainer.n_gpus_per_node=${NGPUS}"
    "verl.trainer.project_name=${PROJECT_NAME}"
    "verl.trainer.experiment_name=${EXPERIMENT_NAME}"
    verl.trainer.logger=console
    "verl.trainer.total_epochs=${TOTAL_EPOCHS}"
    "verl.trainer.save_freq=${SAVE_FREQ}"
    "verl.trainer.test_freq=${TEST_FREQ}"
)

########################### launch ###########################
python -m rsi.run \
    "${CONFIG_ARGS[@]}" \
    "${ENV_ARGS[@]}" \
    model="$MODEL_PATH" \
    train_backend="$TRAIN_BACKEND" \
    infer_backend="$INFER_BACKEND" \
    --task "$TASK" \
    --round "$ROUNDS" \
    --run-id "$RUN_ID" \
    --runs-dir "$RUNS_DIR" \
    "${DRY_ARGS[@]}" \
    "${RSI[@]}" \
    "${DATASET_ARGS[@]}" \
    "${VALIDATE_BENCH_ARGS[@]}" \
    "${TRAINER[@]}" \
    "$@"
