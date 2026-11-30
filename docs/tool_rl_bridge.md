# tool_rl bridge

[configs/tool_rl_agentic.yaml](../configs/tool_rl_agentic.yaml) runs the RSI outer loop around the `tool_rl` agentic RL stack (fully-async verl). RSI owns evaluation, diagnosis, mixture planning, acceptance and the checkpoint registry; `tool_rl` keeps its row schema, reward and environment, pass@k gate and trainer.

## Evaluation

`benchmark.type: jsonl_scores` runs one external evaluation command per checkpoint and reads its scores file instead of an aggregate report. The command starts serving, scores the fixed validation set through the real agent loop, and stops the server again; it receives the checkpoint path, an output directory and the checkpoint id.

- The scores file holds one row per validation item, so the incumbent and the candidate are compared on identical item ids.
- A validation item scores 0 when its rollout crashed, instead of disappearing from the report and making two reports incomparable.
- Rollout text is optional in the scores file. When the evaluator dumps it, the LLM judge can read failing cases.
- `cache_dir` keys the report by the checkpoint's model path, so the incumbent is not scored twice in the same run. The cached report is re-scoped to the asking round and keeps the rollout text.
- `min_capability_items` drops capabilities with too few items. A small group flips by 0.17 on a single rollout, and gating acceptance on it would reject good candidates at random.

## Data

`data.provider: tool_rl_mixture` keeps an existing gated pool untouched and changes only the mixture. Rebuilding the rows through the generic pipeline would drop the environment, because the row schema *is* the training contract (`prompt`, `tools`, `reward_model`, `extra_info.agentic_task`).

- **Weight the targets.** Each capability starts at its pool share. A capability with a defect gets `1 + boost * severity`, capped by `max_boost`.
- **Allocate rows.** Largest-remainder allocation gives the exact `total_rows` back, with `min_rows` as a floor per capability.
- **Re-sample.** Sampling is with replacement inside a capability when it is asked for more rows than it has, which is how a ratio change is expressed without inventing data.
- **Record.** `manifest.json` keeps the base and target shares, the defects, and the pool's pass rates per capability; `plan.json` and `pipeline.json` keep the request the round planned.

The default path stays unchanged: with `data.provider: pipeline` the round builds and filters rows as before.

## Diagnosis

The absolute `capability_gap` rule flags every capability below `absolute_threshold`, and the LLM judge reads the worst cases with `stratify: capability`. A global top-N on a 1k-row validation set is usually N rows from the single weakest capability, so the judge never sees the others. Merge weights keep the rule above the judge (`rule: 1.0`, `llm_judge: 0.7`), so one loud judge cannot rewrite the plan.

## Acceptance

Per-round validation is "not worse" with target and regression guards, because a 16-version round moves the true score by about the noise floor. The cumulative improvement is measured separately with a paired bootstrap:

- `rsi_compare.py` compares any two score files over their shared item ids: overall delta with a confidence interval plus per-capability deltas.
- `finish_check.sh` re-scores the base checkpoint at the candidates' k, then `rsi_final_check.py` prints the cumulative verdict over paired items.
- `rsi_report.py` prints the per-round table from `state.json`.

## Bridge scripts

[agentic_data/rsi](../agentic_data/rsi) is the reference copy of the scripts the config invokes. The deployment keeps its own copy next to the `tool_rl` repository.

The config and the scripts carry no host paths. Each one is an environment variable with a placeholder default, set in the run env file:

- `RSI_BASE_MODEL` (prepared HF base), `RSI_POOL_DIR` (gated pool), `RSI_VAL_CACHE` (evaluation cache).
- `RSI_EVAL_SCRIPT`, `RSI_TRAIN_DRIVER`, `RSI_EXPORT_SCRIPT`: the three bridge entry points.
- `RSI_TRAIN_MODEL` (HF policy the trainer starts from), `RSI_PYTHON` (interpreter), `RSI_RUNTIME_ROOT` (run root), `RSI_ENV_FILE`.

`VERL_REPO` must point at the verl checkout, and `RSI_POOL_DIR` also runs the deployment check in `tests/test_tool_rl_bridge.py`.

- `rsi_eval_val.sh` serves one HF checkpoint, scores the validation set through the agent loop, and reclaims HBM afterwards.
- `rsi_scores.py` turns the rollout progress file into the per-item scores file.
- `rsi_export.sh` merges a verl checkpoint into an HF directory and records which verl checkpoint the next round resumes from.
- `rsi_train_driver.py` blocks until the round's final checkpoint is committed, converts the console log into metric records, and drains HBM before evaluation starts.
- `rsi_setup_base.sh` prepares the initial HF policy; `start_rsi_run.sh` starts or resumes a run detached from the shell.

The config needs these artifacts, so `rsi validate` succeeds only on the host that has the pool, the HF base and the scripts.
