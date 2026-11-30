# tool_rl bridge

[configs/tool_rl_agentic.yaml](../configs/tool_rl_agentic.yaml) runs the RSI outer loop around the `tool_rl` agentic RL stack (fully-async verl). RSI owns evaluation, diagnosis, mixture planning, acceptance, the checkpoint registry and the whole lifecycle (serve, wait, parse, export, resume, analyse); `tool_rl` keeps its row schema, reward and environment, pass@k gate and trainer.

## Evaluation

`benchmark.type: rollout_scores` runs one rollout command per checkpoint. The command only drives the agent loop against `{base_url}` and appends one row per prompt to `progress.jsonl` (`{"task_id": ..., "scores": [...], "n_solve": ...}`); RSI owns the server lifecycle and converts the progress file into per-item scores.

- The command gets `{checkpoint_path}`, `{base_url}`, `{model}`, `{output_dir}`, `{k}` and `{val_path}`. RSI starts vLLM on the checkpoint under test, waits for `/v1/models`, and releases memory with `infer.launch.stop_probe` afterwards.
- RSI emits one row per validation item. A prompt whose rollout crashed scores 0 instead of disappearing, so the incumbent and the candidate are compared on identical item ids.
- `score: mean` averages the k rollouts; `score: pass_rate` measures the share of rollouts above `pass_threshold`.
- `dump_path` (the rollout dump) is optional. When set, the prompt and final answer travel with the scores and the LLM judge can read failing cases.
- `cache_dir` keys the report by the checkpoint's model path and the rollout count, so the incumbent is not scored twice at the same `k`.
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

Per-round validation is "not worse" with target and regression guards, because a 16-version round moves the true score by about the noise floor.

Cumulative improvement is a post-run step over the per-item score files, which is why they keep one stable row per item id:

- `rsi report <run>` prints the per-round table and the checkpoint registry.
- `rsi compare <base.jsonl> <candidate.jsonl>` gives the overall delta with a paired-bootstrap confidence interval plus per-capability deltas.
- `rsi final-check <run>` pairs the best checkpoint with the base. If the base was never scored at the candidates' k, `rsi score <run> --checkpoint ckpt_v000 --round 0` re-scores it first. Without a run, `rsi score --config <cfg> --model <path>` scores an ad-hoc checkpoint.

## Deployment commands

Only three stack-specific commands remain; everything else is RSI. The config carries no host paths: every command and path is an `${ENV:...}` variable with a placeholder default, set by `rsi run --env-file`.

- `RSI_ROLLOUT_CMD`: run k rollouts per validation prompt against `{base_url}` and append `{"task_id", "scores"}` rows to `{progress_path}`. It must not start or stop the server.
- `RSI_TRAIN_CMD`: launch one training round with `{model_path}`, `{train_path}`, `{output_dir}`, `{work_dir}`, `{round}`, `{resume_path}` and `{target_step}`. The launcher may detach and return; RSI waits for `completion.glob` (plus verl's `latest_checkpointed_iteration.txt` marker), attaches to a surviving engine via `alive_command`, restarts stalled runs up to `max_attempts`, parses the console log into metrics, and runs `release_probe` before evaluation.
- `RSI_EXPORT_CMD`: merge the raw checkpoint (`{checkpoint_path}`) into `{export_dir}`. With `export.sidecar: true`, RSI writes `rsi_source.json` and passes the raw path to the next round as `{resume_path}`; `{resume_step}` and `{target_step}` are derived from it.

Hardware and environment live next to them:

- `RSI_BASE_MODEL` / `RSI_BASE_RESUME`: the HF base and the raw checkpoint the first round resumes from.
- `RSI_POOL_DIR` (gated pool), `RSI_VAL_CACHE` (evaluation cache), `RSI_HBM_PROBE` (exit 0 when device memory is free).
- `infer.launch.port` / `startup_timeout_s`, `trainer.gpu_count`, `trainer.timeout_s`, `benchmark.agentic_val.timeout_s`.

`RSI_POOL_DIR` also runs the deployment check in `tests/test_tool_rl_bridge.py`. The config needs these artifacts, so `rsi validate` succeeds only on the host that has the pool, the HF base and the commands. Use `rsi validate --offline --strict` to lint the tree anywhere: the offline pass skips artifact checks and the strict pass fails on keys a component never reads.

## Configuration keys

`benchmark.agentic_val` (`rollout_scores`): `command`, `val_path`, `progress_path`, `dump_path`, `k`, `score` (`mean`/`pass_rate`), `max_chars`, `scores_path`, `cache_dir`, `pass_threshold`, `min_capability_items`, `timeout_s`.

`trainer`: `command`, `output_dir`, `checkpoint_glob`, `detach`, `completion.{glob,marker,marker_min,poll_s,timeout_s}`, `resume_step_regex`, `advance_steps`, `lifecycle.{alive_command,stop_command,max_attempts,stall_s,startup_grace_s,release_probe}`, `metrics.{source,log_path,step_regex,log_regex}`, `export.{command,output_dir,timeout_s,sidecar}`, `metric_aliases`, `poll_interval_s`, `timeout_s`, `gpu_count`.

`infer.launch`: `enabled`, `port`, `startup_timeout_s`, `command`, `env`, `stop_probe.{command,interval_s,timeout_s}`.
