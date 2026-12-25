# RL_RSI

A recursive self-improvement loop: measure a model's capability gaps, build the data and reward to close them, RL-train the next checkpoint, and promote it only if the target improves with no regressions.

- **Capability-driven.** Each round starts from measured gaps, not a fixed dataset.
- **Algorithms first, LLM fallback.** Analysis, data selection, filtering and monitoring are deterministic; an LLM agent fills only what rules can't judge.
- **Plugin-based.** Benchmarks, datasets, rewards, trainers and analyzers are swappable plugins for verl, vLLM, EvalScope or your own harness.

## Install

Requires Python 3.10+.

```bash
git clone https://github.com/frelam/RL_RSI.git && cd RL_RSI
python -m pip install -e .
```

[configs/default.yaml](configs/default.yaml) is the real-training starter (vLLM, verl, real benchmarks, OpenAI-compatible judges). [configs/smoke_mock.yaml](configs/smoke_mock.yaml) runs the offline mock stack.

## Usage

Take a model, pick a task preset, and let the loop run:

```bash
# Improve a checkpoint on agentic + reasoning, at most 20 loop rounds
rsi run --model /path/to/checkpoint --task agentic/reasoning --round 20

# Override any setting from the command line instead of editing a file
rsi run --model /path/to/checkpoint --task reasoning --round 3 \
  --variable trainer.steps=200 --variable stop.combine=any
```

`python -m rsi.run` is equivalent to `rsi run`.

Presets live in [configs/tasks.yaml](configs/tasks.yaml) (`/` or `,` combines them). `--config` is optional: in a checkout, omitting it uses `./configs/default.yaml`, the real-training starter; the packaged defaults are mock and apply when no checkout config exists. For offline runs use `configs/smoke_mock.yaml`. Every setting has a default, so a config file only lists the keys it changes; any setting can be appended to the command as `key.path=value` (or `--variable key.path=value`), with optional spaces around `=`. `config=...` and `model=...` are aliases for `--config` and `--model`; `train_backend=verl` and `infer_backend=vllm` select the trainer and inference plugins; `verl.*` keys are appended to the trainer command. [examples/run_rsi.sh](examples/run_rsi.sh) is a real vLLM + verl training script: `MODEL_PATH=/models/Qwen3-8B bash examples/run_rsi.sh`.

A finished run can be inspected without re-running it: `rsi report <run>`, `rsi final-check <run>` and `rsi compare <a.jsonl> <b.jsonl>`; `rsi score` re-runs the configured benchmark for one checkpoint. `rsi validate --offline --strict` lints a config on any host and rejects unknown keys.

Before a real verl/vLLM run, check [the real-run checklist](docs/smoke_run.md#real-verl-checklist).

For the `tool_rl` agentic stack, [configs/tool_rl_agentic.yaml](configs/tool_rl_agentic.yaml) wires a whole round (serve, rollout scoring, training lifecycle, export/resume, mixture re-sampling and acceptance) from three deployment commands. See [the tool_rl bridge](docs/tool_rl_bridge.md).

See [ARCHITECTURE.md](ARCHITECTURE.md) for the design and [configs/datasets.yaml](configs/datasets.yaml) for the dataset registry.

**A classical Loop** (May support other loop Orchestration):

## 1. Collect trajectories/benchmarks and analyze missing capabilities

- Start from the serving checkpoint and the capabilities carried over from the last round.
- capability definition. See [capability catalog](docs/capability_analysis.md#capability-catalog-and-analyzers).

- **Capability gap analysis**
  - **Collect evidence.**
    - Run the configured benchmarks.
    - collect rollouts from real user scenarios(maybe config a fail-case database).
    - collect trajectories and benchmark score. 
  - **Map coverage.** Map benchmarks to the capabilities they cover.
  - **Detect failures.** Algorithmic analyzers first:
    - `rule`: low-scoring capabilities below the baseline.
    - `missing_capability`: capabilities that no passing benchmark covers, judged against same-size open-model references. See [missing capability analyzer](docs/capability_analysis.md#missing-capability-analyzer).
    - `Auditor`：LLM analyzers only for what rules cannot judge: bad-case review, trajectory priorities, and an optional deep dive. See https://alignment.anthropic.com/training/evaluations/#automated-auditing
  - **Merge and prioritize.** Merge findings, drop out-of-scope capabilities, and order by catalog priority. See [merging findings](docs/capability_decision_theory.md#merging-of-analyzer-findings) and [planning order](docs/capability_decision_theory.md#planning-order).

## 2. Determine a new data strategy to fix the model
- New Data source:
  - Private datasets. See [the dataset registry and collector](docs/dataset_library.md).
  - from web
  - from hf or github
  - Synthetic data

- Determine the next data strategy
  - Capability Coverage
    - **Adjust the target distribution.** Base on the missing capabilities, adjust target capabilities distribution. See [target adjustment](docs/dataset_selection_theory.md#target-distribution-adjustment).
    - **Optimize dataset selection and ratios.** Use algorithum to determine what datasets to use and their mixing ratio to fit target distribution. See [selection theory](docs/dataset_selection_theory.md#two-stage-distribution-optimization).
    - **Review and rework.** Compare the estimate with the target; the long-tail gap has a tighter tolerance. If not meet the requirement:
      - use algorithum to add a new dataset in the candidate datasets group, and go to 'optimize dataset selection' for a second time. See [review and rework](docs/dataset_selection_theory.md#review-and-rework).
      - Perhaps by performing ablation experiments one by one, we can determine which data units are essential, and thus update the candidate dataset.
    - Need SFT?
      - use new data to sample many times(128 or more), to see if model is lack of some certain capability
    - To see if change dataset work or Not ?
      - some certain trajectory format. e.g not only some chat format, but narrative style.
      - use agent to do some reasearch, to find the correct solution.
      - May be improve in pretrain stage? Do the CPT? e.g  lack of long context capability.

- Materialize the dataset.  If every things go well, excute the dataset plan.  Download through the registry loaders, take each ratio's rows, then run the existing filters, difficulty grading, replay, mixing and builder to produce one dataset version.
  - Data/environment synthesis
    - If dataset not enough, synthesis is available.
      - Agent
      - Environmental Synthesizer
      - World Model
  - Data post-process technology
    - Deduplication (using hashing, etc.)
    - Prevent benchmark data leakage
    - Replay data. See [replay share](docs/dataset_selection_theory.md#replay-share).

- Reward adjustment
  - Fix bug of reward( reward hacking/ reward signal not correct/ answer extrace problem / penalty weight adjust, etc.)
  - Add reward code based on the new data.
    - select build-in reward base on new dataset.
    - Use agent to write reward code. 

## 3. use RL framework to train by model it-self.(via verl, slime, etc.)
- Filter the data with difficulty level from data pool.
  - Efficient filtering algorithm. rollout n increase 4->8->16->32 gradually, can reduce half of rollout time. Under independent samples, at 10% accuracy the all-wrong probability falls from 18.53% at 16 rollouts to 3.43% at 32. Expected work rises from 10.07 to 12.19 completions per candidate (+21%). The 32-rollout extension is enabled when the filter is enabled and can be turned off. See [the feature theory and configuration](docs/adaptive_rollout_filter.md).
  - Preserve data mixing ratio after filtering data.
    - With `data.mixing.preserve_ratio` enabled, select the largest dataset whose integer group quotas fit available samples, group bounds, the total cap, and the configured absolute share tolerance (`ratio_tolerance`, 0.10 by default). See [the data mixing theory and configuration](docs/data_mixing_ratio.md).
    - Start with the strict difficulty band and widen it by `relax_by` for up to `relax_max_steps` steps. Use the smallest widening that reaches the largest feasible mix, and fill quotas with strict samples first. All candidates must pass the upstream filter pipeline. If no feasible mix exists, training skips that dataset.
    - The JSONL builder may reduce the validation holdout to keep the training mix within tolerance. The dataset manifest records the target, selected, and training shares.
- Run a short smoke check before a formal run. The offline mock example is in [the smoke-run guide](docs/smoke_run.md). For a real trainer, validate the config and run only a few optimizer steps to check reward examples, data selection, metric health, and basic infrastructure. Change one setting at a time; use the observed training mix before deciding whether to adjust its target ratio.
  - check pearson with few step. check routing replay will help? check zero-diff?
- Formal Run.
- Use a staged training schedule.
  - Start with conservative batch and rollout sizes to validate reward behavior and learn a useful reward landscape. Increase scale only when metrics indicate stable learning and additional gradient averaging is valuable. See [training strategy](docs/training_strategy.md).
  - When increasing batch size, the `training_scale` monitor can suggest a learning-rate increase using linear or square-root scaling. Configure `lr_scaling` and review the assumptions in [batch-size and learning-rate scaling](docs/training_strategy.md#learning-rate-scaling-with-batch-size).
- Monitor metric and take action.
  - Metric like validation, entropy, reward, gradient norms, response length, and other backend metrics through a normalized metric record.
  - Trainer adapters can map backend-specific field names using `trainer.metric_aliases`.
  - Rules are independently registered plugins selected through `train.monitor.algorithms`, and findings carry suggested actions for audit or retry handling. Built-in rules cover non-finite metrics, gradient spikes, entropy collapse, reward/validation divergence, validation plateaus, saturation, abrupt response-length growth, and stable high-reward plateaus where a larger training scale may be worth testing. See [metric-driven monitoring](docs/training_monitoring.md).
  - Build-in rules:
    - Use reward/validation divergence as evidence to audit reward and verification, then refilter toward examples the policy solves inconsistently.
    - Falling entropy alongside flat validation can indicate premature policy concentration, but should be checked against reward, KL, and validation signals before increasing difficulty.
    - Large response-length jumps merit repetition analysis and length-aware reward guards.
    - Domain-level reward imbalance should be monitored with domain-tagged metrics and addressed through targeted data quotas. These are diagnostic suggestions, not universal prescriptions.
- Use RL scaling law to predict max performance and the required step
  - Refer to https://natolambert.com/slides/2026/cornell-post-training/talk#33
  - The opt-in `scaling_law` monitor fits a bounded logistic curve after validation accuracy shows a slope peak and subsequent decline. It refreshes on each metric record, tracks compute using the current batch size, mini-batch size, and rollout count, and reports remaining compute plus current-rate step equivalents for p50, p75, p90, and the asymptotic p100 ceiling. See [RL scaling projection theory and configuration](docs/rl_scaling_law.md) for assumptions and limitations.

- Determine continue the loop or jump out
  - If performance is saturated， jump out of the Loop.
    - maybe validation improve very slow in the past few steps
    - maybe hit the theoritical peak.
    - maybe compute budget is tight and the margin is little
  - If run out of data, jump out the Loop. ( more than 2 epoch, to avoid overfit)
  - Otherwise, Go back to filter data step and continue the training loop.

- Finally get a new version of checkpoint which is good at validation score.


## 4. Check new checkpoint
- run benchmark check if desired domain has been improved.
  - The candidate is promoted only when a target capability improves and no other measured capability regresses. Targets that did not improve are carried to the next round. See [validation](docs/capability_analysis.md#validation) and [validation as a joint test](docs/capability_decision_theory.md#validation-as-a-joint-test).

- if not ok, return to step 2

- if ok
  - if multi-domain rl training, run OPD to merge new domain abilities to base checkpoint.
  - else use new checkpoint as the new base checkpoint.

- if has deploy service, use the new base checkpoint to deploy the inference endpoint.

## 5. Reject sampling, self-disllition and finetuning
- Check if need RFT based on some rules:
   - The entropy can not decrease in recent steps.
   - Some problem be solved well(pass@1 and pass@4 both high), but some can not be solved at all(pass@1 and pass@4 are 0)
- Reject sampling following the below step:
   - Sample the training dataset with n=16, and filter the trajectory
     - score the trajectory with the training reward in decend order.
     - keep top-k trajectory based on the prompt success rate. If success rate is P,  e.g. k = e^(-P / a), a is a scale parameter.
     - If some prompt are all wrong with 16 samples, try another 16. And repeate for N times.
     - Finally If still some prompt has no correct samples, use other model to rewrite the trajectory.
   - Use a audit judge model to filter the collected correct trajectory
     - Define some rules. e.g.
       - reasoning process correct ?
       - harm?
   - Finally get a high quality SFT dataset.
- Do the SFT to train the model.
