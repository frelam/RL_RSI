from __future__ import annotations

import json
import math
import re
import shlex
import time
from pathlib import Path
from typing import Any, Callable

from rsi.adapters.probes import poll_command
from rsi.adapters.templating import format_template
from rsi.core.config import check_keys
from rsi.core.errors import AdapterError
from rsi.core.interfaces import TrainerBackend
from rsi.core.jsonio import atomic_write_json, now_iso, write_jsonl
from rsi.core.registry import register
from rsi.core.types import TrainingResult, TrainingSpec

_COMMAND_TRAINER_KEYS = {
    "type",
    "name",
    "command",
    "extra_args",
    "output_dir",
    "metrics_path",
    "poll_interval_s",
    "timeout_s",
    "best_metric",
    "metric_aliases",
    "gpu_count",
    "env",
    "reward_function",
    "checkpoint_glob",
    "checkpoint_subdir",
    "checkpoint_path",
    "export",
    "detach",
    "completion",
    "resume_step_regex",
    "advance_steps",
    "lifecycle",
    "metrics",
    # Inert keys inherited from the built-in mock trainer after config merge;
    # they must not look like typos to the strict-mode check.
    "steps",
    "eval_every",
    "sleep_s",
    "val_base",
    "val_gain",
    "entropy_start",
    "entropy_decay",
    "noise",
    "gpu_hours_per_step",
    "inject",
}
_COMPLETION_KEYS = {"glob", "marker", "marker_min", "poll_s", "timeout_s"}
_LIFECYCLE_KEYS = {
    "alive_command",
    "stop_command",
    "max_attempts",
    "stall_s",
    "startup_grace_s",
    "release_probe",
}
_RELEASE_PROBE_KEYS = {"command", "interval_s", "timeout_s"}
_METRICS_KEYS = {"source", "log_path", "step_regex", "log_regex"}
_EXPORT_KEYS = {"command", "output_dir", "timeout_s", "env", "sidecar"}


def _notify(observer: Callable[[dict[str, Any]], Any] | None, record: dict[str, Any]) -> str | None:
    if observer is None:
        return None
    try:
        action = observer(record)
    except Exception:  # noqa: BLE001 - monitoring must not kill training
        return None
    return str(action) if action is not None else None


@register("trainer", "mock")
class MockTrainer(TrainerBackend):
    """Deterministic trainer with controllable anomalies for testing monitors."""

    def __init__(self, runtime: Any, cfg: Any, **params: Any) -> None:
        super().__init__(runtime, cfg, **params)
        self.steps = self.cfg.get_int("steps", 40)
        self.eval_every = max(1, self.cfg.get_int("eval_every", 10))
        self.sleep_s = self.cfg.get_float("sleep_s", 0.0)
        self.noise = self.cfg.get_float("noise", 0.01)
        self.val_base = self.cfg.get_float("val_base", 0.42)
        self.val_gain = self.cfg.get_float("val_gain", 0.08)
        self.entropy_start = self.cfg.get_float("entropy_start", 1.3)
        self.entropy_decay = self.cfg.get_float("entropy_decay", 0.01)
        self.best_metric = str(self.cfg.get("best_metric", "val_score"))
        self.gpu_hours_per_step = self.cfg.get_float("gpu_hours_per_step", 0.0)
        self.inject = self.cfg.get_dict("inject", {})

    def train(self, spec: TrainingSpec, observer: Callable[[dict[str, Any]], Any] | None = None) -> TrainingResult:
        started = time.time()
        rng = self.runtime.rng("trainer", spec.round, spec.checkpoint.id)
        metrics: list[dict[str, Any]] = []
        best: dict[str, Any] | None = None
        best_step: int | None = None
        status = "completed"
        val_score = self.val_base + self.val_gain * (spec.round + 1)
        entropy_collapse = int(self.inject.get("entropy_collapse_step", 0) or 0)
        grad_spike = int(self.inject.get("grad_spike_step", 0) or 0)
        nan_step = int(self.inject.get("nan_step", 0) or 0)

        for step in range(1, self.steps + 1):
            progress = step / max(1, self.steps)
            entropy = max(0.03, self.entropy_start - self.entropy_decay * step + self.noise * rng.uniform(-1, 1))
            if entropy_collapse and step >= entropy_collapse:
                entropy = min(entropy, 0.05)
            loss = max(0.01, 1.4 - 1.0 * progress + self.noise * rng.uniform(-1, 1))
            grad_norm = max(0.01, 0.9 + 0.3 * rng.random())
            reward = 0.15 + 0.5 * progress + self.noise * rng.uniform(-1, 1)
            if step % self.eval_every == 0 or step == 1:
                val_score = self.val_base + self.val_gain * (spec.round + 1) + 0.02 * rng.uniform(-1, 1)
            if grad_spike and step >= grad_spike:
                grad_norm = 40.0
            if nan_step and step >= nan_step:
                loss = float("nan")
            record = {
                "step": step,
                "metrics": {
                    "loss": loss,
                    "grad_norm": grad_norm,
                    "entropy": entropy,
                    "kl": 0.02 + 0.01 * rng.random(),
                    "reward": reward,
                    "val_score": val_score,
                    "response_length": 400 + 60 * rng.random(),
                    "lr": 1e-6,
                },
            }
            if self.gpu_hours_per_step:
                record["metrics"]["gpu_hours"] = step * self.gpu_hours_per_step
            metrics.append(record)
            value = record["metrics"].get(self.best_metric)
            if value is not None and (best is None or float(value) > float(best["metrics"].get(self.best_metric, -math.inf))):
                best = record
                best_step = step
            if _notify(observer, record) == "stop":
                status = "stopped_by_monitor"
                break
            if self.sleep_s:
                time.sleep(self.sleep_s)

        checkpoint_dir = spec.work_dir / "checkpoint"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            checkpoint_dir / "model.json",
            {
                "format": "mock-checkpoint",
                "source": spec.checkpoint.model_path,
                "source_id": spec.checkpoint.id,
                "teacher_id": spec.teacher.id if spec.teacher else None,
                "round": spec.round,
                "steps": len(metrics),
                "seed": spec.seed,
                "created_at": now_iso(),
            },
        )
        metrics_path = spec.work_dir / "metrics.jsonl"
        write_jsonl(metrics_path, metrics)
        duration = time.time() - started
        if self.gpu_hours_per_step and metrics:
            duration_gpu_hours = len(metrics) * self.gpu_hours_per_step
        else:
            duration_gpu_hours = 0.0
        return TrainingResult(
            job_id=f"mock-{spec.params.get('phase', 'opd' if spec.teacher else 'train')}"
                   f"-r{spec.round:04d}-{spec.work_dir.name}-{spec.seed}",
            status=status,
            checkpoint_path=str(checkpoint_dir.resolve()),
            metrics=metrics,
            best_metric=best,
            best_step=best_step,
            num_steps=len(metrics),
            duration_s=duration,
            log_path=str(metrics_path),
            metadata={
                "dataset_id": spec.dataset.dataset_id,
                "checkpoint_in": spec.checkpoint.id,
                "gpu_hours": duration_gpu_hours,
                "trainer": "mock",
            },
        )


@register("trainer", "command")
class CommandTrainer(TrainerBackend):
    """Run a real RL trainer via command template and stream a JSONL metrics file.

    Config::

        trainer:
          type: verl
          command: [python, -m, verl.trainer.main_ppo, ...]
          extra_args: [actor_rollout_ref.actor.optim.lr=1e-6]
          output_dir: "{work_dir}/checkpoint"
          metrics_path: "{work_dir}/metrics.jsonl"
          poll_interval_s: 5
          timeout_s: 86400

    Placeholders: ``{dataset_dir}``, ``{train_path}``, ``{val_path}``,
    ``{reward_spec}``, ``{model_path}``, ``{checkpoint_id}``, ``{output_dir}``,
    ``{metrics_path}``, ``{round}``, ``{run_dir}``, ``{work_dir}``, ``{seed}``.
    The metrics file must contain one JSON object per line with a ``step`` and
    either top-level metrics or a nested ``metrics`` object.
    """

    def __init__(self, runtime: Any, cfg: Any, **params: Any) -> None:
        super().__init__(runtime, cfg, **params)
        self.command = self.cfg.get("command")
        if not self.command:
            raise AdapterError("command trainer requires 'command'")
        self.extra_args = [str(value) for value in self.cfg.get_list("extra_args", [])]
        self.output_dir_template = str(self.cfg.get("output_dir", "{work_dir}/checkpoint"))
        self.metrics_path_template = str(self.cfg.get("metrics_path", "{work_dir}/metrics.jsonl"))
        self.poll_interval_s = self.cfg.get_float("poll_interval_s", 5.0)
        self.timeout_s = self.cfg.get_float("timeout_s", 86400.0)
        self.best_metric = str(self.cfg.get("best_metric", "val_score"))
        self.metric_aliases = self.cfg.get_dict("metric_aliases", {})
        self.gpu_count = self.cfg.get_int("gpu_count", 0)
        self.env = self.cfg.get_dict("env", {})
        self.reward_function = str(self.cfg.get("reward_function", "") or "")
        self.checkpoint_glob = str(self.cfg.get("checkpoint_glob", "") or "")
        self.checkpoint_subdir = str(self.cfg.get("checkpoint_subdir", "") or "")
        self.checkpoint_path_template = str(self.cfg.get("checkpoint_path", "") or "")
        export_cfg = self.cfg.section("export", required=False)
        self.export_command = export_cfg.get("command", []) or []
        self.export_dir_template = str(export_cfg.get("output_dir", "{work_dir}/exported"))
        self.export_timeout_s = export_cfg.get_float("timeout_s", 3600.0)
        self.export_env = export_cfg.get_dict("env", {})
        self.export_sidecar = export_cfg.get_bool("sidecar", False)
        if self.export_command and not (
            self.checkpoint_glob or self.checkpoint_subdir or self.checkpoint_path_template
        ):
            raise AdapterError(
                "trainer.export requires checkpoint_glob, checkpoint_subdir, or checkpoint_path"
            )
        # -- detach / completion: a launcher may return long before training ends.
        self.detach = self.cfg.get_bool("detach", False)
        completion = self.cfg.section("completion", required=False)
        self.completion_glob = str(completion.get("glob", "") or "")
        self.completion_marker_template = str(completion.get("marker", "") or "")
        self.completion_marker_min_template = str(completion.get("marker_min", "") or "")
        self.completion_poll_s = completion.get_float("poll_s", self.poll_interval_s)
        self.completion_timeout_s = completion.get_float("timeout_s", self.timeout_s)
        # -- resume path: the raw checkpoint the next round starts from.
        self.resume_step_regex = str(self.cfg.get("resume_step_regex", "") or "")
        self.advance_steps = max(0, self.cfg.get_int("advance_steps", 0))
        lifecycle = self.cfg.section("lifecycle", required=False)
        self.alive_command = lifecycle.get("alive_command", []) or []
        self.stop_command = lifecycle.get("stop_command", []) or []
        self.max_attempts = max(1, lifecycle.get_int("max_attempts", 1))
        self.stall_s = lifecycle.get_float("stall_s", 0.0)
        self.startup_grace_s = lifecycle.get_float("startup_grace_s", 90.0)
        release = lifecycle.section("release_probe", required=False)
        self.release_command = release.get("command", []) or []
        self.release_interval_s = release.get_float("interval_s", 15.0)
        self.release_timeout_s = release.get_float("timeout_s", 600.0)
        # -- metrics: JSONL file (default) or a console log parsed with regexes.
        metrics = self.cfg.section("metrics", required=False)
        self.metrics_source = str(metrics.get("source", "jsonl") or "jsonl")
        if self.metrics_source not in {"jsonl", "log"}:
            raise AdapterError("trainer.metrics.source must be 'jsonl' or 'log'")
        self.metrics_log_template = str(metrics.get("log_path", "") or "")
        self.step_regex = str(metrics.get("step_regex", r"step:(\d+)") or r"step:(\d+)")
        self.log_regex = str(
            metrics.get("log_regex", r"([A-Za-z0-9_./@\-]+):([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)")
            or r"([A-Za-z0-9_./@\-]+):([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"
        )
        if self.detach and not self.completion_glob:
            raise AdapterError("trainer.detach requires completion.glob so the round can finish")
        strict = bool(getattr(self.runtime, "strict", False))
        check_keys(self.cfg, _COMMAND_TRAINER_KEYS, where="trainer", logger=self.logger, strict=strict)
        for section, allowed, where in (
            (completion, _COMPLETION_KEYS, "trainer.completion"),
            (lifecycle, _LIFECYCLE_KEYS, "trainer.lifecycle"),
            (release, _RELEASE_PROBE_KEYS, "trainer.lifecycle.release_probe"),
            (metrics, _METRICS_KEYS, "trainer.metrics"),
            (export_cfg, _EXPORT_KEYS, "trainer.export"),
        ):
            check_keys(section, allowed, where=where, logger=self.logger, strict=strict)
        self._proc = None

    def train(self, spec: TrainingSpec, observer: Callable[[dict[str, Any]], Any] | None = None) -> TrainingResult:
        started = time.time()
        variables = self._variables(spec)
        if self.detach:
            templates = " ".join(
                [
                    self.completion_glob,
                    self.completion_marker_template,
                    self.completion_marker_min_template,
                ]
            )
            if "{target_step}" in templates and variables.get("target_step") == "":
                raise AdapterError(
                    "trainer.detach: completion uses {target_step} but no resume step was found. "
                    "Set checkpoint.initial.metrics.resume_path to a path like "
                    "'.../global_step_120' (or keep it on the previous checkpoint) and "
                    "resume_step_regex, or use a completion.glob without {target_step}."
                )
        output_dir = Path(format_template(self.output_dir_template, variables))
        metrics_path = Path(format_template(self.metrics_path_template, variables))
        if not output_dir.is_absolute():
            output_dir = spec.work_dir / output_dir
        if not metrics_path.is_absolute():
            metrics_path = spec.work_dir / metrics_path
        log_metrics_path: Path | None = None
        if self.metrics_source == "log":
            log_metrics_path = Path(
                format_template(self.metrics_log_template or "{work_dir}/train.log", variables)
            )
            if not log_metrics_path.is_absolute():
                log_metrics_path = spec.work_dir / log_metrics_path
        log_path = spec.work_dir / "train.log"
        variables.update(
            {
                "output_dir": str(output_dir),
                "metrics_path": str(metrics_path),
                "log_path": str(log_metrics_path or log_path),
            }
        )
        command = format_template(self.command, variables)
        command = self._with_extra_args(command, variables)
        spec.work_dir.mkdir(parents=True, exist_ok=True)
        if self.detach:
            return self._train_detached(
                spec, observer, started, variables, output_dir, metrics_path,
                log_metrics_path, log_path, command,
            )
        return self._train_blocking(
            spec, observer, started, variables, output_dir, metrics_path,
            log_metrics_path, log_path, command,
        )

    def _with_extra_args(self, command: Any, variables: dict[str, Any]) -> Any:
        """Append ``trainer.extra_args`` to the command, expanding placeholders."""
        if not self.extra_args:
            return command
        extra = [str(format_template(value, variables)) for value in self.extra_args]
        if isinstance(command, list):
            return [*command, *extra]
        return " ".join([str(command), *(shlex.quote(value) for value in extra)])

    def _variables(self, spec: TrainingSpec) -> dict[str, Any]:
        resume_path = str(spec.checkpoint.metrics.get("resume_path") or "")
        resume_step = self._resume_step(resume_path)
        target_step = (
            resume_step + self.advance_steps
            if resume_step is not None and self.advance_steps
            else None
        )
        variables: dict[str, Any] = {
            "dataset_dir": spec.dataset.path,
            "train_path": spec.dataset.train_path,
            "val_path": spec.dataset.val_path,
            "reward_spec": spec.dataset.reward_spec_path,
            "model_path": spec.checkpoint.model_path,
            "checkpoint_id": spec.checkpoint.id,
            "round": spec.round,
            "run_dir": str(self.runtime.run_dir),
            "repo_root": str(self.runtime.repo_root),
            "reward_function": (
                str(self.runtime.path(self.reward_function)) if self.reward_function else ""
            ),
            "work_dir": str(spec.work_dir),
            "seed": spec.seed,
            "resume_path": resume_path,
            "resume_step": resume_step if resume_step is not None else "",
            "target_step": target_step if target_step is not None else "",
        }
        variables.update(spec.params)
        variables.update({f"override_{key}": value
                          for key, value in spec.params.get("overrides", {}).items()})
        if spec.teacher is not None:
            variables["teacher_model_path"] = spec.teacher.model_path
            variables["teacher_checkpoint_id"] = spec.teacher.id
        return variables

    def _resume_step(self, resume_path: str) -> int | None:
        if not resume_path or not self.resume_step_regex:
            return None
        match = re.search(self.resume_step_regex, resume_path)
        if not match:
            return None
        try:
            return int(match.group(1))
        except (IndexError, ValueError):
            return None

    def _train_blocking(
        self,
        spec: TrainingSpec,
        observer: Callable[[dict[str, Any]], Any] | None,
        started: float,
        variables: dict[str, Any],
        output_dir: Path,
        metrics_path: Path,
        log_metrics_path: Path | None,
        log_path: Path,
        command: str | list[str],
    ) -> TrainingResult:
        proc, log_handle = self.runtime.executor.start(
            command,
            cwd=spec.work_dir,
            env=format_template(self.env, variables),
            log_path=log_path,
            label="trainer.run",
        )
        self._proc = proc
        tailer = _MetricsTailer(
            metrics_path, log_metrics_path, self.metric_aliases, self.step_regex, self.log_regex
        )
        tailed: list[dict[str, Any]] = []
        status = "completed"
        error: str | None = None
        deadline = started + self.timeout_s if self.timeout_s > 0 else None
        try:
            while True:
                for record in tailer.read():
                    tailed.append(record)
                    if _notify(observer, record) == "stop":
                        status = "stopped_by_monitor"
                        _terminate(proc)
                        break
                if status == "stopped_by_monitor":
                    break
                if proc.poll() is not None:
                    break
                if deadline is not None and time.time() > deadline:
                    status = "timeout"
                    error = f"training exceeded {self.timeout_s}s"
                    _terminate(proc)
                    break
                time.sleep(self.poll_interval_s)
        finally:
            log_handle.close()
            self._proc = None
        # Drain anything written between the last poll and exit.
        tailed.extend(tailer.read())
        if proc.returncode not in (0, None) and status == "completed":
            status = "failed"
            error = f"trainer exited with code {proc.returncode}"
        self._release_probe(variables)
        best = _best_record(tailed, self.best_metric)
        raw_checkpoint = self._resolve_checkpoint(output_dir, variables, best)
        if (
            raw_checkpoint is None
            and status in {"completed", "stopped_by_monitor"}
            and (self.checkpoint_glob or self.checkpoint_subdir or self.checkpoint_path_template)
        ):
            status = "failed"
            error = f"no checkpoint matched in {output_dir}"
        return self._finalize_result(
            spec, started, variables, log_path, command, status, error, tailed, raw_checkpoint
        )

    def _train_detached(
        self,
        spec: TrainingSpec,
        observer: Callable[[dict[str, Any]], Any] | None,
        started: float,
        variables: dict[str, Any],
        output_dir: Path,
        metrics_path: Path,
        log_metrics_path: Path | None,
        log_path: Path,
        command: str | list[str],
    ) -> TrainingResult:
        tailer = _MetricsTailer(
            metrics_path, log_metrics_path, self.metric_aliases, self.step_regex, self.log_regex
        )
        tailed: list[dict[str, Any]] = []
        completed, final_checkpoint = self._completion_state(output_dir, variables)
        status = "completed" if completed else "running"
        error: str | None = None
        deadline = started + self.completion_timeout_s if self.completion_timeout_s > 0 else None
        attempts = 0
        while not completed and status == "running":
            if attempts >= self.max_attempts:
                status = "failed"
                error = "trainer did not reach its completion signal"
                break
            attempts += 1
            attached = bool(self.alive_command) and self._command_ok(self.alive_command, variables)
            proc = None
            if attached:
                self.logger.info("attaching to a running trainer for round %s", spec.round)
            else:
                proc, log_handle = self.runtime.executor.start(
                    command,
                    cwd=spec.work_dir,
                    env=format_template(self.env, variables),
                    log_path=log_path,
                    label="trainer.run",
                )
                log_handle.close()
                self._proc = proc
            last_size = tailer.size
            last_growth = time.time()
            retry = False
            while True:
                for record in tailer.read():
                    tailed.append(record)
                    if _notify(observer, record) == "stop":
                        status = "stopped_by_monitor"
                        self._stop_training(variables)
                        break
                if status == "stopped_by_monitor":
                    break
                completed, candidate = self._completion_state(output_dir, variables)
                if completed:
                    final_checkpoint = candidate
                    if proc is not None and proc.poll() is None:
                        _terminate(proc)
                    self._stop_training(variables)
                    break
                if deadline is not None and time.time() > deadline:
                    status = "timeout"
                    error = f"training did not finish within {self.completion_timeout_s}s"
                    self._stop_training(variables)
                    break
                if tailer.size > last_size:
                    last_size = tailer.size
                    last_growth = time.time()
                alive = (
                    self._command_ok(self.alive_command, variables)
                    if self.alive_command
                    else (proc is not None and proc.poll() is None)
                )
                if not alive and time.time() - last_growth > self.startup_grace_s:
                    self.logger.warning(
                        "trainer stopped before the completion signal (attempt %d/%d)",
                        attempts,
                        self.max_attempts,
                    )
                    self._stop_training(variables)
                    retry = True
                    break
                if self.stall_s > 0 and time.time() - last_growth > self.stall_s:
                    self.logger.warning("no trainer progress for %.0fs", self.stall_s)
                    self._stop_training(variables)
                    retry = True
                    break
                time.sleep(max(0.05, self.completion_poll_s))
            if not retry:
                break
        if completed:
            status = "completed"
            error = None
        elif status == "running":
            status = "failed"
            error = error or "trainer did not reach its completion signal"
        best = _best_record(tailed, self.best_metric)
        raw_checkpoint = (
            final_checkpoint if completed else self._resolve_checkpoint(output_dir, variables, best)
        )
        if (
            raw_checkpoint is None
            and status in {"completed", "stopped_by_monitor"}
            and (self.checkpoint_glob or self.checkpoint_subdir or self.checkpoint_path_template)
        ):
            status = "failed"
            error = error or f"no checkpoint matched in {output_dir}"
        return self._finalize_result(
            spec, started, variables, log_path, command, status, error, tailed, raw_checkpoint
        )

    def _completion_state(
        self, output_dir: Path, variables: dict[str, Any]
    ) -> tuple[bool, Path | None]:
        """True once the configured final artifact (and marker) exists."""
        if not self.completion_glob:
            return False, None
        template_vars = {**variables, "output_dir": str(output_dir)}
        pattern = str(format_template(self.completion_glob, template_vars))
        matches = [path for path in output_dir.glob(pattern) if path.exists()]
        if not matches:
            return False, None
        candidate = max(matches, key=_checkpoint_sort_key)
        if self.completion_marker_template:
            marker = Path(str(format_template(self.completion_marker_template, template_vars)))
            if not marker.exists():
                return False, candidate
            if self.completion_marker_min_template:
                minimum_text = str(format_template(self.completion_marker_min_template, template_vars))
                try:
                    minimum = float(minimum_text)
                    value = float(marker.read_text(encoding="utf-8").strip())
                except (OSError, ValueError):
                    pass
                else:
                    if value < minimum:
                        return False, candidate
        return True, candidate

    def _command_ok(self, command: Any, variables: dict[str, Any]) -> bool:
        """Exit-code probe used for liveness and resource release."""
        if not command:
            return False
        try:
            outcome = self.runtime.executor.run(
                format_template(command, variables),
                cwd=self.runtime.run_dir,
                timeout=max(10.0, min(120.0, self.poll_interval_s * 6)),
                label="trainer.lifecycle",
                check=False,
            )
        except Exception:  # noqa: BLE001 - a probe must not kill training
            return False
        return outcome.returncode == 0

    def _stop_training(self, variables: dict[str, Any]) -> None:
        if self.stop_command:
            try:
                self.runtime.executor.run(
                    format_template(self.stop_command, variables),
                    cwd=self.runtime.run_dir,
                    timeout=120.0,
                    label="trainer.stop",
                    check=False,
                )
            except Exception as exc:  # noqa: BLE001 - stopping is best effort
                self.logger.warning("trainer stop command failed: %s", exc)
        self._release_probe(variables)

    def _release_probe(self, variables: dict[str, Any]) -> None:
        if not self.release_command:
            return
        poll_command(
            self.runtime.executor,
            self.release_command,
            variables,
            cwd=self.runtime.run_dir,
            interval_s=self.release_interval_s,
            timeout_s=self.release_timeout_s,
            label="trainer.lifecycle",
            logger=self.logger,
            timeout_message=(
                f"resource release probe still busy after {self.release_timeout_s:.0f}s"
            ),
        )

    def _finalize_result(
        self,
        spec: TrainingSpec,
        started: float,
        variables: dict[str, Any],
        log_path: Path,
        command: str | list[str],
        status: str,
        error: str | None,
        tailed: list[dict[str, Any]],
        raw_checkpoint: Path | None,
    ) -> TrainingResult:
        duration = time.time() - started
        best = _best_record(tailed, self.best_metric)
        gpu_hours = (duration / 3600.0) * self.gpu_count if self.gpu_count else 0.0
        checkpoint_path = str(raw_checkpoint) if raw_checkpoint is not None else None
        export_info: dict[str, Any] = {}
        if (
            self.export_command
            and raw_checkpoint is not None
            and status in {"completed", "stopped_by_monitor"}
        ):
            export_dir = Path(format_template(self.export_dir_template, variables))
            if not export_dir.is_absolute():
                export_dir = spec.work_dir / export_dir
            variables.update(
                checkpoint_path=str(raw_checkpoint),
                export_dir=str(export_dir),
                export_path=str(export_dir),
            )
            export_command = format_template(self.export_command, variables)
            try:
                outcome = self.runtime.executor.run(
                    export_command,
                    cwd=spec.work_dir,
                    env=format_template(self.export_env, variables),
                    timeout=self.export_timeout_s if self.export_timeout_s > 0 else None,
                    label="trainer.export",
                    check=True,
                )
            except Exception as exc:  # noqa: BLE001 - surface as a failed attempt
                status = "failed"
                error = f"checkpoint export failed: {exc}"
                checkpoint_path = None
                export_info = {
                    "command": " ".join(map(str, export_command))
                    if isinstance(export_command, list) else str(export_command),
                    "output_dir": str(export_dir),
                    "ok": False,
                    "error": str(exc),
                }
            else:
                if export_dir.exists():
                    # Some verl versions write the HF view into a huggingface/
                    # subdirectory of target_dir; serve whichever has config.json.
                    export_root = (
                        export_dir / "huggingface"
                        if (export_dir / "huggingface" / "config.json").exists()
                        else export_dir
                    )
                    checkpoint_path = str(export_root.resolve())
                    export_info = {
                        "command": outcome.command,
                        "output_dir": str(export_dir),
                        "checkpoint_path": checkpoint_path,
                        "ok": True,
                    }
                    if self.export_sidecar:
                        self._write_sidecar(Path(checkpoint_path), export_dir, raw_checkpoint)
                else:
                    status = "failed"
                    error = f"checkpoint export produced no directory: {export_dir}"
                    checkpoint_path = None
                    export_info = {
                        "command": outcome.command,
                        "output_dir": str(export_dir),
                        "ok": False,
                        "error": error,
                    }
        return TrainingResult(
            job_id=f"train-r{spec.round:04d}-{int(started)}",
            status=status,
            checkpoint_path=checkpoint_path,
            metrics=tailed,
            best_metric=best,
            best_step=int(best["step"]) if best and "step" in best else None,
            num_steps=len(tailed),
            duration_s=duration,
            log_path=str(log_path),
            error=error,
            metadata={
                "dataset_id": spec.dataset.dataset_id,
                "checkpoint_in": spec.checkpoint.id,
                "raw_checkpoint_path": str(raw_checkpoint) if raw_checkpoint is not None else None,
                "resume_path": str(raw_checkpoint) if raw_checkpoint is not None else None,
                "metrics_records": len(tailed),
                "export": export_info,
                "gpu_hours": gpu_hours,
                "command": command if isinstance(command, str) else " ".join(command),
            },
        )

    def _write_sidecar(self, hf_dir: Path, export_dir: Path, raw_checkpoint: Path) -> None:
        sidecar = {
            "raw_checkpoint": str(raw_checkpoint),
            "hf_dir": str(hf_dir),
            "merged_at": now_iso(),
        }
        for target in {hf_dir, export_dir}:
            try:
                target.mkdir(parents=True, exist_ok=True)
                atomic_write_json(target / "rsi_source.json", sidecar)
            except OSError as exc:
                self.logger.warning("cannot write export sidecar in %s: %s", target, exc)

    def _resolve_checkpoint(
        self, output_dir: Path, variables: dict[str, Any], best: dict[str, Any] | None
    ) -> Path | None:
        """Pick the trained checkpoint directory a serving backend can load."""
        template_vars = {
            **variables,
            "output_dir": str(output_dir),
            "best_step": best.get("step", "") if best else "",
        }
        if self.checkpoint_path_template:
            candidate = Path(format_template(self.checkpoint_path_template, template_vars))
            if not candidate.is_absolute():
                candidate = output_dir / candidate
            return candidate if candidate.exists() else None
        if self.checkpoint_subdir:
            candidate = output_dir / format_template(self.checkpoint_subdir, template_vars)
            return candidate if candidate.exists() else None
        if self.checkpoint_glob:
            pattern = str(format_template(self.checkpoint_glob, template_vars))
            matches = [path for path in output_dir.glob(pattern) if path.exists()]
            return max(matches, key=_checkpoint_sort_key) if matches else None
        return output_dir if output_dir.exists() else None

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            _terminate(self._proc)
        self._proc = None


@register("trainer", "verl")
class VerlTrainer(CommandTrainer):
    """Verl preset. Behavior is fully defined by the command template."""


@register("trainer", "slime")
class SlimeTrainer(CommandTrainer):
    """Slime preset. Behavior is fully defined by the command template."""


class _MetricsTailer:
    """Incremental metrics reader for ``metrics.jsonl`` or a console log."""

    def __init__(
        self,
        jsonl_path: Path,
        log_path: Path | None,
        aliases: dict[str, Any] | None,
        step_regex: str,
        log_regex: str,
    ) -> None:
        self.jsonl_path = jsonl_path
        self.log_path = log_path
        self.aliases = aliases or {}
        self.step_pattern = re.compile(step_regex)
        self.log_pattern = re.compile(log_regex)
        self.offset = 0
        self.size = 0
        self.last_step: int | None = None

    def read(self) -> list[dict[str, Any]]:
        if self.log_path is not None:
            return self._read_log()
        records, offset = _read_appended_jsonl(self.jsonl_path, self.offset, self.aliases)
        self.offset = offset
        self.size = offset
        return records

    def _read_log(self) -> list[dict[str, Any]]:
        path = self.log_path
        if path is None or not path.exists():
            return []
        size = path.stat().st_size
        if size < self.offset:
            self.offset = 0  # rotated or truncated
        if size <= self.offset:
            self.size = size
            return []
        with path.open("rb") as handle:
            handle.seek(self.offset)
            chunk = handle.read()
        complete_end = chunk.rfind(b"\n") + 1
        if complete_end <= 0:
            self.size = size
            return []  # keep the half line for the next poll
        complete = chunk[:complete_end]
        self.offset += complete_end
        self.size = size
        records: list[dict[str, Any]] = []
        for line in complete.decode("utf-8", errors="replace").splitlines():
            head = line[:4000]
            step_match = self.step_pattern.search(head)
            if not step_match:
                continue
            try:
                step = int(step_match.group(1))
            except (IndexError, ValueError):
                continue
            if step == self.last_step:
                continue
            values: dict[str, float] = {}
            for key, value in self.log_pattern.findall(head):
                try:
                    values[key] = float(value)
                except ValueError:
                    continue
            if not values:
                continue
            self.last_step = step
            records.append({"step": step, "metrics": self._normalize(values)})
        return records

    def _normalize(self, metrics: dict[str, float]) -> dict[str, Any]:
        normalized: dict[str, Any] = dict(metrics)
        for canonical, aliases in self.aliases.items():
            names = [aliases] if isinstance(aliases, str) else aliases
            if canonical not in normalized:
                for name in names:
                    if name in metrics:
                        normalized[canonical] = metrics[name]
                        break
        return normalized


def _read_appended_jsonl(
    path: Path, offset: int, metric_aliases: dict[str, Any] | None = None
) -> tuple[list[dict[str, Any]], int]:
    if not path.exists():
        return [], offset
    with path.open("rb") as fh:
        fh.seek(offset)
        chunk = fh.read()
    if not chunk:
        return [], offset
    last_newline = chunk.rfind(b"\n")
    if last_newline < 0:
        return [], offset
    complete = chunk[: last_newline + 1]
    records: list[dict[str, Any]] = []
    for line in complete.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(raw, dict):
            continue
        metrics = raw.get("metrics") if isinstance(raw.get("metrics"), dict) else raw
        normalized = dict(metrics)
        for canonical, aliases in (metric_aliases or {}).items():
            aliases = [aliases] if isinstance(aliases, str) else aliases
            if canonical not in normalized:
                for alias in aliases:
                    if alias in metrics:
                        normalized[canonical] = metrics[alias]
                        break
        record = {"step": raw.get("step", raw.get("global_step", len(records) + 1)), "metrics": normalized}
        records.append(record)
    return records, offset + len(complete)


def _best_record(records: list[dict[str, Any]], metric: str) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    best_value = -math.inf
    for record in records:
        value = (record.get("metrics") or {}).get(metric)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) > best_value:
            best, best_value = record, float(value)
    return best


def _checkpoint_sort_key(path: Path) -> tuple[int, float, str]:
    """Latest step-named checkpoint first; non-numeric names fall back to mtime."""
    numbers = re.findall(r"\d+", path.name)
    step = int(numbers[-1]) if numbers else -1
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = 0.0
    return step, mtime, path.name


def _terminate(proc: Any) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except Exception:  # noqa: BLE001
        proc.kill()
