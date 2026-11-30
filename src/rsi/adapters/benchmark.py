from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

from rsi.adapters.templating import format_template
from rsi.core.config import check_keys
from rsi.core.errors import AdapterError
from rsi.core.interfaces import BenchmarkBackend
from rsi.core.jsonio import (
    atomic_write_json,
    now_iso,
    read_dict_lines,
    read_json,
    read_jsonl,
    stable_hash,
    write_jsonl,
)
from rsi.core.registry import register
from rsi.core.scoring import pass_at_k, score_text
from rsi.core.types import (
    BenchmarkItem,
    BenchmarkReport,
    ChatMessage,
    ChatRequest,
    Checkpoint,
    ItemResult,
)


def aggregate_items(
    items: list[ItemResult],
    *,
    samples_per_item: int = 1,
    pass_k: int = 1,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    capabilities: dict[str, list[float]] = {}
    subcapabilities: dict[str, list[float]] = {}
    for item in items:
        capabilities.setdefault(item.capability, []).append(item.score)
        if item.subcapability:
            key = f"{item.capability}.{item.subcapability}"
            subcapabilities.setdefault(key, []).append(item.score)
    cap_scores = {key: sum(vals) / len(vals) for key, vals in capabilities.items()}
    sub_scores = {key: sum(vals) / len(vals) for key, vals in subcapabilities.items()}
    mean_score = sum(item.score for item in items) / len(items) if items else 0.0
    pass_rate = sum(1 for item in items if item.passed) / len(items) if items else 0.0
    avg_len = sum(len(item.response) for item in items) / len(items) if items else 0.0
    aggregates = {
        "mean_score": mean_score,
        "pass_rate": pass_rate,
        "pass@1": pass_rate,
        "avg_response_len": avg_len,
        "num_items": float(len(items)),
    }
    if samples_per_item > 1:
        k = max(1, min(pass_k, samples_per_item))
        aggregates[f"pass@{k}"] = (
            sum(pass_at_k(samples_per_item, int(round(item.score * samples_per_item)), k) for item in items)
            / len(items)
            if items
            else 0.0
        )
    return cap_scores, sub_scores, aggregates


@register("benchmark", "mock")
class MockBenchmark(BenchmarkBackend):
    """Deterministic score curve keyed by checkpoint version.

    Config::

        type: mock
        items_per_capability: 6
        pass_threshold: 0.5
        max_gain_versions: 4
        capabilities:
          math.reasoning: {base: 0.42, gain: 0.08}
    """

    def __init__(self, runtime: Any, cfg: Any, **params: Any) -> None:
        super().__init__(runtime, cfg, **params)
        self.name = str(self.params.get("instance_name") or self.cfg.get("name", "mock"))
        self.items_per_capability = self.cfg.get_int("items_per_capability", 6)
        self.pass_threshold = self.cfg.get_float("pass_threshold", 0.5)
        self.max_gain_versions = self.cfg.get_int("max_gain_versions", 4)
        self.noise = self.cfg.get_float("noise", 0.005)
        self.capabilities_cfg = self.cfg.get_dict("capabilities", {})
        self.subcapabilities = [str(v) for v in self.cfg.get_list("subcapabilities", [])]
        self.primary_metric = str(self.cfg.get("primary_metric", "mean_score"))

    def evaluate(self, checkpoint: Checkpoint, round_no: int) -> BenchmarkReport:
        if not self.capabilities_cfg:
            raise AdapterError(f"MockBenchmark {self.name!r} has no capabilities configured")
        rng = self.runtime.rng("benchmark", self.name, checkpoint.id)
        items: list[ItemResult] = []
        for capability, raw in self.capabilities_cfg.items():
            spec = raw if isinstance(raw, dict) else {"base": float(raw)}
            base = float(spec.get("base", 0.4))
            gain = float(spec.get("gain", 0.08))
            version_gain = gain * min(checkpoint.version, self.max_gain_versions)
            for index in range(self.items_per_capability):
                noise = self.noise * (rng.random() * 2 - 1)
                score = max(0.0, min(1.0, base + version_gain + noise))
                sub = self.subcapabilities[index % len(self.subcapabilities)] if self.subcapabilities else ""
                items.append(
                    ItemResult(
                        item_id=f"{capability}#{index}",
                        capability=capability,
                        subcapability=sub,
                        score=score,
                        passed=score >= self.pass_threshold,
                        response="mock response " + ("x" * int(80 + rng.random() * 120)),
                        num_samples=1,
                        latency_s=0.01,
                        metadata={"difficulty": float(spec.get("difficulty", 0.5))},
                    )
                )
        cap_scores, sub_scores, aggregates = aggregate_items(items)
        aggregates[f"pass@{1}"] = aggregates["pass_rate"]
        return BenchmarkReport(
            benchmark=self.name,
            checkpoint_id=checkpoint.id,
            round=round_no,
            items=items,
            capabilities=cap_scores,
            subcapabilities=sub_scores,
            aggregates=aggregates,
            num_items=len(items),
            primary_metric=self.primary_metric,
            started_at=now_iso(),
            finished_at=now_iso(),
            metadata={"mock": True, "checkpoint_version": checkpoint.version},
        )


@register("benchmark", "jsonl")
class JsonlBenchmark(BenchmarkBackend):
    """Evaluate a local JSONL benchmark through the policy endpoint."""

    def __init__(self, runtime: Any, cfg: Any, **params: Any) -> None:
        super().__init__(runtime, cfg, **params)
        self.name = str(self.params.get("instance_name") or self.cfg.get("name", "jsonl"))
        self.path = self.runtime.path(self.cfg.require("path").get("path"))
        self.max_items = self.cfg.get_int("max_items", 0)
        self.samples_per_item = self.cfg.get_int("samples_per_item", 1)
        self.k = self.cfg.get_int("k", self.samples_per_item)
        self.temperature = self.cfg.get_float("temperature", 0.7)
        self.max_tokens = self.cfg.get_int("max_tokens", 1024)
        self.default_scorer = str(self.cfg.get("scorer", "contains"))
        self.pass_threshold = self.cfg.get_float("pass_threshold", 0.5)
        self.primary_metric = str(self.cfg.get("primary_metric", "mean_score"))
        self.store_responses = self.cfg.get_bool("store_responses", False)
        self.url = str(self.cfg.get("url", ""))
        self.description = str(self.cfg.get("description", ""))

    def _load_items(self) -> list[BenchmarkItem]:
        rows = read_jsonl(self.path)
        if self.max_items > 0:
            rows = rows[: self.max_items]
        items: list[BenchmarkItem] = []
        for index, row in enumerate(rows):
            prompt = str(row.get("prompt") or "")
            messages = row.get("messages") or []
            if not prompt and messages:
                prompt = str(messages[-1].get("content", ""))
            items.append(
                BenchmarkItem(
                    id=str(row.get("id", f"item-{index}")),
                    prompt=prompt,
                    capability=str(row.get("capability", "general")),
                    subcapability=str(row.get("subcapability", "")),
                    reference=row.get("reference"),
                    scorer=str(row.get("scorer", self.default_scorer)),
                    metadata=dict(row.get("metadata") or {}),
                )
            )
        return items

    def evaluate(self, checkpoint: Checkpoint, round_no: int) -> BenchmarkReport:
        inference = self.runtime.inference()
        inference.ensure(checkpoint)
        items = self._load_items()
        results: list[ItemResult] = []
        started = now_iso()
        for index, item in enumerate(items):
            request = ChatRequest(
                messages=[ChatMessage(role="user", content=item.prompt)],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                n=max(1, self.samples_per_item),
            )
            try:
                response = inference.chat(request)
                scores = [
                    score_text(text, item.reference, item.scorer, item.metadata) for text in response.texts
                ]
                score = sum(scores) / len(scores) if scores else 0.0
                best = max(scores) if scores else 0.0
                results.append(
                    ItemResult(
                        item_id=item.id,
                        capability=item.capability,
                        subcapability=item.subcapability,
                        score=score,
                        passed=best >= self.pass_threshold,
                        response=(response.texts[0] if response.texts else "")[: 4000 if self.store_responses else 500],
                        expected=item.reference,
                        num_samples=len(response.texts),
                        latency_s=response.latency_s,
                        metadata=dict(item.metadata),
                    )
                )
            except Exception as exc:  # noqa: BLE001 - one bad item should not kill the eval
                results.append(
                    ItemResult(
                        item_id=item.id,
                        capability=item.capability,
                        subcapability=item.subcapability,
                        score=0.0,
                        passed=False,
                        expected=item.reference,
                        error=str(exc)[:1000],
                        metadata=dict(item.metadata),
                    )
                )
            if (index + 1) % 20 == 0:
                self.logger.info("benchmark %s: %d/%d items", self.name, index + 1, len(items))
        cap_scores, sub_scores, aggregates = aggregate_items(
            results, samples_per_item=max(1, self.samples_per_item), pass_k=self.k
        )
        return BenchmarkReport(
            benchmark=self.name,
            checkpoint_id=checkpoint.id,
            round=round_no,
            items=results,
            capabilities=cap_scores,
            subcapabilities=sub_scores,
            aggregates=aggregates,
            num_items=len(results),
            primary_metric=self.primary_metric,
            started_at=started,
            finished_at=now_iso(),
            url=self.url,
            description=self.description,
            capability_coverage=sorted({item.capability for item in items}),
            metadata={"path": str(self.path)},
        )


@register("benchmark", "evalscope")
class EvalScopeBenchmark(BenchmarkBackend):
    """Adapter boundary for EvalScope or any CLI evaluator producing JSON.

    The command may use ``{base_url}``, ``{model}``, ``{checkpoint_path}``,
    ``{output_dir}``, ``{round}`` and ``{seed}``. The JSON output is read from
    ``output_path`` and flattened into per-benchmark scores.
    """

    def __init__(self, runtime: Any, cfg: Any, **params: Any) -> None:
        super().__init__(runtime, cfg, **params)
        self.name = str(self.params.get("instance_name") or self.cfg.get("name", "evalscope"))
        self.command = self.cfg.get("command")
        if not self.command:
            raise AdapterError("evalscope benchmark requires 'command'")
        self.output_path_template = str(self.cfg.get("output_path", "{output_dir}/results.json"))
        self.timeout_s = self.cfg.get_float("timeout_s", 7200.0)
        self.capability_map = self.cfg.get_dict("capability_map", {})
        self.pass_threshold = self.cfg.get_float("pass_threshold", 0.5)
        self.primary_metric = str(self.cfg.get("primary_metric", "mean_score"))
        self.env = self.cfg.get_dict("env", {})
        self.url = str(self.cfg.get("url", ""))
        self.description = str(self.cfg.get("description", ""))

    def evaluate(self, checkpoint: Checkpoint, round_no: int) -> BenchmarkReport:
        endpoint = self.runtime.inference().ensure(checkpoint)
        output_dir = self.runtime.artifacts.stage_dir(round_no, "collect") / f"bench-{self.name}"
        output_dir.mkdir(parents=True, exist_ok=True)
        variables = {
            "base_url": endpoint.base_url,
            "model": endpoint.model,
            "checkpoint_path": checkpoint.model_path,
            "output_dir": str(output_dir),
            "round": round_no,
            "seed": self.runtime.seed,
        }
        command = format_template(self.command, variables)
        output_path = Path(format_template(self.output_path_template, variables))
        self.runtime.executor.run(
            command,
            cwd=self.runtime.run_dir,
            env=self.env,
            timeout=self.timeout_s,
            label=f"benchmark.{self.name}",
            check=True,
        )
        if not output_path.exists():
            raise AdapterError(f"EvalScope did not write results to {output_path}")
        raw = read_json(output_path)
        metrics = raw.get("results") or raw.get("metrics") or raw
        if not isinstance(metrics, dict):
            raise AdapterError("EvalScope output must contain a results mapping")
        items: list[ItemResult] = []
        for metric_name, value in metrics.items():
            score = _extract_score(value)
            if score is None:
                continue
            if score > 1.5:
                score /= 100.0
            capability = str(self.capability_map.get(metric_name, metric_name))
            items.append(
                ItemResult(
                    item_id=str(metric_name),
                    capability=capability,
                    score=max(0.0, min(1.0, score)),
                    passed=score >= self.pass_threshold,
                    num_samples=1,
                )
            )
        if not items:
            raise AdapterError("No numeric scores found in EvalScope output")
        cap_scores, sub_scores, aggregates = aggregate_items(items)
        return BenchmarkReport(
            benchmark=self.name,
            checkpoint_id=checkpoint.id,
            round=round_no,
            items=items,
            capabilities=cap_scores,
            subcapabilities=sub_scores,
            aggregates=aggregates,
            num_items=len(items),
            primary_metric=self.primary_metric,
            started_at=now_iso(),
            finished_at=now_iso(),
            url=self.url,
            description=self.description,
            capability_coverage=sorted({item.capability for item in items}),
            metadata={"results_path": str(output_path)},
        )


@register("benchmark", "jsonl_scores")
class JsonlScoresBenchmark(BenchmarkBackend):
    """Evaluate with an external command that writes one scored row per task.

    Unlike :class:`EvalScopeBenchmark` (one item per aggregate) this keeps the
    per-task rows, so validation can compare the incumbent and the candidate on
    the exact same item ids and aggregate with item weighting. The command gets
    ``{base_url}``, ``{model}``, ``{checkpoint_path}``, ``{output_dir}``,
    ``{round}`` and ``{seed}``; it must write the JSONL named by ``scores_path``
    with ``item_id`` and ``score`` per line (``task_type``/``source`` optional,
    used to resolve the RSI capability).

    ``cache_dir`` makes repeated evaluations of the same checkpoint free: the
    file name is the hash of ``checkpoint.model_path``, which is stable across
    rounds and processes (useful when the incumbent was already measured as the
    previous round's candidate).
    """

    allowed_keys = {
        "type",
        "name",
        "command",
        "scores_path",
        "timeout_s",
        "pass_threshold",
        "min_capability_items",
        "primary_metric",
        "env",
        "capability_map",
        "cache_dir",
        "cache_tag",
    }

    def __init__(self, runtime: Any, cfg: Any, **params: Any) -> None:
        super().__init__(runtime, cfg, **params)
        self.name = str(self.params.get("instance_name") or self.cfg.get("name", "jsonl_scores"))
        self.command = self.cfg.get("command")
        if not self.command:
            raise AdapterError("jsonl_scores benchmark requires 'command'")
        self.scores_path_template = str(self.cfg.get("scores_path", "{output_dir}/scores.jsonl"))
        self.timeout_s = self.cfg.get_float("timeout_s", 14400.0)
        self.pass_threshold = self.cfg.get_float("pass_threshold", 0.9)
        self.min_capability_items = self.cfg.get_int("min_capability_items", 0)
        self.primary_metric = str(self.cfg.get("primary_metric", "mean_score"))
        self.env = self.cfg.get_dict("env", {})
        self.capability_map = self.cfg.get_dict("capability_map", {})
        #: Extra cache-key part so two backends never share a report file.
        self.cache_tag = str(self.cfg.get("cache_tag", "") or "")
        cache_dir = str(self.cfg.get("cache_dir", "") or "")
        self.cache_dir = Path(runtime.path(cache_dir)) if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        check_keys(
            self.cfg,
            self.allowed_keys,
            where=f"benchmark.{self.name}",
            logger=self.logger,
            strict=bool(getattr(self.runtime, "strict", False)),
        )

    def evaluate(self, checkpoint: Checkpoint, round_no: int) -> BenchmarkReport:
        cached = self._load_cache(checkpoint, round_no)
        if cached is not None:
            self.logger.info("benchmark %s: reusing cached scores for %s", self.name, checkpoint.id)
            return cached
        endpoint = self.runtime.inference().ensure(checkpoint)
        output_dir = self.runtime.artifacts.stage_dir(round_no, "collect") / f"bench-{self.name}"
        output_dir.mkdir(parents=True, exist_ok=True)
        variables = {
            "base_url": endpoint.base_url,
            "model": endpoint.model,
            "checkpoint_path": checkpoint.model_path,
            "checkpoint_id": checkpoint.id,
            "output_dir": str(output_dir),
            "round": round_no,
            "seed": self.runtime.seed,
        }
        command = format_template(self.command, variables)
        started = now_iso()
        self.runtime.executor.run(
            command,
            cwd=self.runtime.run_dir,
            env=format_template(self.env, variables),
            timeout=self.timeout_s,
            label=f"benchmark.{self.name}",
            check=True,
        )
        scores_path = Path(format_template(self.scores_path_template, variables))
        if not scores_path.exists():
            raise AdapterError(f"{self.name} did not write scores to {scores_path}")
        items: list[ItemResult] = []
        prompts: dict[str, str] = {}
        for index, row in enumerate(read_jsonl(scores_path)):
            if not isinstance(row, dict):
                continue
            item = self._item_from_row(row, index)
            if item is None:
                continue
            prompt = str(row.get("prompt") or "")[:4000]
            if prompt:
                prompts[item.item_id] = prompt
            items.append(item)
        return self._finalize_items(
            items,
            started,
            checkpoint,
            round_no,
            {"scores_path": str(scores_path), "model_path": checkpoint.model_path, "prompts": prompts},
        )

    def _item_from_row(self, row: dict[str, Any], index: int) -> ItemResult | None:
        item_id = str(row.get("item_id") or row.get("id") or f"item-{index}")
        score = row.get("score")
        if not isinstance(score, (int, float)) or isinstance(score, bool):
            return None
        return ItemResult(
            item_id=item_id,
            capability=self._capability(row),
            subcapability=str(row.get("source") or row.get("subcapability") or ""),
            score=max(0.0, min(1.0, float(score))),
            passed=float(score) >= self.pass_threshold,
            response=str(row.get("response") or "")[:4000],
            expected=row.get("expected"),
            num_samples=int(row.get("num_samples") or 1),
            error=row.get("error"),
            metadata={"task_type": row.get("task_type", "")},
        )

    def _finalize_items(
        self,
        items: list[ItemResult],
        started: str,
        checkpoint: Checkpoint,
        round_no: int,
        metadata: dict[str, Any],
    ) -> BenchmarkReport:
        if not items:
            where = metadata.get("scores_path") or metadata.get("progress_path") or ""
            raise AdapterError(f"{self.name} produced no numeric scores ({where})")
        if self.min_capability_items > 0:
            # A 6-row capability flips 0.17 on one rollout; gating on it would
            # reject good candidates at random. Keep the large groups only.
            counts: dict[str, int] = {}
            for item in items:
                counts[item.capability] = counts.get(item.capability, 0) + 1
            dropped = {name for name, count in counts.items() if count < self.min_capability_items}
            if dropped:
                self.logger.info("benchmark %s: skipping thin capabilities %s", self.name, sorted(dropped))
                items = [item for item in items if item.capability not in dropped]
        cap_scores, sub_scores, aggregates = aggregate_items(
            items, samples_per_item=max(1, int(items[0].num_samples)), pass_k=1
        )
        report = BenchmarkReport(
            benchmark=self.name,
            checkpoint_id=checkpoint.id,
            round=round_no,
            items=items,
            capabilities=cap_scores,
            subcapabilities=sub_scores,
            aggregates=aggregates,
            num_items=len(items),
            primary_metric=self.primary_metric,
            started_at=started,
            finished_at=now_iso(),
            capability_coverage=sorted(cap_scores),
            metadata=metadata,
        )
        self._save_cache(checkpoint, report)
        return report

    def _capability(self, row: dict[str, Any]) -> str:
        if row.get("capability"):
            return str(self.capability_map.get(str(row["capability"]), row["capability"]))
        task_type = str(row.get("task_type") or "")
        source = str(row.get("source") or "")
        try:
            from rsi.adapters.verl_agentic_rl import capability_for

            return capability_for(source, task_type)
        except Exception:  # noqa: BLE001 - unknown rows still count as one group
            return self.capability_map.get(task_type, f"agentic.unknown.{task_type or 'none'}")

    def _cache_path(self, checkpoint: Checkpoint) -> Path | None:
        if self.cache_dir is None:
            return None
        if self.cache_tag:
            digest = stable_hash(checkpoint.model_path, self.cache_tag, length=16)
        else:
            digest = stable_hash(checkpoint.model_path, length=16)
        return self.cache_dir / f"{digest}.json"

    def _load_cache(self, checkpoint: Checkpoint, round_no: int) -> BenchmarkReport | None:
        path = self._cache_path(checkpoint)
        if path is None or not path.exists():
            return None
        try:
            raw = read_json(path)
            items = [ItemResult(**row) for row in raw["items"]]
        except Exception:  # noqa: BLE001 - a corrupt cache is a miss
            return None
        cached_metadata = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
        return BenchmarkReport(
            benchmark=self.name,
            checkpoint_id=checkpoint.id,
            round=round_no,
            items=items,
            capabilities=dict(raw.get("capabilities") or {}),
            subcapabilities=dict(raw.get("subcapabilities") or {}),
            aggregates=dict(raw.get("aggregates") or {}),
            num_items=len(items),
            primary_metric=self.primary_metric,
            started_at=raw.get("started_at", ""),
            finished_at=raw.get("finished_at", ""),
            capability_coverage=list(raw.get("capability_coverage") or []),
            # Keep the rollout text: the LLM judge reads it, and a cached
            # incumbent would otherwise look like a scores file with no prompts.
            metadata={
                "cached": True,
                "model_path": checkpoint.model_path,
                "scores_path": cached_metadata.get("scores_path", ""),
                "prompts": dict(cached_metadata.get("prompts") or {}),
            },
        )

    def _save_cache(self, checkpoint: Checkpoint, report: BenchmarkReport) -> None:
        path = self._cache_path(checkpoint)
        if path is None:
            return
        atomic_write_json(path, report)


@register("benchmark", "rollout_scores")
class RolloutScoresBenchmark(JsonlScoresBenchmark):
    """Score a fixed validation set from rollout progress written by a command.

    The command only runs rollouts against ``{base_url}``; RSI maps every
    validation item id to a score (a missing rollout keeps the id and scores 0,
    so the incumbent and the candidate stay comparable) and writes the
    normalized per-item scores file.

    Config adds to ``jsonl_scores``:

    - ``val_path``: parquet or JSONL validation rows (``extra_info.task_id``).
    - ``progress_path``: one JSON row per scored prompt, default
      ``{output_dir}/progress.jsonl``; rows carry ``task_id`` and ``scores``.
    - ``dump_path``: optional rollout dump with prompt/answer text.
    - ``k``: rollouts per prompt (default 1); ``score``: ``mean`` (default) or
      ``pass_rate``.
    """

    allowed_keys = set(JsonlScoresBenchmark.allowed_keys) | {
        "val_path",
        "progress_path",
        "dump_path",
        "k",
        "score",
        "max_chars",
    }

    def __init__(self, runtime: Any, cfg: Any, **params: Any) -> None:
        super().__init__(runtime, cfg, **params)
        self.val_path_template = str(self.cfg.get("val_path", "") or "")
        if not self.val_path_template:
            raise AdapterError("rollout_scores benchmark requires 'val_path'")
        self.progress_path_template = str(
            self.cfg.get("progress_path", "{output_dir}/progress.jsonl")
        )
        self.dump_path_template = str(self.cfg.get("dump_path", "") or "")
        self.k = max(1, self.cfg.get_int("k", 1))
        self.score_kind = str(self.cfg.get("score", "mean") or "mean")
        if self.score_kind not in {"mean", "pass_rate"}:
            raise AdapterError("rollout_scores 'score' must be 'mean' or 'pass_rate'")
        self.max_chars = max(1, self.cfg.get_int("max_chars", 4000))
        configured_scores = self.cfg.get("scores_path", None)
        self.scores_path_template = (
            str(configured_scores)
            if configured_scores
            else "{output_dir}/{checkpoint_id}/scores.jsonl"
        )
        #: Keep rollouts at a different k from reusing a jsonl_scores report.
        self.cache_tag = str(self.cfg.get("cache_tag", "") or f"rollout_scores:k={self.k}")

    def evaluate(self, checkpoint: Checkpoint, round_no: int) -> BenchmarkReport:
        cached = self._load_cache(checkpoint, round_no)
        if cached is not None:
            self.logger.info("benchmark %s: reusing cached scores for %s", self.name, checkpoint.id)
            return cached
        endpoint = self.runtime.inference().ensure(checkpoint)
        output_dir = self.runtime.artifacts.stage_dir(round_no, "collect") / f"bench-{self.name}"
        output_dir.mkdir(parents=True, exist_ok=True)
        variables: dict[str, Any] = {
            "base_url": endpoint.base_url,
            "model": endpoint.model,
            "checkpoint_path": checkpoint.model_path,
            "checkpoint_id": checkpoint.id,
            "output_dir": str(output_dir),
            "round": round_no,
            "seed": self.runtime.seed,
            "k": self.k,
        }
        variables["val_path"] = format_template(self.val_path_template, variables)
        variables["progress_path"] = format_template(self.progress_path_template, variables)
        variables["dump_path"] = (
            format_template(self.dump_path_template, variables) if self.dump_path_template else ""
        )
        command = format_template(self.command, variables)
        started = now_iso()
        self.runtime.executor.run(
            command,
            cwd=self.runtime.run_dir,
            env=format_template(self.env, variables),
            timeout=self.timeout_s,
            label=f"benchmark.{self.name}",
            check=True,
        )
        val_path = Path(variables["val_path"])
        progress_path = Path(variables["progress_path"])
        val_rows = self._load_val_rows(val_path)
        if not val_rows:
            raise AdapterError(f"{self.name}: no validation rows in {val_path}")
        progress = self._load_progress(progress_path)
        if not progress:
            raise AdapterError(f"{self.name} wrote no progress rows to {progress_path}")
        dump = self._load_dump(Path(variables["dump_path"]) if variables["dump_path"] else None)

        rows: list[dict[str, Any]] = []
        items: list[ItemResult] = []
        prompts: dict[str, str] = {}
        missing = 0
        for index, val_row in enumerate(val_rows):
            extra = val_row.get("extra_info") if isinstance(val_row.get("extra_info"), dict) else {}
            item_id = str(
                val_row.get("item_id") or val_row.get("task_id") or extra.get("task_id") or ""
            )
            if not item_id:
                continue
            hit = progress.get(item_id) or {}
            scores = [
                float(value)
                for value in (hit.get("scores") or [])
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            ]
            if scores:
                if self.score_kind == "pass_rate":
                    score = sum(1 for value in scores if value >= self.pass_threshold) / len(scores)
                else:
                    score = sum(scores) / len(scores)
            else:
                score = 0.0
                missing += 1
            row: dict[str, Any] = {
                "item_id": item_id,
                "task_type": str(extra.get("task_type") or val_row.get("task_type") or ""),
                "source": str(extra.get("source") or val_row.get("source") or ""),
                "score": round(score, 6),
                "num_samples": len(scores) or self.k,
                "n_solve": (hit or {}).get("n_solve", 0),
            }
            record = dump.get(item_id)
            if record is not None:
                prompt = self._prompt_text(record)
                response = self._response_text(record)
                if prompt:
                    row["prompt"] = prompt
                if response:
                    row["response"] = response
            row["capability"] = self._capability(row)
            if row.get("prompt"):
                prompts[item_id] = str(row["prompt"])
            rows.append(row)
            item = self._item_from_row(row, index)
            if item is not None:
                items.append(item)
        if rows and missing == len(rows):
            raise AdapterError(
                f"{self.name}: no progress row matched a validation item id ({progress_path})"
            )
        if missing:
            self.logger.warning(
                "benchmark %s: %d/%d validation items had no rollout (scored 0)",
                self.name,
                missing,
                len(rows),
            )
        scores_path = Path(format_template(self.scores_path_template, variables))
        scores_path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(scores_path, rows)
        return self._finalize_items(
            items,
            started,
            checkpoint,
            round_no,
            {
                "scores_path": str(scores_path),
                "progress_path": str(progress_path),
                "model_path": checkpoint.model_path,
                "prompts": prompts,
                "missing": missing,
            },
        )

    def _load_val_rows(self, path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            raise AdapterError(f"rollout_scores val_path not found: {path}")
        if path.suffix.lower() == ".parquet":
            try:
                import pyarrow.parquet as pq
            except ImportError as exc:  # pragma: no cover - depends on the install
                raise AdapterError(
                    "pyarrow is required to read a parquet val_path; install pyarrow or use JSONL"
                ) from exc
            try:
                return [row for row in pq.read_table(path).to_pylist() if isinstance(row, dict)]
            except Exception as exc:  # noqa: BLE001 - surface the file name
                raise AdapterError(f"cannot read val parquet {path}: {exc}") from exc
        return read_dict_lines(path)

    def _load_progress(self, path: Path) -> dict[str, dict[str, Any]]:
        if not path.is_file():
            raise AdapterError(f"rollout_scores command wrote no progress file: {path}")
        rows: dict[str, dict[str, Any]] = {}
        for row in read_dict_lines(path):
            key = str(row.get("task_id") or row.get("item_id") or "")
            if key:
                rows[key] = row
        return rows

    def _load_dump(self, path: Path | None) -> dict[str, dict[str, Any]]:
        records: dict[str, dict[str, Any]] = {}
        if path is None or not path.is_file():
            return records
        for row in read_dict_lines(path):
            key = str(row.get("task_id") or row.get("item_id") or "")
            if key and key not in records:
                records[key] = row
        return records

    def _prompt_text(self, record: dict[str, Any]) -> str:
        messages = record.get("prompt")
        if not isinstance(messages, list):
            return ""
        parts = [
            str(message.get("content") or "")
            for message in messages
            if isinstance(message, dict) and message.get("role") == "user"
        ]
        return "\n".join(parts)[: self.max_chars]

    def _response_text(self, record: dict[str, Any]) -> str:
        text = record.get("final_answer")
        if not text:
            turns = record.get("turns")
            if isinstance(turns, list):
                for turn in reversed(turns):
                    if isinstance(turn, dict) and turn.get("assistant"):
                        text = turn.get("assistant")
                        break
        return str(text or "")[: self.max_chars]


def _extract_score(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, dict):
        for key in ("score", "mean_score", "accuracy", "acc", "pass@1", "pass_rate", "avg"):
            if key in value and isinstance(value[key], (int, float)):
                return float(value[key])
        for sub in value.values():
            extracted = _extract_score(sub)
            if extracted is not None:
                return extracted
    return None
