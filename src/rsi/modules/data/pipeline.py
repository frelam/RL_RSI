from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rsi.core.errors import ConfigError
from rsi.core.jsonio import atomic_write_json, read_jsonl, stable_hash
from rsi.core.types import (
    ChatMessage,
    Checkpoint,
    DataPlan,
    DataRequest,
    DataSample,
    DatasetArtifact,
    DefectReport,
    TaskSpec,
)
from rsi.modules.data.builder import JsonlDatasetBuilder  # noqa: F401 - registers plugin
from rsi.modules.data.collectors import (  # noqa: F401 - registers plugins
    AgenticSynthesisCollector,
    KnowledgeIngestCollector,
    RolloutReuseCollector,
    TextSynthesisCollector,
)
from rsi.modules.data.datasets import (
    fetch_dataset_rows,
    fill_dataset_quotas,
    rows_to_samples,
)
from rsi.modules.data.difficulty import (  # noqa: F401 - registers plugins
    CompositeDifficultyGrader,
    JudgeDifficultyGrader,
    PassRateDifficultyGrader,
    RuleDifficultyGrader,
)
from rsi.modules.data.filters import FilterPipeline
from rsi.modules.data.mixing import DiversitySampler, group_key
from rsi.modules.data.plan import DataPlanner
from rsi.modules.data.strategy import (
    DataStrategyPlanner,
    DatasetStrategy,
    allocate_quotas,
)


@dataclass
class DataContext:
    round: int
    runtime: Any
    state: Any
    collect_result: Any
    defects: DefectReport | None
    work_dir: Path
    checkpoint: Checkpoint | None = None
    plan: DataPlan | None = None
    rng: Any = None
    history: list[dict[str, Any]] = field(default_factory=list)
    target_distribution: dict[str, float] = field(default_factory=dict)
    dataset_selection: Any = None
    strategy: DatasetStrategy | None = None
    data_strategy: dict[str, Any] | None = None
    synthesis: dict[str, Any] = field(default_factory=dict)
    mixing_info: dict[str, Any] = field(default_factory=dict)
    mixing_groups: set[str] | None = None
    sampler_stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class DataPipelineResult:
    round: int
    plan: DataPlan
    dataset: DatasetArtifact | None
    generated: int
    filtered: int
    selected: int
    replayed: int = 0
    filter_stats: dict[str, Any] = field(default_factory=dict)
    mixing: dict[str, float] = field(default_factory=dict)
    mixing_info: dict[str, Any] = field(default_factory=dict)
    sampler_stats: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


def _capability_counts(samples: list[DataSample]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample.capability] = counts.get(sample.capability, 0) + 1
    return counts


def _dominant_ability(dataset: Any) -> str:
    abilities = getattr(dataset, "abilities", {}) or {}
    return max(abilities, key=lambda name: (abilities[name], name)) if abilities else "general"


def _selection_summary(selection: Any) -> dict[str, Any]:
    if selection is None:
        return {}
    return {
        "selected": [dataset.name for dataset in selection.datasets],
        "ratios": {name: float(value) for name, value in selection.ratios.items()},
        "uncovered": list(selection.uncovered),
        "target_distribution": dict(selection.stats.get("target_distribution", {})),
        "actual_distribution": dict(selection.stats.get("actual_distribution", {})),
        "gap": selection.stats.get("gap"),
        "longtail_gap": selection.stats.get("longtail_gap"),
        "diversity": selection.stats.get("diversity", {}),
    }


def _replay_quotas(shares: dict[str, float], total: int) -> dict[str, int]:
    exact = {name: share * total for name, share in shares.items()}
    quotas = {name: int(value) for name, value in exact.items()}
    remainder = total - sum(quotas.values())
    order = sorted(shares, key=lambda name: (exact[name] - quotas[name], name), reverse=True)
    for name in order[: max(0, remainder)]:
        quotas[name] += 1
    return quotas


class DataPipeline:
    """Plan -> generate -> filter -> grade -> mix -> build.

    One instance is created per loop so stateful filters (dedup) can persist
    across rounds. Every stage is a registry plugin; errors in one request do
    not abort the others.
    """

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime
        self.cfg = runtime.config.section("data", required=False)
        self.enabled = self.cfg.get_bool("enabled", True)
        self.planner = DataPlanner(runtime, self.cfg.section("plan", required=False))
        self.collectors: dict[str, Any] = {}
        for spec in self.cfg.specs("collectors"):
            name = str(spec.get("name") or spec["type"])
            try:
                child = self.cfg.section(f"collectors.{name}")
            except ConfigError:
                child = self.cfg.child(spec, name)
            kind = str(spec.get("kind") or name)
            self.collectors[kind] = runtime.build("data_collector", spec, child)
        if not self.collectors:
            raise ConfigError("data.collectors is empty")
        self.default_collector = str(self.cfg.get("default_collector", ""))
        self.filter_pipeline = FilterPipeline(runtime, self.cfg.section("filter", required=False))
        self.grader = runtime.build(
            "difficulty",
            self.cfg.plugin("difficulty", "rule"),
            self.cfg.section("difficulty", required=False),
        )
        self.mixer = runtime.build(
            "mixing",
            self.cfg.plugin("mixing", "static"),
            self.cfg.section("mixing", required=False),
        )
        self.sampler = DiversitySampler(runtime, self.cfg.section("mixing", required=False))
        self.builder = runtime.build(
            "dataset_builder",
            self.cfg.plugin("build", "jsonl"),
            self.cfg.section("build", required=False),
        )
        self.max_generated = self.cfg.get_int("max_generated", 512)
        self.strategy_planner = DataStrategyPlanner(
            runtime,
            self.cfg.section("strategy", required=False),
            default_count=self.max_generated,
        )
        self.strategy_synthesize = self.cfg.get_bool("strategy.review.synthesize", True)
        self.strategy_synthesis_collector = str(self.cfg.get("strategy.review.collector", "text"))
        self.strategy_synthesis_max = self.cfg.get_int("strategy.review.synthesis_max", 128)
        if self.strategy_synthesis_max < 0:
            raise ConfigError("data.strategy.review.synthesis_max must be non-negative")
        self.save_intermediate = self.cfg.get_bool("save_intermediate", False)
        self.replay_cfg = self.cfg.section("replay", required=False)
        self.replay_fraction = self.replay_cfg.get_float("fraction", 0.0)
        self.replay_rounds = max(0, self.replay_cfg.get_int("recent_rounds", 1))
        self.max_replay = max(0, self.replay_cfg.get_int("max_samples", 128))
        self.replay_strategy = str(self.replay_cfg.get("strategy", "uniform"))
        if not math.isfinite(self.replay_fraction) or not 0 <= self.replay_fraction < 1:
            raise ConfigError("data.replay.fraction must be within [0, 1)")
        if self.replay_strategy not in {"uniform", "target"}:
            raise ConfigError("data.replay.strategy must be 'uniform' or 'target'")
        self._last_replay_info: dict[str, Any] = {}
        # Distinct sample ids ever selected for training, and per round, so the
        # stop policy can measure epoch reuse across rounds.
        self._session_sample_ids: set[str] = set()
        self._round_sample_ids: dict[int, set[str]] = {}

    def validate(self) -> None:
        """Check every prompt referenced by collectors, filters and graders."""
        for collector in self.collectors.values():
            prompt_id = getattr(collector, "prompt_id", None)
            if prompt_id:
                self.runtime.prompt_hub.get(str(prompt_id))
        for _, sample_filter in self.filter_pipeline.filters:
            prompt_id = getattr(sample_filter, "prompt_id", None)
            if prompt_id:
                self.runtime.prompt_hub.get(str(prompt_id))
        prompt_id = getattr(self.grader, "prompt_id", None)
        if prompt_id:
            self.runtime.prompt_hub.get(str(prompt_id))
        self.strategy_planner.validate()

    def plan_task(self, task: TaskSpec, round_no: int = 0) -> DataPlan:
        """Expose task-to-dataset planning without starting a training run."""
        return self.planner.plan_task(task, type("TaskContext", (), {"round": round_no})())

    def collect_task(self, task: TaskSpec, round_no: int = 0) -> list[DataSample]:
        """Collect task-targeted rows from the configured dataset library."""
        plan = self.plan_task(task, round_no)
        collector = self.collectors.get("dataset")
        if collector is None:
            raise ConfigError("collect_task requires a data collector with kind 'dataset'")
        context = DataContext(
            round=round_no,
            runtime=self.runtime,
            state=None,
            collect_result=None,
            defects=None,
            work_dir=self.runtime.artifacts.stage_dir(round_no, "task-data"),
            plan=plan,
            rng=self.runtime.rng("task-data", task.id, round_no),
            target_distribution=dict(plan.metadata.get("target_distribution") or {}),
        )
        samples: list[DataSample] = []
        for request in plan.requests:
            samples.extend(collector.collect(request, context)[:request.count])
        return samples[:task.count]

    def run(
        self,
        round_no: int,
        defects: DefectReport,
        collect_result: Any,
        state: Any,
        *,
        checkpoint: Checkpoint | None = None,
        difficulty_shift: float | dict[str, float] = 0.0,
        reward_multiplier: float = 1.0,
        attempt: int = 0,
    ) -> DataPipelineResult:
        if not self.enabled:
            plan = DataPlan(round=round_no, strategy="disabled", notes="data.enabled=false")
            return DataPipelineResult(round_no, plan, None, 0, 0, 0)
        work_dir = self.runtime.artifacts.stage_dir(round_no, "synthesize")
        if attempt:
            work_dir = work_dir / f"attempt-{attempt}"
        context = DataContext(
            round=round_no,
            runtime=self.runtime,
            state=state,
            collect_result=collect_result,
            defects=defects,
            work_dir=work_dir,
            checkpoint=checkpoint,
            rng=self.runtime.rng("data", round_no, attempt),
            history=list(getattr(state, "history", []) or []),
            mixing_info={},
        )
        strategy: DatasetStrategy | None = None
        if self.strategy_planner.enabled:
            strategy = self.strategy_planner.plan(defects, context)
            context.strategy = strategy
            context.dataset_selection = strategy.selection
            context.data_strategy = strategy.summary()
            plan = self.planner.plan_strategy(strategy, defects, context)
        else:
            plan = self.planner.plan(defects, context)
        context.plan = plan
        context.target_distribution = dict(plan.metadata.get("target_distribution") or {})
        plan.metadata.update(
            attempt=attempt,
            difficulty_shift=difficulty_shift,
            reward_multiplier=reward_multiplier,
        )
        shifts = difficulty_shift if isinstance(difficulty_shift, dict) else {}
        for request in plan.requests:
            shift = (
                float(shifts.get(request.capability, 0.0))
                if isinstance(difficulty_shift, dict)
                else float(difficulty_shift)
            )
            if len(request.target_difficulty) != 2:
                raise ConfigError(f"invalid target_difficulty for {request.id}")
            low, high = map(float, request.target_difficulty)
            if not all(math.isfinite(value) for value in (low, high)) or not 0 <= low <= high <= 1:
                raise ConfigError(f"target_difficulty must be within [0, 1] for {request.id}")
            request.target_difficulty = [min(1.0, low + shift), min(1.0, high + shift)]
            if request.target_difficulty[0] > request.target_difficulty[1]:
                request.target_difficulty[0] = request.target_difficulty[1]
            if attempt:
                from rsi.core.jsonio import stable_hash

                request.id = stable_hash(request.id, attempt)
        atomic_write_json(work_dir / "plan.json", plan)
        if not plan.requests:
            result = DataPipelineResult(
                round=round_no,
                plan=plan,
                dataset=None,
                generated=0,
                filtered=0,
                selected=0,
                stats={"skipped": "no data requests"},
            )
            atomic_write_json(work_dir / "pipeline.json", result)
            return result

        new_samples: list[DataSample] = []
        errors: list[str] = []
        generated_per_request: dict[str, int] = {}
        synthesis: dict[str, Any] = {}
        if strategy is not None:
            new_samples, errors, generated_per_request, synthesis = self._collect_strategy(
                strategy, context, difficulty_shift, reward_multiplier
            )
            context.synthesis = synthesis
            if not strategy.review.accepted and not synthesis.get("generated"):
                reason = "strategy review rejected and no synthetic data filled the gap"
                result = DataPipelineResult(
                    round=round_no,
                    plan=plan,
                    dataset=None,
                    generated=0,
                    filtered=0,
                    selected=0,
                    errors=errors + [reason],
                    stats={
                        "skipped": reason,
                        "strategy": context.data_strategy or {},
                        "strategy_accepted": False,
                        "synthesis": synthesis,
                        "target_distribution": context.target_distribution,
                        "dataset_selection": _selection_summary(strategy.selection),
                    },
                )
                atomic_write_json(work_dir / "pipeline.json", result)
                return result
        else:
            for request in plan.requests:
                if len(new_samples) >= self.max_generated:
                    break
                collector = self.collectors.get(request.kind)
                if collector is None and self.default_collector:
                    collector = self.collectors.get(self.default_collector)
                if collector is None:
                    errors.append(f"no collector for kind {request.kind!r}")
                    continue
                try:
                    produced = collector.collect(request, context)
                except Exception as exc:  # noqa: BLE001 - keep the loop alive
                    self.runtime.logger.warning(
                        "data collector %s failed for %s: %s", request.kind, request.id, exc
                    )
                    errors.append(f"{request.kind}/{request.id}: {exc}")
                    continue
                produced = produced[: request.count]
                for sample in produced:
                    sample.metadata["target_difficulty"] = request.target_difficulty
                    reward_hint = dict(request.reward_hint)
                    reward_hint["weight"] = float(reward_hint.get("weight", 1.0)) * reward_multiplier
                    sample.metadata["reward_hint"] = reward_hint
                generated_per_request[request.id] = len(produced)
                new_samples.extend(produced)
        if strategy is None:
            new_samples = new_samples[: self.max_generated]
        replay_samples = self._load_replay(
            context.history,
            len(new_samples),
            round_no,
            target_distribution=context.target_distribution,
        )
        replay_info = dict(self._last_replay_info)
        plan.metadata["replayed"] = len(replay_samples)
        samples = replay_samples + new_samples
        if self.save_intermediate:
            from rsi.core.jsonio import write_jsonl

            write_jsonl(work_dir / "generated.jsonl", samples)

        if self.sampler.preserve_ratio:
            # A group with zero surviving samples still contributes to the target.
            context.mixing_groups = {group_key(sample) for sample in samples}
        kept, decisions, filter_stats = self.filter_pipeline.run(samples, context)
        for sample in kept:
            sample.difficulty = self.grader.grade(sample, context)
        weights = self.mixer.plan(kept, plan, context)
        context.mixing_info = dict(getattr(self.mixer, "last_info", {}) or {})
        if strategy is not None and context.target_distribution:
            target_weights = {
                group_key(sample): float(context.target_distribution.get(sample.capability, 0.0))
                for sample in kept
            }
            if any(value > 0 for value in target_weights.values()):
                weights = target_weights
                context.mixing_info = {
                    "strategy": "target_distribution",
                    "weights": target_weights,
                    "mixer": context.mixing_info,
                }
        selected, sampler_stats = self.sampler.select(kept, weights, context)
        context.sampler_stats = sampler_stats
        data_pool = self._data_pool_stats(round_no, selected)
        if self.save_intermediate:
            from rsi.core.jsonio import write_jsonl

            write_jsonl(work_dir / "filtered.jsonl", kept)
            write_jsonl(work_dir / "selected.jsonl", selected)
        dataset = self.builder.build(selected, context, plan, weights)
        merge_info = {
            "target_distribution": context.target_distribution,
            "new_by_capability": _capability_counts(new_samples),
            "replay_by_capability": _capability_counts(replay_samples),
            "selected_by_capability": _capability_counts(selected),
            "synthesis": synthesis,
        }
        if dataset is not None:
            dataset.mixing = weights
            dataset.stats.update(
                {
                    "mixing_info": context.mixing_info,
                    "sampler": sampler_stats,
                    "filter": filter_stats,
                    "generated_per_request": generated_per_request,
                    "errors": errors,
                    "replay": replay_info,
                    "merge": merge_info,
                    "data_pool": data_pool,
                    "data_strategy": context.data_strategy,
                    "synthesis": synthesis,
                }
            )
            if strategy is not None:
                dataset.stats["dataset_ratios"] = dict(strategy.selection.ratios)
        result = DataPipelineResult(
            round=round_no,
            plan=plan,
            dataset=dataset,
            generated=len(new_samples),
            filtered=len(kept),
            selected=len(selected),
            replayed=len(replay_samples),
            filter_stats=filter_stats,
            mixing=weights,
            mixing_info=context.mixing_info,
            sampler_stats=sampler_stats,
            errors=errors,
            stats={
                "generated_per_request": generated_per_request,
                "requested": plan.total_target,
                "generated": len(new_samples),
                "replayed": len(replay_samples),
                "filtered": len(kept),
                "selected": len(selected),
                "dataset_id": dataset.dataset_id if dataset else None,
                "target_distribution": context.target_distribution,
                "replay": replay_info,
                "merge": merge_info,
                "data_pool": data_pool,
                "strategy": context.data_strategy or {},
                "strategy_accepted": strategy.review.accepted if strategy is not None else None,
                "synthesis": synthesis,
                "dataset_selection": _selection_summary(strategy.selection) if strategy is not None else {},
            },
        )
        atomic_write_json(work_dir / "pipeline.json", result)
        if self.save_intermediate:
            from rsi.core.jsonio import write_jsonl

            write_jsonl(work_dir / "filter_decisions.jsonl", decisions)
        return result

    def _collect_strategy(
        self,
        strategy: DatasetStrategy,
        context: DataContext,
        difficulty_shift: float | dict[str, float],
        reward_multiplier: float,
    ) -> tuple[list[DataSample], list[str], dict[str, int], dict[str, Any]]:
        """Step 4: load the selected datasets, take each ratio's rows, and mix.

        When the review rejects the mix, an LLM collector fills the remaining
        deficits. If that fallback yields nothing, the returned samples are
        empty and the caller skips materialization.
        """
        count = max(0, int(strategy.count))
        quotas = allocate_quotas(strategy.selection.ratios, count)
        errors: list[str] = []
        generated: dict[str, int] = {}
        sources: list[tuple[Any, list[DataSample]]] = []
        dataset_collector = next(
            (
                item
                for item in self.collectors.values()
                if getattr(item, "kind", "") == "dataset" and hasattr(item, "load_dataset")
            ),
            None,
        )
        for dataset in strategy.selection.datasets:
            quota = quotas.get(dataset.name, 0)
            if quota <= 0:
                continue
            capability = _dominant_ability(dataset)
            request = DataRequest(
                id=stable_hash("strategy", context.round, dataset.name),
                capability=capability,
                kind="dataset",
                count=quota,
                constraints={
                    "strategy": "dataset_strategy",
                    "source_round": context.round,
                    "verifier": self.runtime.catalog.verifier(capability),
                },
            )
            try:
                if dataset_collector is not None and hasattr(dataset_collector, "load_dataset"):
                    usable = dataset_collector.load_dataset(dataset, request)
                else:
                    rows = fetch_dataset_rows(dataset, self.runtime.repo_root)
                    usable = rows_to_samples(dataset, rows, request, len(rows))
            except Exception as exc:  # noqa: BLE001 - other sources can still serve the mix
                self.runtime.logger.warning("strategy dataset %s failed: %s", dataset.name, exc)
                errors.append(f"{dataset.name}: {exc}")
                continue
            sources.append((dataset, usable))
            generated[dataset.name] = len(usable)
        samples, _source_counts = fill_dataset_quotas(sources, count, quotas)
        samples.sort(key=lambda sample: (str(sample.metadata.get("dataset", "")), sample.id))
        samples = samples[:count]
        synthesis: dict[str, Any] = {"enabled": self.strategy_synthesize}
        deficits = (
            {}
            if strategy.review.accepted
            else {
                name: float(value)
                for name, value in strategy.review.deficits.items()
                if float(value) > 1e-9
            }
        )
        # Coverage in the selector is estimated from registry metadata. A selected
        # dataset can still yield no rows for an ability (wrong tags, empty source,
        # quota 0), so fill any target ability that materialized nothing.
        actual = _capability_counts(samples)
        for capability, share in strategy.target.distribution.items():
            if float(share) > 1e-9 and actual.get(capability, 0) == 0:
                deficits[capability] = max(float(deficits.get(capability, 0.0)), float(share))
        if deficits:
            synthesized, synthesis = self._synthesize_deficits(
                strategy, context, errors, deficits=deficits
            )
            synthesis["used"] = True
            if synthesized:
                samples = self._merge_synthesized(samples, synthesized, count, strategy)
        shifts = difficulty_shift if isinstance(difficulty_shift, dict) else {}
        for sample in samples:
            shift = (
                float(shifts.get(sample.capability, 0.0))
                if isinstance(difficulty_shift, dict)
                else float(difficulty_shift)
            )
            low, high = self.planner.default_difficulty
            sample.metadata["target_difficulty"] = [min(1.0, low + shift), min(1.0, high + shift)]
            reward_hint = dict(sample.metadata.get("reward_hint") or {})
            reward_hint["weight"] = float(reward_hint.get("weight", 1.0)) * reward_multiplier
            sample.metadata["reward_hint"] = reward_hint
        return samples, errors, generated, synthesis

    def _synthesize_deficits(
        self,
        strategy: DatasetStrategy,
        context: DataContext,
        errors: list[str],
        *,
        deficits: dict[str, float] | None = None,
    ) -> tuple[list[DataSample], dict[str, Any]]:
        """LLM fallback: synthesize rows for the target abilities still missing."""
        info: dict[str, Any] = {
            "enabled": self.strategy_synthesize,
            "collector": self.strategy_synthesis_collector,
            "requested": 0,
            "generated": 0,
            "by_capability": {},
            "errors": [],
        }
        if deficits is None:
            deficits = {
                name: float(value)
                for name, value in strategy.review.deficits.items()
                if float(value) > 1e-9
            }
        else:
            deficits = {
                name: float(value) for name, value in deficits.items() if float(value) > 1e-9
            }
        if not self.strategy_synthesize or not deficits:
            return [], info
        collector = self.collectors.get(self.strategy_synthesis_collector)
        if collector is None:
            collector = next(
                (
                    item
                    for item in self.collectors.values()
                    if getattr(item, "kind", "") == self.strategy_synthesis_collector
                ),
                None,
            )
        if collector is None:
            info["reason"] = f"collector {self.strategy_synthesis_collector!r} is not configured"
            info["errors"].append(info["reason"])
            errors.append(f"strategy synthesis: {info['reason']}")
            return [], info
        if getattr(collector, "kind", "") == "dataset":
            info["reason"] = "a dataset collector cannot synthesize rows"
            info["errors"].append(info["reason"])
            errors.append(f"strategy synthesis: {info['reason']}")
            return [], info
        total = min(
            self.strategy_synthesis_max,
            int(math.ceil(strategy.count * sum(deficits.values()))),
        )
        total = max(0, min(total, strategy.count))
        names = sorted(deficits)
        # A proportional split can starve a small deficit. Reserve one row per
        # deficit when the budget allows it, otherwise the ratio sampler cannot
        # represent that group and the whole round materializes nothing.
        total = max(total, min(len(names), strategy.count, self.strategy_synthesis_max))
        if total >= len(names):
            quotas = {name: 1 for name in names}
            extra = allocate_quotas(deficits, total - len(names))
            for name, count in extra.items():
                quotas[name] += count
        else:
            quotas = allocate_quotas(deficits, total)
        info["requested"] = total
        samples: list[DataSample] = []
        for capability, quota in sorted(quotas.items()):
            if quota <= 0:
                continue
            request = DataRequest(
                id=stable_hash("strategy-synthesis", context.round, capability),
                capability=capability,
                kind=str(getattr(collector, "kind", self.strategy_synthesis_collector)),
                count=quota,
                target_difficulty=list(self.planner.default_difficulty),
                constraints={
                    "strategy": "synthesis_fallback",
                    "source_round": context.round,
                    "verifier": self.runtime.catalog.verifier(capability),
                },
                seeds=list(self.runtime.catalog.seeds(capability)),
                reward_hint=self.runtime.catalog.reward(capability),
                notes=f"Synthesize {capability} rows to close the target-distribution gap",
            )
            try:
                produced = collector.collect(request, context)[:quota]
            except Exception as exc:  # noqa: BLE001 - keep the remaining capabilities
                self.runtime.logger.warning(
                    "strategy synthesis failed for %s: %s", capability, exc
                )
                info["errors"].append(f"{capability}: {exc}")
                errors.append(f"strategy synthesis/{capability}: {exc}")
                continue
            for sample in produced:
                sample.metadata["synthesis_fallback"] = True
            samples.extend(produced)
            info["by_capability"][capability] = len(produced)
        info["generated"] = len(samples)
        return samples, info

    def _merge_synthesized(
        self,
        dataset_samples: list[DataSample],
        synthesized: list[DataSample],
        count: int,
        strategy: DatasetStrategy,
    ) -> list[DataSample]:
        """Keep the round total at ``count`` by dropping over-covered dataset rows."""
        overflow = len(dataset_samples) + len(synthesized) - count
        if overflow <= 0:
            return dataset_samples + synthesized
        excess = strategy.selection.stats.get("excess") or {}
        ordered = sorted(
            dataset_samples,
            key=lambda sample: (
                0 if float(excess.get(sample.capability, 0.0)) > 0 else 1,
                sample.capability,
                sample.id,
            ),
        )
        dropped = {id(sample) for sample in ordered[:overflow]}
        kept = [sample for sample in dataset_samples if id(sample) not in dropped]
        return (kept + synthesized)[:count]

    def _data_pool_stats(self, round_no: int, selected: list[DataSample]) -> dict[str, Any]:
        """Count distinct samples seen so far and this round's epoch reuse."""
        selected_ids = {sample.id for sample in selected}
        earlier_rounds = self._session_sample_ids - self._round_sample_ids.get(round_no, set())
        fresh = selected_ids - earlier_rounds
        pool = earlier_rounds | selected_ids
        self._session_sample_ids |= selected_ids
        self._round_sample_ids.setdefault(round_no, set()).update(selected_ids)
        return {
            "round": round_no,
            "selected": len(selected),
            "unique_new": len(fresh),
            "pool_size": len(pool),
            "epochs": len(selected) / len(pool) if pool else 0.0,
        }

    def _load_replay(
        self,
        history: list[dict[str, Any]],
        new_count: int,
        round_no: int,
        target_distribution: dict[str, float] | None = None,
    ) -> list[DataSample]:
        self._last_replay_info = {}
        if (
            not self.replay_cfg.get_bool("enabled", False)
            or self.replay_fraction <= 0
            or new_count <= 0
        ):
            return []
        target = round(new_count * self.replay_fraction / (1 - self.replay_fraction))
        target = min(target, self.max_replay)
        if target <= 0:
            return []
        candidates: list[DataSample] = []
        seen: set[str] = set()
        used_rounds = 0
        for record in reversed(history):
            if used_rounds >= self.replay_rounds:
                break
            dataset_path = (record.get("synthesize") or {}).get("dataset_path")
            if not dataset_path:
                continue
            train_path = Path(dataset_path) / "train.jsonl"
            if not train_path.exists():
                continue
            source_round = int(record.get("round", -1))
            for row in read_jsonl(train_path):
                sample = self._sample_from_replay_row(row, source_round)
                if sample is None:
                    continue
                key = stable_hash(sample.prompt)
                if key not in seen:
                    seen.add(key)
                    candidates.append(sample)
            used_rounds += 1

        strategy = getattr(self, "replay_strategy", "uniform")
        distribution = {
            str(name): float(value)
            for name, value in (target_distribution or {}).items()
            if isinstance(value, (int, float)) and float(value) > 0
        }
        quotas: dict[str, int] = {}
        if strategy == "target" and distribution and candidates:
            replay, quotas = self._target_replay(candidates, distribution, target, round_no)
            used_strategy = "target"
        else:
            replay = sorted(
                candidates, key=lambda sample: stable_hash(self.runtime.seed, round_no, "replay", sample.id)
            )[:target]
            used_strategy = "uniform"
        self._last_replay_info = {
            "strategy": used_strategy,
            "target": target,
            "loaded": len(candidates),
            "selected": len(replay),
            "by_capability": _capability_counts(replay),
            "target_by_capability": quotas,
            "rounds": used_rounds,
        }
        return replay

    def _target_replay(
        self,
        candidates: list[DataSample],
        distribution: dict[str, float],
        target: int,
        round_no: int,
    ) -> tuple[list[DataSample], dict[str, int]]:
        """Mock merge: allocate the replay budget by the target distribution."""
        by_capability: dict[str, list[DataSample]] = {}
        for sample in candidates:
            by_capability.setdefault(sample.capability, []).append(sample)
        shares = {name: distribution.get(name, 0.0) for name in by_capability}
        total = sum(shares.values())
        if total <= 0:
            return [], {}
        shares = {name: value / total for name, value in shares.items()}
        quotas = _replay_quotas(shares, target)
        order = lambda sample: stable_hash(self.runtime.seed, round_no, "replay", sample.id)
        replay: list[DataSample] = []
        for capability in sorted(by_capability):
            replay.extend(sorted(by_capability[capability], key=order)[: quotas.get(capability, 0)])
        limit = min(target, len(candidates))
        if len(replay) < limit:
            taken = {sample.id for sample in replay}
            leftovers = sorted(
                (sample for sample in candidates if sample.id not in taken), key=order
            )
            replay.extend(leftovers[: limit - len(replay)])
        replay.sort(key=order)
        return replay[:target], quotas

    def _sample_from_replay_row(
        self, row: dict[str, Any], source_round: int
    ) -> DataSample | None:
        extra = row.get("extra_info") if isinstance(row.get("extra_info"), dict) else {}
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        raw_messages = row.get("messages")
        prompt_value = row.get("prompt", "")
        if isinstance(prompt_value, list):
            raw_messages = prompt_value
            prompt_value = ""
        messages = [
            ChatMessage(role=str(item.get("role", "user")), content=str(item.get("content", "")))
            for item in raw_messages or []
            if isinstance(item, dict)
        ]
        prompt = str(prompt_value or "")
        if not prompt:
            prompt = next((message.content for message in messages if message.role == "user"), "")
        response = str(row.get("response") or "")
        if not response:
            response = next(
                (message.content for message in reversed(messages) if message.role == "assistant"),
                "",
            )
        if not prompt:
            return None
        if not messages:
            messages = [ChatMessage(role="user", content=prompt)]
        if response and not any(message.role == "assistant" for message in messages):
            messages.append(ChatMessage(role="assistant", content=response))

        reward_model = row.get("reward_model") if isinstance(row.get("reward_model"), dict) else {}
        reference = row.get("reference", reward_model.get("ground_truth"))
        capability = str(row.get("capability") or row.get("ability") or "general")
        verifier = row.get("verifier") or extra.get("verifier")
        if verifier is None and reward_model:
            style = str(reward_model.get("style") or "contains")
            verifier = {"type": "rule", "name": style}
        sample_metadata = dict(metadata)
        sample_metadata.update(
            replay=True, replayed_from_round=source_round, prompt_only=not response
        )
        sample_id = row.get("id") or extra.get("id")
        if not sample_id:
            sample_id = stable_hash("replay", source_round, prompt, response)
        try:
            difficulty = float(row.get("difficulty", extra.get("difficulty", 0.0)) or 0.0)
            quality = float(row.get("quality", extra.get("quality", 1.0)) or 0.0)
        except (TypeError, ValueError):
            difficulty, quality = 0.0, 1.0
        return DataSample(
            id=str(sample_id),
            kind=str(row.get("kind") or extra.get("kind") or "text"),
            capability=capability,
            subcapability=str(row.get("subcapability") or extra.get("subcapability") or ""),
            prompt=prompt,
            response=response,
            reference=None if reference is None else str(reference),
            messages=messages,
            verifier=verifier if isinstance(verifier, dict) else None,
            source=f"replay:{row.get('source') or extra.get('source') or source_round}",
            difficulty=max(0.0, min(1.0, difficulty)),
            quality=max(0.0, min(1.0, quality)),
            reward=row.get("reward"),
            group=str(row.get("group") or capability),
            round=source_round,
            env_path=row.get("env_path") or extra.get("env_path"),
            metadata=sample_metadata,
        )
