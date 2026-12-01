"""Mixture data provider for the ``tool_rl`` agentic RL stack.

The generic RSI data pipeline generates rows and materializes them with its own
schema.  For tool_rl the row schema *is* the contract (``prompt`` / ``tools`` /
``reward_model`` / ``extra_info.agentic_task``) and the reward/env pair lives in
``agentic_rl_data``; rebuilding rows through :class:`DataSample` would silently
drop the environment.  This provider therefore keeps tool_rl's parquet intact
and only changes the **mixture**: it re-samples an existing gated pool by
capability so that capabilities the analysis flagged receive more prompts.

Config (``data`` section)::

    provider: tool_rl_mixture
    tool_rl_mixture:
      pool_dir: /path/to/verl_v6_stage6      # train.parquet + heldout.parquet
      total_rows: 1962                        # 0 = keep the pool size
      boost: 0.8                              # 1 + boost*severity extra weight
      max_boost: 2.0
      min_rows: 16                            # never starve a capability
      seed: 0
      output_dir: ""                          # default: <run_dir>/data/round-N

Sampling is with replacement inside a capability when the requested count
exceeds the rows available, which is how a ratio change is expressed without
inventing data.
"""

from __future__ import annotations

import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from rsi.adapters.verl_agentic_rl import capability_for
from rsi.core.errors import ConfigError
from rsi.core.jsonio import atomic_write_json, to_plain
from rsi.core.registry import register
from rsi.core.types import DataPlan, DataRequest, DatasetArtifact, DefectReport
from rsi.modules.data.pipeline import DataPipelineResult


def _parquet() -> Any:
    """pyarrow is optional in this project; import it where parquet is used."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise ConfigError(
            "The tool_rl mixture provider needs the optional 'pyarrow' package"
        ) from exc
    return pa, pq


@register("data_provider", "tool_rl_mixture")
@register("data_provider", "mixture")
class ToolRLMixtureProvider:
    """Rebuild the tool_rl training parquet with a defect-driven mixture."""

    def __init__(self, runtime: Any, cfg: Any) -> None:
        self.runtime = runtime
        self.cfg = cfg
        section = cfg.section("tool_rl_mixture", required=False)
        pool_dir = str(section.get("pool_dir", "") or "")
        if not pool_dir or pool_dir.startswith("${"):
            raise ConfigError("data.tool_rl_mixture.pool_dir is required")
        self.pool_dir = Path(runtime.path(pool_dir))
        self.train_name = str(section.get("train_file", "train.parquet"))
        self.val_name = str(section.get("val_file", "heldout.parquet"))
        self.total_rows = int(section.get("total_rows", 0) or 0)
        self.boost = float(section.get("boost", 0.8))
        self.max_boost = float(section.get("max_boost", 2.0))
        self.min_rows = int(section.get("min_rows", 16))
        self.seed = int(section.get("seed", runtime.seed) or 0)
        self.output_dir = str(section.get("output_dir", "") or "")

    # ------------------------------------------------------------------ checks
    def validate(self) -> None:
        if not getattr(self.runtime, "offline", False):
            for name in (self.train_name, self.val_name):
                path = self.pool_dir / name
                if not path.exists():
                    raise ConfigError(f"tool_rl mixture pool is missing {path}")
        if not 0 <= self.boost <= 4:
            raise ConfigError("data.tool_rl_mixture.boost must be within [0, 4]")

    # --------------------------------------------------------------------- run
    def run(
        self,
        round_no: int,
        defects: DefectReport,
        collect: Any,
        state: Any,
        *,
        checkpoint: Any = None,
        difficulty_shift: Any = 0.0,
        reward_multiplier: float = 1.0,
        attempt: int = 0,
    ) -> DataPipelineResult:
        train_path = self.pool_dir / self.train_name
        val_path = self.pool_dir / self.val_name
        pa, pq = _parquet()
        table = pq.read_table(train_path)
        rows = table.to_pylist()
        if not rows:
            raise ConfigError(f"tool_rl mixture pool is empty: {train_path}")

        groups: dict[str, list[int]] = defaultdict(list)
        sources: Counter[str] = Counter()
        pass_rates: dict[str, list[float]] = defaultdict(list)
        for index, row in enumerate(rows):
            extra = row.get("extra_info") if isinstance(row.get("extra_info"), dict) else {}
            source = str(extra.get("source") or "")
            task_type = str(extra.get("task_type") or "")
            capability = self._capability(source, task_type)
            groups[capability].append(index)
            sources[source] += 1
            rate = extra.get("pass_rate")
            if isinstance(rate, (int, float)):
                pass_rates[capability].append(float(rate))

        base = {name: len(indices) for name, indices in groups.items()}
        active = [d for d in (defects.defects if defects else []) if d.capability in base]
        weights: dict[str, float] = {name: float(count) for name, count in base.items()}
        for defect in active:
            factor = 1.0 + self.boost * max(0.0, min(1.0, float(defect.severity)))
            weights[defect.capability] = min(self.max_boost, factor) * base[defect.capability]

        total = self.total_rows or len(rows)
        counts = self._allocate(weights, total)
        if attempt:
            # A retried strategy must not hand back the exact same rows.
            self.seed += 1000003

        indices: list[int] = []
        selected_by_capability: Counter[str] = Counter()
        rng = random.Random(self.seed + 7919 * round_no + attempt)
        for capability in sorted(counts):
            pool = groups.get(capability) or []
            wanted = counts[capability]
            if not pool or wanted <= 0:
                continue
            if wanted <= len(pool):
                picked = rng.sample(pool, wanted)
            else:
                picked = list(pool) + [rng.choice(pool) for _ in range(wanted - len(pool))]
            indices.extend(picked)
            selected_by_capability[capability] = len(picked)
        rng.shuffle(indices)

        out_dir = self._out_dir(round_no)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_table = table.take(pa.array(indices, type=pa.int64()))
        pq.write_table(out_table, out_dir / "train.parquet")
        shutil.copyfile(val_path, out_dir / "heldout.parquet")
        reward_spec = out_dir / "reward_spec.json"
        atomic_write_json(
            reward_spec,
            {
                "backend": "tool_rl",
                "reward": "agentic_rl_data.rewards.dispatch_reward",
                "train": str(out_dir / "train.parquet"),
                "val": str(out_dir / "heldout.parquet"),
            },
        )

        target_shares = {
            name: counts[name] / max(1, sum(counts.values())) for name in sorted(counts)
        }
        base_shares = {name: base[name] / max(1, sum(base.values())) for name in sorted(base)}
        manifest = {
            "round": round_no,
            "pool_dir": str(self.pool_dir),
            "pool_rows": len(rows),
            "selected_rows": len(indices),
            "total_rows": total,
            "boost": self.boost,
            "defects": [
                {
                    "capability": d.capability,
                    "severity": round(float(d.severity), 4),
                    "source": d.source,
                }
                for d in active
            ],
            "base_counts": dict(sorted(base.items())),
            "selected_counts": dict(sorted(selected_by_capability.items())),
            "base_shares": {name: round(value, 4) for name, value in base_shares.items()},
            "target_shares": {name: round(value, 4) for name, value in target_shares.items()},
            "sources": dict(sorted(sources.items())),
            "mean_pass_rate": {
                name: round(sum(values) / len(values), 4)
                for name, values in sorted(pass_rates.items())
                if values
            },
            "seed": self.seed,
        }
        atomic_write_json(out_dir / "manifest.json", manifest)

        dataset = DatasetArtifact(
            dataset_id=f"tool-rl-r{round_no}",
            path=str(out_dir),
            train_path=str(out_dir / "train.parquet"),
            val_path=str(out_dir / "heldout.parquet"),
            reward_spec_path=str(reward_spec),
            manifest_path=str(out_dir / "manifest.json"),
            num_samples=len(indices),
            num_train=len(indices),
            num_val=pq.ParquetFile(out_dir / "heldout.parquet").metadata.num_rows,
            round=round_no,
            schema="verl_agentic_rows",
            groups=dict(sorted(selected_by_capability.items())),
            sources=dict(sorted(sources.items())),
            difficulty={
                name: sum(values) / len(values)
                for name, values in pass_rates.items()
                if values
            },
            mixing=target_shares,
            stats={"manifest": manifest},
        )

        # Validation targets are the defect capabilities: the candidate must
        # improve at least one of them, and the other (non-target) capabilities
        # are the regression guard.  With no defects, every capability is a
        # target so any real improvement can still be promoted.
        boosted = {d.capability for d in active}
        target_names = sorted(boosted) if boosted else sorted(counts)
        requests = [
            DataRequest(
                id=f"mix-{name}",
                capability=name,
                kind="agentic",
                count=int(counts[name]),
                target_difficulty=[0.125, 0.875],
                constraints={"provider": "tool_rl_mixture", "boosted": name in boosted},
                notes="re-sample the gated tool_rl pool for this capability",
            )
            for name in target_names
            if counts.get(name, 0) > 0 and groups.get(name)
        ]
        plan = DataPlan(
            round=round_no,
            requests=requests,
            total_target=len(indices),
            strategy="tool_rl_mixture",
            notes=f"{len(active)} defect(s) boosted by {self.boost}",
            metadata={
                "target_distribution": target_shares,
                "base_distribution": base_shares,
                "defects": [d.capability for d in active],
            },
        )
        atomic_write_json(out_dir / "plan.json", plan)

        result = DataPipelineResult(
            round=round_no,
            plan=plan,
            dataset=dataset,
            generated=len(indices),
            filtered=len(indices),
            selected=len(indices),
            mixing=target_shares,
            mixing_info={"strategy": "tool_rl_mixture", "weights": target_shares},
            stats={
                "provider": "tool_rl_mixture",
                "manifest": manifest,
                "target_distribution": target_shares,
                "selected_by_capability": dict(selected_by_capability),
                "defects": [d.capability for d in active],
            },
        )
        atomic_write_json(out_dir / "pipeline.json", to_plain(result))
        return result

    # ---------------------------------------------------------------- helpers
    def _out_dir(self, round_no: int) -> Path:
        if self.output_dir:
            return Path(self.runtime.path(self.output_dir.format(round=round_no)))
        return Path(self.runtime.run_dir) / "data" / f"round-{round_no}"

    def _capability(self, source: str, task_type: str) -> str:
        try:
            return capability_for(source, task_type)
        except Exception:  # noqa: BLE001 - unknown rows must not break the mix
            return f"agentic.unknown.{task_type or 'none'}"

    def _allocate(self, weights: dict[str, float], total: int) -> dict[str, int]:
        """Largest-remainder allocation with a floor per capability."""
        names = sorted(weights)
        if not names:
            return {}
        positive = {name: max(0.0, float(weights[name])) for name in names}
        weight_sum = sum(positive.values()) or float(len(names))
        floor = min(self.min_rows, max(1, total // max(1, len(names))))
        counts = {name: min(total, max(floor, int(total * positive[name] / weight_sum)))
                 for name in names}
        # Keep the total exact, then fix the rounding drift on the largest shares.
        drift = total - sum(counts.values())
        order = sorted(names, key=lambda name: (positive[name], name), reverse=True)
        while drift > 0:
            for name in order:
                if drift <= 0:
                    break
                counts[name] += 1
                drift -= 1
        while drift < 0:
            for name in reversed(order):
                if drift >= 0:
                    break
                if counts[name] > floor:
                    counts[name] -= 1
                    drift += 1
        return counts
