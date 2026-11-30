"""Run-level score analysis shared by the CLI.

Only depends on ``core``: no adapter or loop imports, so the analysis commands
work on a finished run without constructing a component tree.
"""

from __future__ import annotations

import random
import statistics
from pathlib import Path
from typing import Any, Iterator

from rsi.core.jsonio import append_jsonl, now_iso, read_dict_lines, read_json

#: Resamples for the paired bootstrap; the default matches the deleted scripts.
DEFAULT_BOOT = 4000
#: Per-item score files recorded by ``rsi score``, independent of the layout.
SCORES_INDEX = Path("analysis") / "scores-index.jsonl"


def _read_rows(path: Path) -> Iterator[dict[str, Any]]:
    yield from read_dict_lines(path)


def load_score_rows(path: str | Path) -> dict[str, dict[str, Any]]:
    """Per-item score rows keyed by item id (``item_id``, ``id`` or ``task_id``)."""
    rows: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(_read_rows(Path(path))):
        item_id = str(row.get("item_id") or row.get("id") or row.get("task_id") or f"item-{index}")
        score = row.get("score")
        if not isinstance(score, (int, float)) or isinstance(score, bool):
            continue
        rows[item_id] = {
            "item_id": item_id,
            "score": float(score),
            "capability": str(row.get("capability") or ""),
            "task_type": str(row.get("task_type") or ""),
            "source": str(row.get("source") or ""),
            "num_samples": int(row.get("num_samples") or 1),
        }
    return rows


def group_of(row: dict[str, Any]) -> str:
    """Capability when the row carries one, else its task family."""
    return str(row.get("capability") or row.get("task_type") or row.get("source") or "unknown")


def paired_bootstrap(
    deltas: list[float], boot: int = DEFAULT_BOOT, seed: int = 0
) -> dict[str, Any]:
    """Mean delta with a percentile bootstrap CI over paired item deltas."""
    values = [float(value) for value in deltas]
    if not values:
        return {"n": 0, "mean": 0.0, "ci95": [None, None]}
    mean = statistics.fmean(values)
    rng = random.Random(seed)
    rounds = max(1, int(boot))
    samples = sorted(statistics.fmean(rng.choice(values) for _ in values) for _ in range(rounds))
    lo = samples[int(0.025 * len(samples))]
    hi = samples[max(0, int(0.975 * len(samples)) - 1)]
    return {"n": len(values), "mean": mean, "ci95": [lo, hi]}


def compare_score_rows(
    base_rows: dict[str, dict[str, Any]],
    candidate_rows: dict[str, dict[str, Any]],
    boot: int = DEFAULT_BOOT,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired comparison over shared item ids, overall and per capability."""
    shared = sorted(set(base_rows) & set(candidate_rows))
    deltas = [candidate_rows[item]["score"] - base_rows[item]["score"] for item in shared]
    overall = paired_bootstrap(deltas, boot, seed)
    grouped: dict[str, list[float]] = {}
    for index, item in enumerate(shared):
        grouped.setdefault(group_of(candidate_rows[item]), []).append(deltas[index])
    by_capability = {
        name: paired_bootstrap(values, boot, seed) for name, values in sorted(grouped.items())
    }
    return {
        "items": len(shared),
        "base_mean": statistics.fmean(base_rows[i]["score"] for i in shared) if shared else 0.0,
        "candidate_mean": statistics.fmean(candidate_rows[i]["score"] for i in shared) if shared else 0.0,
        "delta": overall["mean"],
        "ci95": overall["ci95"],
        "by_capability": by_capability,
    }


def compare_score_files(
    base_path: str | Path, candidate_path: str | Path, boot: int = DEFAULT_BOOT, seed: int = 0
) -> dict[str, Any]:
    return compare_score_rows(
        load_score_rows(base_path), load_score_rows(candidate_path), boot=boot, seed=seed
    )


def round_table(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Per-round rows read from ``state.json`` history."""
    rows: list[dict[str, Any]] = []
    for record in state.get("history") or []:
        if not isinstance(record, dict):
            continue
        validation = record.get("validation") or {}
        train = record.get("train") or {}
        synth = record.get("synthesize") or {}
        deltas = {
            str(key).split(".", 1)[-1]: round(float(value), 4)
            for key, value in (validation.get("capability_deltas") or {}).items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        rows.append(
            {
                "round": record.get("round"),
                "dataset": synth.get("dataset_id"),
                "rows": synth.get("num_samples"),
                "targets": synth.get("capabilities"),
                "mix": synth.get("mixing"),
                "candidate": train.get("candidate"),
                "steps": train.get("steps"),
                "score": validation.get("score"),
                "baseline": validation.get("baseline"),
                "delta": validation.get("delta"),
                "accepted": validation.get("accepted"),
                "promoted": (record.get("promote") or {}).get("promoted"),
                "deltas": deltas,
                "reason": validation.get("reason"),
            }
        )
    return rows


def read_registry(run_dir: str | Path) -> dict[str, Any]:
    """Checkpoint registry of a run (``{}`` when the run never reserved one)."""
    raw = read_json(Path(run_dir) / "checkpoints" / "registry.json", default={})
    return raw if isinstance(raw, dict) else {}


def record_scores(
    run_dir: str | Path,
    *,
    checkpoint_id: str,
    benchmark: str,
    scores_path: str | Path,
    report_path: str | Path = "",
    round_no: int = 0,
) -> Path:
    """Record where a checkpoint's per-item scores live.

    Analysis must not assume the default stage layout: ``scores_path`` is
    configurable, so the writer registers it here and readers consult the index
    first.
    """
    path = Path(run_dir) / SCORES_INDEX
    append_jsonl(
        path,
        {
            "created_at": now_iso(),
            "checkpoint_id": str(checkpoint_id),
            "benchmark": str(benchmark),
            "round": round_no,
            "scores_path": str(scores_path),
            "report_path": str(report_path),
        },
    )
    return path


def _indexed_scores(run: Path, checkpoint_id: str, benchmark: str | None) -> Path | None:
    for row in reversed(read_dict_lines(run / SCORES_INDEX)):
        if str(row.get("checkpoint_id")) != checkpoint_id:
            continue
        if benchmark and str(row.get("benchmark") or "") != benchmark:
            continue
        path = Path(str(row.get("scores_path") or ""))
        if not path.is_absolute():
            path = run / path
        if path.is_file():
            return path
    return None


def _reported_scores(run: Path, checkpoint_id: str, benchmark: str | None) -> Path | None:
    hits: list[tuple[float, Path]] = []
    for report_path in run.glob("rounds/*/*/benchmark-*.json"):
        try:
            report = read_json(report_path)
        except (OSError, ValueError):
            continue
        if not isinstance(report, dict) or str(report.get("checkpoint_id")) != checkpoint_id:
            continue
        if benchmark and str(report.get("benchmark") or "") != benchmark:
            continue
        metadata = report.get("metadata") if isinstance(report.get("metadata"), dict) else {}
        scores = Path(str(metadata.get("scores_path") or ""))
        if scores and scores.is_file():
            hits.append((report_path.stat().st_mtime, scores))
    return max(hits, key=lambda item: item[0])[1] if hits else None


def find_scores(
    run_dir: str | Path, checkpoint_id: str, benchmark: str | None = None
) -> Path | None:
    """Newest per-item score file for a checkpoint.

    The writer's index and the benchmark reports win over the default stage
    layout, so a custom ``scores_path`` stays discoverable.
    """
    run = Path(run_dir)
    for finder in (_indexed_scores, _reported_scores):
        found = finder(run, checkpoint_id, benchmark)
        if found is not None:
            return found
    patterns = [
        f"rounds/*/collect/bench-*/{checkpoint_id}/scores.jsonl",
        f"rounds/*/validation/bench-*/{checkpoint_id}/scores.jsonl",
        f"analysis/**/rounds/*/*/bench-*/{checkpoint_id}/scores.jsonl",
    ]
    hits = [path for pattern in patterns for path in run.glob(pattern) if path.is_file()]
    return max(hits, key=lambda path: path.stat().st_mtime) if hits else None
