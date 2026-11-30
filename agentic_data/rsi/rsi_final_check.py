#!/usr/bin/env python3
"""End-of-run verification for the RSI x tool_rl loop.

    rsi_final_check.py <run dir> [--json]

Finds the base checkpoint (v0) and the current best checkpoint, locates the
per-item score files produced by the benchmark cache/stage dirs, and reports the
cumulative paired improvement with a bootstrap CI -- the number the per-round
gate is too noisy to give.  Also prints the round table from state.json.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

#: The RSI checkout that owns the capability rule. Defaults to the repo this
#: script sits in (``agentic_data/rsi`` -> repo root -> ``src``).
RSI_SRC = os.environ.get("RSI_SRC") or str(Path(__file__).resolve().parents[2] / "src")


def load_scores(path: Path) -> dict[str, tuple[float, str]]:
    rows: dict[str, tuple[float, str]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        rows[str(row["item_id"])] = (float(row["score"]), str(row.get("task_type") or ""))
    return rows


def find_scores(run: Path, checkpoint_id: str) -> Path | None:
    hits = sorted(run.glob(f"rounds/*/collect/bench-*/{checkpoint_id}/scores.jsonl"))
    hits += sorted(run.glob(f"rounds/*/validation/bench-*/{checkpoint_id}/scores.jsonl"))
    return hits[0] if hits else None


def capabilities(path: Path) -> dict[str, str]:
    sys.path.insert(0, RSI_SRC)
    from rsi.adapters.verl_agentic_rl import capability_for

    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        try:
            out[str(row["item_id"])] = capability_for(str(row.get("source") or ""), str(row.get("task_type") or ""))
        except Exception:  # noqa: BLE001
            out[str(row["item_id"])] = "unknown"
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--boot", type=int, default=4000)
    parser.add_argument("--base-scores", default=None,
                        help="override the base scores.jsonl (e.g. a k=4 re-score)")
    args = parser.parse_args()
    run = Path(args.run_dir)
    state = json.loads((run / "state.json").read_text())
    registry = json.loads((run / "checkpoints/registry.json").read_text())
    best = registry.get("current")
    base = "ckpt_v000"

    base_file = Path(args.base_scores) if args.base_scores else find_scores(run, base)
    best_file = find_scores(run, best) if best else None
    payload: dict = {
        "run_id": state.get("run_id"),
        "status": state.get("status"),
        "stop_reason": state.get("stop_reason"),
        "rounds": [
            {
                "round": r.get("round"),
                "score": (r.get("validation") or {}).get("score"),
                "baseline": (r.get("validation") or {}).get("baseline"),
                "delta": (r.get("validation") or {}).get("delta"),
                "accepted": (r.get("validation") or {}).get("accepted"),
                "promoted": (r.get("promote") or {}).get("promoted"),
            }
            for r in state.get("history") or []
        ],
        "base": base,
        "best": best,
    }
    if base_file and best_file and best:
        base_rows, best_rows = load_scores(base_file), load_scores(best_file)
        shared = sorted(set(base_rows) & set(best_rows))
        deltas = [best_rows[i][0] - base_rows[i][0] for i in shared]
        rng = random.Random(0)
        boots = sorted(statistics.fmean(rng.choice(deltas) for _ in deltas) for _ in range(args.boot))
        lo = boots[int(0.025 * len(boots))]
        hi = boots[int(0.975 * len(boots)) - 1]
        caps = capabilities(best_file)
        by_cap: dict[str, list[float]] = defaultdict(list)
        for item in shared:
            by_cap[caps.get(item, "unknown")].append(best_rows[item][0] - base_rows[item][0])
        payload["cumulative"] = {
            "items": len(shared),
            "base_mean": statistics.fmean(base_rows[i][0] for i in shared),
            "best_mean": statistics.fmean(best_rows[i][0] for i in shared),
            "delta": statistics.fmean(deltas),
            "ci95": [lo, hi],
            "by_capability": {
                name: {"n": len(values), "delta": statistics.fmean(values)}
                for name, values in sorted(by_cap.items())
            },
        }

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    print(f"run {payload['run_id']} status={payload['status']} stop={payload['stop_reason']}")
    for row in payload["rounds"]:
        print(
            f"  round {row['round']}: {row['score']} (base {row['baseline']}, "
            f"delta {row['delta']}) accepted={row['accepted']} promoted={row['promoted']}"
        )
    cum = payload.get("cumulative")
    if not cum:
        print(f"no comparable score files for base={base} best={best}")
        return 1
    print(
        f"\ncumulative {base} -> {best}: {cum['base_mean']:.4f} -> {cum['best_mean']:.4f} "
        f"delta={cum['delta']:+.4f} 95% CI [{cum['ci95'][0]:+.4f}, {cum['ci95'][1]:+.4f}] "
        f"over {cum['items']} paired items"
    )
    for name, value in cum["by_capability"].items():
        print(f"  {name:<52} n={value['n']:<4} delta={value['delta']:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
