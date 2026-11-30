#!/usr/bin/env python3
"""Paired comparison of two RSI val score files (same item ids).

    rsi_compare.py base/scores.jsonl cand/scores.jsonl [--boot 4000]

Prints the overall delta with a paired bootstrap CI and the per-capability
deltas, which is the evidence the acceptance rule is too coarse to show.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
from collections import defaultdict
from pathlib import Path

#: The RSI checkout that owns the capability rule. Defaults to the repo this
#: script sits in (``agentic_data/rsi`` -> repo root -> ``src``).
RSI_SRC = os.environ.get("RSI_SRC") or str(Path(__file__).resolve().parents[2] / "src")


def load(path: Path) -> dict[str, float]:
    rows: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        rows[str(row["item_id"])] = float(row["score"])
    return rows


def capability_of(path: Path) -> dict[str, str]:
    """Capability per item id, using the same rule as the RSI adapter."""
    import sys

    sys.path.insert(0, RSI_SRC)
    from rsi.adapters.verl_agentic_rl import capability_for

    caps: dict[str, str] = {}
    raw = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    for line in raw:
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        try:
            caps[str(row["item_id"])] = capability_for(str(row.get("source") or ""), str(row.get("task_type") or ""))
        except Exception:  # noqa: BLE001
            caps[str(row["item_id"])] = f"unknown.{row.get('task_type')}"
    return caps


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("base")
    parser.add_argument("candidate")
    parser.add_argument("--boot", type=int, default=4000)
    args = parser.parse_args()
    base_path, cand_path = Path(args.base), Path(args.candidate)
    base, cand = load(base_path), load(cand_path)
    shared = sorted(set(base) & set(cand))
    if not shared:
        print("no shared item ids")
        return 1
    deltas = [cand[i] - base[i] for i in shared]
    mean_delta = statistics.fmean(deltas)
    rng = random.Random(0)
    boots = []
    for _ in range(args.boot):
        boots.append(statistics.fmean(rng.choice(deltas) for _ in deltas))
    boots.sort()
    lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]
    caps = capability_of(cand_path)
    by_cap: dict[str, list[float]] = defaultdict(list)
    for item in shared:
        by_cap[caps.get(item, "unknown")].append(cand[item] - base[item])
    print(f"items={len(shared)} base={statistics.fmean(base[i] for i in shared):.4f} "
          f"cand={statistics.fmean(cand[i] for i in shared):.4f}")
    print(f"delta={mean_delta:+.4f}  95% paired-bootstrap CI [{lo:+.4f}, {hi:+.4f}]")
    for name in sorted(by_cap):
        values = by_cap[name]
        sub = sorted(statistics.fmean(rng.choice(values) for _ in values) for _ in range(min(args.boot, 2000)))
        slo, shi = sub[int(0.025 * len(sub))], sub[int(0.975 * len(sub)) - 1]
        print(
            f"  {name:<52} n={len(values):<4} delta={statistics.fmean(values):+.4f} "
            f"CI [{slo:+.4f}, {shi:+.4f}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
