#!/usr/bin/env python3
"""Summarise an RSI run: per-round data / score / capability deltas.

    rsi_report.py <run dir> [--json]

Reads ``state.json`` + ``checkpoints/registry.json`` and prints one block per
round, which is the evidence that the loop is (or is not) improving.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    run = Path(args.run_dir)
    state = json.loads((run / "state.json").read_text())
    registry_path = run / "checkpoints" / "registry.json"
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else {}

    rows = []
    for record in state.get("history") or []:
        validation = record.get("validation") or {}
        train = record.get("train") or {}
        synth = record.get("synthesize") or {}
        deltas = {
            key.split(".", 1)[-1]: round(value, 4)
            for key, value in (validation.get("capability_deltas") or {}).items()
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
    payload = {
        "run_id": state.get("run_id"),
        "status": state.get("status"),
        "stop_reason": state.get("stop_reason"),
        "best_checkpoint": state.get("best_checkpoint"),
        "best_score": state.get("best_score"),
        "rounds": rows,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    print(f"run {payload['run_id']} status={payload['status']} best={payload['best_checkpoint']} {payload['best_score']}")
    for row in rows:
        print(
            f"\nround {row['round']}: {row['dataset']} rows={row['rows']} "
            f"targets={row['targets']}"
        )
        print(
            f"  candidate={row['candidate']} steps={row['steps']} "
            f"score={row['score']} baseline={row['baseline']} delta={row['delta']} "
            f"accepted={row['accepted']} promoted={row['promoted']}"
        )
        if row["deltas"]:
            print(f"  deltas={row['deltas']}")
        if row["reason"]:
            print(f"  reason={row['reason']}")
    if registry:
        print("\ncheckpoints:")
        for cid, raw in registry.get("checkpoints", {}).items():
            print(f"  {cid} v{raw['version']} {raw['status']} {raw['model_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
