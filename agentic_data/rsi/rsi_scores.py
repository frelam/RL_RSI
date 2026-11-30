#!/usr/bin/env python3
"""Turn passk_filter progress lines into per-task scores for the RSI benchmark.

The progress file has one line per scored prompt::

    {"task_id": ..., "scores": [s1, s2], "n_solve": 1, "pass_rate": 0.5}

RSI compares the incumbent and the candidate on identical item ids, so every
row of the val parquet is emitted -- a prompt whose rollout crashed scores 0
instead of disappearing (dropping it would make the two reports incomparable).

With ``--dump`` (the passk_filter ``--dump-jsonl`` file) each row also carries
the rollout's first user prompt and final answer, truncated to ``--max-chars``.
That text is what the RSI LLM judge reads; without it the judge only sees item
ids and scores and cannot diagnose anything.

usage: rsi_scores.py --val heldout.parquet --progress progress.jsonl --out scores.jsonl --k 2
       rsi_scores.py ... --dump rollouts.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq


def _prompt_text(record: dict, limit: int) -> str:
    messages = record.get("prompt")
    if not isinstance(messages, list):
        return ""
    parts = [
        str(message.get("content") or "")
        for message in messages
        if isinstance(message, dict) and message.get("role") == "user"
    ]
    return "\n".join(parts)[:limit]


def _response_text(record: dict, limit: int) -> str:
    text = record.get("final_answer")
    if not text:
        turns = record.get("turns")
        if isinstance(turns, list):
            for turn in reversed(turns):
                if isinstance(turn, dict) and turn.get("assistant"):
                    text = turn.get("assistant")
                    break
    return str(text or "")[:limit]


def _load_dump(path: Path | None, limit: int) -> dict[str, dict]:
    """First rollout record per task id (k records per task when k > 1)."""
    records: dict[str, dict] = {}
    if path is None or not path.is_file():
        return records
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue
            task_id = str(record.get("task_id") or "")
            if task_id and task_id not in records:
                records[task_id] = record
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val", required=True)
    parser.add_argument("--progress", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--dump", default="", help="passk_filter --dump-jsonl output (rollout text)")
    parser.add_argument("--max-chars", type=int, default=4000)
    args = parser.parse_args()

    progress: dict[str, dict] = {}
    path = Path(args.progress)
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("task_id"):
                progress[str(row["task_id"])] = row

    dump = _load_dump(Path(args.dump) if args.dump else None, args.max_chars)

    rows = pq.read_table(args.val).to_pylist()
    out_rows: list[dict] = []
    missing = 0
    with_text = 0
    by_type: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        extra = row.get("extra_info") if isinstance(row.get("extra_info"), dict) else {}
        task_id = str(extra.get("task_id") or "")
        if not task_id:
            continue
        hit = progress.get(task_id)
        scores = [float(value) for value in (hit or {}).get("scores") or []]
        if hit is None:
            missing += 1
        score = sum(scores) / len(scores) if scores else 0.0
        task_type = str(extra.get("task_type") or "")
        source = str(extra.get("source") or "")
        by_type[task_type].append(score)
        out_row = {
            "item_id": task_id,
            "task_type": task_type,
            "source": source,
            "score": round(score, 6),
            "num_samples": len(scores) or args.k,
            "n_solve": (hit or {}).get("n_solve", 0),
        }
        record = dump.get(task_id)
        if record is not None:
            prompt = _prompt_text(record, args.max_chars)
            response = _response_text(record, args.max_chars)
            if prompt or response:
                out_row["prompt"] = prompt
                out_row["response"] = response
                with_text += 1
        out_rows.append(out_row)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in out_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[rsi-scores] rows={len(out_rows)} missing_rollouts={missing} -> {out_path}")
    if args.dump:
        print(f"[rsi-scores] rollout text: {with_text}/{len(out_rows)} rows (dump={args.dump})")
    overall = statistics.fmean(row["score"] for row in out_rows) if out_rows else 0.0
    print(f"[rsi-scores] mean={overall:.4f}")
    for task_type in sorted(by_type):
        values = by_type[task_type]
        print(f"[rsi-scores]   {task_type:<12} n={len(values):<4} mean={statistics.fmean(values):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
