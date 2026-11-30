"""Tests for ``core.analysis``: paired comparison and run tables."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from rsi.core.analysis import (
    compare_score_rows,
    find_scores,
    group_of,
    load_score_rows,
    paired_bootstrap,
    record_scores,
    round_table,
)


class PairingTests(unittest.TestCase):
    def test_bootstrap_is_deterministic_and_brackets_the_mean(self) -> None:
        deltas = [0.1, -0.05, 0.2, 0.0, 0.3]
        first = paired_bootstrap(deltas, boot=500, seed=3)
        second = paired_bootstrap(deltas, boot=500, seed=3)
        self.assertEqual(first, second)
        self.assertEqual(first["n"], 5)
        self.assertAlmostEqual(first["mean"], 0.11)
        self.assertLessEqual(first["ci95"][0], first["mean"])
        self.assertGreaterEqual(first["ci95"][1], first["mean"])

    def test_empty_deltas(self) -> None:
        self.assertEqual(paired_bootstrap([]), {"n": 0, "mean": 0.0, "ci95": [None, None]})

    def test_group_falls_back_from_capability_to_task_family(self) -> None:
        self.assertEqual(group_of({"capability": "cap.x"}), "cap.x")
        self.assertEqual(group_of({"task_type": "mt_fc"}), "mt_fc")
        self.assertEqual(group_of({"source": "procedural_st"}), "procedural_st")
        self.assertEqual(group_of({}), "unknown")

    def test_compare_uses_only_shared_item_ids(self) -> None:
        base = {
            "a": {"score": 0.2, "capability": "cap.x"},
            "b": {"score": 0.5, "capability": "cap.y"},
            "base-only": {"score": 1.0, "capability": "cap.z"},
        }
        candidate = {
            "a": {"score": 0.4, "capability": "cap.x"},
            "b": {"score": 0.5, "capability": "cap.y"},
            "cand-only": {"score": 0.0, "capability": "cap.z"},
        }
        result = compare_score_rows(base, candidate, boot=200, seed=0)
        self.assertEqual(result["items"], 2)
        self.assertEqual(set(result["by_capability"]), {"cap.x", "cap.y"})
        self.assertAlmostEqual(result["delta"], 0.1)
        self.assertGreater(result["by_capability"]["cap.x"]["mean"], 0)
        self.assertEqual(result["by_capability"]["cap.y"]["mean"], 0.0)

    def test_round_table_flattens_validation_fields(self) -> None:
        state = {
            "history": [
                {
                    "round": 0,
                    "synthesize": {"dataset_id": "d0", "num_samples": 10},
                    "train": {"candidate": "ckpt_v001", "steps": 5},
                    "validation": {
                        "score": 0.6,
                        "baseline": 0.4,
                        "delta": 0.2,
                        "accepted": True,
                        "capability_deltas": {"agentic.math_code_reasoning": 0.2},
                    },
                    "promote": {"promoted": True},
                }
            ]
        }
        rows = round_table(state)
        self.assertEqual(rows[0]["dataset"], "d0")
        self.assertEqual(rows[0]["deltas"], {"math_code_reasoning": 0.2})
        self.assertTrue(rows[0]["accepted"])
        self.assertTrue(rows[0]["promoted"])


class ScoreFileTests(unittest.TestCase):
    def test_load_rows_tolerates_bad_lines_and_skips_non_numeric_scores(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "scores.jsonl"
            path.write_text(
                "\n".join(
                    [
                        "{not json",
                        json.dumps({"item_id": "a", "score": 0.5, "capability": "cap.a"}),
                        json.dumps({"item_id": "b", "score": True}),
                        json.dumps({"task_id": "c", "score": 1.0, "task_type": "mt_fc"}),
                    ]
                )
                + "\n"
            )
            rows = load_score_rows(path)
        self.assertEqual(set(rows), {"a", "c"})
        self.assertEqual(rows["c"]["task_type"], "mt_fc")

    def test_find_scores_picks_the_newest_matching_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            collect = run / "rounds/round-0000/collect/bench-a/ckpt_v001/scores.jsonl"
            validation = run / "rounds/round-0000/validation/bench-b/ckpt_v001/scores.jsonl"
            for path in (collect, validation):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}\n")
            os.utime(collect, (100, 100))
            os.utime(validation, (200, 200))
            self.assertEqual(find_scores(run, "ckpt_v001"), validation)
            self.assertIsNone(find_scores(run, "ckpt_v999"))

    def test_find_scores_prefers_the_recorded_index(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            custom = run / "custom-scores" / "ckpt_v001.jsonl"
            custom.parent.mkdir(parents=True)
            custom.write_text('{"item_id": "a", "score": 1.0}\n')
            record_scores(
                run,
                checkpoint_id="ckpt_v001",
                benchmark="agentic_val",
                scores_path=custom,
            )
            self.assertEqual(find_scores(run, "ckpt_v001"), custom)

    def test_find_scores_reads_the_report_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            custom = run / "elsewhere" / "scores.jsonl"
            custom.parent.mkdir(parents=True)
            custom.write_text('{"item_id": "a", "score": 1.0}\n')
            report = run / "rounds/round-0000/validation/benchmark-abcd1234.json"
            report.parent.mkdir(parents=True)
            report.write_text(
                json.dumps(
                    {
                        "checkpoint_id": "ckpt_v002",
                        "benchmark": "agentic_val",
                        "metadata": {"scores_path": str(custom)},
                    }
                )
            )
            self.assertEqual(find_scores(run, "ckpt_v002"), custom)


if __name__ == "__main__":
    unittest.main()
