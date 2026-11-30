"""Tests for the ``jsonl_scores`` benchmark used by the tool_rl bridge."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from rsi.adapters import benchmark as benchmark_adapter  # noqa: F401 - registration
from rsi.core.config import load_config
from rsi.core.runtime import Runtime
from rsi.core.types import Checkpoint

#: The command runs in-process and copies a fixture to <output_dir>/<checkpoint_id>.
_COPY_SCRIPT = (
    "import pathlib, shutil, sys\n"
    "target = pathlib.Path(sys.argv[1]) / sys.argv[2] / 'scores.jsonl'\n"
    "target.parent.mkdir(parents=True, exist_ok=True)\n"
    "shutil.copyfile(sys.argv[3], target)\n"
)


def _copy_command(fixture: Path) -> list[str]:
    """An external evaluator stand-in for any OS: writes the scores file once."""
    return [sys.executable, "-c", _COPY_SCRIPT, "{output_dir}", "{checkpoint_id}", fixture.as_posix()]


def _write_scores(path: Path) -> None:
    """35 st_fc rows (kept) and 5 irrelevance rows (below min_capability_items)."""
    rows = []
    for index in range(35):
        rows.append(
            {
                "item_id": f"st-{index}",
                "task_type": "st_fc",
                "source": "procedural_st",
                "score": 1.0 if index % 2 == 0 else 0.0,
                "num_samples": 2,
            }
        )
    for index in range(5):
        rows.append(
            {
                "item_id": f"irr-{index}",
                "task_type": "irrelevance",
                "source": "hammer",
                "score": 1.0,
                "num_samples": 2,
            }
        )
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")


class JsonlScoresBenchmarkTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fixture = self.root / "scores.jsonl"
        _write_scores(self.fixture)
        self.config_path = self.root / "config.yaml"
        self.config_path.write_text(
            f"""
run: {{id: bench-test}}
benchmark:
  benchmarks:
    agentic_val:
      type: jsonl_scores
      command: [{sys.executable}, -c, ""]
      scores_path: "{{output_dir}}/{{checkpoint_id}}/scores.jsonl"
      cache_dir: "{self.root.as_posix()}/cache"
      pass_threshold: 0.9
      min_capability_items: 30
"""
        )
        self.config = load_config(self.config_path)
        self.config.set("benchmark.benchmarks.agentic_val.command", _copy_command(self.fixture))
        self.runtime = Runtime(self.config, run_id="t", runs_dir=self.root / "runs", quiet=True)

    def tearDown(self) -> None:
        self.runtime.close()
        self.tmp.cleanup()

    def _checkpoint(self, checkpoint_id: str, path: str) -> Checkpoint:
        return Checkpoint(id=checkpoint_id, version=0, model_path=str(self.root / path))

    def test_maps_items_and_drops_thin_capabilities(self) -> None:
        report = self.runtime.benchmark("agentic_val").evaluate(self._checkpoint("ckpt_v000", "a"), 0)
        self.assertEqual(report.num_items, 35)  # irrelevance has only 5 rows
        self.assertEqual(
            sorted(report.capabilities), ["agentic.single_turn_tool_call"]
        )
        self.assertAlmostEqual(
            report.capabilities["agentic.single_turn_tool_call"], 18 / 35, places=6
        )
        self.assertAlmostEqual(report.aggregates["mean_score"], 18 / 35, places=6)
        self.assertEqual({item.capability for item in report.items}, {"agentic.single_turn_tool_call"})

    def test_cache_is_keyed_by_model_path(self) -> None:
        bench = self.runtime.benchmark("agentic_val")
        first = bench.evaluate(self._checkpoint("ckpt_v000", "a"), 0)
        again = bench.evaluate(self._checkpoint("ckpt_v000", "a"), 1)
        self.assertTrue(again.metadata.get("cached"))
        self.assertEqual(again.round, 1)  # report is re-scoped to the asking round
        self.assertEqual(again.items[0].item_id, first.items[0].item_id)
        other = bench.evaluate(self._checkpoint("ckpt_v001", "b"), 1)
        self.assertFalse(other.metadata.get("cached"))

    def test_missing_scores_file_is_an_error(self) -> None:
        config = load_config(self.config_path)
        config.set("benchmark.benchmarks.agentic_val.command", [sys.executable, "-c", "pass"])
        runtime = Runtime(config, run_id="t2", runs_dir=self.root / "runs2", quiet=True)
        try:
            with self.assertRaises(Exception):
                runtime.benchmark("agentic_val").evaluate(self._checkpoint("ckpt_v002", "c"), 0)
        finally:
            runtime.close()

    def test_rollout_text_reaches_the_report(self) -> None:
        """A scores row with prompt/response must surface them for the LLM judge."""
        fixture = self.root / "scores_text.jsonl"
        rows = [
            {
                "item_id": f"st-{index}",
                "task_type": "st_fc",
                "source": "procedural_st",
                "score": 0.0 if index == 0 else 1.0,
                "num_samples": 4,
                "prompt": f"prompt {index}",
                "response": f"response {index}",
            }
            for index in range(35)
        ]
        fixture.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        config = load_config(self.config_path)
        config.set("benchmark.benchmarks.agentic_val.command", _copy_command(fixture))
        runtime = Runtime(config, run_id="t3", runs_dir=self.root / "runs3", quiet=True)
        try:
            report = runtime.benchmark("agentic_val").evaluate(self._checkpoint("ckpt_v003", "d"), 0)
            failed = next(item for item in report.items if item.item_id == "st-0")
            self.assertEqual(failed.response, "response 0")
            self.assertEqual(report.metadata["prompts"]["st-0"], "prompt 0")
        finally:
            runtime.close()

    def test_cached_report_keeps_the_rollout_text(self) -> None:
        """A cached incumbent must still give the LLM judge its prompt text."""
        fixture = self.root / "scores_text.jsonl"
        rows = [
            {
                "item_id": f"st-{index}",
                "task_type": "st_fc",
                "source": "procedural_st",
                "score": 1.0,
                "num_samples": 2,
                "prompt": f"prompt {index}",
                "response": f"response {index}",
            }
            for index in range(35)
        ]
        fixture.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        config = load_config(self.config_path)
        config.set("benchmark.benchmarks.agentic_val.command", _copy_command(fixture))
        runtime = Runtime(config, run_id="t4", runs_dir=self.root / "runs4", quiet=True)
        try:
            bench = runtime.benchmark("agentic_val")
            bench.evaluate(self._checkpoint("ckpt_v004", "e"), 0)
            cached = bench.evaluate(self._checkpoint("ckpt_v004", "e"), 1)
            self.assertTrue(cached.metadata.get("cached"))
            self.assertEqual(cached.metadata["prompts"]["st-3"], "prompt 3")
        finally:
            runtime.close()


if __name__ == "__main__":
    unittest.main()
