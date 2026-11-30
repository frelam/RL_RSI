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

try:  # pyarrow is optional
    import pyarrow as pa
    import pyarrow.parquet as pq

    HAVE_PYARROW = True
except ImportError:  # pragma: no cover - depends on the install
    HAVE_PYARROW = False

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


_WRITE_PROGRESS = (
    "import json, pathlib, sys\n"
    "out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)\n"
    "rows = [{'task_id': 't1', 'scores': [1.0, 0.0], 'n_solve': 1},"
    "        {'task_id': 't2', 'scores': [1.0, 1.0]}]\n"
    "(out / 'progress.jsonl').write_text('\\n'.join(json.dumps(r) for r in rows) + '\\n')\n"
)


class RolloutScoresBenchmarkTest(unittest.TestCase):
    """The command runs rollouts; RSI turns progress into per-item scores."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.val = self.root / "val.jsonl"
        self.val.write_text(
            "\n".join(
                json.dumps(
                    {
                        "prompt": [{"role": "user", "content": f"q{index}"}],
                        "extra_info": {
                            "task_id": f"t{index}",
                            "task_type": "st_fc",
                            "source": "procedural_st",
                        },
                    }
                )
                for index in (1, 2, 3)
            )
            + "\n"
        )
        self.config_path = self.root / "config.yaml"
        self.config_path.write_text(
            f"""
run: {{id: rollout-test}}
benchmark:
  benchmarks:
    agentic_val:
      type: rollout_scores
      command: [{sys.executable}, -c, ""]
      val_path: {self.val.as_posix()!r}
      scores_path: "{{output_dir}}/{{checkpoint_id}}/scores.jsonl"
      cache_dir: "{self.root.as_posix()}/cache"
      pass_threshold: 0.9
      k: 2
"""
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _runtime(self, name: str):
        config = load_config(self.config_path)
        config.set(
            "benchmark.benchmarks.agentic_val.command",
            [sys.executable, "-c", _WRITE_PROGRESS, "{output_dir}"],
        )
        return config, Runtime(config, run_id=name, runs_dir=self.root / name, quiet=True)

    def _checkpoint(self, checkpoint_id: str, path: str) -> Checkpoint:
        return Checkpoint(id=checkpoint_id, version=0, model_path=str(self.root / path))

    def test_progress_is_mapped_to_items_and_missing_rollouts_score_zero(self) -> None:
        _, runtime = self._runtime("r1")
        try:
            report = runtime.benchmark("agentic_val").evaluate(
                self._checkpoint("ckpt_v001", "a"), 0
            )
        finally:
            runtime.close()
        self.assertEqual(report.num_items, 3)
        self.assertEqual(report.benchmark, "agentic_val")
        self.assertEqual(report.metadata["missing"], 1)
        scores = {item.item_id: item.score for item in report.items}
        self.assertAlmostEqual(scores["t1"], 0.5)
        self.assertAlmostEqual(scores["t2"], 1.0)
        self.assertAlmostEqual(scores["t3"], 0.0)
        t3 = next(item for item in report.items if item.item_id == "t3")
        self.assertEqual(t3.num_samples, 2)  # k fallback keeps the item comparable
        self.assertTrue(Path(report.metadata["scores_path"]).is_file())

    def test_pass_rate_mode_counts_rollouts_above_the_threshold(self) -> None:
        config, runtime = self._runtime("r2")
        config.set("benchmark.benchmarks.agentic_val.score", "pass_rate")
        try:
            report = runtime.benchmark("agentic_val").evaluate(
                self._checkpoint("ckpt_v002", "b"), 0
            )
        finally:
            runtime.close()
        scores = {item.item_id: item.score for item in report.items}
        self.assertAlmostEqual(scores["t1"], 0.5)
        self.assertAlmostEqual(scores["t2"], 1.0)
        self.assertAlmostEqual(scores["t3"], 0.0)

    def test_dump_text_reaches_the_report(self) -> None:
        dump = self.root / "rollouts.jsonl"
        dump.write_text(
            json.dumps(
                {
                    "task_id": "t1",
                    "prompt": [
                        {"role": "system", "content": "be brief"},
                        {"role": "user", "content": "question one"},
                    ],
                    "final_answer": "answer one",
                }
            )
            + "\n"
        )
        config, runtime = self._runtime("r3")
        config.set("benchmark.benchmarks.agentic_val.dump_path", str(dump))
        try:
            report = runtime.benchmark("agentic_val").evaluate(
                self._checkpoint("ckpt_v003", "c"), 0
            )
        finally:
            runtime.close()
        self.assertEqual(report.metadata["prompts"]["t1"], "question one")
        item = next(item for item in report.items if item.item_id == "t1")
        self.assertEqual(item.response, "answer one")

    def test_missing_progress_file_is_an_error(self) -> None:
        config = load_config(self.config_path)
        config.set("benchmark.benchmarks.agentic_val.command", [sys.executable, "-c", "pass"])
        runtime = Runtime(config, run_id="r4", runs_dir=self.root / "r4", quiet=True)
        try:
            with self.assertRaises(Exception):
                runtime.benchmark("agentic_val").evaluate(
                    self._checkpoint("ckpt_v004", "d"), 0
                )
        finally:
            runtime.close()

    def test_progress_that_matches_no_val_item_is_an_error(self) -> None:
        script = (
            "import json, pathlib, sys\n"
            "out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)\n"
            "(out / 'progress.jsonl').write_text(json.dumps({'task_id': 'other', 'scores': [1.0]}) + '\\n')\n"
        )
        config = load_config(self.config_path)
        config.set(
            "benchmark.benchmarks.agentic_val.command",
            [sys.executable, "-c", script, "{output_dir}"],
        )
        runtime = Runtime(config, run_id="r5", runs_dir=self.root / "r5", quiet=True)
        try:
            with self.assertRaises(Exception):
                runtime.benchmark("agentic_val").evaluate(
                    self._checkpoint("ckpt_v005", "e"), 0
                )
        finally:
            runtime.close()

    def test_cache_key_includes_the_rollout_count(self) -> None:
        config, runtime = self._runtime("r6")
        try:
            bench = runtime.benchmark("agentic_val")
            config.set("benchmark.benchmarks.agentic_val.k", 4)
            runtime._cache.clear()
            bench4 = runtime.benchmark("agentic_val")
            checkpoint = self._checkpoint("ckpt_v006", "f")
            self.assertNotEqual(bench._cache_path(checkpoint), bench4._cache_path(checkpoint))
        finally:
            runtime.close()

    @unittest.skipUnless(HAVE_PYARROW, "pyarrow is optional")
    def test_parquet_validation_set(self) -> None:
        parquet = self.root / "val.parquet"
        pq.write_table(
            pa.table(
                {
                    "prompt": [[{"role": "user", "content": "question"}]],
                    "extra_info": [
                        {"task_id": "p1", "task_type": "st_fc", "source": "procedural_st"}
                    ],
                }
            ),
            parquet,
        )
        script = (
            "import json, pathlib, sys\n"
            "out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)\n"
            "(out / 'progress.jsonl').write_text(json.dumps({'task_id': 'p1', 'scores': [1.0]}) + '\\n')\n"
        )
        config, runtime = self._runtime("r7")
        config.set("benchmark.benchmarks.agentic_val.val_path", str(parquet))
        config.set(
            "benchmark.benchmarks.agentic_val.command",
            [sys.executable, "-c", script, "{output_dir}"],
        )
        try:
            report = runtime.benchmark("agentic_val").evaluate(
                self._checkpoint("ckpt_v007", "g"), 0
            )
        finally:
            runtime.close()
        self.assertEqual(report.num_items, 1)
        self.assertAlmostEqual(report.items[0].score, 1.0)


if __name__ == "__main__":
    unittest.main()
