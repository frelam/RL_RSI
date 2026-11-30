"""CLI tests for ``report``, ``compare``, ``final-check`` and ``--env-file``."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from rsi.cli import _load_env_file, main
from rsi.core.analysis import find_scores


def _scores(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    return path


class CliAnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name) / "run"
        self.run.mkdir()
        state = {
            "run_id": "r1",
            "status": "stopped",
            "stop_reason": "max_rounds",
            "best_checkpoint": "ckpt_v001",
            "best_score": 0.6,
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
            ],
        }
        (self.run / "state.json").write_text(json.dumps(state))
        (self.run / "checkpoints").mkdir()
        (self.run / "checkpoints/registry.json").write_text(
            json.dumps(
                {
                    "current": "ckpt_v001",
                    "checkpoints": {
                        "ckpt_v000": {
                            "id": "ckpt_v000",
                            "version": 0,
                            "model_path": "/base",
                            "status": "archived",
                            "metrics": {},
                        },
                        "ckpt_v001": {
                            "id": "ckpt_v001",
                            "version": 1,
                            "model_path": "/cand",
                            "status": "current",
                            "metrics": {},
                        },
                    },
                }
            )
        )
        self.candidate = _scores(
            self.run / "rounds/round-0000/collect/bench-a/ckpt_v001/scores.jsonl",
            [
                {"item_id": "i1", "score": 1.0, "capability": "cap.a"},
                {"item_id": "i2", "score": 0.0, "capability": "cap.b"},
            ],
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _run(self, argv: list[str]) -> tuple[int, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(argv)
        return code, stdout.getvalue()

    def test_report_prints_the_round_table(self) -> None:
        code, out = self._run(["report", str(self.run)])
        self.assertEqual(code, 0)
        self.assertIn("round 0", out)
        self.assertIn("ckpt_v001", out)

    def test_compare_json_reports_shared_items(self) -> None:
        base = _scores(
            Path(self.tmp.name) / "base.jsonl",
            [
                {"item_id": "i1", "score": 0.0, "capability": "cap.a"},
                {"item_id": "i2", "score": 0.0, "capability": "cap.b"},
            ],
        )
        code, out = self._run(
            ["compare", str(base), str(self.candidate), "--boot", "200", "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["items"], 2)
        self.assertAlmostEqual(payload["delta"], 0.5)

    def test_final_check_with_explicit_base_scores(self) -> None:
        base = _scores(
            Path(self.tmp.name) / "base.jsonl",
            [
                {"item_id": "i1", "score": 0.0, "capability": "cap.a"},
                {"item_id": "i2", "score": 0.0, "capability": "cap.b"},
            ],
        )
        code, out = self._run(
            ["final-check", str(self.run), "--base-scores", str(base), "--boot", "200", "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["cumulative"]["items"], 2)
        self.assertEqual(payload["base"], "ckpt_v000")
        self.assertEqual(payload["best"], "ckpt_v001")

    def test_final_check_without_base_scores_points_at_rsi_score(self) -> None:
        code, out = self._run(["final-check", str(self.run)])
        self.assertEqual(code, 1)
        self.assertIn("rsi score", out)

    def test_score_runs_the_configured_benchmark(self) -> None:
        bench = Path(self.tmp.name) / "bench.jsonl"
        bench.write_text(
            "\n".join(
                json.dumps(
                    {
                        "id": f"q{index}",
                        "prompt": f"question {index}",
                        "reference": str(index),
                        "scorer": "contains",
                        "capability": "math.reasoning",
                    }
                )
                for index in (1, 2)
            )
            + "\n"
        )
        config = Path(self.tmp.name) / "config.yaml"
        config.write_text(
            "run: {id: score-test}\n"
            "benchmark:\n"
            "  benchmarks:\n"
            "    agentic_val:\n"
            "      type: jsonl\n"
            f"      path: '{bench.as_posix()}'\n"
            "      pass_threshold: 0.5\n"
        )
        (self.run / "run.json").write_text(
            json.dumps({"run_id": "r1", "config_source": str(config)})
        )
        code, out = self._run(
            [
                "score",
                str(self.run),
                "--checkpoint",
                "ckpt_v001",
                "--benchmark",
                "agentic_val",
                "--round",
                "0",
            ]
        )
        self.assertEqual(code, 0)
        self.assertIn("items=2", out)
        self.assertTrue(
            list(
                (self.run / "analysis").glob(
                    "score-ckpt_v001-r0/rounds/round-0000/collect/benchmark-*.json"
                )
            )
        )

    def test_score_ad_hoc_with_config_and_model(self) -> None:
        val = Path(self.tmp.name) / "val.jsonl"
        val.write_text(
            json.dumps(
                {
                    "prompt": [{"role": "user", "content": "q"}],
                    "extra_info": {
                        "task_id": "t1",
                        "task_type": "st_fc",
                        "source": "procedural_st",
                    },
                }
            )
            + "\n"
        )
        progress = (
            "import json, pathlib, sys\n"
            "out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)\n"
            "(out / 'progress.jsonl').write_text(json.dumps({'task_id': 't1', 'scores': [1.0]}) + '\\n')\n"
        )
        config = Path(self.tmp.name) / "adhoc.yaml"
        config.write_text(
            "run: {id: adhoc}\n"
            "benchmark:\n"
            "  benchmarks:\n"
            "    agentic_val:\n"
            "      type: rollout_scores\n"
            f"      command: [{sys.executable}, -c, {json.dumps(progress)}, '{{output_dir}}']\n"
            f"      val_path: '{val.as_posix()}'\n"
            "      k: 1\n"
        )
        model = Path(self.tmp.name) / "model"
        model.mkdir()
        out = Path(self.tmp.name) / "score-out"
        code, stdout = self._run(
            [
                "score",
                "--config",
                str(config),
                "--model",
                str(model),
                "--benchmark",
                "agentic_val",
                "--round",
                "0",
                "--out",
                str(out),
            ]
        )
        self.assertEqual(code, 0, msg=stdout)
        self.assertIn("items=1", stdout)
        scores = find_scores(out, "ckpt_external")
        self.assertIsNotNone(scores)
        self.assertTrue(Path(scores).is_file())

    def test_validate_offline_skips_missing_deployment_artifacts(self) -> None:
        config = Path(self.tmp.name) / "offline.yaml"
        config.write_text(
            "run: {id: offline}\n"
            f"paths: {{runs_dir: '{(Path(self.tmp.name) / 'runs').as_posix()}'}}\n"
            "data:\n"
            "  provider: tool_rl_mixture\n"
            "  tool_rl_mixture:\n"
            f"    pool_dir: '{(Path(self.tmp.name) / 'missing-pool').as_posix()}'\n"
        )
        code, stdout = self._run(["validate", "--config", str(config), "--offline", "--quiet"])
        self.assertEqual(code, 0, msg=stdout)

    def test_validate_strict_rejects_unknown_keys(self) -> None:
        config = Path(self.tmp.name) / "strict.yaml"
        config.write_text(
            "run: {id: strict}\n"
            f"paths: {{runs_dir: '{(Path(self.tmp.name) / 'runs').as_posix()}'}}\n"
            "trainer:\n"
            "  type: command\n"
            f"  command: [{sys.executable}, -c, pass]\n"
            "  detatch: true\n"
        )
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(["validate", "--config", str(config), "--strict", "--quiet"])
        self.assertEqual(code, 1)
        self.assertIn("unknown config keys", stderr.getvalue())

    def test_env_file_sets_missing_variables_only(self) -> None:
        path = Path(self.tmp.name) / "env"
        path.write_text("RSI_TEST_FROM_FILE=42\nexport RSI_TEST_QUOTED='quoted'\n")
        os.environ.pop("RSI_TEST_FROM_FILE", None)
        os.environ.pop("RSI_TEST_QUOTED", None)
        try:
            _load_env_file(str(path))
            self.assertEqual(os.environ["RSI_TEST_FROM_FILE"], "42")
            self.assertEqual(os.environ["RSI_TEST_QUOTED"], "quoted")
            os.environ["RSI_TEST_FROM_FILE"] = "shell"
            _load_env_file(str(path))
            self.assertEqual(os.environ["RSI_TEST_FROM_FILE"], "shell")
        finally:
            os.environ.pop("RSI_TEST_FROM_FILE", None)
            os.environ.pop("RSI_TEST_QUOTED", None)


if __name__ == "__main__":
    unittest.main()
