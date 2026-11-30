from __future__ import annotations

import importlib.util
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import yaml

from rsi.cli import main
from rsi.core.jsonio import read_json
from tests.helpers import REPO_ROOT


def _write_config(td: str, name: str, extra: str) -> Path:
    """A config that extends the packaged mock defaults (absolute include)."""
    path = Path(td) / name
    path.write_text(
        f"include: [{(REPO_ROOT / 'src' / 'rsi' / 'resources' / 'default.yaml').as_posix()}]\n{extra}",
        encoding="utf-8",
    )
    return path


def _task_abilities(*presets: str) -> dict[str, float]:
    raw = yaml.safe_load(
        (REPO_ROOT / "configs" / "tasks.yaml").read_text(encoding="utf-8")
    )
    abilities: dict[str, float] = {}
    for preset in presets:
        for ability, weight in (raw["tasks"][preset].get("abilities") or {}).items():
            key = str(ability)
            abilities[key] = max(abilities.get(key, 0.0), float(weight))
    return abilities


def _task_config(abilities: dict[str, float], *, gain: float, min_delta: float = 0.0) -> str:
    """A mock benchmark that measures every ability in the task preset."""
    extra = {
        "analyze": {"methods": [{"type": "rule", "name": "rule"}]},
        "stop": {"policies": [{"type": "max_rounds", "max_rounds": 2}]},
        "collect": {"benchmark": {"names": ["task"]}},
        "validate": {"min_delta": min_delta},
        "benchmark": {
            "benchmarks": {
                "task": {
                    "type": "mock",
                    "items_per_capability": 1,
                    "pass_threshold": 0.5,
                    "max_gain_versions": 4,
                    "noise": 0.0,
                    "subcapabilities": ["core"],
                    "capabilities": {
                        name: {"base": 0.3, "gain": gain} for name in abilities
                    },
                }
            }
        },
    }
    return yaml.safe_dump(extra, sort_keys=False)


class LoopSmokeTests(unittest.TestCase):
    def test_run_without_config_uses_defaults_and_variables(self) -> None:
        previous = os.getcwd()
        with tempfile.TemporaryDirectory() as td:
            os.chdir(td)
            try:
                stdout, stderr = io.StringIO(), io.StringIO()
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    code = main(
                        ["run", "--run-id", "no-config", "--runs-dir", td, "--quiet",
                         "--variable", "stop.policies=[{type: max_rounds, max_rounds: 1}]",
                         "--variable", "run.seed=11"]
                    )
            finally:
                os.chdir(previous)
            self.assertEqual(code, 0, msg=stdout.getvalue() + stderr.getvalue())
            run_dir = Path(td) / "no-config"
            state = read_json(run_dir / "state.json")
            self.assertEqual(state["round"], 1)
            self.assertEqual(state["status"], "stopped")
            self.assertIn("max_rounds", state["stop_reason"])
            self.assertEqual(read_json(run_dir / "run.json")["seed"], 11)

    def test_spaced_override_syntax(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            config = _write_config(td, "spaced.yaml", "")
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    [
                        "run",
                        "--config",
                        str(config),
                        "--run-id",
                        "spaced",
                        "--runs-dir",
                        td,
                        "--quiet",
                        "stop.policies",
                        "=",
                        "[{type: max_rounds, max_rounds: 1}]",
                        "--variable",
                        "run.seed",
                        "=",
                        "13",
                        "--variable",
                        "trainer.steps= 5",
                    ]
                )
            self.assertEqual(code, 0, msg=stdout.getvalue() + stderr.getvalue())
            run_dir = Path(td) / "spaced"
            state = read_json(run_dir / "state.json")
            self.assertEqual(state["round"], 1)
            self.assertEqual(state["status"], "stopped")
            self.assertEqual(read_json(run_dir / "run.json")["seed"], 13)

    def test_config_and_model_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            config = _write_config(
                td,
                "alias.yaml",
                "stop:\n  policies:\n    - {type: max_rounds, max_rounds: 1}\n",
            )
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    [
                        "run",
                        "config",
                        "=",
                        str(config),
                        "model",
                        "=",
                        "mock://aliased-model",
                        "--run-id",
                        "alias",
                        "--runs-dir",
                        td,
                        "--quiet",
                    ]
                )
            self.assertEqual(code, 0, msg=stdout.getvalue() + stderr.getvalue())
            run_dir = Path(td) / "alias"
            registry = read_json(run_dir / "checkpoints" / "registry.json")
            self.assertEqual(
                registry["checkpoints"]["ckpt_v000"]["model_path"], "mock://aliased-model"
            )

    def test_trainer_passthrough_args(self) -> None:
        from rsi.cli import (
            _apply_trainer_args,
            _expand_shortcuts,
            _normalize_override_argv,
            _split_verl_overrides,
        )
        from rsi.core.config import Config

        self.assertEqual(
            _expand_shortcuts(
                ["train_backend=verl", "infer_backend=vllm", "data.strategy.count=2048"]
            ),
            ["trainer.type=verl", "infer.type=vllm", "data.strategy.count=2048"],
        )
        self.assertEqual(
            _normalize_override_argv(["train_backend", "=", "verl"]),
            ["train_backend=verl"],
        )

        config_overrides, trainer_args = _split_verl_overrides(
            [
                "data.strategy.count=2048",
                "verl.actor_rollout_ref.actor.optim.lr=1e-6",
                "verl.+distillation.enabled=True",
                "+verl.trainer.total_epochs=15",
            ]
        )
        self.assertEqual(config_overrides, ["data.strategy.count=2048"])
        self.assertEqual(
            trainer_args,
            [
                "actor_rollout_ref.actor.optim.lr=1e-6",
                "+distillation.enabled=True",
                "trainer.total_epochs=15",
            ],
        )

        config = Config({"trainer": {"extra_args": ["base=1"]}})
        _apply_trainer_args(config, trainer_args)
        self.assertEqual(
            config.get_list("trainer.extra_args"),
            ["base=1", *trainer_args],
        )

        self.assertEqual(_normalize_override_argv(["+a.b", "=", "1"]), ["+a.b=1"])
        self.assertEqual(
            _normalize_override_argv(["verl.a.b", "=", "1"]), ["verl.a.b=1"]
        )

    def test_module_run_entry_point(self) -> None:
        from rsi.run import run

        with tempfile.TemporaryDirectory() as td:
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = run(
                    [
                        "--config",
                        str(REPO_ROOT / "configs" / "smoke_mock.yaml"),
                        "--run-id",
                        "module-run",
                        "--runs-dir",
                        td,
                        "--dry-run",
                    ]
                )
            self.assertEqual(code, 0, msg=stdout.getvalue() + stderr.getvalue())
            self.assertTrue((Path(td) / "module-run").is_dir())

    def test_demo_loop_reaches_target_and_writes_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            config = _write_config(
                td,
                "short.yaml",
                "run:\n  id: smoke\nstop:\n  policies:\n    - {type: target_score, target: 0.60, min_rounds: 1}\n"
                "    - {type: max_rounds, max_rounds: 3}\n",
            )
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    [
                        "run",
                        "--config",
                        str(config),
                        "--run-id",
                        "smoke",
                        "--runs-dir",
                        td,
                        "--quiet",
                    ]
                )
            self.assertEqual(code, 0, msg=stdout.getvalue() + stderr.getvalue())
            run_dir = Path(td) / "smoke"
            state = read_json(run_dir / "state.json")
            self.assertEqual(state["status"], "stopped")
            self.assertIn("target score", state["stop_reason"])
            self.assertGreaterEqual(state["round"], 2)
            self.assertGreaterEqual(state["best_score"], 0.60)
            self.assertEqual(len(state["history"]), state["round"])

            for index, record in enumerate(state["history"]):
                self.assertEqual(record["round"], index)
                self.assertIn("validation", record)
                if index == 0:
                    self.assertEqual(record["synthesize"]["replayed"], 0)
                else:
                    self.assertGreater(record["synthesize"]["replayed"], 0)
                self.assertIsNotNone(record["validation"]["score"])
                self.assertTrue(record["validation"]["accepted"])
                self.assertTrue(record["stop"]["should_stop"] if index == len(state["history"]) - 1 else True)

            registry = read_json(run_dir / "checkpoints" / "registry.json")
            self.assertEqual(registry["current"], state["best_checkpoint"])
            self.assertEqual(registry["checkpoints"][registry["current"]]["status"], "current")

            first = state["history"][0]
            dataset_dir = Path(first["synthesize"]["dataset_path"])
            self.assertTrue((dataset_dir / "train.jsonl").exists())
            self.assertTrue((dataset_dir / "val.jsonl").exists())
            self.assertTrue((dataset_dir / "reward_spec.json").exists())
            self.assertTrue((dataset_dir / "manifest.json").exists())
            manifest = read_json(dataset_dir / "manifest.json")
            self.assertEqual(manifest["dataset_id"], first["synthesize"]["dataset_id"])
            self.assertGreater(manifest["num_samples"], 0)
            self.assertGreater(len(manifest["stats"]["groups"]), 0)

            events = (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
            event_types = {json.loads(line)["type"] for line in events if line.strip()}
            self.assertIn("run_started", event_types)
            self.assertIn("round_completed", event_types)
            self.assertIn("run_stopped", event_types)
            self.assertTrue((run_dir / "commands.jsonl").exists())

            # Each round trains a candidate and promotes it.
            versions = [
                checkpoint["version"]
                for checkpoint in registry["checkpoints"].values()
                if checkpoint["status"] in {"current", "archived"}
            ]
            self.assertEqual(max(versions), state["round"])


    def test_deploy_stage_serves_the_promoted_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            config = _write_config(
                td,
                "deploy.yaml",
                "stop:\n  policies:\n    - {type: max_rounds, max_rounds: 1}\n"
                "deploy:\n  enabled: true\n",
            )
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    ["run", "--config", str(config), "--run-id", "deploy",
                     "--runs-dir", td, "--quiet"]
                )
            self.assertEqual(code, 0, msg=stdout.getvalue() + stderr.getvalue())
            run_dir = Path(td) / "deploy"
            state = read_json(run_dir / "state.json")
            self.assertEqual(state["best_checkpoint"], "ckpt_v001")
            deploy = read_json(run_dir / "rounds" / "round-0000" / "deploy" / "deploy.json")
            self.assertTrue(deploy["deployed"])
            self.assertTrue(deploy["promoted"])
            self.assertEqual(deploy["checkpoint_id"], "ckpt_v001")
            events = (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
            event_types = {json.loads(line)["type"] for line in events if line.strip()}
            self.assertIn("deploy_completed", event_types)

    def test_fail_case_database_feeds_rollout_collection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prompts = Path(td) / "prompts.jsonl"
            prompts.write_text(
                '{"prompt": "regular prompt", "capability": "math.reasoning"}\n',
                encoding="utf-8",
            )
            fail_cases = Path(td) / "fail_cases.jsonl"
            fail_cases.write_text(
                '{"prompt": "real user failure", "capability": "instruction.following",'
                ' "success": false}\n',
                encoding="utf-8",
            )
            config = _write_config(
                td,
                "fail-cases.yaml",
                "stop:\n  policies:\n    - {type: max_rounds, max_rounds: 1}\n"
                "collect:\n  rollout:\n"
                f"    prompts_path: {prompts.as_posix()}\n"
                "    fail_cases:\n      enabled: true\n"
                f"      path: {fail_cases.as_posix()}\n"
                "      limit: 2\n",
            )
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    ["run", "--config", str(config), "--run-id", "fail-cases",
                     "--runs-dir", td, "--quiet"]
                )
            self.assertEqual(code, 0, msg=stdout.getvalue() + stderr.getvalue())
            rows = [
                json.loads(line)
                for line in (
                    Path(td) / "fail-cases" / "rounds" / "round-0000" / "collect"
                    / "trajectories.jsonl"
                ).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            fail_rows = [row for row in rows if row["metadata"].get("fail_case")]
            self.assertTrue(fail_rows)
            self.assertEqual(fail_rows[0]["metadata"]["source"], "fail_case")
            self.assertEqual(fail_rows[0]["metadata"]["capability"], "instruction.following")

    @unittest.skipUnless(
        importlib.util.find_spec("pyarrow") or importlib.util.find_spec("datasets"),
        "parquet writer is not installed",
    )
    def test_prompt_only_dataset_rows_reach_a_verl_parquet_artifact(self) -> None:
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as td:
            catalog = Path(td) / "catalog.yaml"
            catalog.write_text(
                "datasets:\n  po_math:\n    loader: synthetic\n    license: synthetic\n"
                "    abilities: {math.reasoning: 1.0}\n"
                "    reward: {type: rule, name: numeric, weight: 1.0}\n"
                "    preprocess: []\n"
                "    rows:\n"
                "      - {question: 'What is 6 times 7?', reference: '42'}\n"
                "      - {question: 'What is 8 times 9?', reference: '72'}\n",
                encoding="utf-8",
            )
            config = _write_config(
                td,
                "parquet.yaml",
                "stop:\n  policies:\n    - {type: max_rounds, max_rounds: 1}\n"
                "analyze:\n  methods: []\n"
                "data:\n  strategy:\n    enabled: true\n    count: 2\n"
                f"    catalog: {catalog.as_posix()}\n"
                "    task:\n      id: prompt-only\n"
                "      abilities: {math.reasoning: 1.0}\n"
                "      datasets: [po_math]\n"
                "  build:\n    type: verl_parquet\n    schema: verl_jsonl\n"
                "    format: parquet\n    val_ratio: 0.0\n",
            )
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    ["run", "--config", str(config), "--run-id", "parquet",
                     "--runs-dir", td, "--quiet"]
                )
            self.assertEqual(code, 0, msg=stdout.getvalue() + stderr.getvalue())
            state = read_json(Path(td) / "parquet" / "state.json")
            dataset_dir = Path(state["history"][0]["synthesize"]["dataset_path"])
            train_path = dataset_dir / "train.parquet"
            self.assertTrue(train_path.exists())
            self.assertEqual(read_json(dataset_dir / "manifest.json")["format"], "parquet")
            rows = pq.read_table(train_path).to_pylist()
            self.assertTrue(rows)
            self.assertTrue(all(row["extra_info"]["prompt_only"] for row in rows))
            self.assertIn(rows[0]["reward_model"]["ground_truth"], {"42", "72"})

    def test_judged_defect_pulls_training_rows_from_the_dataset_library(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            config = _write_config(
                td,
                "dataset.yaml",
                "stop:\n  policies:\n    - {type: max_rounds, max_rounds: 1}\n"
                "llm:\n  profiles:\n    judge:\n      fixtures:\n        badcase_analysis:\n"
                "          defects:\n"
                "            - {capability: math.reasoning, severity: 0.55, confidence: 0.8,\n"
                "               description: slips on final arithmetic, evidence: ['scored 0.0-0.25'],\n"
                "               suggested_data: {kind: dataset, seeds: [word problems], target_difficulty: [0.35, 0.8]}}\n",
            )
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    ["run", "--config", str(config), "--run-id", "dataset-demo",
                     "--runs-dir", td, "--quiet"]
                )
            self.assertEqual(code, 0, msg=stdout.getvalue() + stderr.getvalue())
            state = read_json(Path(td) / "dataset-demo" / "state.json")
            self.assertEqual(state["round"], 1)
            first = state["history"][0]
            self.assertTrue(first["validation"]["accepted"])
            manifest = read_json(Path(first["synthesize"]["dataset_path"]) / "manifest.json")
            self.assertGreater(manifest["stats"]["sources"].get("dataset:math_word_problems", 0), 0)

    def test_scope_drops_out_of_scope_defects_before_planning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            config = _write_config(
                td, "scope.yaml",
                "stop:\n  policies:\n    - {type: max_rounds, max_rounds: 1}\n"
                "data:\n  plan:\n    scope: [math.reasoning]\n",
            )
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    ["run", "--config", str(config), "--run-id", "scope-demo",
                     "--runs-dir", td, "--quiet"]
                )
            self.assertEqual(code, 0, msg=stdout.getvalue() + stderr.getvalue())
            run_dir = Path(td) / "scope-demo"
            defects = read_json(run_dir / "rounds" / "round-0000" / "analyze" / "defects.json")
            self.assertEqual(defects["metadata"]["scope"], ["math.reasoning"])
            self.assertEqual({d["capability"] for d in defects["defects"]} - {"math.reasoning"}, set())
            first = read_json(run_dir / "state.json")["history"][0]
            self.assertLessEqual(set(first.get("validation", {}).get("targets", [])), {"math.reasoning"})


    def test_model_task_and_round_flags_drive_the_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            config = _write_config(
                td,
                "flags.yaml",
                "stop:\n  policies:\n    - {type: max_rounds, max_rounds: 9}\n",
            )
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    ["run", "--config", str(config), "--run-id", "flags",
                     "--runs-dir", td, "--model", "mock://flag-model",
                     "--task", "agentic/reasoning", "--round", "2", "--quiet"]
                )
            self.assertEqual(code, 0, msg=stdout.getvalue() + stderr.getvalue())
            run_dir = Path(td) / "flags"
            state = read_json(run_dir / "state.json")
            self.assertEqual(state["round"], 2)
            self.assertIn("max_rounds", state["stop_reason"])
            registry = read_json(run_dir / "checkpoints" / "registry.json")
            self.assertEqual(registry["checkpoints"]["ckpt_v000"]["model_path"], "mock://flag-model")
            plan = read_json(run_dir / "rounds" / "round-0000" / "synthesize" / "plan.json")
            self.assertEqual(plan["metadata"]["dataset_strategy"]["task"], "agentic/reasoning")

    def test_unknown_task_preset_fails_before_running(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            config = _write_config(td, "unknown.yaml", "")
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    ["run", "--config", str(config), "--run-id", "unknown",
                     "--runs-dir", td, "--task", "nope", "--quiet"]
                )
            self.assertEqual(code, 1)
            self.assertIn("Unknown task preset", stderr.getvalue())

    def test_missing_model_path_fails_before_running(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            config = _write_config(td, "missing.yaml", "")
            missing = Path(td) / "no-such-checkpoint"
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    ["run", "--config", str(config), "--run-id", "missing-model",
                     "--runs-dir", td, "--model", str(missing), "--quiet"]
                )
            self.assertEqual(code, 1)
            self.assertIn("Model checkpoint not found", stderr.getvalue())
            self.assertFalse((Path(td) / "missing-model").exists())

    def test_task_preset_warns_when_benchmarks_do_not_measure_its_abilities(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            config = _write_config(td, "cover.yaml", "")
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    ["run", "--config", str(config), "--run-id", "cover",
                     "--runs-dir", td, "--model", "mock://base",
                     "--task", "agentic/reasoning", "--dry-run", "--quiet"]
                )
            self.assertEqual(code, 0, msg=stdout.getvalue() + stderr.getvalue())
            self.assertIn("task abilities are not measured", stderr.getvalue())
            self.assertIn("agentic.single_turn_tool_call", stderr.getvalue())

    def test_task_preset_targets_are_measured_and_promoted(self) -> None:
        abilities = _task_abilities("agentic", "reasoning")
        with tempfile.TemporaryDirectory() as td:
            config = _write_config(td, "task.yaml", _task_config(abilities, gain=0.05))
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    ["run", "--config", str(config), "--run-id", "task-verify",
                     "--runs-dir", td, "--model", "mock://verification",
                     "--task", "agentic/reasoning", "--round", "2", "--quiet"]
                )
            self.assertEqual(code, 0, msg=stdout.getvalue() + stderr.getvalue())
            run_dir = Path(td) / "task-verify"
            state = read_json(run_dir / "state.json")
            self.assertEqual(state["status"], "stopped")
            self.assertEqual(state["round"], 2)
            self.assertEqual(state["best_checkpoint"], "ckpt_v002")
            for record in state["history"]:
                self.assertTrue(record["validation"]["accepted"], record["validation"])
                self.assertEqual(set(record["collect"]["capabilities"]), set(abilities))
                self.assertEqual(set(record["validation"]["targets"]), set(abilities))
                initial = record["synthesize"]["strategy"]["target"]["initial"]
                total = sum(abilities.values())
                self.assertEqual(set(initial), set(abilities))
                for name, weight in abilities.items():
                    self.assertAlmostEqual(initial[name], weight / total)
                self.assertGreater(record["synthesize"]["num_samples"], 0)
                self.assertGreater(record["synthesize"]["synthesis"]["generated"], 0)
                manifest = read_json(
                    Path(record["synthesize"]["dataset_path"]) / "manifest.json"
                )
                self.assertEqual(set(manifest["stats"]["groups"]), set(abilities))
            registry = read_json(run_dir / "checkpoints" / "registry.json")
            self.assertEqual(registry["current"], "ckpt_v002")
            self.assertEqual(registry["checkpoints"]["ckpt_v002"]["status"], "current")

    def test_task_preset_rejects_a_candidate_that_does_not_improve_targets(self) -> None:
        abilities = _task_abilities("reasoning")
        with tempfile.TemporaryDirectory() as td:
            config = _write_config(
                td, "flat.yaml", _task_config(abilities, gain=0.0, min_delta=0.01)
            )
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    ["run", "--config", str(config), "--run-id", "task-reject",
                     "--runs-dir", td, "--model", "mock://verification",
                     "--task", "reasoning", "--round", "1", "--quiet"]
                )
            self.assertEqual(code, 0, msg=stdout.getvalue() + stderr.getvalue())
            run_dir = Path(td) / "task-reject"
            state = read_json(run_dir / "state.json")
            self.assertEqual(state["round"], 1)
            self.assertEqual(state["best_checkpoint"], None)
            record = state["history"][0]
            self.assertFalse(record["validation"]["accepted"])
            self.assertFalse(record["promote"]["promoted"])
            registry = read_json(run_dir / "checkpoints" / "registry.json")
            self.assertEqual(registry["current"], "ckpt_v000")
            self.assertEqual(registry["checkpoints"]["ckpt_v001"]["status"], "rejected")


if __name__ == "__main__":
    unittest.main()
