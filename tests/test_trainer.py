from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from rsi.adapters.trainer import CommandTrainer
from rsi.core.config import Config
from rsi.core.errors import AdapterError
from rsi.core.types import Checkpoint, DatasetArtifact, TrainingSpec
from tests.helpers import REPO_ROOT, FakeRuntime


def _trainer(runtime: FakeRuntime, **overrides) -> CommandTrainer:
    data = {"command": ["train"], **overrides}
    return CommandTrainer(
        runtime, Config(data, config_dir=REPO_ROOT, repo_root=REPO_ROOT)
    )


def _spec(td: str, metrics: dict | None = None) -> TrainingSpec:
    root = Path(td)
    dataset = DatasetArtifact(
        dataset_id="d0",
        path=str(root / "data"),
        train_path=str(root / "data/train.parquet"),
        val_path=str(root / "data/val.parquet"),
        reward_spec_path=str(root / "data/reward.json"),
        manifest_path=str(root / "data/manifest.json"),
        num_samples=8,
        num_train=6,
        num_val=2,
        round=0,
    )
    checkpoint = Checkpoint(
        id="ckpt_v000", version=0, model_path=str(root / "model"), metrics=metrics or {}
    )
    return TrainingSpec(
        round=0, dataset=dataset, checkpoint=checkpoint, work_dir=root / "work", seed=7
    )


class CommandTrainerCheckpointTests(unittest.TestCase):
    def test_extra_args_are_appended_and_templated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            trainer = _trainer(
                FakeRuntime(td),
                command=["train"],
                extra_args=["actor.lr=1e-6", "model={model_path}"],
            )
            variables = trainer._variables(_spec(td))
            command = trainer._with_extra_args(["train"], variables)
        self.assertEqual(
            command,
            ["train", "actor.lr=1e-6", f"model={Path(td) / 'model'}"],
        )

    def test_glob_picks_the_highest_step_directory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            trainer = _trainer(FakeRuntime(td), checkpoint_glob="global_step_*")
            output = Path(td) / "checkpoints"
            for step in (5, 100, 20):
                (output / f"global_step_{step}").mkdir(parents=True)

            resolved = trainer._resolve_checkpoint(output, {"round": 1}, None)

        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.name, "global_step_100")

    def test_subdir_and_best_step_template(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            runtime = FakeRuntime(td)
            output = Path(td) / "checkpoints"
            (output / "hf").mkdir(parents=True)
            (output / "global_step_30").mkdir(parents=True)

            subdir = _trainer(runtime, checkpoint_subdir="hf")
            template = _trainer(runtime, checkpoint_path="global_step_{best_step}")

            self.assertEqual(subdir._resolve_checkpoint(output, {}, None), output / "hf")
            self.assertEqual(
                template._resolve_checkpoint(output, {}, {"step": 30}),
                output / "global_step_30",
            )

    def test_export_requires_a_checkpoint_locator(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(AdapterError):
                _trainer(FakeRuntime(td), export={"command": ["merge"]})


class CommandTrainerLifecycleTests(unittest.TestCase):
    """Detach, completion, log metrics, sidecar and release probe."""

    def test_detached_launcher_finishes_when_the_artifact_appears(self) -> None:
        script = (
            "import pathlib, sys\n"
            "out = pathlib.Path(sys.argv[1])\n"
            "(out / 'global_step_2').mkdir(parents=True, exist_ok=True)\n"
            "(out / 'latest_checkpointed_iteration.txt').write_text('2')\n"
        )
        with tempfile.TemporaryDirectory() as td:
            runtime = FakeRuntime(td)
            trainer = _trainer(
                runtime,
                command=[sys.executable, "-c", script, "{output_dir}"],
                output_dir="{work_dir}/ckpt",
                checkpoint_glob="global_step_*",
                detach=True,
                completion={
                    "glob": "global_step_*",
                    "marker": "{output_dir}/latest_checkpointed_iteration.txt",
                    "poll_s": 0.05,
                    "timeout_s": 10,
                },
                poll_interval_s=0.05,
            )
            result = trainer.train(_spec(td))
        self.assertEqual(result.status, "completed")
        self.assertIsNotNone(result.checkpoint_path)
        self.assertTrue(result.checkpoint_path.endswith("global_step_2"))

    def test_detached_launcher_without_completion_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            runtime = FakeRuntime(td)
            trainer = _trainer(
                runtime,
                command=[sys.executable, "-c", "pass"],
                detach=True,
                completion={"glob": "global_step_*", "poll_s": 0.05, "timeout_s": 0.5},
                lifecycle={"max_attempts": 1, "startup_grace_s": 0.1},
                poll_interval_s=0.05,
            )
            result = trainer.train(_spec(td))
        self.assertEqual(result.status, "failed")

    def test_detach_without_a_resume_step_fails_fast(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            trainer = _trainer(
                FakeRuntime(td),
                command=[sys.executable, "-c", "pass"],
                detach=True,
                completion={"glob": "global_step_{target_step}"},
            )
            with self.assertRaises(AdapterError):
                trainer.train(_spec(td))

    def test_strict_mode_rejects_unknown_trainer_keys(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            runtime = FakeRuntime(td)
            runtime.strict = True  # type: ignore[attr-defined]
            with self.assertRaises(Exception):
                _trainer(runtime, detatch=True)

    def test_log_metrics_are_parsed_once_per_step_and_keep_the_half_line(self) -> None:
        script = (
            "import pathlib, sys\n"
            "path = pathlib.Path(sys.argv[1]) / 'train.log'\n"
            "path.parent.mkdir(parents=True, exist_ok=True)\n"
            "path.write_text('step:1 loss:0.5 entropy:1.2\\n"
            "step:1 loss:0.4\\nstep:2 loss:0.3 grad_norm:9\\nstep:3 lo')\n"
        )
        with tempfile.TemporaryDirectory() as td:
            runtime = FakeRuntime(td)
            trainer = _trainer(
                runtime,
                command=[sys.executable, "-c", script, "{work_dir}"],
                metrics={"source": "log", "log_path": "{work_dir}/train.log"},
                poll_interval_s=0.05,
            )
            result = trainer.train(_spec(td))
        self.assertEqual([record["step"] for record in result.metrics], [1, 2])
        self.assertAlmostEqual(result.metrics[0]["metrics"]["loss"], 0.5)
        self.assertAlmostEqual(result.metrics[0]["metrics"]["entropy"], 1.2)
        self.assertAlmostEqual(result.metrics[1]["metrics"]["grad_norm"], 9.0)

    def test_export_writes_the_sidecar_and_returns_the_resume_path(self) -> None:
        train_script = (
            "import pathlib, sys\n"
            "out = pathlib.Path(sys.argv[1])\n"
            "(out / 'global_step_10' / 'actor').mkdir(parents=True, exist_ok=True)\n"
        )
        export_script = (
            "import pathlib, sys\n"
            "out = pathlib.Path(sys.argv[2])\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "(out / 'config.json').write_text('{}')\n"
        )
        with tempfile.TemporaryDirectory() as td:
            runtime = FakeRuntime(td)
            trainer = _trainer(
                runtime,
                command=[sys.executable, "-c", train_script, "{output_dir}"],
                output_dir="{work_dir}/ckpt",
                checkpoint_glob="global_step_*",
                export={
                    "command": [
                        sys.executable,
                        "-c",
                        export_script,
                        "{checkpoint_path}",
                        "{export_dir}",
                    ],
                    "output_dir": "{work_dir}/hf",
                    "sidecar": True,
                },
                resume_step_regex=r"global_step_(\d+)",
                advance_steps=16,
                poll_interval_s=0.05,
            )
            spec = _spec(td)
            result = trainer.train(spec)
            resume_target = Path(td) / "work/ckpt/global_step_10"
            variables = trainer._variables(
                _spec(td, metrics={"resume_path": str(resume_target)})
            )

            self.assertEqual(result.status, "completed")
            self.assertEqual(result.metadata["resume_path"], str(resume_target))
            sidecar = json.loads(
                (Path(result.checkpoint_path) / "rsi_source.json").read_text()
            )
            self.assertEqual(sidecar["raw_checkpoint"], str(resume_target))
            self.assertEqual(variables["resume_step"], 10)
            self.assertEqual(variables["target_step"], 26)

    def test_release_probe_runs_after_training(self) -> None:
        marker = Path(tempfile.gettempdir()) / "rsi_release_probe_marker"
        if marker.exists():
            marker.unlink()
        probe = (
            "import pathlib, sys\n"
            f"pathlib.Path({str(marker)!r}).write_text('ok')\n"
        )
        with tempfile.TemporaryDirectory() as td:
            runtime = FakeRuntime(td)
            trainer = _trainer(
                runtime,
                command=[sys.executable, "-c", "pass"],
                lifecycle={
                    "release_probe": {
                        "command": [sys.executable, "-c", probe],
                        "interval_s": 0.05,
                        "timeout_s": 2,
                    }
                },
                poll_interval_s=0.05,
            )
            trainer.train(_spec(td))
        self.assertTrue(marker.is_file())
        marker.unlink()

    def test_alive_probe_attaches_instead_of_relaunching(self) -> None:
        marker = Path(tempfile.gettempdir()) / "rsi_second_launch_marker"
        if marker.exists():
            marker.unlink()
        launch = (
            "import pathlib, sys\n"
            f"pathlib.Path({str(marker)!r}).write_text('launched')\n"
        )
        with tempfile.TemporaryDirectory() as td:
            runtime = FakeRuntime(td)
            trainer = _trainer(
                runtime,
                command=[sys.executable, "-c", launch],
                detach=True,
                completion={"glob": "global_step_*", "poll_s": 0.05, "timeout_s": 0.4},
                lifecycle={
                    "alive_command": [sys.executable, "-c", "pass"],
                    "max_attempts": 1,
                    "startup_grace_s": 0.1,
                },
                poll_interval_s=0.05,
            )
            result = trainer.train(_spec(td))
        self.assertEqual(result.status, "timeout")
        self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
