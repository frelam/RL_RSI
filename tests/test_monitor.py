from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rsi.core.config import Config
from rsi.core.types import TrainingResult
from rsi.adapters.trainer import _read_appended_jsonl
from rsi.modules.monitoring.monitors import MonitorHub, Supervisor
from tests.helpers import REPO_ROOT, FakeRuntime


def cfg(data: dict) -> Config:
    return Config(data, config_dir=REPO_ROOT, repo_root=REPO_ROOT)


class MonitorTests(unittest.TestCase):
    def test_metric_aliases_normalize_backend_fields(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "metrics.jsonl"
            path.write_text(json.dumps({"global_step": 8, "metrics": {"validation/score": 0.6}}) + "\n")
            records, offset = _read_appended_jsonl(path, 0, {"val_score": ["validation/score"]})
            self.assertEqual(records[0]["step"], 8)
            self.assertEqual(records[0]["metrics"]["val_score"], 0.6)
            self.assertEqual(offset, path.stat().st_size)

    def test_response_length_spike_finding(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = MonitorHub(FakeRuntime(td), cfg({"algorithms": [
                {"type": "response_length_spike", "window": 2, "growth": 1.5, "minimum_length": 100}
            ]}))
            for step, length in enumerate([100, 105, 110, 300], start=1):
                hub.observe({"step": step, "metrics": {"response_length": length}})
            self.assertEqual(hub.snapshot()[0]["code"], "response_length_spike")

    def test_training_scale_requires_stable_high_reward(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = MonitorHub(FakeRuntime(td), cfg({"algorithms": [
                {"type": "training_scale", "window": 3, "reward_floor": 0.7,
                 "max_val_delta": 0.01, "log_perplexity_ceiling": 1.0}
            ]}))
            for step in range(3):
                hub.observe({"step": step, "metrics": {
                    "reward": 0.8, "val_score": 0.5, "log_perplexity": 0.2,
                }})
            finding = hub.snapshot()[0]
            self.assertEqual(finding["code"], "training_scale")
            self.assertEqual(finding["suggestion"]["rollout_n_multiplier"], 1.5)
            self.assertAlmostEqual(finding["suggestion"]["learning_rate_multiplier"], 1.5 ** 0.5)

    def test_training_scale_lr_multiplier_supports_linear_scaling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = MonitorHub(FakeRuntime(td), cfg({"algorithms": [
                {"type": "training_scale", "window": 3, "reward_floor": 0.7,
                 "max_val_delta": 0.01, "log_perplexity_ceiling": 1.0,
                 "batch_multiplier": 2.0, "lr_scaling": "linear"}
            ]}))
            for step in range(3):
                hub.observe({"step": step, "metrics": {
                    "reward": 0.8, "val_score": 0.5, "log_perplexity": 0.2,
                }})
            self.assertEqual(hub.snapshot()[0]["suggestion"]["learning_rate_multiplier"], 2.0)

    def test_scaling_law_projects_after_observed_logistic_midpoint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = MonitorHub(FakeRuntime(td), cfg({"algorithms": [
                {"type": "scaling_law", "max_rmse": 0.02}
            ]}))
            scores = [0.21, 0.27, 0.39, 0.55, 0.71, 0.83, 0.88, 0.895]
            for step, score in enumerate(scores):
                hub.observe({"step": step * 10, "metrics": {"val_score": score}})
            finding = next(f for f in hub.snapshot() if f["code"] == "scaling_law_projection")
            self.assertAlmostEqual(finding["suggestion"]["asymptotic_score"], 0.9, delta=0.03)
            levels = finding["suggestion"]["effect_levels"]
            self.assertGreaterEqual(levels["p50"]["remaining_compute"], 0)
            self.assertGreaterEqual(levels["p75"]["equivalent_steps"], 0)
            self.assertIsNone(levels["p100"]["remaining_compute"])
            latest_metrics = hub.history[-1]["metrics"]
            self.assertEqual(latest_metrics["scaling_law/current_compute"], 8.0)
            self.assertEqual(latest_metrics["scaling_law/p50_equivalent_steps"],
                             levels["p50"]["equivalent_steps"])

    def test_scaling_law_recomputes_step_equivalent_after_compute_change(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = MonitorHub(FakeRuntime(td), cfg({"algorithms": [
                {"type": "scaling_law", "max_rmse": 0.02}
            ]}))
            scores = [0.21, 0.27, 0.39, 0.55, 0.71, 0.83, 0.88, 0.895]
            for step, score in enumerate(scores):
                hub.observe({"step": step, "metrics": {
                    "val_score": score, "batch_size": 8 if step < 7 else 16,
                    "mini_batch_size": 4, "rollout_n": 2,
                }})
            suggestion = next(f for f in hub.snapshot() if f["code"] == "scaling_law_projection")["suggestion"]
            self.assertEqual(suggestion["current_step_compute"], 128.0)
            self.assertEqual(suggestion["effect_levels"]["p50"]["equivalent_steps"],
                             (suggestion["effect_levels"]["p50"]["remaining_compute"] + 127) // 128)

    def test_scaling_law_waits_for_midpoint_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = MonitorHub(FakeRuntime(td), cfg({"algorithms": [
                {"type": "scaling_law"}
            ]}))
            for step in range(8):
                hub.observe({"step": step, "metrics": {"val_score": 0.2 + step * 0.02}})
            self.assertEqual(hub.snapshot(), [])

    def test_entropy_collapse_stops_training(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            runtime = FakeRuntime(td)
            hub = MonitorHub(
                runtime,
                cfg(
                    {
                        "stop_on_critical": True,
                        "algorithms": [
                            {
                                "type": "entropy_collapse",
                                "threshold": 0.2,
                                "critical_threshold": 0.05,
                                "patience": 3,
                            }
                        ],
                    }
                ),
            )
            self.assertIsNone(hub.observe({"step": 1, "metrics": {"entropy": 0.04}}))
            self.assertIsNone(hub.observe({"step": 2, "metrics": {"entropy": 0.04}}))
            self.assertEqual(hub.observe({"step": 3, "metrics": {"entropy": 0.04}}), "stop")
            findings = hub.snapshot()
            self.assertEqual(findings[0]["code"], "entropy_collapse")
            self.assertEqual(findings[0]["severity"], "critical")

    def test_nan_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            runtime = FakeRuntime(td)
            hub = MonitorHub(
                runtime,
                cfg({"stop_on_critical": False, "algorithms": [{"type": "nan_guard"}]}),
            )
            hub.observe({"step": 1, "metrics": {"loss": float("nan")}})
            self.assertEqual(hub.snapshot()[0]["code"], "nan_metric")

    def test_supervisor_retries_then_uses_best(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            runtime = FakeRuntime(td)
            supervisor = Supervisor(
                runtime,
                cfg(
                    {
                        "enabled": True,
                        "max_retries": 1,
                        "retrain_on_critical": True,
                        "discard_on_critical": False,
                    }
                ),
            )
            result = TrainingResult(
                job_id="j",
                status="stopped_by_monitor",
                checkpoint_path="/tmp/ckpt",
                metrics=[],
            )
            findings = [
                {
                    "code": "entropy_collapse",
                    "severity": "critical",
                    "suggestion": {"entropy_coeff": 0.002},
                }
            ]
            first = supervisor.verdict(result, findings, attempt=0)
            self.assertTrue(first.retrain)
            self.assertEqual(first.adjustments["entropy_coeff"], 0.002)
            second = supervisor.verdict(result, findings, attempt=1)
            self.assertFalse(second.retrain)
            self.assertTrue(second.use_checkpoint)

    def test_supervisor_rejects_missing_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            runtime = FakeRuntime(td)
            supervisor = Supervisor(runtime, cfg({"max_retries": 0}))
            result = TrainingResult(job_id="j", status="failed", checkpoint_path=None)
            verdict = supervisor.verdict(result, [], attempt=0)
            self.assertFalse(verdict.use_checkpoint)
            self.assertFalse(verdict.retrain)


if __name__ == "__main__":
    unittest.main()
