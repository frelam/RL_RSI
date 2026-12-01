"""Offline checks for the tool_rl bridge pieces RSI relies on.

Run from the repo root:

    PYTHONPATH=src python -m unittest tests.test_tool_rl_bridge -v

The mixture logic is checked against a synthetic pool so it runs anywhere; the
deployment pool is checked too when ``RSI_POOL_DIR`` points at it.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from rsi.core.config import Config, load_config
from rsi.core.registry import get
from rsi.core.types import Defect, DefectReport
from rsi.modules.providers.tool_rl_mixture import ToolRLMixtureProvider

try:  # pyarrow is optional
    import pyarrow as pa
    import pyarrow.parquet as pq

    HAVE_PYARROW = True
except ImportError:  # pragma: no cover - depends on the install
    HAVE_PYARROW = False

#: The deployment pool, only checked when the host exports RSI_POOL_DIR.
DEPLOY_POOL = Path(os.environ["RSI_POOL_DIR"]) if os.environ.get("RSI_POOL_DIR") else None
CONFIG = Path(__file__).resolve().parents[1] / "configs/tool_rl_agentic.yaml"

#: Rows of the tool_rl pool: the row schema *is* the contract.
COLUMNS = ["data_source", "prompt", "tools", "reward_model", "extra_info"]


def _row(source: str, task_type: str, index: int) -> dict:
    return {
        "data_source": source,
        "prompt": [{"role": "user", "content": f"task {index}"}],
        "tools": [{"name": "lookup"}],
        "reward_model": {"style": "rule", "ground_truth": "42"},
        "extra_info": {
            "source": source,
            "task_type": task_type,
            "agentic_task": "mock",
            "task_id": f"{source}-{index}",
            "pass_rate": 0.5,
        },
    }


class _MixtureCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run_dir = self.root / "run"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _runtime(self) -> SimpleNamespace:
        return SimpleNamespace(
            seed=7,
            run_dir=self.run_dir,
            path=lambda value: str(Path(value)),
            logger=SimpleNamespace(warning=lambda *a, **k: None),
        )

    def _defects(self, capability: str, severity: float = 0.6) -> DefectReport:
        defect = Defect(
            id="d1",
            capability=capability,
            description="test",
            severity=severity,
            confidence=0.8,
            source="rule",
            round=0,
        )
        return DefectReport(round=0, checkpoint_id="ckpt_v000", defects=[defect])

    def _data_cfg(self, pool_dir: Path, total_rows: int, min_rows: int = 4) -> Config:
        return Config(
            {
                "data": {
                    "provider": "tool_rl_mixture",
                    "tool_rl_mixture": {
                        "pool_dir": str(pool_dir),
                        "total_rows": total_rows,
                        "boost": 0.8,
                        "max_boost": 2.0,
                        "min_rows": min_rows,
                        "seed": 11,
                    },
                }
            }
        ).section("data")


class ProviderRegistryTest(unittest.TestCase):
    def test_provider_is_registered_as_a_data_provider(self) -> None:
        self.assertIs(get("data_provider", "tool_rl_mixture"), ToolRLMixtureProvider)
        self.assertIs(get("data_provider", "mixture"), ToolRLMixtureProvider)


@unittest.skipUnless(HAVE_PYARROW, "pyarrow is optional")
class MixtureProviderTest(_MixtureCase):
    def _pool(self) -> Path:
        """35 single-turn, 20 stateful and 10 parallel rows."""
        pool = self.root / "pool"
        pool.mkdir(parents=True, exist_ok=True)
        rows = (
            [_row("procedural_st", "st_fc", i) for i in range(35)]
            + [_row("procedural_mt", "mt_fc", i) for i in range(20)]
            + [_row("parallel_mt", "mt_fc", i) for i in range(10)]
        )
        table = pa.table({name: [row[name] for row in rows] for name in COLUMNS})
        pq.write_table(table, pool / "train.parquet")
        pq.write_table(table.slice(0, 5), pool / "heldout.parquet")
        return pool

    def test_boost_changes_the_mixture_and_keeps_the_schema(self) -> None:
        pool = self._pool()
        provider = ToolRLMixtureProvider(
            self._runtime(), self._data_cfg(pool, total_rows=65)
        )
        provider.validate()
        baseline = provider.run(0, DefectReport(round=0, checkpoint_id="c"), None, None)
        boosted = provider.run(1, self._defects("agentic.multi_turn_stateful_tool_use"), None, None)
        self.assertEqual(baseline.dataset.num_train, 65)  # type: ignore[union-attr]
        self.assertEqual(boosted.dataset.num_train, 65)  # type: ignore[union-attr]
        base_mix = baseline.dataset.mixing  # type: ignore[union-attr]
        new_mix = boosted.dataset.mixing  # type: ignore[union-attr]
        self.assertGreater(
            new_mix["agentic.multi_turn_stateful_tool_use"],
            base_mix["agentic.multi_turn_stateful_tool_use"],
        )
        table = pq.read_table(boosted.dataset.train_path)  # type: ignore[union-attr]
        self.assertEqual(table.column_names, COLUMNS)
        rows = table.to_pylist()
        self.assertTrue(all(row["extra_info"].get("agentic_task") for row in rows))
        manifest = json.loads(Path(boosted.dataset.manifest_path).read_text())  # type: ignore[union-attr]
        self.assertEqual(manifest["selected_rows"], 65)
        self.assertEqual(manifest["defects"][0]["capability"], "agentic.multi_turn_stateful_tool_use")
        self.assertEqual(boosted.dataset.num_val, 5)  # type: ignore[union-attr]

    def test_no_defects_keeps_the_pool_distribution(self) -> None:
        pool = self._pool()
        provider = ToolRLMixtureProvider(
            self._runtime(), self._data_cfg(pool, total_rows=65)
        )
        result = provider.run(0, DefectReport(round=0, checkpoint_id="c"), None, None)
        counts = result.stats["manifest"]["selected_counts"]
        base = result.stats["manifest"]["base_counts"]
        self.assertEqual(counts, base)

    def test_missing_pool_is_a_config_error(self) -> None:
        pool = self.root / "absent"
        provider = ToolRLMixtureProvider(
            self._runtime(), self._data_cfg(pool, total_rows=10)
        )
        with self.assertRaises(Exception):
            provider.validate()


@unittest.skipUnless(
    DEPLOY_POOL is not None and DEPLOY_POOL.is_dir(),
    "set RSI_POOL_DIR to the deployment pool to run this check",
)
class DeploymentPoolTest(_MixtureCase):
    """Checks the real gated pool the run config points at."""

    def test_boost_changes_the_mixture(self) -> None:
        config = load_config(CONFIG)
        provider = ToolRLMixtureProvider(self._runtime(), config.section("data"))
        provider.validate()
        baseline = provider.run(0, DefectReport(round=0, checkpoint_id="c"), None, None)
        boosted = provider.run(1, self._defects("agentic.multi_turn_stateful_tool_use"), None, None)
        base_mix = baseline.dataset.mixing  # type: ignore[union-attr]
        new_mix = boosted.dataset.mixing  # type: ignore[union-attr]
        self.assertGreater(
            new_mix["agentic.multi_turn_stateful_tool_use"],
            base_mix["agentic.multi_turn_stateful_tool_use"],
        )


if __name__ == "__main__":
    unittest.main()
