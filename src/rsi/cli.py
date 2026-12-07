from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import yaml

from rsi import __version__
from rsi.bootstrap import bootstrap
from rsi.core.analysis import (
    compare_score_files,
    compare_score_rows,
    find_scores,
    load_score_rows,
    read_registry,
    record_scores,
    round_table,
)
from rsi.core.config import Config, dump_config, load_config
from rsi.core.errors import ConfigError, RsiError
from rsi.core.jsonio import read_json, read_jsonl, stable_hash
from rsi.core.registry import list_plugins
from rsi.core.runtime import Runtime
from rsi.core.types import Checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rsi",
        description="Code-driven recursive self-improvement loop for RL post-training.",
    )
    parser.add_argument("--version", action="version", version=f"rsi {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser(
        "run",
        help="run a loop",
        description=(
            "Run a loop. Trailing key.path=value tokens override config; "
            "train_backend/infer_backend select trainer.type/infer.type; "
            "verl.<key>=<value> tokens are appended to trainer.command."
        ),
    )
    run.add_argument(
        "--config",
        default=None,
        help="config file; defaults to ./configs/default.yaml or the built-in defaults",
    )
    run.add_argument("--model", default=None, help="initial checkpoint path")
    run.add_argument(
        "--task",
        default=None,
        help="task preset(s) from tasks.yaml, e.g. agentic/reasoning",
    )
    run.add_argument("--round", dest="rounds", type=int, default=None, help="maximum loop rounds")
    run.add_argument("--run-id", default=None)
    run.add_argument("--runs-dir", default=None)
    run.add_argument("--seed", type=int, default=None)
    run.add_argument("--resume", action="store_true", help="continue an existing run")
    run.add_argument("--dry-run", action="store_true", help="validate the full component tree only")
    run.add_argument(
        "--env-file",
        default=None,
        help="KEY=VALUE file loaded before config resolution (for ${ENV:...})",
    )
    run.add_argument(
        "--detach",
        action="store_true",
        help="start the run in a detached session and return (POSIX only)",
    )
    run.add_argument("--quiet", action="store_true")
    run.add_argument("--debug", action="store_true")
    run.add_argument(
        "--variable",
        dest="variables",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "override a config value, repeatable; KEY=VALUE, spaces around '=' are accepted; "
            "e.g. --variable trainer.steps=200"
        ),
    )
    run.add_argument(
        "overrides",
        nargs="*",
        metavar="KEY=VALUE",
        help=(
            "dotted config overrides, e.g. stop.combine=all "
            "analyze.merge.min_confidence=0.3; spaces around '=' are accepted; "
            "config=... and model=... are --config/--model aliases; "
            "verl.<key>=<value> is appended to trainer.command"
        ),
    )

    validate = sub.add_parser("validate", help="construct every configured plugin without running")
    validate.add_argument(
        "--config",
        default=None,
        help="config file; defaults to ./configs/default.yaml or the built-in defaults",
    )
    validate.add_argument("--dump-config", action="store_true")
    validate.add_argument("--offline", action="store_true", help="skip deployment artifact checks")
    validate.add_argument("--strict", action="store_true", help="fail on unknown component config keys")
    validate.add_argument("--quiet", action="store_true")
    validate.add_argument(
        "--variable",
        dest="variables",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "override a config value, repeatable; KEY=VALUE, spaces around '=' are accepted; "
            "e.g. --variable trainer.steps=200"
        ),
    )
    validate.add_argument("overrides", nargs="*", metavar="KEY=VALUE")

    plugins = sub.add_parser("plugins", help="list registered plugins")
    plugins.add_argument("--category", default=None)

    inspect = sub.add_parser("inspect", help="print the state of a run directory")
    inspect.add_argument("run_dir")
    inspect.add_argument("--history", action="store_true", help="include round history")

    report = sub.add_parser("report", help="print the per-round table of a run")
    report.add_argument("run_dir")
    report.add_argument("--json", action="store_true")

    compare = sub.add_parser("compare", help="paired comparison of two per-item score files")
    compare.add_argument("base")
    compare.add_argument("candidate")
    compare.add_argument("--boot", type=int, default=4000)
    compare.add_argument("--seed", type=int, default=0)
    compare.add_argument("--json", action="store_true")

    final = sub.add_parser("final-check", help="cumulative verdict of a run against its base")
    final.add_argument("run_dir")
    final.add_argument("--base-scores", default=None, help="override the base scores.jsonl")
    final.add_argument("--boot", type=int, default=4000)
    final.add_argument("--seed", type=int, default=0)
    final.add_argument("--json", action="store_true")

    score = sub.add_parser(
        "score",
        help="score one checkpoint with the configured benchmark",
        description="Score a run checkpoint, or a model path with --config/--model.",
    )
    score.add_argument("run_dir", nargs="?")
    score.add_argument("--checkpoint", default=None, help="checkpoint id in the run or an HF path")
    score.add_argument("--model", default=None, help="HF checkpoint path (ad-hoc or run override)")
    score.add_argument("--out", default=None, help="ad-hoc output root (default: ./rsi_scores)")
    score.add_argument("--config", default=None, help="config file; defaults to the run's recorded config")
    score.add_argument("--benchmark", default=None)
    score.add_argument("--round", dest="round_no", type=int, default=None)
    score.add_argument("--refresh", action="store_true", help="bypass the benchmark cache")
    score.add_argument("--quiet", action="store_true")

    return parser


_OVERRIDE_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.\-]*$")
_STARTUP_ALIASES = {"config": "--config", "model": "--model"}
_STARTUP_SHORTCUTS = {
    "train_backend": "trainer.type",
    "infer_backend": "infer.type",
}
_VALUE_OPTIONS = {
    "--config",
    "--model",
    "--task",
    "--round",
    "--run-id",
    "--runs-dir",
    "--seed",
    "--env-file",
    "--variable",
    "--checkpoint",
    "--out",
    "--benchmark",
    "--base-scores",
    "--boot",
    "--category",
}


def _is_override_key(token: str) -> bool:
    candidate = token[2:] if token.startswith("++") else token[1:] if token.startswith("+") else token
    known = candidate in _STARTUP_ALIASES or candidate in _STARTUP_SHORTCUTS
    return (known or "." in candidate) and bool(_OVERRIDE_KEY_RE.match(candidate))


def _is_override_value(token: str) -> bool:
    if not token or token == "=" or token.startswith(("=", "--")):
        return False
    # A negative number is a value, a bare dash-prefixed word is an option.
    return not token.startswith("-") or token[1:2].isdigit() or token[1:2] == "."


def _normalize_override_argv(argv: list[str]) -> list[str]:
    """Join spaced Hydra-style overrides before argparse sees them.

    ``key.path = value`` reaches the process as three argv tokens; argparse
    cannot tell them apart from extra positionals. The attached forms
    ``key.path=value``, ``key.path =value`` and ``key.path= value`` are accepted
    too; Hydra's ``+key`` / ``++key`` prefixes are preserved. Only dotted keys
    and the ``config`` / ``model`` aliases are joined, so ordinary options and
    paths stay intact.
    """
    out: list[str] = []
    index = 0
    while index < len(argv):
        token = argv[index]
        if (
            token == "="
            and out
            and _is_override_key(out[-1])
            and index + 1 < len(argv)
            and _is_override_value(argv[index + 1])
        ):
            out[-1] = f"{out[-1]}={argv[index + 1]}"
            index += 2
            continue
        if (
            token.startswith("=")
            and token != "="
            and out
            and _is_override_key(out[-1])
            and _is_override_value(token[1:])
        ):
            out[-1] = f"{out[-1]}={token[1:]}"
            index += 1
            continue
        if (
            token.endswith("=")
            and len(token) > 1
            and _is_override_key(token[:-1])
            and index + 1 < len(argv)
            and _is_override_value(argv[index + 1])
        ):
            out.append(f"{token}{argv[index + 1]}")
            index += 2
            continue
        out.append(token)
        index += 1
    return out


def _expand_startup_aliases(argv: list[str]) -> list[str]:
    """Turn ``config=...`` / ``model=...`` into their ``--flag value`` forms.

    ``config`` works for ``run`` and ``validate``; ``model`` is a ``run``
    shorthand for ``--model``. Values of options that take an argument are
    copied untouched, so a ``--variable`` value stays a normal config override.
    """
    command = argv[0] if argv else ""
    out: list[str] = []
    after_option_value = False
    for token in argv:
        if after_option_value:
            out.append(token)
            after_option_value = False
            continue
        if token in _VALUE_OPTIONS:
            out.append(token)
            after_option_value = True
            continue
        if "=" in token:
            key, value = token.split("=", 1)
            if value and (
                (key == "config" and command in {"run", "validate"})
                or (key == "model" and command == "run")
            ):
                out.extend([_STARTUP_ALIASES[key], value])
                continue
        out.append(token)
    return out


def _expand_shortcuts(expressions: list[str]) -> list[str]:
    """Rewrite backend selectors such as ``train_backend=verl``."""
    expanded: list[str] = []
    for expression in expressions:
        if "=" not in expression:
            expanded.append(expression)
            continue
        key, raw = expression.split("=", 1)
        key = key.strip()
        if key.startswith("++"):
            key = key[2:]
        elif key.startswith("+"):
            key = key[1:]
        key = key.strip()
        target = _STARTUP_SHORTCUTS.get(key)
        expanded.append(f"{target}={raw.strip()}" if target else expression)
    return expanded


def _split_verl_overrides(
    expressions: list[str],
) -> tuple[list[str], list[str]]:
    """Split ``verl.<key>=<value>`` overrides from the RSI config overrides."""
    config_overrides: list[str] = []
    trainer_args: list[str] = []
    for expression in expressions:
        if "=" not in expression:
            config_overrides.append(expression)
            continue
        key, raw = expression.split("=", 1)
        key = key.strip()
        if key.startswith("++"):
            key = key[2:]
        elif key.startswith("+"):
            key = key[1:]
        key = key.strip()
        if not key.startswith("verl."):
            config_overrides.append(expression)
            continue
        trainer_key = key[len("verl.") :].strip()
        if not trainer_key:
            raise ConfigError(f"Override {expression!r} has no key after 'verl.'")
        trainer_args.append(f"{trainer_key}={raw.strip()}")
    return config_overrides, trainer_args


def _apply_trainer_args(config: Config, values: list[str]) -> None:
    """Append ``verl.*`` values to ``trainer.extra_args``."""
    if not values:
        return
    existing = [str(value) for value in config.get_list("trainer.extra_args", [])]
    config.set("trainer.extra_args", [*existing, *values])


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    normalized = _normalize_override_argv(raw_argv)
    args = build_parser().parse_args(_expand_startup_aliases(normalized))
    try:
        bootstrap()
        if args.command == "plugins":
            return _plugins(args.category)
        if args.command == "inspect":
            return _inspect(args.run_dir, args.history)
        if args.command == "run":
            return _run(args)
        if args.command == "validate":
            return _validate(args)
        if args.command == "report":
            return _report(args)
        if args.command == "compare":
            return _compare(args)
        if args.command == "final-check":
            return _final_check(args)
        if args.command == "score":
            return _score(args)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        if getattr(args, "debug", False):
            traceback.print_exc()
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1
    return 1


def _run(args: argparse.Namespace) -> int:
    if getattr(args, "env_file", None):
        _load_env_file(args.env_file)
    if args.detach:
        return _detach(args)
    overrides, trainer_args = _split_verl_overrides(_expand_shortcuts(_overrides(args)))
    config = load_config(args.config, overrides)
    _apply_trainer_args(config, trainer_args)
    if args.model:
        _check_model_path(args.model)
        config.set("checkpoint.initial.model_path", args.model)
    if args.task:
        abilities = _apply_task_preset(config, args.task)
        _warn_unmeasured_abilities(config, abilities)
    if args.rounds is not None:
        _set_max_rounds(config, args.rounds)
    if not args.quiet:
        print(f"config: {config.source}")
    run_id = args.run_id or str(config.get("run.id", "")) or time.strftime("run-%Y%m%d-%H%M%S")
    runtime = Runtime(
        config,
        run_id=run_id,
        runs_dir=args.runs_dir,
        seed=args.seed,
        quiet=args.quiet,
        dry_run=args.dry_run,
    )
    try:
        loop = runtime.build(
            "loop",
            config.plugin("loop", "classic"),
            config.section("loop", required=False),
        )
        if args.dry_run:
            loop.validate()
            stages = [stage.name for stage in getattr(loop, "stages", [])]
            print(f"dry-run OK: loop={getattr(loop, 'name', '?')} run_dir={runtime.run_dir}")
            print(f"stages: {' -> '.join(stages)}")
            return 0
        result = loop.run(resume=args.resume)
        print(f"run {result.status}: {result.stop_reason}")
        print(f"rounds: {result.rounds}")
        print(
            f"best checkpoint: {result.best_checkpoint or '<none>'}"
            f" (score {result.best_score:.4f})"
        )
        print(f"artifacts: {result.run_dir}")
        return 0 if result.status == "stopped" else 1
    finally:
        runtime.close()


def _detach(args: argparse.Namespace) -> int:
    """Start the same ``run`` command in a new session and return at once."""
    if os.name != "posix":
        raise ConfigError("--detach requires a POSIX host (setsid); drop it on Windows")
    overrides, _ = _split_verl_overrides(_expand_shortcuts(_overrides(args)))
    config = load_config(args.config, overrides)
    run_id = args.run_id or str(config.get("run.id", "")) or time.strftime("run-%Y%m%d-%H%M%S")
    runs_base = Path(args.runs_dir) if args.runs_dir else Path(
        config.get("paths.runs_dir", "runs")
    )
    if not runs_base.is_absolute():
        runs_base = config.repo_root / runs_base
    log_path = runs_base / "logs" / f"{run_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    command = [sys.executable, "-m", "rsi", "run"]
    for flag, value in (
        ("--config", args.config),
        ("--model", args.model),
        ("--task", args.task),
        ("--run-id", args.run_id),
        ("--runs-dir", args.runs_dir),
        ("--env-file", args.env_file),
    ):
        if value:
            command.extend([flag, str(value)])
    if args.rounds is not None:
        command.extend(["--round", str(args.rounds)])
    if args.seed is not None:
        command.extend(["--seed", str(args.seed)])
    if args.resume:
        command.append("--resume")
    if args.quiet:
        command.append("--quiet")
    if args.debug:
        command.append("--debug")
    command.extend(args.overrides)
    command.extend(args.variables)

    with log_path.open("a", encoding="utf-8") as handle:
        proc = subprocess.Popen(
            command,
            cwd=str(Path.cwd()),
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=os.environ.copy(),
        )
    print(f"started {run_id} pid {proc.pid} log={log_path}")
    return 0


def _overrides(args: argparse.Namespace) -> list[str]:
    """Positional KEY=VALUE overrides plus repeatable --variable KEY=VALUE."""
    return [*args.overrides, *getattr(args, "variables", [])]


def _check_model_path(value: str) -> None:
    """Fail early on a local checkpoint path that does not exist.

    URI-style values (``mock://``, ``hf://``) and bare hub ids are passed
    through; only paths the call site clearly treats as local are checked.
    """
    if "://" in value:
        return
    path = Path(value).expanduser()
    if (path.is_absolute() or value.startswith((".", "~"))) and not path.exists():
        raise ConfigError(
            f"Model checkpoint not found: {path}. Pass an existing local path, "
            "a hub id such as Qwen/Qwen3-8B, or a URI such as mock://base-model."
        )


def _apply_task_preset(config: Config, spec: str) -> dict[str, float]:
    """Merge the named presets into the chapter-2 data strategy task."""
    names = [name.strip() for name in re.split(r"[/,]", spec) if name.strip()]
    if not names:
        raise ConfigError("--task must name at least one preset")
    path = config.config_dir / "tasks.yaml"
    if not path.exists():
        path = config.repo_root / "configs" / "tasks.yaml"
    if not path.exists():
        raise ConfigError(f"Task preset file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    presets = raw.get("tasks") or {}
    abilities: dict[str, float] = {}
    datasets: list[str] = []
    descriptions: list[str] = []
    notes: list[str] = []
    levels: set[str] = set()
    curriculum: list[dict[str, Any]] = []
    for name in names:
        preset = presets.get(name)
        if not isinstance(preset, dict):
            available = ", ".join(sorted(presets)) or "none"
            raise ConfigError(f"Unknown task preset {name!r}; available: {available}")
        for ability, weight in (preset.get("abilities") or {}).items():
            key = str(ability)
            value = float(weight)
            abilities[key] = max(abilities[key], value) if key in abilities else value
        for dataset in preset.get("datasets") or []:
            if str(dataset) not in datasets:
                datasets.append(str(dataset))
        if preset.get("description"):
            descriptions.append(str(preset["description"]))
        if preset.get("notes"):
            notes.append(str(preset["notes"]))
        if preset.get("level"):
            levels.add(str(preset["level"]))
        stages = preset.get("curriculum") or []
        if isinstance(stages, list):
            curriculum.extend(
                {**stage, "id": f"{name}/{stage.get('id', index)}", "task": name}
                for index, stage in enumerate(stages)
                if isinstance(stage, dict)
            )
    config.set("data.strategy.enabled", True)
    config.set(
        "data.strategy.task",
        {
            "id": spec,
            "abilities": abilities,
            "datasets": datasets,
            "description": " / ".join(descriptions),
            "notes": " / ".join(notes),
            "level": next(iter(sorted(levels))) if len(levels) == 1 else "",
            "curriculum": curriculum,
        },
    )
    return abilities


def _benchmark_capabilities(config: Config, name: str) -> set[str]:
    """Capabilities a configured benchmark can measure, best effort."""
    section = config.section(f"benchmark.benchmarks.{name}", required=False)
    kind = str(section.get("type", ""))
    if kind == "mock":
        return set(section.get_dict("capabilities", {}))
    if kind in {"evalscope", "eval_scope"}:
        return {str(value) for value in section.get_dict("capability_map", {}).values()}
    if kind == "jsonl":
        raw = str(section.get("path", "") or "")
        if not raw:
            return set()
        path = Path(raw)
        if not path.is_absolute():
            path = config.repo_root / path
        if not path.is_file():
            return set()
        try:
            rows = read_jsonl(path)
        except (OSError, ValueError):
            return set()
        return {
            str(row["capability"])
            for row in rows
            if isinstance(row, dict) and row.get("capability")
        }
    return set()


def _warn_unmeasured_abilities(config: Config, abilities: dict[str, float]) -> None:
    """Tell the user when the configured benchmarks cannot check the task targets."""
    names: list[str] = []
    for path in ("collect.benchmark.names", "validate.benchmark.names"):
        for value in config.get_list(path, []):
            if str(value) not in names:
                names.append(str(value))
    target_abilities = {name for name, value in abilities.items() if float(value) > 0}
    if not names or not target_abilities:
        return
    covered: set[str] = set()
    unresolved: list[str] = []
    for name in names:
        found = _benchmark_capabilities(config, name)
        if found:
            covered |= found
        else:
            unresolved.append(name)
    missing = sorted(target_abilities - covered)
    if not missing:
        return
    detail = f"; coverage unknown for {', '.join(unresolved)}" if unresolved else ""
    print(
        f"warning: {len(missing)}/{len(target_abilities)} task abilities are not measured by "
        f"benchmarks {names}{detail}: {', '.join(missing)}",
        file=sys.stderr,
    )


def _set_max_rounds(config: Config, rounds: int) -> None:
    if rounds <= 0:
        raise ConfigError("--round must be positive")
    policies = [dict(policy) for policy in config.get_list("stop.policies", [])]
    for policy in policies:
        if str(policy.get("type")) == "max_rounds":
            policy["max_rounds"] = rounds
            break
    else:
        policies.append({"type": "max_rounds", "max_rounds": rounds})
    config.set("stop.policies", policies)


def _validate(args: argparse.Namespace) -> int:
    overrides, trainer_args = _split_verl_overrides(_expand_shortcuts(_overrides(args)))
    config = load_config(args.config, overrides)
    _apply_trainer_args(config, trainer_args)
    runtime = Runtime(
        config,
        run_id="validate",
        runs_dir=Path(config.get("paths.runs_dir", "runs")) / "_validate",
        quiet=args.quiet,
        dry_run=True,
        offline=args.offline,
        strict=args.strict,
    )
    try:
        loop = runtime.build(
            "loop",
            config.plugin("loop", "classic"),
            config.section("loop", required=False),
        )
        loop.validate()
        stages = [stage.name for stage in getattr(loop, "stages", [])]
        print(f"config OK: {config.source}")
        print(f"loop: {getattr(loop, 'name', '?')} ({' -> '.join(stages)})")
        if args.dump_config:
            print(dump_config(config))
        return 0
    finally:
        runtime.close()


def _plugins(category: str | None) -> int:
    plugins = list_plugins()
    if category:
        names = plugins.get(category)
        if names is None:
            print(f"unknown category {category!r}; available: {', '.join(sorted(plugins))}")
            return 1
        for name in names:
            print(name)
        return 0
    for name, entries in plugins.items():
        print(f"{name}:")
        for entry in entries:
            print(f"  - {entry}")
    return 0


def _inspect(run_dir: str, history: bool) -> int:
    path = Path(run_dir) / "state.json"
    if not path.exists():
        print(f"no state.json in {run_dir}", file=sys.stderr)
        return 1
    state = read_json(path)
    summary = {
        "run_id": state.get("run_id"),
        "status": state.get("status"),
        "rounds": state.get("round"),
        "best_checkpoint": state.get("best_checkpoint"),
        "best_score": state.get("best_score"),
        "stop_reason": state.get("stop_reason"),
        "budget": state.get("budget"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if history:
        for record in state.get("history", []):
            validation = record.get("validation") or {}
            print(
                f"round {record.get('round')}: "
                f"{(record.get('collect') or {}).get('score')} -> "
                f"{validation.get('score')} "
                f"({'accepted' if validation.get('accepted') else 'rejected'})"
            )
    return 0


def _load_env_file(path: str) -> None:
    """Load KEY=VALUE pairs without overriding variables already in the shell."""
    file = Path(path).expanduser()
    if not file.is_file():
        raise ConfigError(f"Env file not found: {file}")
    for line in file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def _print_comparison(result: dict[str, Any]) -> bool:
    if not result.get("items"):
        print("no shared item ids")
        return False
    lo, hi = result["ci95"]
    print(
        f"items={result['items']} base={result['base_mean']:.4f} "
        f"cand={result['candidate_mean']:.4f}"
    )
    print(f"delta={result['delta']:+.4f}  95% paired-bootstrap CI [{lo:+.4f}, {hi:+.4f}]")
    for name, stats in result.get("by_capability", {}).items():
        sub_lo, sub_hi = stats["ci95"]
        print(
            f"  {name:<52} n={stats['n']:<4} delta={stats['mean']:+.4f} "
            f"CI [{sub_lo:+.4f}, {sub_hi:+.4f}]"
        )
    return True


def _report(args: argparse.Namespace) -> int:
    run = Path(args.run_dir)
    state_path = run / "state.json"
    if not state_path.exists():
        print(f"no state.json in {run}", file=sys.stderr)
        return 1
    state = read_json(state_path)
    registry = read_registry(run)
    rows = round_table(state)
    payload = {
        "run_id": state.get("run_id"),
        "status": state.get("status"),
        "stop_reason": state.get("stop_reason"),
        "best_checkpoint": state.get("best_checkpoint"),
        "best_score": state.get("best_score"),
        "rounds": rows,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    print(
        f"run {payload['run_id']} status={payload['status']} "
        f"best={payload['best_checkpoint']} {payload['best_score']}"
    )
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
    checkpoints = registry.get("checkpoints") or {}
    if checkpoints:
        print("\ncheckpoints:")
        for checkpoint_id, raw in checkpoints.items():
            print(
                f"  {checkpoint_id} v{raw.get('version')} {raw.get('status')} "
                f"{raw.get('model_path')}"
            )
    return 0


def _compare(args: argparse.Namespace) -> int:
    base_rows = load_score_rows(args.base)
    candidate_rows = load_score_rows(args.candidate)
    for path, rows in ((args.base, base_rows), (args.candidate, candidate_rows)):
        if not rows:
            print(f"error: no numeric scores in {path}", file=sys.stderr)
            return 1
    result = compare_score_rows(base_rows, candidate_rows, boot=args.boot, seed=args.seed)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    return 0 if _print_comparison(result) else 1


def _final_check(args: argparse.Namespace) -> int:
    run = Path(args.run_dir)
    state_path = run / "state.json"
    if not state_path.exists():
        print(f"no state.json in {run}", file=sys.stderr)
        return 1
    state = read_json(state_path)
    registry = read_registry(run)
    base_id = "ckpt_v000"
    best_id = registry.get("current") or state.get("best_checkpoint")
    rounds = [
        {key: row[key] for key in ("round", "score", "baseline", "delta", "accepted", "promoted")}
        for row in round_table(state)
    ]
    payload: dict[str, Any] = {
        "run_id": state.get("run_id"),
        "status": state.get("status"),
        "stop_reason": state.get("stop_reason"),
        "rounds": rounds,
        "base": base_id,
        "best": best_id,
    }
    base_file = Path(args.base_scores) if args.base_scores else find_scores(run, base_id)
    best_file = find_scores(run, best_id) if best_id else None
    if base_file and best_file:
        cumulative = compare_score_files(base_file, best_file, boot=args.boot, seed=args.seed)
        cumulative["base_scores"] = str(base_file)
        cumulative["candidate_scores"] = str(best_file)
        payload["cumulative"] = cumulative
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if "cumulative" in payload else 1
    print(f"run {payload['run_id']} status={payload['status']} stop={payload['stop_reason']}")
    for row in rounds:
        print(
            f"  round {row['round']}: {row['score']} (base {row['baseline']}, "
            f"delta {row['delta']}) accepted={row['accepted']} promoted={row['promoted']}"
        )
    cumulative = payload.get("cumulative")
    if cumulative is None:
        print(f"no comparable score files for base={base_id} best={best_id}")
        print(f"hint: rsi score {run} --checkpoint {base_id} --round 0")
        return 1
    print()
    _print_comparison(cumulative)
    return 0


def _score(args: argparse.Namespace) -> int:
    ad_hoc = args.run_dir is None
    if ad_hoc:
        if not args.config:
            raise ConfigError("rsi score without a run dir needs --config")
        config = load_config(args.config)
        run = Path(args.out).expanduser().resolve() if args.out else Path.cwd() / "rsi_scores"
        model_path = str(args.model or args.checkpoint or "")
        if not model_path:
            raise ConfigError("pass --model (or --checkpoint) with --config")
        if "://" not in model_path and not Path(model_path).expanduser().exists():
            raise ConfigError(f"model checkpoint not found: {model_path}")
        checkpoint = Checkpoint(id="ckpt_external", version=0, model_path=model_path)
        state: dict[str, Any] = {}
        round_no = args.round_no if args.round_no is not None else 0
        seed = None
        run_id = f"score-{stable_hash(model_path, length=8)}-r{round_no}"
        runs_dir = run
    else:
        run = Path(args.run_dir)
        run_meta = read_json(run / "run.json", default={}) or {}
        config_source = args.config or run_meta.get("config_source")
        if not config_source:
            raise ConfigError(f"no config recorded in {run / 'run.json'}; pass --config")
        config_path = Path(str(config_source)).expanduser()
        if not config_path.is_absolute() and not config_path.exists():
            config_path = run / str(config_source)
        config = load_config(str(config_path))

        registry = read_registry(run)
        raw = (registry.get("checkpoints") or {}).get(args.checkpoint)
        if isinstance(raw, dict):
            checkpoint = Checkpoint(**raw)
        elif args.model:
            checkpoint = Checkpoint(id="ckpt_external", version=0, model_path=str(args.model))
        elif args.checkpoint:
            model_path = str(args.checkpoint)
            if "://" not in model_path and not Path(model_path).expanduser().exists():
                raise ConfigError(f"unknown checkpoint id and missing path: {args.checkpoint}")
            checkpoint = Checkpoint(id="ckpt_external", version=0, model_path=model_path)
        else:
            raise ConfigError("pass --checkpoint or --model")
        if args.model:
            checkpoint.model_path = str(args.model)
        state = read_json(run / "state.json", default={}) or {}
        round_no = args.round_no if args.round_no is not None else int(state.get("round") or 0)
        seed = state.get("seed")
        run_id = f"score-{checkpoint.id}-r{round_no}"
        runs_dir = run / "analysis"

    names = config.get_list("collect.benchmark.names", []) or config.get_list(
        "validate.benchmark.names", []
    )
    name = args.benchmark or (str(names[0]) if names else "")
    if not name:
        raise ConfigError("no benchmark configured; pass --benchmark")

    runtime = Runtime(
        config,
        run_id=run_id,
        runs_dir=runs_dir,
        seed=seed,
        quiet=args.quiet,
    )
    try:
        benchmark = runtime.benchmark(name)
        if args.refresh and hasattr(benchmark, "cache_dir"):
            benchmark.cache_dir = None
        report = benchmark.evaluate(checkpoint, round_no)
        report_path = runtime.artifacts.write_json(
            round_no, "collect", f"benchmark-{stable_hash(name, length=8)}.json", report
        )
        scores_path = str(report.metadata.get("scores_path") or "")
        if scores_path and Path(scores_path).is_file():
            record_scores(
                run,
                checkpoint_id=checkpoint.id,
                benchmark=name,
                scores_path=scores_path,
                report_path=str(report_path),
                round_no=round_no,
            )
        metric = report.aggregates.get(report.primary_metric)
        print(f"checkpoint {checkpoint.id} ({checkpoint.model_path})")
        print(f"benchmark {name}: {report.primary_metric}={metric} items={report.num_items}")
        if scores_path:
            print(f"scores: {scores_path}")
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
