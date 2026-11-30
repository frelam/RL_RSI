#!/usr/bin/env python3
"""Drive one tool_rl fully-async training round for the RSI outer loop.

RSI's CommandTrainer expects a process that blocks until the round's final
checkpoint exists.  tool_rl's launcher, however, detaches the trainer with
``setsid`` and returns immediately.  This driver bridges the two:

* it is idempotent -- a finished round (``global_step_<target>``) returns at once,
* it attaches to a trainer that survived an RSI restart instead of launching a
  second engine on the same 16 NPUs,
* it turns the console log into ``metrics.jsonl`` for RSI's monitors,
* it stops the engine and waits for HBM to drain before returning, so the next
  stage (vLLM evaluation) can allocate.

Usage (all paths absolute)::

    rsi_train_driver.py --model-hf <incumbent hf> --train <train.parquet>
        --out <ckpt dir> --work <rsi work dir> --round N --exp rsi_r1
        --versions 8

Environment:
    VERL_REPO        the verl checkout that holds the launcher   (required)
    RSI_TRAIN_MODEL  the HF policy the trainer initialises from  (required)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(os.environ.get("VERL_REPO") or ".")
LAUNCHER = REPO / "agentic_rl_data/scripts/launch_agentic_fully_async_npu.sh"
#: HF policy the trainer initialises from; RSI passes only the incumbent HF path
#: and the resume checkpoint, so both are environment inputs here.
BASE_MODEL = os.environ.get("RSI_TRAIN_MODEL", "")
MINI = 64
REQUIRE_BATCHES = 4

_STEP_RE = re.compile(r"step:(\d+)")
_METRIC_RE = re.compile(r"([A-Za-z0-9_./@\-]+):([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)")


def log(message: str) -> None:
    print(f"[rsi-train {time.strftime('%F %T')}] {message}", flush=True)


def run(cmd: list[str], timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def pids(pattern: str) -> list[int]:
    result = run(["pgrep", "-f", pattern])
    return [int(line) for line in result.stdout.split() if line.strip().isdigit()]


def hbm_busy() -> int:
    """Number of chips holding more than 8 GB."""
    try:
        out = run(["npu-smi", "info"]).stdout
    except Exception:  # noqa: BLE001
        return 0
    busy = 0
    for match in re.finditer(r"(\d+)\s*/\s*65536", out):
        if int(match.group(1)) > 8000:
            busy += 1
    return busy


def wait_hbm(budget: int = 420) -> None:
    waited = 0
    while waited < budget:
        if hbm_busy() == 0:
            if waited:
                log(f"HBM free after {waited}s")
            return
        time.sleep(15)
        waited += 15
    log(f"WARNING: HBM still held after {budget}s")


def stop_engine(exp: str) -> None:
    def targets() -> set[int]:
        found = set(exp_pids(exp))
        found.update(pids("fully_async_main"))
        found.update(pids("vllm serve"))
        found.discard(os.getpid())
        return found

    for pid in targets():
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    time.sleep(8)
    for pid in targets():
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    run(["ray", "stop", "--force"], timeout=120)
    wait_hbm()


def exp_pids(exp: str) -> list[int]:
    """PIDs of the launcher/main-engine tree for this experiment."""
    found: set[int] = set(pids(f"experiment_name={exp}"))
    marker = f"EXP_NAME={exp}".encode()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            environ = (entry / "environ").read_bytes()
        except OSError:
            continue
        if marker in environ.split(b"\0"):
            found.add(int(entry.name))
    found.discard(os.getpid())
    return sorted(found)


def trainer_alive(exp: str) -> bool:
    """True while the launcher or any of its children carries EXP_NAME=exp.

    ``pgrep -f experiment_name=`` only matches once the python main process is
    up (the launcher spends ~1 min starting Ray first), and the launcher itself
    has no experiment name in its argv -- so also look at /proc/*/environ, which
    is where the exported EXP_NAME lands for the bash script and its children.
    """
    return bool(exp_pids(exp))


def log_path(out: Path, exp: str) -> Path:
    return out / "logs" / f"{exp}.log"


def read_new_metrics(path: Path, offset: int, metrics_path: Path) -> int:
    """Append one record per new ``step:N`` line; return the new offset."""
    if not path.exists():
        return offset
    size = path.stat().st_size
    if size <= offset:
        return offset
    with path.open("rb") as handle:
        handle.seek(offset)
        chunk = handle.read()
    new_offset = offset + len(chunk)
    text = chunk.decode("utf-8", errors="replace")
    last_step = None
    records: list[dict] = []
    for line in text.splitlines():
        match = _STEP_RE.search(line[:4000])
        if not match:
            continue
        step = int(match.group(1))
        if step == last_step:
            continue
        last_step = step
        metrics = {}
        for key, value in _METRIC_RE.findall(line[:4000]):
            try:
                metrics[key] = float(value)
            except ValueError:
                continue
        if metrics:
            records.append({"step": step, "metrics": metrics})
    if records:
        with metrics_path.open("a", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
    return new_offset


def round_finished(out: Path, target: int) -> bool:
    """True once verl has *committed* step ``target``.

    ``global_step_N/`` appears while its shards are still being written; the
    exp-root ``latest_checkpointed_iteration.txt`` is bumped only after the save
    completes, so killing on the directory alone can truncate a checkpoint.
    """
    if not (out / f"global_step_{target}" / "actor").is_dir():
        return False
    marker = out / "latest_checkpointed_iteration.txt"
    try:
        return int(marker.read_text().strip()) >= target
    except (OSError, ValueError):
        return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-hf", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--exp", required=True)
    parser.add_argument("--versions", type=int, default=8)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--max-tokens-per-turn", type=int, default=3072)
    parser.add_argument("--max-relaunch", type=int, default=3)
    parser.add_argument("--stall-minutes", type=int, default=90)
    args = parser.parse_args()

    if not os.environ.get("VERL_REPO"):
        log("ERROR: set VERL_REPO to the verl checkout (the launcher lives there)")
        return 2
    if not BASE_MODEL:
        log("ERROR: set RSI_TRAIN_MODEL to the HF policy the trainer starts from")
        return 2
    if not LAUNCHER.is_file():
        log(f"ERROR: launcher not found: {LAUNCHER}")
        return 2

    model_hf = Path(args.model_hf)
    source_file = model_hf / "rsi_source.json"
    if not source_file.exists():
        log(f"ERROR: {source_file} is missing; cannot resolve the verl checkpoint to resume from")
        return 2
    resume = str(json.loads(source_file.read_text())["verl_checkpoint"])
    base_step = int(re.search(r"global_step_(\d+)", resume).group(1))
    target = base_step + args.versions

    out = Path(args.out)
    work = Path(args.work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    metrics_path = work / "metrics.jsonl"
    run_log = log_path(out, args.exp)

    final = out / f"global_step_{target}"
    if round_finished(out, target):
        log(f"round already finished: {final}")
        print(str(final))
        return 0

    train_file = Path(args.train)
    if not train_file.exists():
        log(f"ERROR: training parquet is missing: {train_file}")
        return 2
    data_dir = train_file.parent

    env = os.environ.copy()
    env.update(
        {
            "MODEL_PATH": BASE_MODEL,
            "STAGE": "all",
            "MAX_TURNS": str(args.max_turns),
            "DATA_DIR": str(data_dir),
            "EXP_NAME": args.exp,
            "CKPT_DIR": str(out),
            "TOTAL_ROLLOUT_STEPS": str((target + 3) * MINI * REQUIRE_BATCHES),
            "TOTAL_EPOCHS": "100",
            "ROLLOUT_N": str(args.n),
            "PPO_MINI_BATCH_SIZE": str(MINI),
            "REQUIRE_BATCHES": str(REQUIRE_BATCHES),
            "ACTOR_LR": str(args.lr),
            "LOAD_CONTENTS": '["model"]',
            "SKIP_DATALOADER_RESUME": "1",
            "AGENTIC_MAX_TOKENS_PER_TURN": str(args.max_tokens_per_turn),
            "RESUME_MODE": "resume_path",
            "RESUME_PATH": resume,
            "SAVE_FREQ": "1",
            "TEST_FREQ": "1000",
            "VAL_BEFORE_TRAIN": "False",
            "LOGGER": '["console"]',
            "LOG_DIR": str(out / "logs"),
            "HBM_WAIT_S": "600",
        }
    )
    run_log.parent.mkdir(parents=True, exist_ok=True)

    def launch() -> None:
        log(
            f"launching {args.exp}: resume={resume} target_step={target} "
            f"n={args.n} mini={MINI}x{REQUIRE_BATCHES} lr={args.lr}"
        )
        with run_log.open("a", encoding="utf-8") as handle:
            handle.write(f"\n===== launch {time.strftime('%F %T')} target={target} =====\n")
            handle.flush()
            subprocess.Popen(
                ["bash", str(LAUNCHER)],
                cwd=str(REPO),
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    offset = 0
    attempts = 0
    stopped_reason = "unknown"
    while attempts <= args.max_relaunch:
        if not trainer_alive(args.exp):
            # A SIGTERMed engine keeps ~60 GB/chip for minutes; the launcher
            # warns but does not fail, so drain here before it starts.
            for pattern in ("vllm serve",):
                for pid in pids(pattern):
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except OSError:
                        pass
            run(["ray", "stop", "--force"], timeout=120)
            wait_hbm()
            launch()
            attempts += 1
            # Ray + FSDP init takes ~1 min; do not read "no process yet" as a
            # dead run during that window.
            time.sleep(75)
        last_growth = time.time()
        last_size = run_log.stat().st_size if run_log.exists() else 0
        while True:
            time.sleep(30)
            if round_finished(out, target):
                offset = read_new_metrics(run_log, offset, metrics_path)
                stopped_reason = "finished"
                time.sleep(10)
                break
            if run_log.exists():
                offset = read_new_metrics(run_log, offset, metrics_path)
                size = run_log.stat().st_size
                if size > last_size:
                    last_size = size
                    last_growth = time.time()
            if not trainer_alive(args.exp):
                stopped_reason = "trainer exited"
                break
            if time.time() - last_growth > args.stall_minutes * 60:
                stopped_reason = f"no log growth for {args.stall_minutes} min"
                break
        log(f"attempt {attempts} ended: {stopped_reason}")
        if stopped_reason == "finished":
            break
        stop_engine(args.exp)

    if not round_finished(out, target):
        log(f"ERROR: round did not reach {final} after {attempts} attempt(s)")
        return 3

    stop_engine(args.exp)
    (out / "done.json").write_text(
        json.dumps(
            {
                "round": args.round,
                "experiment": args.exp,
                "checkpoint": str(final),
                "base_step": base_step,
                "versions": args.versions,
                "target_step": target,
                "finished_at": time.strftime("%FT%T%z"),
            },
            indent=2,
        )
        + "\n"
    )
    log(f"round complete: {final}")
    print(str(final))
    return 0


if __name__ == "__main__":
    sys.exit(main())
