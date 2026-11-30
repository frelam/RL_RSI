"""Poll an external command until it reports success (exit code 0)."""

from __future__ import annotations

import time
from typing import Any

from rsi.adapters.templating import format_template


def poll_command(
    executor: Any,
    command: Any,
    variables: dict[str, Any],
    *,
    cwd: Any = None,
    interval_s: float = 15.0,
    timeout_s: float = 600.0,
    label: str = "probe",
    logger: Any = None,
    timeout_message: str = "",
) -> bool:
    """Run ``command`` until it exits 0, the timeout, or a probe error.

    Used for liveness checks, memory-release probes and stop hooks; a probe must
    never abort its caller, so failures are swallowed until the deadline.
    """
    if not command:
        return False
    deadline = time.time() + timeout_s
    while True:
        try:
            outcome = executor.run(
                format_template(command, variables),
                cwd=cwd,
                timeout=max(10.0, min(120.0, interval_s * 6)),
                label=label,
                check=False,
            )
            if outcome.returncode == 0:
                return True
        except Exception:  # noqa: BLE001 - a probe must not abort the caller
            pass
        if time.time() >= deadline:
            if logger is not None and timeout_message:
                logger.warning(timeout_message)
            return False
        time.sleep(max(0.05, interval_s))
