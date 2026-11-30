"""``python -m rsi.run`` entry point.

Equivalent to ``python -m rsi run``; kept as a module so launcher scripts can
use the shorter form.
"""

from __future__ import annotations

import sys

from rsi.cli import main


def run(argv: list[str] | None = None) -> int:
    return main(["run", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    raise SystemExit(run())
