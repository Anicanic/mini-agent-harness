"""CLI entrypoint — thin wrapper around mini_agent.agent."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mini_agent.agent import main, run_agent  # noqa: E402

__all__ = ["main", "run_agent"]


if __name__ == "__main__":
    main()
