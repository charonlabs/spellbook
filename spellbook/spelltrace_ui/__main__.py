"""Run the SpellTrace web UI.

    uv run python -m spellbook.spelltrace_ui [--port 8790] [--pool PATH]

Reads the pool Spellbook writes when ``SPELLTRACE=1`` (default
``~/.spellbook/spelltrace.db`` or ``$SPELLTRACE_DB``), drains it into its own
state DB, and serves a dark diagnostic UI.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import uvicorn

from spellbook.spelltrace import pool_path

from .server import create_app
from .store import DEFAULT_STATE_PATH, TraceStore


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="spelltrace", description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--pool", type=Path, default=None, help="pool DB path")
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE_PATH)
    parser.add_argument("--poll", type=float, default=1.0, help="seconds")
    parser.add_argument(
        "--prune-after-hours",
        type=float,
        default=48.0,
        help="delete consumed pool rows older than this (state keeps them)",
    )
    parser.add_argument("--no-prune", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    store = TraceStore(
        state_path=args.state.expanduser(),
        pool_path=(args.pool or pool_path()).expanduser(),
    )
    app = create_app(
        store,
        poll_seconds=args.poll,
        prune_after_hours=None if args.no_prune else args.prune_after_hours,
    )
    print(f"SpellTrace → http://{args.host}:{args.port}  (pool: {store.pool_path})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
