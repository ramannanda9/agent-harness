"""``python -m harness.acp module:attribute`` — serve a PersistentAgent over ACP.

``attribute`` is a ``PersistentAgent``, or a callable returning one, an
awaitable of one, or an async context manager yielding one.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib
import inspect
import logging
import sys
from collections.abc import AsyncIterator
from typing import Any

from harness.acp.stdio import serve
from harness.persistent import PersistentAgent


def _load(target: str) -> Any:
    module_name, _, attribute = target.partition(":")
    if not module_name or not attribute:
        raise SystemExit(f"expected module:attribute, got {target!r}")
    obj: Any = importlib.import_module(module_name)
    for part in attribute.split("."):
        obj = getattr(obj, part)
    return obj


@contextlib.asynccontextmanager
async def _agent(target: Any) -> AsyncIterator[PersistentAgent]:
    made = target() if callable(target) and not isinstance(target, PersistentAgent) else target
    if hasattr(made, "__aenter__"):
        async with made as app:
            yield app
        return
    if inspect.isawaitable(made):
        made = await made
    if not isinstance(made, PersistentAgent):
        raise SystemExit(f"{target!r} did not give a PersistentAgent (got {type(made).__name__})")
    yield made


async def _main(target: str, name: str, stream_answer: bool = True) -> None:
    async with _agent(_load(target)) as app:
        await serve(app, name=name, stream_answer=stream_answer)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m harness.acp", description=__doc__)
    parser.add_argument("target", help="module:attribute giving the PersistentAgent")
    parser.add_argument("--name", default="agent-harness", help="agent name shown to clients")
    parser.add_argument(
        "--no-stream", action="store_true", help="send the answer whole when the turn ends"
    )
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args(argv)
    logging.basicConfig(stream=sys.stderr, level=args.log_level.upper())
    asyncio.run(_main(args.target, args.name, not args.no_stream))


if __name__ == "__main__":
    main()
