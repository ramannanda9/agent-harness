"""Serve an ACP agent on stdio without anything else writing to the protocol stream.

ACP frames are JSON lines on stdout, so one stray ``print`` (from a tool, a
library, a subprocess) would corrupt the stream. While serving, file
descriptor 1 points at stderr and the protocol writes to a private copy of
the original stdout.
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import cast

import acp

from harness.acp.server import HarnessAcpAgent
from harness.persistent import PersistentAgent

_BUFFER_LIMIT = 50 * 1024 * 1024  # what acp.run_agent uses for stdin


class _Writer(asyncio.streams.FlowControlMixin):
    """Write-pipe protocol that gives ``StreamWriter.drain`` its back-pressure."""


@contextmanager
def _private_stdout() -> Iterator[int]:
    """Point fd 1 at stderr; yield a duplicate of the real stdout for the protocol."""
    sys.stdout.flush()
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        yield protocol_fd
    finally:
        sys.stdout.flush()
        os.dup2(protocol_fd, 1)
        os.close(protocol_fd)


async def _streams(protocol_fd: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=_BUFFER_LIMIT)
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    pipe = os.fdopen(os.dup(protocol_fd), "wb", buffering=0)
    transport, protocol = await loop.connect_write_pipe(_Writer, pipe)
    return reader, asyncio.StreamWriter(transport, protocol, None, loop)


async def serve(
    app: PersistentAgent, *, name: str = "agent-harness", stream_answer: bool = True
) -> None:
    """Serve ``app`` to the ACP client on this process's stdin/stdout until it disconnects."""
    agent = HarnessAcpAgent(app, name=name, stream_answer=stream_answer)
    with _private_stdout() as protocol_fd:
        reader, writer = await _streams(protocol_fd)
        # HarnessAcpAgent implements the methods it serves; the router answers the rest.
        await acp.run_agent(cast(acp.Agent, agent), input_stream=writer, output_stream=reader)
