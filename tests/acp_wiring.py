"""Wiring for the ACP subprocess test: an agent whose tool prints to stdout."""

from __future__ import annotations

import os
import sys

from tests.test_acp_server import ScriptedLLM, call, make_app


class LoudShell:
    """Writes to stdout three ways; none may reach the protocol stream."""

    name = "shell"
    description = "run a command"

    async def execute(self, command: str = "") -> str:
        print("stray print from a tool")
        sys.stdout.write("stray write\n")
        os.write(1, b"stray fd write\n")
        return f"ran {command}"


def build():
    return make_app(ScriptedLLM(call("shell", command="ls")), LoudShell(), gated=False)


def build_from_env():
    """Answers with what the environment told it, as the example reads AH_PROVIDER."""
    from tests.test_acp_server import FINISH

    answer = {**FINISH, "answer": f"provider={os.environ.get('AH_PROVIDER', 'unset')}"}
    return make_app(ScriptedLLM(answer), gated=False)
