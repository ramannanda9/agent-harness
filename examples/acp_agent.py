"""The default agent for ACP clients; see ``harness.default_agent``.

    agent-harness chat                                    # same agent, installed command
    python -m harness.tui examples.acp_agent:build_agent  # this file, as a target

Copy ``harness/default_agent.py`` to start your own wiring.
"""

from harness.default_agent import build_agent

__all__ = ["build_agent"]
