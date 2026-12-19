"""Terminal client for ACP agents (optional ``[tui]`` extra).

    python -m harness.tui examples.acp_agent:build_agent
    python -m harness.tui --command "some-acp-agent --acp"

See ``harness.tui.app`` for the layout and keys.
"""

from harness.tui.app import HarnessTui, spawn
from harness.tui.state import Conversation

__all__ = ["Conversation", "HarnessTui", "spawn"]
