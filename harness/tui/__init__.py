"""Terminal client for ACP agents (optional ``[tui]`` extra).

    agent-harness chat [--provider claude-code] [module:attribute]
    agent-harness chat --command "some-acp-agent --acp"

See ``harness.tui.app`` for the layout and keys.
"""

from harness.tui.app import HarnessTui, spawn
from harness.tui.state import Conversation

__all__ = ["Conversation", "HarnessTui", "spawn"]
