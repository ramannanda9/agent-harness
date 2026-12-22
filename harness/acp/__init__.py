"""Agent Client Protocol server for ``PersistentAgent`` (optional ``[acp]`` extra).

Run an agent so any ACP client (Zed, JetBrains, Neovim and Emacs plugins, the
harness terminal client) can drive it::

    python -m harness.acp myapp.wiring:build_agent

``build_agent`` returns a ``PersistentAgent``, an awaitable of one, or an async
context manager yielding one (for wiring that owns MCP connections). See
``harness.acp.server`` for what maps to what.
"""

from harness.acp.server import HarnessAcpAgent
from harness.acp.stdio import serve

__all__ = ["HarnessAcpAgent", "serve"]
