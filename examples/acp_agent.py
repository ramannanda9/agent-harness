"""A PersistentAgent served over the Agent Client Protocol.

Any ACP client starts this as a subprocess and talks to it on stdio: the
harness terminal client, Zed ("external agents"), JetBrains, or a Neovim /
Emacs ACP plugin. The client draws tool calls as rows, asks you to approve
gated commands, lists and reloads sessions, and switches plan mode.

Run it from a client, e.g. Zed's settings.json::

    "agent_servers": {
        "agent-harness": {
            "type": "custom",
            "command": "python",
            "args": ["-m", "harness.acp", "examples.acp_agent:build_agent"],
            "env": {"ANTHROPIC_API_KEY": "..."}
        }
    }

Environment:
    AH_PROVIDER   anthropic (default, ANTHROPIC_API_KEY), openai (OPENAI_API_KEY),
                  openai-codex or claude-code (a login, below)
    AH_MODEL      model name for that provider (default: the adapter's default)
    AH_AUTH_FILE  login file for openai-codex / claude-code
                  (default ~/.agent-harness/auth/auth.json)
    AH_STATE_DIR  where sessions and memory live (default ~/.agent-harness/acp)

``openai-codex`` and ``claude-code`` use your own subscription login, made with
``python -m harness.cli login openai-codex`` (or ``claude-code``). They are for
running the agent yourself, on your machine; anything you ship to other people
should use an API key (``anthropic`` / ``openai``). The login is read when the
agent starts: after logging in again, restart it (reopen the window).

The shell tool needs ``ah-executor`` on PATH (``cargo install --path executor``);
without it the agent runs with no tools. Shell commands ask for approval.
"""

from __future__ import annotations

import os
from pathlib import Path

from agents.base import AgentConfig, BaseAgent
from harness.executor_bridge import ExecutorBridge, ExecutorConfig, ExecutorTool, find_executor
from harness.persistent import PersistentAgent, SQLiteSessionStore
from harness.runtime import BudgetGuard, GuardrailConfig, Tracer
from memory.manager import MemoryManager
from memory.stores import InMemoryEpisodicStore, SQLiteSemanticStore

SYSTEM_PROMPT = (
    "You are a helpful assistant working in the user's project. Answer directly "
    "when you can. Use shell for local inspection; keep commands non-interactive, "
    "focused and safe."
)


def _llm():
    provider = os.environ.get("AH_PROVIDER", "anthropic")
    model = {"model": os.environ["AH_MODEL"]} if os.environ.get("AH_MODEL") else {}
    if provider == "anthropic":
        from harness.llm.anthropic import AnthropicLLM  # noqa: PLC0415

        return AnthropicLLM(**model)
    if provider == "openai":
        from harness.llm.openai import OpenAILLM  # noqa: PLC0415

        return OpenAILLM(**model)
    if provider in ("openai-codex", "claude-code"):
        auth_file = Path(
            os.environ.get("AH_AUTH_FILE", "~/.agent-harness/auth/auth.json")
        ).expanduser()
        if not auth_file.exists():
            raise SystemExit(
                f"no {provider} login at {auth_file}: run python -m harness.cli login {provider}"
            )
        if provider == "openai-codex":
            from harness.llm.openai_codex import OpenAICodexLLM  # noqa: PLC0415

            return OpenAICodexLLM(auth_file=auth_file, **model)
        from harness.llm.claude_code import ClaudeCodeLLM  # noqa: PLC0415

        return ClaudeCodeLLM(auth_file=auth_file, **model)
    raise SystemExit(
        f"AH_PROVIDER={provider!r}: use anthropic, openai, openai-codex or claude-code"
    )


def build_agent() -> PersistentAgent:
    state = Path(os.environ.get("AH_STATE_DIR", "~/.agent-harness/acp")).expanduser()
    state.mkdir(parents=True, exist_ok=True)
    llm = _llm()
    memory = MemoryManager(
        semantic_store=SQLiteSemanticStore(state / "semantic.sqlite"),
        episodic_store=InMemoryEpisodicStore(),
        llm=llm,
    )
    tools = {}
    executor = find_executor()
    if executor:
        bridge = ExecutorBridge(ExecutorConfig(allowed_tools=("shell",), binary_path=executor))
        tools["shell"] = ExecutorTool("shell", "shell", bridge)
    guard = GuardrailConfig(max_total_cost_usd=2.0)
    coordinator = BaseAgent(
        config=AgentConfig(
            agent_id="assistant",
            role="assistant",
            system_prompt=SYSTEM_PROMPT,
            allowed_tools=list(tools),
            hitl_tools=list(tools),
            max_steps=12,
        ),
        tools=tools,
        memory=memory,
        tracer=Tracer(),
        guard=BudgetGuard(guard),
        llm=llm,
    )
    return PersistentAgent(
        coordinator=coordinator,
        session_store=SQLiteSessionStore(state / "sessions.sqlite"),
        memory=memory,
        llm=llm,
        guard_factory=lambda: BudgetGuard(guard),
    )
