from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from harness import cli
from harness.llm.auth import OAuthCredential


def test_cli_supports_claude_code_auth_status(tmp_path, monkeypatch, capsys):
    path = tmp_path / "auth.json"
    expires = int((datetime.now(timezone.utc) + timedelta(hours=1)).timestamp() * 1000)
    path.write_text(
        json.dumps(
            {
                "claude-code": {
                    "type": "oauth",
                    "access": "access",
                    "refresh": "refresh",
                    "expires": expires,
                }
            }
        )
    )
    path.chmod(0o600)
    monkeypatch.setattr(
        "sys.argv",
        ["agent-harness", "auth", "status", "claude-code", "--auth-file", str(path)],
    )

    assert cli.main() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["provider"] == "claude-code"
    assert out["expired"] is False


def test_cli_writes_claude_code_login(monkeypatch, tmp_path):
    path = tmp_path / "auth.json"

    class _Client:
        def begin_login(self):
            return type(
                "Login",
                (),
                {"url": "https://claude.ai/oauth/authorize", "state": "state"},
            )()

        async def finish_login(self, _login, callback_input):
            assert callback_input == "code#state"
            return OAuthCredential(
                provider="claude-code",
                access="access",
                refresh="refresh",
                expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
            )

        async def aclose(self):
            pass

    monkeypatch.setattr(cli, "AnthropicClaudeCodeOAuthClient", _Client)
    monkeypatch.setattr("builtins.input", lambda _prompt: "code#state")
    # Without this patch, the test pops a real browser window to
    # claude.ai/oauth/authorize during the run — `_login_claude_code`
    # imports `open_or_print_url` lazily and calls it unconditionally.
    monkeypatch.setattr("harness.oauth_browser.open_or_print_url", lambda *_a, **_k: None)
    monkeypatch.setattr(
        "sys.argv",
        ["agent-harness", "login", "claude-code", "--auth-file", str(path)],
    )

    assert cli.main() == 0
    data = json.loads(path.read_text())
    assert data["claude-code"]["access"] == "access"


def test_cli_policy_list_revoke_and_clear(monkeypatch, tmp_path, capsys):
    path = tmp_path / "tool_policy.json"
    store = cli.ToolPolicyStore(path)
    rule = store.add_allow_rule(tool="shell", args={"cmd": "git status"})

    monkeypatch.setattr(
        "sys.argv",
        ["agent-harness", "policy", "list", "--policy-file", str(path)],
    )
    assert cli.main() == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["rules"][0]["id"] == rule.id

    monkeypatch.setattr(
        "sys.argv",
        ["agent-harness", "policy", "revoke", rule.id, "--policy-file", str(path)],
    )
    assert cli.main() == 0
    assert "Removed policy rule" in capsys.readouterr().out

    store.add_allow_rule(tool="shell", args={"cmd": "git status"})
    monkeypatch.setattr(
        "sys.argv",
        ["agent-harness", "policy", "clear", "--policy-file", str(path)],
    )
    assert cli.main() == 0
    assert "Removed 1 policy rule" in capsys.readouterr().out


def test_cli_chat_starts_the_client_on_the_built_in_agent(monkeypatch):
    import sys

    from harness.tui import app

    started = {}

    def fake_run(self):
        started["session"] = self._resume
        started["connect"] = self._connect

    def fake_spawn(command, cwd=None):
        started["command"] = command
        return lambda conversation: None

    # Registered so the variables the CLI sets are put back afterwards.
    monkeypatch.setenv("AH_PROVIDER", "before")
    monkeypatch.setenv("AH_MODEL", "before")
    monkeypatch.setattr(app.HarnessTui, "run", fake_run)
    monkeypatch.setattr(app, "spawn", fake_spawn)
    monkeypatch.setattr(
        sys,
        "argv",
        ["agent-harness", "chat", "--provider", "claude-code", "--model", "m", "--session", "abc"],
    )
    assert cli.main() == 0
    assert started["command"] == [sys.executable, "-m", "harness.acp", cli.DEFAULT_AGENT]
    assert started["session"] == "abc"
    import os

    assert os.environ["AH_PROVIDER"] == "claude-code"
    assert os.environ["AH_MODEL"] == "m"


def test_cli_chat_runs_another_acp_command(monkeypatch):
    import sys

    from harness.tui import app

    seen = {}
    monkeypatch.setattr(app.HarnessTui, "run", lambda self: None)
    monkeypatch.setattr(app, "spawn", lambda command, cwd=None: seen.setdefault("command", command))
    monkeypatch.setattr(sys, "argv", ["agent-harness", "chat", "--command", "other-agent --acp"])
    assert cli.main() == 0
    assert seen["command"] == ["other-agent", "--acp"]


def test_cli_serve_serves_the_target(monkeypatch):
    import sys

    import harness.acp.__main__ as acp_main

    seen = {}
    monkeypatch.setattr(acp_main, "main", lambda argv: seen.setdefault("argv", argv))
    monkeypatch.setattr(
        sys, "argv", ["agent-harness", "serve", "my.wiring:build", "--name", "mine"]
    )
    assert cli.main() == 0
    assert seen["argv"] == ["my.wiring:build", "--name", "mine"]


def test_the_built_in_agent_is_importable_from_the_package():
    from harness.default_agent import build_agent

    assert cli.DEFAULT_AGENT == "harness.default_agent:build_agent"
    assert callable(build_agent)


def test_cli_serve_can_send_the_answer_whole(monkeypatch):
    import sys

    import harness.acp.__main__ as acp_main

    seen = {}
    monkeypatch.setattr(acp_main, "main", lambda argv: seen.setdefault("argv", argv))
    monkeypatch.setattr(sys, "argv", ["agent-harness", "serve", "--no-stream"])
    assert cli.main() == 0
    assert seen["argv"] == [cli.DEFAULT_AGENT, "--name", "agent-harness", "--no-stream"]


def test_install_hints_work_without_a_checkout():
    """Someone who installed from PyPI can run every hint the package prints."""
    root = Path(__file__).parent.parent
    hints = [
        (path.name, line.strip())
        for package in ("harness", "memory", "agents")
        for path in (root / package).rglob("*.py")
        for line in path.read_text(encoding="utf-8").splitlines()
        if "pip install" in line and "[" in line
    ]
    assert hints
    assert [h for h in hints if "react-agent-harness[" not in h[1]] == []
