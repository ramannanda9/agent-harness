"""Loading executor tools, sandbox and command rules from a TOML policy file."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from harness.exec_policy import PolicyError, load_exec_policy

CAPS = json.dumps({"version": "0.1.0", "sandbox": "seatbelt", "landlock_abi": None})


@pytest.fixture
def binary(tmp_path: Path) -> str:
    """A stand-in executor: answers the probe, records each request, runs nothing."""
    p = tmp_path / "bin" / "fake-executor"
    p.parent.mkdir()
    reply = json.dumps(
        {
            "success": True,
            "stdout": "ran",
            "stderr": "",
            "exit_code": 0,
            "duration_ms": 0,
            "error": None,
            "sandbox": "seatbelt",
        }
    )
    p.write_text(
        "#!/bin/sh\n"
        f"if [ \"$1\" = --capabilities ]; then printf '%s\\n' '{CAPS}'; exit 0; fi\n"
        f"cat >> '{tmp_path}/requests.jsonl'\n"
        f"printf '%s\\n' '{reply}'\n"
    )
    p.chmod(0o755)
    return str(p)


@pytest.fixture
def layout(tmp_path: Path) -> tuple[Path, Path]:
    """The policy lives in its own folder, next to (not inside) the project."""
    (tmp_path / "proj").mkdir()
    (tmp_path / "policy").mkdir()
    return tmp_path / "proj", tmp_path / "policy" / "agent-policy.toml"


def write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


EXAMPLE = """
cwd = "../proj"
default = "ask"
timeout_ms = 5000

[sandbox]
write = ["."]
network = false

[tools.git]
[tools.rg]
[tools.fetch]
program = "curl"
sandbox = { write = [], network = true }
[tools.shell]
shell = true

[[rule]]
pattern = ["git", ["status", "diff"]]
decision = "allow"
match = [["git", "status", "-s"]]
not_match = [["git", "push"]]

[[rule]]
pattern = ["git", "push"]
decision = "deny"
reason = "pushes go through CI"
"""


def test_loads_tools_bridges_and_rules(binary, layout):
    proj, policy_path = layout
    policy = load_exec_policy(write(policy_path, EXAMPLE), binary_path=binary)

    assert sorted(policy.tools) == ["fetch", "git", "rg", "shell"]
    # git, rg and shell share a sandbox, so a bridge; fetch has its own.
    assert len(policy.bridges) == 2
    git, fetch = policy.tools["git"], policy.tools["fetch"]
    assert git._bridge is policy.tools["shell"]._bridge is not fetch._bridge
    assert git._bridge.sandbox_paths()["write"][0] == os.path.realpath(proj)
    assert fetch._bridge._config.sandbox.network is True
    assert git._bridge._config.default_timeout_ms == 5000
    assert git._bridge._config.cwd == str(proj.resolve())

    assert git.decide({"args": ["status"]}) == ("allow", "rule: git {status|diff} → allow")
    assert git.decide({"args": ["push"]}) == ("deny", "pushes go through CI")
    assert git.decide({"args": ["commit"]})[0] == "ask"
    assert policy.tools["shell"].decide({"cmd": "git diff && git push"})[0] == "deny"
    assert fetch.decide({"args": ["https://example.com"]})[0] == "ask"


async def test_a_denied_call_never_reaches_the_executor(binary, layout, tmp_path):
    _, policy_path = layout
    policy = load_exec_policy(write(policy_path, EXAMPLE), binary_path=binary)
    r = await policy.tools["git"].execute(args=["push", "origin"])
    assert r["success"] is False and r["error"] == "denied by policy: pushes go through CI"
    assert not (tmp_path / "requests.jsonl").exists()

    r = await policy.tools["git"].execute(args=["status"])
    assert r["stdout"] == "ran"
    sent = json.loads((tmp_path / "requests.jsonl").read_text())
    assert sent["tool"] == "git" and sent["args"] == ["status"]


def test_the_policy_file_cannot_sit_where_the_agent_can_write(binary, layout):
    proj, _ = layout
    inside = write(proj / "agent-policy.toml", EXAMPLE.replace('cwd = "../proj"', 'cwd = "."'))
    with pytest.raises(PolicyError, match="rewrite its own policy"):
        load_exec_policy(inside, binary_path=binary)


def test_without_a_sandbox_the_file_may_live_anywhere(binary, layout):
    proj, _ = layout
    text = '[sandbox]\nwrite = ["."]\n[tools.git]\nsandbox = false\n'
    policy = load_exec_policy(write(proj / "p.toml", text), binary_path=binary)
    assert policy.tools["git"]._bridge._config.sandbox is None


@pytest.mark.parametrize(
    "text, message",
    [
        ("[tools.git]\nnetwrok = true\n", r"unknown key\(s\) in \[tools.git\]: netwrok"),
        ("[sandbox]\nnetwrok = false\n[tools.git]\n", r"unknown key\(s\) in \[sandbox\]: netwrok"),
        ("defualt = 'allow'\n[tools.git]\n", r"unknown key\(s\) in top level: defualt"),
        ("default = 'yes'\n[tools.git]\n", "default must be one of"),
        ("cwd = 'nope'\n[tools.git]\n", "is not a directory"),
        ("", r"no \[tools.<name>\] defined"),
        ("[tools.git]\nprogram = '/usr/bin/git'\n", "must be a program name"),
        ("timeout_ms = 0\n[tools.git]\n", "positive integer"),
        (
            "[tools.git]\n[[rule]]\npattern = ['git']\ndecision = 'perhaps'\n",
            "decision must be one of",
        ),
        ("[tools.git]\n[[rule]]\npattern = []\ndecision = 'allow'\n", "non-empty list"),
        (
            "[tools.git]\n[[rule]]\npattern = ['git', 'status']\ndecision = 'allow'\nmatch = [['git', 'diff']]\n",
            r"should match \['git', 'diff'\] but doesn't",
        ),
        (
            "[tools.git]\n[[rule]]\npattern = ['git', 'push']\ndecision = 'deny'\nnot_match = [['git', '-C', 'x', 'push']]\n",
            "matches .* but shouldn't",
        ),
        ("[tools.git\n", "Expected"),
    ],
)
def test_mistakes_are_errors_that_say_where(binary, layout, text, message):
    proj, policy_path = layout
    text = text if text.startswith("cwd") else f'cwd = "../proj"\n{text}'
    with pytest.raises(PolicyError, match=message) as e:
        load_exec_policy(write(policy_path, text), binary_path=binary)
    assert str(policy_path) in str(e.value)


def test_an_executor_that_cannot_sandbox_is_refused(layout, tmp_path):
    _, policy_path = layout
    old = tmp_path / "old-executor"
    old.write_text("#!/bin/sh\nprintf '%s\\n' '{\"success\":false}'\n")
    old.chmod(0o755)
    with pytest.raises(PolicyError, match="can't sandbox"):
        load_exec_policy(write(policy_path, EXAMPLE), binary_path=str(old))


# ── With the real executor ───────────────────────────────────────────────────


@pytest.fixture
def real_binary() -> str:
    from tests.test_executor_sandbox import BIN, CAPABLE

    if not CAPABLE:
        pytest.skip("no sandbox-capable ah-executor")
    return BIN


async def test_a_policy_file_end_to_end(real_binary, layout, tmp_path):
    proj, policy_path = layout
    (proj / "notes.txt").write_text("hello")
    (tmp_path / "secret.txt").write_text("secret")
    text = """
cwd = "../proj"
default = "deny"
[tools.ls]
[tools.shell]
shell = true
[[rule]]
pattern = ["ls"]
decision = "allow"
[[rule]]
pattern = ["cat"]
decision = "allow"
"""
    policy = load_exec_policy(write(policy_path, text), binary_path=real_binary)
    ls, shell = policy.tools["ls"], policy.tools["shell"]

    r = await ls.execute(args=["."])
    assert r["success"] and "notes.txt" in r["stdout"] and r["sandbox"] != "none"

    # The rules allow cat; the sandbox still keeps it inside the project.
    assert shell.decide({"cmd": f"cat {tmp_path}/secret.txt"})[0] == "allow"
    r = await shell.execute(cmd=f"cat {tmp_path}/secret.txt")
    assert not r["success"] and "secret" not in r["stdout"]

    r = await shell.execute(cmd="rm notes.txt")
    assert r["error"] == "denied by policy: no rule matches"
    assert (proj / "notes.txt").exists()
