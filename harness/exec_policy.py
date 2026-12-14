"""
Load executor tools, their sandbox, and command rules from a TOML file.

    policy = load_exec_policy("agent-policy.toml")
    agent = BaseAgent(config=AgentConfig(..., allowed_tools=[*policy.tools]),
                      tools=policy.tools, ...)

The file (every key optional unless noted):

    cwd = "."                    # tools' working directory; relative to this file
    default = "ask"              # decision for a command no rule matches: allow | ask | deny
    timeout_ms = 30000
    max_output_bytes = 1000000

    [sandbox]                    # SandboxPolicy for every tool; `sandbox = false` for none
    write = ["."]                # relative to cwd
    read = ["~/.gitconfig"]
    network = false
    cpu_seconds = 60

    [tools.git]                  # a tool the model can call: {"args": ["status"]}
    [tools.rg]
    [tools.pytest]
    sandbox = { memory_mb = 2048 }        # merged over [sandbox]
    [tools.fetch]
    program = "curl"                      # when the tool's name isn't the program's
    sandbox = { write = [], network = true }
    [tools.shell]                         # `sh -c`: the model sends {"cmd": "..."}
    shell = true

    [[rule]]
    pattern = ["git", ["status", "diff", "log"]]   # a list: alternatives at that position
    decision = "allow"
    match = [["git", "status", "-s"]]              # checked when the file loads
    not_match = [["git", "push"]]
    [[rule]]
    pattern = ["git", "push"]
    decision = "deny"
    reason = "pushes go through CI"

See harness.command_rules for how rules match. Unknown keys are errors, so a misspelt
setting can't silently leave a default in place.

The file must not be writable by the tools it configures: one inside a sandbox's write
path is refused, or an agent could widen its own policy for the next run.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from harness.command_rules import DECISIONS, CommandRules, Rule
from harness.executor_bridge import (
    ExecutorBridge,
    ExecutorConfig,
    ExecutorError,
    ExecutorTool,
    SandboxPolicy,
    find_executor,
)

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - 3.10
    import tomli as tomllib


class PolicyError(ValueError):
    """The policy file is invalid; the message names the file and the key."""


@dataclass
class ExecPolicy:
    tools: dict[str, ExecutorTool]
    rules: CommandRules
    bridges: list[ExecutorBridge]
    path: Path


_TOP = {"cwd", "default", "timeout_ms", "max_output_bytes", "sandbox", "tools", "rule"}
_TOOL = {"program", "shell", "sandbox", "timeout_ms"}
_RULE = {"pattern", "decision", "reason", "match", "not_match"}
_SANDBOX = {f.name for f in fields(SandboxPolicy)}


def load_exec_policy(path: str | os.PathLike[str], *, binary_path: str | None = None) -> ExecPolicy:
    path = Path(path).expanduser().resolve()
    try:
        data = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise PolicyError(f"{path}: {e}") from e

    def fail(msg: str) -> PolicyError:
        return PolicyError(f"{path}: {msg}")

    _known(data, _TOP, "top level", fail)
    cwd = _resolve_dir(path.parent, data.get("cwd", "."), fail)
    default = data.get("default", "ask")
    if default not in DECISIONS:
        raise fail(f"default must be one of {DECISIONS}, not {default!r}")
    rules = CommandRules(_rules(data.get("rule", []), fail), default=default)

    base_sandbox = data.get("sandbox", {})
    if base_sandbox is not False and not isinstance(base_sandbox, dict):
        raise fail("sandbox must be a table, or false")
    if isinstance(base_sandbox, dict):
        _known(base_sandbox, _SANDBOX, "[sandbox]", fail)

    tool_tables = data.get("tools", {})
    if not isinstance(tool_tables, dict) or not tool_tables:
        raise fail("no [tools.<name>] defined")

    # Tools with the same effective settings share a bridge (and one sandbox probe).
    groups: dict[tuple, list[tuple[str, str, bool, int | None]]] = {}
    for name, table in tool_tables.items():
        if not isinstance(table, dict):
            raise fail(f"tools.{name} must be a table")
        _known(table, _TOOL, f"[tools.{name}]", fail)
        shell = bool(table.get("shell", False))
        program = "shell" if shell else table.get("program", name)
        if not isinstance(program, str) or not program or "/" in program:
            raise fail(f"tools.{name}.program must be a program name (found on PATH)")
        sandbox = _merge_sandbox(base_sandbox, table.get("sandbox"), f"tools.{name}", fail)
        key = (tuple(sorted(sandbox.items())) if sandbox is not None else None,)
        groups.setdefault(key, []).append((name, program, shell, table.get("timeout_ms")))

    binary = binary_path or find_executor()
    tools: dict[str, ExecutorTool] = {}
    bridges: list[ExecutorBridge] = []
    for (sandbox_items,), members in groups.items():
        policy = _sandbox_policy(dict(sandbox_items), fail) if sandbox_items is not None else None
        config = ExecutorConfig(
            allowed_tools=tuple(sorted({program for _, program, _, _ in members})),
            binary_path=binary,
            cwd=str(cwd),
            sandbox=policy,
            **_ints(
                data,
                ("timeout_ms", "max_output_bytes"),
                fail,
                rename={"timeout_ms": "default_timeout_ms"},
            ),
        )
        try:
            bridge = ExecutorBridge(config)
        except ExecutorError as e:
            raise fail(str(e)) from e
        if policy is not None:
            _refuse_self_edit(path, bridge, fail)
        bridges.append(bridge)
        for name, program, shell, timeout_ms in members:
            tools[name] = ExecutorTool(
                name,
                program,
                bridge,
                arg_key=None if shell else "args",
                timeout_ms=timeout_ms,
                rules=rules,
            )
    return ExecPolicy(tools=tools, rules=rules, bridges=bridges, path=path)


def _known(table: dict, allowed: set[str], where: str, fail) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise fail(
            f"unknown key(s) in {where}: {', '.join(unknown)} (known: {', '.join(sorted(allowed))})"
        )


def _resolve_dir(base: Path, value: Any, fail) -> Path:
    if not isinstance(value, str):
        raise fail("cwd must be a string")
    d = (base / Path(value).expanduser()).resolve()
    if not d.is_dir():
        raise fail(f"cwd {value!r} is not a directory ({d})")
    return d


def _ints(data: dict, keys: tuple[str, ...], fail, rename: dict[str, str]) -> dict[str, int]:
    out = {}
    for k in keys:
        if k in data:
            if not isinstance(data[k], int) or isinstance(data[k], bool) or data[k] <= 0:
                raise fail(f"{k} must be a positive integer")
            out[rename.get(k, k)] = data[k]
    return out


def _merge_sandbox(base: dict | bool, override: Any, where: str, fail) -> dict | None:
    if override is False or (base is False and override is None):
        return None
    if override is not None and not isinstance(override, dict):
        raise fail(f"{where}.sandbox must be a table, or false")
    merged = {**(base or {}), **(override or {})}
    _known(merged, _SANDBOX, f"{where}.sandbox", fail)
    # Lists become tuples: hashable, so tools can be grouped by sandbox.
    return {k: tuple(v) if isinstance(v, list) else v for k, v in merged.items()}


def _sandbox_policy(values: dict, fail) -> SandboxPolicy:
    try:
        return SandboxPolicy(**values)
    except TypeError as e:
        raise fail(f"sandbox: {e}") from e


def _rules(items: Any, fail) -> list[Rule]:
    if not isinstance(items, list):
        raise fail("rule must be an array of tables ([[rule]])")
    rules = []
    for i, item in enumerate(items):
        where = f"rule #{i + 1}"
        if not isinstance(item, dict):
            raise fail(f"{where} must be a table")
        _known(item, _RULE, where, fail)
        pattern = item.get("pattern")
        if not isinstance(pattern, list) or not pattern:
            raise fail(f"{where}: pattern must be a non-empty list of words")
        words = tuple(tuple(w) if isinstance(w, list) else w for w in pattern)
        try:
            rule = Rule(words, item.get("decision", ""), str(item.get("reason", "")))
        except ValueError as e:
            raise fail(f"{where}: {e}") from e
        for argv in _examples(item, "match", where, fail):
            if not rule.matches(argv):
                raise fail(f"{where} ({rule.describe()}) should match {argv} but doesn't")
        for argv in _examples(item, "not_match", where, fail):
            if rule.matches(argv):
                raise fail(f"{where} ({rule.describe()}) matches {argv} but shouldn't")
        rules.append(rule)
    return rules


def _examples(item: dict, key: str, where: str, fail) -> list[list[str]]:
    examples = item.get(key, [])
    if not isinstance(examples, list) or not all(
        isinstance(e, list) and e and all(isinstance(w, str) for w in e) for e in examples
    ):
        raise fail(f"{where}: {key} must be a list of commands, each a list of words")
    return examples


def _refuse_self_edit(path: Path, bridge: ExecutorBridge, fail) -> None:
    sandbox = bridge.sandbox_paths()
    for w in sandbox["write"]:
        if path == Path(w) or Path(w) in path.parents:
            raise fail(
                f"the policy file is inside a sandbox write path ({w}): the agent could "
                "rewrite its own policy. Keep it outside the project, or narrow `write`."
            )
