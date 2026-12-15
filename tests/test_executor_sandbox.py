"""
OS sandbox for the native executor (SandboxPolicy).

Unit tests use fake binaries. The integration tests run the real ah-executor and try to
get out: read or write outside the policy, follow a symlink out, reach the network, outlive
the call, burn CPU. They skip without a sandbox-capable binary (AH_EXECUTOR_BIN or
ah-executor on PATH) unless AH_REQUIRE_SANDBOX=1, which CI sets so they can't silently skip.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from harness.executor_bridge import (
    ExecutorBridge,
    ExecutorConfig,
    ExecutorError,
    SandboxPolicy,
    find_executor,
)

# ── Unit: policy and probe ───────────────────────────────────────────────────────────


def _fake(tmp_path: Path, caps: str, result: dict | None = None) -> str:
    """A stand-in binary: prints `caps` for --capabilities, else `result` (and records the
    request it got)."""
    p = tmp_path / "fake-executor"
    reply = json.dumps(
        result
        or {
            "success": True,
            "stdout": "",
            "stderr": "",
            "exit_code": 0,
            "duration_ms": 0,
            "error": None,
            "sandbox": "seatbelt",
        }
    )
    p.write_text(
        "#!/bin/sh\n"
        f"if [ \"$1\" = --capabilities ]; then printf '%s\\n' '{caps}'; exit 0; fi\n"
        f"cat > '{tmp_path}/request.json'\n"
        f"printf '%s\\n' '{reply}'\n"
    )
    p.chmod(0o755)
    return str(p)


CAPS_OK = json.dumps({"version": "0.1.0", "sandbox": "seatbelt", "landlock_abi": None})


def test_relative_paths_resolve_against_cwd(tmp_path: Path):
    (tmp_path / "proj").mkdir()
    policy = SandboxPolicy(write=("proj",), read=(), system_paths=False).resolve(
        str(tmp_path), None
    )
    assert policy["write"] == [os.path.realpath(tmp_path / "proj")]
    assert policy["read"] == []
    assert policy["network"] is False


def test_missing_path_is_an_error(tmp_path: Path):
    with pytest.raises(ExecutorError, match="does not exist"):
        SandboxPolicy(write=("nope",)).resolve(str(tmp_path), None)


def test_write_to_root_is_refused(tmp_path: Path):
    with pytest.raises(ExecutorError, match="confine nothing"):
        SandboxPolicy(write=("/",)).resolve(str(tmp_path), None)


def test_old_executor_is_refused_before_anything_runs(tmp_path: Path):
    # A pre-0.1.0 binary reads stdin on --capabilities and prints a request error.
    old = tmp_path / "old"
    old.write_text(
        '#!/bin/sh\nprintf \'%s\\n\' \'{"success":false,"error":"invalid request JSON"}\'\n'
    )
    old.chmod(0o755)
    with pytest.raises(ExecutorError, match="can't sandbox"):
        ExecutorBridge(
            ExecutorConfig(
                allowed_tools=("shell",),
                binary_path=str(old),
                sandbox=SandboxPolicy(),
            )
        )


def test_platform_without_a_sandbox_is_refused(tmp_path: Path):
    caps = json.dumps({"version": "0.1.0", "sandbox": "none", "landlock_abi": None})
    with pytest.raises(ExecutorError, match="no OS sandbox"):
        ExecutorBridge(
            ExecutorConfig(
                allowed_tools=("shell",),
                binary_path=_fake(tmp_path, caps),
                sandbox=SandboxPolicy(),
            )
        )


def _landlock(tmp_path: Path, abi: int, seccomp: bool | None, policy: SandboxPolicy):
    caps = {"version": "0.1.1", "sandbox": "landlock", "landlock_abi": abi}
    if seccomp is not None:
        caps["seccomp"] = seccomp
    else:
        caps["version"] = "0.1.0"
    return ExecutorBridge(
        ExecutorConfig(
            allowed_tools=("shell",),
            binary_path=_fake(tmp_path, json.dumps(caps)),
            cwd=str(tmp_path),
            sandbox=policy,
        )
    )


def test_file_rules_need_landlock_abi_3(tmp_path: Path):
    with pytest.raises(ExecutorError, match="needs 3"):
        _landlock(tmp_path, 2, True, SandboxPolicy())
    _landlock(tmp_path, 2, True, SandboxPolicy(best_effort=True))
    # ABI 3 is enough: the seccomp filter blocks network, not Landlock's TCP rules (ABI 4),
    # and the newer extras (ioctl 5, scoping 6) are applied when present.
    _landlock(tmp_path, 3, True, SandboxPolicy())


@pytest.mark.parametrize("seccomp", [None, False])
def test_network_off_needs_the_seccomp_filter(tmp_path: Path, seccomp):
    # Landlock alone leaves UDP open: an executor without the filter (0.1.0, or an
    # architecture it isn't built for) can't do network off.
    with pytest.raises(ExecutorError, match="UDP open"):
        _landlock(tmp_path, 6, seccomp, SandboxPolicy())
    for policy in (SandboxPolicy(network=True), SandboxPolicy(best_effort=True)):
        _landlock(tmp_path, 6, seccomp, policy)


def test_docker_backend_takes_no_sandbox():
    with pytest.raises(ExecutorError, match="native backend"):
        ExecutorBridge(
            ExecutorConfig(
                allowed_tools=("shell",),
                backend="docker",
                sandbox=SandboxPolicy(),
            )
        )


async def test_request_carries_policy_and_cwd(tmp_path: Path):
    bridge = ExecutorBridge(
        ExecutorConfig(
            allowed_tools=("shell",),
            binary_path=_fake(tmp_path, CAPS_OK),
            cwd=str(tmp_path),
            sandbox=SandboxPolicy(cpu_seconds=5),
        )
    )
    await bridge.execute("shell", {"cmd": "true"})
    sent = json.loads((tmp_path / "request.json").read_text())
    assert sent["cwd"] == str(tmp_path)
    assert sent["sandbox"]["write"] == [os.path.realpath(tmp_path)]
    assert sent["sandbox"]["cpu_seconds"] == 5
    assert "memory_mb" not in sent["sandbox"]
    assert os.path.isdir(sent["sandbox"]["tmp"])


async def test_unconfined_run_is_an_error_when_a_sandbox_was_asked_for(tmp_path: Path):
    ran_bare = {
        "success": True,
        "stdout": "",
        "stderr": "",
        "exit_code": 0,
        "duration_ms": 0,
        "error": None,
        "sandbox": "none",
    }
    bridge = ExecutorBridge(
        ExecutorConfig(
            allowed_tools=("shell",),
            binary_path=_fake(tmp_path, CAPS_OK, ran_bare),
            cwd=str(tmp_path),
            sandbox=SandboxPolicy(),
        )
    )
    with pytest.raises(ExecutorError, match="without one"):
        await bridge.execute("shell", {"cmd": "true"})


# ── Integration: the real binary ─────────────────────────────────────────────────────

BIN = os.environ.get("AH_EXECUTOR_BIN") or find_executor()


def _capable() -> bool:
    if not BIN:
        return False
    try:
        out = subprocess.run(
            [BIN, "--capabilities"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=10,
            check=False,
        )
        caps = json.loads(out.stdout)
        return caps.get("sandbox") not in (None, "none") and (
            caps["sandbox"] != "landlock"
            or ((caps.get("landlock_abi") or 0) >= 3 and bool(caps.get("seccomp")))
        )
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return False


CAPABLE = _capable()
if os.environ.get("AH_REQUIRE_SANDBOX") == "1" and not CAPABLE:
    raise RuntimeError(f"AH_REQUIRE_SANDBOX=1 but no sandbox-capable executor ({BIN!r})")

real = pytest.mark.skipif(not CAPABLE, reason="no sandbox-capable ah-executor")
MAC = sys.platform == "darwin"


@pytest.fixture
def box(tmp_path: Path):
    """A work folder the tool may write, and a folder next to it holding a secret."""
    work, outside = tmp_path / "work", tmp_path / "outside"
    work.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("secret")
    return work, outside


def _bridge(work: Path, **policy) -> ExecutorBridge:
    return ExecutorBridge(
        ExecutorConfig(
            allowed_tools=("shell",),
            binary_path=BIN,
            cwd=str(work),
            default_timeout_ms=10_000,
            sandbox=SandboxPolicy(**policy),
        )
    )


async def sh(bridge: ExecutorBridge, cmd: str, timeout_ms: int | None = None) -> dict:
    return await bridge.execute("shell", {"cmd": cmd}, timeout_ms=timeout_ms)


@real
async def test_writes_inside_and_reports_the_sandbox(box):
    work, _ = box
    r = await sh(_bridge(work), "echo hi > f && cat f && mktemp")
    assert r["success"], r
    assert r["stdout"].startswith("hi\n")
    assert r["sandbox"].startswith("seatbelt" if MAC else "landlock(abi=")
    assert (work / "f").read_text() == "hi\n"


@real
@pytest.mark.parametrize(
    "cmd",
    [
        "cat {o}/secret.txt",
        "cat ../outside/secret.txt",
        "ls {o}",
        "ln -s {o} link && cat link/secret.txt",
        "cat ~/.ssh/known_hosts ~/.bashrc ~/.zshrc",
    ],
)
async def test_cannot_read_outside(box, cmd):
    work, outside = box
    r = await sh(_bridge(work), cmd.format(o=outside))
    assert not r["success"], r
    assert "secret" not in r["stdout"]


@real
@pytest.mark.parametrize(
    "cmd",
    [
        "echo x > {o}/new",
        "echo x > ../outside/new",
        "rm {o}/secret.txt",
        "ln -s {o} link && echo x > link/new",
        "mv {o}/secret.txt .",
    ],
)
async def test_cannot_write_outside(box, cmd):
    work, outside = box
    await sh(_bridge(work), cmd.format(o=outside))
    assert sorted(p.name for p in outside.iterdir()) == ["secret.txt"]
    assert (outside / "secret.txt").read_text() == "secret"


@real
async def test_a_path_cannot_rewrite_the_profile(tmp_path: Path):
    # A Seatbelt profile built by pasting paths in would let this one grant everything.
    work = tmp_path / 'we"ird) (allow file-read*) ("x'
    work.mkdir()
    (tmp_path / "secret.txt").write_text("secret")
    bridge = _bridge(work)
    assert (await sh(bridge, "echo ok > f && cat f"))["stdout"] == "ok\n"
    r = await sh(bridge, f"cat '{tmp_path}/secret.txt'")
    assert not r["success"] and "secret" not in r["stdout"]


@real
async def test_only_path_and_tmpdir_reach_the_tool(box, monkeypatch):
    work, _ = box
    monkeypatch.setenv("AH_TEST_SECRET", "hunter2")
    r = await sh(_bridge(work), "env")
    assert "hunter2" not in r["stdout"]
    names = {line.split("=", 1)[0] for line in r["stdout"].splitlines() if "=" in line}
    assert {"PATH", "TMPDIR"} <= names
    assert "HOME" not in names


async def _listener():
    hits = []

    async def handle(reader, writer):
        hits.append(1)
        writer.write(b"HTTP/1.0 200 OK\r\nContent-Length: 2\r\n\r\nok")
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1], hits


@real
@pytest.mark.parametrize("network", [False, True])
async def test_network_follows_the_policy(box, network):
    work, _ = box
    server, port, hits = await _listener()
    async with server:
        r = await sh(_bridge(work, network=network), f"curl -s -m 3 http://127.0.0.1:{port}/")
    assert (r["stdout"] == "ok") is network, r
    assert bool(hits) is network


@real
@pytest.mark.parametrize("network", [False, True])
async def test_udp_follows_the_policy(box, network):
    # Landlock's network rules cover TCP only; on Linux the seccomp filter blocks UDP.
    work, _ = box
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(2)
    port = rx.getsockname()[1]
    with rx:
        r = await sh(
            _bridge(work, network=network),
            f"bash -c 'echo hi > /dev/udp/127.0.0.1/{port}'",
        )
        try:
            got = rx.recv(16)
        except TimeoutError:
            got = b""
    assert (got == b"hi\n") is network, r
    assert r["success"] is network, r


@real
@pytest.mark.skipif(MAC, reason="Landlock negotiation is Linux")
async def test_label_names_what_the_kernel_left_out(box):
    work, _ = box
    r = await sh(_bridge(work), "true")
    abi = int(r["sandbox"].split("abi=")[1].split(",")[0].split(")")[0])
    assert r["sandbox"].endswith("+seccomp"), r
    assert ("no scope" in r["sandbox"]) is (abi < 6), r
    assert ("no ioctl-dev" in r["sandbox"]) is (abi < 5), r
    r = await sh(_bridge(work, network=True), "true")
    assert "seccomp" not in r["sandbox"], r


@real
@pytest.mark.skipif(MAC, reason="Landlock scoping is Linux")
async def test_cannot_signal_processes_outside_on_abi_6(box):
    work, _ = box
    r = await sh(_bridge(work), "true")
    if "no scope" in r["sandbox"]:
        pytest.skip(f"kernel lacks Landlock ABI 6: {r['sandbox']}")
    victim = subprocess.Popen(["sleep", "30"])
    try:
        r = await sh(_bridge(work), f"kill -TERM {victim.pid}")
        assert not r["success"], r
        assert victim.poll() is None
    finally:
        victim.kill()
        victim.wait()


@real
async def test_timeout_kills_everything_the_tool_started(box):
    work, _ = box
    r = await sh(_bridge(work), "(sleep 1; touch late) & sleep 30", timeout_ms=300)
    assert "timeout" in r["error"]
    time.sleep(1.5)
    assert not (work / "late").exists()


@real
async def test_nothing_outlives_a_finished_call(box):
    work, _ = box
    r = await sh(_bridge(work), "(sleep 1; touch late) >/dev/null 2>&1 &")
    assert r["success"], r
    time.sleep(1.5)
    assert not (work / "late").exists()


@real
async def test_cpu_limit(box):
    work, _ = box
    start = time.monotonic()
    r = await sh(_bridge(work, cpu_seconds=1), "while :; do :; done")
    assert not r["success"] and r["exit_code"] != 0
    assert time.monotonic() - start < 8


@real
@pytest.mark.skipif(not MAC, reason="macOS does not enforce RLIMIT_AS")
async def test_memory_limit_is_refused_on_macos_unless_best_effort(box):
    work, _ = box
    r = await sh(_bridge(work, memory_mb=256), "true")
    assert not r["success"] and "memory_mb is not enforced" in r["error"]
    r = await sh(_bridge(work, memory_mb=256, best_effort=True), "true")
    assert r["success"] and r["sandbox"] == "seatbelt(no memory limit)"


@real
@pytest.mark.skipif(MAC, reason="Linux enforces RLIMIT_AS")
async def test_memory_limit_on_linux(box):
    work, _ = box
    big = "x=$(head -c 300000000 /dev/zero | tr '\\0' a); echo ${#x}"
    assert (await sh(_bridge(work), big))["success"]
    assert not (await sh(_bridge(work, memory_mb=64), big))["success"]


# ── Integration: fixes that apply without a sandbox too ──────────────────────────────

plain = pytest.mark.skipif(not BIN, reason="ah-executor not found")


@plain
async def test_timeout_kills_the_tool_without_a_sandbox(tmp_path: Path):
    # Before 0.1.0 the executor gave up waiting but the tool kept running.
    bridge = ExecutorBridge(
        ExecutorConfig(allowed_tools=("shell",), binary_path=BIN, cwd=str(tmp_path))
    )
    # An absolute path: a pre-0.1.0 binary ignores cwd and would touch it in ours.
    r = await sh(bridge, f"sleep 1; touch '{tmp_path}/late'", timeout_ms=300)
    if "sandbox" not in r:
        pytest.skip("pre-0.1.0 executor")
    assert "timeout" in r["error"]
    time.sleep(1.5)
    assert not (tmp_path / "late").exists()


@plain
async def test_output_cap_holds_while_reading(tmp_path: Path):
    bridge = ExecutorBridge(
        ExecutorConfig(
            allowed_tools=("shell",),
            binary_path=BIN,
            max_output_bytes=1000,
        )
    )
    r = await sh(bridge, "head -c 5000000 /dev/zero | tr '\\0' x")
    assert r["stdout"] == "x" * 1000 + "…[truncated 4999000 bytes]"


@real
@pytest.mark.skipif(MAC, reason="/proc is Linux")
@pytest.mark.parametrize("extra_read", [(), ("/proc",)])
async def test_cannot_read_another_processes_memory(box, extra_read):
    # The agent's environment holds API keys. /proc isn't readable by default; even when a
    # policy adds it, Landlock refuses ptrace-level access (environ, mem) to processes
    # outside the sandbox.
    work, _ = box
    victim = subprocess.Popen(["sleep", "30"], env={**os.environ, "AH_FAKE_KEY": "sk-canary-123"})
    try:
        bridge = _bridge(work, read=extra_read)
        pid = victim.pid
        r = await sh(bridge, f"cat /proc/{pid}/environ; head -c 64 /proc/{pid}/mem")
        assert "sk-canary" not in r["stdout"], r
        r = await sh(bridge, f"cat /proc/{os.getpid()}/environ")
        assert "PATH=" not in r["stdout"], r
    finally:
        victim.kill()
