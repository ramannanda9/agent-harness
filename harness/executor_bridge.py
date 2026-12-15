"""
Controlled subprocess execution for agent tools.

Two backends are supported:

  backend="none"  (default)
    Spawns the `ah-executor` binary as a one-shot subprocess per tool call.
    Enforces an allowlist, wall-clock timeout, and output size cap. Provides
    process-level isolation only — no syscall filtering, no filesystem or
    network namespacing.

    Install:  cargo install --path executor
    The binary is then on PATH as `ah-executor` and auto-discovered.

  backend="none" with sandbox=SandboxPolicy(...)
    The same binary, with the tool confined by the OS: Seatbelt on macOS, Landlock
    on Linux (kernel 6.7+ to also block TCP), plus CPU / memory rlimits. Paths it
    may read, paths it may write, network on or off. Fails closed: if the policy
    can't be enforced (old binary, old kernel, unsupported OS), nothing runs.

  backend="docker"
    Runs each tool call inside a fresh Docker container with configurable
    memory, CPU, network, and read-only filesystem constraints. This is
    real OS-level isolation. Requires Docker daemon on the host.
    The `ah-executor` binary is not used in this mode.

Wire-up example (native — binary auto-discovered from PATH):
    bridge = ExecutorBridge(ExecutorConfig(allowed_tools=("shell", "curl")))
    tools = {"shell": ExecutorTool("shell", "shell", bridge)}

Wire-up example (sandboxed: read the system, write only the project folder, no network):
    bridge = ExecutorBridge(ExecutorConfig(
        allowed_tools=("shell",),
        cwd="/path/to/project",
        sandbox=SandboxPolicy(write=(".",)),
    ))

Wire-up example (docker):
    bridge = ExecutorBridge(ExecutorConfig(
        allowed_tools=("kubectl",),
        backend="docker",
        docker_image="bitnami/kubectl:latest",
        docker_network="none",
    ))
    tools = {"kubectl": ExecutorTool("kubectl", "kubectl", bridge, arg_key="args")}
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from harness.command_rules import CommandRules, Decision

logger = logging.getLogger(__name__)

EXECUTOR_BINARY = "ah-executor"


def find_executor() -> str:
    """Return the path to the ah-executor binary, or empty string if not found."""
    return shutil.which(EXECUTOR_BINARY) or ""


class ExecutorError(RuntimeError):
    """Raised when the executor itself cannot run (binary missing, decode error, etc.)."""


# Read (and execute) access every sandboxed tool gets: the system's programs, libraries and
# settings. Paths that don't exist on this machine are skipped.
SYSTEM_READ_PATHS: dict[str, tuple[str, ...]] = {
    "darwin": (
        "/bin",
        "/sbin",
        "/usr",
        "/System",
        "/Library",
        "/private/etc",
        "/private/var/select",
        "/opt/homebrew",
    ),
    # /run/systemd/resolve: where /etc/resolv.conf points on systemd distros (DNS).
    "linux": ("/bin", "/sbin", "/usr", "/lib", "/lib32", "/lib64", "/etc", "/run/systemd/resolve"),
}

MIN_SANDBOX_EXECUTOR = (0, 1, 0)


@dataclass(frozen=True)
class SandboxPolicy:
    """
    What a tool run by the native executor may touch. Relative paths are resolved
    against ``ExecutorConfig.cwd`` (or the current directory).

    read:        extra paths it may read and execute (the system's are added unless
                 ``system_paths=False``)
    write:       paths it may read, write, create and delete in
    network:     allow network access. On Linux, off blocks TCP connect/bind
                 (Landlock); UDP is not covered.
    cpu_seconds: CPU time per process (RLIMIT_CPU)
    memory_mb:   address space per process (RLIMIT_AS); Linux only, refused on macOS
                 unless best_effort
    tmp:         give the tool a private writable TMPDIR (one per bridge)
    best_effort: run with what this OS / kernel can enforce, and say what applied in the
                 result's ``sandbox`` field. A policy nothing can enforce is refused even so.
    """

    read: tuple[str, ...] = ()
    write: tuple[str, ...] = (".",)
    network: bool = False
    cpu_seconds: int | None = None
    memory_mb: int | None = None
    tmp: bool = True
    system_paths: bool = True
    best_effort: bool = False

    def resolve(self, cwd: str, tmpdir: str | None) -> dict:
        """The policy as the executor takes it: absolute, real paths."""

        def absolute(paths: tuple[str, ...]) -> list[str]:
            out = []
            for p in paths:
                full = os.path.realpath(os.path.join(cwd, os.path.expanduser(p)))
                if not os.path.exists(full):
                    raise ExecutorError(f"sandbox path does not exist: {p!r} ({full})")
                out.append(full)
            return out

        system = SYSTEM_READ_PATHS.get(sys.platform, ()) if self.system_paths else ()
        read = [os.path.realpath(p) for p in system if os.path.exists(p)] + absolute(self.read)
        write = absolute(self.write)
        if "/" in write:
            raise ExecutorError("sandbox write access to / would confine nothing")
        policy = {
            k: v
            for k, v in asdict(self).items()
            if k in ("network", "cpu_seconds", "memory_mb", "best_effort") and v is not None
        }
        policy.update(read=read, write=write)
        if tmpdir:
            policy["tmp"] = os.path.realpath(tmpdir)
        return policy


@dataclass
class ExecutorConfig:
    allowed_tools: tuple[str, ...]
    # --- native backend ---
    # Defaults to auto-discovery via shutil.which("ah-executor").
    # Override only when the binary is not on PATH.
    binary_path: str = field(default_factory=find_executor)
    max_output_bytes: int = 1_000_000
    default_timeout_ms: int = 30_000
    # Python-side guard against the binary hanging past its own tokio timeout.
    outer_timeout_grace_seconds: float = 5.0
    extra_env: dict[str, str] = field(default_factory=dict)
    # Working directory for tools; the agent process's when None.
    cwd: str | None = None
    # OS sandbox for each tool (native backend). None: no confinement beyond the above.
    sandbox: SandboxPolicy | None = None
    # --- docker backend ---
    backend: Literal["none", "docker"] = "none"
    docker_image: str = "alpine:3.20"
    docker_memory: str = "256m"
    docker_cpus: str = "1.0"
    docker_network: str = "none"
    docker_read_only: bool = True


class ExecutorBridge:
    """
    Routes tool calls to either the native Rust executor or a Docker container.
    Enforces the allowlist before any subprocess is spawned.
    """

    def __init__(self, config: ExecutorConfig) -> None:
        if not config.allowed_tools:
            raise ExecutorError("ExecutorBridge requires a non-empty allowed_tools list")
        if config.backend == "none":
            if not os.path.isfile(config.binary_path):
                raise ExecutorError(
                    f"ah-executor binary not found (looked at: {config.binary_path!r}). "
                    "Install it: cargo install --path executor"
                )
        self._config = config
        self._sandbox: dict | None = None
        if config.sandbox is not None:
            if config.backend != "none":
                raise ExecutorError(
                    "sandbox applies to the native backend (docker isolates already)"
                )
            self._sandbox = _prepare_sandbox(config)

    def sandbox_paths(self) -> dict[str, list[str]]:
        """The resolved paths the sandbox lets tools read and write (empty without one)."""
        sb = self._sandbox or {}
        return {"read": list(sb.get("read", [])), "write": list(sb.get("write", []))}

    async def execute(
        self,
        tool: str,
        args: Any,
        timeout_ms: int | None = None,
    ) -> dict:
        if tool not in self._config.allowed_tools:
            return {
                "success": False,
                "stdout": "",
                "stderr": "",
                "exit_code": None,
                "duration_ms": 0,
                "error": f"tool '{tool}' not in executor allowlist",
            }
        if self._config.backend == "docker":
            return await self._execute_docker(tool, args, timeout_ms)
        return await self._execute_native(tool, args, timeout_ms)

    # ── Native (Rust executor) ────────────────────────────────────────────────

    async def _execute_native(self, tool: str, args: Any, timeout_ms: int | None) -> dict:
        cfg = self._config
        request = json.dumps(
            {
                "tool": tool,
                "args": args,
                "timeout_ms": timeout_ms or cfg.default_timeout_ms,
                **({"cwd": cfg.cwd} if cfg.cwd else {}),
                **({"sandbox": self._sandbox} if self._sandbox else {}),
            }
        )

        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "EXECUTOR_ALLOW": ",".join(cfg.allowed_tools),
            "EXECUTOR_MAX_OUTPUT_BYTES": str(cfg.max_output_bytes),
            **cfg.extra_env,
        }

        proc = await asyncio.create_subprocess_exec(
            cfg.binary_path,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )

        outer_timeout = (
            timeout_ms or cfg.default_timeout_ms
        ) / 1000.0 + cfg.outer_timeout_grace_seconds
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(input=(request + "\n").encode("utf-8")),
                timeout=outer_timeout,
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return {
                "success": False,
                "stdout": "",
                "stderr": "",
                "exit_code": None,
                "duration_ms": 0,
                "error": f"executor hung past outer timeout ({outer_timeout:.1f}s)",
            }

        if not stdout:
            err = stderr.decode("utf-8", errors="replace") if stderr else ""
            raise ExecutorError(
                f"executor produced no stdout; stderr={err!r}; exit={proc.returncode}"
            )
        try:
            result = json.loads(stdout.decode("utf-8"))
        except json.JSONDecodeError as e:
            raise ExecutorError(
                f"could not decode executor response: {e}; raw={stdout[:500]!r}"
            ) from e
        if (
            self._sandbox
            and result.get("exit_code") is not None
            and result.get("sandbox", "none") == "none"
        ):
            # The probe at startup should make this impossible (the binary was swapped?).
            raise ExecutorError("a sandbox was asked for but the executor ran the tool without one")
        return result

    # ── Docker backend ────────────────────────────────────────────────────────

    async def _execute_docker(self, tool: str, args: Any, timeout_ms: int | None) -> dict:
        cfg = self._config
        timeout_sec = (timeout_ms or cfg.default_timeout_ms) / 1000.0

        # Named, so a timeout can stop the container: killing the `docker run` client
        # leaves the container running.
        name = f"ah-exec-{uuid.uuid4().hex[:12]}"
        docker_cmd = [
            "docker",
            "run",
            "--rm",
            "--name",
            name,
            "--network",
            cfg.docker_network,
            "--memory",
            cfg.docker_memory,
            "--cpus",
            cfg.docker_cpus,
        ]
        if cfg.docker_read_only:
            docker_cmd.append("--read-only")
        docker_cmd.append(cfg.docker_image)

        if tool == "shell":
            cmd_str = args.get("cmd", "") if isinstance(args, dict) else str(args)
            docker_cmd.extend(["sh", "-c", cmd_str])
        else:
            tool_args = args if isinstance(args, list) else []
            docker_cmd.extend([tool, *tool_args])

        start = time.monotonic()
        try:
            proc = await asyncio.create_subprocess_exec(
                *docker_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except Exception as e:
            return {
                "success": False,
                "stdout": "",
                "stderr": "",
                "exit_code": None,
                "duration_ms": int((time.monotonic() - start) * 1000),
                "error": f"docker spawn error: {e}",
            }

        outer_timeout = timeout_sec + cfg.outer_timeout_grace_seconds
        reads = asyncio.gather(
            _read_capped(proc.stdout, cfg.max_output_bytes),
            _read_capped(proc.stderr, cfg.max_output_bytes),
        )
        try:
            stdout, stderr = await asyncio.wait_for(reads, timeout=outer_timeout)
            await asyncio.wait_for(proc.wait(), timeout=outer_timeout)
        except asyncio.TimeoutError:
            reads.cancel()
            proc.kill()
            await proc.wait()
            await _docker_kill(name)
            return {
                "success": False,
                "stdout": "",
                "stderr": "",
                "exit_code": None,
                "duration_ms": int((time.monotonic() - start) * 1000),
                "error": f"docker execution timed out ({outer_timeout:.1f}s)",
            }

        duration_ms = int((time.monotonic() - start) * 1000)
        return {
            "success": proc.returncode == 0,
            "stdout": stdout,
            "stderr": stderr,
            "exit_code": proc.returncode,
            "duration_ms": duration_ms,
            "error": None,
        }


async def _docker_kill(name: str) -> None:
    try:
        killer = await asyncio.create_subprocess_exec(
            "docker",
            "kill",
            name,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await asyncio.wait_for(killer.wait(), timeout=10)
    except (OSError, asyncio.TimeoutError):
        logger.warning("could not stop timed-out container %s", name)


async def _read_capped(stream: asyncio.StreamReader | None, max_bytes: int) -> str:
    """Read to EOF keeping at most ``max_bytes``; the rest is drained and counted, never
    held, so a tool printing gigabytes costs ``max_bytes`` here."""
    if stream is None:
        return ""
    kept = bytearray()
    total = 0
    while chunk := await stream.read(65536):
        total += len(chunk)
        room = max_bytes - len(kept)
        if room > 0:
            kept += chunk[:room]
    if total <= max_bytes:
        return kept.decode("utf-8", errors="replace")
    return f"{kept.decode('utf-8', errors='ignore')}…[truncated {total - max_bytes} bytes]"


class ExecutorTool:
    """
    Adapter implementing the in-process Tool interface (.name + async .execute).

    Args mapping:
      - For positional-arg tools (kubectl, curl, git): the LLM produces
        {"args": ["get", "pods"]}; set arg_key="args" to unwrap the list.
      - For dict-arg tools (shell expects {"cmd": "..."}): leave arg_key=None
        and the kwargs dict is forwarded as-is.

    With ``rules`` (harness.command_rules.CommandRules), each call is decided from its
    words: ``deny`` is refused here, before anything runs; ``ask`` and ``allow`` are
    returned by :meth:`decide`, which the agent's approval gate consults, so ``ask``
    prompts a human even when the tool isn't in ``hitl_tools``.
    """

    def __init__(
        self,
        name: str,
        executor_tool: str,
        bridge: ExecutorBridge,
        *,
        arg_key: str | None = None,
        timeout_ms: int | None = None,
        rules: CommandRules | None = None,
    ) -> None:
        self.name = name
        self._executor_tool = executor_tool
        self._bridge = bridge
        self._arg_key = arg_key
        self._timeout_ms = timeout_ms
        self.rules = rules

    def _payload(self, kwargs: dict[str, Any]) -> Any:
        return kwargs.get(self._arg_key, []) if self._arg_key is not None else kwargs

    def decide(self, args: dict[str, Any]) -> tuple[Decision, str] | None:
        """allow / ask / deny for this call, and why; None without rules."""
        if self.rules is None:
            return None
        payload = self._payload(args)
        if self._executor_tool == "shell":
            cmd = payload.get("cmd", "") if isinstance(payload, dict) else str(payload)
            return self.rules.decide_shell(str(cmd))
        if not isinstance(payload, list) or not all(isinstance(a, str) for a in payload):
            return "deny", "arguments must be a list of strings"
        return self.rules.decide_argv([self._executor_tool, *payload])

    async def execute(self, **kwargs: Any) -> dict:
        decided = self.decide(kwargs)
        if decided is not None and decided[0] == "deny":
            return {
                "success": False,
                "stdout": "",
                "stderr": "",
                "exit_code": None,
                "duration_ms": 0,
                "error": f"denied by policy: {decided[1]}",
            }
        return await self._bridge.execute(
            tool=self._executor_tool,
            args=self._payload(kwargs),
            timeout_ms=self._timeout_ms,
        )


def _prepare_sandbox(config: ExecutorConfig) -> dict:
    """Check the binary and this machine can enforce the policy, before any tool runs: an
    executor older than 0.1.0 ignores the policy and would run tools unconfined."""
    policy = config.sandbox
    assert policy is not None
    try:
        probe = subprocess.run(
            [config.binary_path, "--capabilities"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=10,
            check=False,
        )
        caps = json.loads(probe.stdout)
        version = tuple(int(x) for x in caps["version"].split("."))
    except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, TypeError) as e:
        raise ExecutorError(
            f"ah-executor at {config.binary_path!r} can't sandbox (needs 0.1.0+): {e}. "
            "Reinstall: cargo install --path executor"
        ) from e
    if version < MIN_SANDBOX_EXECUTOR:
        raise ExecutorError(f"ah-executor {caps['version']} can't sandbox (needs 0.1.0+)")
    if caps.get("sandbox") in (None, "none"):
        raise ExecutorError(f"no OS sandbox on this platform ({sys.platform})")
    if caps["sandbox"] == "landlock":
        abi = caps.get("landlock_abi")
        if not abi:
            raise ExecutorError("Landlock is not available on this kernel")
        if not policy.best_effort:
            if abi < 3:
                raise ExecutorError(
                    f"Landlock ABI {abi} can't enforce the file rules (needs 3: kernel "
                    "6.2+); set best_effort to run with what it has"
                )
            # Landlock's network rules cover TCP only; the executor's seccomp filter
            # (0.1.1+, x86_64 / aarch64) blocks UDP and every other internet socket.
            if not policy.network and not caps.get("seccomp"):
                raise ExecutorError(
                    f"ah-executor {caps['version']} can't block all network on this "
                    "machine (needs 0.1.1+ on x86_64 or aarch64: Landlock alone leaves "
                    "UDP open); upgrade it, allow network, or set best_effort"
                )
    cwd = config.cwd or os.getcwd()
    tmpdir = tempfile.mkdtemp(prefix="ah-sandbox-") if policy.tmp else None
    return policy.resolve(cwd, tmpdir)
