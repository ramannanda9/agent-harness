// Tool executor for agent-harness.
//
// One-shot subprocess: reads a single JSON ToolRequest line on stdin,
// runs an allowlisted tool, and writes a single JSON ToolResult line to stdout.
// harness/executor_bridge.py invokes this binary per tool call.
//
// What this enforces:
//   - Tool allowlist (EXECUTOR_ALLOW env var, comma-separated).
//   - Wall-clock timeout per call (ToolRequest.timeout_ms). On timeout the tool's whole
//     process group is killed, not just the shell it started.
//   - Output size cap (EXECUTOR_MAX_OUTPUT_BYTES, default 1 MiB), applied while reading:
//     output past the cap is drained and counted, never held in memory.
//   - Subprocess isolation: a tool crash cannot reach the agent process.
//   - Scrubbed environment: only PATH is forwarded (plus TMPDIR when a sandbox gives one).
//
// With a `sandbox` policy in the request (see sandbox.rs), the tool is also confined by
// the OS: Seatbelt on macOS, Landlock on Linux, plus rlimits. If the policy can't be
// enforced, the call is refused, never run unconfined.
//
// `ah-executor --capabilities` prints what this binary and this machine support, so the
// harness can refuse before sending a request an older binary would run unconfined.

mod sandbox;

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;

const MAX_OUTPUT_DEFAULT: usize = 1_000_000;

#[derive(Deserialize)]
struct ToolRequest {
    tool: String,
    args: serde_json::Value,
    #[serde(default = "default_timeout")]
    timeout_ms: u64,
    /// Working directory for the tool; the executor's own when absent.
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    sandbox: Option<sandbox::Policy>,
}

fn default_timeout() -> u64 {
    30_000
}

#[derive(Serialize)]
struct ToolResult {
    success: bool,
    stdout: String,
    stderr: String,
    exit_code: Option<i32>,
    duration_ms: u64,
    error: Option<String>,
    /// What confined the tool: "none", "seatbelt", "landlock(abi=N)" ...
    sandbox: String,
}

struct CmdOutput {
    stdout: String,
    stderr: String,
    exit_code: Option<i32>,
}

// One thread: the executor forks, and with a sandbox it confines itself before spawning.
#[tokio::main(flavor = "current_thread")]
async fn main() {
    if std::env::args().nth(1).as_deref() == Some("--capabilities") {
        println!("{}", sandbox::capabilities());
        return;
    }

    let allow = read_allowlist();
    let max_output = std::env::var("EXECUTOR_MAX_OUTPUT_BYTES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(MAX_OUTPUT_DEFAULT);

    let mut input = String::new();
    if let Err(e) = std::io::stdin().read_line(&mut input) {
        emit_err(&format!("failed to read request: {e}"));
        return;
    }

    let req: ToolRequest = match serde_json::from_str(&input) {
        Ok(r) => r,
        Err(e) => {
            emit_err(&format!("invalid request JSON: {e}"));
            return;
        }
    };

    if !allow.contains(&req.tool) {
        emit_err(&format!(
            "tool '{}' not in EXECUTOR_ALLOW (allowed: {:?})",
            req.tool, allow
        ));
        return;
    }

    let result = execute_tool(req, max_output).await;
    println!("{}", serde_json::to_string(&result).unwrap());
}

fn read_allowlist() -> HashSet<String> {
    std::env::var("EXECUTOR_ALLOW")
        .unwrap_or_default()
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn failure(msg: String, duration_ms: u64, sandbox: &str) -> ToolResult {
    ToolResult {
        success: false,
        stdout: String::new(),
        stderr: String::new(),
        exit_code: None,
        duration_ms,
        error: Some(msg),
        sandbox: sandbox.to_string(),
    }
}

fn emit_err(msg: &str) {
    println!(
        "{}",
        serde_json::to_string(&failure(msg.to_string(), 0, "none")).unwrap()
    );
}

async fn execute_tool(req: ToolRequest, max_output: usize) -> ToolResult {
    let start = Instant::now();
    let ms = || start.elapsed().as_millis() as u64;

    let (program, args) = match tool_argv(&req.tool, &req.args) {
        Ok(argv) => argv,
        Err(e) => return failure(e, ms(), "none"),
    };

    // Confine (or refuse) before anything is spawned.
    let confined = match &req.sandbox {
        None => sandbox::Confined::none(program, args),
        Some(policy) => match sandbox::confine(policy, program, args) {
            Ok(c) => c,
            Err(e) => return failure(format!("sandbox refused: {e}"), ms(), "none"),
        },
    };

    let mut cmd = Command::new(&confined.program);
    cmd.args(&confined.args)
        .env_clear()
        .env(
            "PATH",
            std::env::var("PATH").unwrap_or_else(|_| "/usr/bin:/bin".into()),
        )
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        // Its own process group, so a timeout can kill everything the tool started.
        .process_group(0);
    if let Some(tmp) = &confined.tmpdir {
        cmd.env("TMPDIR", tmp);
    }
    if let Some(dir) = &req.cwd {
        cmd.current_dir(dir);
    }
    confined.limits.apply(&mut cmd);

    let label = confined.label.clone();
    match run(
        cmd,
        Duration::from_millis(req.timeout_ms),
        max_output,
        req.sandbox.is_some(),
    )
    .await
    {
        Ok(out) => ToolResult {
            success: out.exit_code == Some(0),
            stdout: out.stdout,
            stderr: out.stderr,
            exit_code: out.exit_code,
            duration_ms: ms(),
            error: None,
            sandbox: label,
        },
        Err(e) => failure(e, ms(), &label),
    }
}

fn tool_argv(tool: &str, args: &serde_json::Value) -> Result<(String, Vec<String>), String> {
    if tool == "shell" {
        let cmd = args
            .get("cmd")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "shell tool requires args.cmd (string)".to_string())?;
        return Ok(("sh".into(), vec!["-c".into(), cmd.into()]));
    }
    let argv: Vec<String> = serde_json::from_value(args.clone())
        .map_err(|e| format!("expected JSON array of strings for args: {e}"))?;
    Ok((tool.into(), argv))
}

/// Run to completion or deadline. The deadline covers the tool and its output: a
/// background process holding the pipes open counts against it too. On the deadline the
/// whole process group is killed. With a sandbox, whatever the tool left running is killed
/// as soon as it exits.
async fn run(
    mut cmd: Command,
    timeout: Duration,
    max_output: usize,
    reap_group: bool,
) -> Result<CmdOutput, String> {
    let mut child = cmd.spawn().map_err(|e| format!("spawn error: {e}"))?;
    let pgid = child.id().map(|p| p as i32);
    let out = tokio::spawn(read_capped(child.stdout.take(), max_output));
    let err = tokio::spawn(read_capped(child.stderr.take(), max_output));

    let deadline = tokio::time::Instant::now() + timeout;
    let finished = tokio::time::timeout_at(deadline, async {
        let status = child.wait().await;
        if reap_group {
            kill_group(pgid);
        }
        let (o, e) = (out.await, err.await);
        (status, o, e)
    })
    .await;

    match finished {
        Err(_) => {
            kill_group(pgid);
            let _ = child.wait().await;
            Err(format!("timeout after {}ms", timeout.as_millis()))
        }
        Ok((status, o, e)) => {
            let status = status.map_err(|e| format!("wait error: {e}"))?;
            Ok(CmdOutput {
                stdout: o.unwrap_or_default(),
                stderr: e.unwrap_or_default(),
                exit_code: status.code(),
            })
        }
    }
}

fn kill_group(pgid: Option<i32>) {
    if let Some(pgid) = pgid {
        // SAFETY: plain syscall; ESRCH (group already gone) is fine.
        unsafe {
            libc::killpg(pgid, libc::SIGKILL);
        }
    }
}

/// Read a pipe to EOF, keeping at most `max` bytes. The rest is drained and counted, so a
/// tool that prints gigabytes costs this process `max` bytes, and the tool never blocks on
/// a full pipe.
async fn read_capped<R: AsyncRead + Unpin>(pipe: Option<R>, max: usize) -> String {
    let Some(mut pipe) = pipe else {
        return String::new();
    };
    let mut kept: Vec<u8> = Vec::new();
    let mut dropped: usize = 0;
    let mut buf = [0u8; 8192];
    loop {
        match pipe.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let room = max.saturating_sub(kept.len());
                let take = room.min(n);
                kept.extend_from_slice(&buf[..take]);
                dropped += n - take;
            }
        }
    }
    finish_capped(kept, dropped)
}

/// Text from the kept bytes; when some were dropped, cut back to a whole character and say
/// how many bytes are missing.
fn finish_capped(mut kept: Vec<u8>, mut dropped: usize) -> String {
    if dropped == 0 {
        return String::from_utf8_lossy(&kept).into_owned();
    }
    if let Err(e) = std::str::from_utf8(&kept) {
        if e.error_len().is_none() {
            // Only an incomplete character at the end: drop its bytes too.
            let cut = e.valid_up_to();
            dropped += kept.len() - cut;
            kept.truncate(cut);
        }
    }
    format!(
        "{}…[truncated {} bytes]",
        String::from_utf8_lossy(&kept),
        dropped
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cap_keeps_whole_characters() {
        // "é" is two bytes; a cap in the middle drops both.
        let s = finish_capped(b"ab\xc3".to_vec(), 1);
        assert_eq!(s, "ab…[truncated 2 bytes]");
    }

    #[test]
    fn under_cap_is_untouched() {
        assert_eq!(finish_capped(b"hello".to_vec(), 0), "hello");
    }

    #[tokio::test]
    async fn read_capped_counts_what_it_drops() {
        let data: &[u8] = &[b'x'; 20_000];
        let s = read_capped(Some(data), 10).await;
        assert_eq!(s, format!("{}…[truncated 19990 bytes]", "x".repeat(10)));
    }
}
