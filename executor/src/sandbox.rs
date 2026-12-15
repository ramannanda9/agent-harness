// OS sandbox for one tool call.
//
// A `Policy` says what the tool may touch: paths it may read (and execute), paths it may
// write, whether it may use the network, and CPU / memory limits. It is enforced with the
// OS's own mechanism:
//
//   macOS  Seatbelt: the tool runs under /usr/bin/sandbox-exec with a deny-by-default
//          profile generated from the policy. Paths go in as -D parameters, never spliced
//          into the profile text, so a path can't change the profile.
//   Linux  Landlock: the executor confines itself (rules are inherited by everything it
//          spawns), then spawns the tool. Network is TCP bind/connect (Landlock ABI 4,
//          kernel 6.7+); Landlock does not cover UDP.
//   both   rlimits (CPU seconds; address space on Linux) set in the child before exec.
//
// Fail closed: a policy that can't be enforced is an error, and the tool never runs. With
// `best_effort`, a partly enforced policy runs and the result says what applied; a policy
// that can't be enforced at all is refused even then.

use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    /// Read and execute, recursively.
    #[serde(default)]
    pub read: Vec<String>,
    /// Read, write, create, delete, recursively.
    #[serde(default)]
    pub write: Vec<String>,
    #[serde(default)]
    pub network: bool,
    #[serde(default)]
    pub cpu_seconds: Option<u64>,
    /// Address-space cap. Linux only: macOS does not enforce RLIMIT_AS.
    #[serde(default)]
    pub memory_mb: Option<u64>,
    /// A writable directory the tool gets as TMPDIR.
    #[serde(default)]
    pub tmp: Option<String>,
    #[serde(default)]
    pub best_effort: bool,
}

/// What to spawn, and how it's confined.
pub struct Confined {
    pub program: String,
    pub args: Vec<String>,
    pub tmpdir: Option<String>,
    pub limits: Limits,
    /// "none", "seatbelt", "landlock(abi=4)", ...
    pub label: String,
}

impl Confined {
    pub fn none(program: String, args: Vec<String>) -> Self {
        Confined {
            program,
            args,
            tmpdir: None,
            limits: Limits::default(),
            label: "none".into(),
        }
    }
}

#[derive(Default, Clone, Copy)]
pub struct Limits {
    cpu_seconds: Option<u64>,
    memory_bytes: Option<u64>,
}

impl Limits {
    pub fn apply(self, cmd: &mut tokio::process::Command) {
        if self.cpu_seconds.is_none() && self.memory_bytes.is_none() {
            return;
        }
        // SAFETY: runs in the forked child before exec; only setrlimit syscalls, no
        // allocation. The executor is single-threaded.
        unsafe {
            cmd.pre_exec(move || {
                if let Some(s) = self.cpu_seconds {
                    set_limit(libc::RLIMIT_CPU, s)?;
                }
                if let Some(b) = self.memory_bytes {
                    set_limit(libc::RLIMIT_AS, b)?;
                }
                Ok(())
            });
        }
    }
}

#[cfg(target_os = "linux")]
type Resource = libc::__rlimit_resource_t;
#[cfg(not(target_os = "linux"))]
type Resource = libc::c_int;

fn set_limit(resource: Resource, value: u64) -> std::io::Result<()> {
    let lim = libc::rlimit {
        rlim_cur: value as libc::rlim_t,
        rlim_max: value as libc::rlim_t,
    };
    // SAFETY: valid pointer to a stack value.
    if unsafe { libc::setrlimit(resource, &lim) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// Paths must be absolute and exist; they are resolved (symlinks, `..`) because both
/// Seatbelt and Landlock match the real path.
fn resolve(paths: &[String], kind: &str) -> Result<Vec<PathBuf>, String> {
    paths
        .iter()
        .map(|p| {
            let path = Path::new(p);
            if !path.is_absolute() {
                return Err(format!("{kind} path must be absolute: {p:?}"));
            }
            std::fs::canonicalize(path).map_err(|e| format!("{kind} path {p:?}: {e}"))
        })
        .collect()
}

struct Resolved {
    read: Vec<PathBuf>,
    write: Vec<PathBuf>,
    tmp: Option<PathBuf>,
}

fn resolve_policy(policy: &Policy) -> Result<Resolved, String> {
    let read = resolve(&policy.read, "read")?;
    let mut write = resolve(&policy.write, "write")?;
    let tmp = match &policy.tmp {
        Some(t) => Some(resolve(std::slice::from_ref(t), "tmp")?.remove(0)),
        None => None,
    };
    if let Some(t) = &tmp {
        write.push(t.clone());
    }
    if write.iter().any(|p| p == Path::new("/")) {
        return Err("write access to / would confine nothing".into());
    }
    Ok(Resolved { read, write, tmp })
}

pub fn confine(policy: &Policy, program: String, args: Vec<String>) -> Result<Confined, String> {
    let paths = resolve_policy(policy)?;
    let limits = Limits {
        cpu_seconds: policy.cpu_seconds,
        memory_bytes: policy.memory_mb.map(|m| m * 1024 * 1024),
    };
    let tmpdir = paths.tmp.as_ref().map(|p| p.to_string_lossy().into_owned());
    os::confine(policy, &paths, limits, program, args, tmpdir)
}

pub fn capabilities() -> String {
    serde_json::json!({
        "version": env!("CARGO_PKG_VERSION"),
        "sandbox": os::MECHANISM,
        "landlock_abi": os::landlock_abi(),
    })
    .to_string()
}

// ── macOS: Seatbelt ──────────────────────────────────────────────────────────────────

#[cfg(target_os = "macos")]
mod os {
    use super::*;

    pub const SANDBOX_EXEC: &str = "/usr/bin/sandbox-exec";
    pub const MECHANISM: &str = "seatbelt";

    pub fn landlock_abi() -> Option<i64> {
        None
    }

    pub fn confine(
        policy: &Policy,
        paths: &Resolved,
        mut limits: Limits,
        program: String,
        args: Vec<String>,
        tmpdir: Option<String>,
    ) -> Result<Confined, String> {
        if !Path::new(SANDBOX_EXEC).exists() {
            return Err(format!("{SANDBOX_EXEC} not found"));
        }
        let mut label = String::from("seatbelt");
        if limits.memory_bytes.is_some() {
            if !policy.best_effort {
                return Err(
                    "memory_mb is not enforced on macOS (set best_effort to run without it)".into(),
                );
            }
            limits.memory_bytes = None;
            label.push_str("(no memory limit)");
        }
        let (profile, params) = profile(&paths.read, &paths.write, policy.network);
        let mut argv = vec!["-p".to_string(), profile];
        for (k, v) in params {
            argv.push("-D".into());
            argv.push(format!("{k}={v}"));
        }
        argv.push(program);
        argv.extend(args);
        Ok(Confined {
            program: SANDBOX_EXEC.into(),
            args: argv,
            tmpdir,
            limits,
            label,
        })
    }

    /// Deny by default. Allowed besides the policy's paths: running programs, the tool's
    /// own processes, reading system settings (sysctl), file metadata (stat: names and
    /// sizes, not contents), listing `/` itself (dyld aborts without it), and the
    /// null/random devices.
    pub fn profile(
        read: &[PathBuf],
        write: &[PathBuf],
        network: bool,
    ) -> (String, Vec<(String, String)>) {
        let mut params = Vec::new();
        let mut rules = |prefix: &str, paths: &[PathBuf]| -> String {
            paths
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let key = format!("{prefix}{i}");
                    params.push((key.clone(), p.to_string_lossy().into_owned()));
                    format!(" (subpath (param \"{key}\"))")
                })
                .collect()
        };
        let read_rules = rules("R", read);
        let write_rules = rules("W", write);
        let mut p = String::from(
            "(version 1)\n\
             (deny default)\n\
             (allow process-exec)\n\
             (allow process-fork)\n\
             (allow signal (target same-sandbox))\n\
             (allow process-info* (target same-sandbox))\n\
             (allow sysctl-read)\n\
             (allow file-read-metadata)\n\
             (allow file-read* (literal \"/\"))\n\
             (allow file-read* file-write-data (literal \"/dev/null\") (literal \"/dev/zero\"))\n\
             (allow file-read* (literal \"/dev/urandom\") (literal \"/dev/random\"))\n",
        );
        if !read_rules.is_empty() {
            p.push_str(&format!("(allow file-read*{read_rules})\n"));
        }
        if !write_rules.is_empty() {
            p.push_str(&format!("(allow file-read* file-write*{write_rules})\n"));
        }
        if network {
            p.push_str("(allow network*)\n");
        }
        (p, params)
    }
}

// ── Linux: Landlock ──────────────────────────────────────────────────────────────────

#[cfg(target_os = "linux")]
mod os {
    use super::*;
    use landlock::{
        path_beneath_rules, Access, AccessFs, AccessNet, CompatLevel, Compatible, Ruleset,
        RulesetAttr, RulesetCreatedAttr, RulesetStatus, ABI,
    };

    pub const MECHANISM: &str = "landlock";

    /// The kernel's Landlock ABI version, or None when Landlock is unavailable.
    pub fn landlock_abi() -> Option<i64> {
        const LANDLOCK_CREATE_RULESET_VERSION: libc::c_uint = 1;
        // SAFETY: the documented version query: null attr, size 0.
        let v = unsafe {
            libc::syscall(
                libc::SYS_landlock_create_ruleset,
                std::ptr::null::<libc::c_void>(),
                0usize,
                LANDLOCK_CREATE_RULESET_VERSION,
            )
        };
        (v > 0).then_some(v)
    }

    pub fn confine(
        policy: &Policy,
        paths: &Resolved,
        limits: Limits,
        program: String,
        args: Vec<String>,
        tmpdir: Option<String>,
    ) -> Result<Confined, String> {
        let abi = landlock_abi().ok_or("Landlock is not available on this kernel")?;
        let status = restrict(policy, paths).map_err(|e| format!("landlock: {e}"))?;
        let label = match status {
            RulesetStatus::FullyEnforced => format!("landlock(abi={abi})"),
            RulesetStatus::PartiallyEnforced if policy.best_effort => {
                format!("landlock(abi={abi}, partial)")
            }
            RulesetStatus::PartiallyEnforced => {
                return Err(format!("Landlock ABI {abi} can't enforce the whole policy"));
            }
            RulesetStatus::NotEnforced => return Err("Landlock not enforced".into()),
        };
        Ok(Confined {
            program,
            args,
            tmpdir,
            limits,
            label,
        })
    }

    /// Confine this process; everything it spawns inherits the rules.
    fn restrict(
        policy: &Policy,
        paths: &Resolved,
    ) -> Result<RulesetStatus, landlock::RulesetError> {
        // ABI 4 adds TCP bind/connect; filesystem rights are those of ABI 3 (truncate).
        let abi = ABI::V4;
        let level = if policy.best_effort {
            CompatLevel::BestEffort
        } else {
            CompatLevel::HardRequirement
        };
        let mut ruleset = Ruleset::default()
            .set_compatibility(level)
            .handle_access(AccessFs::from_all(abi))?;
        if !policy.network {
            ruleset = ruleset.handle_access(AccessNet::from_all(abi))?;
        }
        let devices_rw = ["/dev/null", "/dev/zero"];
        let devices_r = ["/dev/urandom", "/dev/random"];
        let status = ruleset
            .create()?
            .add_rules(path_beneath_rules(&paths.read, AccessFs::from_read(abi)))?
            .add_rules(path_beneath_rules(devices_r, AccessFs::from_read(abi)))?
            .add_rules(path_beneath_rules(&paths.write, AccessFs::from_all(abi)))?
            .add_rules(path_beneath_rules(devices_rw, AccessFs::from_all(abi)))?
            .restrict_self()?;
        Ok(status.ruleset)
    }
}

// ── Elsewhere: refuse ────────────────────────────────────────────────────────────────

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
mod os {
    use super::*;

    pub const MECHANISM: &str = "none";

    pub fn landlock_abi() -> Option<i64> {
        None
    }

    pub fn confine(
        _: &Policy,
        _: &Resolved,
        _: Limits,
        _: String,
        _: Vec<String>,
        _: Option<String>,
    ) -> Result<Confined, String> {
        Err("no sandbox on this OS".into())
    }
}
