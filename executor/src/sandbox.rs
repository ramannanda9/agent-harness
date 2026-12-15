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
//          spawns), then spawns the tool. What the kernel supports is negotiated: the
//          file rules are required (ABI 3, kernel 6.2+); device ioctls (ABI 5) and
//          scoping of signals and abstract unix sockets (ABI 6) are added when present,
//          and the result's label names what's missing. With network off, a seccomp
//          filter in the child refuses every internet socket (Landlock covers TCP only,
//          not UDP); Landlock's TCP rules (ABI 4) are added on top when present.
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

/// What the child sets on itself between fork and exec.
#[derive(Default, Clone, Copy)]
pub struct Limits {
    cpu_seconds: Option<u64>,
    memory_bytes: Option<u64>,
    /// Install the seccomp filter that refuses internet sockets (Linux).
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    block_inet: bool,
}

impl Limits {
    pub fn apply(self, cmd: &mut tokio::process::Command) {
        #[cfg(target_os = "linux")]
        if self.block_inet {
            // Built here, before fork: the child only reads it.
            let prog = os::net::filter();
            // SAFETY: runs in the forked child before exec; prctl and seccomp only, no
            // allocation.
            unsafe {
                cmd.pre_exec(move || os::net::install(&prog));
            }
        }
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
        block_inet: false,
    };
    let tmpdir = paths.tmp.as_ref().map(|p| p.to_string_lossy().into_owned());
    os::confine(policy, &paths, limits, program, args, tmpdir)
}

pub fn capabilities() -> String {
    serde_json::json!({
        "version": env!("CARGO_PKG_VERSION"),
        "sandbox": os::MECHANISM,
        "landlock_abi": os::landlock_abi(),
        "seccomp": os::SECCOMP,
    })
    .to_string()
}

// ── macOS: Seatbelt ──────────────────────────────────────────────────────────────────

#[cfg(target_os = "macos")]
mod os {
    use super::*;

    pub const SANDBOX_EXEC: &str = "/usr/bin/sandbox-exec";
    pub const MECHANISM: &str = "seatbelt";
    pub const SECCOMP: bool = false;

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

// ── Linux: Landlock + a seccomp network filter ───────────────────────────────────────

#[cfg(target_os = "linux")]
mod os {
    use super::*;
    use landlock::{
        path_beneath_rules, Access, AccessFs, AccessNet, CompatLevel, Compatible, Ruleset,
        RulesetAttr, RulesetCreatedAttr, RulesetStatus, Scope, ABI,
    };

    pub const MECHANISM: &str = "landlock";

    /// Whether this build can install the seccomp network filter (net::filter).
    pub const SECCOMP: bool = net::SUPPORTED;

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

    /// Negotiated with the kernel. Required (refused when missing, unless best_effort):
    /// the file rules (Landlock ABI 3, kernel 6.2+), and with network off, a block on
    /// every internet socket: the seccomp filter, or Landlock's TCP rules (ABI 4) where
    /// the filter isn't built. Extra (applied when the kernel has them, and the label says
    /// which are missing): device ioctls (ABI 5), signals to and abstract unix sockets of
    /// processes outside the sandbox (ABI 6), and TCP rules on top of the filter (ABI 4).
    pub fn confine(
        policy: &Policy,
        paths: &Resolved,
        mut limits: Limits,
        program: String,
        args: Vec<String>,
        tmpdir: Option<String>,
    ) -> Result<Confined, String> {
        let abi = landlock_abi().ok_or("Landlock is not available on this kernel")?;
        let mut missing = Vec::new();
        if !policy.network && !SECCOMP {
            if !policy.best_effort {
                return Err(
                    "network off needs the seccomp filter, not built for this architecture \
                     (set best_effort to block TCP only)"
                        .into(),
                );
            }
            missing.push("udp open");
        }
        let status = restrict(policy, paths).map_err(|e| {
            format!(
                "Landlock ABI {abi} can't enforce this policy (files need ABI 3: kernel \
                 6.2+); set best_effort to run with what it has: {e}"
            )
        })?;
        if status == RulesetStatus::NotEnforced {
            return Err("Landlock not enforced".into());
        }
        if abi < 3 {
            missing.push("partial files");
        }
        if !policy.network && !SECCOMP && abi < 4 {
            missing.push("tcp open");
        }
        if abi < 5 {
            missing.push("no ioctl-dev");
        }
        if abi < 6 {
            missing.push("no scope");
        }
        let mut label = format!("landlock(abi={abi}");
        for m in &missing {
            label.push_str(", ");
            label.push_str(m);
        }
        label.push(')');
        if !policy.network && SECCOMP {
            limits.block_inet = true;
            label.push_str("+seccomp");
        }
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
        let required = if policy.best_effort {
            CompatLevel::BestEffort
        } else {
            CompatLevel::HardRequirement
        };
        let files = AccessFs::from_all(ABI::V3);
        let rw = files | AccessFs::IoctlDev;
        let mut ruleset = Ruleset::default()
            .set_compatibility(required)
            .handle_access(files)?;
        if !policy.network {
            let tcp = if SECCOMP {
                CompatLevel::BestEffort
            } else {
                required
            };
            ruleset = ruleset
                .set_compatibility(tcp)
                .handle_access(AccessNet::from_all(ABI::V4))?;
        }
        let devices_rw = ["/dev/null", "/dev/zero"];
        let devices_r = ["/dev/urandom", "/dev/random"];
        let status = ruleset
            .set_compatibility(CompatLevel::BestEffort)
            .handle_access(AccessFs::IoctlDev)?
            .scope(Scope::from_all(ABI::V6))?
            .create()?
            .add_rules(path_beneath_rules(
                &paths.read,
                AccessFs::from_read(ABI::V3),
            ))?
            .add_rules(path_beneath_rules(devices_r, AccessFs::from_read(ABI::V3)))?
            .add_rules(path_beneath_rules(&paths.write, rw))?
            .add_rules(path_beneath_rules(devices_rw, rw))?
            .restrict_self()?;
        Ok(status.ruleset)
    }

    /// A seccomp filter for network off: socket() is refused (EACCES) for every family
    /// but unix and netlink, so no TCP, UDP, ICMP, SCTP or raw socket can be made, and
    /// io_uring_setup is refused, since io_uring can make sockets without socket().
    /// Syscalls from any other ABI (i386 int 0x80, x32) kill the process: their numbers
    /// mean other things.
    pub mod net {
        pub const SUPPORTED: bool = cfg!(any(target_arch = "x86_64", target_arch = "aarch64"));

        #[cfg(target_arch = "x86_64")]
        const ARCH: u32 = 0xC000_003E; // AUDIT_ARCH_X86_64
        #[cfg(target_arch = "aarch64")]
        const ARCH: u32 = 0xC000_00B7; // AUDIT_ARCH_AARCH64
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        const ARCH: u32 = 0;
        /// x32 syscalls carry this bit in their number on x86_64.
        const X32_BIT: u32 = 0x4000_0000;

        // struct seccomp_data: nr @0, arch @4, args[0] @16 (low half first: both
        // supported targets are little-endian).
        const NR: u32 = 0;
        const ARCH_OFF: u32 = 4;
        const ARG0: u32 = 16;

        #[derive(Clone, Copy)]
        enum To {
            Next,
            Allow,
            Deny,
            Kill,
        }

        enum Op {
            Load(u32),
            Jump(u32, u32, To, To),
        }

        fn insn(code: u32, k: u32, jt: u8, jf: u8) -> libc::sock_filter {
            libc::sock_filter {
                code: code as u16,
                jt,
                jf,
                k,
            }
        }

        pub fn filter() -> Vec<libc::sock_filter> {
            use libc::*;
            let jeq = BPF_JMP | BPF_JEQ | BPF_K;
            let jge = BPF_JMP | BPF_JGE | BPF_K;
            let mut ops = vec![
                Op::Load(ARCH_OFF),
                Op::Jump(jeq, ARCH, To::Next, To::Kill),
                Op::Load(NR),
            ];
            if cfg!(target_arch = "x86_64") {
                ops.push(Op::Jump(jge, X32_BIT, To::Kill, To::Next));
            }
            ops.extend([
                Op::Jump(jeq, SYS_io_uring_setup as u32, To::Deny, To::Next),
                Op::Jump(jeq, SYS_socket as u32, To::Next, To::Allow),
                Op::Load(ARG0),
                Op::Jump(jeq, AF_UNIX as u32, To::Allow, To::Next),
                Op::Jump(jeq, AF_NETLINK as u32, To::Allow, To::Deny),
            ]);
            // The three returns follow the body: Allow, Deny, Kill.
            let end = ops.len();
            let target = |i: usize, t: To| -> u8 {
                let at = match t {
                    To::Next => i + 1,
                    To::Allow => end,
                    To::Deny => end + 1,
                    To::Kill => end + 2,
                };
                (at - i - 1) as u8
            };
            let mut prog: Vec<sock_filter> = ops
                .iter()
                .enumerate()
                .map(|(i, op)| match *op {
                    Op::Load(off) => insn(BPF_LD | BPF_W | BPF_ABS, off, 0, 0),
                    Op::Jump(code, k, t, f) => insn(code, k, target(i, t), target(i, f)),
                })
                .collect();
            let ret = BPF_RET | BPF_K;
            let deny = SECCOMP_RET_ERRNO | (EACCES as u32 & SECCOMP_RET_DATA);
            prog.push(insn(ret, SECCOMP_RET_ALLOW, 0, 0));
            prog.push(insn(ret, deny, 0, 0));
            prog.push(insn(ret, SECCOMP_RET_KILL_PROCESS, 0, 0));
            prog
        }

        /// Install `prog` on the calling thread. Called in the forked child before exec:
        /// no allocation, two syscalls.
        pub fn install(prog: &[libc::sock_filter]) -> std::io::Result<()> {
            let fprog = libc::sock_fprog {
                len: prog.len() as u16,
                filter: prog.as_ptr() as *mut libc::sock_filter,
            };
            // SAFETY: prctl and seccomp with valid arguments; fprog outlives the calls.
            unsafe {
                if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::syscall(
                    libc::SYS_seccomp,
                    libc::SECCOMP_SET_MODE_FILTER,
                    0,
                    &fprog as *const libc::sock_fprog,
                ) != 0
                {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        }

        #[cfg(test)]
        mod tests {
            use super::*;

            /// Run the classic-BPF program over one seccomp_data, as the kernel would.
            fn run(nr: u32, arch: u32, arg0: u32) -> u32 {
                let prog = filter();
                let word = |off: u32| match off {
                    NR => nr,
                    ARCH_OFF => arch,
                    ARG0 => arg0,
                    _ => panic!("unexpected load at {off}"),
                };
                let (mut pc, mut acc) = (0usize, 0u32);
                loop {
                    let i = prog[pc];
                    let code = i.code as u32;
                    match code & 0x07 {
                        libc::BPF_LD => acc = word(i.k),
                        libc::BPF_RET => return i.k,
                        libc::BPF_JMP => {
                            let hit = match code & 0xf0 {
                                libc::BPF_JEQ => acc == i.k,
                                libc::BPF_JGE => acc >= i.k,
                                _ => panic!("unexpected jump {code:#x}"),
                            };
                            pc += if hit { i.jt } else { i.jf } as usize;
                        }
                        _ => panic!("unexpected op {code:#x}"),
                    }
                    pc += 1;
                }
            }

            const DENY: u32 = libc::SECCOMP_RET_ERRNO | libc::EACCES as u32;

            #[test]
            fn refuses_internet_sockets_only() {
                let socket = libc::SYS_socket as u32;
                assert_eq!(run(socket, ARCH, libc::AF_INET as u32), DENY);
                assert_eq!(run(socket, ARCH, libc::AF_INET6 as u32), DENY);
                assert_eq!(run(socket, ARCH, libc::AF_PACKET as u32), DENY);
                assert_eq!(
                    run(socket, ARCH, libc::AF_UNIX as u32),
                    libc::SECCOMP_RET_ALLOW
                );
                assert_eq!(
                    run(socket, ARCH, libc::AF_NETLINK as u32),
                    libc::SECCOMP_RET_ALLOW
                );
                assert_eq!(run(libc::SYS_io_uring_setup as u32, ARCH, 0), DENY);
                assert_eq!(run(libc::SYS_read as u32, ARCH, 0), libc::SECCOMP_RET_ALLOW);
            }

            #[test]
            fn kills_other_syscall_abis() {
                let kill = libc::SECCOMP_RET_KILL_PROCESS;
                assert_eq!(run(libc::SYS_read as u32, 0x4000_0003, 0), kill); // i386
                if cfg!(target_arch = "x86_64") {
                    assert_eq!(run(X32_BIT | libc::SYS_socket as u32, ARCH, 2), kill);
                }
            }
        }
    }
}

// ── Elsewhere: refuse ────────────────────────────────────────────────────────────────

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
mod os {
    use super::*;

    pub const MECHANISM: &str = "none";
    pub const SECCOMP: bool = false;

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
