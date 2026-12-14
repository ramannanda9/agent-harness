"""
Rules over a command's words: allow it, ask a human, or deny it.

    rules = CommandRules(
        [
            Rule(("git", ("status", "diff", "log")), "allow"),
            Rule(("git", "push"), "deny", reason="pushes go through CI"),
        ],
        default="ask",
    )
    rules.decide_argv(["git", "status"])          # ("allow", ...)
    rules.decide_shell("git status && git push")  # ("deny", "pushes go through CI")

A pattern is a sequence of words; a position may hold alternatives (a tuple). The first
word is matched against the program's name, so ``/usr/bin/git`` is ``git``.

- **allow** matches only as an exact prefix: ``("git", "status")`` allows
  ``git status -s`` but not ``git -C elsewhere status``.
- **deny** matches when the program is right and the rest of its words appear in order
  anywhere after it: ``("git", "push")`` also denies ``git -C x push`` (and
  ``git log --grep push``: a deny errs towards denying).
- **ask** matches like allow.

Every matching rule counts and the most restrictive wins (deny > ask > allow); a command
no rule matches gets ``default``. A shell command line is split into its simple commands
(``a && b; c | d``) and each is decided; the line gets the most restrictive. Anything
the split can't see through (``$( )``, backticks, ``eval``, ``sh -c``, ``xargs``,
``find -exec``, a command word from a variable, ...) is at least ``ask``.

These rules decide when to ask; they are not the security boundary. A program can run
others in ways no word list sees (``git -c alias.x=push x``, ``python -c``, ``make``).
Confine what commands can touch with the executor's SandboxPolicy, and prefer an
allowlist (``default = "ask"`` or ``"deny"``) over a denylist.
"""

from __future__ import annotations

import os
import shlex
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

Decision = Literal["allow", "ask", "deny"]
DECISIONS: tuple[Decision, ...] = ("allow", "ask", "deny")
_RANK = {d: i for i, d in enumerate(DECISIONS)}

Word = str | tuple[str, ...]


def strictest(*decisions: Decision) -> Decision:
    return max(decisions, key=_RANK.__getitem__)


@dataclass(frozen=True)
class Rule:
    pattern: tuple[Word, ...]
    decision: Decision
    reason: str = ""

    def __post_init__(self) -> None:
        if self.decision not in DECISIONS:
            raise ValueError(f"decision must be one of {DECISIONS}, not {self.decision!r}")
        if not self.pattern:
            raise ValueError("a rule's pattern needs at least the program")
        for word in self.pattern:
            alternatives = word if isinstance(word, tuple) else (word,)
            if not alternatives or not all(isinstance(w, str) and w for w in alternatives):
                raise ValueError(f"pattern words must be non-empty strings: {self.pattern!r}")

    def matches(self, argv: Sequence[str]) -> bool:
        if not argv or not _word_matches(self.pattern[0], os.path.basename(argv[0])):
            return False
        rest, words = self.pattern[1:], argv[1:]
        if self.decision == "deny":
            # In order, anywhere after the program: flags before a subcommand don't hide it.
            it = iter(words)
            return all(any(_word_matches(p, w) for w in it) for p in rest)
        return len(words) >= len(rest) and all(
            _word_matches(p, w) for p, w in zip(rest, words[: len(rest)], strict=True)
        )

    def describe(self) -> str:
        words = [f"{{{'|'.join(w)}}}" if isinstance(w, tuple) else w for w in self.pattern]
        return " ".join(words)


def _word_matches(pattern: Word, word: str) -> bool:
    return word in pattern if isinstance(pattern, tuple) else word == pattern


class CommandRules:
    def __init__(self, rules: Iterable[Rule] = (), default: Decision = "ask") -> None:
        if default not in DECISIONS:
            raise ValueError(f"default must be one of {DECISIONS}, not {default!r}")
        self.rules = tuple(rules)
        self.default: Decision = default

    def decide_argv(self, argv: Sequence[str]) -> tuple[Decision, str]:
        """The decision for one program and its arguments, and why."""
        if not argv:
            return strictest("ask", self.default), "empty command"
        program = os.path.basename(argv[0])
        if program in _RUNS_OTHERS or (program == "find" and _FIND_EXEC & set(argv)):
            return strictest("ask", self.default), f"`{program}` runs other commands"
        hits = [r for r in self.rules if r.matches(argv)]
        if not hits:
            return self.default, "no rule matches"
        worst = max(hits, key=lambda r: _RANK[r.decision])
        return worst.decision, worst.reason or f"rule: {worst.describe()} → {worst.decision}"

    def decide_shell(self, cmd: str) -> tuple[Decision, str]:
        """The decision for a ``sh -c`` command line: its strictest part."""
        commands, opaque = split_shell(cmd)
        decisions = [self.decide_argv(argv) for argv in commands]
        if opaque:
            decisions.append((strictest("ask", self.default), opaque))
        if not decisions:
            return strictest("ask", self.default), "empty command"
        return max(decisions, key=lambda d: _RANK[d[0]])


# Programs whose arguments are another command: the rules can't see what that runs.
_RUNS_OTHERS = frozenset(
    {
        "sh",
        "bash",
        "zsh",
        "dash",
        "ksh",
        "fish",
        "env",
        "sudo",
        "doas",
        "su",
        "xargs",
        "nohup",
        "nice",
        "ionice",
        "timeout",
        "time",
        "stdbuf",
        "command",
        "builtin",
        "exec",
        "eval",
        "source",
        ".",
        "chroot",
        "busybox",
        "watch",
        "parallel",
        "script",
        "unbuffer",
    }
)
_FIND_EXEC = {"-exec", "-execdir", "-ok", "-okdir"}
_SEPARATORS = {";", "&&", "||", "|", "|&", "&", "(", ")", "{", "}"}
_REDIRECTS = {"<", ">", ">>", ">|", "<>", "&>", "&>>", ">&", "<&"}
# Leading words that introduce the real command rather than being it.
_KEYWORDS = {"if", "then", "else", "elif", "do", "while", "until", "!", "fi", "done"}
_OPAQUE_KEYWORDS = {"for", "case", "select", "function", "coproc"}


def split_shell(cmd: str) -> tuple[list[list[str]], str | None]:
    """Split a shell command line into simple commands (each an argv).

    Returns ``(commands, opaque)``: ``opaque`` says why some part can't be analyzed, or is
    None. Conservative: a newline always separates (even one inside quotes), so a
    command can only come out split into more parts than the shell would run, never fewer.
    """
    for marker, why in (
        ("$(", "command substitution"),
        ("`", "command substitution"),
        ("<(", "process substitution"),
        (">(", "process substitution"),
        ("<<", "here-document"),
    ):
        if marker in cmd:
            return [], why
    lexer = shlex.shlex(cmd.replace("\n", " ; "), posix=True, punctuation_chars=";&|()<>{}")
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        tokens = list(lexer)
    except ValueError as e:
        return [], f"can't parse: {e}"

    commands: list[list[str]] = []
    current: list[str] = []
    skip_next = False
    for tok in tokens:
        if skip_next:  # a redirect's target
            skip_next = False
            continue
        if tok in _SEPARATORS:
            if current:
                commands.append(current)
            current = []
        elif tok in _REDIRECTS or (tok and set(tok) <= set("<>&|") and tok not in _SEPARATORS):
            skip_next = True
        elif not current and tok in _KEYWORDS:
            continue
        elif not current and tok in _OPAQUE_KEYWORDS:
            return [], f"`{tok}` blocks aren't analyzed"
        elif not current and _is_assignment(tok):
            continue  # FOO=1 cmd: the command is cmd
        else:
            current.append(tok)
    if current:
        commands.append(current)
    for argv in commands:
        if "$" in argv[0]:
            return commands, "the command name comes from a variable"
    return commands, None


def _is_assignment(tok: str) -> bool:
    name, eq, _ = tok.partition("=")
    return bool(eq) and name.isidentifier()
