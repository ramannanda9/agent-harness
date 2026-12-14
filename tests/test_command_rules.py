"""Command rules: allow / ask / deny from a command's words, and the shell split under them."""

from __future__ import annotations

import pytest

from harness.command_rules import CommandRules, Rule, split_shell

RULES = CommandRules(
    [
        Rule(("git", ("status", "diff", "log")), "allow"),
        Rule(("git", "push"), "deny", reason="pushes go through CI"),
        Rule(("rm",), "deny"),
        Rule(("ls",), "allow"),
        Rule(("pytest",), "allow"),
        Rule(("pytest", "--pdb"), "ask"),
    ],
    default="ask",
)


@pytest.mark.parametrize(
    "argv, decision",
    [
        (["git", "status"], "allow"),
        (["git", "status", "-s"], "allow"),
        (["/usr/bin/git", "diff"], "allow"),  # the program by name, wherever it lives
        (["git"], "ask"),  # shorter than the allow pattern: no rule
        (["git", "commit"], "ask"),  # default
        (["git", "push"], "deny"),
        (["git", "push", "origin", "main"], "deny"),
        (["git", "-C", "/elsewhere", "push"], "deny"),  # deny sees past flags
        (["git", "-C", "/elsewhere", "status"], "ask"),  # allow does not
        (["pytest", "-x"], "allow"),
        (["pytest", "--pdb"], "ask"),  # the stricter of two matches
        (["rm", "-rf", "x"], "deny"),
        (["gitk"], "ask"),  # a word is a word, not a prefix of one
    ],
)
def test_argv(argv, decision):
    assert RULES.decide_argv(argv)[0] == decision


def test_the_reason_comes_from_the_rule():
    assert RULES.decide_argv(["git", "push"]) == ("deny", "pushes go through CI")
    assert RULES.decide_argv(["git", "commit"]) == ("ask", "no rule matches")


@pytest.mark.parametrize(
    "argv",
    [
        ["env", "git", "push"],
        ["sudo", "rm", "x"],
        ["xargs", "rm"],
        ["sh", "-c", "git push"],
        ["bash", "-c", "ls"],
        ["timeout", "5", "ls"],
        ["find", ".", "-exec", "rm", "{}", ";"],
    ],
)
def test_programs_that_run_other_commands_are_never_allowed_outright(argv):
    allow_all = CommandRules([Rule((argv[0],), "allow")], default="allow")
    assert allow_all.decide_argv(argv)[0] == "ask"
    assert CommandRules(default="deny").decide_argv(argv)[0] == "deny"


@pytest.mark.parametrize(
    "cmd, decision",
    [
        ("git status", "allow"),
        ("git status && ls", "allow"),
        ("git status; git push", "deny"),
        ("git status && git commit -m x", "ask"),
        ("ls | rm x", "deny"),
        ("git status\nrm -rf ~", "deny"),  # a newline separates
        ("ls > out.txt", "allow"),  # a redirect's target isn't a command
        ("ls 2>&1 | git status", "allow"),
        ("FOO=1 git push", "deny"),  # assignments before the command
        ("if git status; then rm -rf x; fi", "deny"),  # keywords before the command
        ("(cd sub && git push)", "deny"),  # subshell
        ("{ ls; rm x; }", "deny"),
        ("git log --format='%h; rm x'", "allow"),  # quoted: one argument
        ("ls &", "allow"),
        ("", "ask"),
    ],
)
def test_shell(cmd, decision):
    assert RULES.decide_shell(cmd)[0] == decision


@pytest.mark.parametrize(
    "cmd",
    [
        "ls $(rm x)",
        "ls `rm x`",
        "diff <(ls) <(ls)",
        "cat <<EOF\nx\nEOF",
        "for f in *; do rm $f; done",
        "$CMD push",
        "ls 'unterminated",
        "eval 'git push'",
    ],
)
def test_what_the_split_cant_see_through_is_at_least_ask(cmd):
    allow_all = CommandRules(
        [Rule((w,), "allow") for w in ("ls", "diff", "cat", "eval")], default="allow"
    )
    assert allow_all.decide_shell(cmd)[0] == "ask"
    assert CommandRules(default="deny").decide_shell(cmd)[0] == "deny"


def test_split_shell_keeps_quoted_words_whole():
    commands, opaque = split_shell("git commit -m 'a && b' && ls -la")
    assert opaque is None
    assert commands == [["git", "commit", "-m", "a && b"], ["ls", "-la"]]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pattern": (), "decision": "allow"},
        {"pattern": ("git",), "decision": "maybe"},
        {"pattern": ("git", ()), "decision": "allow"},
        {"pattern": ("git", ""), "decision": "allow"},
    ],
)
def test_bad_rules_are_errors(kwargs):
    with pytest.raises(ValueError):
        Rule(**kwargs)


def test_bad_default_is_an_error():
    with pytest.raises(ValueError):
        CommandRules(default="yes")
