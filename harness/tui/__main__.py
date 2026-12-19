"""``python -m harness.tui module:attribute`` — chat with a harness agent in the terminal.

The agent runs as a subprocess speaking ACP (``python -m harness.acp``), so
the window and the agent are separate processes. ``--command`` runs any
other ACP agent instead.
"""

from __future__ import annotations

import argparse
import shlex
import sys

from harness.tui.app import HarnessTui, spawn


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m harness.tui", description=__doc__)
    parser.add_argument("target", nargs="?", help="module:attribute giving the PersistentAgent")
    parser.add_argument("--command", help="run this ACP agent command instead of a harness target")
    parser.add_argument("--session", help="open an existing session by id")
    parser.add_argument("--cwd", help="working directory reported to the agent")
    args = parser.parse_args(argv)
    if args.command:
        command = shlex.split(args.command)
    elif args.target:
        command = [sys.executable, "-m", "harness.acp", args.target]
    else:
        parser.error("give a module:attribute target or --command")
    HarnessTui(spawn(command, cwd=args.cwd), session_id=args.session, cwd=args.cwd).run()


if __name__ == "__main__":
    main()
