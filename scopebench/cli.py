"""Small command entry point for the measured-work instrument."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    """Keep the active handoff command independent of the retired toolkit."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="scopebench",
        description="Measure human checking, clarification and repair through verified outcomes.",
        epilog="Run 'scopebench handoff --help' for study, recording and replay commands.",
    )
    parser.add_argument(
        "command", nargs="?", choices=["handoff"], help="Measured-work study tools."
    )
    if not arguments or arguments[0] in {"-h", "--help"}:
        parser.print_help()
        return 0
    if arguments[0] != "handoff":
        parser.error(
            "only 'handoff' is supported; the legacy toolkit was retired in 0.5.0. "
            "Run 'scopebench handoff --help'."
        )
    from scopebench.handoffs.cli import main as handoff_main

    return handoff_main(arguments[1:])


if __name__ == "__main__":
    raise SystemExit(main())
