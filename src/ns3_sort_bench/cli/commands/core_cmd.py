"""`ns3sb version` and `ns3sb help` — the core verbs every tool of the shared
command-line lexicon has (github.com/Gravios/cli-lexicon, LEXICON.md §2)."""
from __future__ import annotations

import json
import platform
import sys

from .._util import eprint


def _versions() -> dict:
    """ns3-sort-bench's version and the fiber-kit it drives (its contract: the
    fiber_kit adapter, requirements.lock), for `ns3sb version`."""
    from ... import __version__
    try:
        import fiber_kit
        fk = getattr(fiber_kit, "__version__", "unknown")
    except Exception:  # noqa: BLE001 - not installed, or broken: say so
        fk = None
    return {"tool": "ns3sb", "package": "ns3-sort-bench", "version": __version__,
            "python": platform.python_version(), "fiber_kit": fk}


def cmd_version(args) -> int:
    v = _versions()
    if getattr(args, "json", False):
        print(json.dumps(v, indent=1))
        return 0
    print(f"ns3-sort-bench {v['version']}")
    print(f"  python     {v['python']} ({sys.executable})")
    print(f"  fiber-kit  {v['fiber_kit'] or '(not installed)'}")
    return 0


def cmd_help(args) -> int:
    """`ns3sb help [verb [noun]]`: the verbs, or one verb's help (= `ns3sb VERB --help`)."""
    parser = args.root_parser
    for word in args.topic:
        sub = _subparsers(parser)
        if sub is None or word not in sub.choices:
            eprint(f"ns3sb: no help on {' '.join(args.topic)!r}: `ns3sb help` lists the verbs")
            return 2
        parser = sub.choices[word]
    parser.print_help()
    return 0


def _subparsers(parser):
    for a in parser._actions:         # argparse keeps no public list of its arguments
        if a.__class__.__name__ == "_SubParsersAction":
            return a
    return None


def register(subparsers, root_parser) -> None:
    ap = subparsers.add_parser("help", help="the verbs, or one verb's help (= ns3sb VERB --help)")
    ap.add_argument("topic", nargs="*", help="a verb, and a noun below it (help list runs)")
    ap.set_defaults(fn=cmd_help, root_parser=root_parser)

    ap = subparsers.add_parser("version", help="the version, Python's and the fiber-kit it drives "
                                               "(= ns3sb --version)")
    ap.add_argument("--json", action="store_true", help="as JSON on stdout")
    ap.set_defaults(fn=cmd_version)
