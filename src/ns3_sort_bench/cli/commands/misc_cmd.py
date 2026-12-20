"""Thin pass-throughs: `ns3sb lattice`, `ns3sb render`, `ns3sb doctor`."""
from __future__ import annotations

import sys
from pathlib import Path

from .._util import eprint, import_registries


# ─── lattice ─────────────────────────────────────────────────────────────────
def cmd_lattice(args) -> int:
    """Delegate to runners.lattice (ablation sweep over the 32-config lattice)."""
    from ...runners import lattice
    sys.argv = ["ns3sb lattice", *args.rest]
    return lattice.main() or 0


def register_lattice(subparsers) -> None:
    ap = subparsers.add_parser("lattice",
                               help="run the fiber-kit lattice ablation sweep")
    ap.add_argument("rest", nargs="*",
                    help="forwarded to runners.lattice (see its --help)")
    ap.set_defaults(fn=cmd_lattice)


# ─── render ──────────────────────────────────────────────────────────────────
def cmd_render(args) -> int:
    """Render a run's scores.csv into an HTML dashboard."""
    from ...dashboard import render as render_mod
    run_dir = Path(args.run_dir)
    if not (run_dir / "scores.csv").exists():
        eprint(f"no scores.csv in {run_dir} — nothing to render")
        return 1
    sys.argv = ["ns3sb render", str(run_dir)]
    return render_mod.main() or 0


def register_render(subparsers) -> None:
    ap = subparsers.add_parser("render",
                               help="render HTML dashboard for a run directory")
    ap.add_argument("run_dir", help="directory holding scores.csv + sort_summaries.json")
    ap.set_defaults(fn=cmd_render)


# ─── doctor ──────────────────────────────────────────────────────────────────
_CORE = (("numpy", "numpy"), ("scipy", "scipy"), ("pandas", "pandas"), ("yaml", "pyyaml"),
         ("spikeinterface", "spikeinterface"), ("probeinterface", "probeinterface"), ("neo", "neo"),
         ("tqdm", "tqdm"), ("cli_lexicon", "cli-lexicon"))
_OPTIONAL = (("kilosort", "kilosort"), ("dartsort", "dartsort"), ("mountainsort5", "mountainsort5"),
             ("tridesclous", "tridesclous"), ("slay", "slay"), ("spikeforest", "spikeforest"),
             ("kachery_cloud", "kachery_cloud"), ("one", "one-api"), ("fiber_kit", "fiber_kit"))


def _module_version(mod):
    """The module's version, or the exception that stops its import."""
    try:
        m = __import__(mod)
    except Exception as e:  # noqa: BLE001 - missing, or broken: both are reported
        return None, e
    return str(getattr(m, "__version__", "?")), None


def cmd_doctor(args) -> int:
    """The environment and the adapters, one line each (cli-lexicon's report: ok / warn / FAIL / info);
    exit 1 when Python or a core package is missing (LEXICON.md 2)."""
    import platform

    from cli_lexicon.report import Report

    from ... import __version__

    head = f"ns3-sort-bench {__version__}"
    r = Report(as_json=args.json)
    if not args.json:
        print(f"{head} ({Path(__file__).resolve().parents[2]})")
    r("ok" if sys.version_info >= (3, 10) else "fail", f"python {platform.python_version()}", sys.executable)
    r("info", "platform", platform.platform())
    for mod, pretty in _CORE:
        v, err = _module_version(mod)
        r("ok", pretty, v) if err is None else r("fail", pretty, f"missing ({type(err).__name__}: {err})")
    for mod, pretty in _OPTIONAL:
        v, err = _module_version(mod)
        r("ok", pretty, v) if err is None else r("info", pretty, "not installed (an optional sorter or loader)")

    try:
        import torch
        cuda = torch.cuda.is_available()
        gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if cuda else []
        r("ok" if cuda else "info", f"torch {torch.__version__}",
          ", ".join(gpus) if gpus else "no CUDA device: GPU sorters run on the CPU or not at all")
    except Exception as e:  # noqa: BLE001
        r("info", "torch", f"not installed ({type(e).__name__})")

    try:
        import_registries()
        from ... import adapter_registry
    except Exception as e:  # noqa: BLE001
        r("fail", "adapters", f"the registry does not import ({type(e).__name__}: {e})")
        return r.finish(head)
    available = 0
    for name in sorted(adapter_registry):
        a = adapter_registry[name]
        ok, reason = a.available()
        available += bool(ok)
        # an unavailable adapter is information: its sorter is an optional extra
        r("ok" if ok else "info", f"adapter {name}", f"v{a.version}" if ok else str(reason or "unavailable"))
    r("info", "adapters", f"{available} of {len(adapter_registry)} can run here")

    from cli_lexicon import completion as lc
    found = [lc.targets("ns3sb", sh) for sh in lc.SHELLS if lc.targets("ns3sb", sh).is_file()]
    if not found:
        r("warn", "tab completion", "not installed: ns3sb install completion")
    for path in found:
        st = lc.stamp(path)
        made = st[1] if st else None
        r("ok" if made == __version__ else "warn", "tab completion",
          f"{path}" + ("" if made == __version__ else
                       f" was made by ns3-sort-bench {made or '?'}: ns3sb install completion"))
    return r.finish(head)


def register_doctor(subparsers) -> None:
    ap = subparsers.add_parser("doctor",
                               help="environment / dependency / adapter readiness check "
                                    "(exit 1 when a core package is missing)")
    ap.add_argument("--json", action="store_true", help="the checks as JSON on stdout")
    ap.set_defaults(fn=cmd_doctor)
