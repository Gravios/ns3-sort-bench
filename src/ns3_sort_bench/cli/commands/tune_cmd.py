"""``ns3sb tune`` — parameter search for kilosort4, dartsort, mountainsort5,
spykingcircus2, slay (any non-fiber-kit adapter) against a reference sort.

    ns3sb tune search  <spec|adapter> --corpus KEY [--out DIR] [--window A-B] [--max-trials N]
    ns3sb tune confirm <spec|adapter> --corpus KEY [--out DIR] [--top 3]
    ns3sb tune show    <spec|adapter> --corpus KEY [--out DIR]
    ns3sb tune rescore <spec|adapter> --corpus KEY [--out DIR]

<spec|adapter> is a spec file or an adapter name with a bundled spec
(configs/tune/<adapter>.yaml).  The regime is in ns3_sort_bench.tuning.
"""
from __future__ import annotations

import math
import os

from .._util import eprint, import_registries, table


def _tuner(args):
    import_registries()
    from ...parallel import resolve_n_jobs
    from ...tuning import Tuner, TuneSpec, resolve_spec
    spec = TuneSpec.load(resolve_spec(args.spec))
    if args.window:
        if args.window == "all":
            spec.window_min = []
        else:
            a, _, b = args.window.partition("-")
            spec.window_min = [float(a), float(b)]
    if getattr(args, "objective", ""):
        spec.objective = args.objective
    key = args.corpus or spec.corpus
    if not key:
        raise ValueError("no corpus: pass --corpus or set `corpus:` in the spec")
    out = args.out or os.path.join("runs", "tune", spec.name)
    return Tuner(spec, key, out, n_jobs=resolve_n_jobs(args.n_jobs))


def cmd_tune(args) -> int:
    try:
        t = _tuner(args)
    except (OSError, ValueError, KeyError) as e:
        eprint(f"{type(e).__name__}: {e}")
        return 1
    s = t.spec
    if args.action == "search":
        knobs = s.knobs()
        n = 1 + sum(len(v) for _, _, v in knobs)
        print(f"[tune] {s.name}: {s.adapter} on {t.corpus_key}\n"
              f"       window {s.window_min or 'whole recording'} min, objective {s.objective}\n"
              f"       {len(knobs)} knobs, ~{n} trials per pass, up to {s.passes} passes; "
              f"results in {t.out}")
        if args.dry_run:
            for stage, k, v in knobs:
                print(f"  {stage:<12} {k} = {v}")
            return 0
        t.search(max_trials=args.max_trials)
    elif args.action == "confirm":
        if t.confirm(top=args.top) is None:
            return 1
    elif args.action == "rescore":
        print(f"[tune] rescored {t.rescore()} trials")
    rows = []
    for r in sorted(t.records.values(), key=lambda r: -r.get("objective", -math.inf))[:args.show]:
        m = r.get("metrics", {})
        rows.append([r["key"], r.get("phase", ""), f"{r.get('objective', -math.inf):.4f}",
                     r.get("n_units", "-"),
                     *(f"{m[k]:.3f}" if k in m else "-" for k in ("ari", "purity", "completeness", "iou")),
                     " ".join(f"{k.split('.')[-1]}={v}" for k, v in sorted(r.get("params", {}).items()))
                     or "(start)"])
    if rows:
        print()
        print(table([["trial", "phase", "objective", "units", "ari", "purity",
                      "compl", "iou", "knobs"]] + rows, headers=True))
    best = os.path.join(t.out, "best.yaml")
    if os.path.exists(best):
        print(f"\nbest: {best}\n  ns3sb run ... --sorter-config {s.adapter}={best}")
    return 0


def register(subparsers) -> None:
    ap = subparsers.add_parser(
        "tune", help="parameter search for a non-fiber-kit sorter against the reference")
    ap.add_argument("action", choices=("search", "confirm", "show", "rescore"))
    ap.add_argument("spec", help="spec yaml, or an adapter name with a bundled spec "
                                 "(kilosort4, dartsort, mountainsort5, spykingcircus2, slay)")
    ap.add_argument("--corpus", default="", help="corpus key (default: the spec's corpus:)")
    ap.add_argument("--out", default="", help="results folder (default: runs/tune/<name>)")
    ap.add_argument("--window", default="",
                    help="minutes the search sorts, A-B, or 'all' (default: the spec's window_min)")
    ap.add_argument("--objective", default="", help="override the spec's objective")
    ap.add_argument("--max-trials", type=int, default=None)
    ap.add_argument("--top", type=int, default=3, help="confirm: configurations to run whole")
    ap.add_argument("--show", type=int, default=15, help="rows of the results table")
    ap.add_argument("-j", "--jobs", "--n-jobs", dest="n_jobs", type=int, default=None, metavar="N",
                    help="SpikeInterface worker processes (default: one per physical core; "
                         "--n-jobs: the old spelling)")
    ap.add_argument("--dry-run", action="store_true", help="search: list the knobs only")
    ap.set_defaults(fn=cmd_tune)
