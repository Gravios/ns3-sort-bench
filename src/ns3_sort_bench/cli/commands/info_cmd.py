"""`ns3sb info [<corpus>]` — the active plan, or one corpus loaded and summarized.

`info` is the shared command-line lexicon's word for "what one thing holds"
(cli-lexicon, LEXICON.md 3).  `show` (the plan) and `inspect <corpus>` were
ns3sb's words for it: both still work, with a note on stderr.
"""
from __future__ import annotations

import json
from dataclasses import asdict

from .._util import eprint, resolve_corpus_by_key
from ..plan import Plan, plan_path


def _safe(obj, m, *a, **k):
    """A SpikeInterface BaseRecording call, None when the recording does not
    have it (the Propper simulator is not an SI recording)."""
    try:
        return getattr(obj, m)(*a, **k) if callable(getattr(obj, m, None)) else getattr(obj, m, None)
    except Exception:
        return None


# ─── the plan ────────────────────────────────────────────────────────────────
def _plan_info(as_json: bool) -> int:
    plan = Plan.load()
    if as_json:
        print(json.dumps({"plan_file": str(plan_path().expanduser().resolve()), **asdict(plan)}, indent=1))
        return 0
    print(plan.pretty())
    if plan.is_empty():
        print("\n(empty — try `ns3sb load paired_crcns_hc1:<item>`)")
    return 0


# ─── one corpus ──────────────────────────────────────────────────────────────
def _corpus_info(key: str, as_json: bool) -> int:
    try:
        corpus = resolve_corpus_by_key(key)
    except KeyError as e:
        eprint(f"ns3sb: {e.args[0] if e.args else e}")
        return 1
    except Exception as e:
        eprint(f"ns3sb: {type(e).__name__}: {e}")
        return 2
    rec = corpus.recording
    gt = corpus.ground_truth
    nch = _safe(rec, "get_num_channels")
    fs = _safe(rec, "get_sampling_frequency")
    nsamp = _safe(rec, "get_num_samples")
    units = list(gt.unit_ids)

    if as_json:
        print(json.dumps({
            "corpus": corpus.name, "kind": corpus.kind, "description": corpus.description or "",
            "recording": {"type": type(rec).__name__, "channels": nch,
                          "sampling_frequency": float(fs) if fs else None,
                          "samples": int(nsamp) if nsamp else None,
                          "duration_s": float(nsamp / fs) if (nsamp and fs) else None},
            "ground_truth": {"units": gt.n_units(), "spikes": int(gt.n_spikes()),
                             "spikes_per_unit": {str(u): len(gt.spike_times[u]) for u in units}},
            "ns3_yaml": bool(corpus.ns3_yaml),
            "extras": sorted(corpus.extras or ()),
        }, indent=1))
        return 0

    print(f"corpus      : {corpus.name}")
    print(f"kind        : {corpus.kind}")
    if corpus.description:
        print(f"description : {corpus.description}")
    print(f"recording   : {type(rec).__name__}")
    if nch:    print(f"  channels  : {nch}")
    if fs:     print(f"  fs        : {fs} Hz")
    if nsamp:  print(f"  samples   : {nsamp:,} ({nsamp / fs:.1f} s)" if fs else f"  samples   : {nsamp:,}")

    print(f"ground_truth: {gt.n_units()} unit(s), {gt.n_spikes():,} spike(s)")
    for u in units[:10]:
        n = len(gt.spike_times[u])
        print(f"  unit {u}: {n:,} spikes")
    if gt.n_units() > 10:
        print(f"  ... ({gt.n_units() - 10} more)")

    if corpus.ns3_yaml:
        print("ns3_yaml    : attached (Contract validation enabled)")
    if corpus.extras:
        print(f"extras      : {sorted(corpus.extras)}")
    return 0


def cmd_info(args) -> int:
    if args.corpus:
        return _corpus_info(args.corpus, args.json)
    return _plan_info(args.json)


def _old_name(old: str):
    def run(args) -> int:
        eprint(f"ns3sb: `ns3sb {old}` is now `ns3sb info`")
        return cmd_info(args)
    return run


def register(subparsers) -> None:
    ap = subparsers.add_parser("info", help="the active plan, or one corpus loaded and summarized")
    ap.add_argument("corpus", nargs="?", default="",
                    help="a corpus key, e.g. paired_crcns_hc1:d533101 (none: the active plan)")
    ap.add_argument("--json", action="store_true", help="as JSON on stdout")
    ap.set_defaults(fn=cmd_info)

    # the old names, until the release after next, with a note on stderr
    for old, corpus_help in (("show", "a corpus key (none: the active plan)"),
                             ("inspect", "a corpus key, e.g. paired_crcns_hc1:d533101")):
        o = subparsers.add_parser(old, help="old name of `info` (until the release after next)")
        o.add_argument("corpus", nargs="?" if old == "show" else None, default="", help=corpus_help)
        o.add_argument("--json", action="store_true", help="as JSON on stdout")
        o.set_defaults(fn=_old_name(old))
