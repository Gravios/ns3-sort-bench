"""`ns3sb list` — enumerate adapters, scorers, contracts, corpora,
SpikeForest study-sets / datasets, and recent runs.

Every listing takes --json: a list of objects on stdout and nothing else
there, keys lowercase with `_`, paths absolute, times ISO 8601 (the shared
command-line lexicon, cli-lexicon LEXICON.md 7).  Messages go to stderr.
"""
from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

from .._util import eprint, import_registries, table

# The corpus-key prefixes the runner understands (sorter_grid._resolve_corpus):
# (prefix, the key's form, what it is, its group in the text listing).
# `ns3sb list corpora` prints them; tab completion offers the prefixes.
CORPORA = (
    ("propper_sim", "propper_sim", "Propper 2015 overlap simulator (default size)", "sim"),
    ("propper_sim_tiny", "propper_sim_tiny", "same, 1 s / 2 units", "sim"),
    ("propper_sim_medium", "propper_sim_medium", "same, 30 s / 5 units / 25 % overlap", "sim"),
    ("spikeforest", "spikeforest:<study>:<rec>", "any SpikeForest item by full id", "spikeforest"),
    ("lab", "lab:<yaml>[:<group>[:<variant>:<tag>]]",
     "your own lab session + curated GT\n"
     "defaults: group=7, variant=stderiv_C5_D34, tag=exp_final", "lab"),
    ("paired_crcns_hc1", "paired_crcns_hc1:<item>", "Buzsaki rat hippocampus (tetrode + patch)", "paired"),
    ("paired_kampff", "paired_kampff:<item>", "Kampff mouse cortex (32 ch + patch)", "paired"),
    ("paired_english", "paired_english:<item>", "English awake mouse (juxtacellular)", "paired"),
    ("paired_boyden", "paired_boyden:<item>", "Boyden mouse cortex (patch)", "paired"),
    ("paired_mea64c_yger", "paired_mea64c_yger:<item>", "Yger mouse retina (MEA + patch)", "paired"),
    ("paired_monotrode", "paired_monotrode:<item>", "subset above, single channel", "paired"),
)


def _json(rows) -> int:
    print(json.dumps(rows, indent=1))
    return 0


# ─── list adapters ───────────────────────────────────────────────────────────
def list_adapters(args) -> int:
    import_registries()
    from ... import adapter_registry
    found = []
    for name in sorted(adapter_registry):
        a = adapter_registry[name]
        ok, reason = a.available()
        if args.available_only and not ok:
            continue
        found.append({"adapter": name, "version": a.version, "available": bool(ok),
                      "reason": "" if ok else str(reason or "")})
    if args.json:
        return _json(found)
    rows = [(f["adapter"], f["version"], "available" if f["available"] else f"disabled: {f['reason']}")
            for f in found]
    print(table(rows, headers=("adapter", "version", "state")))
    print(f"\n{len(rows)} / {len(adapter_registry)} adapter(s)")
    return 0


# ─── list scorers ────────────────────────────────────────────────────────────
def list_scorers(args) -> int:
    import_registries()
    from ... import scorer_registry
    rows = []
    for name in sorted(scorer_registry):
        s = scorer_registry[name]
        rows.append((name, getattr(s, "__class__", type(s)).__name__))
    if args.json:
        return _json([{"scorer": n, "class": c} for n, c in rows])
    print(table(rows, headers=("scorer", "class")))
    print(f"\n{len(rows)} scorer(s)")
    return 0


# ─── list contracts ──────────────────────────────────────────────────────────
def list_contracts(args) -> int:
    import_registries()
    from ... import adapter_registry
    names = [args.adapter] if args.adapter else sorted(adapter_registry)
    missing = [n for n in names if n not in adapter_registry]
    if missing:
        eprint(f"ns3sb: unknown adapter(s): {missing}")
        return 1
    found = []
    for name in names:
        c = adapter_registry[name].contract
        found.append({"adapter": name, "contract": None if c is None else {
            "required_yaml": list(c.yaml_fields_required),
            "optional_yaml": list(c.yaml_fields_optional),
            "signal_space": c.recording.signal_space,
            "min_channels": c.recording.min_channels,
            "drift_aware": c.capabilities.drift_aware,
            "overlap_mode": c.capabilities.overlap_resolution,
            "gpu_required": c.capabilities.requires_gpu,     # was c.resources.gpu_required: no such field
            "gpu_vram_mb": c.resources.gpu_vram_mb,
        }})
    if args.json:
        return _json(found)
    for f in found:
        print(f"\n{f['adapter']}")
        c = f["contract"]
        if c is None:
            print("  (no contract declared)")
            continue
        for key, value in c.items():
            print(f"  {key + ':':16s}{value}")
    return 0


# ─── list corpora (the resolver's known prefixes) ────────────────────────────
def list_corpora(args) -> int:
    """Enumerate corpus-key prefixes the sorter_grid runner understands."""
    if args.json:
        return _json([{"prefix": p, "key": form, "description": " ".join(text.split("\n"))}
                      for p, form, text, _ in CORPORA])
    print("Known corpus-key prefixes (pass to --corpus / `ns3sb load`):")
    group = None
    for _, form, text, g in CORPORA:
        if g != group:
            print()
            group = g
        lines = text.split("\n")
        if len(form) <= 26:
            print(f"  {form:28s}{lines[0]}")
        else:
            print(f"  {form}")
            print(f"  {'':28s}{lines[0]}")
        for line in lines[1:]:
            print(f"  {'':28s}{line}")
    print()
    print("For paired recordings, discover <item> names with:")
    print("    ns3sb list datasets --study-set PAIRED_CRCNS_HC1")
    return 0


# ─── list study-sets (SpikeForest) ───────────────────────────────────────────
def list_study_sets(args) -> int:
    try:
        from ...corpus.spikeforest import PAIRED_STUDY_SETS, SYNTH_STUDY_SETS
    except ImportError as e:
        eprint("ns3sb: SpikeForest study-set metadata is not available.")
        eprint(f"  underlying error: {e}")
        eprint("  Likely cause: the paired-recordings loader "
               "(src/ns3_sort_bench/corpus/spikeforest.py) is still a stub on this branch.")
        return 1
    if args.json:
        return _json([{"study_set": k, "kind": "paired", "species": v["species"], "region": v["region"],
                       "ground_truth": v["gt"]} for k, v in PAIRED_STUDY_SETS.items()]
                     + [{"study_set": s, "kind": "synthetic"} for s in sorted(SYNTH_STUDY_SETS)])
    print("Paired (ground truth = simultaneous intracellular/juxtacellular cell):\n")
    rows = [(k, v["species"], v["region"], v["gt"]) for k, v in PAIRED_STUDY_SETS.items()]
    print(table(rows, headers=("study_set", "species", "region", "ground_truth")))
    print("\nSynthetic (ground truth = known injected spikes):\n")
    for s in sorted(SYNTH_STUDY_SETS):
        print(f"  {s}")
    return 0


# ─── list datasets (items in a SpikeForest study-set) ────────────────────────
def list_datasets(args) -> int:
    try:
        from ...corpus.spikeforest import list_recordings
    except ImportError as e:
        eprint(f"ns3sb: could not import ns3_sort_bench.corpus.spikeforest: {e}")
        return 1
    try:
        rows = list_recordings(study_set=args.study_set,
                               study_name=args.study_name)
    except ImportError as e:
        eprint(f"ns3sb: upstream dep missing: {e}")
        eprint("  pip install -e '.[spikeforest]'")
        return 2
    if not rows:
        eprint(f"ns3sb: no recordings for study_set={args.study_set!r}, study_name={args.study_name!r}")
        return 1
    cols = ("study_set_name", "study_name", "recording_name",
            "sampling_frequency", "num_channels", "duration_sec", "num_true_units")
    if args.json:
        return _json([{c: r[c] for c in cols} for r in rows])
    print(table([[r[c] for c in cols] for r in rows], headers=cols))
    print(f"\n{len(rows)} recording(s)")
    return 0


# ─── list runs (results under an output dir) ─────────────────────────────────
def list_runs(args) -> int:
    root = Path(args.dir)
    if not root.exists():
        eprint(f"ns3sb: no such directory: {root}")
        return 1
    found = []
    for p in sorted(root.rglob("scores.csv")):
        try:
            st = p.stat()
        except OSError:
            continue
        found.append((p, st.st_size / 1024.0, st.st_mtime))
    if not found:
        eprint(f"ns3sb: no scores.csv under {root}")
        return 1
    if args.json:
        return _json([{"run_dir": str(p.parent.resolve()), "scores_csv": str(p.resolve()),
                       "size_kb": round(kb, 1),
                       "modified": _dt.datetime.fromtimestamp(t).astimezone().isoformat(timespec="seconds")}
                      for p, kb, t in found])
    rows = [(str(p.parent.relative_to(root)) or ".", f"{kb:7.1f} KB", time_ago(t)) for p, kb, t in found]
    print(table(rows, headers=("run_dir", "scores.csv", "age")))
    print(f"\n{len(rows)} run(s)")
    return 0


def time_ago(ts: float) -> str:
    import time
    delta = time.time() - ts
    for unit, s in (("d", 86400), ("h", 3600), ("m", 60)):
        if delta >= s:
            return f"{int(delta // s)}{unit} ago"
    return f"{int(delta)}s ago"


# ─── argparse wiring ─────────────────────────────────────────────────────────
def register(subparsers) -> None:
    ap = subparsers.add_parser("list", help="list adapters / scorers / corpora / datasets / runs")
    sub = ap.add_subparsers(dest="list_what", required=True)

    def noun(name, fn, help_):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--json", action="store_true", help="a JSON list on stdout")
        p.set_defaults(fn=fn)
        return p

    a = noun("adapters", list_adapters, "installed sorter adapters")
    a.add_argument("--available-only", action="store_true", help="only the adapters that can run here")

    noun("scorers", list_scorers, "registered scorers")

    c = noun("contracts", list_contracts, "each adapter's declared Contract")
    c.add_argument("adapter", nargs="?", default=None,
                   help="one adapter name, or omit for all")

    noun("corpora", list_corpora, "corpus-key prefixes the runner understands")

    noun("study-sets", list_study_sets, "SpikeForest paired / synthetic study-sets")

    d = noun("datasets", list_datasets, "SpikeForest items in a study-set")
    d.add_argument("--study-set", required=True,
                   help="e.g. PAIRED_CRCNS_HC1, PAIRED_KAMPFF, SYNTH_MEAREC_TETRODE")
    d.add_argument("--study-name", default=None,
                   help="narrow to one study_name within the study-set")

    r = noun("runs", list_runs, "scored benchmark runs under a directory")
    r.add_argument("dir", nargs="?", default="runs", help="the directory searched for scores.csv")
