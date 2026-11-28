"""Parameter search for the non-fiber-kit sorters against a reference sort.

fiber-kit has its own search (``fiber-tune`` in fiber-kit: coordinate
ascent over a plan's knobs on a subset of chunks, then a confirm on the
whole session).  This is the same regime for every other adapter of the
bench (kilosort4, dartsort, mountainsort5, spykingcircus2, slay, ...):

SPEC (yaml; the bundled ones are ``configs/tune/<adapter>.yaml``)::

    name:      kilosort4                      # results go to <out>/
    adapter:   kilosort4
    corpus:    lab:/data/s.yaml:8:stderiv_C5:fc_unmix_t2_h   # or --corpus
    window_min: [30, 60]                      # minutes the SEARCH sorts; [] = all
    objective: "ari * n_matched_spikes / n_ref_spikes"
    scorers:   [pairwise, per_cell]
    passes:    2                              # coordinate-search passes
    min_gain:  0.005                          # smaller gains do not move the search
    set:   {run_kwargs.nblocks: 0}            # fixed for every trial
    start: {}                                 # where the search starts (default: the bench config)
    stages:                                   # knob groups, searched in this order
      - name: detection
        knobs: {run_kwargs.Th_universal: [7, 8, 9, 10, 11]}

KNOBS are dotted paths into the adapter's sort() keyword arguments:
``run_kwargs.<param>`` for the SpikeInterface sorters and DARTsort
(``run_kwargs.detection.method_kwargs.detect_threshold`` reaches into a
nested SpyKING CIRCUS 2 parameter), ``ks_kwargs.run_kwargs.<param>`` and
``slay_kwargs.<param>`` for SLAy.  Every trial sorts with the adapter's
full configured parameters plus the knobs; a nested parameter dict the
bench config does not hold is filled from the sorter's SpikeInterface
defaults first, since SpikeInterface replaces a dict parameter whole.

SEARCH.  Coordinate ascent, as fiber-tune: from ``start``, each knob in
turn is tried at each of its values with every other knob held at the
current best; a value is kept when it raises the objective by at least
``min_gain``.  Stages in spec order, then again (``passes``), stopping
early when a pass changes nothing.  Interactions between knobs are seen
only through the passes.

CONFIRM sorts the best few configurations on the WHOLE recording: a
window's ranking is a guide, the full run decides.  The winner is written
to ``<out>/best.yaml`` as the sorter's full keyword arguments, for
``ns3sb run --sorter-config <adapter>=<out>/best.yaml``.

Every trial is keyed by a hash of (adapter, version, corpus key, window,
kwargs) and appended to ``<out>/trials.jsonl`` with its metrics, and its
sort is saved under ``<out>/sorts/``; a stopped search resumes without
re-sorting, and ``ns3sb tune rescore`` scores every recorded trial again
(the reference may have been curated since).

METRICS are every value the scorers return, by their scores.csv names
(``ari``, ``purity``, ``completeness``, ``n_matched_spikes``,
``n_ref_spikes``, ``best_unit_accuracy_mean``, ``cells_ge_80``, ...) and
the summary's short names where they are identifiers (``iou``,
``recall``, ``prec``, ``n_cand``, ``n_spks``, ``n_match``, ``n_sp``).
The objective is an arithmetic expression over them (``+ - * /``,
numbers, ``min``, ``max``, ``abs``); a missing name or a NaN makes it
-inf.  The default, ARI weighted by the share of reference spikes
matched, does not reward a sort for detecting only the easy spikes.
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import hashlib
import json
import math
import operator
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

DEFAULT_OBJECTIVE = "ari * n_matched_spikes / n_ref_spikes"

# summary short names that are identifiers (review_cmd._METRIC_ALIASES)
METRIC_ALIASES = {
    "best_unit_accuracy_mean": "iou",
    "best_unit_recall_mean": "recall",
    "best_unit_precision_mean": "prec",
    "n_matched_spikes": "n_match",
    "n_cand_units": "n_cand",
    "n_cand_spikes": "n_spks",
    "n_ref_units": "n_ref",
    "n_ref_cells": "n_cells",
    "n_ref_spikes": "n_sp",
}

# Sorters fiber-tune covers; this search does not.
_FIBER_KIT = ("fiber_kit", "fiber_kit_session", "fiber_kit_no_deconv")


# ─── objective ──────────────────────────────────────────────────────────────
_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub,
           ast.Mult: operator.mul, ast.Div: operator.truediv}
_FUNCS = {"min": min, "max": max, "abs": abs}


def compile_objective(expr: str) -> Callable[[Mapping[str, float]], float]:
    """Safe arithmetic over metric names; -inf on a missing name or NaN."""
    tree = ast.parse(expr, mode="eval")

    def ev(node, m):
        if isinstance(node, ast.Expression):
            return ev(node.body, m)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in m:
                raise KeyError(node.id)
            return float(m[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return _BINOPS[type(node.op)](ev(node.left, m), ev(node.right, m))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = ev(node.operand, m)
            return -v if isinstance(node.op, ast.USub) else v
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _FUNCS and not node.keywords):
            return float(_FUNCS[node.func.id](*[ev(a, m) for a in node.args]))
        raise ValueError(f"objective: unsupported expression {ast.dump(node)[:60]}")

    ev(tree, {n.id: 1.0 for n in ast.walk(tree) if isinstance(n, ast.Name)})  # syntax check

    def objective(metrics: Mapping[str, float]) -> float:
        try:
            v = ev(tree, metrics)
        except (KeyError, ZeroDivisionError):
            return -math.inf
        return v if math.isfinite(v) else -math.inf

    return objective


def flat_metrics(values: Iterable[Mapping[str, float]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for vals in values:
        for k, v in vals.items():
            try:
                out[k] = float(v)
            except (TypeError, ValueError):
                continue
            if k in METRIC_ALIASES:
                out[METRIC_ALIASES[k]] = out[k]
    return out


# ─── kwargs ─────────────────────────────────────────────────────────────────
def deep_merge(base: Mapping, over: Mapping) -> dict:
    out = copy.deepcopy(dict(base))
    for k, v in over.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _si_defaults(si_name: str) -> dict:
    try:
        from spikeinterface.sorters import get_default_sorter_params
        return dict(get_default_sorter_params(si_name))
    except Exception:
        return {}


def base_sort_kwargs(adapter) -> Tuple[dict, Dict[str, dict]]:
    """The adapter's configured sort kwargs, and the SpikeInterface default
    parameters per kwargs section (to fill a nested dict a knob reaches)."""
    name = adapter.name
    if name == "slay":
        from .adapters import slay as _slay
        from . import adapter_registry
        ks = adapter_registry["kilosort4"]
        kw = {"ks_kwargs": {"run_kwargs": copy.deepcopy(dict(getattr(ks, "_run_kwargs", {})))},
              "slay_kwargs": copy.deepcopy(dict(_slay._SLAY_MERGE_DEFAULTS))}
        return kw, {"ks_kwargs.run_kwargs": _si_defaults("kilosort4")}
    if name == "dartsort":
        from .adapters import dartsort as _ds
        return {"run_kwargs": copy.deepcopy(dict(_ds._DARTSORT_RUN_KWARGS))}, {}
    run_kw = copy.deepcopy(dict(getattr(adapter, "_run_kwargs", {}) or {}))
    si_name = getattr(adapter, "_si_name", None)
    return {"run_kwargs": run_kw}, ({"run_kwargs": _si_defaults(si_name)} if si_name else {})


def set_path(kw: dict, path: str, value: Any, defaults: Mapping[str, dict]) -> None:
    """Set a dotted *path* in *kw*.  When the path enters a nested dict of a
    section with SpikeInterface defaults, that dict is first completed from
    them, since SpikeInterface replaces a dict parameter whole."""
    parts = path.split(".")
    for sect, dflt in defaults.items():
        sp = sect.split(".")
        if parts[:len(sp)] == sp and len(parts) > len(sp) + 1:
            top = parts[len(sp)]
            node = kw
            for p in sp:
                node = node.setdefault(p, {})
            if isinstance(dflt.get(top), Mapping):
                node[top] = deep_merge(dflt[top], node.get(top) or {})
    node = kw
    for p in parts[:-1]:
        if not isinstance(node.get(p), dict):
            node[p] = {}
        node = node[p]
    node[parts[-1]] = copy.deepcopy(value)


def trial_kwargs(adapter, params: Mapping[str, Any]) -> dict:
    kw, dflt = base_sort_kwargs(adapter)
    for path in sorted(params):
        set_path(kw, path, params[path], dflt)
    return kw


# ─── spec ───────────────────────────────────────────────────────────────────
@dataclass
class TuneSpec:
    name: str
    adapter: str
    corpus: str = ""
    window_min: List[float] = field(default_factory=list)
    objective: str = DEFAULT_OBJECTIVE
    scorers: List[str] = field(default_factory=lambda: ["pairwise", "per_cell"])
    passes: int = 2
    min_gain: float = 0.005
    set: Dict[str, Any] = field(default_factory=dict)
    start: Dict[str, Any] = field(default_factory=dict)
    stages: List[Dict[str, Any]] = field(default_factory=list)
    path: str = ""

    @classmethod
    def load(cls, path: str) -> "TuneSpec":
        import yaml
        with open(path) as f:
            d = yaml.safe_load(f) or {}
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d and k != "path"}
        spec = cls(**known, path=os.path.abspath(path))
        if not spec.adapter:
            raise ValueError(f"{path}: no adapter")
        if spec.adapter in _FIBER_KIT:
            raise ValueError(f"{spec.adapter}: tune fiber-kit with fiber-tune "
                             "(fiber-kit's own search) or `ns3sb fk-sweep`")
        compile_objective(spec.objective)
        for st in spec.stages:
            if not isinstance(st.get("knobs"), Mapping) or not st["knobs"]:
                raise ValueError(f"{path}: stage {st.get('name')!r} has no knobs")
            for k, vals in st["knobs"].items():
                if not isinstance(vals, list) or not vals:
                    raise ValueError(f"{path}: knob {k} needs a list of values")
        return spec

    def knobs(self) -> List[Tuple[str, str, List[Any]]]:
        return [(st.get("name", f"stage{i}"), k, list(v))
                for i, st in enumerate(self.stages) for k, v in st["knobs"].items()]


def bundled_spec_path(adapter_name: str) -> str:
    from importlib import resources
    return str(resources.files("ns3_sort_bench.configs").joinpath("tune", f"{adapter_name}.yaml"))


def resolve_spec(arg: str) -> str:
    """A spec path, or the bare name of an adapter with a bundled spec."""
    if os.path.exists(arg):
        return arg
    p = bundled_spec_path(arg)
    if os.path.exists(p):
        return p
    raise FileNotFoundError(f"{arg}: no such spec file and no bundled configs/tune/{arg}.yaml")


# ─── recording window / reference ──────────────────────────────────────────
def window_frames(recording, window_min: List[float]) -> Tuple[int, int]:
    n = int(recording.get_num_samples(0))
    if not window_min:
        return 0, n
    fs = float(recording.get_sampling_frequency())
    a, b = (float(window_min[0]), float(window_min[1]))
    s, e = max(0, int(round(a * 60 * fs))), min(n, int(round(b * 60 * fs)))
    if e <= s:
        raise ValueError(f"window {window_min} min is empty for a {n / fs / 60:.1f}-min recording")
    return s, e


def window_reference(ref, start: int, end: int):
    """The reference's spikes in [start, end), shifted to the window's frame 0."""
    from ._base import SortedResult
    st = {}
    for u in ref.unit_ids:
        t = np.asarray(ref.spike_times[u], np.int64)
        t = t[(t >= start) & (t < end)] - start
        if t.size:
            st[u] = t
    return SortedResult(unit_ids=sorted(st), spike_times=st,
                        sampling_rate=ref.sampling_rate, adapter=ref.adapter,
                        corpus_item=ref.corpus_item, adapter_version=ref.adapter_version)


# ─── trials ─────────────────────────────────────────────────────────────────
def trial_key(adapter, corpus_key: str, window: Tuple[int, int], kw: Mapping) -> str:
    blob = json.dumps([adapter.name, adapter.version, corpus_key, list(window), kw],
                      sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


class Tuner:
    """Runs and records the trials of one spec on one corpus."""

    def __init__(self, spec: TuneSpec, corpus_key: str, out_dir: str, *,
                 n_jobs: Optional[int] = None, log=print,
                 resolve_corpus=None, adapters=None, scorers=None):
        from . import adapter_registry, scorer_registry
        if resolve_corpus is None:
            from .runners.sorter_grid import _resolve_corpus as resolve_corpus
        self.spec, self.corpus_key, self.out = spec, corpus_key, out_dir
        self.log, self.n_jobs = log, n_jobs
        self.adapter = (adapters or adapter_registry)[spec.adapter]
        self.scorers = [(scorers or scorer_registry)[n] for n in spec.scorers]
        self.objective = compile_objective(spec.objective)
        self.corpus = resolve_corpus(corpus_key)
        if self.corpus.ground_truth is None:
            raise ValueError(f"{corpus_key}: no reference to tune against")
        os.makedirs(out_dir, exist_ok=True)
        self.trials_path = os.path.join(out_dir, "trials.jsonl")
        self.records: Dict[str, dict] = {}
        if os.path.exists(self.trials_path):
            with open(self.trials_path) as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        self.records[r["key"]] = r

    def _append(self, rec: dict) -> None:
        self.records[rec["key"]] = rec
        with open(self.trials_path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def score(self, cand, ref) -> Dict[str, float]:
        return flat_metrics(sc(ref, cand).values for sc in self.scorers)

    def run(self, params: Mapping[str, Any], *, phase: str, whole: bool = False) -> dict:
        """Sort with *params* (window, or the whole recording) and score it."""
        from .sort_store import save_sort
        rec = self.corpus.recording
        win = window_frames(rec, [] if whole else self.spec.window_min)
        params = {**self.spec.set, **params}
        kw = trial_kwargs(self.adapter, params)
        key = trial_key(self.adapter, self.corpus_key, win, kw)
        if key in self.records and "error" not in self.records[key]:
            return self.records[key]
        sub = rec if win == (0, int(rec.get_num_samples(0))) else rec.frame_slice(*win)
        ref = window_reference(self.corpus.ground_truth, *win)
        t0 = time.time()
        rec_out = dict(key=key, phase=phase, adapter=self.adapter.name,
                       version=self.adapter.version, corpus=self.corpus_key,
                       window=list(win), params=dict(params), kwargs=kw)
        try:
            cand = self.adapter.sort(sub, corpus_name=self.corpus.name,
                                     n_jobs=self.n_jobs, **copy.deepcopy(kw))
        except Exception as e:
            rec_out.update(error=f"{type(e).__name__}: {e}", objective=-math.inf,
                           wall_time_s=time.time() - t0)
            self._append(rec_out)
            self.log(f"    {key} FAILED: {rec_out['error']}")
            return rec_out
        cand = dataclasses.replace(cand, corpus_item=f"{self.corpus.name}@{key}",
                                   adapter=self.adapter.name)
        save_sort(self.out, cand)
        m = self.score(cand, ref)
        rec_out.update(metrics=m, objective=self.objective(m),
                       n_units=cand.n_units(), wall_time_s=time.time() - t0)
        self._append(rec_out)
        return rec_out

    # coordinate ascent ------------------------------------------------------
    def search(self, max_trials: Optional[int] = None) -> dict:
        cur = dict(self.spec.start)
        best = self.run(cur, phase="search")
        self._report("start", cur, best)
        n = 1
        for p in range(max(1, self.spec.passes)):
            moved = False
            for stage, knob, values in self.spec.knobs():
                for v in values:
                    if knob in cur and _same(cur[knob], v):
                        continue
                    if max_trials is not None and n >= max_trials:
                        self.log(f"[tune] stopped at --max-trials {max_trials}")
                        return self._finish(cur, best)
                    trial = {**cur, knob: v}
                    r = self.run(trial, phase="search")
                    n += 1
                    self._report(f"pass {p + 1} {stage} {knob}={v}", trial, r)
                    if r["objective"] >= best["objective"] + self.spec.min_gain:
                        cur, best, moved = trial, r, True
            if not moved:
                break
        return self._finish(cur, best)

    def _finish(self, cur, best) -> dict:
        self.log(f"[tune] best on the window: {best['objective']:.4f}  {cur}")
        self.write_best(best, note="search (window)")
        return best

    def _report(self, label, params, r) -> None:
        o = r.get("objective", -math.inf)
        m = r.get("metrics", {})
        extra = "  ".join(f"{k}={m[k]:.3f}" for k in ("ari", "purity", "completeness",
                                                     "iou") if k in m)
        self.log(f"  {label:<48} obj={o:8.4f}  units={r.get('n_units', '-')}  {extra}"
                 + (f"  ERROR {r['error']}" if "error" in r else ""))

    def top(self, k: int, phase: str = "search") -> List[dict]:
        seen, out = set(), []
        for r in sorted((r for r in self.records.values()
                         if r.get("phase") == phase and "error" not in r),
                        key=lambda r: -r["objective"]):
            sig = json.dumps(r["params"], sort_keys=True, default=str)
            if sig not in seen:
                seen.add(sig)
                out.append(r)
            if len(out) >= k:
                break
        return out

    def confirm(self, top: int = 3) -> Optional[dict]:
        cands = self.top(top)
        if not cands:
            self.log("[tune] nothing to confirm: run `search` first")
            return None
        results = []
        for r in cands:
            c = self.run(r["params"], phase="confirm", whole=True)
            self._report(f"confirm {r['key']} (window {r['objective']:.4f})", r["params"], c)
            results.append(c)
        ok = [c for c in results if "error" not in c]
        if not ok:
            return None
        best = max(ok, key=lambda c: c["objective"])
        self.write_best(best, note="confirm (whole recording)")
        return best

    def write_best(self, rec: dict, note: str) -> str:
        import yaml
        path = os.path.join(self.out, "best.yaml")
        with open(path, "w") as f:
            f.write(f"# ns3sb tune {self.spec.name}: best {note}\n"
                    f"# objective {self.spec.objective} = {rec['objective']:.4f}\n"
                    f"# corpus {self.corpus_key}, trial {rec['key']}\n"
                    f"# knobs: {json.dumps(rec['params'], default=str)}\n"
                    f"# use: ns3sb run --sorter-config {self.adapter.name}={path}\n")
            yaml.safe_dump(rec["kwargs"], f, sort_keys=False)
        return path

    def rescore(self) -> int:
        """Score every recorded trial's saved sort against the reference now."""
        from .sort_store import load_sort
        n = 0
        for key, r in list(self.records.items()):
            if "error" in r:
                continue
            cand = load_sort(self.out, f"{self.corpus.name}@{key}", self.adapter.name)
            if cand is None:
                continue
            ref = window_reference(self.corpus.ground_truth, *r["window"])
            m = self.score(cand, ref)
            self._append({**r, "metrics": m, "objective": self.objective(m),
                          "rescored": time.strftime("%Y-%m-%dT%H:%M:%S")})
            n += 1
        return n


def _same(a, b) -> bool:
    try:
        return a == b or (isinstance(a, (int, float)) and isinstance(b, (int, float))
                          and float(a) == float(b))
    except Exception:
        return False


def load_sorter_config(path: str) -> dict:
    """A --sorter-config file: the sort() keyword arguments (best.yaml)."""
    import yaml
    with open(path) as f:
        d = yaml.safe_load(f) or {}
    if not isinstance(d, dict):
        raise ValueError(f"{path}: expected a mapping of sort() keyword arguments")
    return d
