"""Base types for ns3-sort-bench.

Public:
    SortedResult  — frozen record of one sorter's output
    SorterAdapter — ABC every sorter adapter subclasses; carries a Contract
    Scorer        — ABC every metric subclasses
    ScoreResult   — Scorer output
    Corpus        — recording + ground truth
    BenchmarkRun  — orchestrator (corpus × adapter × scorer grid)
    measure_runtime — contextmanager for wall-time + peak-RSS
    adapter_registry, scorer_registry — populated by self-registering modules
"""
from __future__ import annotations

import json
import os
import resource
import time
import traceback
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from .contracts import Contract


adapter_registry: Dict[str, "SorterAdapter"] = {}
scorer_registry: Dict[str, "Scorer"] = {}


def _register(registry, obj, name=None):
    key = name or getattr(obj, "name", obj.__class__.__name__)
    if key in registry:
        raise KeyError(f"duplicate registration: {key} (existing: {registry[key]})")
    registry[key] = obj
    return obj


# ─── SortedResult ────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class SortedResult:
    """One sorter's output on one corpus item.  Frozen; pass by reference.

    See `ns3_sort_bench.contracts.OutputSchema` for the fields' semantics —
    the adapter's Contract declares what shape THIS SortedResult will have.
    """
    unit_ids: Sequence[int]
    spike_times: Mapping[int, np.ndarray]
    sampling_rate: float
    adapter: str
    corpus_item: str
    adapter_version: str = ""
    templates: Optional[np.ndarray] = None
    channels: Optional[Sequence[int]] = None
    wall_time_s: float = 0.0
    peak_rss_mb: float = 0.0
    extras: Mapping[str, Any] = field(default_factory=dict)

    def n_units(self) -> int: return len(self.unit_ids)
    def n_spikes(self) -> int: return int(sum(len(t) for t in self.spike_times.values()))

    def dropped_reserved(self) -> "SortedResult":
        """Drop Klusters-convention IDs 0 (artefact) and 1 (noise)."""
        keep = [u for u in self.unit_ids if int(u) >= 2]
        return SortedResult(
            unit_ids=keep,
            spike_times={u: self.spike_times[u] for u in keep if u in self.spike_times},
            sampling_rate=self.sampling_rate,
            adapter=self.adapter, corpus_item=self.corpus_item,
            adapter_version=self.adapter_version, templates=self.templates,
            channels=self.channels, wall_time_s=self.wall_time_s,
            peak_rss_mb=self.peak_rss_mb, extras=dict(self.extras),
        )

    def to_meta(self) -> dict:
        return dict(
            adapter=self.adapter, corpus_item=self.corpus_item,
            adapter_version=self.adapter_version,
            n_units=self.n_units(), n_spikes=self.n_spikes(),
            wall_time_s=round(self.wall_time_s, 3),
            peak_rss_mb=round(self.peak_rss_mb, 1),
            extras=dict(self.extras),
        )


# ─── unit-ID offset for SpikeInterface sortings ─────────────────────────────
# Klusters convention reserves cluster IDs 0 (artefact) and 1 (noise/MUA);
# SortedResult.dropped_reserved() — and therefore every scorer — discards
# them.  SpikeInterface sorters number units from 0 (kilosort4, dartsort,
# tridesclous2, spykingcircus2) or 1 (mountainsort5), so passing their IDs
# through raw silently threw away a sorter's first one or two real units.
# Every SI-wrapped adapter shifts IDs by this offset at the boundary, the
# same thing botm_ref already does.
KLUSTERS_UNIT_ID_OFFSET = 2


def si_sorting_to_spike_times(sorting) -> "tuple[dict, dict]":
    """Read a SpikeInterface BaseSorting into ``(spike_times, id_map)``.

    `spike_times` is keyed by ``rank + KLUSTERS_UNIT_ID_OFFSET`` — units are
    renumbered contiguously from 2 in the sorter's own unit order, so no
    sorter unit can land on a reserved ID whatever its native IDs are
    (ints from 0 or 1, or string IDs).  `id_map` maps new ID → the sorter's
    original unit ID, for tracing a unit back to the sorter's own output.
    """
    spike_times: dict = {}
    id_map: dict = {}
    for rank, u in enumerate(sorting.get_unit_ids()):
        new = rank + KLUSTERS_UNIT_ID_OFFSET
        spike_times[new] = np.asarray(sorting.get_unit_spike_train(u), np.int64)
        id_map[new] = u.item() if hasattr(u, "item") else u
    return spike_times, id_map


# ─── SorterAdapter ───────────────────────────────────────────────────────────
class SorterAdapter(ABC):
    """One method per sorter.  Each subclass:

    1. Sets `name` (unique registry key)
    2. Declares a module-level `CONTRACT` of type Contract
    3. Implements `.sort(recording, **kwargs) -> SortedResult`
    4. Implements `.available() -> (bool, str)` — reports dependency state

    The `contract` property returns the module's CONTRACT; the harness
    uses it to pre-validate (yaml, recording) before each sort.
    """
    name: str = ""

    @property
    @abstractmethod
    def contract(self) -> Contract:
        """The adapter's formal interface declaration.  Must be the same
        Contract instance across calls (used for identity in dashboards)."""
        ...

    @property
    def version(self) -> str:
        """Upstream package version string (what adapter.sort will invoke)."""
        return "unknown"

    @abstractmethod
    def sort(self, recording, *, ns3_yaml: Optional[Mapping[str, Any]] = None,
             ground_truth_res: Optional[np.ndarray] = None,
             **kwargs) -> SortedResult:
        """Run the sorter.  `ns3_yaml`, when given, is the parsed session
        yaml; the harness also hands it to validate_yaml BEFORE this call."""
        ...

    def available(self) -> tuple[bool, str]:
        """Default: available.  Override to probe for optional deps / GPU."""
        return True, ""


# ─── Scorer ─────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class ScoreResult:
    scorer: str
    corpus_item: str
    reference_adapter: str
    candidate_adapter: str
    values: Mapping[str, float]
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_rows(self) -> List[dict]:
        base = dict(scorer=self.scorer, corpus_item=self.corpus_item,
                    reference_adapter=self.reference_adapter,
                    candidate_adapter=self.candidate_adapter)
        return [{**base, "metric": k, "value": float(v)}
                for k, v in self.values.items()]


class Scorer(ABC):
    name: str = ""

    @abstractmethod
    def __call__(self, reference: SortedResult, candidate: SortedResult,
                 **kwargs) -> ScoreResult:
        ...


# ─── Corpus ─────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Corpus:
    """One corpus item: recording + ground truth + (optionally) the ns3
    yaml dict the harness uses to validate adapter contracts against."""
    name: str
    recording: Any
    ground_truth: SortedResult
    description: str = ""
    kind: str = "lab"
    ns3_yaml: Optional[Mapping[str, Any]] = None
    extras: Mapping[str, Any] = field(default_factory=dict)


# ─── runtime measurement ────────────────────────────────────────────────────
@contextmanager
def measure_runtime():
    out: dict = {}
    t0 = time.perf_counter()
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    try:
        yield out
    finally:
        out["wall_time_s"] = time.perf_counter() - t0
        rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux: ru_maxrss is kilobytes; macOS: bytes
        rss_mb = (max(rss0, rss1) / 1024.0) if rss1 > 1e5 \
                  else (max(rss0, rss1) / (1024.0 * 1024.0))
        out["peak_rss_mb"] = rss_mb


def _as_dict(obj):
    """Shallow dataclass → dict; preserves nested frozen dataclasses."""
    return {k: getattr(obj, k) for k in obj.__dataclass_fields__}


def _adapter_family(name: str) -> str:
    """``fiber_kit@fc_session`` → ``fiber_kit``; plain names unchanged."""
    return str(name).split("@", 1)[0]


def _write_outputs(pd, output_dir, rows, sort_summaries):
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, "scores.csv"), index=False)
    with open(os.path.join(output_dir, "sort_summaries.json"), "w") as f:
        json.dump(sort_summaries, f, indent=2, default=str)
    return df


# ─── BenchmarkRun ───────────────────────────────────────────────────────────
@dataclass
class BenchmarkRun:
    """Orchestrates (corpus × adapter × scorer) grids.  Each adapter's
    Contract is validated against (ns3_yaml, recording) before the sort;
    violations produce a skip with reasons.

    `adapter_kwargs` is forwarded to every `adapter.sort()` call.  Adapters
    ignore keys they don't know.  Current contract:

        fk_artifacts_dir : str  — the fiber-kit family places its per-sort
                                   session dir at
                                   `<fk_artifacts_dir>/<corpus_item_slug>/`
                                   and does not delete it afterwards.
                                   Wired from `ns3sb set keep-fk-artifacts`.
    """
    output_dir: str = "runs"
    corpora: List[Corpus] = field(default_factory=list)
    adapters: List[SorterAdapter] = field(default_factory=list)
    scorers: List[Scorer] = field(default_factory=list)
    verbose: bool = True
    adapter_kwargs: Mapping[str, Any] = field(default_factory=dict)
    # When true, after every corpus item is fully sorted, write a
    # stand-alone Klusters-openable session for each adapter (plus the
    # ground truth) at `<output_dir>/klusters/<item>/<adapter>/` via
    # `ns3_sort_bench.klusters_export.export_klusters_session`.  Requires
    # neurosuite-3's `ndm_extractspikes` and `ndm_pca` on PATH.
    export_klusters: bool = False
    # When true, an (item, adapter) pair that already has a successful
    # sort in <output_dir>/sort_summaries.json is not sorted again: its
    # earlier rows in scores.csv and its summaries (stage results
    # included) are carried into this run's output.  Failed pairs are
    # retried.  With export_klusters, a skipped pair with no Klusters
    # session is exported from its saved sort (sorts/<item>/<adapter>.npz);
    # one with neither is sorted again.  Wired from `ns3sb run --skip-done`.
    skip_done: bool = False
    # Per-adapter sort() keyword arguments on top of adapter_kwargs, e.g. a
    # tuned `run_kwargs` from `ns3sb tune` (best.yaml).  Wired from
    # `ns3sb run --sorter-config <adapter>=<file>`.
    sorter_configs: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def _sort_kwargs(self, name: str) -> Dict[str, Any]:
        kw = dict(self.adapter_kwargs)
        for k, v in (self.sorter_configs.get(name) or {}).items():
            kw[k] = v
        return kw

    def add_corpus(self, c: Corpus) -> "BenchmarkRun":
        self.corpora.append(c); return self

    def add_adapter(self, a: SorterAdapter) -> "BenchmarkRun":
        self.adapters.append(a); return self

    def add_scorer(self, s: Scorer) -> "BenchmarkRun":
        self.scorers.append(s); return self

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[ns3-sort-bench] {msg}", flush=True)

    def _carry_over_prior(self, pd):
        """Rows and summaries from an earlier run in output_dir to keep.

        Returns ``(rows, summaries, done)``.  ``done`` holds the
        (item, adapter) pairs of this run's grid that already sorted
        without error; they are skipped.  Everything else from the
        earlier run is kept too (other items, other adapters), except
        the pairs this run sorts again, whose old rows would otherwise
        be duplicated.
        """
        summ_path = os.path.join(self.output_dir, "sort_summaries.json")
        scores_path = os.path.join(self.output_dir, "scores.csv")
        if not os.path.exists(summ_path):
            return [], [], set()
        with open(summ_path) as f:
            prior_summaries = json.load(f)
        prior_rows: List[dict] = []
        if os.path.exists(scores_path) and os.path.getsize(scores_path) > 1:
            # keep_default_na=False: an item or adapter named "None"
            # must not come back as NaN (see the corpus_item note in go()).
            prior_rows = pd.read_csv(
                scores_path, keep_default_na=False).to_dict("records")

        grid = {(c.name, a.name) for c in self.corpora for a in self.adapters}
        done = {(s.get("corpus_item"), s.get("adapter"))
                for s in prior_summaries
                if "error" not in s and "@" not in str(s.get("adapter", ""))}
        done &= grid
        if self.export_klusters:
            # A finished pair with no Klusters session is exported from its
            # saved sort (sorts/<item>/<adapter>.npz).  Only a pair with
            # neither (from before sorts were saved) is sorted again.
            from .klusters_export import exported_session_exists
            from .sort_store import sort_path
            done = {(item, name) for item, name in done
                    if exported_session_exists(self.output_dir, item, name)
                    or os.path.exists(sort_path(self.output_dir, item, name))}
        rerun = grid - done

        summaries = [s for s in prior_summaries
                     if (s.get("corpus_item"),
                         _adapter_family(s.get("adapter", ""))) not in rerun]
        rows = [r for r in prior_rows
                if (r.get("corpus_item"),
                    _adapter_family(r.get("candidate_adapter", ""))) not in rerun]
        return rows, summaries, done

    def _export_saved(self, corpus, name, sort_summaries, export):
        """Export a skipped pair's saved sorts that have no Klusters session."""
        from .klusters_export import exported_session_exists
        from .sort_store import load_sort
        names = [s["adapter"] for s in sort_summaries
                 if s.get("corpus_item") == corpus.name
                 and _adapter_family(s.get("adapter", "")) == name]
        names = [n for n in names
                 if not exported_session_exists(self.output_dir, corpus.name, n)]
        results = {}
        for n in names:
            r = load_sort(self.output_dir, corpus.name, n)
            if r is not None:
                results[n] = r
        if results:
            self._log(f"    exporting saved sorts: {', '.join(results)}")
            export(list(results), results)

    def go(self):
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("ns3-sort-bench requires pandas")

        os.makedirs(self.output_dir, exist_ok=True)
        rows: List[dict] = []
        sort_summaries: List[dict] = []
        done: set = set()
        if self.skip_done:
            rows, sort_summaries, done = self._carry_over_prior(pd)

        def checkpoint():
            # Written after every adapter, so a crash or a kill part-way
            # through keeps what finished, and --skip-done can resume.
            _write_outputs(pd, self.output_dir, rows, sort_summaries)

        for corpus in self.corpora:
            self._log(f"corpus: {corpus.name} ({corpus.kind})")
            ref = corpus.ground_truth
            # Successful candidates for THIS corpus, keyed by adapter name.
            candidates_for_corpus: Dict[str, SortedResult] = {}
            # The ground truth is exported along with the first sorter.
            gt_exported = False

            # ns3 preprocessing first: one shared bandpassed .fil/.dat/.yaml
            # per item, before any sorter runs, so every
            # klusters_<sorter>/<item>/ export links the same physical file.
            if self.export_klusters:
                try:
                    from .klusters_export import prepare_shared_session
                    shared = prepare_shared_session(self.output_dir, corpus)
                    self._log(f"  shared preprocessing: {shared}.fil")
                except Exception as e:
                    self._log(f"  shared preprocessing FAILED: "
                              f"{type(e).__name__}: {e}")

            def export(names, results):
                nonlocal gt_exported
                try:
                    from .klusters_export import export_klusters_session
                    sess_dirs = export_klusters_session(
                        self.output_dir, corpus,
                        {n: results[n] for n in names},
                        include_ground_truth=not gt_exported,
                    )
                    gt_exported = True
                    for sd in sess_dirs:
                        self._log(f"    klusters session: {sd}")
                except Exception as e:
                    self._log(f"    klusters export FAILED: "
                              f"{type(e).__name__}: {e}")

            for adapter in self.adapters:
                if (corpus.name, adapter.name) in done:
                    self._log(f"  skipping {adapter.name}: already ran "
                              f"(scores kept from {self.output_dir})")
                    if self.export_klusters:
                        self._export_saved(corpus, adapter.name,
                                           sort_summaries, export)
                    continue
                ok, reason = adapter.available()
                if not ok:
                    self._log(f"  skipping {adapter.name}: {reason}")
                    continue

                # Contract validation
                if corpus.ns3_yaml is not None:
                    contract_ok, contract_reasons = adapter.contract.validate(
                        corpus.ns3_yaml, corpus.recording,
                    )
                    if not contract_ok:
                        self._log(f"  skipping {adapter.name}: contract: "
                                  + "; ".join(contract_reasons))
                        sort_summaries.append(dict(
                            corpus_item=corpus.name, adapter=adapter.name,
                            error="contract-violation", reasons=contract_reasons,
                        ))
                        continue

                self._log(f"  running {adapter.name} v{adapter.version}...")
                try:
                    with measure_runtime() as rt:
                        candidate = adapter.sort(
                            corpus.recording, ns3_yaml=corpus.ns3_yaml,
                            corpus_name=corpus.name,
                            **self._sort_kwargs(adapter.name),
                        )
                    # The corpus is the authoritative source of the item name
                    # (it drives the task list on the ref side too), so
                    # override whatever the adapter set.  Fixes a class of bugs
                    # where an adapter falls back to None/"None"/a tmp path —
                    # pandas's default `na_values` contains "None", so a row
                    # written with `corpus_item="None"` read back as NaN and
                    # silently vanished from pivots.
                    candidate = SortedResult(**{
                        **_as_dict(candidate),
                        "corpus_item": corpus.name,
                        "wall_time_s": rt["wall_time_s"],
                        "peak_rss_mb": rt["peak_rss_mb"],
                    })
                except Exception as e:
                    self._log(f"    FAILED: {type(e).__name__}: {e}")
                    sort_summaries.append(dict(
                        corpus_item=corpus.name, adapter=adapter.name,
                        error=f"{type(e).__name__}: {e}",
                        traceback=traceback.format_exc(limit=8),
                    ))
                    checkpoint()
                    continue

                sort_summaries.append(candidate.to_meta())
                self._log(f"    {candidate.n_units()} units, "
                          f"{candidate.n_spikes():,} spikes, "
                          f"{candidate.wall_time_s:.1f}s, "
                          f"{candidate.peak_rss_mb:.0f} MB")
                candidates_for_corpus[adapter.name] = candidate

                for scorer in self.scorers:
                    try:
                        rows.extend(scorer(ref, candidate).to_rows())
                    except Exception as e:
                        self._log(f"    scorer {scorer.name} FAILED: {type(e).__name__}: {e}")

                # Multi-stage results: an adapter may attach additional
                # SortedResults for scoreable intermediate sort stages via
                # `extras["stage_results"]` (dict of {stage_tag → SortedResult})
                # — today fiber_kit does this for the embedded pipeline's
                # fc_session / fc_polish / fc_clean / fc_xcm
                # intermediates.  Each
                # one scores like a distinct adapter with name
                # "<adapter>@<stage_tag>", feeds into the same rows and
                # klusters export, but shares the parent's corpus_item.
                stage_results = (candidate.extras.get("stage_results")
                                  if isinstance(candidate.extras, Mapping)
                                  else None) or {}
                for stage_tag, stage_result in stage_results.items():
                    stage_name = f"{adapter.name}@{stage_tag}"
                    stage_result = SortedResult(**{
                        **_as_dict(stage_result),
                        "corpus_item": corpus.name,
                        # Intermediate stages inherit the parent sort's
                        # wall time: they were written as side effects of
                        # one fiber-pipeline run, not timed separately.
                        "wall_time_s": candidate.wall_time_s,
                        "peak_rss_mb": candidate.peak_rss_mb,
                    })
                    sort_summaries.append(stage_result.to_meta())
                    self._log(f"    stage {stage_tag}: "
                              f"{stage_result.n_units()} units, "
                              f"{stage_result.n_spikes():,} spikes")
                    candidates_for_corpus[stage_name] = stage_result
                    for scorer in self.scorers:
                        try:
                            rows.extend(scorer(ref, stage_result).to_rows())
                        except Exception as e:
                            self._log(f"    stage {stage_tag} scorer "
                                      f"{scorer.name} FAILED: "
                                      f"{type(e).__name__}: {e}")
                names = [adapter.name] + [f"{adapter.name}@{t}"
                                          for t in stage_results]
                # The sort itself, so --skip-done can export or rescore it
                # later without sorting again.
                from .sort_store import save_sort
                for n in names:
                    try:
                        save_sort(self.output_dir, candidates_for_corpus[n])
                    except Exception as e:
                        self._log(f"    saving sort {n} FAILED: "
                                  f"{type(e).__name__}: {e}")
                checkpoint()

                # Klusters sessions for this sorter (and its stages) right
                # away, not after the last sorter: they show up as each
                # sort finishes and survive a later crash.
                if self.export_klusters:
                    export(names, candidates_for_corpus)

        df = _write_outputs(pd, self.output_dir, rows, sort_summaries)
        self._log(f"wrote {os.path.join(self.output_dir, 'scores.csv')} ({len(rows)} rows)")
        return df
