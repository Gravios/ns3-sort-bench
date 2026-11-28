"""ns3sb tune: the search regime for the non-fiber-kit sorters."""
import math

import numpy as np
import pytest
import yaml

from ns3_sort_bench._base import BenchmarkRun, Corpus, SortedResult
from ns3_sort_bench.tuning import (
    TuneSpec, Tuner, bundled_spec_path, compile_objective, set_path,
    window_reference,
)

FS = 1000.0


class _Rec:
    """Just enough of a recording: length, rate, a frame slice."""
    def __init__(self, n):
        self.n = n
    def get_num_samples(self, seg=0):
        return self.n
    def get_sampling_frequency(self):
        return FS
    def frame_slice(self, s, e):
        return _Rec(e - s)


def _gt(n):
    # two units, alternating spikes every 10 frames
    t = np.arange(0, n, 10)
    return SortedResult(unit_ids=[2, 3], spike_times={2: t[::2], 3: t[1::2]},
                        sampling_rate=FS, adapter="gt", corpus_item="item")


class ThrAdapter:
    """A 'sorter' whose output is the reference when thr == 5; the further
    thr is from 5, the more spikes it puts in the wrong unit."""
    name, version, calls = "fake_sorter", "1", 0
    _run_kwargs = {"thr": 9, "keep": "x"}

    def sort(self, rec, *, run_kwargs=None, corpus_name="", n_jobs=None, **kw):
        ThrAdapter.calls += 1
        rk = {**self._run_kwargs, **(run_kwargs or {})}
        n = rec.get_num_samples()
        t = np.arange(0, n, 10)
        lab = np.where(np.arange(t.size) % 2 == 0, 2, 3)
        wrong = min(t.size, abs(int(rk["thr"]) - 5) * (t.size // 10))
        lab[:wrong] = 2
        st = {u: t[lab == u] for u in (2, 3) if (lab == u).any()}
        return SortedResult(unit_ids=sorted(st), spike_times=st, sampling_rate=FS,
                            adapter=self.name, corpus_item=corpus_name)


class MatchScorer:
    name = "match"
    def __call__(self, ref, cand, **kw):
        class R:  # minimal ScoreResult stand-in
            pass
        r = R()
        good = sum(np.intersect1d(ref.spike_times.get(u, []), cand.spike_times.get(u, [])).size
                   for u in ref.unit_ids)
        r.values = {"ari": good / max(1, ref.n_spikes()), "n_matched_spikes": float(ref.n_spikes()),
                    "n_ref_spikes": float(ref.n_spikes()),
                    "n_ref_in_window": float(ref.n_spikes())}
        return r


def _spec(tmp_path, **over):
    d = dict(name="t", adapter="fake_sorter", window_min=[0.5, 1.5],
             objective="ari", scorers=["match"], passes=2, min_gain=0.001,
             stages=[{"name": "s", "knobs": {"run_kwargs.thr": [3, 5, 7]}}])
    d.update(over)
    p = tmp_path / "spec.yaml"
    p.write_text(yaml.safe_dump(d))
    return TuneSpec.load(str(p))


def _tuner(tmp_path, spec, n=180_000):
    corpus = Corpus(name="item", recording=_Rec(n), ground_truth=_gt(n))
    return Tuner(spec, "key", str(tmp_path / "out"), log=lambda *a: None,
                 resolve_corpus=lambda k: corpus,
                 adapters={"fake_sorter": ThrAdapter()},
                 scorers={"match": MatchScorer()})


def test_objective():
    f = compile_objective("ari * n_matched_spikes / n_ref_spikes - 0.01*max(n_cand, 3)")
    assert f({"ari": 0.5, "n_matched_spikes": 50, "n_ref_spikes": 100, "n_cand": 10}) == \
        pytest.approx(0.25 - 0.1)
    assert f({"ari": 0.5}) == -math.inf
    assert compile_objective("ari / n")({"ari": 1, "n": 0}) == -math.inf
    with pytest.raises(ValueError):
        compile_objective("__import__('os')")


def test_set_path_fills_a_nested_dict_from_the_sorter_defaults():
    kw = {"run_kwargs": {"general": {"ms_before": 0.5, "radius_um": 150}}}
    dflt = {"run_kwargs": {"general": {"ms_before": 0.5, "ms_after": 1.5, "radius_um": 100},
                           "cleaning": {"min_snr": 5, "max_jitter_ms": 0.2}}}
    set_path(kw, "run_kwargs.general.radius_um", 75, dflt)
    set_path(kw, "run_kwargs.cleaning.min_snr", 3, dflt)
    set_path(kw, "run_kwargs.flat", 1, dflt)
    assert kw["run_kwargs"]["general"] == {"ms_before": 0.5, "ms_after": 1.5, "radius_um": 75}
    assert kw["run_kwargs"]["cleaning"] == {"min_snr": 3, "max_jitter_ms": 0.2}
    assert kw["run_kwargs"]["flat"] == 1


def test_window_reference():
    ref = _gt(100)
    w = window_reference(ref, 20, 60)
    assert sorted(np.concatenate([w.spike_times[u] for u in w.unit_ids]).tolist()) == \
        [0, 10, 20, 30]


def test_search_finds_the_best_value_and_resumes(tmp_path):
    spec = _spec(tmp_path)
    ThrAdapter.calls = 0
    t = _tuner(tmp_path, spec)
    best = t.search()
    assert best["params"] == {"run_kwargs.thr": 5}
    assert best["objective"] == pytest.approx(1.0)
    first = ThrAdapter.calls
    assert first == 4           # start (thr 9) + 3 values; pass 2 is all cached
    # the window: 0.5-1.5 min at 1 kHz
    assert best["window"] == [30_000, 90_000]
    # full kwargs, the configured ones kept
    assert best["kwargs"]["run_kwargs"] == {"thr": 5, "keep": "x"}
    b = yaml.safe_load(open(tmp_path / "out" / "best.yaml"))
    assert b == {"run_kwargs": {"thr": 5, "keep": "x"}}
    # resume: nothing sorted again
    t2 = _tuner(tmp_path, spec)
    t2.search()
    assert ThrAdapter.calls == first
    # confirm sorts the whole recording
    c = t2.confirm(top=2)
    assert c["phase"] == "confirm" and c["window"] == [0, 180_000]
    assert ThrAdapter.calls == first + 2


def test_rescore_against_a_changed_reference(tmp_path):
    spec = _spec(tmp_path, passes=1)
    t = _tuner(tmp_path, spec)
    t.search()
    # the reference is curated: unit 3 is merged into 2
    n = 180_000
    t.corpus = Corpus(name="item", recording=_Rec(n),
                      ground_truth=SortedResult(unit_ids=[2], spike_times={2: np.arange(0, n, 10)},
                                                sampling_rate=FS, adapter="gt", corpus_item="item"))
    calls = ThrAdapter.calls
    assert t.rescore() == 4
    assert ThrAdapter.calls == calls
    by_thr = {r["params"].get("run_kwargs.thr", 9): r["objective"] for r in t.records.values()}
    assert by_thr[5] == pytest.approx(0.5)       # right before, half right now
    assert max(by_thr, key=by_thr.get) != 5


def test_fiber_kit_is_refused(tmp_path):
    with pytest.raises(ValueError, match="fiber-tune"):
        _spec(tmp_path, adapter="fiber_kit")


def test_sorter_config_reaches_only_its_adapter():
    b = BenchmarkRun(output_dir="x", adapter_kwargs={"n_jobs": 4},
                     sorter_configs={"kilosort4": {"run_kwargs": {"Th_universal": 7}}})
    assert b._sort_kwargs("kilosort4") == {"n_jobs": 4, "run_kwargs": {"Th_universal": 7}}
    assert b._sort_kwargs("dartsort") == {"n_jobs": 4}


@pytest.mark.parametrize("name", ["kilosort4", "dartsort", "mountainsort5",
                                  "spykingcircus2", "slay"])
def test_bundled_specs(name):
    spec = TuneSpec.load(bundled_spec_path(name))
    assert spec.adapter == name
    assert spec.knobs()
    sections = {"slay": ("slay_kwargs", "ks_kwargs")}.get(name, ("run_kwargs",))
    for _, k, _ in spec.knobs():
        assert k.split(".")[0] in sections, k


@pytest.mark.parametrize("name,si", [("mountainsort5", "mountainsort5"),
                                     ("spykingcircus2", "spykingcircus2")])
def test_bundled_knobs_are_real_parameters(name, si):
    pytest.importorskip("spikeinterface")
    from spikeinterface.sorters import sorter_dict
    dflt = sorter_dict[si]._default_params
    for _, k, _ in TuneSpec.load(bundled_spec_path(name)).knobs():
        node = dflt
        for p in k.split(".")[1:]:
            assert isinstance(node, dict) and p in node, f"{k}: no {p!r} in {si}'s parameters"
            node = node[p]
