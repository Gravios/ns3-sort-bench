"""A lab session in neurosuite-3's units databank layout.

The session YAML says ``databank: {layout: units, version: 1}``, and each spike group's
files are in ``units/probe_<id+1>/spk_group_<g>/`` (neurosuite-3
doc/ndmanager-plugins/formats/databank.md).  ns3-sort-bench reads its ground truth from
there, stages a group into a flat scratch session, and exports flat Klusters sessions.

* databank.group_base: the group's directory (found by its number, else by its probe), the
  base itself in a flat session or without a YAML, ValueError for a layout not known -- with
  fiber-kit's resolver and with the fallback here (no fiber-kit: its readers off too);
* _resolve_sort_pair reads a curated stage (the 0312 kind of ground truth) from the group's
  directory; NEGATIVE CONTROL: with the key removed it is not found;
* stage_lab_session places the group's files beside the scratch YAML, whose key says flat --
  the same names as staging the flat copy of the session; the lab folder is left as it was;
* prepare_shared_session copies a units lab YAML as flat;
* copy_session_yaml keeps a flat YAML byte for byte, and replaces a block-form key.
"""
from __future__ import annotations

import os
import shutil

import numpy as np
import pytest
import yaml

from ns3_sort_bench.adapters import fiber_kit as fk
from ns3_sort_bench.ns3 import databank as db
from ns3_sort_bench.ns3.extractors import _resolve_sort_pair

G, NS, NC, N = 8, 4, 2, 50
KEY = "databank: {layout: units, version: 1}\n"
GDIR = "units/probe_0002/spk_group_0008"          # group 8 is on probeId 1


def _make(d, units=True):
    """Group 8 (probeId 1) and group 7 of a lab session, flat or units."""
    d.mkdir(parents=True, exist_ok=True)
    groups = [{"channels": [0], "nSamples": NS, "peakSampleIndex": 2, "nFeatures": 3}] * 6 + [
        {"channels": [0, 1], "nSamples": NS, "peakSampleIndex": 2, "nFeatures": 3},
        {"channels": [2, 3], "nSamples": NS, "peakSampleIndex": 2, "nFeatures": 3, "probeId": 1}]
    doc = {"acquisitionSystem": {"samplingRate": 20000.0, "nChannels": 4, "nBits": 16},
           "spikeDetection": {"channelGroups": groups}}
    b = str(d / "rat")
    with open(b + ".yaml", "w") as fh:
        fh.write((KEY if units else "") + yaml.safe_dump(doc))
    np.zeros(1000 * 4, "<i2").tofile(b + ".fil")
    for g in (7, 8):
        where = d / (GDIR if g == 8 else "units/probe_0001/spk_group_0007") if units else d
        where.mkdir(parents=True, exist_ok=True)
        gb = str(where / "rat")
        for v in ("standard", "stderiv_C5", "stderiv_C5_U4"):
            np.zeros((N, NS, NC), "<i2").tofile(f"{gb}.spk.{v}.{g}")
        np.arange(N, dtype="<i8").tofile(f"{gb}.res.stderiv_S3.{g}")
        np.zeros(10, "<i8").tofile(f"{gb}.fet.stderiv_C5_D34.{g}")
        np.r_[3, np.arange(N) % 3].astype("<i4").tofile(f"{gb}.clu.stderiv_C5.{g}.fc_unmix_t2_h")
    return b


def _listing(d):
    return sorted(os.path.relpath(os.path.join(r, f), d) for r, _, fs in os.walk(d) for f in fs)


@pytest.fixture(params=["fiber-kit", "fallback"])
def resolver(request, monkeypatch):
    if request.param == "fiber-kit":
        if db._fk_layout_base is None:
            pytest.skip("fiber-kit >= 0.74 not installed")
    else:                     # no fiber-kit: ns3-sort-bench's own rule and readers
        from ns3_sort_bench.ns3 import extractors
        monkeypatch.setattr(db, "_fk_layout_base", None)
        monkeypatch.setattr(extractors, "HAVE_FK", False)
    return request.param


def test_group_base(tmp_path, resolver):
    b = _make(tmp_path / "u")
    assert db.group_base(b, 8) == str(tmp_path / "u" / GDIR / "rat")
    assert db.group_base(b, "N") == b
    f = _make(tmp_path / "f", units=False)
    assert db.group_base(f, 8) == f
    assert db.group_base(str(tmp_path / "nowhere" / "rat"), 8) == str(tmp_path / "nowhere" / "rat")
    # a group with no directory yet: under its probe
    assert db.group_base(b, 7) == str(tmp_path / "u" / "units/probe_0001/spk_group_0007" / "rat")
    shutil.rmtree(tmp_path / "u" / GDIR)
    assert db.group_base(b, 8) == str(tmp_path / "u" / GDIR / "rat")
    k = tmp_path / "k"
    k.mkdir()
    (k / "rat.yaml").write_text("databank: {layout: units, version: 9}\n")
    with pytest.raises(ValueError):
        db.group_base(str(k / "rat"), 8)


def test_ground_truth_stage_from_the_group_directory(tmp_path, resolver):
    b = _make(tmp_path / "u")
    res, clu = _resolve_sort_pair(b, 8, variant="stderiv_C5", tag="fc_unmix_t2_h")
    gb = str(tmp_path / "u" / GDIR / "rat")
    assert clu == f"{gb}.clu.stderiv_C5.8.fc_unmix_t2_h"
    assert res == f"{gb}.res.stderiv_S3.8"            # the shared .res under its own token
    # NEGATIVE CONTROL: without the key the session is flat, and nothing is at the top
    y = tmp_path / "u" / "rat.yaml"
    y.write_text(y.read_text().replace(KEY, ""))
    os.utime(y, ns=(1, 1))                                  # a new stamp for fiber-kit's cache
    with pytest.raises(FileNotFoundError):
        _resolve_sort_pair(b, 8, variant="stderiv_C5", tag="fc_unmix_t2_h")


def test_stage_lab_session_from_a_units_session(tmp_path, resolver):
    ub = _make(tmp_path / "lab_u")
    fb = _make(tmp_path / "lab_f", units=False)
    before = {p: os.path.getmtime(tmp_path / "lab_u" / p) for p in _listing(tmp_path / "lab_u")}
    base_u, placed_u = fk.stage_lab_session(ub, G, str(tmp_path / "work_u"))
    _, placed_f = fk.stage_lab_session(fb, G, str(tmp_path / "work_f"))
    assert sorted(placed_u) == sorted(placed_f) == sorted([
        "rat.yaml", "rat.fil", "rat.spk.standard.8", "rat.spk.stderiv_C5.8",
        "rat.res.stderiv_S3.8", "rat.fet.stderiv_C5_D34.8"])
    assert _listing(tmp_path / "work_u") == _listing(tmp_path / "work_f")
    assert db.read_databank(base_u + ".yaml")[:2] == ("flat", 1)
    assert db.group_base(base_u, G) == base_u                    # stages on it find their files
    assert fk.lab_session_method(base_u, G) == "stderiv_C5"
    assert {p: os.path.getmtime(tmp_path / "lab_u" / p) for p in _listing(tmp_path / "lab_u")} == before


def test_shared_export_session_of_a_units_lab_session_is_flat(tmp_path):
    si = pytest.importorskip("spikeinterface.core")
    from ns3_sort_bench._base import Corpus
    from ns3_sort_bench.klusters_export import prepare_shared_session
    b = _make(tmp_path / "lab")
    data = np.zeros((1000, 4), np.int16)
    rec = si.NumpyRecording([data], 20000.0)
    rec.annotate(session_base=b)
    base = prepare_shared_session(str(tmp_path / "out"), Corpus(name="whole", recording=rec, ground_truth=None))
    assert db.read_databank(base + ".yaml")[:2] == ("flat", 1)
    with open(base + ".yaml") as fh:
        assert "spikeDetection" in fh.read()


def test_copy_session_yaml(tmp_path):
    flat = tmp_path / "a.yaml"
    flat.write_text("# a comment\nacquisitionSystem: {nChannels: 4}\n")
    db.copy_session_yaml(str(flat), str(tmp_path / "b.yaml"))
    assert (tmp_path / "b.yaml").read_bytes() == flat.read_bytes()
    block = tmp_path / "c.yaml"
    block.write_text("parameters: {version: '1.1'}\ndatabank:\n  layout: units\n  version: 1\nacquisitionSystem: {}\n")
    db.copy_session_yaml(str(block), str(tmp_path / "d.yaml"))
    assert (tmp_path / "d.yaml").read_text() == \
        "parameters: {version: '1.1'}\ndatabank: {layout: flat, version: 1}\nacquisitionSystem: {}\n"
