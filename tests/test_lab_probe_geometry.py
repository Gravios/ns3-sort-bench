"""Lab groups get their probe's site positions, not a 20 um line."""
import math
import os
import shutil

import numpy as np

from ns3_sort_bench.corpus.lab_sessions import probe_locations

DATA = os.path.join(os.path.dirname(__file__), "data", "probes")


def _session(tmp_path, lib=False):
    d = tmp_path / "sess"
    d.mkdir()
    probe_dir = tmp_path / "lib" if lib else d
    probe_dir.mkdir(exist_ok=True)
    shutil.copy(os.path.join(DATA, "buzsaki64l.probe"), probe_dir / "s.probe.0.probe")
    shutil.copy(os.path.join(DATA, "a1x32-50.probe"), probe_dir / "s.probe.1.probe")
    y = {"probes": [
        {"probeId": 0, "probeFile": "s.probe.0.probe # e.g. neuronexus/Buzsaki64.probe",
         "channelOffset": 0},
        {"probeId": 1, "probeFile": "s.probe.1.probe", "channelOffset": 64}]}
    if lib:
        y["probeLibraryPath"] = str(probe_dir)
    return str(d / "s.yaml"), y


def test_octrode_group_8(tmp_path):
    yml, y = _session(tmp_path)
    locs, src = probe_locations(yml, y, list(range(56, 64)))     # 0312 group 8
    assert locs.shape == (8, 2)
    assert locs[0].tolist() == [1379.300048828125, 162.0] and locs[-1].tolist() == [1400.0, 22.0]
    d = [math.dist(a, b) for i, a in enumerate(locs) for b in locs[i + 1:]]
    assert round(min(d), 1) == 21.8 and round(max(d), 1) == 141.5
    assert "s.probe.0.probe" in src


def test_linear_probe_after_the_offset(tmp_path):
    yml, y = _session(tmp_path, lib=True)                       # files in probeLibraryPath
    locs, _ = probe_locations(yml, y, list(range(64, 72)))       # group 9
    assert np.allclose(locs[:, 0], 0) and np.allclose(np.diff(locs[:, 1]), -50)


def test_fallback_when_a_channel_has_no_site(tmp_path):
    yml, y = _session(tmp_path)
    locs, src = probe_locations(yml, y, [95, 96])
    assert locs is None and "96" in src
    assert probe_locations(yml, {}, [0])[0] is None
