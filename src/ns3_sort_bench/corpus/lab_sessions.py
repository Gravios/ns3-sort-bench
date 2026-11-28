"""Load Sirota reference sessions (g5 / g6 / g7 of jg05-20120316 and
sirotaA-jg-000005-20120316) through the NS3 SpikeInterface extractors.

Depends on fiber_kit (for the NS3 extractors + variant/tag resolution).
"""
from __future__ import annotations

import os

from .._base import Corpus, SortedResult


def _probe_file_path(session_yaml: str, yaml_dict, probe_file: str):
    """A session's `probeFile`: beside the yaml, else in `probeLibraryPath`."""
    here = os.path.dirname(os.path.abspath(session_yaml))
    cands = [probe_file if os.path.isabs(probe_file) else os.path.join(here, probe_file)]
    lib = (yaml_dict or {}).get("probeLibraryPath")
    if lib:
        cands.append(os.path.join(os.path.expanduser(str(lib)), probe_file))
    return next((c for c in cands if os.path.isfile(c)), None)


def probe_locations(session_yaml: str, yaml_dict, channels):
    """Site positions (um) of *channels*, from the session's `probes:`.

    Each probe file lists its sites shank by shank (`sites.geometry`, one
    [x, y] per row), and row j is channel `channelOffset + j`, or
    `channelOffset + channelMap.map[j]` when the probe has a map.
    Returns ``(locations, source)``; ``(None, reason)`` when a channel
    has no site, and the recording falls back to a 20 um line.

    The sorters read every radius in um off these positions.  Before this,
    a lab group got that 20 um line whatever its probe: right in depth
    for a Buzsaki64 octrode but without the sites' lateral stagger, and
    2.5x too dense for a 50 um-pitch linear shank.
    """
    import yaml
    probes = (yaml_dict or {}).get("probes") or []
    site_of = {}
    sources = []
    for pr in probes:
        pf = pr.get("probeFile") if isinstance(pr, dict) else None
        if not pf:
            continue
        path = _probe_file_path(session_yaml, yaml_dict, str(pf).split("#")[0].strip())
        if path is None:
            continue
        try:
            with open(path) as f:
                desc = (yaml.safe_load(f) or {}).get("probeFile") or {}
        except (OSError, yaml.YAMLError):
            continue
        geom = (desc.get("sites") or {}).get("geometry") or []
        cmap = (desc.get("channelMap") or {}).get("map")
        off = int(pr.get("channelOffset") or 0)
        for j, xy in enumerate(geom):
            ch = off + (int(cmap[j]) if isinstance(cmap, list) and j < len(cmap) else j)
            site_of[ch] = (float(xy[0]), float(xy[1]))
        sources.append(os.path.basename(path))
    missing = [int(c) for c in channels if int(c) not in site_of]
    if not probes or missing:
        why = ("no probes: in the session yaml" if not probes else
               f"no probe site for channel(s) {missing}")
        return None, f"20 um line ({why})"
    import numpy as np
    return (np.asarray([site_of[int(c)] for c in channels], np.float32),
            ", ".join(sources))


def load(session_yaml: str, *, electrode_group: int = 7,
         variant: str = "stderiv_C5_D34", tag: str = "exp_final",
         name: str | None = None) -> Corpus:
    """Load one lab session + its curated ground truth as a Corpus.

    Parameters
    ----------
    session_yaml : path to the lab's session yaml.
    electrode_group : 1-indexed group (lab convention).  Defaults to g7
        which is the pyramidal-focus reference for the g7 work in
        `claude/g7-*` docs.
    variant / tag : the ground-truth sort to use as reference.  Default
        matches the lab's `exp_final` curation in the stderiv_C5_D34 space.
    name : short identifier for the dashboard; derived from the session +
        group when omitted.
    """
    # ns3-sort-bench ships its own extractors — fiber_kit is only needed
    # for variant/tag-aware path resolution (optional).
    from ..ns3.extractors import NS3RecordingExtractor, NS3SortingExtractor
    from ..ns3.session import load_session_yaml

    from ..ns3.session import load_session_dict
    sess = load_session_yaml(session_yaml)
    chans = sess.spike_groups[electrode_group - 1]
    yaml_dict = load_session_dict(session_yaml)
    locs, geo_source = probe_locations(session_yaml, yaml_dict, chans)
    rec = NS3RecordingExtractor(session_yaml, channels=chans, raw="fil",
                                 name=f"ns3-g{electrode_group}",
                                 probe_geometry=locs)
    gt_sort = NS3SortingExtractor(session_yaml, electrode_group=electrode_group,
                                   variant=variant, tag=tag)

    # Turn the SI sorting into a SortedResult the scorer wants
    import numpy as np
    spike_times = {int(u): np.asarray(gt_sort.get_unit_spike_train(u), np.int64)
                   for u in gt_sort.get_unit_ids()}
    gt = SortedResult(
        unit_ids=sorted(spike_times), spike_times=spike_times,
        sampling_rate=sess.sampling_rate,
        adapter="ground_truth", corpus_item=session_yaml,
        adapter_version=f"{variant}/{tag}",
        channels=list(chans),
        extras=dict(variant=variant, tag=tag, electrode_group=electrode_group),
    )

    cname = name or f"{os.path.splitext(os.path.basename(session_yaml))[0]}_g{electrode_group}"
    # electrode_group: the adapters that sort a copy of the session's files
    # (fiber_kit) need the group's number in the session, not 1.
    rec.annotate(name=cname, electrode_group=int(electrode_group))

    rec.annotate(probe_geometry_source=geo_source)

    return Corpus(
        name=cname, recording=rec, ground_truth=gt,
        description=f"lab session {cname} ({variant}/{tag})",
        kind="lab", ns3_yaml=yaml_dict,
        extras=dict(session_yaml=session_yaml, variant=variant, tag=tag,
                    electrode_group=electrode_group,
                    probe_geometry_source=geo_source),
    )
