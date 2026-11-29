"""Which directory a neurosuite-3 session keeps a spike group's files in.

neurosuite-3's databank layout (doc/ndmanager-plugins/formats/databank.md) is named in the
session YAML:

    databank: {layout: units, version: 1}

* ``flat`` (no key: every session made before the key) -- every file at ``<dir>/<session>.*``;
* ``units`` 1 -- a spike group's files in ``units/probe_<PPPP>/spk_group_<GGGG>/`` (PPPP the
  group's probeId + 1, GGGG the group number, 4 digits or more); the session-wide files
  (.dat .fil .yaml .nrs .probe ...) stay at the top.

ns3-sort-bench reads lab sessions (a lab: corpus, its ground-truth stages) and copies them
into scratch sessions of its own, which are flat.  ``group_base`` gives the base a group's
files are under -- fiber-kit's ``neuro_io.layout_base`` (0.74.0+) when it is installed, else
the same rule here -- and ``copy_session_yaml`` copies a session YAML for a flat copy, naming
the flat layout when the source names another.
"""
from __future__ import annotations

import glob
import os
import re
import shutil
from collections.abc import Callable

try:  # fiber-kit 0.74.0 and later: the shared resolver
    from fiber_kit.neuro_io import layout_base as _fk_layout_base
except ImportError:  # no fiber-kit, or an older one
    _fk_layout_base = None

KNOWN = {("flat", 1), ("units", 1)}
_KEY = re.compile(r"^databank\s*:")


def read_databank(yaml_path: str) -> tuple[str, int, bool]:
    """(layout, version, present) of the session YAML ``yaml_path``; ("flat", 1, False) for a
    YAML without the key, or no YAML at all."""
    try:
        import yaml
        with open(yaml_path, encoding="utf-8") as fh:
            doc = yaml.safe_load(fh) or {}
    except (OSError, ValueError):
        return "flat", 1, False
    d = doc.get("databank") if isinstance(doc, dict) else None
    if not isinstance(d, dict):
        return ("flat", 1, False) if d is None else ("?", 0, True)
    try:
        return str(d.get("layout")), int(d.get("version")), True
    except (TypeError, ValueError):
        return str(d.get("layout")), 0, True


def _probe_of_group(yaml_path: str, group: int) -> int:
    try:
        import yaml
        with open(yaml_path, encoding="utf-8") as fh:
            doc = yaml.safe_load(fh) or {}
        groups = ((doc.get("spikeDetection") or {}).get("channelGroups")) or []
        p = groups[group - 1].get("probeId", 0) if 0 < group <= len(groups) else 0
        return max(round(float(p)), 0)
    except (OSError, ValueError, TypeError, AttributeError, IndexError):
        return 0


def group_base(base: str, group, type_: str = "res") -> str:
    """The base under which the session at ``base`` keeps spike group ``group``'s files: the
    group's directory in a units session, ``base`` itself otherwise (a flat session, a base
    with no YAML beside it, a ``group`` that is not a number).  ValueError for a layout or
    version this program does not know: guessing would read the wrong files."""
    try:
        g = int(group)
    except (TypeError, ValueError):
        return base
    if _fk_layout_base is not None:
        return _fk_layout_base(base, type_, g)
    y = base + ".yaml"
    if g < 0 or not os.path.isfile(y):
        return base
    layout, version, _ = read_databank(y)
    if (layout, version) not in KNOWN:
        raise ValueError(f"{base}: databank layout {layout!r} version {version} is not known "
                         f"to ns3-sort-bench (install fiber-kit >= 0.74 for the shared resolver)")
    if layout == "flat":
        return base
    d, name = os.path.split(base)
    found = sorted(glob.glob(os.path.join(glob.escape(d or "."), "units", "probe_[0-9][0-9][0-9][0-9]*",
                                          f"spk_group_{g:04d}")))
    gdir = found[0] if found else os.path.join(d, "units", f"probe_{_probe_of_group(y, g) + 1:04d}",
                                               f"spk_group_{g:04d}")
    return os.path.join(gdir, name)


def is_flat(base: str) -> bool:
    """True when the session at ``base`` keeps every file at the top."""
    return read_databank(base + ".yaml")[0] == "flat"


def flat_yaml_text(text: str) -> str:
    """``text`` (a session YAML) with its databank key set to flat: the key it has (flow
    form, or block form with its indented lines) replaced in place, else none added -- a
    YAML without the key is flat already.  The rest of the text as it is."""
    lines = text.split("\n")
    out, i = [], 0
    while i < len(lines):
        if _KEY.match(lines[i]):
            i += 1
            while i < len(lines) and lines[i][:1] in (" ", "\t"):
                i += 1
            out.append("databank: {layout: flat, version: 1}")
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


def copy_session_yaml(src: str, dst: str, linker: Callable[[str, str], None] | None = None) -> None:
    """Copy the session YAML ``src`` to ``dst`` for a flat session (a scratch or export copy
    whose files all sit beside its YAML).  A YAML that names another layout is written with
    the key set to flat; one that is flat already is copied as it is (``linker(src, dst)``
    instead of a copy, when given)."""
    layout, _, present = read_databank(src)
    if present and layout != "flat":
        with open(src, encoding="utf-8") as fh:
            text = fh.read()
        tmp = dst + ".ns3sbtmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(flat_yaml_text(text))
        os.replace(tmp, dst)
    elif linker is not None:
        linker(src, dst)
    else:
        shutil.copyfile(src, dst)
