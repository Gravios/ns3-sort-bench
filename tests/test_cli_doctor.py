"""`ns3sb doctor [--json]`: cli-lexicon's report; exit 1 only when a core package is missing."""
from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stderr, redirect_stdout

import pytest

pytest.importorskip("cli_lexicon")

from ns3_sort_bench.cli.main import main


def _run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = main(list(argv))
    return rc, out.getvalue(), err.getvalue()


def test_doctor_json():
    rc, out, _ = _run("doctor", "--json")
    d = json.loads(out)                                   # only JSON on stdout
    assert set(d) == {"head", "checks", "problems", "warnings"} and d["head"].startswith("ns3-sort-bench ")
    whats = [c["what"] for c in d["checks"]]
    assert "numpy" in whats and "cli-lexicon" in whats and any(w.startswith("adapter ") for w in whats)
    assert all(c["level"] in ("ok", "warn", "fail", "info") for c in d["checks"])
    assert rc == (1 if d["problems"] else 0) == 0            # this environment has the core packages


def test_doctor_text():
    rc, out, _ = _run("doctor")
    assert rc == 0 and out.startswith("ns3-sort-bench ") and out.rstrip().endswith("0 problem(s), 0 warning(s)")


def test_a_missing_core_package_fails(monkeypatch):
    monkeypatch.setitem(sys.modules, "neo", None)           # `import neo` raises ImportError
    rc, out, _ = _run("doctor", "--json")
    d = json.loads(out)
    [neo] = [c for c in d["checks"] if c["what"] == "neo"]
    assert neo["level"] == "fail" and d["problems"] >= 1 and rc == 1


def test_a_missing_optional_sorter_is_information(monkeypatch):
    monkeypatch.setitem(sys.modules, "kilosort", None)
    rc, out, _ = _run("doctor", "--json")
    [ks] = [c for c in json.loads(out)["checks"] if c["what"] == "kilosort"]
    assert ks["level"] == "info" and rc == 0
