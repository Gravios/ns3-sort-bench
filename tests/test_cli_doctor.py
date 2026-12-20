"""`ns3sb doctor [--json]`: cli-lexicon's report; exit 1 only when a core package is missing."""
from __future__ import annotations

import io
import json
import re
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
    assert rc == 0 and out.startswith("ns3-sort-bench ")
    assert re.search(r"\n0 problem\(s\), \d+ warning\(s\)\n$", out)


def test_tab_completion_line(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    checks = json.loads(_run("doctor", "--json")[1])["checks"]
    [line] = [c for c in checks if c["what"] == "tab completion"]
    assert line["level"] == "warn" and "ns3sb install completion" in line["detail"]
    from ns3_sort_bench.cli.completion import install
    from ns3_sort_bench.cli.main import _build_parser
    install(_build_parser(), "bash", home=tmp_path, environ={"HOME": str(tmp_path),
                                                            "XDG_DATA_HOME": str(tmp_path / "share")},
            platform="linux")
    checks = json.loads(_run("doctor", "--json")[1])["checks"]
    [line] = [c for c in checks if c["what"] == "tab completion"]
    assert line["level"] == "ok" and line["detail"].endswith("/completions/ns3sb")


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
