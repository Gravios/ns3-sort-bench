"""`ns3sb list <what> [--json]`: every listing as text and as JSON (a list on stdout, nothing else)."""
from __future__ import annotations

import datetime as dt
import io
import json
from contextlib import redirect_stderr, redirect_stdout

import pytest

from ns3_sort_bench.cli.commands.list_cmd import CORPORA
from ns3_sort_bench.cli.main import main


def _run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = main(list(argv))
    return rc, out.getvalue(), err.getvalue()


@pytest.mark.parametrize("what, key", [("adapters", "adapter"), ("scorers", "scorer"),
                                       ("contracts", "adapter"), ("corpora", "prefix"),
                                       ("study-sets", "study_set")])
def test_json_is_a_list_of_objects(what, key):
    rc, out, err = _run("list", what, "--json")
    rows = json.loads(out)
    assert rc == 0 and err == "" and isinstance(rows, list) and rows
    assert all(isinstance(r, dict) and key in r for r in rows)
    assert all(k == k.lower() and " " not in k for r in rows for k in r)
    rc, text, _ = _run("list", what)                    # and the text listing still works
    assert rc == 0 and text.strip()


def test_contracts_list_runs_to_the_end():
    """It stopped at the first adapter: Contract has capabilities.requires_gpu, not resources.gpu_required."""
    rc, out, _ = _run("list", "contracts")
    rows = json.loads(_run("list", "contracts", "--json")[1])
    assert rc == 0 and out.count("gpu_required:") == len(rows) > 1
    assert all(isinstance(r["contract"]["gpu_required"], bool) for r in rows if r["contract"])


def test_corpora_text_and_json_agree():
    _, text, _ = _run("list", "corpora")
    rows = json.loads(_run("list", "corpora", "--json")[1])
    assert [r["prefix"] for r in rows] == [p for p, *_ in CORPORA]
    assert all(r["key"] in text for r in rows)


def test_runs(tmp_path):
    (tmp_path / "r1" / "x").mkdir(parents=True)
    (tmp_path / "r1" / "x" / "scores.csv").write_text("a,b\n")
    rc, out, _ = _run("list", "runs", str(tmp_path), "--json")
    [row] = json.loads(out)
    assert rc == 0 and row["run_dir"] == str((tmp_path / "r1" / "x").resolve())
    assert row["scores_csv"].endswith("/r1/x/scores.csv")
    assert dt.datetime.fromisoformat(row["modified"]).tzinfo is not None
    assert "r1/x" in _run("list", "runs", str(tmp_path))[1]


def test_no_runs_says_so_on_stderr_only(tmp_path):
    rc, out, err = _run("list", "runs", str(tmp_path / "nope"), "--json")
    assert rc == 1 and out == "" and err.startswith("ns3sb: no such directory")
    rc, out, err = _run("list", "runs", str(tmp_path), "--json")
    assert rc == 1 and out == "" and err.startswith("ns3sb: no scores.csv under")
