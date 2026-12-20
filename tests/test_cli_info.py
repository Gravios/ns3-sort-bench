"""`ns3sb info` (the active plan, or one corpus) and its old names `show` and `inspect`."""
from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout

import pytest

from ns3_sort_bench.cli.main import main


@pytest.fixture(autouse=True)
def _plan_file(tmp_path, monkeypatch):
    monkeypatch.setenv("NS3_SORT_BENCH_PLAN", str(tmp_path / "plan.yaml"))


def _run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = main(list(argv))
    return rc, out.getvalue(), err.getvalue()


def test_info_is_the_plan(tmp_path):
    assert _run("load", "propper_sim_tiny")[0] == 0
    rc, out, err = _run("info")
    assert rc == 0 and err == ""
    assert out.splitlines()[0] == f"plan file : {tmp_path / 'plan.yaml'}"
    assert "corpora   : propper_sim_tiny" in out
    rc, out, _ = _run("info", "--json")
    plan = json.loads(out)
    assert rc == 0 and plan["corpora"] == ["propper_sim_tiny"]
    assert plan["plan_file"] == str((tmp_path / "plan.yaml").resolve())


def test_info_of_a_corpus():
    rc, out, err = _run("info", "propper_sim_tiny")
    assert rc == 0 and err == "" and out.startswith("corpus      : propper_sim_tiny")
    rc, out, _ = _run("info", "propper_sim_tiny", "--json")
    d = json.loads(out)
    assert d["corpus"] == "propper_sim_tiny" and d["recording"]["channels"] == 4
    assert d["ground_truth"]["units"] == len(d["ground_truth"]["spikes_per_unit"])
    assert d["ground_truth"]["spikes"] == sum(d["ground_truth"]["spikes_per_unit"].values())


def test_an_unknown_corpus_key():
    rc, out, err = _run("info", "nope:x")
    assert rc == 1 and out == ""
    assert err.startswith("ns3sb: unknown corpus key: 'nope:x'\n")       # the message, not its repr


@pytest.mark.parametrize("old, args", [("show", []), ("inspect", ["propper_sim_tiny"])])
def test_the_old_names_still_work_with_a_note(old, args):
    rc, out, err = _run(old, *args)
    assert rc == 0 and out == _run("info", *args)[1]
    assert err == f"ns3sb: `ns3sb {old}` is now `ns3sb info`\n"


def test_inspect_still_needs_its_corpus():
    with pytest.raises(SystemExit) as e, redirect_stderr(io.StringIO()):
        main(["inspect"])
    assert e.value.code == 2
