"""The lexicon's core verbs (`ns3sb version`, `ns3sb help`, `-V`) and `-j/--jobs`."""
from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout

import pytest

from ns3_sort_bench.cli.main import _build_parser, main


def _run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = main(list(argv))
    return rc, out.getvalue(), err.getvalue()


def test_version_verb_flag_and_json():
    from ns3_sort_bench import __version__
    rc, out, _ = _run("version")
    assert rc == 0 and out.splitlines()[0] == f"ns3-sort-bench {__version__}"
    assert _run("-V")[1] == out == _run("--version")[1]
    rc, out, _ = _run("version", "--json")
    v = json.loads(out)                               # only JSON on stdout
    assert rc == 0 and v["tool"] == "ns3sb" and v["version"] == __version__
    assert set(v) == {"tool", "package", "version", "python", "fiber_kit"}


def test_help_verb():
    rc, out, _ = _run("help")
    assert rc == 0 and out.startswith("usage: ns3sb")
    rc, out, _ = _run("help", "list", "runs")
    assert rc == 0 and out.startswith("usage: ns3sb list runs")


def test_help_on_an_unknown_verb_is_refused():
    rc, out, err = _run("help", "nope")
    assert rc == 2 and out == "" and err.startswith("ns3sb: no help on 'nope'")
    rc, _, _ = _run("help", "list", "nope")             # a noun the verb does not have
    assert rc == 2


@pytest.mark.parametrize("verb", ["run", "tune"])
@pytest.mark.parametrize("spelling", ["-j", "--jobs", "--n-jobs"])
def test_jobs_spellings(verb, spelling):
    words = ["tune", "search", "kilosort4", spelling, "3"] if verb == "tune" else ["run", spelling, "3"]
    args = _build_parser().parse_args(words)
    assert args.n_jobs == 3


def test_a_count_is_not_jobs():
    with pytest.raises(SystemExit), redirect_stderr(io.StringIO()):     # -j takes a number
        _build_parser().parse_args(["run", "-j", "many"])
