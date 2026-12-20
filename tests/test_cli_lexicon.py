"""ns3sb keeps the shared command-line lexicon (cli-lexicon, LEXICON.md): `cli-lexicon check`
on ns3sb's parser with cli-lexicon.toml finds no error and no warning that is not exempt."""
from __future__ import annotations

import io
from contextlib import redirect_stdout
from pathlib import Path

import pytest

pytest.importorskip("cli_lexicon")
from cli_lexicon.cli import main as lexicon

ROOT = Path(__file__).resolve().parent.parent


def _check(*extra):
    out = io.StringIO()
    with redirect_stdout(out):
        rc = lexicon(["check", "--entry", "ns3_sort_bench.cli.main:main", "--tool", "ns3sb", *extra])
    return rc, out.getvalue()


def test_ns3sb_keeps_the_lexicon():
    rc, out = _check("--declare", str(ROOT / "cli-lexicon.toml"))
    assert rc == 0 and "0 error(s), 0 warning(s)" in out, out


def test_without_the_declaration_the_exemptions_show():
    """control: the four exempt findings are real"""
    rc, out = _check()
    assert rc == 1 and "`show` is spelt `info`" in out and "`run` takes --from" in out
