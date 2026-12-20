"""ns3sb keeps the shared command-line lexicon (cli-lexicon, LEXICON.md): `cli-lexicon check`
on ns3sb's parser with cli-lexicon.toml finds no error and no warning that is not exempt; and
pyproject.toml and requirements.lock pin cli-lexicon to the commit of the submodule
external/cli-lexicon (`cli-lexicon pin --check`)."""
from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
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


def _pin_check(repo: Path):
    """`cli-lexicon pin --check`: (returncode, output), or None when it cannot run here (not a git
    checkout, or a cli-lexicon older than 0.7.0 and no submodule checked out)."""
    if not (repo / ".git").exists() or not shutil.which("git"):
        return None
    env = dict(os.environ)
    sub = ROOT / "external" / "cli-lexicon" / "src"
    if sub.is_dir():
        env["PYTHONPATH"] = f"{sub}{os.pathsep}{env.get('PYTHONPATH', '')}"
    r = subprocess.run([sys.executable, "-m", "cli_lexicon", "pin", "--check", "--repo", str(repo)],
                       capture_output=True, text=True, env=env, check=False)
    if r.returncode == 2 or "No module named" in r.stderr:
        return None
    return r.returncode, r.stdout + r.stderr


def test_cli_lexicon_pinned_to_the_submodule(tmp_path):
    got = _pin_check(ROOT)
    if got is None:
        pytest.skip("not a git checkout, or no cli-lexicon >= 0.7.0 (git submodule update --init external/cli-lexicon)")
    assert got[0] == 0, got[1]
    sha = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--stage", "--", "external/cli-lexicon"],
                         capture_output=True, text=True, check=True).stdout.split()[1]
    lock = (ROOT / "requirements.lock").read_text()
    assert f"cli-lexicon @ git+https://github.com/Gravios/cli-lexicon.git@{sha}" in lock


def test_a_stale_pin_fails(tmp_path):
    """control: the same submodule commit, a pin of another one"""
    sha = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--stage", "--", "external/cli-lexicon"],
                         capture_output=True, text=True, check=False).stdout.split()
    if not sha:
        pytest.skip("not a git checkout")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "update-index", "--add", "--cacheinfo",
                    f"160000,{sha[1]},external/cli-lexicon"], check=True)
    (tmp_path / "requirements.lock").write_text(
        "cli-lexicon @ git+https://github.com/Gravios/cli-lexicon.git@0000000\n")
    got = _pin_check(tmp_path)
    if got is None:
        pytest.skip("no cli-lexicon >= 0.7.0")
    assert got[0] == 1 and "requirements.lock:1: cli-lexicon pinned to 0000000" in got[1]
