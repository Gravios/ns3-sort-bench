"""Tab completion (`ns3sb completion bash|zsh|powershell`, `ns3sb install completion`).

bash is driven as the shell drives it (COMP_WORDS split at ':' as bash splits them);
PowerShell's lookup is cli-lexicon's `complete` with this package's `values`; zsh is
parsed and its plan reader run.
"""
from __future__ import annotations

import io
import shutil
import subprocess
from contextlib import redirect_stdout

import pytest

lc = pytest.importorskip("cli_lexicon.completion")

from ns3_sort_bench.cli import completion as comp
from ns3_sort_bench.cli.main import _build_parser, main

PLAN = "corpora:\n- propper_sim_tiny\n- 'lab:/data/g7.yaml'\nadapters: []\nscorers: []\n"


@pytest.fixture(scope="module")
def scripts(tmp_path_factory):
    d = tmp_path_factory.mktemp("comp")
    out = {}
    for shell in ("bash", "zsh", "powershell"):
        buf = io.StringIO()
        with redirect_stdout(buf):
            assert main(["completion", shell]) == 0
        out[shell] = d / f"ns3sb.{shell}"
        out[shell].write_text(buf.getvalue())
    return out


@pytest.fixture
def plan(tmp_path, monkeypatch):
    p = tmp_path / "plan.yaml"
    p.write_text(PLAN)
    monkeypatch.setenv("NS3_SORT_BENCH_PLAN", str(p))
    return p


def _bash(script, *words, cwd=None):
    """What bash offers for the last word; `words` split at ':' as bash splits them."""
    drive = (f"source {script}\nCOMP_WORDS=(" + " ".join(f"'{w}'" for w in words) + ")\n"
             "COMP_CWORD=$(( ${#COMP_WORDS[@]} - 1 )); COMPREPLY=(); _ns3sb_complete\n"
             "printf '%s\\n' \"${COMPREPLY[@]}\"\n")
    r = subprocess.run(["bash", "-c", drive], capture_output=True, text=True, cwd=cwd, check=False)
    assert r.returncode == 0, r.stderr
    return [w for w in r.stdout.split("\n") if w]


def test_the_scripts_parse_and_run_on_bash_32(scripts):
    text = scripts["bash"].read_text()
    assert subprocess.run(["bash", "-n", str(scripts["bash"])], check=False).returncode == 0
    assert lc.bash32_problems(text) == []
    assert lc.stamp(scripts["bash"]) == ("ns3-sort-bench", comp._version())
    if shutil.which("zsh"):
        assert subprocess.run(["zsh", "-n", str(scripts["zsh"])], check=False).returncode == 0


def test_verbs(scripts):
    verbs = _bash(scripts["bash"], "ns3sb", "")
    assert {"info", "list", "run", "completion", "install", "help", "version", "doctor"} <= set(verbs)
    assert "show" not in verbs and "inspect" not in verbs          # info's old names: not offered
    assert _bash(scripts["bash"], "ns3-sort-bench", "") == verbs    # the old entry point
    assert _bash(scripts["bash"], "ns3sb", "help", "li") == ["list"]


def test_adapters_and_scorers_comma_separated(scripts):
    b = scripts["bash"]
    assert "fiber_kit" in _bash(b, "ns3sb", "run", "--adapters", "fi")
    assert "kilosort4,fiber_kit" in _bash(b, "ns3sb", "run", "--adapters", "kilosort4,fi")
    assert _bash(b, "ns3sb", "set", "adapters", "bot") == ["botm_ref"]
    assert _bash(b, "ns3sb", "run", "--scorers", "pairwise,per") == ["pairwise,per_cell"]
    assert _bash(b, "ns3sb", "contract", "botm") == ["botm_ref"]


def test_corpus_keys(scripts, plan):
    b = scripts["bash"]
    got = _bash(b, "ns3sb", "info", "")
    assert {"propper_sim_tiny", "lab:", "paired_crcns_hc1:", "lab:/data/g7.yaml"} <= set(got)
    assert _bash(b, "ns3sb", "load", "paired_c") == ["paired_crcns_hc1:"]
    assert _bash(b, "ns3sb", "unload", "") == ["propper_sim_tiny", "lab:/data/g7.yaml"]


def test_lab_session_yaml_after_the_colon(scripts, tmp_path):
    (tmp_path / "g7.yaml").write_text("x")
    (tmp_path / "g7.dat").write_text("x")
    b = scripts["bash"]
    # `ns3sb load lab:g7<TAB>`: bash splits it into lab, :, g7; it replaces what follows the colon
    assert _bash(b, "ns3sb", "load", "lab", ":", "g7", cwd=tmp_path) == ["g7.yaml"]
    # and the option after such a value is still an option of `run`
    assert "fiber_kit" in _bash(b, "ns3sb", "run", "--corpus", "lab", ":", "g7.yaml", "--adapters", "fi",
                                cwd=tmp_path)


def test_values_of_set_and_tune(scripts):
    b = scripts["bash"]
    assert _bash(b, "ns3sb", "set", "keep-fk-artifacts", "") == ["true", "false"]
    assert _bash(b, "ns3sb", "tune", "") == ["search", "confirm", "show", "rescore"]
    assert "kilosort4" in _bash(b, "ns3sb", "tune", "search", "k")


def test_powershell_lookup(plan, tmp_path):
    (tmp_path / "s.yaml").write_text("x")
    spec = comp.spec(_build_parser())
    data = lc.tree(spec)
    values = lc._load_values(spec.values)           # this file, loaded alone
    assert values is not None

    def c(*words):
        return [x[0] for x in lc.complete(data, list(words), len(words) - 1, values)]
    assert "fiber_kit" in c("ns3sb", "run", "--adapters", "fi")
    assert "kilosort4,fiber_kit" in c("ns3sb", "run", "--adapters", "kilosort4,fi")
    assert c("ns3sb", "unload", "") == ["propper_sim_tiny", "lab:/data/g7.yaml"]
    assert c("ns3sb", "load", f"lab:{tmp_path}/s") == [f"lab:{tmp_path}/s.yaml"]
    assert c("ns3sb", "load", "paired_crcns_hc1:x") == []


def test_zsh_reads_the_plan(scripts, plan):
    if not shutil.which("zsh"):
        pytest.skip("zsh not installed")
    r = subprocess.run(["zsh", "-fc", f"autoload -Uz compinit; compinit -u -D; source {scripts['zsh']}; _ns3sb_plan"],
                       capture_output=True, text=True, check=False)
    assert r.stdout.split() == ["propper_sim_tiny", "lab:/data/g7.yaml"], r.stderr


def test_no_plan_no_corpora(scripts, tmp_path, monkeypatch):
    monkeypatch.setenv("NS3_SORT_BENCH_PLAN", str(tmp_path / "none.yaml"))
    assert _bash(scripts["bash"], "ns3sb", "unload", "") == []
    assert comp.plan_corpora() == []


def test_install_dry_run(tmp_path):
    lines = comp.install(_build_parser(), "bash", home=tmp_path, environ={"HOME": str(tmp_path)},
                         platform="linux", dry_run=True)
    assert lines and not any(tmp_path.iterdir())             # it says what it would do, writes nothing
