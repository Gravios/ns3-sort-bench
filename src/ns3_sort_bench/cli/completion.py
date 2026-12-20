"""Tab completion for ``ns3sb``: ``ns3sb completion bash|zsh|powershell`` prints a script,
``ns3sb install completion`` puts it where the shell finds it.

The engine is cli-lexicon's (``cli_lexicon.completion``, shared with fiber-kit's ``fk``,
neurosuite-3's ``ndm``, FreeDLC's ``fdlc`` and mufasa): the script is generated from
ns3sb's parser, so it knows every verb, option and choice of the ns3-sort-bench that
made it -- make it again after an update.  This module says what each value completes
to:

- adapters (``run --adapters``, ``set adapters``, ``contract``, ``--sorter``...) and
  scorers (``run --scorers``, ``set scorers``, ``rescore --scorers``): the registered
  names, as of the script's making, in a comma-separated list;
- corpus keys (``load``, ``info``, ``run --corpus``, ``tune --corpus``): the simulators,
  the prefixes (``lab:``, ``spikeforest:``, ``paired_crcns_hc1:``...) and the active
  plan's corpora; after ``lab:`` the session yaml (``lab:<yaml>[:<group>...]``);
- ``unload``: the active plan's corpora (``$NS3_SORT_BENCH_PLAN``, else
  ``${XDG_CONFIG_HOME:-~/.config}/ns3-sort-bench/plan.yaml``);
- run folders and other directories, and files (``--fk-config``, ``.clu`` files...).

Completing runs no Python in bash and zsh (starting ``ns3sb`` takes seconds): the
names are variables in the script and the plan is read with awk.  PowerShell's script
runs :func:`values` in the Python that made it, with this file loaded alone (it imports
nothing of ns3-sort-bench).
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

ADAPTERS, SCORERS, CORPORA, PLANNED = "adapters", "scorers", "corpora", "planned"
FILES, DIRS, NOTHING = "files", "dirs", ""
# `ns3sb tune <spec>`: an adapter with a bundled spec, or a spec yaml
TUNABLE = ("kilosort4", "dartsort", "mountainsort5", "spykingcircus2", "slay")
OLD_NAMES = ("show", "inspect")          # info's old names: they work, they are not offered

_KINDS = {
    "adapters": ADAPTERS, "adapter": ADAPTERS, "sorter": ADAPTERS,
    "scorers": SCORERS,
    "corpus": CORPORA,
    "out": DIRS, "dir": DIRS, "run_dir": DIRS, "run_a": DIRS, "run_b": DIRS, "output_dir": DIRS,
    "fk_config": FILES, "base_config": FILES, "res": FILES, "cur_log": FILES,
    "before": FILES, "after": FILES,
}


def _kind_of(prog, dest, help_text, metavar, positional):
    if dest == "spec":
        return "w:" + ",".join(TUNABLE) + "+" + FILES
    return _KINDS.get(dest, NOTHING)


def _command(parser, path):
    from cli_lexicon import completion as lc

    command = lc.describe(parser, path, _kind_of, parser.description or "")
    verbs = []
    kept = []
    for names, sub in command.subcommands:
        if names[0] in OLD_NAMES:
            continue
        kept.append((names, sub))
        verbs += names
        verb = names[0]
        if verb == "unload":
            sub.positionals[0].kind = PLANNED
        elif verb == "help":
            sub.positionals[0].kind = lc.words(verbs)        # filled below, once every verb is known
        elif verb == "set":
            value = {"adapters": ADAPTERS, "scorers": SCORERS, "output": DIRS, "yaml": FILES,
                     "keep-fk-artifacts": "w:true,false", "export-klusters": "w:true,false"}
            for (key, *_), s in sub.subcommands:
                if s.positionals:
                    s.positionals[0].kind = value.get(key, NOTHING)
        elif verb in ("summary", "compare"):
            for o in sub.options:
                if "--corpus" in o.flags:           # a filter on the run's item names, not a key
                    o.kind = NOTHING
    command.subcommands = kept
    for names, sub in kept:
        if names[0] == "help":
            sub.positionals[0].kind = lc.words(verbs)
    return command


def _names():
    """The registered adapters and scorers (the script keeps them: completing imports nothing)."""
    try:
        from ._util import import_registries
        import_registries()
        from .. import adapter_registry, scorer_registry
        return sorted(adapter_registry), sorted(scorer_registry)
    except Exception:  # noqa: BLE001 - a broken optional adapter must not stop completion
        return [], []


def _version() -> str:
    try:
        from .. import __version__
        return __version__
    except Exception:  # noqa: BLE001
        return "unknown"


def spec(parser):
    from cli_lexicon import completion as lc

    from .commands.list_cmd import CORPORA as known

    adapters, scorers = _names()
    names = [p for p, form, *_ in known if form == p]                 # propper_sim, ...: whole keys
    prefixes = [p for p, form, *_ in known if form != p]              # lab, spikeforest, paired_*: KEY:...
    return lc.Spec(
        tool="ns3sb", display="ns3-sort-bench", version=_version(),
        commands=[_command(parser, ["ns3sb"]), _command(parser, ["ns3-sort-bench"])],
        bash_helpers=_BASH_HELPERS, zsh_helpers=_ZSH_HELPERS,
        variables={"_ns3sb_adapters": " ".join(adapters), "_ns3sb_scorers": " ".join(scorers),
                   "_ns3sb_corpus_names": " ".join(names), "_ns3sb_corpus_prefixes": " ".join(prefixes)},
        values=f"{Path(__file__).resolve()}:values")


def completion_script(parser, shell: str) -> str:
    """The completion script for ``shell`` ("bash", "zsh" or "powershell") of ns3sb's parser."""
    from cli_lexicon import completion as lc
    return lc.script(spec(parser), shell)


def install(parser, shell=None, *, home=None, environ=None, platform=None, dry_run=False) -> list:
    """Install the script for ``shell`` (default: the login shell's; PowerShell on Windows); what
    was done, as lines (``cli_lexicon.completion.install``)."""
    from cli_lexicon import completion as lc
    shell = shell or lc.detect_shell(environ, platform)
    text = completion_script(parser, shell) if shell in lc.SHELLS else ""
    return lc.install("ns3sb", text, ["ns3sb", "ns3-sort-bench"], shell, home=home, environ=environ,
                      platform=platform, dry_run=dry_run)


# ── PowerShell: the kinds in Python (this file is loaded alone) ──────────────
def plan_corpora(environ=None) -> list:
    """The active plan's corpora, read without yaml (the plan file is yaml.safe_dump's)."""
    env = os.environ if environ is None else environ
    path = env.get("NS3_SORT_BENCH_PLAN") or os.path.join(
        env.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config"),
        "ns3-sort-bench", "plan.yaml")
    try:
        lines = Path(os.path.expanduser(path)).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out, on = [], False
    for line in lines:
        if line.startswith("corpora:"):
            on = True
            continue
        if on and line[:1] not in (" ", "-"):
            break
        if on and line.lstrip().startswith("- "):
            out.append(line.lstrip()[2:].strip().strip("'\""))
    return out


def _split(cur):
    head, _, word = cur.rpartition(",")
    return (head + ",") if head else "", word


def values(kind, cur, words, cword, variables=None):
    variables = variables or {}
    head, word = _split(cur)
    if kind in (ADAPTERS, SCORERS):
        names = variables.get(f"_ns3sb_{kind}", "").split()
    elif kind == PLANNED:
        names = plan_corpora()
    elif kind == CORPORA:
        if word.startswith("lab:"):
            path = word[4:]
            return [f"{head}lab:{p}" + (os.sep if os.path.isdir(p) else "")
                    for p in sorted(glob.glob(glob.escape(os.path.expanduser(path)) + "*"))
                    if os.path.isdir(p) or p.endswith((".yaml", ".yml"))]
        if ":" in word:
            return []                               # paired_<set>:<item>: names from the network
        names = (variables.get("_ns3sb_corpus_names", "").split() + plan_corpora()
                 + [p + ":" for p in variables.get("_ns3sb_corpus_prefixes", "").split()])
    else:
        return []
    return [head + n for n in names if n.startswith(word)]


# ── bash and zsh: the kinds in shell (the script calls them) ─────────────────
_PLAN_AWK = r'''
_ns3sb_plan() {  # the active plan's corpora, one per line
  local f=${NS3_SORT_BENCH_PLAN:-${XDG_CONFIG_HOME:-$HOME/.config}/ns3-sort-bench/plan.yaml}
  f=${f/#\~/$HOME}
  [[ -f $f ]] || return 0
  awk -v q="'" '/^corpora:/ {on = 1; next} /^[^ -]/ {on = 0}
    on && /^ *- / {sub(/^ *- */, ""); gsub("^[\"" q "]|[\"" q "]$", ""); print}' "$f"
}
'''

_BASH_HELPERS = _PLAN_AWK + r'''
_ns3sb_comma() {  # $1 the words, $2 the word being completed: one more of a comma-separated list
  local head="" word=$2
  if [[ $word == *,* ]]; then head="${word%,*},"; word=${word##*,}; fi
  COMPREPLY+=( $(compgen -P "$head" -W "$1" -- "$word") )
}

_ns3sb_kind_adapters() { _ns3sb_comma "$_ns3sb_adapters" "$1"; }
_ns3sb_kind_scorers() { _ns3sb_comma "$_ns3sb_scorers" "$1"; }
_ns3sb_kind_planned() { _ns3sb_comma "$(_ns3sb_plan)" "$1"; }

_ns3sb_kind_corpora() {  # corpus keys; after lab: the session yaml
  local head="" word=$1 f p
  if [[ $word == *,* ]]; then head="${word%,*},"; word=${word##*,}; fi
  case $word in
    lab:*)
      for f in $(compgen -f -- "${word#lab:}"); do
        [[ -d $f || $f == *.yaml || $f == *.yml ]] && COMPREPLY+=( "${head}lab:$f" )
      done ;;
    *:*) ;;  # paired_<set>:<item>, spikeforest:<study>:<rec>: names from the network
    *)
      for p in $_ns3sb_corpus_prefixes; do f+=" $p:"; done
      COMPREPLY+=( $(compgen -P "$head" -W "$_ns3sb_corpus_names $(_ns3sb_plan)$f" -- "$word") ) ;;
  esac
}
'''

_ZSH_HELPERS = _PLAN_AWK + r'''
_ns3sb_zkind_adapters() { _values -s , adapter ${=_ns3sb_adapters} }
_ns3sb_zkind_scorers() { _values -s , scorer ${=_ns3sb_scorers} }

_ns3sb_zkind_planned() {
  local -a keys
  keys=( ${(f)"$(_ns3sb_plan)"} )
  compset -P '*,'
  compadd -a keys
}

_ns3sb_zkind_corpora() {  # corpus keys; after lab: the session yaml
  local -a names prefixes
  compset -P '*,'
  if compset -P 'lab:'; then _files -g '*.y(a|)ml'; return; fi
  [[ $PREFIX == *:* ]] && return 1          # paired_<set>:<item>: names from the network
  names=( ${=_ns3sb_corpus_names} ${(f)"$(_ns3sb_plan)"} )
  prefixes=( ${=_ns3sb_corpus_prefixes} )
  compadd -a names
  compadd -S ':' -a prefixes
}
'''
