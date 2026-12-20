<h1><picture>
  <source media="(max-width: 600px)" srcset="images/doc-cli-banner-narrow.png">
  <img src="images/doc-cli-banner.png" width="100%" alt="ns3sb — command-line reference">
</picture></h1>

Primary entry point for ns3-sort-bench.  Short, muscle-memory-friendly,
verb-noun subcommands.  The old `ns3-sort-bench` command still works
and forwards to the same `main()`.

## Verbs at a glance

| verb         | what it does |
|--------------|--------------|
| `list`       | enumerate adapters, scorers, contracts, corpora, SpikeForest study-sets / datasets, past runs |
| `load`       | add corpus key(s) to the active plan |
| `unload`     | drop corpus key(s) from the plan |
| `set`        | configure adapters / scorers / output / yaml / delta-frames |
| `reset`      | delete the plan file |
| `info`       | the active plan; with a corpus key, load that corpus and summarize it (channels, duration, GT); `--json` (`show` and `inspect`: the old names) |
| `contract`   | print one adapter's Contract |
| `run`        | execute the plan (or a one-shot via flags) |
| `fk-sweep`   | run fiber_kit over a set of FK_* values; table of fc_session / final scores |
| `tune`       | parameter search for kilosort4 / dartsort / mountainsort5 / spykingcircus2 / slay against the reference |
| `summary`    | corpus × adapter × metric pivot for one scored run |
| `compare`    | diff two scored runs (B − A); regressions and improvements separately |
| `rescore`    | score a run's saved sorts against the reference as it is now (no sorting) |
| `score-curated` | score curated Klusters exports of each sorter, with the curation effort |
| `curate-diff` | spike reassignments and merges / splits between two `.clu` files |
| `inspect-clu` | summarise one `.clu` (units, sizes, hierarchy) |
| `lattice`    | fiber-kit lattice ablation (passes through to `runners.lattice`) |
| `render`     | render a run directory as HTML dashboard |
| `doctor`     | environment / adapter readiness check |
| `help`       | the verbs, or one verb's help: `ns3sb help list runs` = `ns3sb list runs --help` |
| `version`    | the version, Python's and the fiber-kit installed (`--json`) |
| `completion` | print the tab-completion script for bash, zsh or PowerShell |
| `install`    | `install completion`: tab completion for your shell ([below](#tab-completion)) |

Global flags: `-V`/`--version` (= `ns3sb version`), `--plan-path`.

## The active plan

`load` / `set` persist to

    ${XDG_CONFIG_HOME:-~/.config}/ns3-sort-bench/plan.yaml

overridable with `NS3_SORT_BENCH_PLAN=/path/to/plan.yaml`.  Fields:

```yaml
corpora:    [paired_crcns_hc1:d533101, propper_sim_tiny]
adapters:   [botm_ref, fiber_kit, mountainsort5, kilosort4]
scorers:    [pairwise, per_cell]
output_dir: runs/2026-11-03
ns3_yaml:   null         # path, or null
delta_frames: null       # int or null (pairwise match tolerance)
```

Hand-edit it, delete it, or clear with `ns3sb reset`.

## Discovery

Every `list` takes `--json`: a JSON list on stdout and nothing else there
(keys lowercase with `_`, paths absolute, times ISO 8601); messages go to
stderr.

```sh
# What adapters are installed, and which are available right now?
ns3sb list adapters
ns3sb list adapters --available-only

# What scorers are registered?
ns3sb list scorers

# What are the known corpus-key prefixes?
ns3sb list corpora

# What SpikeForest study-sets exist (paired / synthetic)?
ns3sb list study-sets

# What's actually in PAIRED_CRCNS_HC1?
ns3sb list datasets --study-set PAIRED_CRCNS_HC1

# What runs have I done under runs/?
ns3sb list runs runs/
```

## Build a plan

```sh
ns3sb load paired_crcns_hc1:d533101 propper_sim_tiny
ns3sb set adapters botm_ref,fiber_kit,mountainsort5,kilosort4,dartsort
ns3sb set scorers pairwise,per_cell
ns3sb set output runs/2026-11-03

# verify before launching
ns3sb info
```

## Run

```sh
# use the plan
ns3sb run

# dry-run: print the resolved plan, don't execute
ns3sb run --dry-run

# one-shot (flags override the plan but don't mutate it)
ns3sb run --corpus paired_kampff:<item> --adapters fiber_kit,botm_ref

# quiet mode (no per-step progress)
ns3sb run --quiet

# resume: re-run into the same --out, skipping what already sorted
ns3sb run --out runs/0312-g8 --adapters fiber_kit,kilosort4,dartsort --skip-done
```

### Resuming: `--skip-done`

`scores.csv` and `sort_summaries.json` are rewritten after every sorter, and
every finished sort (fiber_kit's stages included) is saved to
`<out>/sorts/<item>/<sorter>.npz`, so a crash or a kill keeps what finished.
Re-run into the same `--out` with `--skip-done` and an (item, sorter) pair
that sorted without error there is not sorted again: its earlier rows are
kept.  Failed and new pairs are sorted.  Rows for sorters left out of this
run's `--adapters` stay in the files.  A kept score is the one computed back
then; to score again without sorting, use `ns3sb rescore` (below).

To sort a finished pair again with other settings, give the run its own
`--out` (or leave out `--skip-done`).

### Klusters sessions: `--export-klusters`

Off unless given (or set in the plan).  Each sorter's session is written to
`<out>/klusters_<sorter>/<item>/` as soon as that sorter finishes,
fiber_kit's stages to `klusters_fiber_kit_<stage>`, and the reference to
`klusters_ground_truth`; open the `sim_session` files in Klusters or
NDManager.  All of them link one shared `.fil` / `.dat` in
`<out>/shared_sessions/<item>/`: for a lab electrode group that is just the
group's channels, copied from the session `.fil` (already filtered, not
filtered again) with a yaml and probe for that channel count.  With
`--skip-done`, a skipped pair with no session yet is exported from its saved
sort; only a pair from before sorts were saved is sorted again.

### Cores and GPU: `-j/--jobs`

`-j N` / `--jobs N` (default: one per physical core; `-1` every CPU, `-2` all but
one) sets SpikeInterface's worker processes for mountainsort5,
spykingcircus2, kilosort4, dartsort and slay, and DARTsort's `n_jobs_cpu`.
SpikeInterface's own default is one process.  `--n-jobs` is the old
spelling and still works.

| sorter | CPU | GPU |
|---|---|---|
| kilosort4, slay | preprocessing / analyzer passes on `--jobs` | CUDA on its own |
| dartsort | `n_jobs_cpu` = `--jobs` | 4 GPU workers (`n_jobs_gpu` in `configs/dartsort.yaml`) |
| spykingcircus2 | every chunked step on `--jobs` | template matching on CUDA (torch engine, spawned workers) unless `configs/spykingcircus2.yaml` has a `matching:` |
| mountainsort5 | filter / whiten / cache on `--jobs`; its clustering and classification are single-threaded | none |
| fiber_kit | its own keys: `FK_SESSION_JOBS` / `FK_POLISH_JOBS` (0 = one per chunk / core in the bundled baseline), `FK_CONSENSUS_WORKERS`, `FK_MANIFOLD_JOBS` | `FIBER_KIT_GPU=1`, `FK_CONSENSUS_TSNE_BACKEND` |
| botm_ref | single process | none |

`ns3sb` sets `OPENBLAS_NUM_THREADS=min(32, CPUs)` before numpy loads unless
you export it: on a 128-thread machine OpenBLAS otherwise runs out of its
buffers inside Kilosort 4 ("too many memory regions", then a segfault).

### What a run writes

| path under `--out` | what |
|---|---|
| `scores.csv` | every score: `scorer, corpus_item, reference_adapter, candidate_adapter, metric, value` |
| `sort_summaries.json` | per sorter: units, spikes, runtime, peak memory, or the error |
| `sorts/<item>/<sorter>.npz` | each sort's spike times and labels (stages too) |
| `corpora.json` | the corpus key of each item, for `rescore` |
| `klusters_<sorter>/<item>/` | Klusters sessions (`--export-klusters`) |
| `shared_sessions/<item>/` | the `.fil` / `.dat` / yaml / probe they share |
| `fiber_kit/<item>/` | fiber-kit's scratch session, logs and merged `fiber-kit.yaml` (`--keep-fk-artifacts`) |
| `rescore.json`, `scores.prev.csv` | after `ns3sb rescore` |

Peak memory is the process-wide high-water mark, so a sorter that runs after
a memory-hungry one reports that one's peak.

Flag precedence: CLI flags > plan > defaults.  CLI flags never mutate
the plan — add to the plan with `load` / `set` for persistence.

## Sweep fiber-kit settings

```sh
# list the runs first: the default sweeps fiber-session knobs one at a time
ns3sb fk-sweep --corpus paired_crcns_hc1:d11221_d11221.001 \
               --out runs/fk_sweep --dry-run

# your own keys and values; --grid runs every combination instead
ns3sb fk-sweep --corpus paired_crcns_hc1:d11221_d11221.001 --out runs/fk_sweep \
               --set FK_SESSION_RKK_PENALTY_MIX=0,0.5,1 --set FK_SESSION_DIPSPLIT=0,1 --grid
```

Each setting runs `ns3sb run --adapters fiber_kit --scorers per_cell` in
`<out>/<setting>/`, in a fresh temporary folder, with `$FK_CONFIG` set to
`<out>/<setting>/fk-tuning.yaml`: the base tuning (`--base-config`, default
`$FK_CONFIG`) plus that setting.  A first `baseline` run uses the base
tuning alone.  The table (also `<out>/sweep.csv`) gives cluster count, IoU,
recall and precision at fc_session (fiber-session's sort) and at the final stage.  Finished
settings are reused when you run the same sweep again; `--rerun` forces them.

## Tune the other sorters

fiber-kit is tuned with fiber-kit's own `fiber-tune` (and `fk-sweep` above).
`ns3sb tune` is the same regime for the other sorters: coordinate ascent over
lists of values on a window of the recording, then a confirm of the best few
on the whole recording.  Bundled specs: `configs/tune/{kilosort4,dartsort,
mountainsort5,spykingcircus2,slay}.yaml`; pass an adapter name to use one, or
a path to your own.  What each bundled knob does, sorter by sorter:
[tuning.md](tuning.md).

```sh
K=lab:/data/0312/s.yaml:8:stderiv_C5:fc_unmix_t2_h
ns3sb tune search  kilosort4 --corpus $K --dry-run      # the knobs and values
ns3sb tune search  kilosort4 --corpus $K                # 30 min window (spec: window_min)
ns3sb tune confirm kilosort4 --corpus $K --top 3        # the best 3, whole recording
ns3sb tune show    kilosort4 --corpus $K
ns3sb run --corpus $K --adapters kilosort4 \
          --sorter-config kilosort4=runs/tune/kilosort4/best.yaml --out runs/0312-g8-tuned
```

- **Knobs** are dotted paths into the sorter's `sort()` arguments:
  `run_kwargs.<param>` for the SpikeInterface sorters and DARTsort (a nested
  SpyKING CIRCUS 2 parameter such as
  `run_kwargs.detection.method_kwargs.detect_threshold` is set on top of that
  dict's SpikeInterface defaults), `ks_kwargs.run_kwargs.<param>` and
  `slay_kwargs.<param>` for SLAy.  Every trial starts from the bench's own
  configs (`configs/<adapter>.yaml`).
- **Search**: from `start:`, each knob in turn at each listed value with the
  others at the current best; a value is kept when the objective rises by
  `min_gain`.  Stages in spec order, `passes` times, stopping when a pass
  changes nothing.
- **Objective**: an arithmetic expression over the scorers' metric names
  (`ari`, `purity`, `completeness`, `n_matched_spikes`, `n_ref_spikes`,
  `iou`, `recall`, `prec`, `cells_ge_80`, `n_cand`, ...).  The default,
  `ari * n_matched_spikes / n_ref_spikes`, is ARI weighted by the share of
  reference spikes matched, so detecting only the easy spikes does not pay.
  `--objective` overrides it.
- **Results** in `runs/tune/<name>/` (`--out`): `trials.jsonl` (every
  trial's knobs, full kwargs, metrics, objective), `sorts/` (every trial's
  sort), and `best.yaml` (the winner's full `sort()` arguments, for
  `--sorter-config`).  A trial is keyed by a hash of the sorter, its version,
  the corpus key, the window and the kwargs, so a stopped search resumes
  without sorting again.  `ns3sb tune rescore` scores every recorded trial
  against the reference as it is now.
- **SLAy** re-runs Kilosort 4 every trial: tune Kilosort 4 first and put its
  winner under the SLAy spec's `set:` as `ks_kwargs.run_kwargs.<key>`.
- `--sorter-config` with `--skip-done` skips a sorter that already finished
  in `--out`: give a tuned run its own `--out`.

A reference that is itself a fiber-kit sort, or still being curated, is what
the search fits: the winner agrees best with that reference.  Confirm against
a curated tag before reading the other sorters' numbers as accuracy.

## Inspection

```sh
# summarise a corpus without running anything
ns3sb info paired_crcns_hc1:d533101

# dump one adapter's Contract (text, markdown, or YAML)
ns3sb contract fiber_kit
ns3sb contract fiber_kit --format markdown
ns3sb contract fiber_kit --format yaml

# all adapters' Contracts at once
ns3sb list contracts
```

## Environment check

```sh
ns3sb doctor          # one line per check: ok / warn / FAIL / info
ns3sb doctor --json   # {"head", "checks": [{"level", "what", "detail"}], "problems", "warnings"}
```

It exits 1 when Python is older than 3.10 or a core package is missing;
an optional sorter that is not installed, or an adapter that cannot run
here, is information (`info`), not a problem.  It reports Python, the
core packages, the optional sorter packages, CUDA and each adapter's
readiness.

## Tab completion

```sh
ns3sb install completion              # your login shell's (from $SHELL; PowerShell on Windows)
ns3sb install completion --shell zsh  # or bash, powershell
ns3sb install completion -n           # say what it would write, write nothing
```

The script is cli-lexicon's (the engine fiber-kit's `fk`, neurosuite-3's
`ndm` and FreeDLC's `fdlc` use) and is made from ns3sb's parser: install
it again after an update; `ns3sb doctor` says when it is out of date.  It
completes every verb, option and choice, and:

| value | completes to |
|---|---|
| `--adapters`, `set adapters`, `contract`, `--sorter` | the registered adapters, comma-separated (`kilosort4,fi<TAB>`) |
| `--scorers`, `set scorers` | the registered scorers, comma-separated |
| `load`, `info`, `--corpus` | `propper_sim*`, the prefixes (`lab:`, `paired_crcns_hc1:`, ...) and the plan's corpora; after `lab:` the session yaml |
| `unload` | the active plan's corpora |
| run folders, `--out`, `--fk-config`, `.clu` files | directories and files |

The adapters and scorers are those registered when the script was made.
`paired_<set>:<item>` items are not offered: they come from SpikeForest's
index (`ns3sb list datasets --study-set ...`).  bash and zsh run no Python
to complete; PowerShell's script runs the lookup in the Python that made
it.

| shell | the script | the startup file |
|---|---|---|
| bash | `~/.local/share/bash-completion/completions/ns3sb` | a sourcing line in `~/.bashrc` (`~/.bash_profile` on macOS) only where bash-completion 2 does not load it |
| zsh | `~/.zfunc/_ns3sb` | `fpath=(~/.zfunc $fpath)` in `~/.zshrc`, before compinit |
| PowerShell | `%LOCALAPPDATA%\cli-lexicon\completions\ns3sb.ps1` | a line loading it in the profile |

## Review past runs

```sh
# A pivot table for one run (corpus × adapter rows, metric columns)
ns3sb summary runs/2026-11-03
ns3sb summary runs/2026-11-03 --metric accuracy,f1,precision,recall
ns3sb summary runs/2026-11-03 --format csv > review.csv

# Diff two runs: value_b - value_a, biggest absolute movers first
ns3sb compare runs/baseline runs/candidate
ns3sb compare runs/baseline runs/candidate --only-regressed
ns3sb compare runs/baseline runs/candidate --only-improved
ns3sb compare runs/baseline runs/candidate --metric accuracy --adapter fiber_kit
```

`compare` joins on `(corpus_item, candidate_adapter, scorer, metric)`.

```sh
# Re-score a run's saved sorts against the reference as it is NOW (no sorting),
# e.g. after another curation session on the reference .clu
ns3sb rescore runs/0312-g8
ns3sb rescore runs/old-run --corpus lab:/data/0312/s.yaml:8:stderiv_C5:fc_unmix_t2_h
```

`rescore` reads `<run>/sorts/` and resolves each item's corpus key again from
`<run>/corpora.json` (written by `run`; pass `--corpus` for runs made before
it), so a reference still being curated is re-read from disk.  It rewrites
that item's rows in `scores.csv`, keeps the previous file as
`scores.prev.csv`, and records the key and the reference's size in
`rescore.json`.
Rows present in only one run keep that side's value with the other as `—`.

## Your own data (lab sessions)

```sh
# Default group / variant / tag (g7 pyramidal, stderiv_C5_D34, exp_final)
ns3sb load lab:/data/g7_session.yaml
# All four spelled out
ns3sb load lab:/data/g6_0316.yaml:6:stderiv_C5_D34:exp_final
```

The curated sort named by `<variant>:<tag>` serves as the reference
SortedResult: `<base>.clu.<variant>.<group>.<tag>`, with the stage's own
`.res` if it has one, else the group's shared `.res` under whatever token it
was detected with (e.g. `.res.stderiv_S3.<group>`).  Every registered adapter
is run on the group's channels and scored against it.

Nothing is written beside the session.  The SpikeInterface sorters read the
group's channels into memory; the fiber_kit adapters sort a scratch copy
(`<out>/fiber_kit/<item>/` with `--keep-fk-artifacts`, else a temporary folder
removed after the sort):

- copied: the session yaml and, for the group, every untagged
  `.res` / `.spk` / `.fet` / `.pca` / `.nst` of each waveform space (no
  super-sampled `_U` copies, no stage-tagged files, so no earlier `fc_*` stage
  or curation is read or overwritten);
- symlinked: the `.fil` / `.dat`, and the probe files the yaml names relative
  to its folder.

A session whose yaml says `databank: {layout: units, version: 1}` keeps each
group's files in `units/probe_<id+1>/spk_group_<g>/` (neurosuite-3
`doc/ndmanager-plugins/formats/databank.md`).  The reference stage and the
group's files are read from there.  The scratch copy is flat, with the
group's files beside its yaml, so the copied yaml says
`databank: {layout: flat, version: 1}`.  The same goes for the yaml of a
`--export-klusters` session.  ns3-sort-bench uses fiber-kit's resolver
(`neuro_io.layout_base`, fiber-kit 0.74.0 and later) when it is installed,
else the same rule of its own.  A layout or version it does not know stops
the run.

The plan runs in the session's own method, read off its `.spk` the way
fiber-pipeline does (`.spk.stderiv.<g>`, else the one `stderiv_*` token), and
is read back in that method.  The bundled tuning is the standard-method one,
so give the session's own:

```sh
ns3sb run --corpus lab:/data/0312/sirotaA-jg-000005-20120312.yaml:8:stderiv_C5:cur_pl \
          --adapters fiber_kit --fk-config /data/0312/fiber-kit-exp-0312.yaml \
          --keep-fk-artifacts --out runs/0312-g8
# --fk-method stderiv_C5   when the session has more than one stderiv .spk
```

The `--fk-config` keys are merged over the bundled baseline
(`configs/fiber_kit.yaml`) and win; the merged file the stages ran with is
`<out>/fiber_kit/<item>/fiber-kit.yaml` under `--keep-fk-artifacts`.  A
`pipeline:` in it replaces the bundled plan, and the readback follows the
plan that ran: the last step's `out:` is the fiber_kit result, every earlier
`out:` a stage row, and fiber-unmix's hierarchical `<out>_h` a stage row too.
For the bundled plan that is `fc_unmix` with `fc_session`, `fc_polish`,
`fc_clean`, `fc_xcm`, `fc_unmix_h`; for the 0312 `_t2` plan `fc_unmix_t2` with
`fc_session` ... `fc_xcm_t2`, `fc_unmix_t2_h`.

### A reference that is still being curated

The corpus key's `<variant>:<tag>` is read when the run starts.  While that
`.clu` is being curated, score the saved sorts again after each session
instead of sorting again:

```sh
ns3sb run --corpus lab:/data/0312/s.yaml:8:stderiv_C5:fc_unmix_t2_h \
          --adapters fiber_kit,kilosort4,dartsort,mountainsort5,spykingcircus2,slay \
          --scorers pairwise,per_cell --export-klusters --keep-fk-artifacts \
          --fk-config /data/0312/fiber-kit.yaml --out runs/0312-g8
# ... curate fc_unmix_t2_h in Klusters ...
ns3sb rescore runs/0312-g8
ns3sb summary runs/0312-g8
```

When the reference is itself a fiber-kit sort, the fiber_kit rows partly
measure fiber-kit agreeing with itself; read them against the other sorters
with that in mind.

## Dashboard

```sh
ns3sb render runs/2026-11-03
```

Reads `scores.csv` and `sort_summaries.json`, writes an HTML dashboard
alongside them.

## Lattice ablation

```sh
ns3sb lattice --help
ns3sb lattice --corpus propper_sim_medium --out runs/lattice/2026-11-03
```

All flags after `lattice` are forwarded to `runners.lattice.main`
untouched.
