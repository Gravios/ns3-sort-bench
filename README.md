<h1><picture>
  <source media="(max-width: 600px)" srcset="docs/images/banner-narrow.png">
  <img src="docs/images/banner.png" width="100%" alt="ns3-sort-bench">
</picture></h1>

Cross-sorter benchmark harness for **neurosuite-3 / fiber-kit** sessions.
Compares spike-sorting algorithms on a unified metric schema and shared
corpora, with per-adapter *contracts* describing exactly how each sorter
interfaces with the ns3 session yaml.

Target sorters:

- **BOTM reference** — literal Pröpper 2015 §3.4 (in-tree, no deps)
- **fiber-kit** — the subject of the comparison; three modes
- **Kilosort 4** — Pachitariu 2024
- **DARTsort** — Boussard, Varol, Paninski 2023+
- **SLAy** — Koukuntla et al. 2025 (merge-step post-pass on Kilosort 4)
- **MountainSort 5**, **Tridesclous 2**, **SpykingCircus 2**
- **32 lattice-ablation configs** of fiber_deconv (OMP / SIC-A / SIC-B /
  SIC-C × integer / R=4 bank × amp-prior on/off × VAR(4) / spatial-only)

## Install

Not on PyPI: clone the repository and install from the checkout.  Keep
the quotes round an extra; zsh reads `[...]` as a glob otherwise.

```sh
git clone --recurse-submodules https://github.com/Gravios/ns3-sort-bench.git && cd ns3-sort-bench
pip install -e .                                  # core (BOTM reference + simulator)
pip install -e '.[fiber-kit]'                     # + the fiber-kit chain + lattice
pip install -e '.[kilosort4]'                     # + Kilosort 4 (GPU recommended)
pip install -e '.[dartsort]'                      # + DARTsort (GPU required)
pip install -e '.[slay]'                          # + SLAy (merge post-pass on KS4; Gravios/SLAy fork)
pip install -e '.[mountainsort5,tridesclous2]'    # + SI-wrapped sorters
pip install -e '.[spykingcircus2]'                # + SpykingCircus 2 (built into SpikeInterface)
pip install -e '.[spikeforest]'                   # + SpikeForest corpus
pip install -e '.[ibl]'                           # + IBL ONE API corpus
pip install -e '.[all-cpu]'                       # everything CPU-only
```

`--recurse-submodules` also gets [cli-lexicon](https://github.com/Gravios/cli-lexicon) (the
command-line vocabulary and tab-completion engine ns3sb shares with fiber-kit and neurosuite-3) in
`external/cli-lexicon`; pip installs it at the same commit, so the install does not need it.
Getting it later and updating it: [INSTALL.md](INSTALL.md#cli-lexicon-a-submodule).

## Dependencies

Core dependencies are ranges, so the harness installs into the
environment that already holds fiber-kit and neurosuite-3's Python
helpers without replacing their numpy / scipy / pyyaml (the three carry
fiber-kit's floors).  SpikeInterface is held to one minor series, since
a point release there can change spike matching.

| Package | Range | Version in `requirements.lock` |
|---|---|---|
| numpy | `>=1.21` (SpikeInterface needs 2.0) | 2.5.4 |
| scipy | `>=1.7` | 1.18.1 |
| pyyaml | `>=5.3` | 6.0.3 |
| pandas | `>=2.2` | 3.1.0 |
| spikeinterface | `>=0.105.4,<0.106` | 0.105.4 |
| probeinterface | `>=0.4.0` | 0.4.2 |
| neo | `>=0.14.5` | 0.14.6 |
| tqdm | any | 4.70.1 |

For numbers that must be reproducible, use a fresh environment with the
exact set: `pip install -r requirements.lock && pip install -e .`.

SpikeInterface 0.105 itself requires `zarr<3` and `numcodecs<0.16` on
Python < 3.14, so pip moves those two down if a newer zarr is installed;
that comes from SpikeInterface, not from this package.

Optional sorter extras pin their upstream to its latest known-good
release (Kilosort 4.1.7, MountainSort 5.0.5.9, Tridesclous 1.6.9,
DARTsort 0.5.31, SLAy from the Gravios/SLAy fork's main).

## Contracts

Every adapter declares a formal `Contract` naming:

1. which ns3-yaml fields it reads (required and optional, as dotted paths)
2. what preconditions it imposes on the recording (channel count, dtype,
   duration, probe geometry, signal space)
3. what shape its `SortedResult` has (unit-id convention, templates
   emitted, per-group vs whole-session)
4. its capabilities (drift-aware, overlap-resolution semantics, GPU
   requirement, torch requirement, supports stderiv-transformed input)
5. its resource estimates (RAM, CPU cores, GPU VRAM, seconds per minute
   of recording)
6. known limitations
7. the exact `pyproject.toml` upstream pin it was tested against

The harness validates `(ns3_yaml, recording) ↔ contract` before every
sort; violations produce a logged skip, not a mid-sort traceback.

Browse all contracts:

```sh
ns3sb list contracts                       # one-line summary each
ns3sb contract fiber_kit --format markdown # one adapter in full
```

See `CONTRACTS.md` for a catalog.  It is generated from the adapter
source files: edit `src/ns3_sort_bench/adapters/*.py` and regenerate it
from `ns3sb contract <name> --format markdown` for each adapter.

## Quick start

```python
from ns3_sort_bench import BenchmarkRun, adapter_registry, scorer_registry
import ns3_sort_bench.adapters, ns3_sort_bench.scorers  # populate registries
from ns3_sort_bench.simulator import make_propper_overlap_corpus

bench = BenchmarkRun(output_dir="runs/first")
bench.add_corpus(make_propper_overlap_corpus(name="sim_tiny"))
bench.add_adapter(adapter_registry["botm_ref"])
for s in ("pairwise", "per_cell", "propper_overlap"):
    bench.add_scorer(scorer_registry[s])

df = bench.go()
print(df.pivot_table("value", ["corpus_item", "metric"], "candidate_adapter"))
```

CLI (`ns3sb`; full reference in [docs/cli.md](docs/cli.md)):

```sh
ns3sb doctor                                   # which sorters are ready here
ns3sb install completion                       # tab completion (bash, zsh, PowerShell)
ns3sb list adapters --available-only
ns3sb run --corpus propper_sim_tiny --adapters botm_ref,fiber_kit --out runs/first
ns3sb summary runs/first                       # corpus x sorter x metric table
ns3sb compare runs/first runs/second --only-regressed
ns3sb render runs/first                        # HTML dashboard
```

`ns3-sort-bench` is the same command under its old name.

## Lab sessions

A corpus key `lab:<session yaml>:<group>:<variant>:<tag>` sorts one
electrode group and scores it against `<base>.clu.<variant>.<group>.<tag>`
(a curated sort, or one being curated).  Nothing is written beside the
session: fiber_kit sorts a scratch copy, the other sorters read the group's
channels.  The session may be flat or in neurosuite-3's `units` databank
layout (each group's files in `units/probe_<P>/spk_group_<G>/`); the scratch
copy and the Klusters exports are flat either way.

```sh
ns3sb run --corpus lab:/data/0312/s.yaml:8:stderiv_C5:fc_unmix_t2_h \
          --adapters fiber_kit,kilosort4,dartsort,mountainsort5,spykingcircus2,slay \
          --scorers pairwise,per_cell --export-klusters --keep-fk-artifacts \
          --fk-config /data/0312/fiber-kit.yaml --out runs/0312-g8
```

- `--fk-config` is merged over the bundled fiber-kit baseline; a
  `pipeline:` in it replaces the bundled plan, and every `out:` of the plan
  that ran is scored (the last as `fiber_kit`, the others as
  `fiber_kit@<stage>`, plus fiber-unmix's hierarchical `<out>_h`).
- `--export-klusters` writes each sorter's Klusters session to
  `<out>/klusters_<sorter>/<item>/` as it finishes.
- `--skip-done` resumes a run: finished sorters are not sorted again.
- `ns3sb rescore <out>` scores the saved sorts against the reference as it
  is on disk now, after more curation, without sorting.
- `ns3sb tune search|confirm <adapter> --corpus <key>` searches a sorter's
  parameters against the reference (kilosort4, dartsort, mountainsort5,
  spykingcircus2, slay; bundled specs in `configs/tune/`), and
  `ns3sb run --sorter-config <adapter>=runs/tune/<adapter>/best.yaml` runs the
  winner.  fiber-kit has its own `fiber-tune`.  The knobs, sorter by
  sorter: [docs/tuning.md](docs/tuning.md).

## Cores and GPU

`-j/--jobs` (default one per physical core) sets SpikeInterface's worker
processes for the SI-based sorters; with CUDA, SpyKING CIRCUS 2's template
matching and DARTsort's GPU workers use the card, and Kilosort 4 and SLAy
pick it up on their own.  fiber-kit's parallelism is its own `FK_*_JOBS`
keys, at one worker per chunk / core for session and polish in the bundled
baseline.  MountainSort 5's clustering is single-threaded.  Details:
[docs/cli.md → Cores and GPU](docs/cli.md#cores-and-gpu--j--jobs).

## Writing a new adapter

Three steps:

1. Create `src/ns3_sort_bench/adapters/<name>.py`
2. Declare `CONTRACT = Contract(...)` as a module-level constant
3. Subclass `SorterAdapter`:
   - `name = "<name>"`
   - `@property` `contract` returns `CONTRACT`
   - implement `sort(recording, *, ns3_yaml=None, **kwargs) -> SortedResult`
   - implement `available() -> (bool, str)` — probe for upstream package
   - register with `_register(adapter_registry, YourAdapter(), "<name>")`

See `adapters/botm_ref.py` for a reference implementation with no
third-party dependencies.

## Writing a new scorer

Subclass `Scorer`, implement `__call__(reference, candidate, **kwargs)`
returning a `ScoreResult`.  Register with `_register(scorer_registry, ...)`.

## Related

- [neurosuite-3](https://github.com/Gravios/neurosuite-3) — the parent toolchain
- [fiber-kit](https://github.com/Gravios/fiber-kit) — the sorter under study
- Pröpper, R. (2015), "New tools for electrophysiological data analysis
  and their application to a working memory study," TU Berlin dissertation
- Boussard et al. (2023), "DARTsort: A modular drift tracking spike sorter"
- Pachitariu et al. (2024), "Kilosort 4"
- Koukuntla et al. (2025), SLAy, bioRxiv 10.1101/2025.06.20.660590

## License

MIT.
