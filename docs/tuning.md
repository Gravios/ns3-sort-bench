# Tuning knobs, sorter by sorter

What `ns3sb tune` searches for each sorter (the bundled specs in
`src/ns3_sort_bench/configs/tune/`), what each knob does, and which way it
trades.  How the search runs is in [cli.md → Tune the other sorters](cli.md#tune-the-other-sorters).

Columns:

- **default**: the sorter's own default (upstream, or SpikeInterface's wrapper default);
- **bench**: where the bench's `configs/<sorter>.yaml` starts the search, when it differs;
- **searched**: the values the spec tries;
- **lower / higher**: what moving the value that way does.

Written for the lab's 8-site shank groups at 32,552 Hz, sorted from the
already-filtered `.fil`.  Distances are in µm, read off the session's probe
files (`probes:` in the session yaml; before sb-0027 every lab group got a
20 µm line instead).  A radius larger than the group's span changes nothing.

| groups (0312) | probe | sites | nearest neighbour | whole group |
|---|---|---|---|---|
| 1-8 | Buzsaki64L, one octrode shank each | 8, 20 µm apart in depth, staggered ±9-21 µm sideways | 22-42 µm | 142 µm |
| 9-12 | A1x32-6mm-50-177, 8 consecutive sites each | 8 in a line, 50 µm pitch | 50 µm | 350 µm |

So on an octrode a 50 µm radius takes in a site's two or three nearest
neighbours, 100 µm about half the shank, and 150 µm or more all of it.  The
bundled specs are set for the octrode groups; for a linear-shank group scale
the radii by about 2.5.

## Kilosort 4 (4.1.7)

| knob | default | bench | searched | what it does | lower / higher |
|---|---|---|---|---|---|
| `Th_universal` | 9 | | 6, 7, 8, 10, 11 | Detection threshold (whitened units) in the first pass, which uses generic templates; the spikes it finds are what the learned templates are built from. | Lower: smaller units get a template, but noise clusters appear.  Higher: only large units are learned. |
| `Th_learned` | 8 | | 5, 6, 7, 9, 10 | Detection threshold in the final pass with the learned templates: which events are extracted as spikes of a unit. | Lower: more of each unit's small spikes (recall), more false positives.  Higher: purer, less complete units. |
| `Th_single_ch` | 6 | | 4, 5, 8 | Single-channel threshold-crossing level (whitened SDs) for the events the generic templates are computed from. | Lower: the generic templates are also shaped by small events. |
| `template_sizes` | 5 | | 3, 7 | Number of spatial sizes of the generic templates, multiples of `min_template_size`. | More: a better fit to units of different spatial extent, slower. |
| `min_template_size` | 10 µm | | 20, 30 | SD of the smallest Gaussian spatial envelope of the generic templates. | Should sit near the site spacing (22-42 µm on an octrode): well below it gives one-channel templates. |
| `max_channel_distance` | 32 µm | | 20, 50 | Templates farther than this from their nearest channel are not used; it also limits the distance between channels compared during clustering. | Lower: only positions on or near a site, more local clustering.  Higher: positions between and beyond sites. |
| `ccg_threshold` | 0.25 | | 0.1, 0.4 | Refractory violations allowed in the cross-correlogram of two clusters, as a fraction of its baseline; used to decide splits and merges. | Lower: stricter, fewer merges, splits accepted more easily.  Higher: more merges. |
| `acg_threshold` | 0.2 | | 0.1, 0.3 | Refractory violations allowed in a cluster's own autocorrelogram, as a fraction of baseline; decides which units are "good", which steers the splits and merges. | Lower: fewer units count as good. |
| `cluster_downsampling` | 20 | | 5, 50 | One spike in N is a landmark of the clustering graph (capped at `max_cluster_subset`, 25,000). | Lower: finer clustering, slower. |
| `duplicate_spike_ms` | 0.25 | | 0.15, 0.5 | A spike of a cluster this soon after the previous one is treated as an artifact and removed (0 = off). | Higher removes more; burst intervals are well above 0.5 ms. |

Set by the bench and not searched:
- `do_CAR: false`: a common average reference over 8 sites subtracts the spikes themselves.
- `nblocks: 0`: drift correction needs more sites than a group has.
- `dmin` / `dminx`: read off the probe.
- `whitening_range`: 32 channels, so any value of 8 or more is the same on a group.
- `nearest_chans`: forced down to 8.
- `nt`: 61 samples = 1.9 ms at 32,552 Hz.
- `highpass_cutoff`: 300 Hz; Kilosort filters the `.fil` again.

## MountainSort 5 (scheme 2)

| knob | default | bench | searched | what it does | lower / higher |
|---|---|---|---|---|---|
| `detect_threshold` | 5.5 | 4.5 | 4.0, 5.0, 5.5, 6.0 | Detection threshold in whitened noise units. | Lower: small units and more noise.  Higher: only large spikes. |
| `detect_time_radius_msec` | 0.5 | | 0.3, 0.8 | Detections closer than this in time, within the channel radius, keep only the largest. | Higher: fewer double detections, more collisions lost. |
| `scheme2_detect_channel_radius` | 50 | 150 | 50, 100 | Channel radius of that suppression in phase 2, the pass over the whole recording. | Lower: two nearby units firing together are both kept. |
| `scheme2_phase1_detect_channel_radius` | 200 | 150 | 60, 100, 200 | The same radius in phase 1, the clustering of the training data. | As above, for the training set. |
| `snippet_T1` / `snippet_T2` | 20 / 20 | 16 / 16 | 12, 20 | Samples before / after the peak in each snippet (16 ≈ 0.49 ms). | Shorter cuts the repolarization; longer adds noise. |
| `snippet_mask_radius` | 250 µm | | 60, 100 | Channels farther than this from the peak channel are zeroed in the features. | Lower: features from the unit's own sites only.  250 covers the whole group. |
| `npca_per_channel` | 3 | | 2, 4 | PCA components per channel in the first feature space. | More: finer shape differences, more noise dimensions. |
| `npca_per_subdivision` | 10 | | 5, 15 | Components recomputed inside each branch of the isosplit clustering. | More: subtler splits within a branch. |
| `scheme2_training_duration_sec` | 300 | | 600, 1200 | Seconds of recording, sampled uniformly, that phase 1 clusters.  A unit silent then is not found. | Longer: more units, especially sparse ones; slower. |
| `scheme2_max_num_snippets_per_training_batch` | 200 | | 100, 400 | Snippets per cluster used to train the classifier that labels the rest. | More: a steadier classifier. |

Set by the bench and not searched:
- `scheme: 2`;
- `detect_sign: -1`;
- `filter`: 300–6000 Hz, again on the `.fil`;
- `whiten: true`.

MountainSort 5's clustering and classification are single-threaded.

## SpyKING CIRCUS 2 (SpikeInterface 0.105)

A knob inside one of SC2's nested parameter dicts is set on top of that dict's
SpikeInterface defaults.

| knob | default | bench | searched | what it does | lower / higher |
|---|---|---|---|---|---|
| `detection.method_kwargs.detect_threshold` | 5 | 4.5 | 4.0, 5.0, 5.5, 6.0 | Matched-filter detection threshold (noise SDs). | Lower: smaller units and more noise peaks. |
| `general.radius_um` | 100 | 150 | 50, 75, 100, 200 | Neighbourhood used by every step: detection, features, templates, matching. | Lower: more local, separates neighbouring units, loses a unit's far sites. |
| `filtering.freq_min` | 150 | | 300 | High-pass corner of SC2's own filter, applied on top of the `.fil`. | Higher: less LFP leakage, smaller broad spikes. |
| `general.ms_before` / `ms_after` | 0.5 / 1.5 | | 0.8, 1.0 / 1.0, 2.0 | Template window around the peak. | Wider: more of the waveform, more overlap with neighbours' spikes. |
| `whitening.mode` | local | | global | Whitening per channel neighbourhood or over all channels. | On 8 sites they are close; global is steadier with few spikes. |
| `selection.method_kwargs.min_n_peaks` | 100,000 | | 30,000; 300,000 | Peaks sampled for clustering.  SC2 takes max(`min_n_peaks`, `n_peaks_per_channel` × channels), and on 8 channels the floor decides. | More: sparse units get enough peaks to form a cluster; slower. |
| `merging.max_distance_um` | 50 | | 25, 100 | Templates with peak channels farther apart are not merge candidates. | Higher: more merges across sites. |
| `cleaning.min_snr` | 5 | | 3, 4, 6 | Templates below this SNR are dropped before matching. | Lower: keeps small units, and noise templates. |
| `min_firing_rate` | 0.1 Hz | | 0.01, 0.05 | Units below this rate are removed at the end (0.1 Hz over 5.8 h is about 2,100 spikes). | Lower: sparse CA1 cells survive. |

Set by the bench and not searched:
- `apply_motion_correction: false`;
- `detection.method`: matched filtering;
- `matching`: circus-omp, on CUDA when there is a GPU.

## DARTsort (0.5.31)

DARTsort scales every channel to unit noise first, and its thresholds are in
those units.

| knob | default | bench | searched | what it does | lower / higher |
|---|---|---|---|---|---|
| `voltage_threshold` | 3 | | 2.5, 4.0 | Peak threshold (noise SDs) of the first detection. | Lower: more candidate events for the later steps. |
| `initial_threshold` | 9 | | 6.0, 7.5, 10.5, 12.0 | The drop in the residual's norm that an event must give to be subtracted in the first, neural-net-denoised pass. | Lower: smaller and overlapping spikes are taken; more noise. |
| `matching_threshold` | 6 | | 4, 5, 7, 8 | The same drop, in template matching with the cluster templates. | Lower: higher recall, more false matches. |
| `deduplication_ms` | 0.25 | | 0.15, 0.5 | Detections closer than this, within the deduplication radius, are one event. | Higher: fewer double detections, more collisions merged. |
| `subtraction_radius_um` | 200 | | 75, 125 | Channels an event is subtracted on. | Lower: a unit's far sites keep its residue. |
| `featurization_radius_um` | 150 | | 75, 100 | Channels the clustering features use. | Lower: more local features. |
| `fit_radius_um` | 75 | | 50, 100 | Channels the per-unit models are fitted on. | |
| `temporal_pca_rank` | 8 | | 5, 12 | Temporal PCA components per channel. | More: finer shape, more noise. |
| `matching_iterations` | 1 | | 2 | Rounds of re-clustering and template matching. | More: templates refined on the matched spikes; slower. |
| `preprocessing` | ibllikecmr | | standardize | `ibllikecmr` standardizes and subtracts the common median across channels; `standardize` only standardizes. | On one shank group the median carries the spikes, so `standardize` keeps them.  `none` would leave the thresholds in raw units. |

Set by the bench and not searched:
- `do_motion_estimation: false`;
- `peak_sign: neg`;
- the waveform windows (`ms_before`, `ms_after`, `alignment_ms`), snapped to whole samples by the adapter;
- `n_jobs_cpu` / `n_jobs_gpu` from `--n-jobs` / CUDA.

## SLAy (merge pass on Kilosort 4)

SLAy reruns Kilosort 4 in every trial.  Tune Kilosort 4 first and fix its
winner under the SLAy spec's `set:` (`ks_kwargs.run_kwargs.<key>`).

| knob | default | searched | what it does | lower / higher |
|---|---|---|---|---|
| `merge_parameters` | auto | five fixed dicts around {k1 0.25, k2 1, merge_threshold 0.5} | The merge decision: a pair merges when similarity + k1 × CCG significance − k2 × refractory penalty exceeds `merge_threshold`.  `auto` fits the three on artificial splits of the sort's own units (needs units with ≥ 1,000 spikes). | Lower `merge_threshold`: more merges.  Higher k1: the CCG counts more.  Higher k2: refractory violations veto harder. |
| `similarity_threshold` | 0.4 | 0.2, 0.3, 0.5, 0.6 | Pairs below this waveform similarity are not scored at all. | Lower: more candidate pairs. |
| `max_distance` | 100 µm | 50, 200 | Pairs whose peak channels are farther apart are not scored. | Higher: candidates across more of the group. |
| `maximum_contamination` | 0.15 | 0.1, 0.2, 0.3 | Refractory contamination a merged unit may have. | Lower: stricter, fewer merges. |
| `similarity_type` | autoencoder | l2 | Waveform similarity from an autoencoder trained on the sort's snippets, or the L2 distance of the templates. | `l2` is faster and needs no training; the autoencoder is SLAy's default. |
| `splitting_probability` | 0.4 | 0.3, 0.5 | Share of units split artificially when `merge_parameters` is auto. | Only acts under auto. |

## What none of this changes

The search fits the reference.  Against `fc_unmix_t2_h`, a fiber-kit sort
still being curated, the winner is the configuration that sorts most like
fiber-kit.  Re-run `ns3sb tune rescore` and `confirm` against the finished
curation before reading the tuned scores as accuracy.
