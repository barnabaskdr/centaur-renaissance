# sunquakes-per-flare

Sunquakes, the helioseismic waves some solar flares launch, are catalogued from holography maps a person vets. This folder builds automated detectors from public SDO/HMI Dopplergrams and tests them against Sharykin and Kosovichev's cycle-24 catalogue, each under a rule frozen before it met held-out flares, with a quiet window at the same position paired to every flare.

## Method

Each held-out test's rule was frozen, dated, before its windows were fetched; each script's docstring names its rule. Method development and the detector retune ran only on spent development windows, and the post hoc checks are kept apart in `referee_checks.py` and labelled exploratory in the note.

| Script | What it gives |
|---|---|
| `sharykin_kosovichev_2020.py`, `hek_flare_counts.py` | The cycle-24 sunquake table with HEK flare positions, and the flare counts per year |
| `ranged_fetch.py`, `fetch.sh` | HMI 45 s Dopplergram rows fetched by HTTP byte range, or whole, from JSOC |
| `reproduce_2017_flare.py`, `time_distance_plot.py` | The reproduce check: the 2017-09-06 X9.3 sunquake's source and time-distance ripple |
| `time_distance_egression.py`, `acoustic_holography.py`, `pooled_green_functions.py`, `synthetic_injection.py` | The detectors developed on that flare, and synthetic sunquakes to size them |
| `blind_recovery_test.py` | The first frozen test, on a seeded draw of the catalogue's flares |
| `development_rerun.py`, `detector_retune.py`, `flare_centred_rerun.py`, `centring_comparison.py` | The retune on the spent development windows only |
| `strong_flare_test.py`, `weak_flare_test.py` | The held-out tests at M4.7 and above, and below it |
| `referee_checks.py` | Post hoc checks: exact intervals, the chance a good detector passes, quiet-window levels and flare-against-own-null signs |
| `figures.py` | The note's figure, from the logged scores |

## Layout

```
src/sunquake_census/
  sources/   the catalogue, flare positions and Dopplergram fetchers
  method/    the reproduce check and the detectors, with synthetic injections
  heldout/   the frozen tests, the development retune, the run script for the compute host and the post hoc checks
  figures.py the note's figure
data/h1/     the held-out window plans, kernels and travel times the compute host read
data/manifest.yaml every source's URL, version and fetch date
```

## AI use

The code was written and run by Claude Code on Anthropic's Claude Opus 5 models under my direction, and the note's text was drafted by the same models from the logged output. No model chose a test, set a rule after seeing its data or produced a number other than by running these scripts. I checked every number against the output files and every reference against its source, and I am responsible for every claim.

## Data and licence

Dopplergrams are SDO/HMI 45 s data (`hmi.V_45s`), courtesy of NASA/SDO and the HMI science team, served by JSOC at Stanford; flare positions come from the Heliophysics Event Knowledge base (HEK), and the sunquake list from Sharykin and Kosovichev (2020). `data/manifest.yaml` lists each source. Code is MIT; the result files are CC BY 4.0.

## Reproduce

From this folder, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
uv run python -m sunquake_census.method.reproduce_2017_flare
uv run python -m sunquake_census.heldout.weak_flare_test score data/h1/weak_plan.yaml OUT_DIR
uv run python -m sunquake_census.figures
```

Each script's docstring gives its usage. A held-out window is two hours of full-disk Dopplergrams, so the window runs stream rows from JSOC on many cores (`heldout/run_on_host.sh`) and take hours; scoring and figures run on a laptop from their saved scores.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

| Output | Version | Public since | Link |
|---|---|---|---|
| Code release | 1.0.0 | 2026-12-09 | [10.5281/zenodo.25020454](https://doi.org/10.5281/zenodo.25020454) |

The latest code release is 1.0.0, [10.5281/zenodo.25020454](https://doi.org/10.5281/zenodo.25020454). A release is frozen and is what the paper and post cite; this folder carries later work on the same question, so a number here may differ from it until the next release.
<!-- /records -->

## Citation

Kádár, B. (2026). *Code, window lists and logs for: From-scratch sunquake detectors fail held-out tests* (1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25020454
