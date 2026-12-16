# lhc-open-data-new-physics

Searches found no machine-learning anomaly scan of displaced muon pairs in collision data, a final state where a long-lived particle could hide from searches that look only at pairs from the collision point. This folder runs one on CMS's public 2016 collision data: it reproduces a published anomaly search's rediscovery of the Upsilon meson blind, then slides the same method over twenty mass windows from 9 to 50.2 GeV, with same-sign pairs as the control and injected decays to set the reach.

## Method

The selection, the windows, the significance line and each control were frozen, dated, before the opposite-sign pairs they score were read; each script's docstring names its rule. The checks the cold reads asked for afterwards are kept apart in `referee_checks.py` and labelled post hoc in the note.

| Script | What it gives |
|---|---|
| `skims.fetch`, `skims.tight_pair_skim`, `skims.displaced_pair_skim` | The certified-luminosity and file lists, and the two muon-pair skims read over HTTPS from the 28 NanoAOD files |
| `search.toy_check` | The method on a toy spectrum before the freeze, with and without an injected signal |
| `search.cathode` | The blind reproduction: conditional flows on the sidebands, a classifier against the signal region, the Upsilon's significance |
| `search.displaced_scan` | The frozen scan over 20 windows: the same-sign control, an injected sample, then the opposite-sign target |
| `search.injection_reach` | The reach: the smallest injected resonance the scan still finds, per mass and displacement |
| `report.referee_checks` | Post hoc checks: cut flow and spectra, the uncut sideband fit, the pT–mass correlation, reinjections, decayed muons, the fit's pull spread |
| `report.figures` | The note's figures, from the logged results |
| `exploration/` | The access and yield checks that chose the first scan, run before any spectrum was read |

## Layout

```
src/muon_pair_anomaly/
  skims/        the CERN Open Data fetch and the two skims
  search/       the method, its toy check, the reproduction, the scan and the reach
  report/       the post hoc checks and the figures
  exploration/  access, timing and yield checks
data/manifest.yaml    every source's URL, sha256 and fetch date
docs/literature.yaml  the works relied on
```

## Changes since 1.0.0

One of the two triggers, `HLT_TrkMu15_DoubleTrkMu5NoFiltersNoVtx`, needs three muons, not two as the skim scripts' docstrings say, and it alone let in about half of the displaced pairs. The counts and the null stand, but the search reaches less far for signals with only two soft muons. The scans have not been rerun without that trigger. Version 2.0.0 adds the `trigger` checks behind this and `limit.cms_comparison`, which puts the limits 35 to 265 times weaker than CMS's own.

## AI use

Claude Code, Anthropic's coding agent, on its Claude Opus 5.5 model, wrote and ran the pipeline under my direction, drafted each frozen rule for my approval before it ran, and drafted the note. I checked every fact and number against the run logs and every citation against its source, and I am responsible for every claim.

## Data and licence

The data are CMS Open Data (CC0): the Run2016H DoubleMuon NanoAODv9 record (https://opendata.cern.ch/record/30555), with Run2016G held back, the 2016 certified-luminosity list and the luminosity per run (https://opendata.cern.ch/record/1059). Neither the experiment (CMS) nor CERN endorses this work. `data/manifest.yaml` lists each source. Code is MIT; the logs and the displaced-pair skim, in the Zenodo deposit, are CC BY 4.0.

## Reproduce

Put the [Zenodo deposit](https://doi.org/10.5281/zenodo.25104864)'s `data/deposit/skim_disp2_2016H/` folder into `dl/data/`, then, from this folder, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
uv run python -m muon_pair_anomaly.search.displaced_scan ss
uv run python -m muon_pair_anomaly.search.displaced_scan os
```

The deposit's `logs/` and `check-2026-11-30/` hold every run's output; put them into `out/` to redraw the figures with `uv run python -m muon_pair_anomaly.report.figures`. The reproduction reads the 1.3 GB tight-pair skim, which `skims.fetch` rebuilds from the 46 GB of NanoAOD by range reads. Each script's docstring gives its arguments.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

| Output | Version | Public since | Link |
|---|---|---|---|
| Code release | 1.0.0 | 2026-12-11 | [10.5281/zenodo.25104865](https://doi.org/10.5281/zenodo.25104865) |
| Code release | 2.0.0 | 2026-12-16 | [10.5281/zenodo.25263648](https://doi.org/10.5281/zenodo.25263648) |

The latest code release is 2.0.0, [10.5281/zenodo.25263648](https://doi.org/10.5281/zenodo.25263648). A release is frozen and is what the paper and post cite; this folder carries later work on the same question, so a number here may differ from it until the next release.
<!-- /records -->

## Citation

Kádár, B. (2026). *Code, rules and logs for: A machine-learning hunt for displaced muon-pair resonances in CMS open data* (2.0.0). Zenodo. https://doi.org/10.5281/zenodo.25263648
