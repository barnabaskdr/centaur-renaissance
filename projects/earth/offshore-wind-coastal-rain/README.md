# offshore-wind-coastal-rain

Model studies predict that large offshore wind farms change rain downwind and on nearby coasts. This folder tests that prediction against observed rain: frozen event studies compare rain downwind and upwind of a farm, or on onshore and offshore flow days, before and after each opening, and rank the change against placebo footprints at farm-free places or placebo opening years.

## Method

Each test's rule was frozen, dated, before it ran; each script's docstring names its rule. Post hoc checks are kept apart in `referee_checks.py` and are labelled exploratory in the note.

| Script | What it gives |
|---|---|
| `fetch.py` | Rebuilds `dl/` from the sources `data/manifest.yaml` names, through the fetchers below |
| `radolan_rain.py`, `euradclim_rain.py`, `dutch_coast_test.py stream`, `imerg_event_study.py fetch`, `reanalysis_wind.py` | Cropped DWD RADOLAN, EURADCLIM 2.0, KNMI radar, GPM IMERG Final V07 and ERA5 850 hPa wind |
| `coastal_rain_ratio.py`, `geostrophic_rain_ratio.py` | The reproduce check of the wind-sector method on Scottish coastal rain |
| `farm_event_study.py`, `farm_free_control.py` | The coastal E-OBS gauge test and its post hoc farm-free-coast control |
| `radar_event_study.py`, `sea_event_study.py`, `dutch_coast_test.py run`, `imerg_event_study.py run` | The RADOLAN, EURADCLIM, KNMI coast and IMERG event studies |
| `referee_checks.py` | Post hoc checks: design power, coast-matched placebos, station winds, nearby openings and ERA5 reruns |
| `figures.py` | The figures, from the result files in `out/` |

## Layout

```
src/offshore_wind_rain/
  sources/      fetchers for the radar, satellite, gauge and reanalysis inputs
  calibration/  the reproduce check of the wind-sector method on Scottish coastal rain
  tests/        the frozen event studies, the farm-free control and the post hoc checks
  figures.py    the figures, from the result files
data/           every source's URL, version and checksum (`data/manifest.yaml`)
docs/           cited works
```

## AI use

The code was written and run by Claude Code on Anthropic's Claude Opus 5 models under my direction, and the Substack post's text was drafted by the same models from the result files. No model chose a test, set a rule after seeing its data or produced a number other than by running these scripts. I checked every number against the output files and every reference against its source, and I am responsible for every claim.

## Data and licence

Farm footprints and dates come from EMODnet Human Activities; rain from E-OBS (ECA&D, the EU-FP6 project UERRA and the Copernicus Climate Change Service), DWD RADOLAN, KNMI radar and station data, EURADCLIM 2.0 and NASA GES DISC (GPM IMERG Final V07); wind from ERA5 (Copernicus Climate Change Service). `data/manifest.yaml` lists each source with its version and checksum. Code is MIT; the result files are CC BY 4.0.

## Reproduce

From this folder, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
uv run python -m offshore_wind_rain.sources.fetch
uv run python -m offshore_wind_rain.tests.imerg_event_study run
uv run python -m offshore_wind_rain.figures
```

The fetch needs a KNMI Data Platform key (`KNMI_KEY`), a NASA Earthdata token (`EARTHDATA_BEARER_TOKEN`) and a Copernicus CDS token; each script's docstring gives its usage. EMODnet and the KNMI station files are live services, so a fresh fetch can differ from the logged one.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

| Output | Version | Public since | Link |
|---|---|---|---|
| Code release | 1.0.0 | 2026-12-07 | [10.5281/zenodo.24916653](https://doi.org/10.5281/zenodo.24916653) |

The latest code release is 1.0.0, [10.5281/zenodo.24916653](https://doi.org/10.5281/zenodo.24916653). A release is frozen and is what the paper and post cite; this folder carries later work on the same question, so a number here may differ from it until the next release.
<!-- /records -->

## Citation

Kádár, B. (2026). *Code, rules and logs for: No sea rain change detected beside eight offshore wind farms* (1.0.0). Zenodo. https://doi.org/10.5281/zenodo.24916653
