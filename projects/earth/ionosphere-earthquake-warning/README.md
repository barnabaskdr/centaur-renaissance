# ionosphere-earthquake-warning

Several recent studies report that the ionosphere's total electron content (TEC) shows anomalies days before a large earthquake, flagged by threshold rules, but none says how often the same rule fires at random times. This folder reruns the stated rules of six such studies, unchanged, on CODE global ionosphere maps over every M7+ earthquake from 1998 to 2022, and compares how often each fires before an earthquake with how often it fires in random windows at the same places. It also tests the Noto 2024 and Kahramanmaraş 2023 station rules at open GNSS stations.

## Method

The rule code was frozen by sha256 and the primary rule and its decision bar registered on 2 November 2026, before any held-out map was downloaded; each later test was frozen the same way before its first score, and each script's docstring names its rule. The checks a cold read asked for afterwards are kept apart in `referee.py` and are post hoc, as is the latitude check.

| Script | What it gives |
|---|---|
| `sources.fetch_heldout_inputs`, `sources.stack_gim_maps` | The 1998-2022 CODE maps, Kp and the M7+ list, and the maps stacked into one array |
| `heldout.published_rules`, `heldout.heldout_run` | The frozen audit of rules R1-R5 and S2-S5, run by stratum with the registered decision rule |
| `heldout.uqrg_replication` | The same test on a second map product, UPC's UQRG maps |
| `heldout.local_condition`, `heldout.magnitude_depth_split`, `heldout.dst_ae_filters` | The local-anomaly rule, the magnitude and depth splits (exploratory), and the papers' Dst and AE quiet-day filters |
| `heldout.detection_bound` | The upper bound on the excess and the size of a forward test |
| `claims.hualien_rule`, `claims.mexico_rule`, `claims.dtsf_agreement_rule`, `claims.dtsf_frequency_step` | Rules from three later studies over the held-out quakes, against seeded random windows |
| `claims.adaboost_placebo` | A placebo-label test of a published classifier |
| `station.station_tec`, `station.noto_station_rule`, `station.drot_rule`, `station.multi_station_rules` | Station TEC from GNSS data, and the Noto and DROT rules at several stations |
| `station.spatial_test` | Whether Noto's depletion sits nearer the epicentre than at random |
| `heldout.referee`, `station.latitude_check` | Post hoc checks: matched controls, isolated and shallow events, and station latitude |
| `figures` | The paper's three figures, from the logged results |

## Layout

```
src/quake_precursors/
  sources/   fetchers for the maps, GNSS data and indices, and the map stacker
  heldout/   the frozen audit, its strata, filters, bounds and post hoc checks
  claims/    the later published rules and the classifier placebo
  station/   station TEC and the station rules
  figures.py the paper's figures
frozen/               the three registered scripts, byte for byte
data/manifest.yaml    every source's URL, sha256 and fetch date
docs/literature.yaml  the works relied on
```

## AI use

Claude Code, Anthropic's coding agent, on its Claude Opus 5 and 5.5 models, wrote and ran the data pipeline and every test, drafted each preregistration and decision rule for my approval before the data were scored, and drafted the paper. I checked every number against the run logs, every citation against its source and each interpretation, and I am responsible for every claim.

## Data and licence

Ionosphere maps are CODE's (AIUB) from ESA's GNSS Science Support Centre and AIUB, and UQRG maps from UPC-IonSAT; GNSS observations are IGS station data from BKG. Earthquakes are from the USGS ComCat; Kp, F10.7 and Hp30 from GFZ Potsdam; Dst from the WDC for Geomagnetism, Kyoto (provisional); OMNI from NASA GSFC/SPDF; outgoing longwave radiation from NOAA PSL; surface latent heat flux from ERA5 (contains modified Copernicus Climate Change Service information 2026; neither the European Commission nor ECMWF is responsible for any use made of it). `data/manifest.yaml` lists each source with its URL, checksum and fetch date. Code is MIT; the result files, in the Zenodo deposit, are CC BY 4.0.

## Reproduce

From this folder, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
uv run python -m quake_precursors.sources.fetch_heldout_inputs
uv run python -m quake_precursors.heldout.heldout_run stage
uv run python -m quake_precursors.heldout.heldout_run stack
uv run python -m quake_precursors.heldout.heldout_run score
uv run python -m quake_precursors.figures
```

The fetch needs no key for the maps, Kp or the earthquake list, and the ERA5 step in `claims.dtsf_agreement_rule` needs a Copernicus CDS token. `heldout_run` runs the three frozen scripts in `frozen/` unchanged, after checking them against their registered sha256 hashes; each script's docstring gives its arguments.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

| Output | Version | Public since | Link |
|---|---|---|---|
| Code release | 1.0.0 | 2026-12-06 | [10.5281/zenodo.24881157](https://doi.org/10.5281/zenodo.24881157) |

The latest code release is 1.0.0, [10.5281/zenodo.24881157](https://doi.org/10.5281/zenodo.24881157). A release is frozen and is what the paper and post cite; this folder carries later work on the same question, so a number here may differ from it until the next release.
<!-- /records -->

## Citation

Kádár, B. (2026). *Code, rules and logs for: Ionospheric earthquake-warning rules fire as often at random times* (1.0.0). Zenodo. https://doi.org/10.5281/zenodo.24881157
