# deep-ocean-warming-from-quake-sound

Repeating earthquakes off Nias, Sumatra, send sound through the Indian Ocean to the hydrophones at Diego Garcia, and a change in the sound's travel time between two such quakes measures a change in the water's mean temperature along the path. This folder rebuilds that seismic ocean thermometry on open waveforms and catalogues for 2015 to 2025, and tests whether it resolves a yearly cycle and a warming trend that agree with Argo floats along the same path.

## Method

Each test's rule was frozen, dated, before the run or the data it scores were read, as the dated freezes in the project record show, except where the paper says otherwise; each script's docstring names its rule. The source box, the checks a cold read asked for afterwards (`warming.referee_checks`) and the trend's variants are post hoc, and the paper labels them so.

| Script | What it gives |
|---|---|
| `pairs.catalogue_pair_cc` | Repeater candidates from the USGS catalogue on one path, with P-wave and T-wave correlation and delay |
| `warming.delay_series` | The frozen reproduction test: a trend and a yearly cycle fitted to the catalogue pairs' delays |
| `warming.template_matching` | Template matching over the wider Sumatra region, the pairs it finds, their T-wave delays and the fits, in named stages |
| `warming.argo_comparison` | Argo temperature along the path beside the seismic fit |
| `warming.referee_checks` | Post hoc checks: joint element fit, outliers, cycle skips, correlation lines, an intercept, the seismic-minus-Argo test and the cluster-robust cycle test |
| `pairs.named_pair_t_delays`, `pairs.pair_waveforms` | T-wave delays and waveform overlays for named pairs |
| `pairs.ascension_large_pairs`, `pairs.comcat_pairs`, `access.*` | The second-path survey: South Sandwich to Ascension and other open hydrophone paths |
| `figures` | The paper's two figures, from the logged results |

## Layout

```
src/hydrophone_warming/
  access/    open hydrophone availability and one T-wave check
  pairs/     catalogue pairs, their P and T correlations and delays
  warming/   template matching, the fits, Argo and the post hoc checks
data/manifest.yaml    every source's URL, sha256 and fetch date
docs/literature.yaml  the works relied on
```

## AI use

Claude Code, Anthropic's coding agent, on its Claude Opus 5.5 model, wrote the analysis code under my direction and helped draft the manuscript. I checked every number against the run logs, and I am responsible for every claim.

## Data and licence

Hydrophone waveforms of IM.H08S1 to S3 are from EarthScope (open IM data); Sumatran waveforms of the GE network are from GEOFON, which asks for its citation (https://geofon.gfz.de/citation/). Earthquake parameters are from the USGS ANSS Comprehensive Catalog (public domain). Temperatures are the Roemmich and Gilson 1-degree Argo grid, collected and made freely available by the International Argo Program and the national programmes that contribute to it, part of the Global Ocean Observing System. `data/manifest.yaml` lists each source; waveform windows were streamed and not kept, so a rerun refetches them. Code is MIT; the result files are CC BY 4.0.

## Reproduce

From this folder, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
uv run python -m hydrophone_warming.pairs.catalogue_pair_cc nias_h08 out/check NPAIRS tconf
uv run python -m hydrophone_warming.warming.delay_series out/check/nias_h08_pairs_tconf.csv
uv run python -m hydrophone_warming.warming.template_matching catalogue
uv run python -m hydrophone_warming.warming.template_matching fit_nias
uv run python -m hydrophone_warming.warming.argo_comparison
uv run python -m hydrophone_warming.warming.referee_checks pairs
uv run python -m hydrophone_warming.figures
```

A fresh run fetches waveforms from EarthScope and GEOFON through ObsPy, the catalogue from USGS and the Argo grid from the Scripps site, so it needs network access and no keys. `template_matching` runs in the stages named in its docstring (`catalogue`, `templates`, `scan STATION YEAR`, `merge`, `pairs`, `tfetch`, `tcc`, `fit`, `fit_nias`, `robust`), in that order, and writes to `out/tm/`.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

| Output | Version | Public since | Link |
|---|---|---|---|
| Code release | 1.0.0 | 2026-12-06 | [10.5281/zenodo.24881139](https://doi.org/10.5281/zenodo.24881139) |

The latest code release is 1.0.0, [10.5281/zenodo.24881139](https://doi.org/10.5281/zenodo.24881139). A release is frozen and is what the paper and post cite; this folder carries later work on the same question, so a number here may differ from it until the next release.
<!-- /records -->

## Citation

Kádár, B. (2026). *Code, rules and logs for: Measuring Indian Ocean temperature with earthquake sound* (1.0.0). Zenodo. https://doi.org/10.5281/zenodo.24881139
