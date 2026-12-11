# cholera-1873-spread-hungary

Cholera killed about 190,000 people in the Kingdom of Hungary in 1872–73, but its arrival has been dated only by county and month. This folder dates the first case in each of 99 settlements, from newspapers and the ministry's printed town table, places them on the 1872 railway network and the Danube and Tisza, and tests how onset day varies with distance, rail and river access and town size.

## Method

The onset, covariate, county and village rules were each dated before their tests ran; they are in `docs/`. The reference point at Munkács was chosen after the dates were seen, and the covariate rule was written after the first correlation from it, so the town gradient is exploratory. The county-seat and village tests are its out-of-sample checks, and both failed on their frozen terms. The referee refit is a set of robustness checks on data already read.

| Script | What it gives |
|---|---|
| `diffusion.fetch_network` | The dated railway ways from OpenHistoricalMap and the Danube and Tisza from OpenStreetMap |
| `diffusion.fetch_basemap` | The map ground from Natural Earth: land borders, rivers, lakes and shaded relief |
| `diffusion.geocode_onsets` | Coordinates for each dated settlement from Wikidata, with hand resolutions in `data/places_hand.yaml` |
| `diffusion.merge_gazette` | The ministry's town table merged into the press onsets |
| `diffusion.build_diffusion` | Each town's distance by straight line, rail and river, and the rank tests |
| `diffusion.fit_covariates` | Onset day on distance with rail, river and town size beside it |
| `diffusion.county_gazette` | The out-of-sample test on the county onsets |
| `diffusion.referee_refit`, `diffusion.rail_check` | The origin scan, phase split, clustered errors and the check of the rail layer against Strach (1898) |
| `registers.*` | Parish-register onsets: the Transylvanian population database's deaths and the Szabolcs village test |
| `paper_figure` | The note's two figures |

## Layout

```
src/cholera_diffusion/diffusion/   the town series and its tests
src/cholera_diffusion/registers/   the parish-register checks
data/                              the gazette tables, hand place resolutions, rail openings and Szabolcs registers
data/manifest.yaml                 each fetched source's URL, fetch date and sha256
docs/                              the frozen rules, the note and its figures
docs/literature.yaml               the works relied on
```

## AI use

Claude Code, Anthropic's coding agent, on its Claude Opus 5 models, wrote the analysis code and drafted the note under my direction. I fixed every rule, checked every fact and number against the logs and sources, and I am responsible for every claim.

## Data and licence

Railways are from OpenHistoricalMap (CC0), the maps' borders, rivers and relief from Natural Earth (public domain), rivers from OpenStreetMap (ODbL, © OpenStreetMap contributors) and place coordinates from Wikidata (CC0). Newspapers were read in Arcanum's digitised press collection, licensed to subscribers, so no page images are included, only dates and sources. The register deaths are from the Historical Population Database of Transylvania's public pages. Code is MIT; the onset dates, rules and logs in the Zenodo deposit are CC BY 4.0.

## Reproduce

From this folder, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
uv run python -m cholera_diffusion.diffusion.fetch_network
uv run python -m cholera_diffusion.diffusion.build_diffusion
uv run python -m cholera_diffusion.diffusion.fit_covariates .
uv run python -m cholera_diffusion.diffusion.fetch_basemap
uv run python -m cholera_diffusion.paper_figure
```

Each script's docstring gives its arguments. The onset table and the logs behind every number in the note are in the [Zenodo deposit](https://doi.org/10.5281/zenodo.25105071).

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

| Output | Version | Public since | Link |
|---|---|---|---|
| Code release | 1.0.0 | 2026-12-11 | [10.5281/zenodo.25105071](https://doi.org/10.5281/zenodo.25105071) |

The latest code release is 1.0.0, [10.5281/zenodo.25105071](https://doi.org/10.5281/zenodo.25105071). A release is frozen and is what the paper and post cite; this folder carries later work on the same question, so a number here may differ from it until the next release.
<!-- /records -->

## Citation

Kádár, B. (2026). *Code, rules and data for: How cholera reached Hungary's towns in 1872–73* (1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25105071
