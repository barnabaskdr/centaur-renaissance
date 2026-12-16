# hungary-fireballs-meteorite-falls

Bright fireballs over Hungary were reported in the local press long before any camera network watched the sky, but searches found no compilation of that record. This folder builds a catalogue of fireballs seen inside present-day Hungary from the 1870–1939 press in the Arcanum Digitheca and two scientific journals, checks it against the known meteorite falls, and tries to place the best-seen fireballs' end points from the directions in which witnesses saw them vanish.

## Method

Each decade's coding rule was written down, dated, in `docs/`, most of them before that decade's reports were read; each script's docstring names the rule it counts by. The end-point test is exploratory and unblind: its scorer was corrected after seeing data, and random bearings at the same stations show how often chance passes it. The checks a cold read asked for afterwards are kept apart in `cold_read_checks.py` and labelled post hoc in the paper.

| Script | What it gives |
|---|---|
| `decade_event_count.py`, `unplaced_events.py` | The distinct events in a decade's coded table, and the sightings the rule cannot place |
| `idojaras_fireball_pages.py` | The pages of the Meteorological Service's journal *Az Időjárás* that mention a fireball |
| `triangulate_paths.py` | Each best-seen event's overlap of vanishing sectors, track and path verdict, from the coded station bearings |
| `coder_agreement.py` | A seeded sample for blind human recoding, and the human–model agreement |
| `cold_read_checks.py` | Post hoc checks: the random-bearing null, the per-decade table and supplementary catalogue, bearing consistency, each path without its contested report |
| `figures.py` | The paper's end-point figure, from the logged results |

## Layout

```
src/press_fireballs/  the scripts above
docs/                 the dated coding rules per decade, the triangulation rule, the search queries and samples; docs/literature.yaml, the works relied on
data/manifest.yaml    every source's URL, sha256 and fetch date
```

## AI use

Claude Code, Anthropic's coding agent, on its Claude Opus 5 and 5.5 models, read the Arcanum pages in my browser session, coded each report under rules I fixed in writing, most before the reports were read, wrote and ran the scoring scripts under my direction and drafted the paper. I recoded a blind sample of its calls (the agreement is in the paper), checked every number and citation, and I am responsible for every claim.

## Data and licence

The newspapers were read in Arcanum Digitheca (https://adt.arcanum.com), a subscription collection, so no page text ships: the coded tables give each report's paper and date with a short English paraphrase. *Az Időjárás* is free from the Hungarian Meteorological Service (https://www.met.hu); the collections' falls are from Tokody and Dudichné Vendl (1951) in the Hungarian Academy's repository; places were geocoded with Nominatim on OpenStreetMap data, © OpenStreetMap contributors, ODbL; borders are Natural Earth's (public domain). `data/manifest.yaml` lists each source. Code is MIT; the coded tables and logs, in the Zenodo deposit, are CC BY 4.0.

## Reproduce

Put the coded tables from the Zenodo deposit's `data/` folder into `out/`, and Natural Earth's countries file from `data/manifest.yaml` into `dl/`, then, from this folder, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
uv run python -m press_fireballs.decade_event_count out/fireball_events_1910s.tsv
uv run python -m press_fireballs.triangulate_paths out
uv run python -m press_fireballs.cold_read_checks null
uv run python -m press_fireballs.figures
```

Each script's docstring gives its arguments.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

| Output | Version | Public since | Link |
|---|---|---|---|
| Code release | 1.0.0 | 2026-12-15 | [10.5281/zenodo.25244785](https://doi.org/10.5281/zenodo.25244785) |

The latest code release is 1.0.0, [10.5281/zenodo.25244785](https://doi.org/10.5281/zenodo.25244785). A release is frozen and is what the paper and post cite; this folder carries later work on the same question, so a number here may differ from it until the next release.
<!-- /records -->

## Citation

Kádár, B. (2026). *Coded tables, rules and code for: A press catalogue of fireballs over Hungary, 1870–1939* (1.0.0). Zenodo. DOI to follow.
