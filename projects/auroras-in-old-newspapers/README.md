# auroras-in-old-newspapers

Réthly and Berkes's catalogue of aurora observations in Hungary lists only fourteen entries for 1873-1918, a period with several of the largest geomagnetic storms on record. This folder holds the sightings, rules and code behind a search of the digitised Hungarian press (Arcanum Ujsagok) for the forty largest storms of those years by the aa* index. It tests how many aurora sites the press adds that the catalogue lacks, and whether any of them lies south of a storm's published European visibility edge.

## Method

The reading rules for the ten largest storms, for ranks 11-40 and for the visibility-edge test were each written and committed to version control before the reading they govern. The snippet stage of the search had no written rule, and the paper says so. The Silverman comparison, the Valach reading and the moonlight and homogenised-aa checks were made after the rules and are exploratory. Every count comes from `data/sightings.yaml`.

| Script | What it gives |
|---|---|
| `analysis.site_catalogue` | The site, storm and own-town counts from the sightings and the Réthly and Berkes places, and Fig. 1, the map of counted sites by storm |
| `analysis.moon_and_aa_at_sightings` | The moon's phase and altitude and the homogenised aa at each counted site and hour |
| `analysis.storm_rerank_aah` | The 278 aa* storms of 1873-1918 reranked by the homogenised aa, and which cross the cuts |
| `analysis.label_tally`, `analysis.press_against_aa` | Scoping tallies: hand labels per storm, and daily ANNO (Austrian newspaper) hit counts against daily aa |
| `search.*` | Scoping queries against the Arcanum and ANNO search pages, with their pacing |

## Layout

```
src/press_auroras/
  analysis/  counts, map, moonlight, aa reranking, scoping tallies
  search/    Arcanum and ANNO search and snippet fetches
data/
  sightings.yaml       every first-hand report read in full, with page and wording
  places.yaml          town centres used for the map and edge test
  rethly_sites.yaml    Réthly and Berkes's places for the same storms
  idojaras_sites.yaml  sites from the Időjárás reading
docs/
  fulltext_rule.md, fulltext_rule_11_40.md, boundary_rule.md, idojaras_rule.md  the reading rules
  docs/literature.yaml      the works relied on
```

## AI use

I did this work with Claude Code, Anthropic's coding agent, running Claude Opus 5, with Claude Opus 5.5 for the final texts. Through Claude in Chrome it ran the Arcanum queries in my logged-in browser session and opened each candidate article, classified the hits under the written rules, wrote the data rows and the scripts, and drafted the paper. A second session of the same agent reread every counted article; no person checked the rows against the articles, so each row gives its Arcanum volume and page and each counted row its Hungarian wording, for a subscriber to check. I am responsible for every claim.

## Data and licence

The sightings are read from the Hungarian press in Arcanum Ujsagok. Its page images are licensed to subscribers and are not included; only bibliographic rows, short wording and page references are shared. The aa* storm list is from NOAA's National Centers for Environmental Information, and the aa index is from EOST, with thanks to the contributing observatories, INTERMAGNET and ISGI. The homogenised aa is Lockwood et al. (2018). Town coordinates are read from Wikipedia, and the border shapes are from HistoGIS (Piechl and Marckhgott-Sanabria, CC BY 4.0; © OpenStreetMap contributors). Code is MIT; the data files and logs, in the Zenodo deposit, are CC BY 4.0.

## Reproduce

The map and counts need only the files here plus the HistoGIS border shapes from the Zenodo deposit, put in `dl/data/histogis/`. The two aa scripts also need the NOAA aa* storm list as `dl/data/deep/aastar.lst.v12` and the homogenised aa as `dl/data/deep/aah_3h.txt`. From this folder, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
uv run python -m press_auroras.analysis.site_catalogue
uv run python -m press_auroras.analysis.moon_and_aa_at_sightings
uv run python -m press_auroras.analysis.storm_rerank_aah
```

Rerunning the searches needs a subscription to Arcanum Ujsagok, whose terms allow manual access only; the `search` scripts are the scoping runs and their arguments are in each docstring.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

| Output | Version | Public since | Link |
|---|---|---|---|
| Code release | 1.0.0 | 2026-12-06 | [10.5281/zenodo.24732760](https://doi.org/10.5281/zenodo.24732760) |

The latest code release is 1.0.0, [10.5281/zenodo.24732760](https://doi.org/10.5281/zenodo.24732760). A release is frozen and is what the paper and post cite; this folder carries later work on the same question, so a number here may differ from it until the next release.
<!-- /records -->

## Citation

Kádár, B. (2026). *Hungarian press aurora sites missing from the national catalogue, 1873-1918* (1.0.0). Zenodo. <https://doi.org/10.5281/zenodo.24732760>
