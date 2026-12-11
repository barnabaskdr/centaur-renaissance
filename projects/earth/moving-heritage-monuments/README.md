# moving-heritage-monuments

Europe's Ground Motion Service (EGMS) maps how fast the ground rises or sinks, cell by 100 m cell, from Sentinel-1 radar. This folder ranks three national heritage lists (Hungary's protected monuments, the Dutch rijksmonumenten and England's listed buildings) by how fast each building's cell sinks against the ground 1–3 km around it, flags the few that sink well beyond chance, and vets each flag on its time series.

## Method

Each ranking's ring, background and flag line were frozen, dated, before the data it scores were read; each script's docstring names its rule. The checks cold reads asked for afterwards are kept apart in `referee_checks.py` and labelled post hoc in the note.

| Script | What it gives |
|---|---|
| `hungary_cells` | Hungary's monuments joined to the Ortho cells, and the kill criterion |
| `hungary_relative_ranking`, `netherlands_relative_ranking`, `england_relative_ranking` | The frozen ranking: each building's relative velocity, the random-cell background and the flags |
| `england_register_fetch`, `osm_building_centroids` | England's listed-building points, and OSM building centroids for the matched comparison |
| `flagged_names`, `flag_vetting` | Each flag's name, and its verdict on its displacement series |
| `coal_area_test` | The frozen test of England's flags against the Coal Authority's mining reporting area |
| `referee_checks` | Post hoc checks: density-matched unlisted buildings, injected sinking cells, Groningen's gas-field bowl, Ellerby's series |
| `europe/` | The same ranking, unchanged, over 44 more countries' Wikidata heritage items (an untested screen, not in the note's tables) |
| `figures` | The note's figure, from the logged results |

## Layout

```
src/heritage_subsidence/
  europe/   tile listing, fetch, ranking and vetting for the Wikidata screen
data/manifest.yaml    every source's URL, sha256 and fetch date
docs/literature.yaml  the works relied on
```

## AI use

Claude Code, Anthropic's coding agent, on its Claude Opus 5 and 5.5 models, wrote and ran the analysis code and every test, drafted each test's decision rule for my approval before it ran, and drafted the note. I checked every number against the output files and every reference against its source, and I am responsible for every claim.

## Data and licence

Ground motion is the EGMS Ortho product, 2020–2025, from the Copernicus Land Monitoring Service (https://egms.land.copernicus.eu/); its tiles are not redistributed here and need a free EGMS login. Hungary's monument points are from Műemlékem.hu (https://muemlekem.hu/), used with its permission; the Dutch register is RCE's via PDOK (CC BY 4.0); England's is Historic England's National Heritage List (Open Government Licence); building centroids are © OpenStreetMap contributors (ODbL); country outlines are Natural Earth (public domain). `data/manifest.yaml` lists each source, and the deposit's `data/searches.yaml` the literature searches behind the note's "no national ranking" claim. Code is MIT; the rankings, flag lists and logs in the Zenodo deposit are CC BY 4.0, crediting the sources above.

## Reproduce

Put the Zenodo deposit's `data/` files into `out/`, then, from this folder, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
uv run python -m heritage_subsidence.figures
```

Rerunning a ranking needs the EGMS Ortho vertical tiles its docstring names, downloaded with an EGMS login into `dl/`. Each script's docstring gives its arguments.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

| Output | Version | Public since | Link |
|---|---|---|---|
| Code release | 1.0.0 | 2026-12-07 | [10.5281/zenodo.24948768](https://doi.org/10.5281/zenodo.24948768) |

The latest code release is 1.0.0, [10.5281/zenodo.24948768](https://doi.org/10.5281/zenodo.24948768). A release is frozen and is what the paper and post cite; this folder carries later work on the same question, so a number here may differ from it until the next release.
<!-- /records -->

## Citation

Kádár, B. (2026). *Code, rules and flag lists for: Ranking Europe's heritage sites by local sinking in open radar data* (1.0.0). Zenodo. https://doi.org/10.5281/zenodo.24948768
