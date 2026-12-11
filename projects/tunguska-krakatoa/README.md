# tunguska-krakatoa

After Krakatoa erupted in 1883, red twilight glows spread across the world, but the Royal Society's 1888 report gives the Kingdom of Hungary almost nothing. This folder holds the dated sightings read from the Hungarian and German-language press of the Kingdom, 1883-84, the rules used to read them, and the scripts that count them. It tests how many placed nights and places the press gives, against a line set in advance for November and December 1883.

## Method

The 1883 reading and counting rules were frozen on 13 November 2026, before the first article was counted, and the later windows' rules before their reads; the search window and first queries were chosen after a snippet-level read and committed with the first four rows read in full. Calls made while reading, and four reports set apart at revision after the counts were known, are marked `alt` in the data and counted both ways. Each rule is in `docs/`.

| Script | What it gives |
|---|---|
| `night_counts` | Every count in the note, derived from `data/sightings.yaml`: placed nights, place-night pairs and places for 1883-84, each with and without each `alt` row, and the 1908 sites |
| `figures` | Fig. 1: each counted place-night as a mark, dawn glows hollow, places by first night |
| `fetch` | The Academy's public-domain journal volumes listed in `data/manifest.yaml`, checked against their sha256 and turned to text |
| `anno_hit_search` | Full-text hit lists, issue snippets and page crops from the Austrian National Library's ANNO |

## Layout

```
src/krakatoa_glows/
  night_counts.py, figures.py     the counts and Fig. 1
  fetch.py, anno_hit_search.py    the journal volumes and the ANNO search
data/sightings.yaml               one row per observation
data/cloud_budapest_1883.yaml     the Budapest 07:00 cloud reports
data/manifest.yaml                each fetched volume's URL, sha256 and fetch date
docs/                             the frozen reading rules, one file per source group
docs/literature.yaml              the works relied on
```

## AI use

I did this work with Claude Code, Anthropic's coding agent, running Claude Opus 5, with Claude Opus 5.5 for the final drafts of the texts. It ran the searches, read the hits, wrote each data row from the text in front of it, wrote the counting script and drafted the note, and suggested readings that I checked against the sources before keeping them. The script derives every number from the rows, and the calls made after reading are marked in the data. I read every place, night, paper and page in the original and verified every row and number. I am responsible for every claim.

## Data and licence

Observations are read from Arcanum Ujsagok and ANNO (Austrian National Library), and from the Academy's REAL-J copies of Természettudományi Közlöny for 1883, 1884 and 1908, public domain by age. Arcanum is licensed to subscribers, so no page images are included, only bibliographic rows and quoted sentences. The Budapest cloud reports are transcribed from the Pester Lloyd. Code is MIT; the data, rules and logs, in the Zenodo deposit, are CC BY 4.0.

## Reproduce

From this folder, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
uv run python -m krakatoa_glows.night_counts data/sightings.yaml
uv run python -m krakatoa_glows.figures data/sightings.yaml
uv run python -m krakatoa_glows.fetch
```

The counts and Fig. 1 need only the shipped data files. `fetch` downloads the three journal volumes (about 360 MB, with `curl` and `pdftotext` installed); the Arcanum pages need a subscription and the ANNO search runs from `anno_hit_search`, whose docstring gives its arguments. The Zenodo deposit adds the search log, `searches.yaml`.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

| Output | Version | Public since | Link |
|---|---|---|---|
| Code release | 1.0.0 | 2026-12-09 | [10.5281/zenodo.24279398](https://doi.org/10.5281/zenodo.24279398) |

The latest code release is 1.0.0, [10.5281/zenodo.24279398](https://doi.org/10.5281/zenodo.24279398). A release is frozen and is what the paper and post cite; this folder carries later work on the same question, so a number here may differ from it until the next release.
<!-- /records -->

## Citation

Kádár, B. (2026). *Hungarian press observations of the Krakatoa afterglows, 1883-1884* (1.0.0). Zenodo. <https://doi.org/10.5281/zenodo.24279398>
