# dualist-hungary-electoral-violence

Hungarian elections before 1914 were notorious for bribery, troops at the polls and bloodshed, but I found no district-level count of where it was reported. This folder codes the county press's reports on how the polls went in 153 districts at the 1896 and 1905 general elections, and tests whether incidents track contested government seats, a district's non-Magyar share, close races and town seats.

## Method

The coding rules and each test's comparison and threshold were frozen, dated, before the rows they score were read; each script's docstring names its rule. The checks a cold read asked for afterwards are kept apart in `post_hoc_checks.py` and `contemporary_lists_crosswalk.py` and labelled post hoc in the note.

| Script | What it gives |
|---|---|
| `contested_seats_test.py` | The first frozen test: incidents against contested government seats, 1896 and 1905; `R11` runs the blind replication's rows alone |
| `nationality_margin_test.py` | The frozen tests on a district's non-Magyar share and on close races |
| `town_seats_test.py` | The frozen tests on town seats and on close margins over the widened vote-count set |
| `post_hoc_checks.py` | Post hoc checks: county-stratified permutations, clustered and Newcombe intervals, election-stratified gaps, contest recodings |
| `contemporary_lists_crosswalk.py` | Post hoc: the coded districts against the two contemporary 1896 lists of abuse and bloodshed |
| `house_archontology.py`, `house_record_pages.py`, `petition_pages.py` | The seat, member and party rows from the archontology, and the House-record pages read for election petitions |
| `figures.py` | The note's figures, from the tests' logs |

## Layout

```
src/ballot_violence/
  analysis/  the frozen tests and the post hoc checks
  sources/   the archontology parser, the House-record pages and the contemporary lists
  figures.py the note's figures
docs/        the county and coverage coding rules and the blind 1905 reading rule; docs/literature.yaml, the works relied on
data/manifest.yaml  every source's URL, version, sha256 and fetch date
```

## AI use

Claude Code, Anthropic's coding agent, on its Claude Opus 5 and 5.5 models, read the digitised newspaper pages in my browser session, coded each row under rules frozen before the rows they governed were read, wrote and ran the code under my direction and drafted the note. I checked every number and citation against the logs and sources, and I am responsible for every claim. The codes are a single coder's: no second coder, human or model, has checked a sample against the pages, so every share is provisional.

## Data and licence

The newspapers were read in Arcanum Digitheca (https://adt.arcanum.com), a subscription collection, so no page text ships: the coded tables give each item's paper, issue and page with a paraphrase. The House's members and parties come from Ballabás, Pap and Pál's archontology (https://real.mtak.hu/188771/), mother tongue from the 1910 census (public domain), and the 1896–1901 House record from the Bavarian State Library's digitised copy. `data/manifest.yaml` lists each source. Code is MIT; the coded tables and logs, in the Zenodo deposit, are CC BY 4.0.

## Reproduce

Put the coded tables from the Zenodo deposit's `data/` folder into `out/`, then, from this folder, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
uv run python -m ballot_violence.analysis.contested_seats_test
uv run python -m ballot_violence.analysis.nationality_margin_test
uv run python -m ballot_violence.analysis.town_seats_test
uv run python -m ballot_violence.analysis.post_hoc_checks
```

Each script's docstring gives its arguments.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

| Output | Version | Public since | Link |
|---|---|---|---|
| Code release | 1.0.0 | 2026-12-09 | [10.5281/zenodo.25020417](https://doi.org/10.5281/zenodo.25020417) |

The latest code release is 1.0.0, [10.5281/zenodo.25020417](https://doi.org/10.5281/zenodo.25020417). A release is frozen and is what the paper and post cite; this folder carries later work on the same question, so a number here may differ from it until the next release.
<!-- /records -->

## Citation

Kádár, B. (2026). *Coded tables, frozen rules and code for: Counting electoral violence in Hungary's press, 1896 and 1905* (1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25020417
