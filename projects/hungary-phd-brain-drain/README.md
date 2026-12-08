# hungary-phd-brain-drain

Surveys count Hungarian researchers abroad, but not what share of Hungary's doctoral graduates work abroad. This folder estimates that share from public ORCID records that list a Hungarian doctorate earned in 2000-2024 and an employer, reweights it to Eurostat's national graduate counts, and tests how far the answer depends on who keeps an ORCID record and on how "abroad" is defined.

## Method

The doctorate rule, the latest-employer rule, the training-origin split with its reweighting and the recent-employment and field cuts were each committed, dated, before the step that uses them was run, and each was run once; each script's docstring names its rule. The checks that cold reads asked for afterwards are kept apart in `referee_checks` and labelled post hoc in the paper.

| Script | What it gives |
|---|---|
| `orcid_harvest` | The Hungarian education organisations' ids, then each matching ORCID record's education and employment entries, resumably |
| `share_abroad` | The raw share of doctorates whose latest employer is abroad, by five-year degree band, with Wilson intervals, and the Eurostat national counts |
| `training_split` | The share split by pre-doctoral training (Hungary, abroad, unlisted) and reweighted to the national counts, the headline estimate |
| `recent_and_field_cuts` | The Hungarian-trained share on recent employment records only, and by doctoral field |
| `referee_checks` | Post hoc checks: stricter definitions of abroad, how a record was reachable, field mix, record update date, records naming a university only in text, a seeded audit sample |
| `figures` | The paper's figure, from the logged results |

## Layout

```
src/doctorates_abroad/   the harvest, the frozen-rule scripts, the post hoc checks and the figures
data/manifest.yaml       every source's URL, licence and, for the harvested files, sha256 and fetch date
docs/literature.yaml     the works relied on
```

## AI use

I did this work with Claude Code, Anthropic's coding agent, running its Claude Opus 5.5 model. It harvested the records through the public API, wrote the coding rules and scripts under my direction, ran each step and drafted the paper. I checked every number and citation against the logged outputs. I am responsible for every claim.

## Data and licence

ORCID's public data (https://pub.orcid.org/v3.0/) and the Research Organization Registry (https://ror.org) are CC0 1.0. National doctoral graduate counts are Eurostat's `educ_grad5`, `educ_uoe_grad01` and `educ_uoe_grad02` (reuse policy, CC BY 4.0; source: Eurostat), with the yearly totals copied into `share_abroad`. The harvested records are not republished, because they carry ORCID iDs; `data/manifest.yaml` lists their sha256 sums. Code is MIT; the aggregate tables and logs, in the Zenodo deposit, are CC BY 4.0.

## Reproduce

With [uv](https://docs.astral.sh/uv/), from this folder:

```sh
uv sync --frozen
uv run python -m doctorates_abroad.orcid_harvest ids
uv run python -m doctorates_abroad.orcid_harvest fetch
uv run python -m doctorates_abroad.share_abroad
uv run python -m doctorates_abroad.training_split
uv run python -m doctorates_abroad.recent_and_field_cuts
uv run python -m doctorates_abroad.referee_checks concurrent
uv run python -m doctorates_abroad.figures
```

A fresh run needs no key, only the anonymous ORCID API, which caps reads per IP at 25,000 a day, so the fetch resumes across days and returns the records as they stand then, not as they stood in November 2026. The scripts read and write `out/`; `figures` reads the logs of `training_split` and the other checks (`out/split.log`, `out/referee_*.log`), which you capture with `tee`. `referee_checks` also takes `frame`, `prior`, `field`, `fresh`, `missed` and `audit`.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

| Output | Version | Public since | Link |
|---|---|---|---|
| Code release | 1.0.0 | 2026-12-06 | [10.5281/zenodo.24881153](https://doi.org/10.5281/zenodo.24881153) |

The latest code release is 1.0.0, [10.5281/zenodo.24881153](https://doi.org/10.5281/zenodo.24881153). A release is frozen and is what the paper and post cite; this folder carries later work on the same question, so a number here may differ from it until the next release.
<!-- /records -->

## Citation

Kádár, B. (2026). *Code, rules and logs for: How many Hungarian PhDs work abroad?* (1.0.0). Zenodo. https://doi.org/10.5281/zenodo.24881153
