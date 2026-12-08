# baby-sex-coin-flip

Whether a child's sex depends on its siblings' is a nineteenth-century question. This folder measures, in nine US full-count censuses from 1850 to 1940, how far a child's sex tracks its older siblings', and asks whether any clustering is a family effect or comes from how the censuses were recorded and processed.

## Method

The slope of each later child's sex on its older siblings' boy share is zero under independent sex, whatever stopping rule parents follow. The rules were fixed, dated, in stages before the runs they govern, except that the age cap of 12 was chosen after seeing the 1880 result at 17, as the paper says; each script's docstring names its rule. The checks a cold read asked for afterwards, in `district_cluster_checks.py` and `transcriber_heterogeneity.py`, are post hoc.

| Script | What it gives |
|---|---|
| `ipums_extract.py` | Submits, polls and fetches an IPUMS USA full-count extract through its API |
| `sibship_clustering.py` | Each mother's children, the overdispersion and the next-child slope, with a within-district shuffle as the null |
| `listing_order.py` | Whether a child's sex follows the sibling listed above it or the one born before it |
| `district_cluster_checks.py` | Post hoc: district-cluster bootstrap of the slope, the neighbour placebo, and mothers with no dead children |
| `transcriber_heterogeneity.py` | Post hoc: Cochran's Q and a regression of the slope on transcriber and census year |
| `report/figures.py` | The paper's figure, from the result files |

## Layout

```
src/sibling_sex/      the extract, clustering, listing-order and check scripts; report/ the figures
data/manifest.yaml    every extract's source, date, size and sha256
docs/literature.yaml  the works relied on
```

## AI use

Claude Code, Anthropic's coding agent, on its Claude Opus 5.5 model, wrote and ran the analysis code and drafted the paper. I designed the questions and made every decision recorded here. I checked every number against the output files and every reference against its source, and I am responsible for every claim.

## Data and licence

The person records are from IPUMS USA full-count censuses (1850 to 1940), built with the Church of Jesus Christ of Latter-day Saints for 1850 and 1880 and with Ancestry.com for the rest. The source data were provided by the United States Census Bureau. IPUMS's terms forbid redistributing the records, so none are here; they are extracted under an IPUMS account, and `data/manifest.yaml` lists each extract with its sha256. Code is MIT; the aggregate result tables, in the Zenodo deposit, are CC BY 4.0.

## Reproduce

Register with [IPUMS USA](https://usa.ipums.org) and set `IPUMS_API_KEY`, then, from this folder, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
uv run python -m sibling_sex.ipums_extract submit us1880e ENUMDIST
uv run python -m sibling_sex.ipums_extract fetch 3
uv run python -m sibling_sex.sibship_clustering dl/usa_00003.csv.gz 12 shuffle
uv run python -m sibling_sex.district_cluster_checks dl/usa_00003.csv.gz 12
uv run python -m sibling_sex.transcriber_heterogeneity
uv run python -m sibling_sex.report.figures
```

A fresh fetch needs the IPUMS key and a wait for each extract; the file number in `dl/` is the extract number IPUMS assigns, and the manifest names the sample behind each. Each script's docstring gives its arguments, and the scripts write aggregates to `out/`.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

| Output | Version | Public since | Link |
|---|---|---|---|
| Code release | 1.0.0 | 2026-12-06 | [10.5281/zenodo.24881133](https://doi.org/10.5281/zenodo.24881133) |

The latest code release is 1.0.0, [10.5281/zenodo.24881133](https://doi.org/10.5281/zenodo.24881133). A release is frozen and is what the paper and post cite; this folder carries later work on the same question, so a number here may differ from it until the next release.
<!-- /records -->

## Citation

Kádár, B. (2026). *Code, rules and logs for: Do boys and girls run in families? Nine US censuses* (1.0.0). Zenodo. https://doi.org/10.5281/zenodo.24881133
