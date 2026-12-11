# ancient-star-catalogues-vs-gaia

θ Eridani is first magnitude in Ptolemy's Almagest and third in Hipparcos. This folder tests whether any bright star was seen brighter in the old naked-eye catalogues than its modern magnitude and colour predict, by fitting eight catalogues from Ptolemy's to Gould's of 1879 on Hipparcos, reading a ninth, and vetting the stars that stand out. It also measures how large a fade each catalogue could have detected.

## Method

Each search's ranking rule, threshold and shuffle count were fixed, dated, before its residuals were computed, except where the paper says otherwise: Ptolemy's first run began before its freeze was recorded, and the ordinal model, airmass term, bootstraps, injections and al-Sufi fit came afterwards. Each script's docstring names its rule. The checks a cold read asked for are kept apart in `referee_checks` and labelled post hoc.

| Script | What it gives |
|---|---|
| `ranking.catalogue_outliers` | Each catalogue's magnitude fitted on Hipparcos V and B−V, and the stars it made brightest by residual |
| `ranking.outlier_vetting`, `ranking.amended_vetting` | Ptolemy's top outliers against Hipparcos variability, duplicity, identification quality and altitude; the amended rule keeps doubles |
| `ranking.four_group_repeats`, `ranking.pooled_repeats`, `ranking.tycho_chance_shuffle` | Stars flagged in two or more catalogue groups, against 10,000 shuffles |
| `ranking.epoch_slopes`, `report.star_profiles` | Residual against catalogue epoch for the candidates; each named star's residuals by epoch |
| `modern.pritchard_ocr_magnitudes` | Argelander's 1843 magnitudes, read from the OCR of Pritchard's 1885 reprint and matched to Hipparcos |
| `modern.gould_test`, `modern.argelander_test` | Counts of steady single stars seen at least 0.5 mag too bright against too faint, for Gould and Argelander |
| `report.referee_checks` | Post hoc checks: bootstrap, airmass term, ordered probit, fade injections, al-Sufi's whole catalogue, recovery curves for Gould and Argelander |
| `report.theta_eridani_reach`, `report.figures` | θ Eridani's offset and southern reach in each catalogue, and the paper's figures |

## Layout

```
src/star_fading/
  ranking/  the catalogue fits, vetting, repeat and epoch tests
  modern/   the Gould and Argelander tests and the Pritchard parse
  report/   the post hoc checks and the paper's figure
data/manifest.yaml    every source's URL, sha256 and fetch date
docs/literature.yaml  the works relied on
```

## AI use

Claude Code, Anthropic's coding agent, on its Claude Opus 5.5 model, wrote the analysis code and drafted the paper under my direction, and a second Claude instance reviewed the draft for faults. I checked every number and reference against the logs and sources. The session transcripts are not kept. I am responsible for every claim.

## Data and licence

The catalogues are VizieR editions: Verbunt and van Gent's of Ptolemy, Ulugh Beg, Tycho Brahe and Hevelius (J/A+A/544/A31, J/A+A/516/A28, J/A+A/516/A29), Verbunt and Schrimpf's of Wilhelm IV (J/A+A/649/A112), Gould's Uranometria Argentina (V/135A, digitised by F. Pilcher) and Hipparcos (I/239; credit: ESA), with the Yale Bright Star Catalogue cross-index (V/50). Al-Sufi's magnitudes are from Hafez's thesis (James Cook University), Argelander's from Pritchard's 1885 book and Flamsteed's from Baily's 1835 book, both on the Internet Archive. This research made use of the VizieR catalogue access tool, CDS, Strasbourg, France (doi:10.26093/cds/vizier). `data/manifest.yaml` lists each source's URL and sha256. Code is MIT; the result files and logs are CC BY 4.0.

## Reproduce

Fetch each source in `data/manifest.yaml` to the `dl/` path it names, then, from this folder, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
uv run python -m star_fading.modern.pritchard_ocr_magnitudes
uv run python -m star_fading.ranking.catalogue_outliers
uv run python -m star_fading.ranking.four_group_repeats
uv run python -m star_fading.modern.gould_test
uv run python -m star_fading.modern.argelander_test
uv run python -m star_fading.report.referee_checks ptolemy
uv run python -m star_fading.report.figures
```

A fresh run needs no keys, only those downloads; the Flamsteed magnitudes were read by eye from the scans and are not recomputed. `referee_checks` takes `ptolemy`, `sufi` or `modern`, and `report.star_profiles` takes HIP numbers. Results are written to `out/`.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

| Output | Version | Public since | Link |
|---|---|---|---|
| Code release | 1.0.0 | 2026-12-06 | [10.5281/zenodo.24881125](https://doi.org/10.5281/zenodo.24881125) |

The latest code release is 1.0.0, [10.5281/zenodo.24881125](https://doi.org/10.5281/zenodo.24881125). A release is frozen and is what the paper and post cite; this folder carries later work on the same question, so a number here may differ from it until the next release.
<!-- /records -->

## Citation

Kádár, B. (2026). *Code, rules and logs for: Have any bright stars faded since Ptolemy?* (1.0.0). Zenodo. https://doi.org/10.5281/zenodo.24881125
