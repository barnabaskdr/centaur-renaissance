# kepler-false-positive-sources

Kepler flagged many of its planet candidates as false positives because the dip in the star's light was displaced from the target, which points to a nearby eclipsing binary. The catalogue of these false positives rarely says which nearby star is to blame. This folder names it for 288 of them, 46 of which earlier work had already identified, by folding the light curves of the stars Kepler Bonus lists within 30 arcseconds at each candidate's ephemeris, and tests the result against 299 confirmed planets and against the named stars in the certified false-positive table.

## Method

The culprit rule (a neighbour's eclipse at signal-to-noise 7 or more, over twice the host's depth and beating the host's signal-to-noise), the confirmed-planet controls, the vetting of planet-sized culprits and the false-positive-probability runs were each frozen, dated, in the probe record before they ran; each script's docstring names its rule. The checks the cold reads asked for afterwards are in `referee_rechecks.py` and are labelled post hoc, and the paper calls the false-positive probabilities exploratory because the frozen test was amended as runs failed.

| Script | What it gives |
|---|---|
| `census.neighbour_folds`, `census.all_offset_folds`, `census.planet_controls` | Kepler Bonus light curves of each host and its neighbours, folded at the candidate's ephemeris, for the false positives and the confirmed-planet controls |
| `census.culprit_rule`, `census.erratum_recount` | The culprit rule's class for each candidate, and the recount that re-reads the certified table's comments |
| `census.null_checks`, `vetting.difference_centroid`, `vetting.odd_even`, `vetting.odd_even_controls` | The leak, off-phase, difference-image centroid and odd-even checks |
| `blending.dilution`, `blending.dilution_prf`, `blending.injection_standin`, `blending.injection_psfmachine`, `blending.injection_batches` | Whether a neighbour can supply the depth through the host's aperture, and the pixel-injection tests |
| `vetting.koi_parents`, `vetting.eclipsing_parents`, `vetting.villanova_table`, `vetting.abdul_masih_sources` | The parent-KOI and eclipsing-binary matches, and the comparison with Abdul-Masih et al. (2016) |
| `vetting.planet_like_culprits`, `vetting.archive_vetting`, `vetting.published_crossmatch`, `vetting.recall_bs2025` | The planet-sized culprits, their archive and Gaia vetting, and the match to published candidates |
| `fpp/` | TRICERATOPS false-positive probabilities by scenario family, with the second and third seeds and their convergence |
| `census.referee_rechecks`, `census.flag_counts` | Post hoc checks on the catalogue and the flag counts |
| `census.catalogue`, `figures` | The 304-row catalogue and the paper's figure |

## Layout

```
src/culprit_census/
  census/    the folds, the culprit rule, the null checks and the catalogue
  vetting/   centroid, odd-even, parent, archive and published-candidate checks
  blending/  the dilution and pixel-injection tests
  fpp/       TRICERATOPS false-positive probabilities
  figures.py the paper's figure
data/manifest.yaml    every source's URL, version, sha256 and fetch date
docs/literature.yaml  the works relied on
```

## Changes since 1.0.0

The culprit counts are unchanged. Version 2.0.0 adds `named_source_checks`, which rechecks the comparisons with stars named in earlier work, and states that 46 of the 288 were identified earlier.

## AI use

Claude Code, Anthropic's coding agent, on its Claude Opus 5.5 model, wrote the analysis code and drafted the paper under my direction. I checked every number and claim against the code's outputs, and I am responsible for every claim.

## Data and licence

Inputs are the NASA Exoplanet Archive's cumulative (doi:10.26133/NEA4) and certified false-positive (doi:10.26133/NEA25) tables, Kepler Bonus (doi:10.17909/7jbr-w430) and the Kepler Input Catalog at MAST (doi:10.17909/T9059R), Gaia DR3 from ESA, the Villanova Kepler Eclipsing Binary Catalog (revision 2019-08-08), Abdul-Masih et al.'s (2016) table via VizieR (doi:10.26093/cds/vizier.51510101), Bienias and Szabó's candidate list (arXiv 2107.04488), and SIMBAD. This research made use of the NASA Exoplanet Archive and of data from the Kepler mission obtained from MAST at STScI, and of data from the ESA mission Gaia. `data/manifest.yaml` lists each source with its checksum. Code is MIT; the catalogue and logs, in the Zenodo deposit, are CC BY 4.0.

## Reproduce

From this folder, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
uv run python -m culprit_census.census.catalogue
uv run python -m culprit_census.figures
```

These two read the census outputs in `out/`, which the Zenodo deposit holds; a fresh fetch starts at `census.all_offset_folds` and needs the Kepler Bonus light curves and the cumulative table from MAST and the Exoplanet Archive, with no key. The injection scripts name a separate Python 3.11 environment with psfmachine. Each script's docstring gives its arguments.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

| Output | Version | Public since | Link |
|---|---|---|---|
| Code release | 1.0.0 | 2026-12-06 | [10.5281/zenodo.24881174](https://doi.org/10.5281/zenodo.24881174) |
| Code release | 2.0.0 | 2026-12-16 | [10.5281/zenodo.25263660](https://doi.org/10.5281/zenodo.25263660) |

The latest code release is 2.0.0, [10.5281/zenodo.25263660](https://doi.org/10.5281/zenodo.25263660). A release is frozen and is what the paper and post cite; this folder carries later work on the same question, so a number here may differ from it until the next release.
<!-- /records -->

## Citation

Kádár, B. (2026). *Code, rules and logs for: Candidate neighbouring sources for 288 Kepler false positives* (2.0.0). Zenodo. https://doi.org/10.5281/zenodo.25263660
