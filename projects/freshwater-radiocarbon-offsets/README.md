# freshwater-radiocarbon-offsets

People who ate much fish carry old carbon from lakes and seas in their bones, so their radiocarbon dates can come out centuries too old; a high bone-collagen δ15N value is the usual sign of such a diet. This folder screens European humans dated after 500 CE in two open isotope compilations, CIMA and IsoArcH, comparing each person's δ15N with plant-eating animals nearby, and lists the people the screen flags.

## Method

The flag rule and its wider-baseline variant were frozen, dated, before any European human was scored; each script's docstring names its rule. The checks cold reads asked for afterwards are kept apart in `referee_checks.py` and labelled post hoc in the note.

| Script | What it gives |
|---|---|
| `linked_individuals.py` | The count of European humans after 500 CE with both a radiocarbon age and a δ15N value, the kill criterion |
| `near_baseline_flags.py` | The frozen rule: each human's δ15N excess over herbivores within 10 km, on the freshwater controls and then the European set |
| `wide_baseline_flags.py`, `mid_radius_flags.py` | The frozen wider-baseline rule for humans with no herbivores within 10 km, and the same rule at 30 km |
| `flag_list.py` | Each flagged individual with its site, age, δ15N, baseline size and excess |
| `herbivore_table_coverage.py` | How many unscreened humans newer herbivore tables would give a baseline, reading coordinates only |
| `referee_checks.py` | Post hoc checks: sources and collagen quality, period selection, inland and coastal rates, noise and spacing, the Mývatn audit, calibration |
| `figures.py` | The note's figure |

## Layout

```
src/nitrogen_offset_flags/  the scripts above
data/manifest.yaml          every source's URL, release, sha256, fetch date and terms
docs/literature.yaml        the works relied on, with the claim taken from each
```

## AI use

Claude Code, Anthropic's coding agent, on its Claude Opus 5 models, wrote and ran the analysis code under my direction and drafted the note. I chose the question and made every decision, checked every number against the outputs and every reference against its source, and I am responsible for every claim.

## Data and licence

CIMA (Cocozza et al. 2022, https://doi.org/10.48493/s9nf-1q80), MAIA (Farese et al. 2023, https://doi.org/10.48493/55v1-xg54) and Isotòpia (https://doi.org/10.48493/m0m0-b436) are open on Pandora; IsoArcH (Salesse et al. 2018) is at https://explorer.isoarch.org, each of its datasets under its own licence; the basemap is Natural Earth's 1:50m land layer. `data/manifest.yaml` lists each file and its terms. Code is MIT; the result files are CC BY 4.0.

## Reproduce

Save the files `data/manifest.yaml` lists into one folder `HAND` (Pandora's and IsoArcH's sit behind a browser check, so they are downloaded by hand), then, from this folder, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
uv run python -m nitrogen_offset_flags.near_baseline_flags HAND
uv run python -m nitrogen_offset_flags.wide_baseline_flags HAND
uv run python -m nitrogen_offset_flags.flag_list HAND
uv run python -m nitrogen_offset_flags.figures HAND
```

Each script's docstring gives its arguments.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

| Output | Version | Public since | Link |
|---|---|---|---|
| Code release | 1.0.0 | 2026-12-09 | [10.5281/zenodo.25020426](https://doi.org/10.5281/zenodo.25020426) |

The latest code release is 1.0.0, [10.5281/zenodo.25020426](https://doi.org/10.5281/zenodo.25020426). A release is frozen and is what the paper and post cite; this folder carries later work on the same question, so a number here may differ from it until the next release.
<!-- /records -->

## Citation

Kádár, B. (2026). *Code, frozen rules and flag list for: A frozen nitrogen-isotope screen fails a medieval fish-eater check* (1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25020426
