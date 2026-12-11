# generational-amnesia-weather

If chroniclers judged weather against living memory, a hot summer after a long quiet spell would be recorded as more extreme than it was. This folder tests whether Central European documentary summer temperature indices (1500–1854) show that bias, setting each index against an independent measure of a summer's size (tree-ring temperature, and oak δ18O from the Czech lands) and against the same comparison run forwards in time.

## Method

Each test's rule was frozen, dated, before it ran; each script's docstring names its rule. The checks a cold read asked for afterwards are kept apart in `referee_checks.py` and labelled post hoc in the note.

| Script | What it gives |
|---|---|
| `memory_window_test.py` | The first design, on monthly anomalies against instruments |
| `tree_ring_window_test.py` | The design back to 1500, summers as units and tree-ring June–August temperature as the size |
| `difference_test.py` | The primary test: memory slope minus its forward placebo per country, with a block-permutation null |
| `lowland_oak_sizes.py`, `lowland_difference_test.py` | The same test with lowland oak δ18O as the size, and each oak series' skill against instruments |
| `replications/` | The test on Poland, the Low Countries, the Carpathian Basin, Wrocław and Zafra, the Yellow River Plain, and a phenological index as negative control |
| `referee_checks.py` | Post hoc checks: false passes and power on simulated memory-free indices, other caps, prewhitened sizes, rain |
| `figures.py` | The note's figures, from the logged results |

## Layout

```
src/weather_memory/
  core/          the frozen tests and the oak sizes
  replications/  the frozen replications and the negative control
  report/        the post hoc checks and the figures
data/manifest.yaml  every source's URL, version, sha256 and fetch date
docs/literature.yaml  the works relied on, with the claim taken from each
```

## AI use

Claude Code, Anthropic's coding agent, on its Claude Opus 5 models, located the data and wrote and ran the code under my direction, and drafted the note from the logged output. I fixed each test's design before it ran, checked every number against the scripts and every source against its original, and I am responsible for every claim.

## Data and licence

All series are open. NOAA's paleoclimate archive holds Dobrovolný et al. (2010), Büntgen et al. (2011, 2021), Treydte et al. (2023), Kiss et al. (2011), the IMGW Polish indices (Kilar 2010), Asia2k (Cook et al. 2013) and King et al. (2021); DOCU-CLIM (Burgdorf et al. 2023) is at https://doi.org/10.48620/167; the Low Countries indices are courtesy of the Royal Netherlands Meteorological Institute (KNMI); Prague precipitation is GHCN-Daily, with thanks to the data providers in the ECA&D project. `data/manifest.yaml` lists each file. Code is MIT; the result files are CC BY 4.0.

## Reproduce

Fetch the files `data/manifest.yaml` lists into one folder `DL` (DOCU-CLIM's sit behind a browser check, so they are downloaded by hand), then, from this folder, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
uv run python -m weather_memory.core.difference_test DL 5
uv run python -m weather_memory.core.lowland_difference_test DL
uv run python -m weather_memory.report.referee_checks sim DL
uv run python -m weather_memory.report.figures
```

Each script's docstring gives its arguments.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

| Output | Version | Public since | Link |
|---|---|---|---|
| Code release | 1.0.0 | 2026-12-09 | [10.5281/zenodo.25020430](https://doi.org/10.5281/zenodo.25020430) |

The latest code release is 1.0.0, [10.5281/zenodo.25020430](https://doi.org/10.5281/zenodo.25020430). A release is frozen and is what the paper and post cite; this folder carries later work on the same question, so a number here may differ from it until the next release.
<!-- /records -->

## Citation

Kádár, B. (2026). *Code and logs for: Do Central European weather records judge extremes against living memory?* (1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25020430
