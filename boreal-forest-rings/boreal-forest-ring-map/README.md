# boreal-forest-ring-map

Forest rings are circles of thinner trees in Canada's boreal forest, 50 m to 2 km across. Several causes have been proposed for them, but none has been widely tested. This folder holds the code behind the preprint "Mapping Quebec's boreal forest rings from free lidar". I labelled 298 rings by eye on Quebec's free 1 m lidar canopy-height layer in the Abitibi region. The code then tests where the rings sit, what shape the ground under them takes, and whether automatic detectors can find them.

## Method

I labelled rings on 2.5 km views of the canopy layer, shown without relief. The labels were checked by a blind repeat labelling. Each ring gets ten control circles of its own size, placed nearby and clear of every ring. Each test was frozen before its data was read. The OSF registration lists the rules with their script hashes and freeze dates. A script's docstring names the rule it runs and says whether its test was planned or post hoc.

| Script | What it gives |
|---|---|
| `mhc.py`, `lidar_view.py`, `new_views.py`, `dense_views.py`, `strata_views.py` | Lidar canopy and bare-ground views for each labelling round |
| `lidar_page.py`, `page.py`, `labels.py`, `merge_labels.py`, `rings298.py` | The labelling pages and the 298-ring set |
| `relabel.py` | The blind repeat labelling |
| `circles.py`, `trough.py`, `stand_checks.py`, `dome_matched.py`, `referee.py` | Ring and control profiles on NRCan's terrain model: the trough test, the dome and its checks |
| `covariates.py`, `rich.py`, `patch2.py`, `ecoforest.py`, `geochem.py` | Ring density against mapped geology, forest stands, magnetics and soil chemistry |
| `census.py`, `unet.py`, `backbone.py`, `backbone2.py`, `dino_ft.py`, `eo_probe.py` | The frozen detector tests |
| `airphoto.py`, `airphoto_align.py`, `airphoto_page.py`, `airphoto_blind.py` | The 1936–38 air photos of both ring fields |
| `gas_rings.py`, `giroux_fig7.py`, `insar_pilot.py`, `insar_confirm.py` | The gas checks: Ontario's drilled rings, Giroux et al.'s profiles and Sentinel-1 radar |
| `sweep_lidar.py`, `new_sites.py`, `sweep_sat.py` | Sweeps for unseen ring clusters in Quebec and in West Siberia |
| `figures.py` | The preprint's figures, from the logged outputs |

`detectors.md`, `cause.md` and `abroad.md` record the detector, cause and outside-Quebec tests with their frozen rules and results.

## AI use

The data fetching, analysis code, statistical tests and figures were produced with Claude Code running Anthropic's Claude Opus 5 models, under my direction. The model also proposed several of the tests, and I approved each before it ran. Every ring label and every air-photo mark is my own, made by eye. No model chose a rule after seeing its data, or produced a number other than by running these scripts. I checked the results against the logs and am responsible for every claim.

## Data and licence

The ring labels, views, derived tables, frozen rules and run logs are in the Zenodo deposit https://doi.org/10.5281/zenodo.24807559. The source layers are free from Données Québec (CC BY 4.0), SIGÉOM and NRCan. They contain information licensed under the Open Government Licence – Canada, and Ontario's lidar is licensed under the Open Government Licence – Ontario. The radar results contain modified Copernicus Sentinel data 2024–2025, processed by ASF HyP3. `literature.yaml` lists every cited work. The code is MIT, and the labels and results are CC BY 4.0.

## Reproduce

From this folder, with [uv](https://docs.astral.sh/uv/), after unpacking the deposit's labels and tables into `data/` and its logs into `results/`:

```sh
uv sync --frozen
uv run python -m scripts.trough
uv run python -m scripts.covariates
uv run python -m scripts.figures
```

Each script's docstring gives its usage. The view and fetch scripts read Quebec's public WMS and NRCan's terrain tiles again, and the detector tests need a GPU or several hours on many cores.
