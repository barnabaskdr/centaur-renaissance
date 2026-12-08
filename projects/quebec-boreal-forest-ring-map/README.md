# quebec-boreal-forest-ring-map

Forest rings are circles of thinner trees in Canada's boreal forest, 50 m to 2 km across. Several causes have been proposed for them, but none has been widely tested. This folder holds the code behind the preprint "Mapping Quebec's boreal forest rings from free lidar". I labelled 298 rings by eye on Quebec's free 1 m lidar canopy-height layer in the Abitibi region. The code then tests where the rings sit, what shape the ground under them takes, and whether automatic detectors can find them.

## Method

I labelled rings on 2.5 km views of the canopy layer, shown without relief. The labels were checked by a blind repeat labelling. Each ring gets ten control circles of its own size, placed nearby and clear of every ring. Each test was frozen before its data was read. The OSF registration lists the rules with their script hashes and freeze dates. A script's docstring names the rule it runs and says whether its test was planned or post hoc.

## Layout

```
src/boreal_rings/
  sources/      fetch the lidar canopy layer, satellite imagery, embeddings and the 1936–38 air photos
  views/        sample the views for each labelling round, in Quebec, Ontario and West Siberia
  labelling/    the review pages, contact sheets and crops for labelling by eye
  ring_set/     merge the labels into the 298-ring set; the blind relabel and the control circles
  cause_tests/  ring and control profiles against terrain, geology, stands, magnetics, soil and radar
  referee/      the dome classification and the referee and cold-read checks
  detectors/    the frozen detector tests: proposals, CNN, ResNet, DINO, U-Net, Clay and embeddings
  published/    the published ring sets from Quebec, Ontario and Giroux et al.
  sweeps/       sweeps for unseen ring clusters in Quebec and West Siberia
  figures/      the preprint's figures, from the logged outputs
data/           the train and test splits
docs/           the detector, cause and outside-Quebec tests with their rules and results; cited works
```

Each module runs as `uv run python -m boreal_rings.<stage>.<module>`. The registration's script names and hashes refer to the tree at the tag [`boreal-forest-rings/boreal-forest-ring-map-v1`](https://github.com/barnabaskdr/centaur-renaissance/tree/boreal-forest-rings/boreal-forest-ring-map-v1/boreal-forest-rings/boreal-forest-ring-map), the one in the Zenodo deposit; the table maps its files to their places here.

<details><summary>Old name → new name</summary>

| At the v1 tag | Here, under <code>src/boreal_rings/</code> |
|---|---|
| `scripts/lidar_view.py` | `sources/lidar_canopy_views.py` |
| `scripts/mhc.py` | `sources/lidar_wms_chips.py` |
| `scripts/meta_chm.py` | `sources/meta_canopy_height_views.py` |
| `scripts/s2_chip.py` | `sources/sentinel_chip.py` |
| `scripts/chips.py` | `sources/sentinel_prior_cluster_chips.py` |
| `scripts/sat_views.py` | `sources/esri_imagery_views.py` |
| `scripts/aef_views.py` | `sources/alphaearth_embedding_views.py` |
| `scripts/airphoto.py` | `sources/air_photo_search.py` |
| `scripts/airphoto_align.py` | `sources/air_photo_alignment.py` |
| `scripts/priors.py` | `published/quebec_ring_dots.py` |
| `scripts/fig5.py` | `published/ontario_ring_dots.py` |
| `scripts/frame.py` | `published/quebec_map_frame.py` |
| `scripts/giroux_fig7.py` | `published/giroux_trough_radii.py` |
| `scripts/published_sets.py` | `published/published_ring_sets.py` |
| `scripts/published_views.py` | `published/published_ring_views.py` |
| `scripts/new_views.py` | `views/dot_distance_grid_views.py` |
| `scripts/dense_views.py` | `views/ring_rich_lattice_views.py` |
| `scripts/strata_views.py` | `views/surficial_deposit_strata_views.py` |
| `scripts/ontario_views.py` | `views/ontario_block_views.py` |
| `scripts/siberia_views.py` | `views/siberia_uniform_views.py` |
| `scripts/siberia2_views.py` | `views/siberia_landcover_matched_views.py` |
| `scripts/siberia3_views.py` | `views/siberia_terrain_matched_views.py` |
| `scripts/ring_neighbours.py` | `views/ring_neighbour_block_views.py` |
| `scripts/page.py` | `labelling/click_label_page.py` |
| `scripts/review.py` | `labelling/sentinel_review_page.py` |
| `scripts/sheet.py` | `labelling/prior_dot_contact_sheet.py` |
| `scripts/vsheets.py` | `labelling/candidate_number_sheets.py` |
| `scripts/crops.py` | `labelling/ring_zoom_crops.py` |
| `scripts/lidar_page.py` | `labelling/lidar_confirm_page.py` |
| `scripts/airphoto_page.py` | `labelling/air_photo_review_page.py` |
| `scripts/airphoto_blind.py` | `labelling/air_photo_blind_reading.py` |
| `scripts/small_page.py` | `labelling/ring_marking_pages.py` |
| `scripts/flag_check.py` | `labelling/probe_flag_review.py` |
| `scripts/labels.py` | `ring_set/confirm_page_labels.py` |
| `scripts/merge_labels.py` | `ring_set/merge_reviewed_labels.py` |
| `scripts/rings298.py` | `ring_set/ring_set_merge.py` |
| `scripts/round2.py` | `ring_set/second_round_ranking.py` |
| `scripts/relabel.py` | `ring_set/blind_relabel.py` |
| `scripts/circles.py` | `ring_set/ring_control_circles.py` |
| `scripts/score_sat.py` | `ring_set/satellite_rating_score.py` |
| `scripts/field_order.py` | `ring_set/field_visit_order.py` |
| `scripts/detect.py` | `detectors/annulus_proposals.py` |
| `scripts/detect2.py` | `detectors/radius_scaled_proposals.py` |
| `scripts/rank.py` | `detectors/profile_classifier_ranking.py` |
| `scripts/census.py` | `detectors/annulus_cnn_census.py` |
| `scripts/backbone.py` | `detectors/resnet_census.py` |
| `scripts/backbone2.py` | `detectors/resnet_canopy_hillshade_census.py` |
| `scripts/dino_ft.py` | `detectors/dino_census.py` |
| `scripts/unet.py` | `detectors/unet_census.py` |
| `scripts/eo_probe.py` | `detectors/embedding_linear_probe.py` |
| `scripts/clay_encoder.py` | `detectors/clay_encoder.py` |
| `scripts/hough_rings.py` | `detectors/sentinel_annulus_filter.py` |
| `scripts/sweep_lidar.py` | `sweeps/lidar_cluster_sweep.py` |
| `scripts/sweep_sat.py` | `sweeps/siberia_satellite_sweep.py` |
| `scripts/cluster_extent.py` | `sweeps/sweep_cluster_extent.py` |
| `scripts/new_sites.py` | `sweeps/sweep_site_domes.py` |
| `scripts/trough.py` | `cause_tests/annular_trough_profiles.py` |
| `scripts/mound.py` | `cause_tests/hillshade_mounds.py` |
| `scripts/terrain.py` | `cause_tests/bare_earth_rim_signal.py` |
| `scripts/geochem.py` | `cause_tests/soil_till_geochemistry.py` |
| `scripts/covariates.py` | `cause_tests/view_covariates.py` |
| `scripts/ecoforest.py` | `cause_tests/ecoforest_stands.py` |
| `scripts/patch2.py` | `cause_tests/shared_magnetic_low.py` |
| `scripts/rich.py` | `cause_tests/ring_rich_view_geology.py` |
| `scripts/gas_rings.py` | `cause_tests/ontario_gas_ring_domes.py` |
| `scripts/insar_pilot.py` | `cause_tests/insar_pilot.py` |
| `scripts/insar_confirm.py` | `cause_tests/insar_summer_confirmation.py` |
| `scripts/dome_matched.py` | `referee/dome_classification_check.py` |
| `scripts/stand_checks.py` | `referee/stand_referee_checks.py` |
| `scripts/referee.py` | `referee/cold_read_checks.py` |
| `scripts/rerun_enlarged.py` | `referee/enlarged_set_rerun.py` |
| `scripts/figures.py` | `figures/note_figure.py` |
| `cause.md` | `docs/cause.md` |
| `detectors.md` | `docs/detectors.md` |
| `abroad.md` | `docs/abroad.md` |
| `literature.yaml` | `docs/literature.yaml` |
| `split.yaml` | `data/split.yaml` |
| `split-r2.yaml` | `data/split-r2.yaml` |

</details>

## AI use

The data fetching, analysis code, statistical tests and figures were produced with Claude Code running Anthropic's Claude Opus 5 models, under my direction. The model also proposed several of the tests, and I approved each before it ran. Every ring label and every air-photo mark is my own, made by eye. No model chose a rule after seeing its data, or produced a number other than by running these scripts. I checked the results against the logs and am responsible for every claim.

## Data and licence

The ring labels, views, derived tables, frozen rules and run logs are in the Zenodo deposit https://doi.org/10.5281/zenodo.24807559. The source layers are free from Données Québec (CC BY 4.0), SIGÉOM and NRCan. They contain information licensed under the Open Government Licence – Canada, and Ontario's lidar is licensed under the Open Government Licence – Ontario. The radar results contain modified Copernicus Sentinel data 2024–2025, processed by ASF HyP3. `docs/literature.yaml` lists every cited work. The code is MIT, and the labels and results are CC BY 4.0.

## Reproduce

From this folder, with [uv](https://docs.astral.sh/uv/), after unpacking the deposit's labels and tables into `data/` and its logs into `results/`:

```sh
uv sync --frozen
uv run python -m boreal_rings.cause_tests.annular_trough_profiles
uv run python -m boreal_rings.cause_tests.view_covariates
uv run python -m boreal_rings.figures.note_figure
```

Each script's docstring gives its usage. The view and fetch scripts read Quebec's public WMS and NRCan's terrain tiles again, and the detector tests need a GPU or several hours on many cores.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

| Output | Version | Public since | Link |
|---|---|---|---|
| Code release | 1.0.0 | 2026-12-04 | [10.5281/zenodo.24807559](https://doi.org/10.5281/zenodo.24807559) |
| Code release | 1.1.0 | 2026-12-04 | [10.5281/zenodo.24842059](https://doi.org/10.5281/zenodo.24842059) |
| Preregistration |  | 2026-12-04 | [osf.io/ywrp3](https://osf.io/ywrp3) |
| Preprint | 1.0.0 | 2026-12-07 | [10.22541/essoar.15013488/v1](https://doi.org/10.22541/essoar.15013488/v1) |

The latest code release is 1.1.0, [10.5281/zenodo.24842059](https://doi.org/10.5281/zenodo.24842059). A release is frozen and is what the paper and post cite; this folder carries later work on the same question, so a number here may differ from it until the next release.
<!-- /records -->

## Citation

Kádár, B. (2026). *Quebec boreal forest ring map from free lidar: labels, scripts and logs*. Zenodo. [10.5281/zenodo.24807559](https://doi.org/10.5281/zenodo.24807559).

## Deviations

- **2026-12-04, layout and code style.** The flat `scripts/` folder became stage packages under `src/boreal_rings/`, and files were renamed to say what they do (table above). Parameters became keyword-only, assertions became explicit errors, and docstrings and type hints were added. A comparison of each module's syntax tree with its v1 counterpart, ignoring docstrings, names and argument order, shows no change in logic. `referee/enlarged_set_rerun.py`, which reruns other scripts by name, now names their new modules. The registered tree is still the tag `boreal-forest-rings/boreal-forest-ring-map-v1`.
