# neowise-collision-afterglow-search

When two planets or planetesimals collide, the dust they throw up can cross the star and glow in the infrared. This folder holds the code behind the research note "A Sun-like star's three-month occultation and later 4.6 µm brightening". A rule set before the search ran was applied to the 2014–2024 NEOWISE light curves of about five million Sun-like Gaia stars, looking for lasting 4.6 µm brightenings. The candidates were then vetted, and the one star left, Gaia DR3 6733428488637673984, was tested for the cause of its 2017 occultation.

## Method

Each test was frozen before its data was read, and the frozen rules and the hashes of the frozen files are in the Zenodo deposit. A script's docstring names the rule it runs and says whether its test was planned or exploratory. `docs/cause.md` records the cause tests with their rules and results.

## Layout

```
src/neowise_collisions/
  search/         the brightening rule, injection recovery, the false-positive run and the full Parquet search
  photometry/     NEOWISE visit bins, offset rings and unTimely light curves
  vetting/        vetting of the flagged stars: baseline, blends, position shifts and dust temperature
  gaia/           Gaia DR3 and DR4 data and the Gaia part of the cause battery
  eclipse_2017/   the 2017 occultation: optical fade, ingress colour, occulter geometry, repeat limits
  archives_2017/  the optical archives around 2017: ASAS-SN, ATLAS, SkyMapper and DASCH plates
  cause_battery/  the other cause tests: variability, rotation, eclipse edges, line broadening, spots, kinematics, X-rays and radio
  spherex/        the SPHEREx spectra of the candidate and its controls
  figures/        the note's figure, from the logged outputs
data/             the fetched archive versions and their hashes
docs/             the cause tests with their rules and results; cited works
```

Each module runs as `uv run python -m neowise_collisions.<stage>.<module>`. The registration's script names and hashes refer to the tree at the tag [`exoplanet-collision-afterglows/neowise-collisions-v1`](https://github.com/barnabaskdr/centaur-renaissance/tree/exoplanet-collision-afterglows/neowise-collisions-v1/exoplanet-collision-afterglows/neowise-collisions), the one in the Zenodo deposit; the table maps its files to their places here.

<details><summary>Old name → new name</summary>

| At the v1 tag | Here, under <code>src/neowise_collisions/</code> |
|---|---|
| `scripts/gaia_parent.py` | `search/gaia_parent_sample.py` |
| `scripts/base_rate.py` | `search/afterglow_base_rate.py` |
| `scripts/fp100k.py` | `search/false_positive_run.py` |
| `scripts/fp_parquet.py` | `search/parquet_search.py` |
| `scripts/parquet_check.py` | `search/parquet_route_check.py` |
| `scripts/mk_vot.py` | `search/tap_upload_votable.py` |
| `scripts/inject.py` | `search/injection_recovery.py` |
| `scripts/vet_flags.py` | `search/robust_baseline_vetting.py` |
| `scripts/gaia_teff.py` | `search/gaia_temperatures.py` |
| `scripts/bin_lc.py` | `photometry/neowise_visit_bins.py` |
| `scripts/untimely_lc.py` | `photometry/untimely_light_curve.py` |
| `scripts/pos_clusters.py` | `photometry/neowise_offset_rings.py` |
| `scripts/untimely_s3.py` | `photometry/untimely_partition_read.py` |
| `scripts/s3size.py` | `photometry/bucket_prefix_size.py` |
| `scripts/review.py` | `vetting/light_curve_review.py` |
| `scripts/vet_one.py` | `vetting/single_candidate_vetting.py` |
| `scripts/neighbours.py` | `vetting/catwise_neighbours.py` |
| `scripts/centroid.py` | `vetting/centroid_shift.py` |
| `scripts/optical.py` | `vetting/optical_dimming.py` |
| `scripts/dust_temp.py` | `vetting/dust_temperature.py` |
| `scripts/dust_untimely.py` | `vetting/dust_temperature_untimely.py` |
| `scripts/gaia_bin.py` | `gaia/gaia_epoch_bins.py` |
| `scripts/gaia_bulk_rows.py` | `gaia/gaia_bulk_rows.py` |
| `scripts/gaia_dr4_2017.py` | `gaia/gaia_epoch_photometry_2017.py` |
| `scripts/gaia_dr4_class.py` | `gaia/gaia_variability_class.py` |
| `scripts/gaia_fetch_all.py` | `gaia/gaia_archive_fetch.py` |
| `scripts/battery_gaia.py` | `gaia/gaia_battery.py` |
| `scripts/field_dip.py` | `eclipse_2017/field_star_fade.py` |
| `scripts/ingress_colour.py` | `eclipse_2017/ingress_colour.py` |
| `scripts/occulter_geometry.py` | `eclipse_2017/occulter_geometry.py` |
| `scripts/optical_2017.py` | `eclipse_2017/optical_fade_2017.py` |
| `scripts/repeat_limits.py` | `eclipse_2017/occultation_repeat_limits.py` |
| `scripts/dust_photosphere.py` | `eclipse_2017/dust_photosphere_refit.py` |
| `scripts/cause_catalogues.py` | `eclipse_2017/dust_xray_catalogues.py` |
| `scripts/alt_coverage.py` | `archives_2017/archive_coverage.py` |
| `scripts/archives_2017.py` | `archives_2017/archive_exposures.py` |
| `scripts/asassn_v3_2017.py` | `archives_2017/asassn_sky_patrol.py` |
| `scripts/atlas_2017.py` | `archives_2017/atlas_forced_photometry.py` |
| `scripts/dasch_eclipses.py` | `archives_2017/dasch_plate_eclipses.py` |
| `scripts/skymapper_2017.py` | `archives_2017/skymapper_cutouts.py` |
| `scripts/skymapper_residual.py` | `archives_2017/skymapper_eclipse_residual.py` |
| `scripts/t7_variability.py` | `cause_battery/earlier_variability.py` |
| `scripts/t8_rotation.py` | `cause_battery/tess_rotation.py` |
| `scripts/t9_edges.py` | `cause_battery/eclipse_edge_shapes.py` |
| `scripts/t10_ks.py` | `cause_battery/ks_history_virac.py` |
| `scripts/t10_vvvx.py` | `cause_battery/ks_history_vvvx_cutouts.py` |
| `scripts/t11b_uv_kinematics.py` | `cause_battery/uv_excess_kinematics.py` |
| `scripts/t11x_xray.py` | `cause_battery/erosita_xray.py` |
| `scripts/t13_coincidence.py` | `cause_battery/wise_step_coincidence.py` |
| `scripts/t14_radio.py` | `cause_battery/radio_flux.py` |
| `scripts/f1_vbroad.py` | `cause_battery/rvs_line_broadening.py` |
| `scripts/f2_spots.py` | `cause_battery/spots_or_pulsation.py` |
| `scripts/spherex_lines.py` | `spherex/spectral_features.py` |
| `scripts/spherex_null.py` | `spherex/comparison_star_null.py` |
| `scripts/spherex_sed.py` | `spherex/excess_check.py` |
| `scripts/spherex_temp.py` | `spherex/dust_temperature_fit.py` |
| `scripts/spherex_trend.py` | `spherex/excess_trend.py` |
| `scripts/spherex_w2.py` | `spherex/wise_calibrated_excess.py` |
| `scripts/figures.py` | `figures/note_figure.py` |
| `cause.md` | `docs/cause.md` |
| `literature.yaml` | `docs/literature.yaml` |
| `manifest.yaml` | `data/manifest.yaml` |
| `scripts/gaia_retry.sh` | `gaia/archive_fetch_retry.sh` |
| `job.sh` (stream host) | `search/run_on_host.sh` |

</details>

## AI use

The data fetching, analysis code, statistical tests and figure were produced with Claude Code running Anthropic's Claude Opus 5 models, under my direction. The model also proposed several of the tests, and I approved each before it ran. No model chose a rule after seeing its data, or produced a number other than by running these scripts. I checked the results against the logs and am responsible for every claim.

## Data and licence

The frozen rules, run logs and derived tables are in the Zenodo deposit https://doi.org/10.5281/zenodo.24780128, which lists each dataset's DOI. Gaia data are from ESA/Gaia/DPAC and Harvard plates from DASCH DR7. IRSA served NEOWISE, AllWISE, CatWISE2020, unTimely and SPHEREx DR1, MAST the TESS images, and ASAS-SN Sky Patrol, the ATLAS forced-photometry server and SkyMapper DR4 the optical data. `docs/literature.yaml` lists every cited work. The code is MIT, and the results are CC BY 4.0.

## Reproduce

From this folder, with [uv](https://docs.astral.sh/uv/), after unpacking the deposit's logs into `search-2026-10/`:

```sh
uv sync --frozen
uv run python -m neowise_collisions.figures.note_figure search-2026-10 figure1.png
```

Each script's docstring gives its usage. The fetch scripts query the public archives again; the full search streams NEOWISE's Parquet from AWS and runs for days on many cores.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

| Output | Version | Public since | Link |
|---|---|---|---|
| Code release | 1.0.0 | 2026-12-03 | [10.5281/zenodo.24780128](https://doi.org/10.5281/zenodo.24780128) |

The latest code release is 1.0.0, [10.5281/zenodo.24780128](https://doi.org/10.5281/zenodo.24780128). A release is frozen and is what the paper and post cite; this folder carries later work on the same question, so a number here may differ from it until the next release.
<!-- /records -->

## Citation

Kádár, B. (2026). *Code, frozen rules and logs for: A Sun-like star's three-month occultation and later 4.6 µm brightening* (1.0.0). Zenodo. [10.5281/zenodo.24780128](https://doi.org/10.5281/zenodo.24780128).

## Deviations

- **2026-12-04, layout and code style.** The flat `scripts/` folder became stage packages under `src/neowise_collisions/`, and files were renamed to say what they do (table above). Parameters became keyword-only, assertions became explicit errors, and docstrings and type hints were added. A comparison of each module's syntax tree with its v1 counterpart, ignoring docstrings, names and argument order, shows no change in logic, except that `parquet_search.py` and `parquet_route_check.py`, which load the frozen rule from `false_positive_run.py`'s source up to its `batch` function, now find that function by name alone, since its signature gained type hints. The registered tree is still the tag `exoplanet-collision-afterglows/neowise-collisions-v1`.
