# neowise-collisions

When two planets or planetesimals collide, the dust they throw up can cross the star and glow in the infrared. This folder holds the code behind the research note "A Sun-like star's three-month occultation and later 4.6 µm brightening". A rule set before the search ran was applied to the 2014–2024 NEOWISE light curves of about five million Sun-like Gaia stars, looking for lasting 4.6 µm brightenings. The candidates were then vetted, and the one star left, Gaia DR3 6733428488637673984, was tested for the cause of its 2017 occultation.

## Method

Each test was frozen in `probe.md` before its data was read, and `freezes/` holds the hashes of the frozen files. A script's docstring names the rule it runs and says whether its test was planned or exploratory. `cause.md` records the cause tests with their rules and results.

| Script | What it gives |
|---|---|
| `base_rate.py`, `inject.py`, `fp100k.py`, `bin_lc.py` | The brightening rule, its injection-recovery test and its false-positive run on 100,000 random stars |
| `fp_parquet.py`, `parquet_check.py`, `job.sh` | The full search, read from NEOWISE's public Parquet and checked against IRSA's own query service |
| `vet_flags.py`, `vet_one.py`, `centroid.py`, `neighbours.py`, `pos_clusters.py` | Vetting of the flagged stars: baseline, hot stars, blends and position shifts |
| `dust_temp.py`, `dust_untimely.py`, `dust_photosphere.py`, `untimely_lc.py`, `untimely_s3.py` | The dust-temperature fits on NEOWISE and unTimely photometry |
| `spherex_*.py` | The SPHEREx spectra of the candidate and its controls |
| `gaia_*.py`, `battery_gaia.py` | Gaia DR3 and DR4 data and the Gaia part of the cause battery |
| `optical*.py`, `asassn_v3_2017.py`, `atlas_2017.py`, `skymapper_*.py`, `archives_2017.py`, `ingress_colour.py` | The optical record of the 2017 occultation |
| `dasch_eclipses.py`, `repeat_limits.py`, `occulter_geometry.py` | Earlier eclipses on Harvard plates since 1889, which repeat periods are ruled out, and the occulter's size |
| `t*.py`, `f*.py`, `cause_catalogues.py`, `field_dip.py`, `alt_coverage.py` | The other cause tests: variability, rotation, eclipse edges, line broadening, spots, kinematics, X-rays, radio and chance coincidence |
| `figures.py` | The note's figure, from the logged outputs |

## AI use

The data fetching, analysis code, statistical tests and figure were produced with Claude Code running Anthropic's Claude Opus 5 models, under my direction. The model also proposed several of the tests, and I approved each before it ran. No model chose a rule after seeing its data, or produced a number other than by running these scripts. I checked the results against the logs and am responsible for every claim.

## Data and licence

The frozen rules, run logs and derived tables are in the Zenodo deposit https://doi.org/10.5281/zenodo.24780128, which lists each dataset's DOI. Gaia data are from ESA/Gaia/DPAC and Harvard plates from DASCH DR7. IRSA served NEOWISE, AllWISE, CatWISE2020, unTimely and SPHEREx DR1, MAST the TESS images, and ASAS-SN Sky Patrol, the ATLAS forced-photometry server and SkyMapper DR4 the optical data. `literature.yaml` lists every cited work. The code is MIT, and the results are CC BY 4.0.

## Reproduce

From this folder, with [uv](https://docs.astral.sh/uv/), after unpacking the deposit's logs into `search-2026-10/`:

```sh
uv sync --frozen
uv run python scripts/figures.py search-2026-10 figure1.png
```

Each script's docstring gives its usage. The fetch scripts query the public archives again; the full search streams NEOWISE's Parquet from AWS and runs for days on many cores.
