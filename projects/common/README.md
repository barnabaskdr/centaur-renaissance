# common

The `probe_common` package: small helpers the projects here share, such as `containers`, which holds a folder of many small files as zip shards, and `figstyle`, which sets the figure style. A project depends on it by path in `[tool.uv.sources]`, with the `figures` extra when it draws. The moving-body search back end is three modules: `mover_grid` draws planted bodies on one injection grid, `mover_link` links a survey's detection list into multi-night tracklets, and `mover_score` scores tracklets against the planted truth. Each survey keeps a thin adapter that writes the detection list; a stacking search uses only the grid and the scorer. The modules that fetch or compute import httpx, numpy, scipy or astropy, which that project declares itself.

The folder is kept in my working repository and copied here whole, never edited in place. A Zenodo deposit packs it beside its project, so the deposit reproduces without this repository.
