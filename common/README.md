# common

The `probe_common` package: small helpers the projects here share, such as `containers`, which holds a folder of many small files as zip shards, and `figstyle`, which sets the figure style. A project depends on it by path in `[tool.uv.sources]`, with the `figures` extra when it draws. The modules that fetch or compute import httpx, numpy or scipy, which that project declares itself.

The folder is kept in the authors' working repository and copied here whole, never edited in place. A Zenodo deposit packs it beside its project, so the deposit reproduces without this repository.
