# common

The `probe_common` package the projects here share: `containers` holds a folder of many small files as zip shards, and `figstyle` sets the figure style. A project depends on it as `probe-common = { path = "../common" }` in `[tool.uv.sources]`, with the `figures` extra when it draws.

These modules are verbatim copies of the upstream ones and change only by a new copy. A Zenodo deposit packs this folder beside its project, so the deposit reproduces without this repository.
