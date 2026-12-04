#!/bin/sh
# The G < 14 forced-photometry search on h1 from NEOWISE's public Parquet, under false_positive_run.py's unchanged rule: every
# star of the seeded chunks/, resumable per sky pixel, and failing unless the finished IRSA batches in fp/ reproduce.
# Two xargs streams of short-lived Python: a concurrent.futures pool that recycled its workers hung with no worker left.
set -e
export UV_CACHE_DIR=/srv/science/.uv-cache MALLOC_ARENA_MAX=2
set -- uv run --no-project --python 3.14 --with numpy==2.5.4 --with healpy==1.20.1 --with pyarrow==26.0.1 \
    python -I code/src/neowise_collisions/search/parquet_search.py out scratch/fp
"$@" index
"$@" pending | xargs -P 2 -n 20 "$@" pixels
"$@" finish
echo "done $(date -u +%FT%TZ)"
