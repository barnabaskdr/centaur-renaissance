#!/bin/sh
# Weak-flare held-out run: flare_centred_rerun.py (flare-centred maps) on weak_flare_test.py's plan, each window and its nulls fetched
# anonymously from JSOC SUMS into scratch/, mapped in both bands, deleted one at a time; resumes from out/weak/.
set -e
export UV_CACHE_DIR=/srv/science/.uv-cache MALLOC_ARENA_MAX=2
cd code/src
uv run --no-project --python 3.14 --with numpy==2.5.4 --with scipy==1.18.1 --with astropy==8.0.2 --with pyyaml==6.0.3 \
    python -E -s -m sunquake_census.heldout.flare_centred_rerun ../data/h1/weak_plan.yaml ../data/h1/kernels.yaml ../../out/weak ../../scratch
echo "done $(date -u +%FT%TZ)"
