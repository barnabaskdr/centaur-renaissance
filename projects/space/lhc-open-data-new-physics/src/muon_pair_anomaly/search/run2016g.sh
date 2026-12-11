#!/bin/sh
# The one frozen Run2016G scan: same-sign control, opposite-sign target, then the calibrated verdict.
set -e
L="uv run projects/research/src/lab.py run cms-muon-pair-anomaly-search src/muon_pair_anomaly/search/run2016g_scan.py"
export OMP_NUM_THREADS=1
$L ss
$L os
$L verdict | tee projects/research/results/cms-muon-pair-anomaly-search/run2016g/verdict.log
