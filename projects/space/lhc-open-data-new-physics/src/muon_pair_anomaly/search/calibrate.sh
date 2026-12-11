#!/bin/sh
# The frozen 2016H same-sign calibration: ten half-sample null scans, ten injection seeds, then the summary.
set -e
for i in 0 1 2 3 4 5 6 7 8 9; do uv run projects/research/src/lab.py run cms-muon-pair-anomaly-search src/muon_pair_anomaly/search/calibrate.py null $i; done
for i in 0 1 2 3 4 5 6 7 8 9; do uv run projects/research/src/lab.py run cms-muon-pair-anomaly-search src/muon_pair_anomaly/search/calibrate.py inject $i; done
uv run projects/research/src/lab.py run cms-muon-pair-anomaly-search src/muon_pair_anomaly/search/calibrate.py summary
