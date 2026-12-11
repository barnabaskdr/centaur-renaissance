#!/bin/sh
# The frozen referee pack: alternative fit forms on four samples, twenty more half-sample null replicas, then the summary.
set -e
run() { uv run projects/research/src/lab.py run cms-muon-pair-anomaly-search src/muon_pair_anomaly/search/null_systematics.py "$@"; }
for s in h_os h_ss g_os g_ss; do run forms "$s"; done
for i in $(seq 10 29); do run null "$i"; done
run summary
