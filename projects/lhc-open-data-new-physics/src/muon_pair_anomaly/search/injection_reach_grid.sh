#!/bin/sh
# The frozen reach grid in probe.md: one batch per mass, near-cut then far displacement, each logged to out/.
cd "$(dirname "$0")/../../../../../../../.." || exit 1
for mass in 12 18 25 35 45; do
  for lo in 5 20; do
    hi=$((lo == 5 ? 20 : 200))
    uv run projects/research/src/lab.py run cms-muon-pair-anomaly-search src/muon_pair_anomaly/search/injection_reach.py "$mass" "$lo" "$hi" \
      300 150 75 40 20 2>&1 | grep -v ^warning
  done
done
echo "reach grid done"
