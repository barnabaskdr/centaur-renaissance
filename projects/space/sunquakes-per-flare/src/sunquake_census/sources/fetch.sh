#!/bin/bash
# fetch HMI SUMS segments listed in $1 into $2
while read -r t p; do f=$2/dop_${t//[.:]/}.fits; [ -s "$f" ] || curl -s -m 300 -o "$f" "https://jsoc1.stanford.edu$p"; done < "$1"
