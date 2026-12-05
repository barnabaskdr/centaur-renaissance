#!/bin/sh
# Fetch one KNMI daily radar-climatology year (rad_nl25_rac_mfbs_24h v2.0) via FILENAME.part, resuming after a reset.
# Usage: KNMI_KEY=<anonymous key from developer.dataplatform.knmi.nl/open-data-api> src/offshore_wind_rain/sources/knmi_radar_fetch.sh FILENAME
set -eu
mkdir -p dl/knmi
api="https://api.dataplatform.knmi.nl/open-data/v1/datasets/rad_nl25_rac_mfbs_24h/versions/2.0/files/$1/url"
for try in 1 2 3 4 5 6; do
  for i in $(seq 1 40); do
    url=$(curl -s -H "Authorization: $KNMI_KEY" "$api" | python3 -I -c "import json,sys; print(json.load(sys.stdin).get('temporaryDownloadUrl', ''))")
    [ -n "$url" ] && break
    echo "rate-limited, try $i"; sleep 60
  done
  if curl -s --fail -C - -o "dl/knmi/$1.part" "$url"; then
    mv "dl/knmi/$1.part" "dl/knmi/$1"
    echo "✅ $1 $(wc -c < "dl/knmi/$1") bytes"
    exit 0
  fi
  echo "download broke, resuming (attempt $try)"; sleep 30
done
exit 1
