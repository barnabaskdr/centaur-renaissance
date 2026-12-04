#!/bin/sh
# Rerun gaia_archive_fetch.py until it exits 0, for at most 7 days: waits double from 15 min to 2 h after each refused
# pass, never below the archive's Retry-After, plus jitter; a second start exits (pid lock). Run from the repo root.
out="$1"; mkdir -p "$out"; lock="$out/retry.pid"
if [ -f "$lock" ] && kill -0 "$(cat "$lock")" 2>/dev/null; then echo "already running: pid $(cat "$lock")"; exit 0; fi
echo $$ > "$lock"; end=$(( $(date +%s) + 7 * 86400 )); wait_s=900
while [ "$(date +%s)" -lt "$end" ]; do
  echo "== $(date -u +%FT%TZ)"
  uv run projects/research/src/lab.py run neowise-collisions src/neowise_collisions/gaia/gaia_archive_fetch.py "$out" > "$out/attempt.log" 2>&1
  rc=$?
  grep -v VIRTUAL_ENV "$out/attempt.log"
  if [ "$rc" -eq 0 ]; then date -u +%FT%TZ > "$out/DONE"; break; fi
  ra=$(sed -n 's/.*retry-after \([0-9][0-9]*\).*/\1/p' "$out/attempt.log" | tail -1)
  s=$wait_s; [ -n "$ra" ] && [ "$ra" -gt "$s" ] && s=$ra
  s=$(( s + $(od -An -N2 -tu2 /dev/urandom | tr -d ' ') % 120 ))
  echo "next pass in ${s}s"; sleep "$s"
  wait_s=$(( wait_s * 2 )); [ "$wait_s" -gt 7200 ] && wait_s=7200
done
rm -f "$lock"
