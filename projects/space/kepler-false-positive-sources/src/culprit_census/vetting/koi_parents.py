"""List other KOIs 30-120 arcsec from each unnamed neighbour-culprit KOI's host at a matching period ratio and epoch.
A match means the parent may sit beyond the 30 arcsec neighbour list, so the Kepler Bonus culprit is not yet named.
Usage: koi_parents.py CLASSIFY_TXT UNNAMED_TXT CUMULATIVE_CSV
"""

import csv
import math
import re
import sys

RADIUS_ARCSEC = 120.0
LINE = re.compile(r"fp\s+(K\d+\.\d+).*-> neighbour\s+nb (\S+) d=([\d.]+)")


def _ratio(p1: float, *, p2: float) -> str:
    for a in range(1, 4):
        for b in range(1, 4):
            if abs(p1 * b / (p2 * a) - 1) < 0.002:
                return f"{a}:{b}"
    return ""


def _sep(a: dict, *, b: dict) -> float:
    d1, d2 = math.radians(float(a["dec"])), math.radians(float(b["dec"]))
    dra = math.radians(float(a["ra"]) - float(b["ra"]))
    c = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(dra)
    return math.degrees(math.acos(min(1.0, c))) * 3600


def _epoch_ok(a: dict, *, b: dict) -> bool:
    pa, ta, tb = float(a["koi_period"]), float(a["koi_time0bk"]), float(b["koi_time0bk"])
    phase = ((tb - ta) / pa) % 1.0
    return min(phase, 1 - phase, abs(phase - 0.5)) * pa * 24 < 2 * float(a["koi_duration"])


def main() -> None:
    """Print each unnamed neighbour KOI with any KOI parent candidate beyond 30 arcsec, then the tally."""
    cls_path, unnamed_path, cum_path = sys.argv[1:4]
    with open(unnamed_path) as fh2:
        unnamed = set(fh2.read().split())
    with open(cum_path, newline="") as fh:
        cum = [r for r in csv.DictReader(fh) if r["koi_period"] and r["ra"]]
    by_name = {r["kepoi_name"]: r for r in cum}
    found = total = 0
    with open(cls_path) as fh2:
        for line in fh2:
            if not (m := LINE.match(line)) or m[1] not in unnamed:
                continue
            total += 1
            me = by_name[m[1]]
            hits = []
            for r in cum:
                if r["kepid"] == me["kepid"] or abs(float(r["dec"]) - float(me["dec"])) > RADIUS_ARCSEC / 3600:
                    continue
                sep = _sep(me, b=r)
                ratio = _ratio(float(me["koi_period"]), p2=float(r["koi_period"]))
                if 30 < sep <= RADIUS_ARCSEC and ratio and _epoch_ok(me, b=r):
                    hits.append(f'{r["kepoi_name"]} {sep:.0f}" {ratio} {r["koi_disposition"]}')
            if hits:
                found += 1
                print(f'{m[1]} culprit {m[2]} at {m[3]}": {"; ".join(hits)}')
    print(f"unnamed neighbour KOIs {total}; with a KOI parent candidate beyond 30 arcsec {found}")


if __name__ == "__main__":
    main()
