"""Cluster extent of the 2026-11-29 sweep sites: the author's one call per 2.6 km tile on the ring-clusters page against
the 50 blind control tiles. Rule and line: probe.md's follow-ups frozen 2026-11-30 and their amendment. Run from the
probe folder: uv run python -m boreal_rings.sweeps.sweep_cluster_extent"""

import collections
import csv
import json
import math
import re

from scipy.stats import fisher_exact

from boreal_rings.labelling.ring_marking_pages import CLUSTER_M, CLUSTER_SITES, HALF_KM
from boreal_rings.ring_set.ring_control_circles import M_LAT, m_lon

R = "results"
MARKS = "data/airphoto/marks-clusters-2026-11-30.csv"
RING = ("many rings", "a few rings")


def main() -> None:
    """Test each cluster site's tiles against the blind controls."""
    names = json.load(open(f"{R}/ring-clusters/keys.json"))
    page = open(f"{R}/ring-clusters/index.html").read()
    pat = r'"key": "(t\d+)", "title": "", "rings": \[[^\]]*\], "lat": ([-\d.]+), "lon": ([-\d.]+)'
    where = {m[0]: (float(m[1]), float(m[2])) for m in re.findall(pat, page)}
    sites = json.load(open(f"{R}/sweep-lidar/shortlist.json"))
    call, drawn = {}, collections.Counter()
    for r in csv.DictReader(open(MARKS)):
        if r["verdict"] == "ring":
            drawn[r["tile"]] += 1
        else:
            call[r["tile"]] = r["verdict"]
    # frozen reading: only a tile's call counts; sensitivity: a tile left uncalled with rings drawn counts as a few
    readings = (
        ("frozen", lambda t: call.get(t) in RING),
        ("drawn rings count", lambda t: call.get(t) in RING or (t not in call and drawn[t] > 0)),
    )
    for label, hit in readings:
        ctrl = [hit(t) for t, k in names.items() if k.startswith("c")]
        print(f"\n== {label}: controls {sum(ctrl)} of {len(ctrl)} with rings")
        for site in CLUSTER_SITES:
            s = sites[int(site[1:])]
            tiles = []
            for t, k in names.items():
                if k.startswith(site):
                    lat, lon = where[t]
                    d = math.hypot((lat - s["lat"]) * M_LAT, (lon - s["lon"]) * m_lon(s["lat"]))
                    tiles.append((d, t, k, hit(t)))
            near = [h for d, _, _, h in tiles if d <= 2 * HALF_KM * 1000]
            p = fisher_exact([[sum(near), len(near) - sum(near)], [sum(ctrl), len(ctrl) - sum(ctrl)]], "greater")[1]
            far = max((d for d, _, _, h in tiles if h), default=0)
            edge = "open" if far + HALF_KM * 1000 >= CLUSTER_M else "closed"
            n_hit = sum(h for *_, h in tiles)
            verdict = "pass" if p < 0.01 else "fail"
            print(f"{site} ({s['lat']:.3f}, {s['lon']:.3f}): {n_hit} of {len(tiles)} tiles with rings;", end="")
            print(
                f" within 2.6 km {sum(near)} of {len(near)}, Fisher P {p:.2g} ({verdict}); farthest {far / 1000:.1f} km ({edge})"
            )
            print(
                "   ",
                sorted((round(d / 1000, 1), k, call.get(t, "-"), drawn[t]) for d, t, k, h in tiles if h or drawn[t]),
            )
        marked = [
            t
            for t, k in names.items()
            if k.startswith("c") and (call.get(t) not in (None, "no ring visible") or drawn[t])
        ]
        print("controls with any mark:", [(names[t], call.get(t), drawn[t]) for t in marked])


if __name__ == "__main__":
    main()
