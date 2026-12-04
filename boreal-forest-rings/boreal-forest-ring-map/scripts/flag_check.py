"""Lay out eo_probe.py's kept held-out flags that match no label for the author to keep or delete (post hoc, no line):
does a probe's low precision hide rings the labels missed? Flags matching a label of the ring-labels set, the 298-ring
set or the 2026-11-29 marks are left off. Writes lidar_page.py's labels JSON; run that with `blind` on it.
Usage: flag_check.py SOURCE SPLIT CANDS OUT_JSON  (SOURCE: dinov3 or aef)."""

import csv
import json
import math
import sys

import numpy as np
import yaml
from scipy.spatial import KDTree

from scripts.census import PX_M, _lonlat, _match, _views, _xy

WORK = "work/"
MARKS = ["data/airphoto/marks-small-2026-11-29.csv", "data/airphoto/marks-hunt-2026-11-29.csv"]


def _known() -> list[dict]:
    """Every ring position known today, as census.py ring dicts (m in metres, diameter_m)."""
    out = [
        {"lat": r["lat"], "lon": r["lon"], "diameter_m": r["diameter_m"]}
        for r in json.load(open("data/ring-labels.json"))
    ]
    out += [{"lat": r["lat"], "lon": r["lon"], "diameter_m": r["d"]} for r in json.load(open("data/rings-298.json"))]
    for path in MARKS:
        out += [{"lat": float(m["lat"]), "lon": float(m["lon"]), "diameter_m": float(m["diameter_m"])}
                for m in csv.DictReader(open(path))]  # fmt: skip
    for r in out:
        r["m"] = _xy(r["lat"], r["lon"])
    return out


def main(source: str, split_path: str, cands_path: str, out_path: str) -> None:
    """Write {view: {verdict, rings}} for every held-out view holding an unmatched kept flag."""
    views, sp = _views(), yaml.safe_load(open(split_path))["views"]
    t = json.load(open(WORK + f"eo_{source}_dev.json"))["threshold"]
    dets = [d for d in json.load(open(WORK + f"eo_{source}_test_scored.json")) if d["p"] >= t]
    for d in dets:
        d["m"] = _xy(*_lonlat(views[d["dot"]], d["x"], d["y"]))
    tree, dead, kept = KDTree(np.array([d["m"] for d in dets])), np.zeros(len(dets), bool), []
    for i in sorted(range(len(dets)), key=lambda i: -dets[i]["p"]):  # census.py's greedy suppression
        if not dead[i]:
            kept.append(dets[i])
            dead[tree.query_ball_point(dets[i]["m"], max(40.0, dets[i]["r"] * PX_M))] = True
    known = _known()
    ktree = KDTree(np.array([r["m"] for r in known]))
    labels: dict[str, dict] = {}
    for d in kept:
        near = ktree.query_ball_point(d["m"], 210.0)
        if any(_match(d, known[j]) or math.dist(d["m"], known[j]["m"]) < known[j]["diameter_m"] / 2 for j in near):
            continue
        labels.setdefault(d["dot"], {"verdict": "ring", "rings": []})["rings"].append([d["x"], d["y"], d["r"]])
    json.dump(labels, open(out_path, "w"))
    n = sum(len(v["rings"]) for v in labels.values())
    held_out = sum(v["test"] for v in sp.values())
    print(f"{len(kept)} kept at {t:.2f}; {n} match nothing known, in {len(labels)} of {held_out} held-out views")


if __name__ == "__main__":
    main(*sys.argv[1:5]) if len(sys.argv) == 5 else sys.exit(__doc__)
