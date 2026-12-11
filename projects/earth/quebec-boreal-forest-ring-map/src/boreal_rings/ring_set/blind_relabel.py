"""Blind repeat labelling of the ring map: 40 labelled Quebec views holding a ring, 40 empty dot, random or dense views
and 20 ring-blind views, shuffled as rl000-rl099 with no rings or coordinates shown; `score` compares the new rings
with data/ring-confirm-all.csv. Rule: probe.md's relabel freeze of 2026-11-30. Run from the probe folder:
uv run python -m boreal_rings.ring_set.blind_relabel [score CSV | outside]"""

import csv
import json
import math
import shutil
import subprocess
import sys

import numpy as np

from boreal_rings.ring_set.ring_control_circles import M_LAT, m_lon

N_EACH, N_BLIND, SEED, HIT_R = 40, 20, 20261130, 0.5  # a new ring matches an old one within 0.5 radii
VIEWS, OUT = "data/new-views-relabel.json", "data/lidar-review-relabel"
SECOND = "data/lidar-review-second"  # the outside labeller's copy of the same views


def build() -> None:
    """Build the shuffled blind relabelling views and their page."""
    allrows = list(csv.DictReader(open("data/covariates.csv")))
    rows = [r for r in allrows if r["type"] != "strata"]
    blind = [r for r in allrows if r["type"] == "strata"]
    rng = np.random.default_rng(SEED)
    ring = [r for r in rows if int(r["rings"]) > 0]
    empty = [r for r in rows if int(r["rings"]) == 0]
    picks = [ring[i] for i in rng.choice(len(ring), N_EACH, replace=False)]
    picks += [empty[i] for i in rng.choice(len(empty), N_EACH, replace=False)]
    picks += [blind[i] for i in rng.choice(len(blind), N_BLIND, replace=False)]
    rng.shuffle(picks)
    views = []
    for n, r in enumerate(picks):
        name = f"rl{n:03d}"
        for d in ("data/lidar", "data/lidar-h"):
            shutil.copyfile(f"{d}/{r['view']}.png", f"{d}/{name}.png")
        views.append(
            {"view": name, "lat": float(r["lat"]), "lon": float(r["lon"]), "source": r["view"], "type": r["type"]}
        )
    json.dump(views, open(VIEWS, "w"))
    json.dump({v["view"]: {"verdict": "none", "rings": []} for v in views}, open(f"{VIEWS}.labels", "w"))
    cmd = [
        sys.executable,
        "-m",
        "boreal_rings.labelling.lidar_confirm_page",
        f"{VIEWS}.labels",
        OUT,
        "blind",
        "csv=ring-relabel",
    ]
    subprocess.run(cmd, check=True)


def outside() -> None:
    """Build the same blind views as a page for a second, outside labeller, exported as ring-second-labeller.csv."""
    cmd = [sys.executable, "-m", "boreal_rings.labelling.lidar_confirm_page", f"{VIEWS}.labels", SECOND, "outside"]
    subprocess.run([*cmd, "csv=ring-second-labeller"], check=True)


def score(path: str) -> None:
    """Compare the relabelled rings with the original labels."""
    views = {v["view"]: v for v in json.load(open(VIEWS))}
    old: dict[str, list] = {}
    for r in csv.DictReader(open("data/ring-confirm-all.csv")):
        if r["verdict"] == "ring":
            old.setdefault(r["dot"], []).append((float(r["lat"]), float(r["lon"]), float(r["diameter_m"])))
    new: dict[str, list] = {}
    for r in csv.DictReader(open(path)):
        if r["verdict"] == "ring" and r["dot"] in views:
            new.setdefault(r["dot"], []).append((float(r["lat"]), float(r["lon"]), float(r["diameter_m"])))

    def near(a: tuple, b: tuple) -> bool:
        d = math.hypot((a[0] - b[0]) * M_LAT, (a[1] - b[1]) * m_lon(a[0]))
        return d <= HIT_R * b[2] / 2

    found = sum(any(near(n, o) for n in new.get(q, [])) for q, v in views.items() for o in old.get(v["source"], []))
    total_old = sum(len(old.get(v["source"], [])) for v in views.values())
    kept = sum(any(near(n, o) for o in old.get(views[q]["source"], [])) for q, ns in new.items() for n in ns)
    total_new = sum(len(ns) for ns in new.values())
    empty = [q for q, v in views.items() if not old.get(v["source"])]
    print(f"old rings re-found: {found} of {total_old} ({found / max(total_old, 1):.2f})")
    print(f"new rings matching an old one: {kept} of {total_new} ({kept / max(total_new, 1):.2f})")
    for kind in ("strata", "other"):
        qs = [q for q in empty if (views[q]["type"] == "strata") == (kind == "strata")]
        print(f"empty {kind} views given a ring: {sum(bool(new.get(q)) for q in qs)} of {len(qs)}")


if __name__ == "__main__":
    {"score": lambda: score(sys.argv[2]), "outside": outside}.get(sys.argv[1] if sys.argv[1:] else "", build)()
