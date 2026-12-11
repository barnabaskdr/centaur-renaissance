"""The 298 labelled rings of the ring-field page and their seeded control circles, shared by annular_trough_profiles.py,
ecoforest_stands.py and soil_till_geochemistry.py. Rule: probe.md's freeze of 2026-11-24 (rim trough, stand map,
geochemistry)."""

import json
import math
import random

SEED, PER_RING = 20261127, 10
NEAR_M, FAR_M = 600.0, 1500.0  # control centre distance from its ring's centre
CLEAR = 1.2  # a control keeps CLEAR × (its radius + a ring's radius) from every labelled ring centre
M_LAT = 111_200.0


def m_lon(lat: float) -> float:
    """Return metres per degree of longitude at a latitude."""
    return M_LAT * math.cos(math.radians(lat))


def dist_m(a: dict, *, b: dict) -> float:
    """Return the distance in metres between two lat/lon points."""
    return math.hypot((a["lat"] - b["lat"]) * M_LAT, (a["lon"] - b["lon"]) * m_lon(a["lat"]))


def rings() -> list[dict]:
    """The 298 rings (lat, lon, d in metres, labelling view), built by ring_set_merge.py."""
    return json.load(open("data/rings-298.json"))


def controls(rs: list[dict]) -> list[dict]:
    """PER_RING circles per ring, each with the ring's diameter, placed at a seeded bearing and distance."""
    rng, out = random.Random(SEED), []
    for i, r in enumerate(rs):
        got = 0
        while got < PER_RING:
            b, d = rng.uniform(0, 2 * math.pi), rng.uniform(NEAR_M, FAR_M)
            c = {"lat": r["lat"] + d * math.cos(b) / M_LAT, "lon": r["lon"] + d * math.sin(b) / m_lon(r["lat"]),
                 "d": r["d"], "ring": i}  # fmt: skip
            if all(dist_m(c, b=o) > CLEAR * (c["d"] + o["d"]) / 2 for o in rs):
                out.append(c)
                got += 1
    return out
