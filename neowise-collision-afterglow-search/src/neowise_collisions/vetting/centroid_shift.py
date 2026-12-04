"""The centroid test fixed in probe.md on 2026-11-14 before its data is read: does a survivor's NEOWISE position shift
during its infrared episode, and toward a CatWISE neighbour, as a blended neighbour's change would make it?
Usage: centroid_shift.py VET_DIR SOURCE_ID...   (reads VET_DIR's flagged_irsa shards; prints one block per star)"""

import csv
import io
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import httpx
import numpy as np
from probe_common.containers import members

from neowise_collisions.vetting.light_curve_review import _query, ok, visits
from neowise_collisions.vetting.optical_dimming import EDGE_D, _episode
from neowise_collisions.vetting.single_candidate_vetting import _irsa

GAP_D, MIN_EXP = 30.0, 3  # a visit: exposures closer than 30 days; at least 3 of them
Z_MOVE, MIN_SHIFT = 3.0, 0.1  # significance, arcsec
NEIGH_AS, SELF_AS, TOWARD_DEG = 12.0, 1.5, 30.0  # arcsec, arcsec (the counterpart), degrees
GAIA_EPOCH = 57388.5  # MJD of 2016.0, the Gaia DR3 reference epoch


def _visits(rs: list[dict], *, ra: float, dec: float, pm: tuple[float, float]) -> list[tuple[float, float, float]]:
    rs = sorted(rs, key=lambda r: float(r["mjd"]))
    groups: list[list[dict]] = []
    for r in rs:
        if groups and float(r["mjd"]) - float(groups[-1][-1]["mjd"]) <= GAP_D:
            groups[-1].append(r)
        else:
            groups.append([r])
    out = []
    for g in groups:
        if len(g) < MIN_EXP:
            continue
        t = np.array([float(r["mjd"]) for r in g])
        yr = (t - GAIA_EPOCH) / 365.25
        dx = (np.array([float(r["ra"]) for r in g]) - ra) * np.cos(np.radians(dec)) * 3600 - pm[0] * yr / 1000
        dy = (np.array([float(r["dec"]) for r in g]) - dec) * 3600 - pm[1] * yr / 1000
        out.append((float(np.median(t)), float(np.median(dx)), float(np.median(dy))))
    return out


def _mad(x: list[float]) -> float:
    return 1.4826 * float(st.median(abs(v - st.median(x)) for v in x))


def _star(client: httpx.Client, *, sid: str, rows: list[dict]) -> None:
    lo, hi = _episode(visits(rows))
    g = _query(f"SELECT ra, dec, pmra, pmdec FROM gaiadr3.gaia_source WHERE source_id = {sid}")[0]
    ra, dec = float(g["ra"]), float(g["dec"])
    pm = (float(g["pmra"] or 0), float(g["pmdec"] or 0))
    V = _visits(rows, ra=ra, dec=dec, pm=pm)
    inn = [v for v in V if lo - EDGE_D <= v[0] <= hi + EDGE_D]
    out = [v for v in V if v[0] < lo - 2 * EDGE_D or v[0] > hi + 2 * EDGE_D]
    print(
        f"{sid}: episode MJD {lo:.0f}-{hi:.0f}; visits {len(inn)} in, {len(out)} out; pm {pm[0]:.1f} {pm[1]:.1f} mas/yr"
    )
    for v in V:
        tag = "in " if v in inn else "out" if v in out else "edge"
        print(f'  MJD {v[0]:.0f} {tag}: dx {v[1]:+.3f}" dy {v[2]:+.3f}"')
    if len(inn) < 2 or len(out) < 2:
        print("Centroid: untested (fewer than 2 visits in or out of the episode)")
        return
    shift = np.array([st.median(v[i] for v in inn) - st.median(v[i] for v in out) for i in (1, 2)])
    k = (1 / len(inn) + 1 / len(out)) ** 0.5
    sig = np.array([max(_mad([v[i] for v in out]), 0.01) * k for i in (1, 2)])
    z, size = float(np.hypot(*(shift / sig))), float(np.hypot(*shift))
    pa = float(np.degrees(np.arctan2(shift[0], shift[1]))) % 360  # east of north
    print(f'Shift {size:.3f}" at PA {pa:.0f}°, z {z:.1f} (sigma {sig[0]:.3f}", {sig[1]:.3f}")')
    cone = f"CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {NEIGH_AS / 3600}))=1"
    toward = []
    for r in _irsa(client, q=f"SELECT source_name, ra, dec, w2mpro FROM catwise_2020 WHERE {cone}"):
        nx, ny = (float(r["ra"]) - ra) * np.cos(np.radians(dec)) * 3600, (float(r["dec"]) - dec) * 3600
        if np.hypot(nx, ny) < SELF_AS:
            continue
        npa = float(np.degrees(np.arctan2(nx, ny))) % 360
        off = abs((npa - pa + 180) % 360 - 180)
        print(
            f'  CatWISE {r["source_name"]}: W2 {r["w2mpro"]} at {np.hypot(nx, ny):.1f}" PA {npa:.0f}° ({off:.0f}° off)'
        )
        if off <= TOWARD_DEG:
            toward.append(r["source_name"])
    moves = z >= Z_MOVE and size >= MIN_SHIFT
    call = ("steady" if not moves else f"blend: moves toward {', '.join(toward)}" if toward
            else "moves, toward no CatWISE neighbour")  # fmt: skip
    print(f"Centroid: {call}")


def main() -> None:
    """Run the frozen centroid test on each named survivor."""
    vet, sids = Path(sys.argv[1]), set(sys.argv[2:])
    by: dict[str, list[dict]] = defaultdict(list)
    for _, blob in members(vet / "flagged_irsa", "flagged_*.csv"):
        for r in csv.DictReader(io.StringIO(blob.decode())):
            if r["sid"] in sids and ok(r):
                by[r["sid"]].append(r)
    with httpx.Client(timeout=300) as client:
        for sid in sys.argv[2:]:
            _star(client, sid=sid, rows=by[sid])
            print()


if __name__ == "__main__":
    main()
