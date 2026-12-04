"""Does the soil or till over a ring differ in chemistry from the same survey's samples off the rings? SIGÉOM's
secondary-environment samples (Echantillon sediment.csv, downloaded 2026-11-24), soil (codes 40–49) and till fine
fraction (60–68), against the 298 labelled rings. Rule and line: probe.md's freeze of 2026-11-24.
Run from the probe folder: uv run python -m boreal_rings.cause_tests.soil_till_geochemistry"""

import csv

import numpy as np
from scipy.stats import mannwhitneyu, rankdata

from boreal_rings.ring_set.ring_control_circles import M_LAT, m_lon, rings

SRC = "data/sigeom-geochem/Echantillon sediment.csv"
BOX = (-80.0, 49.0, -77.4, 50.2)
ON_R, OFF_R, NEAR_M = 1.3, 3.0, 5000.0  # on: within 1.3 R; background: beyond 3 R of all rings, within 5 km of one
ELEMENTS = ["FE", "MN", "AS_O", "ZN", "CU", "NI", "CO", "PH"]
MIN_ON, MIN_BG, ALPHA = 10, 5, 0.05
OUT = "data/geochem.csv"


def _medium(code: str) -> str | None:
    c = int(code) if code.isdigit() else -1
    return "soil" if 40 <= c <= 49 else "till" if 60 <= c <= 68 else None


# 0 is not analysed; a negative value is below a detection limit of its magnitude, taken as half of it.
def _value(s: str) -> float | None:
    try:
        v = float(s)
    except ValueError:
        return None
    return None if v == 0 else (-v / 2 if v < 0 else v)


def _holm(ps: list[float]) -> list[float]:
    order, m, out, run = np.argsort(ps), len(ps), [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i]))
        out[i] = run
    return out


def main() -> None:
    """Class every sample on, off or neither, rank each element within its survey and medium, print the tests."""
    rs = rings()
    la, lo, rad = (np.array([r[k] for r in rs], float) for k in ("lat", "lon", "d"))
    rad = rad / 2
    samples = []
    with open(SRC, encoding="latin-1", newline="") as f:
        for row in csv.DictReader(f):
            x, y = float(row["Coord_X"] or "nan"), float(row["Coord_Y"] or "nan")
            if not (BOX[0] <= x <= BOX[2] and BOX[1] <= y <= BOX[3]) or (med := _medium(row["CODE_ECHN"])) is None:
                continue
            d = np.hypot((la - y) * M_LAT, (lo - x) * m_lon(y))
            cls = "on" if np.any(d < ON_R * rad) else "bg" if np.all(d > OFF_R * rad) and d.min() < NEAR_M else None
            if cls:
                samples.append({"cls": cls, "group": (row["NUMR_RAPR1"], med), "id": row["NUMR_ECHN"], "lat": y, "lon": x,
                                **{e: _value(row[e]) for e in ELEMENTS}})  # fmt: skip
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, ["cls", "group", "id", "lat", "lon", *ELEMENTS])
        w.writeheader()
        w.writerows(samples)
    on_groups = {s["group"] for s in samples if s["cls"] == "on"}
    print(f"samples on rings {sum(s['cls'] == 'on' for s in samples)}, background {sum(s['cls'] == 'bg' for s in samples)};"
          f" surveys with an on-ring sample {sorted(map(str, on_groups))}")  # fmt: skip
    tested, ps = [], []
    for e in ELEMENTS:
        on, bg = [], []
        for g in on_groups:
            vs = [(s["cls"], s[e]) for s in samples if s["group"] == g and s[e] is not None]
            if sum(c == "bg" for c, _ in vs) < MIN_BG or not any(c == "on" for c, _ in vs):
                continue
            pct = rankdata([v for _, v in vs]) / len(vs)
            on += [p for (c, _), p in zip(vs, pct, strict=True) if c == "on"]
            bg += [p for (c, _), p in zip(vs, pct, strict=True) if c == "bg"]
        if len(on) < MIN_ON:
            print(f"{e}: {len(on)} on-ring samples with a background, under {MIN_ON}: not tested")
            continue
        _, p = mannwhitneyu(on, bg, alternative="two-sided")
        tested.append(
            f"{e}: on-ring {len(on)}, background {len(bg)}, median percentile {np.median(on):.2f} vs {np.median(bg):.2f}, P {p:.2g}"
        )
        ps.append(p)
    for line, ph in zip(tested, _holm(ps) if ps else [], strict=True):
        print(f"{line}, Holm {ph:.2g}{'  DIFFERS' if ph < ALPHA else ''}")


if __name__ == "__main__":
    main()
