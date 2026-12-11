"""Compare the catalogue's culprits with the companions Furlan et al. (2017) resolved around KOI hosts by imaging.
Descriptive only: no culprit is kept or dropped on it. Prints, per catalogue group, how many hosts were imaged, how many
culprits within the imaging reach (4 arcsec) have a reported companion at their position, and how many hosts carry
another companion within 1 arcsec. Usage: furlan_imaging_companions.py T2 T8 GAIA CAT
"""

import csv
import math
import sys

FLAGS = ("flag_leak", "flag_off_ephemeris", "flag_contradicted")
REACH = 4.0  # Furlan table 8's largest separation
CLOSE = 1.0  # a companion this near the host sits inside one Kepler pixel's core with it
SEP_TOL, PA_TOL = 0.2, 10.0  # floors on 3-sigma match windows, arcsec and degrees


def _rows(path: str) -> list[list[str]]:
    with open(path) as fh:
        lines = [ln.rstrip("\n").split("\t") for ln in fh if ln.strip() and not ln.startswith("#")]
    return [p for p in lines[3:] if p[0].strip().isdigit()]


def _offset(*, host: tuple[float, float], star: tuple[float, float]) -> tuple[float, float]:
    dra = (star[0] - host[0]) * math.cos(math.radians(host[1])) * 3600
    ddec = (star[1] - host[1]) * 3600
    return math.hypot(dra, ddec), math.degrees(math.atan2(dra, ddec)) % 360


def _pa_gap(*, a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


def main() -> None:
    """Print the tallies and each culprit within reach of an imaged host."""
    imaged = {int(p[0]) for p in _rows(sys.argv[1])}
    comps: dict[int, list[tuple[float, float, float, float]]] = {}
    for p in _rows(sys.argv[2]):
        comps.setdefault(int(p[0]), []).append(
            (float(p[4]), float(p[5] or 0), float(p[6]) if p[6].strip() else math.nan, float(p[7] or 0))
        )
    with open(sys.argv[3], newline="") as fh:
        pos = {r["source_id"]: (float(r["ra"]), float(r["dec"])) for r in csv.DictReader(fh)}
    hosts = {}
    with open("out/census_all.jsonl") as fh:
        for line in fh:
            if '"dist": 0.0' in line:
                koi = line.split('"koi": "')[1].split('"')[0]
                hosts[koi] = line.split('"dist": 0.0')[0].rsplit('"gaia": "Gaia DR3 ', 1)[1].split('"')[0]
    with open(sys.argv[4], newline="") as fh:
        rows = list(csv.DictReader(fh))
    kept = [r for r in rows if all(r[f] in ("", "0") for f in FLAGS)]
    for name, group in (("catalogue", rows), ("unflagged", kept)):
        tally = dict.fromkeys(("imaged", "reach", "match", "flip", "other_only", "none", "close_other"), 0)
        for r in group:
            koi = int(r["koi"][1:6])
            if koi not in imaged:
                continue
            tally["imaged"] += 1
            sep, pa = _offset(host=pos[hosts[r["koi"]]], star=pos[r["gaia_dr3"]])
            near = comps.get(koi, [])
            close = [c for c in near if c[0] <= CLOSE and abs(c[0] - sep) > max(3 * c[1], SEP_TOL)]
            tally["close_other"] += bool(close)
            if close and name == "unflagged":
                print(f'  {r["koi"]} host companion within {CLOSE:.0f}": ' + "; ".join(f'{c[0]:.2f}"' for c in close))
            if sep > REACH:
                continue
            tally["reach"] += 1
            on_sep = [c for c in near if abs(c[0] - sep) <= max(3 * c[1], SEP_TOL)]
            hit = [c for c in on_sep if math.isnan(c[2]) or _pa_gap(a=c[2], b=pa) <= max(3 * c[3], PA_TOL)]
            flip = [c for c in on_sep if not math.isnan(c[2]) and _pa_gap(a=c[2] + 180, b=pa) <= max(3 * c[3], PA_TOL)]
            kind = "match" if hit else "flip" if flip else "other_only" if near else "none"
            tally[kind] += 1
            if name == "unflagged":
                listed = "; ".join(f'{c[0]:.2f}" PA {c[2]:.0f}' for c in near) or "none"
                print(f'  {r["koi"]} culprit {sep:.2f}" PA {pa:.0f} -> {kind}; Furlan companions: {listed}')
        print(
            f'{name} {len(group)}: host imaged {tally["imaged"]}; culprit within {REACH:.0f}" of an imaged host '
            f"{tally['reach']}: companion at its position {tally['match']}, at it with PA flipped 180 {tally['flip']}, "
            f"companions elsewhere only {tally['other_only']}, none reported {tally['none']}; imaged hosts with "
            f'another companion within {CLOSE:.0f}" {tally["close_other"]}'
        )


if __name__ == "__main__":
    main()
