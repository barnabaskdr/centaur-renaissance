"""Detector retune on the 30 spent development windows only: score every variant (band, statistic, site radius, span)
on development_rerun.py's saved ratio maps and rank them by flares recovered above the highest null, then by rank AUC.
Development, not a test: the pick is frozen in probe.md before any held-out row is fetched.
Usage: detector_retune.py DEV_DIR (holding blind.jsonl and maps/*.npz)"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np

PX_MM = 0.03 * np.pi / 180 * 696.0  # time_distance_egression.py's STEP_DEG times MM_PER_DEG
RADII = (5.0, 10.0, 15.0, None)  # site radius, Mm; None is the whole 36 Mm valid centre
SPANS = ((-5, 30), (0, 15), (0, 45), (-10, 60))  # frames after onset, 45 s each
BANDS = ("5-7", "3-5", "both")
STATS = ("max", "z", "top")


def labels(dev: Path) -> dict[str, str]:
    """Map each scored onset to flare or null from blind.jsonl."""
    out = {}
    with open(dev / "blind.jsonl") as fh:
        for line in fh:
            row = json.loads(line)
            for kind in ("flare", "null"):
                r = row.get(kind, {})
                if r.get("status") == "scored":
                    out[r["onset"].replace(":", "")] = kind
    return out


def score(snap: np.ndarray, pre: int, i_fl: int, radius: float | None, span: tuple[int, int], stat: str) -> float:
    """Return one window's detector value for one band's ratio maps (frames, y, x)."""
    n = snap.shape[1]
    yy, xx = np.indices((n, n)) - n / 2
    site = np.ones((n, n), bool) if radius is None else np.hypot(yy, xx) * PX_MM <= radius
    after = snap[max(i_fl + span[0], 0) : min(i_fl + span[1], len(snap))]
    if stat == "max":
        return float(after[:, site].max() / np.percentile(snap[:pre], 99.9))
    if stat == "z":
        mu, sd = snap[:pre].mean(axis=0), snap[:pre].std(axis=0) + 1e-6
        return float(((after - mu) / sd)[:, site].max())
    peak = np.sort(after[:, site].max(axis=0))[-10:].mean()  # mean of the 10 brightest site pixels' peaks
    return float(peak / np.percentile(snap[:pre], 99.9))


def main() -> None:
    """Print every variant's recovery above the null maximum and its AUC, best first."""
    dev = Path(sys.argv[1])
    lab = labels(dev)
    maps = []
    for p in sorted((dev / "maps").glob("*.npz")):
        key = p.stem.split("_", 1)[1]
        if key in lab:
            d = np.load(p)
            maps.append((lab[key], {b: d[b].astype(np.float32) for b in ("5-7", "3-5")}, int(d["pre"]), int(d["i_fl"])))
    nf = sum(k == "flare" for k, *_ in maps)
    print(f"windows {len(maps)}: flares {nf}, nulls {len(maps) - nf}")
    rows = []
    for band, stat, radius, span in itertools.product(BANDS, STATS, RADII, SPANS):
        vals = []
        for kind, m, pre, i_fl in maps:
            if band == "both":
                v = np.sqrt(
                    score(m["5-7"], pre, i_fl, radius, span, stat) * score(m["3-5"], pre, i_fl, radius, span, stat)
                )
            else:
                v = score(m[band], pre, i_fl, radius, span, stat)
            vals.append((kind, v))
        fl = np.array([v for k, v in vals if k == "flare"])
        nu = np.array([v for k, v in vals if k == "null"])
        above = int((fl > nu.max()).sum())
        auc = float((fl[:, None] > nu[None, :]).mean())
        rows.append((above, auc, band, stat, radius, span, float(nu.max())))
    rows.sort(key=lambda r: (-r[0], -r[1]))
    print(f"variants {len(rows)}; recovered above the null maximum (of {nf}), AUC, band, statistic, radius Mm, span")
    for above, auc, band, stat, radius, span, top in rows:
        print(f"{above:2d} {auc:.3f} {band:5s} {stat:4s} {radius!s:5s} {span} null_max {top:.2f}")


if __name__ == "__main__":
    main()
