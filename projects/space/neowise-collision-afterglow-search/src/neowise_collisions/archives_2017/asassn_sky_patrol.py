"""Read ASAS-SN Sky Patrol V3 photometry of 6733428488637673984 through 2017 (exploratory): OUT_DIR caches the CSV.

V3 recalibrated every light curve and forces photometry on each image, so a star too faint to detect still gets a
flux. Per camera: the pre-dip level, when the star leaves and regains it, and the stacked flux while it is gone.
"""

import csv
import statistics as st
import sys
from pathlib import Path

import httpx

SOURCE = 6733428488637673984
URL = f"https://asassn-v3.ifa.hawaii.edu/v3/stars/Gaia%20DR3%20{SOURCE}/lc"
JD_MJD = 2400000.5
PRE = (57700.0, 57830.0)  # the season before Gaia's first dim transit sets each camera's level
SPAN = (57700.0, 58000.0)
NORMAL = 0.8  # a point at 80% of its camera's level or more counts as the star at normal brightness
DEEP = (57845.0, 57915.0)  # inside every camera's dip edges, so ingress and egress points stay out of the stack
V2_POINTS = (57839.315, 57843.309)  # the retired V2 client's two points read as normal on 2026-11-14


def _fetch(cache: Path) -> list[dict]:
    if not cache.exists():
        r = httpx.get(URL, params={"format": "csv", "exclude_quality": "0"}, timeout=180)
        r.raise_for_status()
        cache.write_text(r.text)
    lines = [x for x in cache.read_text().splitlines() if not x.startswith("#")]
    rows = list(csv.DictReader(lines))
    if not rows or not {"bjd", "flux", "flux_err", "detected", "camera", "band"} <= rows[0].keys():
        raise ValueError(f"{cache}: not a Sky Patrol V3 light curve")
    return rows


def main() -> None:
    """Print each camera's level, its dip edges and the stacked in-dip flux."""
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rows = _fetch(cache=out / f"asassn_v3_{SOURCE}.csv")
    pts = [(float(r["bjd"]) - JD_MJD, r["band"], r["camera"], float(r["flux"]), float(r["flux_err"]), r["detected"] == "1")
           for r in rows]  # fmt: skip
    pts = sorted(p for p in pts if SPAN[0] < p[0] < SPAN[1])
    print(f"Sky Patrol V3, {len(rows)} points in all, {len(pts)} in MJD {SPAN[0]:.0f}-{SPAN[1]:.0f}")
    for band, cam in sorted({(p[1], p[2]) for p in pts}):
        c = [p for p in pts if p[1] == band and p[2] == cam]
        pre = [p[3] for p in c if PRE[0] < p[0] < PRE[1] and p[5]]
        if len(pre) < 5:
            print(f"{band} {cam}: {len(pre)} pre-dip detections, skipped")
            continue
        level = st.median(pre)
        low = [p for p in c if p[3] < NORMAL * level and p[0] > PRE[1] - 30]
        if not low:
            print(f"{band} {cam}: level {level:.2f} mJy ({len(pre)} points), never below {NORMAL:.0%}")
            continue
        start, end = low[0][0], low[-1][0]
        before = max((p[0] for p in c if p[0] < start and p[3] >= NORMAL * level), default=float("nan"))
        after = min((p[0] for p in c if p[0] > end and p[3] >= NORMAL * level), default=float("nan"))
        gone = [p for p in c if start <= p[0] <= end]
        deep = [p[3] for p in c if DEEP[0] <= p[0] <= DEEP[1]]
        mean, err = st.fmean(deep), st.stdev(deep) / len(deep) ** 0.5
        print(f"{band} {cam}: level {level:.2f} mJy ({len(pre)} points); last normal MJD {before:.2f}, "
              f"below {NORMAL:.0%} from {start:.2f} to {end:.2f} ({len(gone)} points, {sum(p[5] for p in gone)} "
              f"detected), normal again {after:.2f}; MJD {DEEP[0]:.0f}-{DEEP[1]:.0f} stacked flux "
              f"{mean / level:+.4f} ± {err / level:.4f} of level ({len(deep)} points)")  # fmt: skip
    for t in V2_POINTS:
        near = [p for p in pts if abs(p[0] - t) < 0.1]
        for p in near:
            print(f"  V2's MJD {t}: V3 has {p[1]} {p[2]} at {p[0]:.3f}, flux {p[3]:.2f} ± {p[4]:.2f}, detected {p[5]}")
        if not near:
            print(f"  V2's MJD {t}: no V3 point within 0.1 d")


if __name__ == "__main__":
    main()
