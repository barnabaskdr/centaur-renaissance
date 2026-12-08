"""Check each Dutch flag in out/flag_vetting.csv against Rijkswaterstaat's national InSAR, per track: the vertical
rate of points near the monument minus the ring's, from dl/rws/ (rws_insar_fetch.py). Writes out/rws_insar.csv and
prints the frozen test's sign control and verdict (probe.md, arm C, freeze of 2026-12-07). Run from the probe folder."""

from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import KDTree
from scipy.stats import spearmanr

from heritage_subsidence.flag_vetting import LINES, NEIGHBOUR_SHARE
from heritage_subsidence.hungary_relative_ranking import INNER_M, OUTER_M
from heritage_subsidence.validation.nap_levelling_test import MIN_STEADY, PASS_SHARE, _rates
from heritage_subsidence.validation.rws_insar_fetch import OUT, TRACKS

CORE_M, WIDE_M = 100, 150  # points this close stand for the monument; WIDE_M is the declared secondary
MIN_RING = 30  # ring points per track
BENCH_M, MIN_RHO = 50, 0.2  # sign control: InSAR points this close to a NAP benchmark; rank correlation it must beat


def _control(*, tracks: dict[str, pd.DataFrame]) -> float:
    b = _rates()
    pts = pd.concat(tracks.values(), ignore_index=True)
    up = pts["up"].to_numpy()
    hits = KDTree(pts[["x_rd", "y_rd"]].to_numpy()).query_ball_point(b[["x_rd", "y_rd"]].to_numpy(), r=BENCH_M)
    ins = [np.median(up[h]) if h else np.nan for h in hits]
    ok = ~np.isnan(ins)
    rho = spearmanr(b["rate_mm_yr"][ok], np.asarray(ins)[ok]).statistic
    print(f"sign control: {ok.sum()} benchmarks with InSAR within {BENCH_M} m, Spearman {rho:.2f} (need > {MIN_RHO})")
    return rho


def main() -> None:
    """Write out/rws_insar.csv and print the verdict."""
    f = pd.read_csv("out/flag_vetting.csv").query("country == 'nl'").reset_index(drop=True)
    f["x"], f["y"] = Transformer.from_crs(4326, 28992, always_xy=True).transform(
        f["lon"].to_numpy(), f["lat"].to_numpy()
    )
    tracks = {t: pd.read_parquet(OUT / f"{t}.parquet") for t in TRACKS if (OUT / f"{t}.parquet").exists()}
    if len(tracks) < len(TRACKS):
        raise SystemExit(f"only {len(tracks)} of {len(TRACKS)} tracks fetched")
    for d in tracks.values():
        d["up"] = d["vel_los_1"] / d["los_u"]
    rho = _control(tracks=tracks)
    line = NEIGHBOUR_SHARE * LINES["nl"]
    out = []
    for r in f.to_dict("records"):
        row = {"register": r["register"], "name": r["name"], "place": r["place"], "verdict": r["verdict"],
               "egms_rel_mm_yr": r["rel_mm_yr"]}  # fmt: skip
        for tag, reach in (("core", CORE_M), ("wide", WIDE_M)):
            used, agree = set(), True
            for t, d in tracks.items():
                dist = np.hypot(d["x_rd"] - r["x"], d["y_rd"] - r["y"])
                near, ring = d.loc[dist <= reach, "up"], d.loc[(dist >= INNER_M) & (dist <= OUTER_M), "up"]
                if len(near) and len(ring) >= MIN_RING:
                    rel = near.median() - ring.median()
                    row[f"{tag}_{t[:9]}_mm_yr"] = rel
                    used.add(t[:3])
                    agree &= bool(rel <= line)
            covered = used == {"ASC", "DSC"}
            row[f"{tag}_confirmed"] = agree if covered else None
        out.append(row)
    o = pd.DataFrame(out)
    Path("out").mkdir(exist_ok=True)
    o.to_csv("out/rws_insar.csv", index=False, float_format="%.2f")
    for tag in ("core", "wide"):
        has = o[o[f"{tag}_confirmed"].notna()]
        for v in ("STEADY", "DROP"):
            s = has[has["verdict"] == v]
            print(f"{tag} {v}: {int(s[f'{tag}_confirmed'].sum())} confirmed of {len(s)} covered on both geometries")
    s = o[(o["verdict"] == "STEADY") & o["core_confirmed"].notna()]
    if not rho > MIN_RHO:
        print("verdict: VOID (sign control failed)")
    elif len(s) < MIN_STEADY:
        print(f"verdict: INCONCLUSIVE ({len(s)} STEADY flags covered, need {MIN_STEADY})")
    else:
        share = s["core_confirmed"].astype(bool).mean()
        print(
            f"verdict: {'PASS' if share >= PASS_SHARE else 'FAIL'} ({share:.2f} of STEADY confirmed, line {PASS_SHARE:.2f})"
        )


if __name__ == "__main__":
    main()
