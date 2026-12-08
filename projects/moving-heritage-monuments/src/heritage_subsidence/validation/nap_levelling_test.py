"""Check each Dutch flag in out/flag_vetting.csv against NAP levelling: the rate of benchmarks near the monument minus
the median rate of benchmarks 1-3 km around it, from dl/nap/ (nap_levelling_fetch.py). Writes out/nap_levelling.csv
and prints the frozen test's verdict (probe.md, freeze of 2026-12-07). Run from the probe folder; no arguments."""

import numpy as np
import pandas as pd
from pyproj import Transformer

from heritage_subsidence.flag_vetting import LINES, NEIGHBOUR_SHARE
from heritage_subsidence.hungary_relative_ranking import INNER_M, OUTER_M

SINCE = "2005-01-01"  # levellings counted from this date
MIN_SPAN_YR = 5  # first to last counted levelling
CORE_M, WIDE_M = 150, 300  # benchmarks this close stand for the monument; WIDE_M is the declared secondary
MIN_RING = 3  # ring benchmarks with a rate
MIN_STEADY = 5  # STEADY flags with a core benchmark, below which the test is inconclusive
PASS_SHARE = 2 / 3  # of STEADY flags with a core benchmark, confirmed


def _rates() -> pd.DataFrame:
    h = pd.read_csv("dl/nap/heights.csv", dtype={"puntnummer": str})
    h["t"] = pd.to_datetime(h["projectdatum"], utc=True)
    h = h[h["t"] >= pd.Timestamp(SINCE, tz="UTC")].dropna(subset=["hoogte"])
    rows = []
    for pid, g in h.groupby("puntnummer"):
        yr = (g["t"] - g["t"].min()).dt.days.to_numpy() / 365.25
        if len(g) >= 2 and yr.max() >= MIN_SPAN_YR:
            rows.append({"puntnummer": pid, "rate_mm_yr": 1000 * np.polyfit(yr, g["hoogte"].to_numpy(), 1)[0]})
    pts = pd.read_csv("dl/nap/points.csv", dtype={"puntnummer": str})
    return pd.DataFrame(rows).merge(pts[["puntnummer", "x_rd", "y_rd"]], on="puntnummer")


def main() -> None:
    """Write out/nap_levelling.csv and print the verdict."""
    f = pd.read_csv("out/flag_vetting.csv").query("country == 'nl'").reset_index(drop=True)
    f["x"], f["y"] = Transformer.from_crs(4326, 28992, always_xy=True).transform(
        f["lon"].to_numpy(), f["lat"].to_numpy()
    )
    b = _rates()
    out = []
    for r in f.to_dict("records"):
        d = np.hypot(b["x_rd"] - r["x"], b["y_rd"] - r["y"])
        ring = b.loc[(d >= INNER_M) & (d <= OUTER_M), "rate_mm_yr"]
        row = {"register": r["register"], "name": r["name"], "place": r["place"], "verdict": r["verdict"],
               "egms_rel_mm_yr": r["rel_mm_yr"], "ring_n": len(ring)}  # fmt: skip
        for tag, reach in (("core", CORE_M), ("wide", WIDE_M)):
            near = b.loc[d <= reach]
            ok = len(near) > 0 and len(ring) >= MIN_RING
            rel = near["rate_mm_yr"].median() - ring.median() if ok else np.nan
            row |= {f"{tag}_n": len(near), f"{tag}_dist_m": d[d <= reach].min() if len(near) else np.nan,
                    f"{tag}_rel_mm_yr": rel,
                    f"{tag}_confirmed": bool(ok and rel <= NEIGHBOUR_SHARE * LINES["nl"]) if ok else None}  # fmt: skip
        out.append(row)
    o = pd.DataFrame(out)
    o.to_csv("out/nap_levelling.csv", index=False, float_format="%.2f")
    for tag in ("core", "wide"):
        has = o[o[f"{tag}_confirmed"].notna()]
        for v in ("STEADY", "DROP"):
            s = has[has["verdict"] == v]
            print(f"{tag} {v}: {int(s[f'{tag}_confirmed'].sum())} confirmed of {len(s)} with levelling")
    s = o[(o["verdict"] == "STEADY") & o["core_confirmed"].notna()]
    if len(s) < MIN_STEADY:
        print(f"verdict: INCONCLUSIVE ({len(s)} STEADY flags with a core benchmark, need {MIN_STEADY})")
    else:
        share = s["core_confirmed"].mean()
        print(
            f"verdict: {'PASS' if share >= PASS_SHARE else 'FAIL'} ({share:.2f} of STEADY confirmed, line {PASS_SHARE:.2f})"
        )


if __name__ == "__main__":
    main()
