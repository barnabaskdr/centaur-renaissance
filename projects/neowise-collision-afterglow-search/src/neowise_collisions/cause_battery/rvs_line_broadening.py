"""Run the frozen F1 v sin i test (cause.md "Follow-up tests"): Gaia DR4 RVS epoch line broadening against controls.

Controls match G4's (G_RVS within 0.5 mag, Teff within 300 K, same region file); epochs inside the 2017 eclipse are
dropped, as are epochs flagged invalid. Args: STAR_DIR REGION_DIR [--controls-only]"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SID = 6733428488637673984
ECLIPSE = (2628.0, 2738.0)  # Gaia time (days from J2010), MJD 57825–57935
MIN_EPOCHS = 5
V_EQ = 33.0  # km/s, 2π R / P at R 1.2 R☉ and P 1.854 d
SINI_LOW = 0.3
FAST_PCT = 99.0
MIN_CONTROLS = 20
EPOCH_COLS = ["source_id", "vbroad", "vbroad_validity_flag", "obs_time_rv"]
GS_COLS = ["source_id", "grvs_mag", "teff", "vbroad", "vbroad_error", "vbroad_origin", "vbroad_invalid_reason"]


def _stats(df: pd.DataFrame) -> pd.DataFrame:
    df = df[
        df.vbroad_validity_flag & df.vbroad.notna() & ((df.obs_time_rv < ECLIPSE[0]) | (df.obs_time_rv > ECLIPSE[1]))
    ]
    g = df.groupby("source_id").vbroad
    out = pd.DataFrame({"n": g.size(), "med": g.median(), "mad": g.apply(lambda v: np.median(np.abs(v - v.median())))})
    out["err"] = 1.253 * 1.4826 * out.mad / np.sqrt(out.n)
    return out[out.n >= MIN_EPOCHS]


def _one(directory: Path, *, product: str, columns: list[str]) -> pd.DataFrame:
    files = sorted(directory.glob(f"{product}_*.parquet")) or [directory / f"bulk_{product}.parquet"]
    return pd.concat(pq.read_table(f, columns=columns).to_pandas() for f in files)


def main() -> None:
    """Print the star's median epoch vbroad, the controls' distribution and the call."""
    star_dir, region = Path(sys.argv[1]), Path(sys.argv[2])
    gs = _one(region, product="GaiaSource", columns=GS_COLS)
    gs_star = _one(star_dir, product="GaiaSource", columns=GS_COLS).set_index("source_id").loc[SID]
    ctrl = _stats(_one(region, product="RvsEpochParametersSingle", columns=EPOCH_COLS).query("source_id != @SID"))
    ctrl = ctrl.join(gs.set_index("source_id")[["grvs_mag", "teff"]], how="inner")
    ctrl = ctrl[(np.abs(ctrl.grvs_mag - gs_star.grvs_mag) <= 0.5) & (np.abs(ctrl.teff - gs_star.teff) <= 300)]
    if len(ctrl) < MIN_CONTROLS:
        print(f"F1 vbroad: {len(ctrl)} controls with ≥{MIN_EPOCHS} valid epochs, under {MIN_CONTROLS}; untestable")
        p50 = p99 = math.nan
    else:
        p50, p99 = np.percentile(ctrl.med, [50, FAST_PCT])
        print(
            f"F1 vbroad: {len(ctrl)} controls with ≥{MIN_EPOCHS} valid epochs; median of medians {p50:.1f} km/s, "
            f"99th percentile {p99:.1f}; median error {ctrl.err.median():.1f}"
        )
    if "--controls-only" in sys.argv:
        return
    print(
        f"  catalogue: vbroad {gs_star.vbroad} ± {gs_star.vbroad_error}, origin {gs_star.vbroad_origin}, "
        f"invalid reason {gs_star.vbroad_invalid_reason}"
    )
    s = _stats(_one(star_dir, product="RvsEpochParametersSingle", columns=EPOCH_COLS).query("source_id == @SID"))
    if s.empty:
        print(f"  → under {MIN_EPOCHS} non-null epochs outside the eclipse; untestable")
        return
    r = s.iloc[0]
    if math.isnan(p50):
        print(f"  star: {int(r.n)} valid epochs, median {r.med:.1f} ± {r.err:.1f} km/s; no controls → untestable")
        return
    pct = float((ctrl.med < r.med).mean() * 100)
    low = SINI_LOW * V_EQ
    if r.med > p99:
        call = "FAST ROTATOR"
    elif r.med + 2 * r.err < low and r.med < p50:
        call = "ROTATION AT 1.85 d DISFAVOURED"
    else:
        call = "undecided"
    print(
        f"  star: {int(r.n)} epochs, median {r.med:.1f} ± {r.err:.1f} km/s ({pct:.1f}th percentile); "
        f"0.3 v_eq {low:.1f}; sin i implied {r.med / V_EQ:.2f} → {call}"
    )
    print(f"  pole-on chance for sin i < {SINI_LOW}: {1 - math.sqrt(1 - SINI_LOW**2):.3f}")


if __name__ == "__main__":
    main()
