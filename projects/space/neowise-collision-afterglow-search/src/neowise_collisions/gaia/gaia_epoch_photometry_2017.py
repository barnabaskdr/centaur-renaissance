"""Read Gaia DR4 epoch photometry of 6733428488637673984 across its 2017-03 infrared fade: OUT_DIR caches the CSV.

First optical_fade_2017.py's frozen dim rule on G, unchanged; then, exploratory, every 2017 transit against the star's
2014-2016 level beside atlas_forced_photometry.py's ATLAS season, in 10-day bins."""

import csv
import io
import statistics as st
import sys
from pathlib import Path

import httpx

from neowise_collisions.eclipse_2017.optical_fade_2017 import DIM_MAG, DIM_SIG, FADE, NEAR_D, SEASON_D

SOURCE = 6733428488637673984
DATALINK = "https://gea.esac.esa.int/data-server/data"
MJD_OFFSET = 55197.0  # Gaia obs_time is BJD(TCB) - 2455197.5; MJD = JD - 2400000.5
QUIET = (56900.0, 57700.0)  # the 2014-2016 transits, before the episode, set the star's level
ATLAS = "vet-2026-11-11/atlas_2017_6733428488637673984.txt"


def _fetch(cache: Path) -> list[dict]:
    if not cache.exists():
        params = {"RETRIEVAL_TYPE": "EPOCH_PHOTOMETRY", "ID": str(SOURCE), "RELEASE": "Gaia DR4", "FORMAT": "csv",
                  "DATA_STRUCTURE": "DATAMODEL_STANDARD", "VALID_DATA": "false"}  # fmt: skip
        r = httpx.get(DATALINK, params=params, timeout=180)
        r.raise_for_status()
        cache.write_text(r.text)
    rows = list(csv.DictReader(io.StringIO(cache.read_text())))
    if not rows or {int(x["source_id"]) for x in rows} != {SOURCE}:
        raise ValueError(f"{cache}: not one source's epoch photometry")
    return [x for x in rows if x["g_mag"]]


def main() -> None:
    """Print the frozen call, the 2017 transits and the ATLAS season."""
    out = Path(sys.argv[1])
    rows = _fetch(cache=out / f"gaia_dr4_epoch_{SOURCE}.csv")
    pts = sorted((float(x["g_obs_time"]) + MJD_OFFSET, float(x["g_mag"]), 1.0857 / float(x["g_flux_over_error"]),
                  x["bp_mag"], x["rp_mag"]) for x in rows)  # fmt: skip
    print(f"Gaia DR4 {SOURCE}: {len(pts)} G transits, MJD {pts[0][0]:.1f}-{pts[-1][0]:.1f}")
    lo, hi = FADE[0] - NEAR_D, FADE[1] + NEAR_D
    win = [p for p in pts if lo <= p[0] <= hi]
    base = [p[1] for p in pts if FADE[0] - SEASON_D <= p[0] <= FADE[1] + SEASON_D and not lo <= p[0] <= hi]
    if len(base) < 10 or not win:
        print(f"Frozen rule, G: {len(win)} transits in MJD {lo:.1f}-{hi:.1f}, {len(base)} baseline; uncovered")
    else:
        med = st.median(base)
        sig = 1.4826 * st.median(abs(m - med) for m in base)
        dim = any(m - med >= DIM_MAG and m - med >= DIM_SIG * (sig**2 + e**2) ** 0.5 for _, m, e, _, _ in win)
        print(f"Frozen rule, G: {'dims' if dim else 'holds'} against {med:.3f} (scatter {sig:.3f})")
    quiet = [p[1] for p in pts if QUIET[0] <= p[0] <= QUIET[1]]
    level = st.median(quiet)
    print(
        f"Exploratory. 2014-2016 level G {level:.3f} ({len(quiet)} transits, range {min(quiet):.3f}-{max(quiet):.3f})"
    )
    for t, m, e, bp, rp in pts:
        if 57700 <= t <= 58100:
            print(f"  MJD {t:.3f}: G {m:.3f} ± {e:.3f} ({m - level:+.2f}), BP {bp or '-'}, RP {rp or '-'}")
    bins: dict[tuple[int, str], list[float]] = {}
    for line in (out.parent / ATLAS).read_text().splitlines()[1:]:
        f = line.split()
        if f[6] == "0" and float(f[1]) > 0:
            bins.setdefault((int(float(f[0]) // 10 * 10), f[5]), []).append(float(f[1]))
    print("ATLAS reduced-image forced photometry at the star, error flag 0, 10-day bins:")
    for (t, band), ms in sorted(bins.items()):
        print(f"  MJD {t}-{t + 10} {band}: median {st.median(ms):.2f} ({len(ms)} points)")


if __name__ == "__main__":
    main()
