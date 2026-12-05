"""Apply the frozen Gould test in probe.md: fit Uranometria Argentina (1879) magnitudes on Hipparcos V and B−V, read
the southern leads' residuals, and count steady single stars Gould saw brighter than now against the mirror tail;
reads dl/ua_catalog.dat, dl/hip_main.dat, dl/hip_bv.tsv and dl/hip_flags.tsv."""

from math import comb
from pathlib import Path

import numpy as np

from star_fading.ranking.catalogue_outliers import table

V_MAX = 6.0  # Gould's catalogue is nearly complete to 6.5, so the tested range stays clear of its faint edge
CUT = 0.5  # mag; a residual at or below -CUT means Gould saw the star brighter than its modern V and B−V predict
MIN_FLAGS, ALPHA = 5, 0.05
STEADY = {"", "C", "R"}  # Hipparcos HvarType: blank or constant or colour-revised only
LEADS = {"13847": "θ Eridani", "104738": "PsA 14", "105854": "PsA 15", "27628": "β Columbae", "46651": "ψ Velorum"}
INJECT_SHARE, INJECT_MAG, SEED = 0.01, 0.5, 20261124


def gould() -> list[tuple[str, float, str]]:
    """(HD, printed magnitude, flags) for each catalogue line with a numeric magnitude and an HD number."""
    out = []
    for line in Path("dl/ua_catalog.dat").read_text(encoding="latin-1").splitlines():
        line = line.ljust(168)
        hd, amag = line[65:71].strip(), line[119:124].strip()
        try:
            m = float(amag)
        except ValueError:
            continue
        if hd:
            flags = line[28:31].strip() + line[71].strip() + line[118].strip() + line[131:155].lower()
            out.append((hd, m, flags))
    return out


def main() -> None:
    """Print the Gould fit, the leads' residuals and the frozen tail count."""
    hd_hip = {}
    for line in Path("dl/hip_main.dat").read_text(encoding="latin-1").splitlines():
        hip, hd = line[8:14].strip(), line[390:396].strip()
        if hd:
            hd_hip.setdefault(hd, []).append(hip)
    vb = {r["HIP"]: (float(r["Vmag"]), float(r["B-V"])) for r in table("hip_bv") if r["Vmag"] and r["B-V"]}
    hflag = {r["HIP"]: (r["HvarType"], r["MultFlag"], r["CCDM"]) for r in table("hip_flags")}
    seen: dict[str, int] = {}
    for hd, _, _ in gould():
        seen[hd] = seen.get(hd, 0) + 1
    rows, lead_rows = [], []
    for hd, m, flags in gould():
        hips = hd_hip.get(hd, [])
        if len(hips) != 1 or hips[0] not in vb:
            continue
        hip = hips[0]
        v, bv = vb[hip]
        var, mult, ccdm = hflag.get(hip, ("", "", ""))
        single = seen[hd] == 1 and not flags.strip() and var in STEADY and not mult and not ccdm
        if hip in LEADS:
            lead_rows.append((hip, m, v, bv))
        if v <= V_MAX and single:
            rows.append((hip, m, v, bv))
    y = np.array([r[1] for r in rows])
    x = np.column_stack([np.ones(len(rows)), [r[2] for r in rows], [r[3] for r in rows]])
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    res = y - x @ coef
    print(f"steady single stars with V <= {V_MAX}: {len(rows)}; m = {coef[0]:.2f} + {coef[1]:.2f} V "
          f"+ {coef[2]:.2f} (B-V); residual sd {res.std():.3f}")  # fmt: skip
    print("leads (any flags), residual = Gould minus fit:")
    for hip, m, v, bv in lead_rows:
        r = m - (coef[0] + coef[1] * v + coef[2] * bv)
        print(
            f"  {LEADS[hip]} (HIP {hip}): Gould {m}, V {v}, residual {r:+.2f} -> {'SURVIVES' if r <= -CUT else 'normal'}"
        )
    missing = sorted(set(LEADS) - {r[0] for r in lead_rows})
    print(f"  not in Gould with a unique HD match: {[LEADS[h] for h in missing]}")
    bright, faint = int((res <= -CUT).sum()), int((res >= CUT).sum())
    n = bright + faint
    p = sum(comb(n, k) for k in range(bright, n + 1)) / 2**n if n else 1.0
    ok = bright >= MIN_FLAGS and p < ALPHA
    print(f"brighter in 1879 by {CUT}+ mag: {bright}; fainter (mirror): {faint}; one-sided binomial p {p:.4f} "
          f"-> {'PASS' if ok else 'FAIL'}")  # fmt: skip
    for k in np.argsort(res)[:bright]:
        print(f"  HIP {rows[k][0]}: Gould {rows[k][1]}, V {rows[k][2]}, B-V {rows[k][3]:+.2f}, residual {res[k]:+.2f}")
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(res), size=max(1, int(INJECT_SHARE * len(res))), replace=False)
    shifted = res.copy()
    shifted[pick] -= INJECT_MAG
    print(f"injection: {len(pick)} stars shifted {INJECT_MAG} mag brighter, {int((shifted[pick] <= -CUT).sum())} "
          f"recovered at the cut")  # fmt: skip


if __name__ == "__main__":
    main()
