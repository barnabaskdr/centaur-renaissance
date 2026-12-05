"""Apply the frozen Argelander test in probe.md: fit Uranometria Nova (1843) magnitudes, as Pritchard (1885) reprints
them, on Hipparcos V and B−V, read the leads' residuals, and count steady single stars brighter then than now against
the mirror tail; reads dl/pritchard1885.tsv from pritchard_ocr_magnitudes."""

from math import comb
from pathlib import Path

import numpy as np

from star_fading.ranking.catalogue_outliers import table

V_MAX = 6.0  # Argelander's catalogue holds the naked-eye stars, complete to about 6
CUT = 0.5  # mag; a residual at or below -CUT means Argelander saw the star brighter than its modern V and B−V predict
MATCH_DEG = 0.05  # Pritchard's 1890 position within 3 arcmin of the precessed Hipparcos star
MIN_FLAGS, ALPHA = 5, 0.05
STEADY = {"", "C", "R"}  # Hipparcos HvarType: blank or constant or colour-revised only
LEADS = {"13847": "θ Eridani", "104738": "PsA 14", "105854": "PsA 15", "27628": "β Columbae", "46651": "ψ Velorum",
         "15197": "HIP 15197", "23123": "HIP 23123", "104459": "HIP 104459"}  # fmt: skip
INJECT_SHARE, INJECT_MAG, SEED = 0.01, 0.5, 20261125


def argelander() -> list[tuple[str, float, float]]:
    """(HIP, Argelander magnitude, Pritchard magnitude) for each parsed, matched line."""
    out = []
    for line in Path("dl/pritchard1885.tsv").read_text().splitlines()[1:]:
        f = line.split("\t")
        if f[6] and f[7] and float(f[8]) <= MATCH_DEG:
            out.append((f[7], float(f[6]), float(f[4])))
    return out


def main() -> None:
    """Print the Argelander fit, the leads' residuals and the frozen tail count."""
    vb = {r["HIP"]: (float(r["Vmag"]), float(r["B-V"])) for r in table("hip_bv") if r["Vmag"] and r["B-V"]}
    hflag = {r["HIP"]: (r["HvarType"], r["MultFlag"], r["CCDM"]) for r in table("hip_flags")}
    lines = argelander()
    seen: dict[str, int] = {}
    for hip, _, _ in lines:
        seen[hip] = seen.get(hip, 0) + 1
    rows, lead_rows = [], []
    for hip, m, pm in lines:
        if hip not in vb:
            continue
        v, bv = vb[hip]
        var, mult, ccdm = hflag.get(hip, ("", "", ""))
        if hip in LEADS:
            lead_rows.append((hip, m, v, bv))
        if v <= V_MAX and seen[hip] == 1 and var in STEADY and not mult and not ccdm:
            rows.append((hip, m, v, bv, pm))
    y = np.array([r[1] for r in rows])
    x = np.column_stack([np.ones(len(rows)), [r[2] for r in rows], [r[3] for r in rows]])
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    res = y - x @ coef
    print(f"steady single stars with V <= {V_MAX}: {len(rows)}; m = {coef[0]:.2f} + {coef[1]:.2f} V "
          f"+ {coef[2]:.2f} (B-V); residual sd {res.std():.3f}")  # fmt: skip
    print("leads (any flags), residual = Argelander minus fit:")
    for hip, m, v, bv in lead_rows:
        r = m - (coef[0] + coef[1] * v + coef[2] * bv)
        print(f"  {LEADS[hip]} (HIP {hip}): Argelander {m:.2f}, V {v}, residual {r:+.2f} -> "
              f"{'SURVIVES' if r <= -CUT else 'normal'}")  # fmt: skip
    missing = sorted(set(LEADS) - {r[0] for r in lead_rows})
    print(f"  not read with a match: {[LEADS[h] for h in missing]}")
    bright, faint = int((res <= -CUT).sum()), int((res >= CUT).sum())
    n = bright + faint
    p = sum(comb(n, k) for k in range(bright, n + 1)) / 2**n if n else 1.0
    ok = bright >= MIN_FLAGS and p < ALPHA
    print(f"brighter in 1843 by {CUT}+ mag: {bright}; fainter (mirror): {faint}; one-sided binomial p {p:.4f} "
          f"-> {'PASS' if ok else 'FAIL'}")  # fmt: skip
    for k in np.argsort(res)[:bright]:
        print(f"  HIP {rows[k][0]}: Argelander {rows[k][1]:.2f}, Pritchard {rows[k][4]}, V {rows[k][2]}, "
              f"B-V {rows[k][3]:+.2f}, residual {res[k]:+.2f}")  # fmt: skip
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(res), size=max(1, int(INJECT_SHARE * len(res))), replace=False)
    shifted = res.copy()
    shifted[pick] -= INJECT_MAG
    print(f"injection: {len(pick)} stars shifted {INJECT_MAG} mag brighter, {int((shifted[pick] <= -CUT).sum())} "
          f"recovered at the cut")  # fmt: skip


if __name__ == "__main__":
    main()
