"""Post-hoc checks the 2026-11-29 cold read of note.md asked for; none was preregistered. ptolemy: θ Eridani's rank
under a bootstrap, an extinction term, an ordered-probit model with catalogues simulated from it, and fade
injections; sufi: al-Sufi's whole catalogue from Hafez's Table 31; modern: recovery curves for Gould and Argelander,
and Pritchard's photometry transformed to V. Takes one of ptolemy, sufi or modern."""

import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, stats

from star_fading.modern import argelander_test as arg
from star_fading.modern import gould_test as gd
from star_fading.ranking.catalogue_outliers import QUALIFIER, THETA_ERI, TOP_SHARE, table

SEED, BOOT, SIMS, ROUNDS = 20261129, 1000, 2000, 50
ALEXANDRIA, OBLIQUITY = 31.2, 23 + 51 / 60  # degrees; Ptolemy's own obliquity, so his coordinates convert at his epoch
FADES = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
THETA_HR = "897"
SET_ASIDE = (
    "83838",
    "103127",
    "6492",
    "110672",
    "42726",
    "96468",
)  # amended_vetting.py's top-2% stars dropped as variables


def _dms(s: str) -> float:
    sign = -1 if s.strip().startswith("-") else 1
    d, m, *rest = (abs(float(x)) for x in re.split(r"[: ]+", s.strip().lstrip("+-")))
    return sign * (d + m / 60 + (rest[0] / 3600 if rest else 0))


def _ptolemy() -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    colour = {r["HIP"]: float(r["B-V"]) for r in table("hip_bv") if r["B-V"]}
    hip, y, v, bv, dec = [], [], [], [], []
    for r in table("ptolema"):
        if r["I"] not in ("1", "2") or r["HIP"] not in colour or r["VP"] not in "123456" or not r["Vmag"]:
            continue
        lam, beta = math.radians(_dms(r["Elon"])), math.radians(_dms(r["Elat"]))
        e = math.radians(OBLIQUITY)
        d = math.asin(math.sin(beta) * math.cos(e) + math.cos(beta) * math.sin(e) * math.sin(lam))
        hip.append(r["HIP"])
        y.append(int(r["VP"]) + QUALIFIER.get(r["q_VP"], 0.0))
        v.append(float(r["Vmag"]))
        bv.append(colour[r["HIP"]])
        dec.append(math.degrees(d))
    return hip, np.array(y), np.array(v), np.array(bv), np.array(dec)


def _rank(x: np.ndarray, *, y: np.ndarray, k: int) -> tuple[int, np.ndarray]:
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    z = (y - x @ coef) / (y - x @ coef).std()
    return int((z < z[k]).sum()) + 1, z


def _ordinal(y: np.ndarray, *, v: np.ndarray, bv: np.ndarray, hip: list[str], k: int, label: str) -> None:
    levels = np.unique(y)
    m, n, nc = np.searchsorted(levels, y) + 1, len(y), len(levels) - 1

    def nll(p: np.ndarray) -> float:
        cuts = np.cumsum(np.r_[p[2], np.exp(p[3:])])
        mu = p[0] * v + p[1] * bv
        hi = np.r_[cuts, np.inf][m - 1] - mu
        lo = np.r_[-np.inf, cuts][m - 1] - mu
        return -float(np.sum(np.log(np.clip(stats.norm.cdf(hi) - stats.norm.cdf(lo), 1e-300, None))))

    # Nelder-Mead alone stalls 120 log-likelihood units short, so every start is polished by BFGS and the best kept.
    gap = np.full(nc - 1, np.log(5 / nc))
    starts = [np.r_[1.0, 0.0, 0.0, gap], np.r_[1.4, 0.1, 1.0, gap], np.r_[0.7, -0.3, -1.0, gap]]
    fits = [optimize.minimize(nll, optimize.minimize(nll, s0, method="Nelder-Mead").x, method="BFGS") for s0 in starts]
    fit = min(fits, key=lambda f: f.fun)
    print(f"ordered probit ({label}, {len(levels)} levels): -log L {fit.fun:.2f} at the best of {len(starts)} starts "
          f"(all {', '.join(f'{f.fun:.2f}' for f in fits)}); V slope {fit.x[0]:.3f}, B-V {fit.x[1]:+.3f}")  # fmt: skip
    cuts = np.cumsum(np.r_[fit.x[2], np.exp(fit.x[3:])])
    mu = fit.x[0] * v + fit.x[1] * bv
    tail = stats.norm.cdf(np.r_[cuts, np.inf][m - 1] - mu)
    print(f"  θ Eridani P(this bright or brighter) {tail[k]:.2e}, rank {int((tail < tail[k]).sum()) + 1}")
    print("  top six: " + ", ".join(f"HIP {hip[i]} {tail[i]:.1e}" for i in np.argsort(tail)[:6]))
    cdf = np.column_stack([stats.norm.cdf(c - mu) for c in cuts] + [np.ones(n)])
    rng = np.random.default_rng(SEED)
    counts = []
    for _ in range(SIMS):  # catalogues drawn from the fitted model itself: how many stars reach θ Eridani's tail
        mm = (rng.random(n)[:, None] > cdf).sum(axis=1) + 1
        counts.append(int((stats.norm.cdf(np.r_[cuts, np.inf][mm - 1] - mu) <= tail[k]).sum()))
    c_a = np.array(counts)
    print(f"  catalogues simulated from the model: stars with tail <= θ Eridani's, mean {c_a.mean():.1f}, "
          f"at least one in {np.mean(c_a >= 1):.3f}, at least two in {np.mean(c_a >= 2):.3f}; "
          f"observed {int((tail <= tail[k]).sum())}")  # fmt: skip


def ptolemy() -> None:
    """Print θ Eridani's rank under each variant, and the share of injected fades reaching the frozen 2% tail."""
    hip, y, v, bv, dec = _ptolemy()
    k, n = hip.index(THETA_ERI), len(hip)
    x = np.column_stack([np.ones(n), v, bv])
    rank, z = _rank(x, y=y, k=k)
    order = np.argsort(z)
    coef0, *_ = np.linalg.lstsq(x, y, rcond=None)
    print(f"stars {n}; residual sd {(y - x @ coef0).std():.2f} mag; θ Eridani rank {rank}, z {z[k]:+.2f}, "
          f"Ptolemy dec {dec[k]:+.1f}")  # fmt: skip
    print("  next five: " + ", ".join(f"HIP {hip[i]} {z[i]:+.2f}" for i in order[1:6]))
    rng = np.random.default_rng(SEED)
    ranks = []
    for _ in range(BOOT):
        pick = np.r_[k, rng.integers(0, n, n - 1)]
        ranks.append(_rank(x[pick], y=y[pick], k=0)[0])
    ranks_a = np.array(ranks)
    print(f"bootstrap over stars: rank 1 in {np.mean(ranks_a == 1):.3f}, within top 3 in {np.mean(ranks_a <= 3):.3f}")
    alt = 90 - np.abs(ALEXANDRIA - dec)
    up = alt > 1
    air = 1 / (np.sin(np.radians(alt[up])) + 0.50572 * (alt[up] + 6.07995) ** -1.6364)  # Kasten and Young 1989
    xe = np.column_stack([np.ones(up.sum()), v[up], bv[up], air])
    ke = int(np.flatnonzero(up).tolist().index(k))
    re_, ze = _rank(xe, y=y[up], k=ke)
    coef, *_ = np.linalg.lstsq(xe, y[up], rcond=None)
    print(f"extinction term (airmass at culmination from Alexandria): {coef[3]:+.3f} mag per airmass over "
          f"{up.sum()} stars; θ Eridani airmass {air[ke]:.2f}, rank {re_}, z {ze[ke]:+.2f}")  # fmt: skip
    _ordinal(np.clip(np.round(y), 1, 6), v=v, bv=bv, hip=hip, k=k, label="qualifiers rounded to the integer")
    _ordinal(y, v=v, bv=bv, hip=hip, k=k, label="each qualified magnitude its own category")
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    sd = (y - x @ coef).std()
    z = (y - x @ coef) / sd
    print(f"linear residuals: excess kurtosis {stats.kurtosis(z):+.2f}, {int((z < -3).sum())} below -3 sd against "
          f"{n * stats.norm.cdf(-3):.1f} expected under a normal; P(the most extreme of {n} reaches θ Eridani's "
          f"{z[k]:.2f} under a normal) {1 - (1 - stats.norm.cdf(z[k])) ** n:.2f}")  # fmt: skip
    cut = np.sort((y - x @ coef) / sd)[math.ceil(TOP_SHARE * n) - 1]
    out = (y - x @ coef) / sd > cut
    for fade in FADES:
        shares = []
        for _ in range(ROUNDS):  # stochastic rounding keeps a fractional shift instead of snapping it to the integer
            seen = np.clip(np.floor(y - coef[1] * fade + rng.random(n)), 1, 6)
            shares.append((((seen - x @ coef) / sd <= cut) & out).sum() / out.sum())
        print(f"fade {fade:.1f} mag injected into every star outside the tail, stochastic rounding: recovered "
              f"{np.mean(shares):.3f}")  # fmt: skip


def sufi() -> None:
    """Print al-Sufi's fit on Hafez's modern magnitude, its tail, θ Eridani's place and agreement with Ptolemy."""
    pat = re.compile(r"^\s*\d+\s+(\d+)\s+(\w+)\s.*?\s(\d(?:\([a-z]\))?|\S+)\s+(\d\.\d\d)\s+\d\.\d\d\s+(\S+)\s+"
                     r"(\d\.\d\d)\s+(-?\d+\.\d\d)\s+(\d+)\s*$")  # fmt: skip
    rows = []
    for line in Path("dl/hafez2010.txt").read_text(encoding="utf-8").splitlines():
        if mt := pat.match(line):
            rows.append((mt[1], mt[2], float(mt[4]), mt[5], float(mt[6]), float(mt[7]), mt[8], mt[3]))
    rows = list({(r[0], r[1]): r for r in rows}.values())  # Hafez numbers each sky section from 1
    s = np.array([r[2] for r in rows])
    vis = np.array([r[5] for r in rows])
    ok = (vis > -2) & (vis < 7)
    x = np.column_stack([np.ones(ok.sum()), vis[ok]])
    coef, *_ = np.linalg.lstsq(x, s[ok], rcond=None)
    res = s[ok] - x @ coef
    z = res / res.std()
    kept = [r for r, o in zip(rows, ok, strict=True) if o]
    print(f"Table 31 rows parsed {len(rows)}, with a modern magnitude {ok.sum()}; al-Sufi = {coef[0]:.2f} + "
          f"{coef[1]:.2f} VIS, residual sd {res.std():.2f}")  # fmt: skip
    same = sum(r[3].isdigit() and abs(float(r[3]) - round(r[2])) < 0.01 for r in kept)
    print(f"al-Sufi integer equals Ptolemy's on {same} of {len(kept)} stars")
    both = [r for r in kept if r[7][:1].isdigit() and r[3][:1].isdigit()]
    raw = sum(r[7][0] == r[3][0] for r in both)
    print(f"al-Sufi's printed magnitude digit equals Ptolemy's on {raw} of {len(both)} stars with both printed")
    pt = {r["HIP"]: r["VP"] for r in table("ptolema") if r["I"] in "12" and r["VP"] in list("123456")}
    for name, mag, flags in (("ulughbeg", "VU", "12"), ("Tycho-Brahe", "VB", "12"), ("hevelius", "VH", "1"),
                             ("wilhiv", "VW", "1")):  # fmt: skip
        other = {r["HIP"]: r[mag] for r in table(name) if r["I"] in flags and r[mag] in list("123456")}
        shared = pt.keys() & other.keys()
        print(
            f"  baseline: {name} integer equals Ptolemy's on {sum(pt[h] == other[h] for h in shared)} of {len(shared)}"
        )
    for r in kept:
        if r[6] == "1601":
            print(f"HR 1601 (π⁶ Ori): al-Sufi printed {r[7]}, Hafez's numeric column {r[2]}, Ptolemy {r[3]}")
    cut = math.ceil(TOP_SHARE * len(kept))
    print(f"al-Sufi top {TOP_SHARE:.0%} brighter-then ({cut}): " + ", ".join(
        f"R{kept[i][0]} {kept[i][1]} HR {kept[i][6]} {z[i]:+.2f}" for i in np.argsort(z)[:cut]))  # fmt: skip
    for i, r in enumerate(kept):
        if r[6] == THETA_HR:
            print(
                f"θ Eridani (HR {THETA_HR}): al-Sufi {r[2]}, VIS {r[5]}, z {z[i]:+.2f}, rank {int((z < z[i]).sum()) + 1}"
            )
            # Hafez's VIS for HR 897 is θ¹ alone; the eye saw θ¹ and θ² together, as Hipparcos V does
            v = next(float(h["Vmag"]) for h in table("hip_bv") if h["HIP"] == "13847")
            zc = (r[2] - coef[0] - coef[1] * v) / res.std()
            print(f"θ Eridani on combined Hipparcos V {v}: z {zc:+.2f}, rank {int((z < zc).sum()) + 1 - (z[i] < zc)}")
    _sufi_hip(rows)


def _sufi_hip(rows: list[tuple]) -> None:
    hd_hr = {}
    for line in Path("dl/bsc_hr_hd.tsv").read_text().splitlines()[3:]:
        if (f := line.split("\t")) and len(f) == 2 and f[0].strip().isdigit() and f[1].strip().isdigit():
            hd_hr[f[0].strip()] = f[1].strip()
    hip_of: dict[str, list[str]] = {}
    for line in Path("dl/hip_main.dat").read_text(encoding="latin-1").splitlines():
        if hd := line[390:396].strip():
            hip_of.setdefault(hd, []).append(line[8:14].strip())
    vmag = {h["HIP"]: float(h["Vmag"]) for h in table("hip_bv") if h["Vmag"]}
    # an HD with two Hipparcos entries is a pair the eye saw as one: combine their fluxes
    pts = []
    for r in rows:
        hips = [h for h in hip_of.get(hd_hr.get(r[6], ""), []) if h in vmag]
        if hips:
            v = -2.5 * math.log10(sum(10 ** (-0.4 * vmag[h]) for h in hips))
            pts.append((r, v, "+".join(hips)))
    s = np.array([p[0][2] for p in pts])
    v = np.array([p[1] for p in pts])
    x = np.column_stack([np.ones(len(v)), v])
    coef, *_ = np.linalg.lstsq(x, s, rcond=None)
    z = (s - x @ coef) / (s - x @ coef).std()
    cut = math.ceil(TOP_SHARE * len(pts))
    print(f"al-Sufi on Hipparcos V by HR->HD->HIP: {len(pts)} of {len(rows)} stars; al-Sufi = {coef[0]:.2f} + "
          f"{coef[1]:.2f} V, residual sd {(s - x @ coef).std():.2f}")  # fmt: skip
    off = {i for i, (r, vi, _) in enumerate(pts) if abs(r[5] - vi) > 0.5 and r[6] != THETA_HR}
    k = next(i for i, p in enumerate(pts) if p[0][6] == THETA_HR)
    print(f"  {len(off)} stars where Hafez's modern magnitude and Hipparcos V differ by over 0.5 mag (a doubtful HR); "
          f"without them θ Eridani ranks {sum(z[i] < z[k] for i in range(len(pts)) if i not in off) + 1}")  # fmt: skip
    for i in np.argsort(z)[:cut]:
        r, vi, hips = pts[i]
        print(f"  rank {int((z < z[i]).sum()) + 1}: {r[1]} R{r[0]} HR {r[6]} HIP {hips} al-Sufi {r[2]} "
              f"V {vi:.2f} (Hafez VIS {r[5]}) z {z[i]:+.2f}")  # fmt: skip


def modern() -> None:
    """Print Gould's and Argelander's recovery of fades by size, and Pritchard's photometry against Hipparcos V."""
    vb = {r["HIP"]: (float(r["Vmag"]), float(r["B-V"])) for r in table("hip_bv") if r["Vmag"] and r["B-V"]}
    hflag = {r["HIP"]: (r["HvarType"], r["MultFlag"], r["CCDM"]) for r in table("hip_flags")}
    steady = {h for h, f in hflag.items() if f[0] in gd.STEADY and not f[1] and not f[2]}
    hd_hip: dict[str, list[str]] = {}
    for line in Path("dl/hip_main.dat").read_text(encoding="latin-1").splitlines():
        if hd := line[390:396].strip():
            hd_hip.setdefault(hd, []).append(line[8:14].strip())
    lines = gd.gould()
    count: dict[str, int] = {}
    for hd, _, _ in lines:
        count[hd] = count.get(hd, 0) + 1
    one = {hd: hd_hip[hd][0] for hd, _, _ in lines if len(hd_hip.get(hd, [])) == 1 and hd_hip[hd][0] in vb}
    g = [(one[hd], m) for hd, m, f in lines if hd in one and count[hd] == 1 and not f.strip()
         and one[hd] in steady and vb[one[hd]][0] <= gd.V_MAX]  # fmt: skip
    a_lines = arg.argelander()
    a_count: dict[str, int] = {}
    for h, _, _ in a_lines:
        a_count[h] = a_count.get(h, 0) + 1
    a = [(h, m) for h, m, _ in a_lines if h in vb and a_count[h] == 1 and h in steady and vb[h][0] <= arg.V_MAX]
    every = {"Gould": [(hd_hip[hd][0], m) for hd, m, _ in lines if len(hd_hip.get(hd, [])) == 1],
             "Argelander": [(h, m) for h, m, _ in a_lines]}  # fmt: skip
    for name, rows in (("Gould", g), ("Argelander", a)):
        y = np.array([m for _, m in rows])
        x = np.column_stack([np.ones(len(rows)), [vb[h][0] for h, _ in rows], [vb[h][1] for h, _ in rows]])
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        res = y - x @ coef
        for h, m in every[name]:
            if h == "15197":
                r = m - coef[0] - coef[1] * vb[h][0] - coef[2] * vb[h][1]
                print(f"  ζ Eridani (HIP 15197): {name} {m}, V {vb[h][0]}, residual {r:+.2f}")
            if h in SET_ASIDE and h in vb:
                r = m - coef[0] - coef[1] * vb[h][0] - coef[2] * vb[h][1]
                print(f"  set-aside HIP {h} ({hflag[h][0] or 'no'} flag): {name} {m}, V {vb[h][0]}, residual {r:+.2f}")
        if name == "Gould":
            _zones(rows=rows, res=res, fit=lambda h, m, c=coef: m - c[0] - c[1] * vb[h][0] - c[2] * vb[h][1])
        base = res > -gd.CUT
        curve = ", ".join(f"{f:.2f}: {np.mean(res[base] - coef[1] * f <= -gd.CUT):.2f}" for f in (0.3, 0.5, 0.7, 1.0))
        print(f"{name}: {len(rows)} stars, sd {res.std():.3f}; share of every star recovered by fade size {curve}")
    p = [(h, pm, m) for h, m, pm in a_lines if h in vb and h in steady and a_count[h] == 1]
    y = np.array([pm for _, pm, _ in p])
    x = np.column_stack([np.ones(len(p)), [vb[h][0] for h, _, _ in p], [vb[h][1] for h, _, _ in p]])
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    res = y - x @ coef
    print(f"Pritchard 1885 = {coef[0]:.2f} + {coef[1]:.3f} V + {coef[2]:+.3f} (B-V) over {len(p)} steady single stars; "
          f"sd {res.std():.3f}; |residual| over 0.75 mag (OCR or match errors at most): "
          f"{int((abs(res) > 0.75).sum())}")  # fmt: skip
    for h, m, pm in a_lines:
        if h == "15197":
            vt = (pm - coef[0] - coef[2] * vb[h][1]) / coef[1]
            print(f"HIP 15197: Pritchard {pm}, in V {vt:.2f} against Hipparcos {vb[h][0]}; Argelander {m}")


def _zones(rows: list[tuple[str, float]], *, res: np.ndarray, fit) -> None:
    ra = {}
    for line in Path("dl/hip_main.dat").read_text(encoding="latin-1").splitlines():
        f = line.split("|")
        if f[3].strip():
            ra[f[1].strip()] = int(f[3].split()[0])
    zone = np.array([ra[h] // 2 for h, _ in rows])
    med = {z: float(np.median(res[zone == z])) for z in set(zone)}
    print("  Gould median residual by 2 h zone of right ascension: "
          + ", ".join(f"{2 * z}h {med[z]:+.2f}" for z in sorted(med)))  # fmt: skip
    adj = res - np.array([med[z] for z in zone])
    print(f"  after zone medians: sd {adj.std():.3f}; brighter by 0.5+ mag {int((adj <= -gd.CUT).sum())}, "
          f"fainter {int((adj >= gd.CUT).sum())}")  # fmt: skip
    for h, label, m in (("13847", "θ Eridani", 2.6), ("15197", "ζ Eridani", 4.9)):
        print(f"  {label}: residual {fit(h, m):+.2f}, less its zone's median {fit(h, m) - med[ra[h] // 2]:+.2f}")


if __name__ == "__main__":
    {"ptolemy": ptolemy, "sufi": sufi, "modern": modern}[sys.argv[1]]()
