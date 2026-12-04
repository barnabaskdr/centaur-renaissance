"""Fit the 2017-03-27/28 NEOWISE ingress of 6733428488637673984, W2 against W1 per exposure (exploratory).

W1 is the clock, so no occulter shape is assumed. Models: grey dimming plus constant light (A); a screen with A_W2 = k
A_W1 (B); B plus constant extra W2 light (C); B over a raised W2 level (E). Usage: ingress_colour.py RESULTS_DIR"""

import csv
import io
import statistics as st
import sys
from pathlib import Path

import numpy as np
from probe_common.containers import members

from neowise_collisions.vetting.dust_temperature import ZP_JY
from neowise_collisions.vetting.light_curve_review import ok

SID = "6733428488637673984"
FADE = (57839.5, 57841.5)  # the one faded visit
PRE = (57600.0, 57700.0)  # the visit before it, 2016-09, at the star's normal level
MJD_GAIA = 55197.0  # Gaia epoch times are TCB days from J2010.0
GAIA_BASE = 57388.0  # 2014-2016, before the event
GAIA_INGRESS = (57832.0, 57834.0)  # the two dimmed transits of 20-21 March 2017
K_ISM = 0.667  # A_W2/A_W1 of diffuse interstellar dust, 0.026/0.039 A_V (Wang & Chen 2019)


def _rows(res: Path) -> list[dict]:
    rows = []
    for _, blob in members(res / "vet-2026-11-11/flagged_irsa", "flagged_*.csv"):
        rows += [r for r in csv.DictReader(io.StringIO(blob.decode())) if r["sid"] == SID]
    return sorted(rows, key=lambda r: float(r["mjd"]))


def _flux(mag: np.ndarray, *, err: np.ndarray, band: int) -> tuple[np.ndarray, np.ndarray]:
    f = ZP_JY[band] * 1e3 * 10 ** (-0.4 * mag)
    return f, f * err * np.log(10) / 2.5


def _chi2(f2: np.ndarray, *, model: np.ndarray, s2: np.ndarray, slope: np.ndarray, s1: np.ndarray) -> float:
    return float(np.sum((f2 - model) ** 2 / (s2**2 + (slope * s1) ** 2)))


def _fit(
    t: np.ndarray,
    *,
    f1: np.ndarray,
    s1: np.ndarray,
    f2: np.ndarray,
    s2: np.ndarray,
    big1: float,
    big2: float,
    label: str,
) -> None:
    n = len(t)
    # A: grey dimming of the star plus constant light c in W2 (W1's own constant folds into the clock)
    ca = np.linspace(-3, 6, 9001)
    xa = [_chi2(f2, model=big2 / big1 * f1 + c, s2=s2, slope=np.full(n, big2 / big1), s1=s1) for c in ca]
    i = int(np.argmin(xa))
    print(f"{label} A grey + constant: c {ca[i]:+.3f} mJy, chi2 {xa[i]:.1f} for {n - 1} dof")
    # B: one chromatic screen, tau2 = k tau1
    kb = np.linspace(0.05, 1.5, 2901)
    xb = [
        _chi2(f2, model=big2 * (f1 / big1) ** k, s2=s2, slope=k * big2 / big1 * (f1 / big1) ** (k - 1), s1=s1)
        for k in kb
    ]
    j = int(np.argmin(xb))
    print(f"{label} B chromatic screen: k {kb[j]:.3f} (diffuse ISM {K_ISM}), chi2 {xb[j]:.1f} for {n - 1} dof")
    # C: chromatic screen plus constant extra W2 light d
    best = (np.inf, 0.0, 0.0)
    for k in np.linspace(0.05, 1.5, 581):
        base = big2 * (f1 / big1) ** k
        slope = k * big2 / big1 * (f1 / big1) ** (k - 1)
        for d in np.linspace(-2, 4, 601):
            x = _chi2(f2, model=base + d, s2=s2, slope=slope, s1=s1)
            if x < best[0]:
                best = (x, k, d)
    x, k, d = best
    # E: chromatic screen over a W2 level s times the 2016 one, light the screen dims too
    be = min(
        (_chi2(f2, model=ss * big2 * (f1 / big1) ** kk, s2=s2, slope=ss * kk * big2 / big1 * (f1 / big1) ** (kk - 1),
               s1=s1), kk, ss)
        for kk in np.linspace(0.05, 1.5, 581) for ss in np.linspace(0.8, 2.0, 601)
    )  # fmt: skip
    print(
        f"{label} E screen over a raised W2 level: k {be[1]:.3f}, W2 level x{be[2]:.3f}, chi2 {be[0]:.1f} for {n - 2} dof"
    )
    grid = []
    for kk in np.linspace(0.05, 1.5, 291):
        base = big2 * (f1 / big1) ** kk
        slope = kk * big2 / big1 * (f1 / big1) ** (kk - 1)
        grid += [
            (kk, dd)
            for dd in np.linspace(-2, 4, 301)
            if _chi2(f2, model=base + dd, s2=s2, slope=slope, s1=s1) < x + 2.3
        ]
    ks, ds = [g[0] for g in grid], [g[1] for g in grid]
    print(f"{label} C screen + extra W2: k {k:.3f} ({min(ks):.2f}-{max(ks):.2f}), extra W2 {d:+.3f} mJy "
          f"({min(ds):+.2f} to {max(ds):+.2f}, 68% joint), chi2 {x:.1f} for {n - 2} dof")  # fmt: skip


def main() -> None:
    """Print the ingress exposures and each model's best fit."""
    res = Path(sys.argv[1])
    rows = _rows(res=res)
    pre = [r for r in rows if PRE[0] < float(r["mjd"]) < PRE[1] and ok(r)]
    big1 = ZP_JY[0] * 1e3 * 10 ** (-0.4 * st.median(float(r["w1mpro"]) for r in pre))
    big2 = ZP_JY[1] * 1e3 * 10 ** (-0.4 * st.median(float(r["w2mpro"]) for r in pre))
    print(f"normal level from {len(pre)} good exposures of the 2016-09 visit: W1 {big1:.2f} mJy, W2 {big2:.2f} mJy")
    fade = [r for r in rows if FADE[0] < float(r["mjd"]) < FADE[1]]
    for r in fade:
        print(f"  MJD {float(r['mjd']):.4f} W1 {r['w1mpro']} ± {r['w1sigmpro']} W2 {r['w2mpro']} ± {r['w2sigmpro']} "
              f"good {ok(r)} qi_fact {r['qi_fact']} saa_sep {r['saa_sep']}")  # fmt: skip
    for label, sel in (("all", fade), ("good", [r for r in fade if ok(r)])):
        t = np.array([float(r["mjd"]) for r in sel])
        f1, s1 = _flux(
            np.array([float(r["w1mpro"]) for r in sel]), err=np.array([float(r["w1sigmpro"]) for r in sel]), band=0
        )
        f2, s2 = _flux(
            np.array([float(r["w2mpro"]) for r in sel]), err=np.array([float(r["w2sigmpro"]) for r in sel]), band=1
        )
        _fit(t, f1=f1, s1=s1, f2=f2, s2=s2, big1=big1, big2=big2, label=label)
    gaia = list(csv.DictReader((res / f"gaia-dr4-2026-12-02/gaia_dr4_epoch_{SID}.csv").open()))
    for band in ("bp", "rp"):
        pts = [(float(r[f"{band}_obs_time"]) + MJD_GAIA, float(r[f"{band}_mag"])) for r in gaia if r[f"{band}_mag"]]
        base = st.median(m for t, m in pts if t < GAIA_BASE)
        for t, m in pts:
            if GAIA_INGRESS[0] < t < GAIA_INGRESS[1]:
                print(
                    f"Gaia {band.upper()} MJD {t:.2f}: {m:.3f}, {m - base:+.2f} mag on the 2014-2016 median {base:.3f}"
                )
    w1 = [float(r["w1mpro"]) for r in fade]
    print(f"W1 fades {w1[-1] - w1[0]:.2f} mag in {float(fade[-1]['mjd']) - float(fade[0]['mjd']):.2f} d")


if __name__ == "__main__":
    main()
