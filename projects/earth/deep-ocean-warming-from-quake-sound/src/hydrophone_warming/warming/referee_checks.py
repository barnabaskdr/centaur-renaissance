"""Post-hoc checks the 2026-11-29 cold read of note.md asked for; none was preregistered. pairs: joint element fit,
outlier and cycle-skip checks, the T-correlation line, catalogue-only pairs and a fit with an intercept, all on the
Nias box; argo: seismic-minus-Argo test, its power and Argo by depth band; cycle: cluster-robust cycle test.
Usage: referee_checks.py pairs|argo|cycle (from the probe folder, in the probe's environment)"""

import sys

import numpy as np
import pandas as pd
from scipy import stats

from hydrophone_warming.warming import argo_comparison as argo
from hydrophone_warming.warming.template_matching import FIT_BAND, NIAS_BOX, OUT, S_PER_K, T_CC, _ols, _pairs_fit

HALF_PERIOD_S = 0.25  # at 2 Hz, a lag off its pair's median by half a period or more flags a possible cycle skip
BANDS = ((200.0, 500.0), (500.0, 1000.0), (1000.0, 1500.0), (1500.0, 1975.0), (500.0, 1500.0))


def _mk(r: dict) -> str:
    mk, se = r["trend"] / S_PER_K * 1000, r["se"] / abs(S_PER_K) * 1000
    q = stats.t.ppf(0.975, r["G"] - 1)
    return (
        f"{r['n']} rows, {r['G']} clusters: {mk:+.2f} +- {se:.2f} mK/yr (95% {mk - q * se:+.2f} to {mk + q * se:+.2f})"
    )


def _rows(t_cc: float) -> pd.DataFrame:
    d = pd.read_csv(OUT / "pairs_t.csv")
    d = d[(d.band == FIT_BAND) & (d.t_cc >= t_cc)]
    ev = pd.read_csv(OUT / "catalogue_tm.csv").set_index("id")
    b = NIAS_BOX
    inb = (ev.latitude.between(b[0], b[1]) & ev.longitude.between(b[2], b[3])).to_dict()
    return d[d.ia.map(inb) & d.ib.map(inb)].reset_index(drop=True)


def pairs() -> None:
    """Print the Nias-box trend under each post-hoc variant of the pair fit."""
    print("frozen fit, median over elements:", _mk(_ols(_pairs_fit(NIAS_BOX))))
    d = _rows(T_CC)
    joint = d.rename(columns={"t_delay_corr": "delay", "dist_km": "dist"})[["ia", "ib", "t1", "t2", "delay", "dist"]]
    print("joint fit, every element a row, clusters over events:", _mk(_ols(joint.reset_index(drop=True))))
    med = d.groupby(["ia", "ib"]).t_delay_corr.transform("median")
    skip = (d.t_delay_corr - med).abs() >= HALF_PERIOD_S
    print(f"element lags off their pair median by >= {HALF_PERIOD_S} s: {int(skip.sum())} of {len(d)}")
    g = _pairs_fit(NIAS_BOX)
    r = _ols(g)
    x = np.column_stack([r["t2"] - r["t1"], *(np.zeros((2, r["n"])))])
    w = 2 * np.pi
    x[:, 1] = np.sin(w * r["t2"]) - np.sin(w * r["t1"])
    x[:, 2] = np.cos(w * r["t2"]) - np.cos(w * r["t1"])
    y = g.delay.values * r["lref"] / g.dist.values
    e = y - x @ r["beta"]
    z = np.abs(e - np.median(e)) / (1.4826 * np.median(np.abs(e - np.median(e))))
    for cut in (3.0, 2.5):
        print(f"drop pairs with robust |z| > {cut} ({int((z > cut).sum())} dropped):",
              _mk(_ols(g[z <= cut].reset_index(drop=True))))  # fmt: skip
    for t_cc in (0.5, 0.7, 0.8):
        print(f"T CC >= {t_cc}:", _mk(_ols(_pairs_fit_cc(t_cc))))
    ev = pd.read_csv(OUT / "catalogue_tm.csv").set_index("id").source.to_dict()
    cat = g[(g.ia.map(ev) == "comcat") & (g.ib.map(ev) == "comcat")].reset_index(drop=True)
    print("both events in ComCat (own locations):", _mk(_ols(cat)) if len(cat) >= 5 else f"{len(cat)} pairs")
    xi = np.column_stack([np.ones(r["n"]), x])
    bi, *_ = np.linalg.lstsq(xi, y, rcond=None)
    ei = y - xi @ bi
    cov = np.linalg.inv(xi.T @ xi) * (ei @ ei) / (r["n"] - 4)
    print(f"with an intercept: intercept {bi[0] * 1000:+.1f} ms (SE {np.sqrt(cov[0, 0]) * 1000:.1f}, OLS), "
          f"trend {bi[1] / S_PER_K * 1000:+.2f} mK/yr")  # fmt: skip


def _pairs_fit_cc(t_cc: float) -> pd.DataFrame:
    d = _rows(t_cc)
    return d.groupby(["ia", "ib"]).agg(t1=("t1", "first"), t2=("t2", "first"), delay=("t_delay_corr", "median"),
                                       dist=("dist_km", "mean"), n_el=("hyd", "nunique")).reset_index()  # fmt: skip


def argo_check() -> None:
    """Print the symmetric difference test, its power, and the Argo trend by depth band."""
    r = _ols(_pairs_fit(NIAS_BOX))
    mk, se = r["trend"] / S_PER_K * 1000, r["se"] / abs(S_PER_K) * 1000
    for band in BANDS:
        argo.P_BAND = band
        t, v = argo._series()
        beta, sev = argo._hac_fit(t, v=v)
        tr, tr_se = beta[1] * 1000, sev[1] * 1000
        amp, peak = np.hypot(beta[2], beta[3]) * 1000, argo._peak_month(beta[2], b=beta[3])
        diff, dse = mk - tr, np.hypot(se, tr_se)
        print(
            f"{band[0]:.0f}-{band[1]:.0f} dbar: Argo {tr:+.2f} +- {tr_se:.2f} mK/yr, cycle {amp:.1f} mK peaking "
            f"month {peak:.1f}; seismic minus Argo {diff:+.2f} +- {dse:.2f} (p {2 * stats.norm.sf(abs(diff / dse)):.2f})"
        )
        if band == (500.0, 1500.0):
            for true in (2.0, 4.0, 6.0):
                power = stats.norm.sf(1.96 - true / dse) + stats.norm.cdf(-1.96 - true / dse)
                print(f"  power to detect a true difference of {true:.0f} mK/yr at 5%: {power:.2f}")


def cycle() -> None:
    """Print a cluster-robust Wald test of the yearly cycle, its size and its warmest month with bootstrap intervals."""
    rng = np.random.default_rng(20261130)
    for label, box in (("Nias box", NIAS_BOX), ("whole region", None)):
        g = _pairs_fit(box)
        r = _ols(g)
        w = 2 * np.pi
        X = np.column_stack([r["t2"] - r["t1"], np.sin(w * r["t2"]) - np.sin(w * r["t1"]),
                             np.cos(w * r["t2"]) - np.cos(w * r["t1"])])  # fmt: skip
        y = g.delay.values * r["lref"] / g.dist.values
        e, cl, n, G = y - X @ r["beta"], r["cl"], r["n"], r["G"]
        xtx = np.linalg.inv(X.T @ X)
        meat = sum(np.outer(X[cl == c].T @ e[cl == c], X[cl == c].T @ e[cl == c]) for c in np.unique(cl))
        cov = xtx @ meat @ xtx * G / (G - 1) * (n - 1) / (n - 3)
        b = r["beta"][1:]
        wald = float(b @ np.linalg.inv(cov[1:, 1:]) @ b) / 2
        p = float(stats.f.sf(wald, 2, G - 1))
        amps, peaks = [], []
        ids = np.unique(cl)
        for _ in range(2000):
            take = np.concatenate([np.flatnonzero(cl == c) for c in rng.choice(ids, len(ids))])
            bb, *_ = np.linalg.lstsq(X[take], y[take], rcond=None)
            amps.append(np.hypot(bb[1], bb[2]) / abs(S_PER_K) * 1000)
            # delay falls as water warms (S_PER_K < 0), so the warmest month is the delay's minimum
            peaks.append((np.arctan2(-bb[1], -bb[2]) / w % 1) * 12)
        amp = np.hypot(b[0], b[1]) / abs(S_PER_K) * 1000
        pk = (np.arctan2(-b[0], -b[1]) / w % 1) * 12
        dp = (np.array(peaks) - pk + 6) % 12 - 6
        print(f"{label}: {n} pairs, {G} clusters; cycle {amp:.1f} mK (cluster bootstrap 95% "
              f"{np.percentile(amps, 2.5):.1f} to {np.percentile(amps, 97.5):.1f}), warmest month {pk:.1f} "
              f"(95% {pk + np.percentile(dp, 2.5):.1f} to {pk + np.percentile(dp, 97.5):.1f}); "
              f"cluster-robust Wald F(2, {G - 1}) p {p:.2g}; classical F p {r['p_season']:.2g}")  # fmt: skip


if __name__ == "__main__":
    {"pairs": pairs, "argo": argo_check, "cycle": cycle}[sys.argv[1]]()
