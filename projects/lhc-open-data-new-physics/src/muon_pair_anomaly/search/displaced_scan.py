"""Displaced muon-pair anomaly scan: our CATHODE (search.cathode) slid over 20 signal regions from 9 to 50 GeV, with
the reproduction's window geometry, on data/skim_disp2_2016H/. Arguments: ss|inject|os [--window K], the same-sign
control, the same-sign sample with a signal injected, or the opposite-sign target; frozen in probe.md before os runs."""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.stats import norm

from muon_pair_anomaly.search import cathode

LO, HI = 9.0, 45.0  # GeV, lowest and highest SR lower edge; sidebands then span 5-80 GeV
SR_W, SBL_W, SBH_W = 10.6 / 9.0, 9.0 / 5.0, 16.0 / 10.6  # the reproduction's SR, low and high sideband mass ratios
STEP = SR_W**0.5  # each SR overlaps the next by half its log width
CUTS = {"mu0_pt": 17.0, "mu1_pt": 8.0, "mu0_dxysig": 5.0, "mu1_dxysig": 5.0}  # lower bounds
# Back-to-back pairs pile up above 2 sqrt(17 * 8) = 23 GeV, an edge the sideband fit cannot follow (see probe.md).
DPHI_MAX = 2.0
KNOWN = (9.4, 10.4)  # GeV, the Upsilon states: an excess in an SR overlapping them is leakage, never a candidate
# The injected displaced resonance: events, mass (GeV), relative width, dimuon pT (GeV), |dxy|/sigma range.
SIG_N, SIG_MASS, SIG_WIDTH, SIG_PT, SIG_DXY = 300, 25.0, 0.015, 25.0, (20.0, 200.0)
LINE = 3.0  # Bonferroni-global Z a window must reach to be a candidate
SEED = 20261121


def windows() -> list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]]:
    """Each scan window's low sideband, signal region and high sideband, in GeV."""
    out, lo = [], LO
    while lo <= HI * (1 + 1e-9):
        hi = lo * SR_W
        out.append(((lo / SBL_W, lo), (lo, hi), (hi, hi * SBH_W)))
        lo *= STEP
    return out


def _features(c: dict[str, np.ndarray]) -> np.ndarray:
    iso = [np.log(c[f"mu{i}_pfRelIso04_all"] + 0.01) for i in (0, 1)]
    return np.stack([np.log(c["dimu_pt"]), np.log(c["mu0_dxysig"]), np.log(c["mu1_dxysig"]), *iso], axis=1)


def load(os_: bool) -> tuple[np.ndarray, np.ndarray]:
    """Mass and features (log dimuon pT, log dxy significance and log isolation of each muon) after the cuts."""
    t = pq.read_table("dl/data/skim_disp2_2016H").to_pydict()
    c = {k: np.asarray(v) for k, v in t.items()}
    dphi = np.abs((c["mu0_phi"] - c["mu1_phi"] + np.pi) % (2 * np.pi) - np.pi)
    keep = (c["os"] == os_) & (dphi < DPHI_MAX)
    for k, lo in CUTS.items():
        keep &= c[k] > lo
    return c["mass"][keep], _features(c)[keep]


def inject(m: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Add SIG_N events: a narrow resonance whose muons are far displaced, isolation taken from random data events."""
    rng = np.random.default_rng(SEED)
    ms = rng.normal(SIG_MASS, SIG_WIDTH * SIG_MASS, SIG_N)
    pt = np.log(SIG_PT) + 0.3 * rng.standard_normal(SIG_N)
    sig = rng.uniform(np.log(SIG_DXY[0]), np.log(SIG_DXY[1]), size=(SIG_N, 2))
    iso = x[rng.integers(len(x), size=SIG_N)][:, 3:]
    return np.r_[m, ms], np.r_[x, np.column_stack([pt, sig, iso])]


def _window(args: tuple[int, np.ndarray, np.ndarray]) -> tuple[int, int, int, list]:
    k, m, x = args
    torch.set_num_threads(1)
    sbl, sr, sbh = windows()[k]
    cathode.set_windows(sbl, sr=sr, sbh=sbh)
    inside = (m > sbl[0]) & (m < sbh[1])
    n_sb, n_sr, rows = cathode.run(m[inside], x[inside])
    return k, n_sb, n_sr, rows


def main() -> None:
    """Scan every window (or one, for timing) in parallel and print each window's best Z and the frozen verdict."""
    mode = sys.argv[1]
    only = int(sys.argv[3]) if len(sys.argv) == 4 and sys.argv[2] == "--window" else None
    m, x = load(mode == "os")
    if mode == "inject":
        m, x = inject(m, x)
    ws = windows()
    todo = [only] if only is not None else list(range(len(ws)))
    trials = len(ws) * sum(f < 1 for f in cathode.FPRS)
    best_global = 0.0
    with ProcessPoolExecutor(min(len(todo), max(1, (os.cpu_count() or 2) - 2))) as pool:
        for k, n_sb, n_sr, rows in pool.map(_window, [(k, m, x) for k in todo]):
            fpr, n, b, s, z = max((r for r in rows if r[0] < 1), key=lambda r: r[4])
            p_global = min(1.0, trials * norm.sf(z))
            z_global = float(norm.isf(p_global)) if p_global < 0.5 else 0.0
            sr = ws[k][1]
            known = sr[0] < KNOWN[1] and sr[1] > KNOWN[0]
            if not known:
                best_global = max(best_global, z_global)
            print(
                f"window {k:2d} SR {sr[0]:.2f}-{sr[1]:.2f} GeV: {n_sb} SB, {n_sr} SR; best at FPR {fpr:.3f}: {n} vs "
                f"{b:.1f} +- {s:.1f}, local Z {z:.2f}, global Z {z_global:.2f}{' (Upsilon window)' if known else ''}",
                flush=True,
            )
    print(f"{mode}: best global Z outside the Upsilon windows {best_global:.2f} over {trials} trials; line {LINE}")


if __name__ == "__main__":
    main() if len(sys.argv) in (2, 4) and sys.argv[1] in ("ss", "inject", "os") else sys.exit(
        "usage: displaced_scan.py ss|inject|os"
    )
