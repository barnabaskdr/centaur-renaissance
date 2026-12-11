"""Displaced J/psi candle: the frozen displaced selection and five-feature CATHODE on one window centred on the J/psi
(3.097 GeV) in the low-mass re-skim, per period. `os H|G` runs the target, `ss H|G` the same-sign control; the
verdict lines are frozen in probe.md, and the lifetime ratio compares pairs with both muons past 5 and past 3 sigma."""

import sys

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.stats import norm

from muon_pair_anomaly.search import cathode
from muon_pair_anomaly.search import displaced_scan as scan

JPSI, PSI2S = 3.097, 3.686  # GeV
R = scan.SR_W  # SR and each sideband span this mass ratio, the scan's SR width
SR = (JPSI / R**0.5, JPSI * R**0.5)
SBL, SBH = (SR[0] / R, SR[0]), (SR[1], SR[1] * R)
MASK = (3.58, 3.80)  # GeV, psi(2S) out of the high sideband
LINE = 3.0  # rung-corrected Z the J/psi window must reach in each period; also the same-sign ceiling
RATIO_MIN = 0.3  # J/psi yield with both muons past 5 sigma over past 3 sigma; resolution alone gives under 1e-3


def _load(*, os_: bool, period: str, dxy_min: float) -> tuple[np.ndarray, np.ndarray]:
    c = {k: np.asarray(v) for k, v in pq.read_table(f"dl/data/skim_lowmass_2016{period}").to_pydict().items()}
    dphi = np.abs((c["mu0_phi"] - c["mu1_phi"] + np.pi) % (2 * np.pi) - np.pi)
    keep = (c["os"] == os_) & (dphi < scan.DPHI_MAX) & (c["mass"] > SBL[0]) & (c["mass"] < SBH[1])
    for k, lo in scan.CUTS.items():
        keep &= c[k] > (dxy_min if k.endswith("dxysig") else lo)
    return c["mass"][keep], scan._features(c)[keep]


def _yield(m: np.ndarray) -> float:
    n = float(((m > SR[0]) & (m < SR[1])).sum())
    b, _ = cathode._sr_bkg(m[(m < SR[0]) | (m > SR[1])])
    return n - b


def main() -> None:
    """Run one sign and period, print every FPR rung, the rung-corrected Z, the lifetime ratio and the verdict."""
    mode, period = sys.argv[1], sys.argv[2]
    torch.manual_seed(cathode.SEED)
    cathode.set_windows(SBL, sr=SR, sbh=SBH, mask=MASK)
    m, x = _load(os_=mode == "os", period=period, dxy_min=scan.CUTS["mu0_dxysig"])
    n_sb, n_sr, rows = cathode.run(m, x)
    print(f"{mode} 2016{period}: SR {SR[0]:.3f}-{SR[1]:.3f} GeV, {n_sb} SB, {n_sr} SR", flush=True)
    for fpr, n, b, s, z in rows:
        print(f"  FPR {fpr:.3f}: {n} vs {b:.1f} +- {s:.1f}, Z {z:.2f}")
    rungs = sum(f < 1 for f in cathode.FPRS)
    fpr, n, b, s, z = max((r for r in rows if r[0] < 1), key=lambda r: r[4])
    zc = float(norm.isf(min(0.5, rungs * norm.sf(z))))
    print(f"{mode} 2016{period}: best at FPR {fpr:.3f}, local Z {z:.2f}, rung-corrected Z {zc:.2f}, line {LINE}")
    if mode == "os":
        m3, _ = _load(os_=True, period=period, dxy_min=0.0)
        y5, y3 = _yield(m), _yield(m3)
        ratio = y5 / y3 if y3 > 0 else float("nan")
        print(f"os 2016{period}: J/psi yield {y5:.1f} past 5 sigma, {y3:.1f} past the skim's 3; ratio {ratio:.3f}")
        print(f"os 2016{period} verdict: {'PASS' if zc >= LINE and ratio >= RATIO_MIN else 'FAIL'}")
    else:
        print(f"ss 2016{period} control: {'void' if zc >= LINE else 'not void'}")


if __name__ == "__main__":
    ok = len(sys.argv) == 3 and sys.argv[1] in ("os", "ss") and sys.argv[2] in ("H", "G")
    main() if ok else sys.exit("usage: jpsi_candle.py os|ss H|G")
