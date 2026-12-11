"""Reach of the frozen displaced-pair scan: narrow resonances of decreasing size injected into the same-sign sample,
each fitted only in the windows holding its mass, with the scan's selection, CATHODE, trials and line unchanged.
Arguments: MASS_GEV DXY_LO DXY_HI N [N ...]; stops at the first N whose best holding window is below the line"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import norm

from muon_pair_anomaly.search import cathode
from muon_pair_anomaly.search import displaced_scan as scan


def inject(m: np.ndarray, x: np.ndarray, mass: float, dxy: tuple[float, float], n: int) -> tuple[np.ndarray, ...]:
    """scan.inject with the mass, |dxy|/sigma range and size as arguments."""
    rng = np.random.default_rng(scan.SEED)
    ms = rng.normal(mass, scan.SIG_WIDTH * mass, n)
    pt = np.log(scan.SIG_PT) + 0.3 * rng.standard_normal(n)
    sig = rng.uniform(np.log(dxy[0]), np.log(dxy[1]), size=(n, 2))
    iso = x[rng.integers(len(x), size=n)][:, 3:]
    return np.r_[m, ms], np.r_[x, np.column_stack([pt, sig, iso])]


def main() -> None:
    """Print the global Z of each injected signal size until one falls below the line."""
    mass, lo, hi = (float(a) for a in sys.argv[1:4])
    sizes = [int(a) for a in sys.argv[4:]]
    m0, x0 = scan.load(False)
    ws = scan.windows()
    holding = [k for k, w in enumerate(ws) if w[1][0] < mass < w[1][1]]
    trials = len(ws) * sum(f < 1 for f in cathode.FPRS)
    for n in sizes:
        m, x = inject(m0, x0, mass, (lo, hi), n)
        with ProcessPoolExecutor(min(len(holding), max(1, (os.cpu_count() or 2) - 2))) as pool:
            res = list(pool.map(scan._window, [(k, m, x) for k in holding]))
        best = 0.0
        for k, _, _, rows in res:
            fpr, obs, b, s, z = max((r for r in rows if r[0] < 1), key=lambda r: r[4])
            p = min(1.0, trials * norm.sf(z))
            zg = float(norm.isf(p)) if p < 0.5 else 0.0
            best = max(best, zg)
            print(f"mass {mass} dxy {lo}-{hi} N {n} window {k}: FPR {fpr:.3f} {obs} vs {b:.1f} +- {s:.1f}, "
                  f"local Z {z:.2f}, global Z {zg:.2f}", flush=True)  # fmt: skip
        found = best >= scan.LINE
        print(f"RESULT mass {mass} dxy {lo}-{hi} N {n}: best global Z {best:.2f} {'found' if found else 'missed'}")
        if not found:
            break


if __name__ == "__main__":
    main()
