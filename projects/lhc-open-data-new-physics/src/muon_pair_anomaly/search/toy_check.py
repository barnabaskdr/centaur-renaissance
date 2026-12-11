"""Check cathode.py on a toy before the freeze: a falling mass spectrum whose three features drift with mass, plus N
injected events at 9.8 GeV with harder pT and smaller IP3D. Arguments: N, 0 for the null or 250 for the injection."""

import sys

import numpy as np

from muon_pair_anomaly.search import cathode

NB = 60_000


def _toy(nsig: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    m = 5 + rng.exponential(4.0, NB * 2)
    m = m[m < 16][:NB]
    u = (m - 10.5) / 5.5
    x = np.stack([rng.normal(3.0 + 0.2 * u, 0.5), rng.normal(-4 + 0.3 * u, 1.0), rng.normal(-4 + 0.1 * u, 1.0)], 1)
    x[:, 2] += 0.15 * x[:, 1]
    ms = rng.normal(9.8, 0.1, nsig)
    xs = np.stack([rng.normal(4.0, 0.15, nsig), rng.normal(-6.5, 0.3, nsig), rng.normal(-6.5, 0.3, nsig)], 1)
    return np.r_[m, ms], np.r_[x, xs]


if __name__ == "__main__":
    n = int(sys.argv[1])
    sys.argv = ["cathode.py", "os"]
    cathode.main(load=lambda _os: _toy(nsig=n))
