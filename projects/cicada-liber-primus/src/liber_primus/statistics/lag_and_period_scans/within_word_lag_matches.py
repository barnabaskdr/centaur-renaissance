"""Roadmap #015.27b: within-word matches at lags 2-10 against simulated ciphertext with the unsolved rune frequencies
and doublet rate, cut into the real word lengths; #015.27's within-word shuffle sits below the text's collision
rate. Also reruns #015.27 at its committed 1,000 shuffles.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.lag_and_period_scans.within_word_lag_matches
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.statistics.community_hypotheses import cheapest_untested_claims as t22

SIMS = 1000
OBSERVED = 0.0066
ALPHA = 0.05 / 9


def simulate(q: np.ndarray, *, n: int, rng: np.random.Generator) -> np.ndarray:
    """Return SIMS chains of length n: each would-be doublet is redrawn, avoiding the last rune, with probability r."""
    r = 1 - OBSERVED / float((q**2).sum())
    out = np.empty((SIMS, n), int)
    out[:, 0] = rng.choice(lp.N, SIMS, p=q)
    for i in range(1, n):
        x = rng.choice(lp.N, SIMS, p=q)
        bad = (x == out[:, i - 1]) & (rng.random(SIMS) < r)
        while bad.any():
            y = rng.choice(lp.N, int(bad.sum()), p=q)
            x[bad] = y
            bad[bad] = y == out[bad, i - 1]
        out[:, i] = x
    return out


def main() -> None:
    """Compare within-word matches at lags 2-10 with simulated ciphertext and rerun #015.27."""
    print(f"python {sys.version.split()[0]}; simulations {SIMS}; pass at p < {ALPHA:.4f} in both halves")
    t22.t27()
    rng = np.random.default_rng(2727)
    allw = [w for ws in t22.seg_words().values() for w in ws]
    half = len(allw) // 2
    for label, ws in (("first half", allw[:half]), ("second half", allw[half:])):
        flat = np.array([r for w in ws for r in w])
        q = np.bincount(flat, minlength=lp.N) / len(flat)
        sims = simulate(q=q, n=len(flat), rng=rng)
        cuts = np.cumsum([len(w) for w in ws])[:-1]
        sim_words = [[list(x) for x in np.split(s, cuts)] for s in sims]
        print(f"T27b {label}: {len(ws)} words; simulated doublet rate {(sims[:, 1:] == sims[:, :-1]).mean():.4f}")
        for d in range(2, 11):
            obs = t22.within_rate(ws, d=d)
            nul = np.array([t22.within_rate(sw, d=d) for sw in sim_words])
            p = min(1.0, 2 * min((nul >= obs).mean(), (nul <= obs).mean()))
            print(
                f"   lag {d:2d}: {obs:.4f} against {nul.mean():.4f} (sd {nul.std():.4f}); p {p:.3f}; pass {p < ALPHA}"
            )


if __name__ == "__main__":
    main()
