"""Roadmap #004.4 frontier: key-selected tables c = s_k(p) with iid keys give ciphertext bigrams Q = A^T P A, A doubly
stochastic with flat unigrams. Frank-Wolfe minimises bigram IoC + lambda x doublet rate over a lambda sweep; each
table is scored by multinomial samples of the observed pair count. Rule: docs/rounds/004.md.
Usage: lab.py run cicada-liber-primus liber_primus.bounds.other_ciphers.bigram_frontier
"""

import sys

import numpy as np
from scipy.optimize import linprog

from liber_primus.bounds.other_ciphers.non_additive_key import N, bigrams, book_stream
from liber_primus.core import gematria as lp

LAMBDAS = (0.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 1000.0)
STARTS = 3
ITERS = 300
SIMS = 1000


def constraints(f):
    """Return the equality constraints on a table: row sums, column sums and flat unigrams."""
    eq = np.zeros((3 * N, N * N))
    for r in range(N):
        eq[r, r * N : (r + 1) * N] = 1
        eq[N + r, r::N] = 1
        eq[2 * N + r, r::N] = f
    return eq, np.r_[np.ones(2 * N), np.full(N, 1 / N)]


def frontier_point(p, *, eq, rhs, a, lam):
    """Run Frank-Wolfe steps for one lambda and return the resulting table."""
    for t in range(ITERS):
        q = a.T @ p @ a
        grad = 2 * N * N * (p @ a @ q.T + p.T @ a @ q) + lam * (p + p.T) @ a
        v = linprog(grad.ravel(), A_eq=eq, b_eq=rhs, bounds=(0, None), method="highs").x.reshape(N, N)
        a += 2 / (t + 3) * (v - a)
    return a


def main():
    """Sweep lambda for the frontier and score each table against the observed pair counts."""
    segs = lp.segments()
    unsolved = [np.array([r for w in segs[i][0] for r in w]) for i in lp.UNSOLVED]
    obs = np.sum([np.histogram2d(u[:-1], u[1:], bins=N, range=[[0, N], [0, N]])[0] for u in unsolved], axis=0)
    n = int(obs.sum())
    obs_d, obs_ioc = float(np.trace(obs)) / n, float(N * N * np.sum((obs / n) ** 2))
    plain = np.array([r for ws in lp.plain_segments() for w in ws for r in w])
    print(f"python {sys.version.split()[0]}; observed pairs {n}: doublet share {obs_d:.4f}, bigram IoC {obs_ioc:.4f}")
    rng = np.random.default_rng(seed=3301)
    for name, s in (("solved", plain), ("book", book_stream())):
        p = bigrams(s)
        eq, rhs = constraints(np.bincount(s, minlength=N) / len(s))
        rows = []
        for lam in LAMBDAS:
            for k in range(STARTS):
                a0 = rng.dirichlet(np.ones(N), size=N)
                for _ in range(50):
                    a0 /= a0.sum(axis=1, keepdims=True)
                    a0 /= a0.sum(axis=0, keepdims=True)
                a = frontier_point(p, eq=eq, rhs=rhs, a=0.5 * a0 + 0.5 / N if k else np.full((N, N), 1 / N), lam=lam)
                q = a.T @ p @ a
                q = np.clip(q, 0, None) / q.sum()
                draws = rng.multinomial(n, q.ravel(), size=SIMS) / n
                sd = draws[:, :: N + 1].sum(axis=1)
                si = N * N * np.sum(draws**2, axis=1)
                d_lo, d_hi = np.percentile(sd, [2.5, 97.5])
                i_lo, i_hi = np.percentile(si, [2.5, 97.5])
                ok = d_lo <= obs_d <= d_hi and i_lo <= obs_ioc <= i_hi
                rows.append((float(np.trace(q)), float(N * N * np.sum(q**2)), d_lo, d_hi, i_lo, i_hi, ok, lam))
        rows.sort()
        print(f"{name} bigrams: {len(rows)} frontier tables ({len(LAMBDAS)} lambdas x {STARTS} starts)")
        for r in rows:
            print(
                f"   lambda {r[7]:6.0f}: doublet {r[0]:.4f} [sim 95% {r[2]:.4f}-{r[3]:.4f}], bigram IoC {r[1]:.4f} "
                f"[sim 95% {r[4]:.4f}-{r[5]:.4f}]; both observed values inside: {r[6]}"
            )
        print(
            f"{name}: tables matching both observed statistics {sum(r[6] for r in rows)}; family "
            f"{'kept' if any(r[6] for r in rows) else 'excluded'}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
