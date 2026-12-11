"""Roadmap #004.4: can a non-additive cipher with a text-independent key give the unsolved doublet share (0.0066)? A
periodic key makes each column monoalphabetic; a transposition then additive key is bounded by the rarest lag-w
step; for c = s_k(p) with iid keys the doublet rate is trace(A^T P A), A doubly stochastic, P the bigram matrix.
Usage: lab.py run cicada-liber-primus liber_primus.bounds.other_ciphers.non_additive_key
"""

import re
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment, linprog

from liber_primus.bounds.additive_keys.marker_rune import BOOK, runes
from liber_primus.core import gematria as lp

N = 29
OBS = 0.0066
STARTS = 40
ITERS = 3000
FLAT_STARTS = 8
FLAT_ITERS = 400


def book_stream():
    """Return the Pride and Prejudice text as one rune array."""
    text = BOOK.read_text(encoding="utf-8")
    body = text[text.index("*** START") : text.index("*** END")].upper()
    return np.array([r for w in re.findall(r"[A-Z]+", body[body.index("\n") :]) for r in runes(w)])


def bigrams(s, *, lag=1):
    """Return the normalised rune bigram matrix at a given lag."""
    m = np.zeros((N, N))
    np.add.at(m, (s[:-lag], s[lag:]), 1)
    return m / m.sum()


def frank_wolfe(p, *, a):
    """Minimise the doublet trace over doubly stochastic tables by Frank-Wolfe with assignment steps."""
    s = p + p.T
    for t in range(ITERS):
        grad = s @ a
        r, c = linear_sum_assignment(grad)
        v = np.zeros_like(a)
        v[r, c] = 1
        a += 2 / (t + 3) * (v - a)
    return float(np.trace(a.T @ p @ a)), a


def flat_doublet_min(p, *, f, a, iters):
    """Frank-Wolfe for min trace(A^T P A) over doubly stochastic A with flat ciphertext unigrams f^T A = 1/29."""
    eq = np.zeros((3 * N, N * N))
    for r in range(N):
        eq[r, r * N : (r + 1) * N] = 1  # rows sum to 1
        eq[N + r, r::N] = 1  # columns sum to 1
        eq[2 * N + r, r::N] = f  # ciphertext rune r has share 1/29
    rhs = np.r_[np.ones(2 * N), np.full(N, 1 / N)]
    s = p + p.T
    for t in range(iters):
        v = linprog((s @ a).ravel(), A_eq=eq, b_eq=rhs, bounds=(0, None), method="highs").x.reshape(N, N)
        a += 2 / (t + 3) * (v - a)
    return a


def main():
    """Test the periodic-key, transposition and iid-key cases against the unsolved pages."""
    segs = lp.segments()
    unsolved = [np.array([r for w in segs[i][0] for r in w]) for i in lp.UNSOLVED]
    plain = np.array([r for ws in lp.plain_segments() for w in ws for r in w])
    book = book_stream()
    print(
        f"python {sys.version.split()[0]}; solved plaintext {len(plain)} runes, Pride and Prejudice {len(book)} runes"
    )

    cols = [lp.ioc(np.concatenate([u[j::L] for u in unsolved])) for L in range(1, 31) for j in range(L)]
    print(
        f"(1) periodic key, any table: each column monoalphabetic, so column IoC would be the plaintext's "
        f"{lp.ioc(plain):.3f} (solved) / {lp.ioc(book):.3f} (book); observed column IoC over periods 1-30 "
        f"{min(cols):.3f}-{max(cols):.3f}"
    )

    for name, s in (("solved", plain), ("book", book)):
        mins = [(float(np.min(np.bincount((s[w:] - s[:-w]) % N, minlength=N) / (len(s) - w))), w) for w in range(2, 61)]
        lo, w = min(mins)
        f = np.bincount(s, minlength=N) / len(s)
        indep = min(float(sum(f[x] * f[(x + d) % N] for x in range(N))) for d in range(N))
        print(
            f"(2) transposition then additive key, {name}: rarest lag-w plaintext step over w 2-60 is {lo:.4f} "
            f"(w {w}); for independent pairs {indep:.4f}; observed doublet share {OBS}"
        )

    obs = np.sum([np.histogram2d(u[:-1], u[1:], bins=N, range=[[0, N], [0, N]])[0] for u in unsolved], axis=0)
    rng = np.random.default_rng(seed=3301)
    for name, s in (("solved", plain), ("book", book)):
        p = bigrams(s)
        best = []
        for _ in range(STARTS):
            a = rng.dirichlet(np.ones(N), size=N)
            for _ in range(50):  # Sinkhorn to a doubly stochastic start
                a /= a.sum(axis=1, keepdims=True)
                a /= a.sum(axis=0, keepdims=True)
            best.append(frank_wolfe(p, a=a))
        f, a = min(best, key=lambda x: x[0])
        print(
            f"(3) keyed table, iid key, {name} bigrams: lowest doublet share found {f:.4f} over {STARTS} starts "
            f"(uniform key 1/29 = {1 / N:.4f}; plaintext doublets {float(np.trace(p)):.4f}); "
            f"median start-optimum {np.median([b[0] for b in best]):.4f}; ciphertext unigram IoC there "
            f"{float(N * np.sum((np.bincount(s, minlength=N) / len(s) @ a) ** 2)):.3f}"
        )
        f = np.bincount(s, minlength=N) / len(s)
        flat = [flat_doublet_min(p, f=f, a=np.full((N, N), 1 / N) + 0.0, iters=FLAT_ITERS)]
        for _ in range(FLAT_STARTS - 1):
            a0 = rng.dirichlet(np.ones(N), size=N)
            for _ in range(50):
                a0 /= a0.sum(axis=1, keepdims=True)
                a0 /= a0.sum(axis=0, keepdims=True)
            flat.append(flat_doublet_min(p, f=f, a=0.5 * a0 + 0.5 / N, iters=FLAT_ITERS))
        q = [a.T @ p @ a for a in flat]
        k = int(np.argmin([np.trace(x) for x in q]))
        print(
            f"    with flat ciphertext unigrams: lowest doublet share {float(np.trace(q[k])):.4f} over {FLAT_STARTS} "
            f"starts (median {np.median([np.trace(x) for x in q]):.4f}); bigram IoC there "
            f"{float(N * N * np.sum(q[k] ** 2)):.4f}, observed {float(N * N * np.sum((obs / obs.sum()) ** 2)):.4f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
