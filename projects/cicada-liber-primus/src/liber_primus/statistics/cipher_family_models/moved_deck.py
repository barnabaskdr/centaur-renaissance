"""Round #511: a 29-card deck moved by each plaintext rune. A doublet needs sigma_a(b) = a, so doublets rest on 29 set
plaintext pairs and lag 2 on triples, LP2's shape; equal plaintext runs repeat patterns, so isomorphs price the
form.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.cipher_family_models.moved_deck
"""

import sys

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import english
from liber_primus.core import gematria as lp
from liber_primus.statistics.community_hypotheses import cipher_type_classifier as r194
from liber_primus.statistics.shared_machinery import first_departure_battery as s1

N, SIMS, LEN = lp.N, 200, 12956


def isomorphs(c: np.ndarray) -> int:
    """Battery 2's T10 with no segment reset."""
    last = np.full(N, -(10**9), dtype=np.int64)
    prev = np.empty(len(c), dtype=np.int64)
    for i, x in enumerate(c.tolist()):
        prev[i] = i - last[x]
        last[x] = i
    iso = 0
    for win in (12, 16, 20):
        idx = np.arange(len(c) - win + 1)[:, None] + np.arange(win)[None, :]
        pat = np.where(prev[idx] <= np.arange(win)[None, :], prev[idx], 0)
        pat = pat[(pat > 0).sum(axis=1) >= 3]
        _, cnt = np.unique(pat, axis=0, return_counts=True)
        iso += int(cnt[cnt >= 2].sum())
    return iso


def lag_ratio(c: np.ndarray, *, d: int) -> float:
    """Return the lag-d repeat count of c relative to its expectation from rune frequencies."""
    f = np.bincount(c, minlength=N)
    return float((c[d:] == c[:-d]).sum() / ((f * (f - 1)).sum() / (len(c) * (len(c) - 1)) * (len(c) - d)))


def permutations(pick: np.ndarray, *, rng: np.random.Generator) -> np.ndarray:
    """Random sigma_a with sigma_a(pick[a]) = a."""
    s = np.empty((N, N), dtype=np.int64)
    for a in range(N):
        s[a, np.arange(N) != pick[a]] = rng.permutation(np.delete(np.arange(N), a))
        s[a, pick[a]] = a
    return s


def fit_pairs(p: np.ndarray, *, rng: np.random.Generator) -> np.ndarray:
    """Random b_a, moved one at a time towards 86 doublets; pure rejection almost never lands near so low a count."""
    pairs = np.bincount(p[:-1] * N + p[1:], minlength=N * N).reshape(N, N)
    pick = rng.integers(0, N, size=N)
    total = int(pairs[np.arange(N), pick].sum())
    while not 76 <= total <= 96:
        a, b = int(rng.integers(N)), int(rng.integers(N))
        new = total - pairs[a, pick[a]] + pairs[a, b]
        if abs(new - 86) < abs(total - 86):
            pick[a], total = b, int(new)
    return pick


def deck(p: np.ndarray, s: np.ndarray, rng: np.random.Generator, by: str, key: np.ndarray | None = None) -> np.ndarray:
    """Encode p by moving a permutation deck with step table s, keyed by cipher or plaintext rune."""
    d, out = rng.permutation(N), np.empty(len(p), dtype=np.int64)
    for i, x in enumerate(p.tolist()):
        y = d[x]
        out[i] = y
        d = d[s[y if by == "cipher" else (x if key is None else (x + key[i]) % N)]]
    return out


def main() -> None:
    """Simulate plaintext-moved decks and compare their lag ratios, IoC and isomorph count with LP2."""
    rng = np.random.default_rng(511)
    words = english()
    flat = np.array([r for w in words for r in w])
    mark = np.zeros(len(flat), dtype=bool)
    mark[np.cumsum([len(w) for w in words])[:-1]] = True  # True where a word opens
    c, _ = s1.unsolved()
    print(
        f"LP2: r1 {lag_ratio(c, d=1):.3f} r2 {lag_ratio(c, d=2):.3f} IoC {r194.ioc(c, N):.4f} T10 {isomorphs(c)}",
        flush=True,
    )
    rows = []
    while len(rows) < SIMS:
        s0 = int(rng.integers(0, len(flat) - LEN))
        p, brk = flat[s0 : s0 + LEN], mark[s0 + 1 : s0 + LEN]
        pick = fit_pairs(p, rng=rng)
        hit = pick[p[:-1]] == p[1:]
        c1 = deck(p, permutations(pick, rng=rng), rng, "plain")
        dbl = c1[1:] == c1[:-1]
        if not (dbl == hit).all():
            raise ValueError("failed check: (dbl == hit).all()")
        rows.append(
            (
                lag_ratio(c1, d=1),
                lag_ratio(c1, d=2),
                r194.ioc(c1, N),
                isomorphs(c1),
                (dbl & ~brk).sum(),
                (dbl & brk).sum(),
            )
        )
        if len(rows) % 50 == 0:
            print(f"{len(rows)} simulations", flush=True)
    a = np.array(rows, dtype=float)
    for j, name in enumerate(("r1", "r2", "IoC", "T10", "inside words", "across breaks")):
        print(f"{name}: mean {a[:, j].mean():.3f}, min {a[:, j].min():.3f}, max {a[:, j].max():.3f}", flush=True)
    pick = rng.integers(0, N, size=N)
    s = permutations(pick, rng=rng)
    plain = flat[:LEN]
    for label, c1 in (
        ("cipher-driven", deck(plain, s, rng, "cipher")),
        ("driven by p + k", deck(plain, s, rng, "plain", rng.integers(0, N, size=LEN))),
    ):
        print(
            f"variant {label}: r1 {lag_ratio(c1, d=1):.3f} r2 {lag_ratio(c1, d=2):.3f} IoC {r194.ioc(c1, N):.4f} T10 {isomorphs(c1)}"
        )


if __name__ == "__main__":
    sys.exit(main())
