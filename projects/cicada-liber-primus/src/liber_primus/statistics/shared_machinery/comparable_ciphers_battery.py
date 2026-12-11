"""Roadmap #007, battery 2: tests drawn from comparable ciphers (Z340, Copiale, Chaocipher, Voynich, randomness
suites). Part A runs against battery 1's doublet-matched null, part B against bigram-exact shuffles; fitted-Markov
surrogates flagged the #003.1 control and were dropped. Each part is held at a family-wise 0.5%.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.shared_machinery.comparable_ciphers_battery
"""

import itertools
import sys

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import english
from liber_primus.core import gematria as lp
from liber_primus.statistics.shared_machinery import first_departure_battery as s1

N = lp.N
Q = 0.995
CHAO_RUNS = 20


def within(lay: s1.Layout, lag: int) -> np.ndarray:
    """Return the mask of positions whose lagged neighbour lies in the same segment."""
    return lay.seg[lag:] == lay.seg[:-lag]


def lines(lay: s1.Layout) -> list[np.ndarray]:
    """Return the index arrays of each line of the layout."""
    starts = np.flatnonzero(lay.line_start)
    return [np.arange(a, b) for a, b in zip(starts, np.r_[starts[1:], len(lay.seg)], strict=True)]


def stats_a(c: np.ndarray, lay: s1.Layout) -> dict[str, float]:
    """Return the part A statistics of a ciphertext."""
    out = {}
    m1, m3 = within(lay, 1), within(lay, 3)
    a, b = c[:-1][m1], c[1:][m1]
    best = 0.0
    for lam in range(2, N):
        best = max(best, s1.chi2_flat(np.bincount((b - lam * a) % N, minlength=N).astype(float)))
    out["T2a max over λ of c(i+1) − λ·c(i) mod 29"] = best
    w, x, y, z = c[:-3][m3], c[1:-2][m3], c[2:-1][m3], c[3:][m3]
    out["T5 ABAB alternations"] = float(((w == y) & (x == z) & (w != x)).sum())
    succ = np.zeros((N, N))
    np.add.at(succ, (a, b), 1)
    succ[np.arange(N), np.arange(N)] = 0
    for name, mat in (("T4a successor", succ), ("T4b predecessor", succ.T)):
        v = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
        cos = v @ v.T
        np.fill_diagonal(cos, -1)
        out[f"{name} context: max cosine between two runes"] = float(cos.max())
    edges = np.array([1, 2, 3, 6, 11, 21, 41, 81, 10**6])
    gap = 0.0
    for r in range(N):
        g = np.concatenate([np.diff(np.flatnonzero(c[lay.seg == s] == r)) for s in np.unique(lay.seg)])
        f = (c == r).mean()
        if len(g) and f:
            ref = np.diff(1 - (1 - f) ** (edges - 1)) * len(g)
            gap += float(((np.histogram(g, bins=edges)[0] - ref) ** 2 / np.maximum(ref, 1e-9)).sum())
    out["T9 per-rune gap profiles"] = gap
    last = np.zeros(N, dtype=np.int64) - 10**9
    prev = np.empty(len(c), dtype=np.int64)
    seg_start = set((np.r_[0, np.flatnonzero(lay.seg[1:] != lay.seg[:-1]) + 1]).tolist())
    for i in range(len(c)):
        if i in seg_start:
            last[:] = -(10**9)
        prev[i] = i - last[c[i]]
        last[c[i]] = i
    iso = 0
    for win in (12, 16, 20):
        idx = np.arange(len(c) - win + 1)[:, None] + np.arange(win)[None, :]
        ok = lay.seg[idx[:, 0]] == lay.seg[idx[:, -1]]
        pat = np.where(prev[idx] <= np.arange(win)[None, :], prev[idx], 0)[ok]
        pat = pat[(pat > 0).sum(axis=1) >= 3]
        _, cnt = np.unique(pat, axis=0, return_counts=True)
        iso += int(cnt[cnt >= 2].sum())
    out["T10 isomorph windows (12, 16, 20 runes, 3+ repeats)"] = float(iso)
    start = np.flatnonzero(lay.word_start)
    end = np.r_[start[1:], len(c)]
    from_start, from_end = np.zeros(len(c), dtype=int), np.zeros(len(c), dtype=int)
    for s, e in zip(start, end, strict=True):
        from_start[s:e] = np.minimum(np.arange(e - s), 4)
        from_end[s:e] = np.minimum(np.arange(e - s)[::-1], 3)
    for name, pos, k in (
        ("T7a rune by index from word start", from_start, 5),
        ("T7b by index from word end", from_end, 4),
    ):
        t = np.zeros((k, N))
        np.add.at(t, (pos, c), 1)
        out[name] = s1.chi2_table(t)
    ends = np.r_[lay.line_start[1:], True]
    t = np.zeros((2, N))
    np.add.at(t, (ends.astype(int), c), 1)
    out["T6 rune at line ends"] = s1.chi2_table(t)
    vert = 0
    ls = lines(lay)
    for p, q in itertools.pairwise(ls):
        if lay.seg[p[0]] == lay.seg[q[0]]:
            n = min(len(p), len(q))
            vert += int((c[p[:n]] == c[q[:n]]).sum())
    out["T1c vertical coincidences between consecutive lines"] = float(vert)
    pos = np.concatenate([np.arange((lay.seg == s).sum()) / (lay.seg == s).sum() for s in np.unique(lay.seg)])
    dbl = np.r_[False, m1 & (c[1:] == c[:-1])]
    out["T11 doublet position in segment (correlation)"] = float(np.corrcoef(dbl.astype(float), pos)[0, 1])
    return out


def stats_b(c: np.ndarray, lay: s1.Layout) -> dict[str, float]:
    """Return the part B statistics of order 2 and longer structure."""
    out = {}
    m2, m3 = within(lay, 2), within(lay, 3)
    x, y, z = c[:-2][m2], c[1:-1][m2], c[2:][m2]
    h = s1.entropy
    out["T3a I(c1; c3 | c2)"] = (
        h(np.bincount(x * N + y, minlength=N**2))
        + h(np.bincount(y * N + z, minlength=N**2))
        - h(np.bincount(y, minlength=N))
        - h(np.bincount((x * N + y) * N + z, minlength=N**3))
    )
    w, x3, y3, z3 = c[:-3][m3], c[1:-2][m3], c[2:-1][m3], c[3:][m3]
    mid = x3 * N + y3
    out["T3b I(c1; c4 | c2 c3)"] = (
        h(np.bincount(w * N**2 + mid, minlength=N**3))
        + h(np.bincount(mid * N + z3, minlength=N**3))
        - h(np.bincount(mid, minlength=N**2))
        - h(np.bincount((w * N**2 + mid) * N + z3, minlength=N**4))
    )
    best = 0.0
    for lam in range(1, N):
        base = (z - lam * y) % N
        for mu in range(1, N):
            best = max(best, s1.chi2_flat(np.bincount((base - mu * x) % N, minlength=N).astype(float)))
    out["T2b max over λ, μ of c(i+2) − λ·c(i+1) − μ·c(i) mod 29"] = best
    reps = []
    for p in range(2, 61):
        m = lay.seg[p + 1 :] == lay.seg[: -(p + 1)]
        a0, a1 = c[: -(p + 1)], c[1:-p]
        b0, b1 = c[p:-1], c[p + 1 :]
        reps.append(int(((a0 == b0) & (a1 == b1) & m).sum()))
    out["T1a max over periods 2-60 of repeated bigrams"] = float(max(reps))
    out["T1b repeated bigrams summed over periods 2-60"] = float(sum(reps))
    return out


def chaocipher(plain: list[int], *, left: list[int], right: list[int]) -> list[int]:
    """Byrne's Chaocipher; the nadir is position n // 2 (13 of 26, and 14 of 29 runes)."""
    nadir = len(left) // 2 + 1
    out = []
    for p in plain:
        i = right.index(p)
        c = left[i]
        out.append(c)
        left = left[i:] + left[:i]
        left = [left[0], *left[2:nadir], left[1], *left[nadir:]]
        j = right.index(p)
        right = right[j + 1 :] + right[: j + 1]
        right = right[:2] + right[3:nadir] + [right[2]] + right[nadir:]
    return out


def main() -> None:
    """Run both parts against their nulls with English and Chaocipher controls."""
    c, lay = s1.unsolved()
    print(f"python {sys.version.split()[0]}; unsolved runes {len(c)}; family-wise {1 - Q:.1%} per part")
    ctl = s1.english_controls(lay=lay)
    clay = s1.control_layout(lay=lay, ws=ctl.pop("_ws"))
    ok = True
    for part, fn, euler in (("A", stats_a, False), ("B′", stats_b, True)):
        flags = {}
        for i, (name, text) in enumerate(ctl.items()):
            flags[name] = s1.battery(
                name=f"part {part} control {name}",
                c=text,
                lay=clay,
                n_null=s1.CONTROL_NULL,
                seed=500 + 100 * i,
                fn=fn,
                euler=euler,
                q=Q,
            )[2]
        good = flags["C3 substitution"] and not flags["C1 uniform key, skip"]
        ok &= good
        print(
            f"\npart {part} calibration: C3 flagged {flags['C3 substitution']}, C1 flagged "
            f"{flags['C1 uniform key, skip']}, C2 flagged {flags['C2 totient-prime key, skip']} → "
            f"{'interpretable' if good else 'NOT INTERPRETABLE'}"
        )
        z, fam, _ = s1.battery(
            name=f"part {part} unsolved pages", c=c, lay=lay, n_null=s1.NULL, seed=9301, fn=fn, euler=euler, q=Q
        )
        s1.halves(c=c, lay=lay, z=z, fam=fam, fn=fn, euler=euler)
    print(f"\nboth parts interpretable: {ok}")
    plain = [r for w in english() for r in w][: len(c)]
    rng = np.random.default_rng(29)
    shares = []
    for _ in range(CHAO_RUNS):
        out = chaocipher(plain=plain, left=rng.permutation(N).tolist(), right=rng.permutation(N).tolist())
        shares.append(float(np.mean(np.diff(out) == 0)))
    obs = float(np.mean(c[1:][within(lay, 1)] == c[:-1][within(lay, 1)]))
    print(
        f"Chaocipher-29 on English, {CHAO_RUNS} runs: doublet share {min(shares):.4f}–{max(shares):.4f} "
        f"(1/29 = {1 / N:.4f}); unsolved pages {obs:.4f} → compatible: {min(shares) <= obs <= max(shares)}"
    )


if __name__ == "__main__":
    main()
