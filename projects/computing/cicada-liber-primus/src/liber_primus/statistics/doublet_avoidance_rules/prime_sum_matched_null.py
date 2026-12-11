"""Round #369: #368's two excesses of doublets at prime sums against a null that keeps each doublet's position in its
line or word, drawing the same position's other adjacent pairs.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.doublet_avoidance_rules.prime_sum_matched_null
"""

import os
import sys
from collections import defaultdict

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.statistics.doublet_avoidance_rules.doublets_at_prime_sums import _S, PV, TEXTS, sums, units

DRAWS = 20_000
FORMS = {"line, prime value": ("line", list(PV)), "word, index": ("word", list(range(lp.N)))}


def pairs(segs: list, reset: str, value: list[int]) -> tuple[list[tuple[int, bool, bool]], int]:
    """Return (position in the unit, doublet, prime sum through the first rune) for each pair inside a unit."""
    out = []
    for c, seen in segs:
        u = seen[reset]
        before = sums(c, u, value)[0]
        t = 0
        for j in range(len(c) - 1):
            t = 0 if j == 0 or u[j] != u[j - 1] else t + 1
            if u[j] == u[j + 1]:
                out.append((t, c[j] == c[j + 1], bool(_S[before[j]])))
    return out, sum(d for _, d, _ in out)


def matched(rows: list[tuple[int, bool, bool]], rng: np.random.Generator) -> tuple[int, int, float]:
    """Return observed hits, count and p value against the position-matched null draws."""
    at = defaultdict(list)
    need = defaultdict(int)
    hit = 0
    for t, d, p in rows:
        at[t].append(p)
        if d:
            need[t] += 1
            hit += p
    null = np.zeros(DRAWS)
    for t, n in need.items():
        null += rng.binomial(n, np.mean(at[t]), DRAWS)
    return hit, sum(need.values()), float((np.sum(null >= hit) + 1) / (DRAWS + 1))


def thin(rows: list[tuple[int, bool, bool]], n: int, rng: np.random.Generator) -> list[tuple[int, bool, bool]]:
    """Keep n of a plant's doublets at random, so its power is that of the real count."""
    keep = set(rng.permutation([i for i, r in enumerate(rows) if r[1]])[:n].tolist())
    return [(t, d and i in keep, p) for i, (t, d, p) in enumerate(rows)]


def plant(rng: np.random.Generator, seen: dict[str, list[int]], reset: str, value: list[int], leak: float) -> list[int]:
    """A uniform stream redrawing doublets, always allowed at a prime sum and at rate leak elsewhere."""
    out, s = [], 0
    u = seen[reset]
    for j in range(len(u)):
        if j and u[j] != u[j - 1]:
            s = 0
        x = int(rng.integers(lp.N))
        while j and x == out[-1] and u[j] == u[j - 1] and not _S[s] and rng.random() > leak:
            x = int(rng.integers(lp.N))
        s += value[x]
        out.append(x)
    return out


def main() -> None:
    """Test each prime-sum form against the position-matched null and print the results."""
    rng = np.random.default_rng(369)
    segs = [units(TEXTS[i]) for i in lp.UNSOLVED]
    print(f"python {sys.version.split()[0]}; draws {DRAWS}", flush=True)
    for name, (reset, value) in FORMS.items():
        got = []
        for _ in range(10):
            fake = [(plant(rng, s, reset, value, 0.43), s) for _, s in segs]
            got.append(matched(thin(pairs(fake, reset, value)[0], pairs(segs, reset, value)[1], rng), rng))
        print(
            f"control {name}: share {np.mean([g[0] / g[1] for g in got]):.3f}, p<0.005 on {sum(g[2] < 0.005 for g in got)} of 10",
            flush=True,
        )
    if os.environ.get("CONTROLS_ONLY"):
        return
    for name, (reset, value) in FORMS.items():
        hit, n, p = matched(pairs(segs, reset, value)[0], rng)
        print(f"#369 {name}: {hit} of {n}; position-matched p {p:.4f}", flush=True)
    reset, value = FORMS["line, prime value"]
    for half in (0, 1):
        hit, n, p = matched(pairs(segs[half::2], reset, value)[0], rng)
        print(f"line, prime value, segments {half} mod 2: {hit} of {n}; p {p:.4f}", flush=True)
    for i, s in zip(lp.UNSOLVED, segs, strict=True):
        hit, n, _ = matched(pairs([s], reset, value)[0], rng)
        print(f"line, prime value, segment {i}: {hit} of {n}", flush=True)


if __name__ == "__main__":
    main()
