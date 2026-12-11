"""Round #305: the match rate of the rune after each pair of identical preceding cipher n-grams (n = 3, 4, 5) within
segments 7–15, as z against within-segment rune shuffles, beside SHA-256 context-hash plants on rune-spelt English.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.community_hypotheses.self_synchronising_ngrams
"""

import hashlib
import sys
from collections import Counter, defaultdict

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

NS, SHUFFLES, LINE, RATE = (3, 4, 5), 1000, 3.5, 0.81


def rate(segs: list[np.ndarray], n: int) -> float:
    """Return the match rate of the rune after each repeated pair of identical preceding n-grams."""
    groups: dict[tuple, Counter] = defaultdict(Counter)
    for s in segs:
        for i in range(n, len(s)):
            groups[tuple(s[i - n : i].tolist())][int(s[i])] += 1
    pairs = match = 0
    for g in groups.values():
        m = sum(g.values())
        pairs += m * (m - 1) // 2
        match += sum(v * (v - 1) // 2 for v in g.values())
    return match / pairs if pairs else float("nan")


def key(ctx: list[int], j: int) -> int:
    """Return a context-hash key: the first SHA-256 byte of the context and index j, mod N."""
    return hashlib.sha256(b"DIVINITY" + bytes(ctx) + bytes([j])).digest()[0] % lp.N


def plant(plain: list[list[int]], n: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Encipher plain with the self-synchronising context-hash key, redrawing on doublets."""
    out = []
    for p in plain:
        c: list[int] = []
        for x in p:
            j, y = 0, (x + key(c[-n:], 0)) % lp.N
            while c and y == c[-1] and rng.random() < RATE:
                j += 1
                y = (x + key(c[-n:], j)) % lp.N
            c.append(y)
        out.append(np.array(c))
    return out


def z(segs: list[np.ndarray], n: int, rng: np.random.Generator) -> tuple[float, float]:
    """Return the match rate and its z against within-segment rune shuffles."""
    r = rate(segs=segs, n=n)
    null = [rate(segs=[rng.permutation(s) for s in segs], n=n) for _ in range(SHUFFLES)]
    return r, (r - float(np.nanmean(null))) / float(np.nanstd(null))


def main() -> None:
    """Plant context-hash ciphers on rune-spelt English as controls, then test the real segments."""
    rng = np.random.default_rng(305)
    segs = [np.array([r for w in lp.segments()[i][0] for r in w]) for i in lp.UNSOLVED]
    flat = [r for w in k1.texts()["Guest, Mabinogion"] for r in w]
    plain, a = [], 0
    for s in segs:
        plain.append(flat[a : a + len(s)])
        a += len(s)
    print(f"python {sys.version.split()[0]}; runes {sum(map(len, segs))}", flush=True)
    for n in NS:
        pr, pz = z(segs=plant(plain=plain, n=n, rng=rng), n=n, rng=rng)
        rr, rz = z(segs=segs, n=n, rng=rng)
        counts = pz >= LINE
        print(
            f"#305 n={n}: plant rate {pr:.4f} z {pz:.2f} (counts {counts}); real rate {rr:.4f} z {rz:.2f}; hit {counts and rz >= LINE}"
        )


if __name__ == "__main__":
    main()
