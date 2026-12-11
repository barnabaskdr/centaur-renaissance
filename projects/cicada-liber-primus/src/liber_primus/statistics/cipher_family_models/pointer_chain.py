"""Round #407: a book-pointer chain, c_i = c_(i-1) + s_i d_i, d_i the distance to the plaintext rune's next occurrence
in a book. A run of named multipliers s_n turns the cipher's steps into d_i, whose residues decay as a book
predicts.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.cipher_family_models.pointer_chain
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import OFFSETS, PLAIN
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.statistics.doublet_avoidance_rules.doublets_at_prime_sums import TEXTS, units

M, LENGTH, NULLS = lp.N, OFFSETS + 4000, 20
INV = np.array([0] + [pow(a, -1, M) for a in range(1, M)], dtype=np.int64)
P = np.array(lp.primes(LENGTH), dtype=np.int64)
STREAMS = {"phi(p_n)": (P - 1) % M, "p_n": P % M} | {w: np.resize(np.array(runes(w)), LENGTH) for w in k1.PRIMERS}


def book(name: str) -> np.ndarray:
    """Return a Gutenberg book as an array of rune indices built from its A-Z letters."""
    text = (lp.RAW / "gutenberg" / f"{name}.txt").read_text(encoding="utf-8", errors="ignore").upper()
    return np.array(runes("".join(ch for ch in text if "A" <= ch <= "Z")), dtype=np.int64)


def distances(plain: list[int], *, text: np.ndarray, rng: np.random.Generator) -> list[int]:
    """The pointer walks forward through the book, wrapping, from a random start."""
    at, out = int(rng.integers(0, len(text) // 2)), []
    where = {r: np.flatnonzero(text == r) for r in range(M)}
    for p in plain:
        pos = where[p]
        j = int(np.searchsorted(pos, at, side="right"))
        nxt = int(pos[j]) if j < len(pos) else int(pos[0]) + len(text)
        out.append(nxt - at)
        at = nxt % len(text)
    return out


def table(d: list[int]) -> np.ndarray:
    """Return the log2 likelihood-ratio table of distance residues mod M, with add-one smoothing."""
    n = np.bincount(np.array(d) % M, minlength=M) + 1.0
    return np.log2(n / n.sum() * M)


def scores(c: np.ndarray, s: np.ndarray, sign: int, llr: np.ndarray) -> np.ndarray:
    """Mean predicted log-ratio of d_i per offset, positions with a zero multiplier left out."""
    step = sign * (c[1:] - c[:-1])
    win = np.lib.stride_tricks.sliding_window_view(s, len(step))[:OFFSETS]
    return (llr[(step[None, :] * INV[win]) % M] * (win != 0)).sum(axis=1) / (win != 0).sum(axis=1)


def judge(item: tuple) -> tuple[float, float, str, int]:
    """The offset maximum against permuted copies, which keep the steps and lose their order."""
    c, name, sign, llr, seed = item
    rng = np.random.default_rng(seed)
    v = float(scores(c, STREAMS[name], sign, llr).max())
    ns = [float(scores(np.array(dshuffle(c, rng=rng)), STREAMS[name], sign, llr).max()) for _ in range(NULLS)]
    return v, float((v - np.mean(ns)) / np.std(ns, ddof=1)), name, max(ns) < v


def main() -> None:
    """Build the book-distance table, then test the multiplier streams on planted controls."""
    rng = np.random.default_rng(407)
    train = [r for seg in PLAIN for r in seg]
    llr = table(distances(train, text=book("pg10"), rng=rng))
    print(f"python {sys.version.split()[0]}; predicted d=0 share {2.0 ** llr[0] / M:.4f}", flush=True)
    print(f"predicted shares, residues 0-8: {np.round(2.0 ** llr[:9] / M, 4)}", flush=True)
    emerson = book("pg2944")
    with ProcessPoolExecutor(max_workers=8) as pool:
        for name in ("phi(p_n)", "p_n", "DIVINITY"):
            jobs = []
            for a in range(10):
                off = int(rng.integers(0, 4000))
                d = np.array(distances(PLAIN[3], text=emerson, rng=rng))
                c = np.cumsum((STREAMS[name][off : off + len(d)] * d) % M) % M
                jobs.append((c, name, 1, llr, 407 + a))
            print(f"controls {name}: z {sorted(round(r[1], 1) for r in pool.map(judge, jobs))}", flush=True)
        if os.environ.get("CONTROLS_ONLY"):
            return
        segs = {i: np.array(units(TEXTS[i])[0]) for i in lp.UNSOLVED if len(units(TEXTS[i])[0]) >= 200}
        print(f"segments {[(i, len(c)) for i, c in segs.items()]}", flush=True)
        keys = [(i, n, sign) for i in segs for n in STREAMS for sign in (1, -1)]
        out = list(pool.map(judge, [(segs[i], n, sign, llr, 407) for i, n, sign in keys]))
    rows = sorted(zip(out, keys, strict=True), key=lambda r: -r[0][1])
    print(f"searches {len(rows)}; passing z 5 and all nulls {sum(r[0][1] >= 5 and r[0][3] for r in rows)}")
    for (v, z, _, top), (i, name, sign) in rows[:6]:
        print(f"   segment {i} {name} {sign:+d}: z {z:.2f} mean {v:.4f}; above all nulls {top}")


if __name__ == "__main__":
    main()
