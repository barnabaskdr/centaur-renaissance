"""Round #404: each sentence under its own offset below 10,000 of a named stream, skip beam on the top eight, scored
over all sentences of 20 or more runes, with the prime sentence sum as a second check on each best offset.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.unit_keyed_searches.sentence_stream_offset
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import binom

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines import skip_key_decoder as b_skipdec
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD
from liber_primus.statistics.doublet_avoidance_rules.doublets_at_prime_sums import _S, TEXTS, units

OFFSETS, TOP, MIN, NULLS, PLANTS, LENGTH = 10_000, 8, 20, 20, 10, 11_000
PV = np.array(lp.primes(lp.N))
P = np.array(lp.primes(LENGTH), dtype=np.int64)
STREAMS = {"phi(p_n)": (P - 1) % lp.N, "p_n": P % lp.N} | {w: np.resize(np.array(runes(w)), LENGTH) for w in k1.PRIMERS}


def sentences(i: int, runs: list[int] | None = None) -> list[list[int]]:
    """Sentences of segment i of MIN runes or more, from its runes or from a same-length plaintext."""
    r, seen = units(TEXTS[i])
    r, u = np.array(runs if runs is not None else r), np.array(seen["sentence"])
    return [r[u == v].tolist() for v in np.unique(u) if (u == v).sum() >= MIN]


def best(c: list[int], k: np.ndarray, sign: int, model: lp.NGram) -> tuple[float, bool]:
    """Return the mean best score and the count of prime sums over sentences for one stream and sign."""
    a = np.array(c)
    win = np.lib.stride_tricks.sliding_window_view(k, len(c))[:OFFSETS]
    sc = model.score_batch((a[None, :] - sign * win) % lp.N)
    top = (-99.0, ())
    for j in np.argpartition(-sc, TOP)[:TOP]:
        s, p = b_skipdec.decrypt(c, k=k[int(j) :], off=0, sign=sign, model=model)
        if s > top[0]:
            top = (s, p)
    return top[0], bool(_S[int(PV[np.array(top[1])].sum())])


def text(us: list[list[int]], k: np.ndarray, sign: int, model: lp.NGram) -> tuple[float, int]:
    """Rune-weighted mean of each sentence's best score, and how many best offsets give a prime sum."""
    rows = [best(c, k, sign, model) for c in us]
    n = np.array([len(c) for c in us], dtype=float)
    return float(np.array([r[0] for r in rows]) @ n / n.sum()), sum(r[1] for r in rows)


def permuted(us: list[list[int]], *, rng: np.random.Generator) -> list[list[int]]:
    """Return each unit's ciphertext rebuilt from its permuted differences."""
    return [list(b_skipdec.dshuffle(np.array(c), rng=rng)) for c in us]


def _work(item: tuple) -> tuple:
    us, name, sign, model = item
    return name, sign, text(us, STREAMS[name], sign, model)


def plant(seg: list[int], rng: np.random.Generator) -> list[list[int]]:
    """Return segment 4's sentences enciphered each at a random φ(p_n) offset."""
    k = STREAMS["phi(p_n)"]
    return [k1.encipher(plain=s, k=k[int(rng.integers(0, 9000)) :], off=0) for s in sentences(4, seg)]


def judge(t, q, ts, qs, n) -> tuple[float, float]:
    """Return the z-score of the total and the binomial tail of the prime count against the nulls."""
    ts, base = np.array(ts), np.mean(qs) / n
    return (t - ts.mean()) / ts.std(ddof=1), float(binom.sf(q - 1, n, base))


def main() -> None:
    """Run the plants against permuted nulls, then judge the real sentences per stream form."""
    rng = np.random.default_rng(404)
    seg = [r for w in lp.plain_segments()[lp.SOLVED_PLAIN.index(4)] for r in w]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for a in range(PLANTS):
            us = plant(seg, rng)
            jobs = [(us, "phi(p_n)", 1, HELD)] + [(permuted(us, rng=rng), "phi(p_n)", 1, HELD) for _ in range(NULLS)]
            out = [r[2] for r in pool.map(_work, jobs)]
            z, p = judge(*out[0], [o[0] for o in out[1:]], [o[1] for o in out[1:]], len(us))
            print(f"plant {a}: mean {out[0][0]:.3f}, prime {out[0][1]} of {len(us)}; z {z:.1f}, p {p:.2g}", flush=True)
        if os.environ.get("CONTROLS_ONLY"):
            return
        real = [u for i in lp.UNSOLVED for u in sentences(i)]
        print(f"python {sys.version.split()[0]}; sentences {len(real)}; runes {sum(map(len, real))}", flush=True)
        forms = [(n, s) for n in STREAMS for s in (1, -1)]
        copies = [real] + [permuted(real, rng=rng) for _ in range(NULLS)]
        res = list(pool.map(_work, [(u, n, s, d2.MODEL) for u in copies for n, s in forms]))
    table = {(c, n, s): v for c, (n, s, v) in zip([c for c in range(NULLS + 1) for _ in forms], res, strict=True)}
    for n, s in forms:
        t, q = table[0, n, s]
        ts = [table[c, n, s][0] for c in range(1, NULLS + 1)]
        qs = [table[c, n, s][1] for c in range(1, NULLS + 1)]
        z, p = judge(t, q, ts, qs, len(real))
        print(
            f"{n} {s:+d}: mean {t:.3f} null max {max(ts):.3f}; z {z:.1f}; prime {q} null mean {np.mean(qs):.1f}, p {p:.2g}"
        )


if __name__ == "__main__":
    main()
