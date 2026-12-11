"""Round #334: φ(p_n) skip decrypts of each unsolved head at offsets 0 to 4,999, both signs, by a width-4 beam on
adaptive unigram code length (no language model), scored by IoC beside permuted copies and a substituted plant.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.skip_decrypt_scoring.skip_decrypt_head_scan
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import PLAIN
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

OFFSETS, BEAM = 5000, 4
K = (P - 1) % lp.N


def scan(c: list[int], k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the best branch's IoC for each (sign, offset) and those branches' decrypts."""
    s = 2 * OFFSETS
    sign = np.repeat([1, -1], OFFSETS)[:, None]
    j = np.tile(np.arange(OFFSETS), 2)[:, None].repeat(BEAM, axis=1)
    score = np.full((s, BEAM), -np.inf)
    score[:, 0] = 0.0
    counts = np.zeros((s, BEAM, lp.N), dtype=np.int64)
    out = np.zeros((s, BEAM, len(c)), dtype=np.int64)
    rows = np.arange(s)[:, None]
    for i, ci in enumerate(c):
        ra = (ci - sign * k[j]) % lp.N
        rb = (ci - sign * k[j + 1]) % lp.N
        okb = (i > 0 and ci != c[i - 1]) & ((rb + sign * k[j]) % lp.N == (c[i - 1] if i else -1))
        r = np.concatenate([ra, rb], axis=1)
        jj = np.concatenate([j + 1, j + 2], axis=1)
        parent = np.concatenate([np.arange(BEAM)] * 2)[None, :].repeat(s, axis=0)
        pc = counts[rows, parent, r]
        inc = np.log((pc + 0.5) / (i + 14.5))
        cand = np.concatenate([score, np.where(okb, score, -np.inf)], axis=1) + inc
        top = np.argsort(-cand, axis=1, kind="stable")[:, :BEAM]
        par, rr = parent[rows, top], r[rows, top]
        score, j = cand[rows, top], jj[rows, top]
        counts, out = counts[rows, par].copy(), out[rows, par].copy()
        counts[rows, np.arange(BEAM)[None, :], rr] += 1
        out[:, :, i] = rr
    best = out[np.arange(s), np.argmax(score, axis=1)]
    cb = np.apply_along_axis(np.bincount, 1, best, minlength=lp.N)
    return (cb * (cb - 1)).sum(axis=1) / (len(c) * (len(c) - 1)) * lp.N, best


def main() -> None:
    """Gate on the substituted plant, then score every head and permuted copy against the line."""
    rng = np.random.default_rng(334)
    sub = rng.permutation(lp.N)
    plain = [int(sub[x]) for x in PLAIN[3][: d2.HEAD]]
    pv, _ = scan(c=k1.encipher(plain=plain, k=K, off=1234), k=K)
    top = int(np.argmax(pv))
    ok = top == 1234
    print(
        f"python {sys.version.split()[0]}; plant IoC {pv[top]:.3f} at index {top} (true 1234); next best "
        f"{np.sort(pv)[-2]:.3f}; plaintext IoC {lp.ioc(plain):.3f}; gate {ok}",
        flush=True,
    )
    real, null = [], []
    for i, c, cn in d2.CIPHERS:
        rv, rb = scan(c=list(c), k=K)
        nv, _ = scan(c=list(cn), k=K)
        t = int(np.argmax(rv))
        real.append((float(rv[t]), i, t, rb[t]))
        null.append(float(nv.max()))
        print(
            f"   segment {i}: real max {rv[t]:.3f} (sign {'+-'[t // OFFSETS]}, offset {t % OFFSETS}); "
            f"null max {nv.max():.3f}; real mean {rv.mean():.3f}",
            flush=True,
        )
    line = (max(null) + pv[top]) / 2
    hits = [r for r in real if r[0] > max(null) and r[0] >= line]
    print(
        f"#334 null pool max {max(null):.3f}; line {line:.3f}; real max {max(r[0] for r in real):.3f}; "
        f"hits {len(hits)}; gate {ok}"
    )
    for v, i, _t, b in sorted(real, reverse=True)[:3]:
        print(f"   {v:.3f} segment {i} :: {lp.latin(b[:30].tolist())}")


if __name__ == "__main__":
    main()
