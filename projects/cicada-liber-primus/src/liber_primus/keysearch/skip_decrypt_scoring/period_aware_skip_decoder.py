"""Round #359: an inner keyword of period 2-30 under φ(p_n), p_n and the primers. A beam branches only where a skip is
possible and scores each branch by adaptive code length per column of a candidate period, so skips keep step.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.skip_decrypt_scoring.period_aware_skip_decoder
"""

import os
import sys
import time

import numpy as np
from numba import njit, prange

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import PLAIN
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

OFFSETS = 5000
PERIODS = np.arange(2, 31, dtype=np.int64)
WIDTH = 8
HEAD = int(os.environ.get("R359_HEAD", "400"))
LOGS = np.log(np.arange(HEAD + 2) + 0.5)
LOGD = np.log(np.arange(HEAD + 2) + 14.5)


@njit(cache=False)
def decode(c, k, j0, sign, p, width, logs, logd):
    """Return the best adaptive code length per rune; a state is its score, key index and column counts."""
    n = len(c)
    score = np.full(width, -1e18)
    jj = np.zeros(width, np.int64)
    counts = np.zeros((width, p, 29), np.int16)
    score[0], jj[0] = 0.0, j0
    alive = 1
    for i in range(n):
        x, col, seen = int(c[i]), i % p, i // p
        branch = False
        if i:
            prev = int(c[i - 1])
            for s in range(alive):
                r = (x - sign * k[jj[s] + 1]) % 29
                if (r + sign * k[jj[s]]) % 29 == prev:
                    branch = True
        if not branch:
            for s in range(alive):
                r = (x - sign * k[jj[s]]) % 29
                score[s] += logs[counts[s, col, r]] - logd[seen]
                counts[s, col, r] += 1
                jj[s] += 1
            continue
        cs, cp, cj, cr = (
            np.zeros(2 * alive),
            np.zeros(2 * alive, np.int64),
            np.zeros(2 * alive, np.int64),
            np.zeros(2 * alive, np.int64),
        )
        t = 0
        for s in range(alive):
            r = (x - sign * k[jj[s]]) % 29
            cs[t], cp[t], cj[t], cr[t] = score[s] + logs[counts[s, col, r]] - logd[seen], s, jj[s] + 1, r
            t += 1
            r = (x - sign * k[jj[s] + 1]) % 29
            if (r + sign * k[jj[s]]) % 29 == int(c[i - 1]):
                cs[t], cp[t], cj[t], cr[t] = score[s] + logs[counts[s, col, r]] - logd[seen], s, jj[s] + 2, r
                t += 1
        keep = np.argsort(-cs[:t])[:width]
        old = counts.copy()
        alive = len(keep)
        for w in range(alive):
            q = keep[w]
            counts[w] = old[cp[q]]
            counts[w, col, cr[q]] += 1
            score[w], jj[w] = cs[q], cj[q]
    return score[:alive].max() / n


@njit(parallel=True, cache=False)
def scan(c, k, periods, offsets, width, logs, logd):
    """Return the beam's code-length scores for every signed offset and period, in parallel."""
    out = np.zeros((2 * offsets, len(periods)))
    for t in prange(2 * offsets):
        sign = 1 if t < offsets else -1
        for n in range(len(periods)):
            out[t, n] = decode(c, k=k, j0=t % offsets, sign=sign, p=periods[n], width=width, logs=logs, logd=logd)
    return out


def stat(c: list[int], k: np.ndarray) -> tuple[float, int, int]:
    """Return the highest z-score over offsets and periods, with its offset and period."""
    v = scan(np.array(c[:HEAD], dtype=np.int64), np.asarray(k, dtype=np.int64), PERIODS, OFFSETS, WIDTH, LOGS, LOGD)
    z = (v - v.mean(axis=0)) / v.std(axis=0)
    t, n = np.unravel_index(int(np.argmax(z)), z.shape)
    return float(z[t, n]), int(t), int(PERIODS[n])


def plant(word: str, k: np.ndarray) -> list[int]:
    """Return segment 4's head under an inner keyword and φ(p_n) at offset 1,234 with skips."""
    w = runes(word)
    p = [(x + w[j % len(w)]) % lp.N for j, x in enumerate(PLAIN[3][:HEAD])]
    return k1.encipher(plain=p, k=k, off=1234)


def main() -> None:
    """Gate on the DIVINITY and FIRFUMFERENFE plants, then score every head against permuted copies."""
    phi = keys()["phi(p_n)"]
    print(f"python {sys.version.split()[0]}; head {HEAD}", flush=True)
    zs, ok = [], True
    for word in ("DIVINITY", "FIRFUMFERENFE"):
        t = time.time()
        pv, pt, pp = stat(c=plant(word=word, k=phi), k=phi)
        zs.append(pv)
        ok = ok and abs(pt - 1234) <= 2
        print(f"plant {word}: z {pv:.2f} at index {pt} period {pp}; {time.time() - t:.0f} s", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    rng = np.random.default_rng(359)
    ks = keys()
    rows = []
    for i, seg in heads():
        cn = dshuffle(np.array(seg), rng=rng)
        for name, k in ks.items():
            t = time.time()
            rv, rt, rp = stat(c=seg, k=k)
            nv, _, _ = stat(c=cn, k=k)
            rows.append((rv, nv, name, i, f"sign {'+-'[rt // OFFSETS]} offset {rt % OFFSETS} period {rp}"))
            print(f"   segment {i} {name}: real {rv:.2f}, null {nv:.2f}; {time.time() - t:.0f} s", flush=True)
    nmax = max(r[1] for r in rows)
    line = (nmax + min(zs)) / 2
    hits = [r for r in rows if r[0] > nmax and r[0] >= line]
    top = max(r[0] for r in rows)
    print(
        f"#359 gate {ok}; null pool max {nmax:.2f}; line {line:.2f}; real max {top:.2f}; hits {len(hits)}", flush=True
    )
    for r in sorted(rows, reverse=True)[:5]:
        print(f"   {r[0]:.2f} (null {r[1]:.2f}) {r[2]} segment {r[3]} {r[4]}")


def heads() -> list[tuple[int, list[int]]]:
    """Return each long-enough unsolved segment's index and head."""
    segs = lp.segments()
    out = []
    for i in lp.UNSOLVED:
        s = [r for w in segs[i][0] for r in w]
        if len(s) >= HEAD:
            out.append((i, s[:HEAD]))
    return out


if __name__ == "__main__":
    main()
