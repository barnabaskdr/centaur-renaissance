"""Round #437: k_i = stream[off + m + e], m the earlier occurrences of the previous cipher rune, the previous plaintext
rune or the plaintext rune itself; e counts skips. Under a local skip the key is one value per m, so runes sharing m
coincide as plaintext whatever the key: a key-free test on whole segments, then a beam under the named streams.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.autokey_feedback.occurrence_count_key
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines.outside_key_sources import report
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

N, SKIP, COPIES, PLANTS = lp.N, 0.81, 1000, 10
FORMS = ("previous cipher rune", "previous plaintext rune", "plaintext rune")
WIDTH = (4, 4, 256)
MINRUN = 60
TEXT = [r for s in PLAIN for r in s]


@njit(cache=True)
def beam(c, k, off, sign, form, width, lt, lu):
    """A skip needs the current key to give a doublet; form 2 tries each rune; a dead beam scores what it read."""
    n, cap = len(c), width * 60
    sc, ee, a, b = np.zeros(width), np.zeros(width, np.int64), np.full(width, -1), np.full(width, -1)
    cnt, nxt = np.zeros((width, N), np.int64), np.zeros((width, N), np.int64)
    ns, np_, nq, ne = np.zeros(cap), np.zeros(cap, np.int64), np.zeros(cap, np.int64), np.zeros(cap, np.int64)
    seen = np.zeros(N, np.int64)
    live = 1
    for i in range(n):
        ci, m, mc = c[i], 0, 0
        if i:
            mc = seen[c[i - 1]]
            seen[c[i - 1]] += 1
        for t in range(live):
            e = ee[t]
            if form == 2:
                for p in range(N):
                    x = off + cnt[t, p] + e
                    r0 = (p + sign * k[x]) % N
                    if r0 == ci or (i and ci != c[i - 1] and r0 == c[i - 1] and (p + sign * k[x + 1]) % N == ci):
                        ns[m] = sc[t] + (lt[a[t], b[t], p] if a[t] >= 0 else lu[p])
                        np_[m], nq[m], ne[m] = t, p, e + (r0 != ci)
                        m += 1
            else:
                base = mc if form == 0 else (cnt[t, b[t]] - 1 if b[t] >= 0 else 0)
                x = off + base + e
                r = (ci - sign * k[x]) % N
                ns[m] = sc[t] + (lt[a[t], b[t], r] if a[t] >= 0 else lu[r])
                np_[m], nq[m], ne[m] = t, r, e
                m += 1
                if i and ci != c[i - 1]:
                    q = (ci - sign * k[x + 1]) % N
                    if (q + sign * k[x]) % N == c[i - 1]:
                        ns[m] = sc[t] + (lt[a[t], b[t], q] if a[t] >= 0 else lu[q])
                        np_[m], nq[m], ne[m] = t, q, e + 1
                        m += 1
        if m == 0:
            return sc[:live].max() / i if i >= MINRUN else -99.0
        order = np.argsort(-ns[:m])[:width]
        live = len(order)
        olda = b.copy()
        for t in range(live):
            o = order[t]
            nxt[t] = cnt[np_[o]]
            nxt[t, nq[o]] += 1
            sc[t], ee[t], a[t], b[t] = ns[o], ne[o], olda[np_[o]], nq[o]
        cnt[:live] = nxt[:live]
    return sc[0] / n


@njit(cache=True)
def best_over(c, k, offsets, sign, form, width, lt, lu):
    """Return the best beam score over the offsets of a stream."""
    best, at = -1e18, 0
    for off in range(offsets):
        v = beam(c, k, off, sign, form, width, lt, lu)
        if v > best:
            best, at = v, off
    return best, at


def encipher(plain: list[int], *, k: np.ndarray, off: int, form: int, rng: np.random.Generator) -> np.ndarray:
    """Plants at SKIP's rate: a would-be doublet takes the next key term and every later rune stays shifted."""
    c, e, seen, cnt, prev = [], 0, [0] * N, [0] * N, None
    for p in plain:
        if form == 2:
            m = cnt[p]
        elif form == 1:
            m = cnt[prev] - 1 if prev is not None else 0
        else:
            m = seen[c[-1]] - 1 if c else 0
        r = (p + int(k[off + m + e])) % N
        while c and r == c[-1] and rng.random() < SKIP:
            e += 1
            r = (p + int(k[off + m + e])) % N
        c.append(int(r))
        seen[r] += 1
        cnt[p] += 1
        prev = p
    return np.array(c, dtype=np.int64)


def local(plain: list[int], rng: np.random.Generator) -> np.ndarray:
    """A random key by m; a would-be doublet takes the next term for that rune alone, and nothing else shifts."""
    k, c, seen = rng.integers(0, N, len(plain) + 2), [], [0] * N
    for p in plain:
        m = seen[c[-1]] - 1 if c else 0
        r = (p + int(k[m])) % N
        step = 1
        while c and r == c[-1] and rng.random() < SKIP:
            r = (p + int(k[m + step])) % N
            step += 1
        c.append(int(r))
        seen[r] += 1
    return np.array(c, dtype=np.int64)


def groupz(c: np.ndarray) -> float:
    """z of same-rune pairs among runes sharing m, against 1/29 of those pairs."""
    seen, m = np.zeros(N, np.int64), np.zeros(len(c), np.int64)
    for i in range(1, len(c)):
        m[i] = seen[c[i - 1]]
        seen[c[i - 1]] += 1
    f = np.bincount(m * N + c)
    pairs = np.bincount(m)
    pairs = (pairs * (pairs - 1) / 2).sum()
    return float(((f * (f - 1) / 2).sum() - pairs / N) / np.sqrt(pairs / N))


def _copies(item: tuple) -> tuple[int, float]:
    i, c, seed = item
    rng = np.random.default_rng(seed)
    return i, max(groupz(np.array(dshuffle(c, rng=rng))) for _ in range(COPIES))


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    c, cn = np.array(c, dtype=np.int64), np.array(cn, dtype=np.int64)
    rows = []
    for form, name in enumerate(FORMS):
        for key, k in ks.items():
            offs = OFFSETS if key in ("phi(p_n)", "p_n") else len(runes(key))
            for sign in (1, -1):
                r, at = best_over(
                    c, k=k, offsets=offs, sign=sign, form=form, width=WIDTH[form], lt=d2.MODEL.lt, lu=d2.MODEL.lu
                )
                nl, _ = best_over(
                    cn, k=k, offsets=offs, sign=sign, form=form, width=WIDTH[form], lt=d2.MODEL.lt, lu=d2.MODEL.lu
                )
                rows.append((float(r), float(nl), f"{name}, {key}, sign {sign:+d}", i, f"offset {at}"))
    return rows


def main() -> None:
    """Run the key-free whole-segment test, the controls and the beam search under the named streams."""
    ks = keys()
    print(f"python {sys.version.split()[0]}; streams {len(ks)}; shortest {min(map(len, ks.values()))}", flush=True)
    if not min(map(len, ks.values())) > OFFSETS + 2 * d2.HEAD + 1:
        raise ValueError("failed check: min(map(len, ks.values())) > OFFSETS + 2 * d2.HEAD + 1")
    rng = np.random.default_rng(437)
    segs = {i: np.array([r for w in lp.segments()[i][0] for r in w]) for i, _, _ in d2.CIPHERS}
    for length in (729, 1500):
        runs = [groupz(local(TEXT[s : s + length], rng)) for s in rng.integers(0, len(TEXT) - length, PLANTS)]
        print(f"key-free plants {length}: {sorted(round(r, 1) for r in runs)}", flush=True)
    best = -99.0
    for form, name in enumerate(FORMS):
        for key in ("phi(p_n)", "p_n", "DIVINITY"):
            runs = []
            for _ in range(PLANTS):
                s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
                plant = encipher(PLAIN[3][s : s + d2.HEAD], k=ks[key], off=off, form=form, rng=rng)
                runs.append(float(beam(plant, ks[key], off, 1, form, WIDTH[form], HELD.lt, HELD.lu)))
            best = max(best, *runs)
            print(f"controls {name}, {key}: {sorted(round(r, 3) for r in runs)}", flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        tops = dict(pool.map(_copies, [(i, c, 437 + i) for i, c in segs.items()]))
        print(f"copies' max z: { {i: round(v, 2) for i, v in tops.items()} }", flush=True)
        if os.environ.get("CONTROLS_ONLY"):
            return
        for i, c in segs.items():
            print(f"key-free segment {i} ({len(c)}): z {groupz(c):.2f}, copies' max {tops[i]:.2f}", flush=True)
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    report(label=f"#437 occurrence-count key ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
