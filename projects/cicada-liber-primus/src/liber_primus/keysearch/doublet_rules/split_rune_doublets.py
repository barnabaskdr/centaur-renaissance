"""Round #448: after a doublet-free stream stage x = p + k, every x of one plaintext rune is sent as two runes whose
sum or difference is x. A beam reads plaintext steps with a merge move, allowed and required only where the merged
value decrypts to that rune; skips act on x. All 29 runes, three merges, 11 streams.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.doublet_rules.split_rune_doublets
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
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

N, SKIP, PLANTS = lp.N, 1.0, 10
STEPS, PRE, TOP, WIDTH, THIN = 150, 40, 16, 16, 4
MERGES = ("u + v", "u − v", "v − u")


@njit(cache=True)
def beam(c, k, off, sign, rune, op, steps, width, lt, lu):
    """Scores plaintext steps from offset off; a state past the runes dies, and a run with none left scores −99."""
    n, cap = len(c), 4 * width
    sc, ii, jj, a, b, px = (
        np.zeros(width),
        np.zeros(width, np.int64),
        np.zeros(width, np.int64),
        np.full(width, -1),
        np.full(width, -1),
        np.full(width, -1),
    )
    jj[0] = off
    live = 1
    ns, ni, nj, na, nb, nx = (
        np.zeros(cap),
        np.zeros(cap, np.int64),
        np.zeros(cap, np.int64),
        np.zeros(cap, np.int64),
        np.zeros(cap, np.int64),
        np.zeros(cap, np.int64),
    )
    for _ in range(steps):
        m = 0
        for t in range(live):
            i, j, prev = ii[t], jj[t], px[t]
            if i >= n:
                continue
            for merged in range(2):
                if merged:
                    if i + 1 >= n:
                        continue
                    u, v = c[i], c[i + 1]
                    x = (u + v) % N if op == 0 else ((u - v) % N if op == 1 else (v - u) % N)
                else:
                    x = c[i]
                for skip in range(2):
                    if skip and (prev < 0 or x == prev):
                        continue
                    p = (x - sign * k[j + skip]) % N
                    if (p == rune) != bool(merged):
                        continue
                    if skip and (p + sign * k[j]) % N != prev:
                        continue
                    ns[m] = sc[t] + (lt[a[t], b[t], p] if a[t] >= 0 else lu[p])
                    ni[m], nj[m], na[m], nb[m], nx[m] = i + 1 + merged, j + 1 + skip, b[t], p, x
                    m += 1
        if m == 0:
            return -99.0
        order = np.argsort(-ns[:m])[:width]
        live = len(order)
        for t in range(live):
            o = order[t]
            sc[t], ii[t], jj[t], a[t], b[t], px[t] = ns[o], ni[o], nj[o], na[o], nb[o], nx[o]
    return sc[0] / steps


@njit(cache=True)
def scan(c, k, offsets, sign, rune, op, lt, lu):
    """Return the best beam score of a head over the offsets for one split rune and merge."""
    pre, head = np.zeros(offsets), c[: 2 * PRE]
    for off in range(offsets):
        pre[off] = beam(head, k, off, sign, rune, op, PRE, THIN, lt, lu)
    best, at = -99.0, 0
    for off in np.argsort(-pre)[:TOP]:
        v = beam(c, k, off, sign, rune, op, STEPS, WIDTH, lt, lu)
        if v > best:
            best, at = v, off
    return best, at


def encipher(plain: list[int], *, k: np.ndarray, off: int, rune: int, op: int, rng: np.random.Generator) -> np.ndarray:
    """Plants with no doublet left in x; a split gives two different runes, except a difference of 0, which has none."""
    c, prev, j = [], -1, off
    for p in plain:
        x = (p + int(k[j])) % N
        j += 1
        while x == prev and rng.random() < SKIP:
            x = (p + int(k[j])) % N
            j += 1
        prev = x
        if p == rune:
            u, v = 0, 0
            while u == v and (op == 0 or x != 0 or (u, v) == (0, 0)):
                u = int(rng.integers(0, N))
                v = (x - u) % N if op == 0 else ((u - x) % N if op == 1 else (u + x) % N)
                if op and x == 0:
                    break
            c += [u, v]
        else:
            c.append(x)
    return np.array(c[: d2.HEAD], dtype=np.int64)


def offsets_of(key: str) -> int:
    """Return the number of start offsets to scan for a stream."""
    return OFFSETS if key in ("phi(p_n)", "p_n") else len(runes(key))


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    c, cn = np.array(c, dtype=np.int64), np.array(cn, dtype=np.int64)
    lt, lu, rows = d2.MODEL.lt, d2.MODEL.lu, []
    for key, k in ks.items():
        for rune in range(N):
            for op in range(len(MERGES)):
                for sign in (1, -1):
                    r, at = scan(c, k, offsets_of(key), sign, rune, op, lt, lu)
                    nl, _ = scan(cn, k, offsets_of(key), sign, rune, op, lt, lu)
                    name = f"{lp.LATIN[rune]} split, {MERGES[op]}, {key}, sign {sign:+d}"
                    rows.append((float(r), float(nl), name, i, f"offset {at}"))
    return rows


def main() -> None:
    """Run the planted controls, then every rune, merge and stream on the heads and copies."""
    ks = keys()
    print(f"python {sys.version.split()[0]}; streams {len(ks)}", flush=True)
    if not min(map(len, ks.values())) > OFFSETS + 2 * STEPS + 2:
        raise ValueError("failed check: min(map(len, ks.values())) > OFFSETS + 2 * STEPS + 2")
    rng = np.random.default_rng(448)
    f = np.bincount([r for s in PLAIN for r in s], minlength=N) / sum(map(len, PLAIN))
    top = [int(x) for x in np.argsort(-f)[:6]]
    print(f"shares {[(lp.LATIN[x], round(float(f[x]), 3)) for x in top]}", flush=True)
    best = -99.0
    for key in ("phi(p_n)", "p_n", "DIVINITY"):
        for rune in top[:2]:
            runs, dbl = [], 0
            for _ in range(PLANTS):
                s, off, op = (
                    int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)),
                    int(rng.integers(0, offsets_of(key))),
                    int(rng.integers(0, 3)),
                )
                plant = encipher(PLAIN[3][s : s + d2.HEAD], k=ks[key], off=off, rune=rune, op=op, rng=rng)
                dbl += int((plant[1:] == plant[:-1]).sum())
                runs.append(float(scan(plant, ks[key], offsets_of(key), 1, rune, op, HELD.lt, HELD.lu)[0]))
            best = max(best, *runs)
            print(
                f"controls {key}, {lp.LATIN[rune]}: {sorted(round(r, 3) for r in runs)}; doublets per 2,000 runes {dbl}",
                flush=True,
            )
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    report(label=f"#448 split rune ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
