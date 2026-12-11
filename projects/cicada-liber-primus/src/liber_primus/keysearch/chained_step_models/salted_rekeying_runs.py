"""Round #418: salted re-keying runs, an unchecked indicator rune about every ten runes moving the key index by its
value, the doublet check only inside runs. A beam per offset with indicator, plain and skip moves, all at once.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.chained_step_models.salted_rekeying_runs
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN

M, WIDTH, Q, LENGTH = lp.N, 4, 0.095, OFFSETS + 6000
LOG_I, LOG_P = float(np.log2(Q / M)), float(np.log2(1 - Q))
PV = np.array(lp.primes(M), dtype=np.int64)
P = np.array(lp.primes(LENGTH), dtype=np.int64)
STREAMS = {"phi(p_n)": (P - 1) % M, "p_n": P % M} | {w: np.resize(np.array(runes(w)), LENGTH) for w in k1.PRIMERS}
JUMPS = {"index": lambda x: x, "prime value": lambda x: int(PV[x])}


def beam(c: list[int], k: np.ndarray, sign: int, jump, model: lp.NGram, offs: np.ndarray) -> tuple[np.ndarray, list]:
    """Per offset, the WIDTH best states over the moves; returns best score per rune and, for few offsets, the texts."""
    n, keep = len(offs), len(offs) <= 16
    j = np.repeat(offs[:, None], WIDTH, axis=1).astype(np.int64)
    a, b = np.zeros((n, WIDTH), dtype=np.int64), np.zeros((n, WIDTH), dtype=np.int64)
    sc = np.full((n, WIDTH), -1e9)
    sc[:, 0] = 0.0
    texts = [[() for _ in range(WIDTH)] for _ in range(n)] if keep else []
    row = np.arange(n)[:, None]
    for i, ci in enumerate(c):
        r = (ci - sign * k[j % LENGTH]) % M
        plain = sc + model.lt[a, b, r] + LOG_P if i >= 2 else sc + LOG_P
        ind = sc + LOG_I
        states = [(plain, j + 1, b, r), (ind, j + jump(ci), a, b)]
        if i:
            r2 = (ci - sign * k[(j + 1) % LENGTH]) % M
            ok = (r2 + sign * k[j % LENGTH]) % M == c[i - 1]
            sk = np.where(ok, sc + model.lt[a, b, r2] + LOG_P if i >= 2 else sc + LOG_P, -1e9)
            states.append((sk, j + 2, b, r2))
        cs, js = np.concatenate([s[0] for s in states], 1), np.concatenate([s[1] for s in states], 1)
        cas, cbs = np.concatenate([s[2] for s in states], 1), np.concatenate([s[3] for s in states], 1)
        top = np.argpartition(-cs, WIDTH - 1, axis=1)[:, :WIDTH]
        if keep:
            texts = [
                [(*texts[x][t % WIDTH], *((int(cbs[x, t]),) if t // WIDTH != 1 else ())) for t in top[x]]
                for x in range(n)
            ]
        sc, j, a, b = cs[row, top], js[row, top], cas[row, top], cbs[row, top]
    return sc.max(axis=1) / len(c), texts


def encipher(plain: list[int], *, k: np.ndarray, off: int, rng: np.random.Generator) -> list[int]:
    """Encipher with an unchecked indicator rune that moves the key index, doublets checked only in runs."""
    out, j, checked = [], off, False
    for p in plain:
        v = (p + int(k[j])) % M
        j += 1
        if checked and out and v == out[-1]:
            v = (p + int(k[j])) % M
            j += 1
        out.append(v)
        checked = True
        if rng.random() < Q:
            x = int(rng.integers(M))
            out.append(x)
            j += x
            checked = False
    return out


def search(c: list[int], name: str, sign: int, jn: str, model: lp.NGram) -> tuple[float, str]:
    """Return the best beam score and decrypt of a head over all offsets for one stream form."""
    offs = np.arange(OFFSETS)
    v, _ = beam(c, STREAMS[name], sign, JUMPS[jn], model, offs)
    b = int(v.argmax())
    _, texts = beam(c, STREAMS[name], sign, JUMPS[jn], model, offs[b : b + 1])
    return float(v[b]), f"offset {b} :: {lp.latin(list(texts[0][0])[:30])}"


def _work(item: tuple) -> tuple:
    i, c, cn, name, sign, jn = item
    real, null = search(c, name, sign, jn, d2.MODEL), search(cn, name, sign, jn, d2.MODEL)
    return real[0], null[0], f"{name} {sign:+d} {jn}", i, real[1]


def main() -> None:
    """Run the planted controls, then the salted re-keying search on the heads and permuted copies."""
    rng = np.random.default_rng(418)
    forms = [(n, s, j) for n in STREAMS for s in (1, -1) for j in JUMPS]
    print(f"python {sys.version.split()[0]}; forms {len(forms)}; searches {8 * len(forms)}", flush=True)
    runs = []
    for _ in range(10):
        s, off = int(rng.integers(0, len(PLAIN[3]) - 200)), int(rng.integers(0, 4000))
        plant = encipher(PLAIN[3][s : s + 200], k=STREAMS["phi(p_n)"], off=off, rng=rng)[:200]
        runs.append(search(plant, "phi(p_n)", 1, "index", HELD)[0])
    print(f"controls {sorted(round(r, 3) for r in runs)}", flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(_work, [(i, c, cn, *f) for i, c, cn in d2.CIPHERS for f in forms]))
    nulls = np.array([r[1] for r in rows])
    print(f"null max {nulls.max():.3f}; mean {nulls.mean():.3f}; sd {nulls.std():.3f}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    rows.sort(key=lambda r: -r[0])
    print(f"real max {rows[0][0]:.3f}; hits above null max {sum(r[0] > nulls.max() for r in rows)}")
    for v, n, name, i, desc in rows[:5]:
        print(f"   {v:.3f} (null {n:.3f}) {name} | segment {i} {desc}")


if __name__ == "__main__":
    main()
