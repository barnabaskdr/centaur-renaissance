"""Round #473: a continuant key, k_n = a_n k_(n-1) + k_(n-2) mod 29, the numerators of a continued fraction with a
named stream as partial quotients. Linear in the start pair, so a head's 841 pairs at every entry come from two
fundamental solutions and a prefilter on three windows; the best go back to the head's start and the skip beam.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.number_theory_streams.continuant_key
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import WINDOWS
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, NEED, OFFSETS, PLAIN, PRE, TOP
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

N, CHUNK = lp.N, 200
SOLVED = np.bincount(np.concatenate([np.array(x) for x in PLAIN]), minlength=N) / sum(map(len, PLAIN))
X, Y = (a.ravel() for a in np.meshgrid(np.arange(N), np.arange(N), indexing="ij"))


def key(a: np.ndarray, s: int, x: int, y: int, n: int) -> np.ndarray:
    """Return the continuant key of length n from start pair (x, y) at stream position s."""
    k = [x, y]
    for t in range(2, n):
        k.append((int(a[s + t]) * k[-1] + k[-2]) % N)
    return np.array(k, dtype=np.int64)


def fundamentals(a: np.ndarray, *, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the two fundamental solutions of the recurrence over the prefilter window, per entry."""
    ss = np.arange(lo, hi)
    u, v = np.zeros((len(ss), PRE), dtype=np.int64), np.zeros((len(ss), PRE), dtype=np.int64)
    u[:, 0], v[:, 1] = 1, 1
    for t in range(2, PRE):
        u[:, t] = (a[ss + t] * u[:, t - 1] + u[:, t - 2]) % N
        v[:, t] = (a[ss + t] * v[:, t - 1] + v[:, t - 2]) % N
    return u, v


def back(a: np.ndarray, s: int, x: int, y: int, m: int) -> tuple[int, int, int]:
    """The recurrence run m steps back from a window's entry s and pair, for the head's own entry and pair."""
    for _ in range(m):
        x, y = (y - int(a[s + 1]) * x) % N, x
        s -= 1
    return s, x, y


def search(c: list[int], a: np.ndarray, model: lp.NGram) -> dict[int, tuple[float, str]]:
    """Prefilter all start pairs and entries on three windows, then skip-beam the best, per sign."""
    out, arr = {}, np.array(c)
    for sign in (1, -1):
        starts = set()
        for w in WINDOWS:
            best: list[tuple[float, int, int]] = []
            for lo in range(0, OFFSETS, CHUNK):
                u, v = fundamentals(a, lo=lo, hi=min(lo + CHUNK, OFFSETS))
                ks = X[None, :, None] * u[:, None, :] + Y[None, :, None] * v[:, None, :]
                pre = model.score_batch(((arr[w : w + PRE] - sign * ks) % N).reshape(-1, PRE))
                best += [(float(pre[j]), lo + int(j) // (N * N), int(j) % (N * N)) for j in np.argsort(-pre)[:TOP]]
            for _, s, q in sorted(best, reverse=True)[: 4 * TOP]:
                for b in range(w // 20 + 1):
                    if s >= w - b:
                        starts.add(back(a, s, int(X[q]), int(Y[q]), w - b))
        top, text = -99.0, ""
        for s, x, y in starts:
            sc, p = decrypt(c, k=key(a, s, x, y, NEED), off=0, sign=sign, model=model)
            if sc > top:
                top, text = float(sc), f"entry {s}, pair {x},{y} :: {lp.latin(list(p)[:30])}"
        out[sign] = (top, text)
    return out


def cipher_ioc(k: np.ndarray) -> float:
    """Return the expected cipher index of coincidence of the key stream under the solved text."""
    share = np.bincount(k, minlength=N) / len(k)
    c = np.array([SOLVED[(i - np.arange(N)) % N] @ share for i in range(N)])
    return float(N * c @ c)


def _work(item: tuple) -> list[tuple]:
    i, c, cn, name, a = item
    real, null = search(c, a, d2.MODEL), search(cn, a, d2.MODEL)
    return [(real[s][0], null[s][0], f"{name}, sign {s:+d}", i, real[s][1]) for s in real]


def _control(item: tuple) -> float:
    c, a = item
    return max(v[0] for v in search(c, a, HELD).values())


def main() -> None:
    """Plant controls on each stream, then search every head and report against them."""
    streams, rng = {n: np.array(k, dtype=np.int64) % N for n, k in keys().items()}, np.random.default_rng(473)
    jobs = []
    for name, a in streams.items():
        print(f"{name}: cipher ioc {cipher_ioc(key(a, 0, 1, 1, 5000)):.4f}", flush=True)
        for _ in range(3):
            s, t = int(rng.integers(4000)), int(rng.integers(0, len(PLAIN[3]) - d2.HEAD))
            x, y = (int(v) for v in rng.integers(0, N, 2))
            k = key(a, s, x, y, NEED)
            jobs.append((k1.encipher(plain=PLAIN[3][t : t + d2.HEAD], k=k, off=0), a))
    with ProcessPoolExecutor(max_workers=8) as pool:
        runs = list(pool.map(_control, jobs))
        print(f"controls {sorted(round(r, 3) for r in runs)}", flush=True)
        if os.environ.get("CONTROLS_ONLY"):
            return
        work = [(i, c, cn, n, a) for i, c, cn in d2.CIPHERS for n, a in streams.items()]
        rows = [r for part in pool.map(_work, work) for r in part]
    k1.report(label=f"#473 continuant key ({len(rows)} searches)", rows=rows, ctrl=max(runs))


if __name__ == "__main__":
    sys.exit(main())
