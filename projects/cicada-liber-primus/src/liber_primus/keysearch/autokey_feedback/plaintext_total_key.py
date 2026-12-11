"""Round #459: k_i = f(S + t), f the totient or the S-th prime, S the plaintext total of index or prime values before
rune i, global from a free start or reset per word, t the skips so far. Any wrong rune poisons S, so a width-4 beam
scores every start, abandoning one that reads badly after 25 runes; the best eight go on to the whole head.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.autokey_feedback.plaintext_total_key
"""

import os
import sys

import numpy as np
from numba import njit, prange

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN

N, W, RATE, PRE, TOP, ABORT_AT, ABORT = lp.N, 4, 0.81, 60, 8, 25, -5.0
GLOBAL, WORD = 1_500_000, 4096
TABLE = GLOBAL + 2 * d2.HEAD * 110
VALUES = {"index": np.arange(N, dtype=np.int64), "prime": np.array(lp.primes(N), dtype=np.int64)}


def tables() -> dict[str, np.ndarray]:
    """Return the totient and prime tables that serve as the key functions."""
    phi = np.arange(TABLE, dtype=np.int64)
    for q in range(2, TABLE):
        if phi[q] == q:
            phi[q::q] -= phi[q::q] // q
    sieve = np.ones(26_000_000, dtype=bool)
    sieve[:2] = False
    for q in range(2, 5100):
        if sieve[q]:
            sieve[q * q :: q] = False
    return {"phi": phi % N, "prime": np.r_[0, np.flatnonzero(sieve)[: TABLE - 1]] % N}


@njit(cache=True)
def decode(c, ws, f, val, sign, s0, reset, lt, lu, n, abort):
    """Width-W beam from start s0: the mean score, and the plaintext of the best path in path[0]."""
    cnt, s, t, a, b, sc = (
        1,
        np.zeros(W, np.int64),
        np.zeros(W, np.int64),
        np.zeros(W, np.int64),
        np.zeros(W, np.int64),
        np.zeros(W),
    )
    a[:], b[:] = -1, -1
    s[0] = s0
    path = np.zeros((W, n), np.int64)
    for i in range(n):
        ns, nt, na, nb, nsc, src, m = (
            np.zeros(2 * W, np.int64),
            np.zeros(2 * W, np.int64),
            np.zeros(2 * W, np.int64),
            np.zeros(2 * W, np.int64),
            np.zeros(2 * W),
            np.zeros(2 * W, np.int64),
            0,
        )
        for j in range(cnt):
            k = f[s[j] + t[j]]
            for opt in range(2):
                if opt == 0:
                    r, t2 = (c[i] - sign * k) % N, t[j]
                else:
                    if i == 0 or c[i] == c[i - 1]:
                        continue
                    r = (c[i] - sign * f[s[j] + t[j] + 1]) % N
                    if (r + sign * k) % N != c[i - 1]:
                        continue
                    t2 = t[j] + 1
                inc = lt[a[j], b[j], r] if a[j] >= 0 else lu[r]
                ns[m], nt[m], na[m], nb[m], nsc[m], src[m] = s[j] + val[r], t2, b[j], r, sc[j] + inc, j
                m += 1
        order = np.argsort(-nsc[:m])[:W]
        new = np.zeros((W, n), np.int64)
        for q in range(len(order)):
            x = order[q]
            new[q, :] = path[src[x], :]
            new[q, i] = nb[x]
            s[q], t[q], a[q], b[q], sc[q] = ns[x], nt[x], na[x], nb[x], nsc[x]
            if reset and i + 1 < n and ws[i + 1]:
                s[q] = s0
        path, cnt = new, len(order)
        if abort and i + 1 == ABORT_AT and sc[0] / ABORT_AT < ABORT:
            return -99.0, path
    return sc[0] / n, path


@njit(cache=True, parallel=True)
def prefilter(c, ws, f, val, sign, reset, lt, lu, size):
    """Score every start total on the first runes, abandoning bad starts early."""
    out = np.full(size, -99.0)
    for s0 in prange(size):
        out[s0] = decode(c, ws=ws, f=f, val=val, sign=sign, s0=s0, reset=reset, lt=lt, lu=lu, n=PRE, abort=True)[0]
    return out


def search(c, ws, f, val, reset, model) -> dict[int, tuple[float, str]]:
    """Search every start total of both signs with the prefilter and the full-head beam."""
    a, out = np.array(c, dtype=np.int64), {}
    for sign in (1, -1):
        pre = prefilter(a, ws, f, val, sign, reset, model.lt, model.lu, WORD if reset else GLOBAL)
        best = (-99.0, "")
        for s0 in np.argsort(-pre)[:TOP]:
            sc, path = decode(
                a,
                ws=ws,
                f=f,
                val=val,
                sign=sign,
                s0=int(s0),
                reset=reset,
                lt=model.lt,
                lu=model.lu,
                n=len(a),
                abort=False,
            )
            if sc > best[0]:
                best = (float(sc), f"start {int(s0)} :: {lp.latin(path[0][:30].tolist())}")
        out[sign] = best
    return out


def encipher(plain, *, ws, f, val, s0, reset, rng) -> list[int]:
    """Encipher with a key from the running plaintext total, inserting doublets at the observed rate."""
    out, s, t = [], s0, 0
    for i, p in enumerate(plain):
        if reset and ws[i]:
            s = s0
        v = (p + int(f[s + t])) % N
        if out and v == out[-1] and rng.random() < RATE:
            t += 1
            v = (p + int(f[s + t])) % N
        out.append(v)
        s += int(val[p])
    return out


def starts(i: int, n: int) -> np.ndarray:
    """Return the boolean word-start flags of the first n runes of a segment."""
    ws = np.zeros(n + 1, dtype=np.bool_)
    ws[np.cumsum([0] + [len(w) for w in lp.segments()[i][0]])[:-1].clip(0, n)] = True
    return ws[:n]


def main() -> None:
    """Print the table IoCs, run the controls and search the heads and nulls."""
    fs = tables()
    for name, f in fs.items():
        print(f"{name}: table {len(f)}, key ioc {lp.ioc(f):.3f}", flush=True)
    rng, ws7 = np.random.default_rng(459), starts(7, d2.HEAD)
    best: dict[str, float] = {}
    forms = [(fn, vn, r) for fn in fs for vn in VALUES for r in (False, True)]
    for fn, vn, r in forms:
        f, val, runs = fs[fn], VALUES[vn], []
        for _ in range(10):
            s, s0 = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, WORD if r else GLOBAL - 1))
            plant = encipher(PLAIN[3][s : s + d2.HEAD], ws=ws7, f=f, val=val, s0=s0, reset=r, rng=rng)
            runs.append(search(plant, ws7, f, val, r, HELD)[1][0])
        best[f"{fn} {vn} {r}"] = max(runs)
        print(f"controls {fn} {vn} reset {r}: {sorted(round(x, 3) for x in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    rows = []
    for fn, vn, r in forms:
        f, val = fs[fn], VALUES[vn]
        for i, c, cn in d2.CIPHERS:
            ws = starts(i, len(c))
            real, null = search(c, ws, f, val, r, d2.MODEL), search(cn, ws, f, val, r, d2.MODEL)
            rows += [(real[s][0], null[s][0], f"{fn} {vn} reset {r}, sign {s:+d}", i, real[s][1]) for s in real]
        print(f"done {fn} {vn} {r}", flush=True)
    k1.report(label=f"#459 running plaintext total ({len(rows)} searches)", rows=rows, ctrl=max(best.values()))


if __name__ == "__main__":
    sys.exit(main())
