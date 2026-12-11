"""Round #460: c_i = c_(i−1) + m_i·(π(p_i) − π(p_(i−1)) − t), a doublet marking the gap t, decodable with no skip. m
avoids zero, or a zero-valued stream would force doublets; π is index order or a primer's keyed order, kept with t
only where the solved text's gap share is rare. Every start and offset reads the head, dropped below −5 at 30.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.chained_step_models.prime_gap_chain
"""

import os
import sys

import numpy as np
from numba import njit, prange

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

N, OFFSETS, SHARE, LENGTH = lp.N, 5000, 0.0122, 5400
INV = np.array([0] + [pow(a, -1, N) for a in range(1, N)], dtype=np.int64)


def orders() -> dict[str, np.ndarray]:
    """Return the rune orders: index order and each primer keyed order."""
    out = {"index": np.arange(N, dtype=np.int64)}
    for w in k1.PRIMERS:
        lead = list(dict.fromkeys(runes(w)))
        out[w] = np.array(lead + [r for r in range(N) if r not in lead], dtype=np.int64)
    return out


def pairs() -> list[tuple[str, np.ndarray, int]]:
    """Order and gap t pairs whose solved gap share is at most SHARE, the rarest-step bound for prose."""
    out = []
    for name, ord_ in orders().items():
        pos = np.argsort(ord_)
        count = np.zeros(N)
        for seg in PLAIN:
            a = pos[np.array(seg)]
            count += np.bincount((a[1:] - a[:-1]) % N, minlength=N)
        share = count / count.sum()
        out += [(name, ord_, t) for t in range(N) if share[t] <= SHARE]
        print(f"{name}: lowest gap {int(share.argmin())}, share {share.min():.4f}, kept {int((share <= SHARE).sum())}")
    return out


def streams() -> dict[str, np.ndarray]:
    """Return the non-zero multiplier streams from the prime streams and held keys."""
    raw = {"phi(p_n)": P - 1, "p_n": P}
    for name, k in keys().items():
        if name not in raw:
            raw[name] = k
    out = {}
    for name, s in raw.items():
        out[f"1 + {name} mod 28"] = (1 + s % 28)[:LENGTH]
        nz = (s % N)[s % N != 0]
        if len(nz) < LENGTH:
            nz = np.resize(nz, LENGTH)
        out[f"{name}, zeros dropped"] = nz[:LENGTH]
    return out


@njit(cache=True, parallel=True)
def scan(c, m, ord_, t, sign, lt, lu, inv):
    """Per offset, the best head score over the start runes, and its start."""
    n = len(c)
    res = np.full((OFFSETS, 2), -99.0)
    for off in prange(OFFSETS):
        for start in range(N):
            x, a, b, sc = start, -1, ord_[start], float(lu[ord_[start]])
            for i in range(1, n):
                x = (x + t + inv[(sign * m[off + i]) % N] * (c[i] - c[i - 1])) % N
                r = ord_[x]
                sc += lt[a, b, r] if a >= 0 else lu[r]
                a, b = b, r
                if i == 29 and sc / 30 < -5.0:
                    sc = -1e9
                    break
            if sc / n > res[off, 0]:
                res[off, 0], res[off, 1] = sc / n, start
    return res


def read(c, m, ord_, t, sign, off, start) -> str:
    """Return the first 30 decoded runes as Latin text for a start, offset, order and gap."""
    x, out = start, [int(ord_[start])]
    for i in range(1, 30):
        x = (x + t + int(INV[(sign * int(m[off + i])) % N]) * (c[i] - c[i - 1])) % N
        out.append(int(ord_[x]))
    return lp.latin(out)


def search(c, ks, prs, model) -> dict[str, tuple[float, str]]:
    """Search every multiplier stream, sign, order and gap with early abandonment."""
    a, out = np.array(c, dtype=np.int64), {}
    for name, m in ks.items():
        for sign in (1, -1):
            best = (-99.0, "")
            for oname, ord_, t in prs:
                res = scan(a, m, ord_, t, sign, model.lt, model.lu, INV)
                j = int(res[:, 0].argmax())
                if res[j, 0] > best[0]:
                    text = read(c, m, ord_, t, sign, j, int(res[j, 1]))
                    best = (float(res[j, 0]), f"{oname} t {t} offset {j} :: {text}")
            out[f"{name}, sign {sign:+d}"] = best
    return out


def encipher(plain, *, m, ord_, t) -> list[int]:
    """Encipher by chaining multiplied gaps between rune positions in the keyed order."""
    pos = np.argsort(ord_)
    out = [int(pos[plain[0]])]
    for i in range(1, len(plain)):
        gap = int(pos[plain[i]]) - int(pos[plain[i - 1]]) - t
        out.append((out[-1] + int(m[i]) * gap) % N)
    return out


def main() -> None:
    """Run the planted controls and the prime-gap search on the heads and copies."""
    prs, ks = pairs(), streams()
    print(f"pairs {len(prs)}, streams {len(ks)}", flush=True)
    rng = np.random.default_rng(460)
    best = -99.0
    for name, m in ks.items():
        runs = []
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            _o, ord_, t = prs[int(rng.integers(len(prs)))]
            plant = encipher(PLAIN[3][s : s + d2.HEAD], m=m[off:], ord_=ord_, t=t)
            runs.append(search(plant, {name: m}, prs, HELD)[f"{name}, sign +1"][0])
        best = max(best, *runs)
        print(f"controls {name}: {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    rows = []
    for i, c, cn in d2.CIPHERS:
        real, null = search(c, ks, prs, d2.MODEL), search(cn, ks, prs, d2.MODEL)
        rows += [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]
        print(f"done segment {i}", flush=True)
    k1.report(label=f"#460 bigram-gap chain ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
