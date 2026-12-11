"""Round #506: plaintext differenced before the stream, c_i = p_i + u·p_(i−1) + k, u = ±1, run on or reset at each
word. The recursion from a guessed last rune returns plain text, so the scorer needs no new model.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.autokey_feedback.plaintext_predifference
"""

import functools
import operator
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, NEED, OFFSETS, PLAIN, PRE, TOP
from liber_primus.keysearch.shared_engines.skip_key_decoder import BEAM
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

N, CHUNK, WINDOWS = lp.N, 8, (0, 30, 60)
STREAMS = keys()
SEGS = lp.segments()
OPENS = {i: np.cumsum([0, *[len(w) for w in SEGS[i][0]]]) for i in lp.UNSOLVED}


def opens(i: int, n: int) -> np.ndarray:
    """Which of the first n runes of a segment open a word."""
    m = np.zeros(n, bool)
    m[OPENS[i][OPENS[i] < n]] = True
    return m


def encipher(plain: list[int], *, k: np.ndarray, off: int, u: int, starts, rng: np.random.Generator) -> list[int]:
    """Encipher with the previous plaintext rune added to the key, optionally reset at each word."""
    out, j, prev, ln = [], off, 0, len(k)
    for t, p in enumerate(plain):
        prev = 0 if starts is not None and starts[t] else prev
        c = (p + u * prev + int(k[j % ln])) % N
        j += 1
        if out and c == out[-1] and rng.random() < 0.81:
            c = (p + u * prev + int(k[j % ln])) % N
            j += 1
        out.append(c)
        prev = p
    return out


def decrypt(c: list[int], *, k: np.ndarray, j0: int, r0: int, u: int, s: int, reset, model: lp.NGram) -> tuple:
    """Skip beam from key index j0 with last plaintext rune r0; a word start clears it when reset is given."""
    beams: list[tuple] = [(0.0, j0, r0, ())]
    ln = len(k)
    for i, ci in enumerate(c):
        nxt = []
        for sc, j, prev, p in beams:
            m = 0 if reset is not None and reset[i] else prev
            opts = [((ci - u * m - s * int(k[j % ln])) % N, j + 1)]
            if i and ci != c[i - 1]:
                q = (ci - u * m - s * int(k[(j + 1) % ln])) % N
                if (q + u * m + s * int(k[j % ln])) % N == c[i - 1]:
                    opts.append((q, j + 2))
            for r, j2 in opts:
                inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r]
                nxt.append((sc + float(inc), j2, r, (*p, r)))
        beams = sorted(nxt, key=lambda b: -b[0])[:BEAM]
    return beams[0][0] / len(c), beams[0][3]


def prefilter(c: np.ndarray, win: np.ndarray, u: int, s: int, reset, model: lp.NGram) -> np.ndarray:
    """Mean score of every (offset, last rune), no skip inside the window."""
    x = (c[None, :] - s * win) % N
    p = np.empty((x.shape[0], N, PRE), dtype=np.intp)
    prev = np.tile(np.arange(N), (x.shape[0], 1))
    for t in range(PRE):
        if reset is not None and reset[t]:
            prev = np.zeros_like(prev)
        prev = (x[:, t : t + 1] - u * prev) % N
        p[:, :, t] = prev
    return model.lt[p[:, :, :-2], p[:, :, 1:-1], p[:, :, 2:]].mean(axis=2)


def search(c: list[int], words: np.ndarray, forms: list[tuple], model: lp.NGram) -> dict[tuple, tuple[float, str]]:
    """Search every stream, sign and reset form by prefilter and recursion from a guessed rune."""
    a, res = np.array(c), {}
    for form in forms:
        name, u, reset, s = form
        k = STREAMS[name]
        win = np.lib.stride_tricks.sliding_window_view(k[: OFFSETS + PRE + NEED], PRE)[: OFFSETS + NEED // 2]
        best = (-99.0, "")
        for w in WINDOWS:
            m = words[w:] if reset else None
            pre = prefilter(a[w : w + PRE], win, u, s, m, model)
            for idx in np.argsort(-pre, axis=None)[:TOP]:
                j, r = np.unravel_index(idx, pre.shape)
                sc, p = decrypt(c[w:], k=k, j0=int(j), r0=int(r), u=u, s=s, reset=m, model=model)
                if sc > best[0]:
                    best = (sc, f"window {w} offset {int(j)} :: {lp.latin(list(p[:30]))}")
        res[form] = best
    return res


def _work(item: tuple) -> list[tuple]:
    i, c, cn, forms = item
    m = opens(i, len(c))
    real, null = search(c, m, forms, d2.MODEL), search(cn, m, forms, d2.MODEL)
    return [(real[f][0], null[f][0], f"{f[0]}, u {f[1]:+d}, reset {f[2]}, sign {f[3]:+d}", i, real[f][1]) for f in real]


def main() -> None:
    """Run the planted controls and the pre-difference search on the heads and nulls."""
    forms = [(n, u, r, s) for n in STREAMS for u in (1, -1) for r in (False, True) for s in (1, -1)]
    print(f"forms {len(forms)}; searches {8 * len(forms)}", flush=True)
    rng = np.random.default_rng(506)
    whole = functools.reduce(operator.iadd, PLAIN, [])
    long = (whole * (12_956 // len(whole) + 1))[:12_956]
    for n in ("phi(p_n)", "p_n", "DIVINITY", "KNOWTHIS"):
        print(
            f"ioc {n}: {[round(lp.ioc(encipher(long, k=STREAMS[n], off=0, u=u, starts=None, rng=rng)), 4) for u in (1, -1)]}",
            flush=True,
        )
    best, reach, runs = -99.0, 0, 0
    for n in STREAMS:
        for u in (1, -1):
            for reset in (False, True):
                f, got = (n, u, reset, 1), []
                for _ in range(5):
                    i = int(rng.choice(list(lp.UNSOLVED)))
                    s0, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
                    m = opens(i, d2.HEAD)
                    plain = PLAIN[3][s0 : s0 + d2.HEAD]
                    c = encipher(plain, k=STREAMS[n], off=off, u=u, starts=m if reset else None, rng=rng)
                    got.append(search(c, m, [f], HELD)[f][0])
                best, reach, runs = max(best, *got), reach + sum(g >= -4.5 for g in got), runs + 5
                print(f"control {f[:3]}: {sum(g >= -4.5 for g in got)} of 5, worst {min(got):.3f}", flush=True)
    print(f"controls reach {reach} of {runs}, best {best:.3f}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    chunks = [forms[j : j + CHUNK] for j in range(0, len(forms), CHUNK)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        items = [(i, c, cn, ch) for ch in chunks for i, c, cn in d2.CIPHERS]
        rows = [r for part in pool.map(_work, items) for r in part]
    k1.report(label=f"#506 pre-differenced plaintext ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
