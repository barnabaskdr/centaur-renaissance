"""Round #525: word-block diffusion under a stream: each word's runes go through a unit lower-triangular matrix (prefix
sums or Pascal's) before the key, c = M*p + s*k with the skip rule on the cipher. The inverse is lower-triangular
too, so the skip beam carries each word's key-stripped history.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.unit_keyed_searches.word_block_diffusion
"""

import functools
import operator
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from math import comb

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback.plaintext_predifference import opens
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, NEED, OFFSETS, PLAIN, PRE, TOP
from liber_primus.keysearch.shared_engines.skip_key_decoder import BEAM
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

N, CHUNK, WINDOWS, LONG = lp.N, 8, (0, 30, 60), 40
STREAMS = keys()
FORWARD = {
    "prefix": np.tril(np.ones((LONG, LONG), dtype=np.int64)),
    "Pascal": np.array([[comb(i, j) % N for j in range(LONG)] for i in range(LONG)], dtype=np.int64),
}
INVERSE = {
    "prefix": np.eye(LONG, dtype=np.int64) - np.eye(LONG, k=-1, dtype=np.int64),
    "Pascal": np.array([[(-1) ** (i - j) * comb(i, j) % N for j in range(LONG)] for i in range(LONG)], dtype=np.int64),
}


def positions(starts: np.ndarray) -> np.ndarray:
    """Each rune's place within its word, from a word-start mask."""
    pos, out = 0, np.zeros(len(starts), dtype=np.int64)
    for t, s in enumerate(starts):
        pos = 0 if s else pos + 1
        out[t] = pos
    return out


def encipher(
    plain: list[int], *, k: np.ndarray, off: int, m: str, starts: np.ndarray, rng: np.random.Generator
) -> list:
    """Return the plaintext diffused word by word and enciphered with the key under the skip rule."""
    out, j, pos = [], off, positions(starts)
    y = np.zeros(len(plain), dtype=np.int64)
    for t, q in enumerate(pos):
        w0 = t - q
        y[t] = int(FORWARD[m][q, : q + 1] @ np.array(plain[w0 : t + 1])) % N
    for t in range(len(plain)):
        c = (int(y[t]) + int(k[j % len(k)])) % N
        j += 1
        if out and c == out[-1] and rng.random() < 0.81:
            c, j = (int(y[t]) + int(k[j % len(k)])) % N, j + 1
        out.append(c)
    return out


def decrypt(c: list[int], *, k: np.ndarray, j0: int, m: str, s: int, pos: np.ndarray, model: lp.NGram) -> tuple:
    """Skip beam on the key-stripped runes y; each plaintext rune is the inverse row applied to the word's y so far."""
    inv, ln = INVERSE[m], len(k)
    beams: list[tuple] = [(0.0, j0, (), ())]
    for i, ci in enumerate(c):
        q, nxt = int(pos[i]), []
        for sc, j, ys, p in beams:
            ys = () if q == 0 else ys
            opts = [((ci - s * int(k[j % ln])) % N, j + 1)]
            if i and ci != c[i - 1]:
                y2 = (ci - s * int(k[(j + 1) % ln])) % N
                if (y2 + s * int(k[j % ln])) % N == c[i - 1]:
                    opts.append((y2, j + 2))
            for y, j2 in opts:
                hist = (*ys, y)[-LONG:]
                r = int(inv[min(q, LONG - 1), : len(hist)] @ np.array(hist)) % N if q < LONG else y
                inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r]
                nxt.append((sc + float(inc), j2, hist, (*p, r)))
        beams = sorted(nxt, key=lambda b: -b[0])[:BEAM]
    return beams[0][0] / len(c), beams[0][3]


def block(pos: np.ndarray, m: str) -> np.ndarray:
    """The window's inverse as one matrix, word by word; a word cut by the window's start counts from there."""
    n, out = len(pos), np.zeros((len(pos), len(pos)), dtype=np.int64)
    local = positions(np.r_[True, pos[1:] == 0])
    for t in range(n):
        q = int(min(local[t], LONG - 1))
        out[t, t - q : t + 1] = INVERSE[m][q, : q + 1]
    return out


def search(c: list[int], starts: np.ndarray, forms: list[tuple], model: lp.NGram) -> dict[tuple, tuple[float, str]]:
    """Prefilter each form's offsets at several windows, then decode the top candidates."""
    a, res, pos = np.array(c), {}, positions(starts)
    for form in forms:
        name, m, s = form
        k = STREAMS[name]
        win = np.lib.stride_tricks.sliding_window_view(k[: OFFSETS + PRE + NEED], PRE)[: OFFSETS + NEED // 2]
        best = (-99.0, "")
        for w0 in WINDOWS:
            w = w0 + int(np.argmax(pos[w0:] == 0))
            x = (a[w : w + PRE][None, :] - s * win) % N
            p = x @ block(pos[w : w + PRE], m).T % N
            pre = model.score_batch(p)
            for j in np.argsort(-pre)[:TOP]:
                sc, txt = decrypt(c[w:], k=k, j0=int(j), m=m, s=s, pos=pos[w:], model=model)
                if sc > best[0]:
                    best = (sc, f"window {w} offset {int(j)} :: {lp.latin(list(txt[:30]))}")
        res[form] = best
    return res


def _work(item: tuple) -> list[tuple]:
    i, c, cn, forms = item
    st = opens(i, len(c))
    real, null = search(c, st, forms, d2.MODEL), search(cn, st, forms, d2.MODEL)
    return [(real[f][0], null[f][0], f"{f[0]}, {f[1]}, sign {f[2]:+d}", i, real[f][1]) for f in real]


def main() -> None:
    """Print control IoCs, plant controls per form, then search every head and permuted copy."""
    forms = [(n, m, s) for n in STREAMS for m in FORWARD for s in (1, -1)]
    print(f"forms {len(forms)}; searches {8 * len(forms)}", flush=True)
    rng = np.random.default_rng(525)
    whole = functools.reduce(operator.iadd, PLAIN, [])
    long = (whole * (12_956 // len(whole) + 1))[:12_956]
    st_one = np.zeros(len(whole), bool)
    st_one[np.cumsum([0, *[len(w) for ws in lp.plain_segments() for w in ws]])[:-1]] = True
    st_long = np.tile(st_one, 12_956 // len(whole) + 1)[:12_956]
    for n in ("phi(p_n)", "p_n", "DIVINITY"):
        print(
            f"ioc {n}: {[round(lp.ioc(encipher(long, k=STREAMS[n], off=0, m=m, starts=st_long, rng=rng)), 4) for m in FORWARD]}"
        )
    best, reach, runs = -99.0, 0, 0
    for n in STREAMS:
        for m in FORWARD:
            f, got = (n, m, 1), []
            for _ in range(5):
                i = int(rng.choice([h for h, _, _ in d2.CIPHERS]))
                s0, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
                st = opens(i, d2.HEAD)
                c = encipher(PLAIN[3][s0 : s0 + d2.HEAD], k=STREAMS[n], off=off, m=m, starts=st, rng=rng)
                got.append(search(c, st, [f], HELD)[f][0])
            best, reach, runs = max(best, *got), reach + sum(g >= k1.HIT for g in got), runs + 5
            print(f"control {f[:2]}: {sum(g >= k1.HIT for g in got)} of 5, worst {min(got):.3f}", flush=True)
    print(f"controls reach {reach} of {runs}, best {best:.3f}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    chunks = [forms[j : j + CHUNK] for j in range(0, len(forms), CHUNK)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        items = [(i, c, cn, ch) for ch in chunks for i, c, cn in d2.CIPHERS]
        rows = [r for part in pool.map(_work, items) for r in part]
    k1.report(label=f"#525 word-block diffusion ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
