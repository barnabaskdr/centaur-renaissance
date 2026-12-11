"""Round #493: c = a·x over GF(29), x = p + k doublet-free by skips, a stepping when the plaintext hits a rune class of
about a fifth, so doublets arise only at steps. The class and the step rule are named: no free multiplier.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.affine_power_maps.clocked_multiplier
"""

import functools
import operator
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.affine_power_maps.per_rune_affine import INV
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines import skip_key_decoder as b_skipdec
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, NEED, OFFSETS, PLAIN, PRE, TOP
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

M, BAND, WINDOWS, CHUNK = lp.N, (0.13, 0.26), (0, 30, 60), 16
SOLVED = np.bincount(np.concatenate([np.array(x) for x in PLAIN]), minlength=M) / sum(map(len, PLAIN))
STEPS = {
    "+1": np.array([0, *range(2, M), 1]),
    "-1": np.array([0, 28, *range(1, 28)]),
    "*2": np.array([a * 2 % M for a in range(M)]),
    "/2": np.array([a * 15 % M for a in range(M)]),
}
STREAMS = keys()
# A primer repeats, so its offsets stop at its length.
SPAN = {n: (OFFSETS if n in ("phi(p_n)", "p_n") else len(runes(n))) for n in STREAMS}


def classes() -> list[tuple[int, ...]]:
    """Return the rune classes of one or two runes whose solved share lies in the band."""
    sets = [(a,) for a in range(M)] + list(combinations(range(M), 2))
    return [c for c in sets if BAND[0] <= SOLVED[list(c)].sum() <= BAND[1]]


def mask(c: tuple[int, ...]) -> np.ndarray:
    """Return the boolean rune mask of a class."""
    m = np.zeros(M, bool)
    m[list(c)] = True
    return m


def encipher(plain: list[int], *, k: np.ndarray, off: int, cls: np.ndarray, step: np.ndarray, a: int) -> list[int]:
    """Encipher with the multiplier stepping whenever the plaintext falls in the class."""
    out, j, last = [], off, -1
    for p in plain:
        x = (p + int(k[j % len(k)])) % M
        j += 1
        if x == last:
            x = (p + int(k[j % len(k)])) % M
            j += 1
        last = x
        out.append(a * x % M)
        a = int(step[a]) if cls[p] else a
    return out


def decrypt(
    c: list[int], *, k: np.ndarray, j0: int, a0: int, s: int, cls: np.ndarray, step: np.ndarray, model
) -> tuple:
    """Skip beam on the inner chain: a rune read at j, or at j + 1 where reading it at j repeats the last inner rune."""
    beams: list[tuple] = [(0.0, j0, a0, -1, ())]
    ln = len(k)
    for ci in c:
        nxt = []
        for sc, j, a, last, p in beams:
            x = ci * int(INV[a]) % M
            opts = [((x - s * int(k[j % ln])) % M, j + 1)]
            q = (x - s * int(k[(j + 1) % ln])) % M
            if (q + s * int(k[j % ln])) % M == last:
                opts.append((q, j + 2))
            for r, j2 in opts:
                inc = float(model.lt[p[-2], p[-1], r]) if len(p) >= 2 else 0.0
                nxt.append((sc + inc, j2, int(step[a]) if cls[r] else a, x, (*p, r)))
        beams = sorted(nxt, key=lambda t: -t[0])[: b_skipdec.BEAM]
    return beams[0][0] / len(c), beams[0][4]


def prefilter(c: np.ndarray, win: np.ndarray, s: int, cls: np.ndarray, step: np.ndarray, model) -> np.ndarray:
    """Mean score of every (offset, starting multiplier), no skip inside the window."""
    a = np.tile(np.arange(1, M), (win.shape[0], 1))
    out = np.empty((*a.shape, PRE), dtype=np.int8)
    for t in range(PRE):
        p = (c[t] * INV[a] - s * win[:, t : t + 1]) % M
        out[:, :, t] = p
        a = np.where(cls[p], step[a], a)
    z = out.astype(np.intp)
    return model.lt[z[:, :, :-2], z[:, :, 1:-1], z[:, :, 2:]].mean(axis=2)


def search(c: list[int], forms: list[tuple], model) -> dict[tuple, tuple[float, str]]:
    """Search every stream, class, step and sign form over the offsets for text."""
    a, res = np.array(c), {}
    for form in forms:
        name, cl, st, s = form
        k, cls, step = STREAMS[name], mask(cl), STEPS[st]
        win = np.lib.stride_tricks.sliding_window_view(k[: SPAN[name] + PRE - 1 + NEED], PRE)[: SPAN[name] + NEED // 2]
        best = (-99.0, "")
        for w in WINDOWS:
            pre = prefilter(a[w : w + PRE], win, s, cls, step, model)
            for idx in np.argsort(-pre, axis=None)[:TOP]:
                j, m = np.unravel_index(idx, pre.shape)
                sc, p = decrypt(c[w:], k=k, j0=int(j), a0=int(m) + 1, s=s, cls=cls, step=step, model=model)
                if sc > best[0]:
                    best = (sc, f"window {w} offset {int(j)} a {int(m) + 1} :: {lp.latin(list(p[:30]))}")
        res[form] = best
    return res


def _work(item: tuple) -> list[tuple]:
    i, c, cn, forms = item
    real, null = search(c, forms, d2.MODEL), search(cn, forms, d2.MODEL)
    return [(real[f][0], null[f][0], f"{f[0]} class {f[1]} step {f[2]} sign {f[3]:+d}", i, real[f][1]) for f in real]


def main() -> None:
    """Run the controls and the clocked-multiplier search on the unsolved heads and nulls."""
    cs = classes()
    forms = [(n, c, st, s) for n in STREAMS for c in cs for st in STEPS for s in (1, -1)]
    print(f"classes {len(cs)}; forms {len(forms)}; searches {8 * len(forms)}", flush=True)
    rng = np.random.default_rng(493)
    whole = functools.reduce(operator.iadd, PLAIN, [])
    long = (whole * (12_956 // len(whole) + 1))[:12_956]
    for n, k in STREAMS.items():
        print(f"ioc {n}: {lp.ioc(encipher(long, k=k, off=0, cls=mask(cs[0]), step=STEPS['+1'], a=1)):.4f}", flush=True)
    best, reach = -99.0, 0
    for j in range(40):
        n = list(STREAMS)[j % 3] if j % 2 else "phi(p_n)"
        c, st = cs[int(rng.integers(len(cs)))], list(STEPS)[j % 4]
        s0, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, min(4000, SPAN[n])))
        plant = encipher(
            PLAIN[3][s0 : s0 + d2.HEAD], k=STREAMS[n], off=off, cls=mask(c), step=STEPS[st], a=int(rng.integers(1, M))
        )
        f = (n, c, st, 1)
        sc = search(plant, [f], HELD)[f][0]
        best, reach = max(best, sc), reach + (sc >= -4.5)
        print(f"control {j} {n} {c} {st}: {sc:.3f}", flush=True)
    print(f"controls reach {reach} of 40, best {best:.3f}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    chunks = [forms[j : j + CHUNK] for j in range(0, len(forms), CHUNK)]
    limit = int(os.environ.get("TIMING", 0)) or len(chunks)
    with ProcessPoolExecutor(max_workers=8) as pool:
        items = [(i, cn, cn, ch) for ch in chunks[:limit] for i, c, cn in d2.CIPHERS] if limit < len(chunks) else None
        items = items or [(i, c, cn, ch) for ch in chunks for i, c, cn in d2.CIPHERS]
        rows = [r for part in pool.map(_work, items) for r in part]
    k1.report(label=f"#493 clocked multiplier ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
