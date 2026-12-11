"""Round #413: a per-rune affine cipher, c = a_n p + b_n mod 29, a and b from the prime streams, n and the primers, the
same offset on both; a 30-rune prefilter and a skip beam on the top eight, on the eight heads.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.affine_power_maps.per_rune_affine
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines import skip_key_decoder as b_skipdec
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, NEED, OFFSETS, PLAIN, PRE, TOP

M, SIZE = lp.N, OFFSETS + NEED
P = np.array(lp.primes(SIZE), dtype=np.int64)
INV = np.array([1] + [pow(a, -1, M) for a in range(1, M)], dtype=np.int64)
STREAMS = {"phi(p_n)": (P - 1) % M, "p_n": P % M, "n": np.arange(1, SIZE + 1) % M} | {
    w: np.resize(np.array(runes(w)), SIZE) for w in k1.PRIMERS
}


def forward(a: np.ndarray) -> np.ndarray:
    """A zero multiplier cannot be inverted, so it acts as one."""
    return np.where(a == 0, 1, a)


def encipher(plain: list[int], *, a: np.ndarray, b: np.ndarray, off: int, rng: np.random.Generator) -> list[int]:
    """Encipher with a per-rune affine map, inserting doublets at the observed rate."""
    out, j = [], off
    for p in plain:
        c = (int(a[j]) * p + int(b[j])) % M
        j += 1
        if out and c == out[-1] and rng.random() < 0.81:
            c = (int(a[j]) * p + int(b[j])) % M
            j += 1
        out.append(c)
    return out


def decrypt(c: list[int], *, a: np.ndarray, b: np.ndarray, model: lp.NGram) -> tuple[float, tuple]:
    """Skip beam: a rune read at j, or at j + 1 where reading it at j would have repeated the last cipher rune."""
    beams: list[tuple] = [(0.0, 0, ())]
    for i, ci in enumerate(c):
        nxt = []
        for sc, j, p in beams:
            opts = [(((ci - int(b[j])) * int(INV[a[j]])) % M, j + 1)]
            if i and ci != c[i - 1]:
                q = ((ci - int(b[j + 1])) * int(INV[a[j + 1]])) % M
                if (int(a[j]) * q + int(b[j])) % M == c[i - 1]:
                    opts.append((q, j + 2))
            for r, j2 in opts:
                inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else 0.0
                nxt.append((sc + float(inc), j2, (*p, r)))
        beams = sorted(nxt, key=lambda t: -t[0])[: b_skipdec.BEAM]
    return beams[0][0] / len(c), beams[0][2]


def search(c: list[int], model: lp.NGram, pairs: list[tuple[str, str, int, bool]]) -> dict[tuple, tuple[float, str]]:
    """Search every stream pair, sign and inverse form with the prefilter and the skip beam."""
    head = np.array(c[:PRE])
    out = {}
    for an, bn, sign, inverse in pairs:
        a = forward(STREAMS[an])
        a = INV[a] if inverse else a
        b = sign * STREAMS[bn] % M
        wa = np.lib.stride_tricks.sliding_window_view(a[: OFFSETS + PRE - 1], PRE)
        wb = np.lib.stride_tricks.sliding_window_view(b[: OFFSETS + PRE - 1], PRE)
        pre = model.score_batch(((head[None, :] - wb) * INV[wa]) % M)
        best = (-99.0, "")
        for j in np.argsort(-pre)[:TOP]:
            sc, p = decrypt(c, a=a[int(j) :], b=b[int(j) :], model=model)
            if sc > best[0]:
                best = (sc, f"offset {int(j)} :: {lp.latin(list(p[:30]))}")
        out[an, bn, sign, inverse] = best
    return out


def _work(item: tuple) -> list[tuple]:
    i, c, cn, pairs = item
    real, null = search(c, d2.MODEL, pairs), search(cn, d2.MODEL, pairs)
    return [(real[k][0], null[k][0], " ".join(map(str, k)), i, real[k][1]) for k in real]


def main() -> None:
    """Run the planted controls and the per-rune affine search on the eight heads."""
    rng = np.random.default_rng(413)
    pairs = [(a, b, s, v) for a in STREAMS for b in STREAMS for s in (1, -1) for v in (False, True)]
    print(f"python {sys.version.split()[0]}; forms {len(pairs)}; searches {8 * len(pairs)}", flush=True)
    best = -99.0
    for an, bn in (("p_n", "phi(p_n)"), ("phi(p_n)", "p_n"), ("n", "phi(p_n)"), ("DIVINITY", "p_n")):
        runs = []
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            plant = encipher(PLAIN[3][s : s + d2.HEAD], a=forward(STREAMS[an]), b=STREAMS[bn], off=off, rng=rng)
            runs.append(search(plant, HELD, [(an, bn, 1, False)])[an, bn, 1, False][0])
        best = max(best, *runs)
        print(f"controls {an}, {bn}: {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    n = len(pairs) // 8 + 1
    chunks = [pairs[j : j + n] for j in range(0, len(pairs), n)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        jobs = [(i, c, cn, ch) for i, c, cn in d2.CIPHERS for ch in chunks]
        rows = [r for part in pool.map(_work, jobs) for r in part]
    k1.report(label=f"#413 per-rune affine ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
