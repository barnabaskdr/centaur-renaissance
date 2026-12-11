"""Round #502: stop-and-go clocking, the key index advancing 1 or 2 by a one-bit class of the last cipher rune, with
the skip rule. The cipher fixes every step, so all offsets of a window can be scored at once before the beam.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.chained_step_models.stop_and_go_clocking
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
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN, PRE, TOP
from liber_primus.keysearch.shared_engines.skip_key_decoder import BEAM
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

N, CHUNK, WINDOWS, PV = lp.N, 8, (0, 30, 60), np.array(lp.primes(lp.N))
_PS = {int(p) for p in lp.primes(40)}
CLASSES = {
    "residue": np.array([r in {x * x % N for x in range(1, N)} for r in range(N)]),
    "parity": np.arange(N) % 2 == 1,
    "prime mod 4": PV % 4 == 1,
    "twin": np.array([int(p) - 2 in _PS or int(p) + 2 in _PS for p in PV]),
}
STREAMS = keys()


def gate(cls: str, pol: int) -> np.ndarray:
    """Return the key advance, 1 or 2, for each rune from its class and polarity."""
    return 1 + (CLASSES[cls] ^ bool(pol)).astype(np.int64)


def encipher(plain: list[int], *, k: np.ndarray, off: int, step: np.ndarray, rng: np.random.Generator) -> list[int]:
    """Encipher with the key index clocked by the previous cipher rune, doublets at the observed rate."""
    out, j, ln = [], off, len(k)
    for p in plain:
        c, at = (p + int(k[j % ln])) % N, j
        if out and c == out[-1] and rng.random() < 0.81:
            at = j + 1
            c = (p + int(k[at % ln])) % N
        out.append(c)
        j = at + int(step[c])
    return out


def decrypt(c: list[int], *, k: np.ndarray, off: int, s: int, step: np.ndarray, model: lp.NGram) -> tuple[float, tuple]:
    """Skip beam: a rune read at j, or at j + 1 where reading it at j repeats the last cipher rune."""
    beams: list[tuple] = [(0.0, off, ())]
    ln = len(k)
    for i, ci in enumerate(c):
        nxt = []
        for sc, j, p in beams:
            opts = [((ci - s * int(k[j % ln])) % N, j)]
            if i and ci != c[i - 1]:
                q = (ci - s * int(k[(j + 1) % ln])) % N
                if (q + s * int(k[j % ln])) % N == c[i - 1]:
                    opts.append((q, j + 1))
            for r, at in opts:
                inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r]
                nxt.append((sc + float(inc), at + int(step[ci]), (*p, r)))
        beams = sorted(nxt, key=lambda b: -b[0])[:BEAM]
    return beams[0][0] / len(c), beams[0][2]


def search(c: list[int], forms: list[tuple], model: lp.NGram) -> dict[tuple, tuple[float, str]]:
    """Score every offset of each form at once, then run the beam on the best."""
    a, res = np.array(c), {}
    for form in forms:
        name, cls, pol, s = form
        k, step = STREAMS[name], gate(cls, pol)
        rel = np.r_[0, np.cumsum(step[a[:-1]])]
        starts = set()
        for w in WINDOWS:
            idx = rel[w : w + PRE] - rel[w]
            entry = np.arange(OFFSETS + int(rel[w]))
            pre = model.score_batch((a[w : w + PRE][None, :] - s * k[entry[:, None] + idx]) % N)
            starts |= {int(j) - int(rel[w]) - b for j in np.argsort(-pre)[:TOP] for b in range(w // 20 + 1)}
        best = (-99.0, "")
        for j in sorted(x for x in starts if x >= 0):
            sc, p = decrypt(c, k=k, off=j, s=s, step=step, model=model)
            if sc > best[0]:
                best = (sc, f"offset {j} :: {lp.latin(list(p[:30]))}")
        res[form] = best
    return res


def _work(item: tuple) -> list[tuple]:
    i, c, cn, forms = item
    real, null = search(c, forms, d2.MODEL), search(cn, forms, d2.MODEL)
    return [(real[f][0], null[f][0], f"{f[0]}, {f[1]}, polarity {f[2]}, sign {f[3]:+d}", i, real[f][1]) for f in real]


def main() -> None:
    """Run the planted controls, then every stream, class, polarity and sign on the heads and copies."""
    forms = [(n, c, p, s) for n in STREAMS for c in CLASSES for p in (0, 1) for s in (1, -1)]
    print(
        f"forms {len(forms)}; searches {8 * len(forms)}; shares {[round(float(v.mean()), 3) for v in CLASSES.values()]}"
    )
    rng = np.random.default_rng(502)
    whole = functools.reduce(operator.iadd, PLAIN, [])
    long = (whole * (12_956 // len(whole) + 1))[:12_956]
    for n, k in STREAMS.items():
        got = [lp.ioc(encipher(long, k=k, off=0, step=gate(c, 0), rng=rng)) for c in CLASSES]
        print(f"ioc {n}: {min(got):.4f} to {max(got):.4f}", flush=True)
    best, reach, runs = -99.0, 0, 0
    for n in STREAMS:
        for c in CLASSES:
            f, got = (n, c, 0, 1), []
            for _ in range(5):
                s0, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
                got.append(
                    search(
                        encipher(PLAIN[3][s0 : s0 + d2.HEAD], k=STREAMS[n], off=off, step=gate(c, 0), rng=rng),
                        [f],
                        HELD,
                    )[f][0]
                )
            best, reach, runs = max(best, *got), reach + sum(g >= -4.5 for g in got), runs + 5
            print(f"control {n} {c}: {sum(g >= -4.5 for g in got)} of 5, worst {min(got):.3f}", flush=True)
    print(f"controls reach {reach} of {runs}, best {best:.3f}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    chunks = [forms[j : j + CHUNK] for j in range(0, len(forms), CHUNK)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        items = [(i, c, cn, ch) for ch in chunks for i, c, cn in d2.CIPHERS]
        rows = [r for part in pool.map(_work, items) for r in part]
    k1.report(label=f"#502 stop-and-go ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
