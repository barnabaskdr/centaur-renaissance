"""Round #503: c_i = p + k + t·F, F = φ of the last cipher rune's prime or of the last two's product, under a named
key. F uses only cipher runes, so it peels off; the skip then sits on the peeled chain or on the cipher itself.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.autokey_feedback.totient_cipher_feedback
"""

import functools
import itertools
import operator
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import WINDOWS
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN, PRE, TOP
from liber_primus.keysearch.shared_engines.skip_key_decoder import BEAM
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

N, CHUNK = lp.N, 8
PHI = (np.array(lp.primes(N)) - 1) % N
STREAMS = keys()


def term(c: np.ndarray, lag: int) -> np.ndarray:
    """F at every position from lag on, aligned with c[lag:]."""
    return PHI[c[:-1]][1:] * PHI[c[:-2]] % N if lag == 2 else PHI[c[:-1]]


def encipher(plain: list[int], *, k: np.ndarray, off: int, form: tuple, rng: np.random.Generator) -> list[int]:
    """Encipher with the totient of the previous cipher runes fed back into the key."""
    lag, t, place = form
    out, j, last, ln = list(rng.integers(0, N, lag).tolist()), off, -1, len(k)
    for p in plain:
        f = PHI[out[-1]] * (PHI[out[-2]] if lag == 2 else 1) % N
        x = (p + int(k[j % ln])) % N
        c = int(x + t * f) % N
        j += 1
        if (x == last if place == "peeled" else c == out[-1]) and rng.random() < 0.81:
            x, j = (p + int(k[j % ln])) % N, j + 1
            c = int(x + t * f) % N
        last = x
        out.append(c)
    return out


def decrypt(x: np.ndarray, *, tgt: np.ndarray, k: np.ndarray, off: int, s: int, model: lp.NGram) -> tuple[float, tuple]:
    """Skip beam on peeled x; tgt[i] is the peeled value a read at j may not give, so a skip needs it to."""
    beams: list[tuple] = [(0.0, off, ())]
    ln = len(k)
    for i, xi in enumerate(x.tolist()):
        nxt = []
        for sc, j, p in beams:
            opts = [((xi - s * int(k[j % ln])) % N, j + 1)]
            if i and xi != tgt[i]:
                q = (xi - s * int(k[(j + 1) % ln])) % N
                if (q + s * int(k[j % ln])) % N == tgt[i]:
                    opts.append((q, j + 2))
            for r, j2 in opts:
                inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r]
                nxt.append((sc + float(inc), j2, (*p, r)))
        beams = sorted(nxt, key=lambda b: -b[0])[:BEAM]
    return beams[0][0] / len(x), beams[0][2]


def search(c: list[int], forms: list[tuple], model: lp.NGram) -> dict[tuple, tuple[float, str]]:
    """Search every form by peeling the cipher-only feedback and decoding the named key."""
    a, res = np.array(c), {}
    for form in forms:
        name, lag, t, place, s = form
        k, f = STREAMS[name], term(a, lag)
        x = (a[lag:] - t * f) % N
        tgt = np.r_[-1, x[:-1] if place == "peeled" else (a[lag:-1] - t * f[1:]) % N]
        win = np.lib.stride_tricks.sliding_window_view(k[: OFFSETS + PRE + 60], PRE)
        starts = set()
        for w in WINDOWS:
            pre = model.score_batch((x[w : w + PRE][None, :] - s * win) % N)
            starts |= {int(j) - w - b for j in np.argsort(-pre)[:TOP] for b in range(w // 20 + 1) if int(j) >= w + b}
        best = (-99.0, "")
        for j in sorted(starts):
            sc, p = decrypt(x, tgt=tgt, k=k, off=j, s=s, model=model)
            if sc > best[0]:
                best = (sc, f"offset {j} :: {lp.latin(list(p[:30]))}")
        res[form] = best
    return res


def _work(item: tuple) -> list[tuple]:
    i, c, cn, forms = item
    real, null = search(c, forms, d2.MODEL), search(cn, forms, d2.MODEL)
    return [
        (real[f][0], null[f][0], f"{f[0]}, lag {f[1]}, t {f[2]:+d}, {f[3]}, sign {f[4]:+d}", i, real[f][1])
        for f in real
    ]


def main() -> None:
    """Run the planted controls and the totient feedback search on the heads and nulls."""
    forms = [
        (n, lag, t, place, s)
        for n in STREAMS
        for lag in (1, 2)
        for t in (1, -1)
        for place in ("peeled", "cipher")
        for s in (1, -1)
    ]
    print(f"forms {len(forms)}; searches {8 * len(forms)}", flush=True)
    rng = np.random.default_rng(503)
    whole = functools.reduce(operator.iadd, PLAIN, [])
    long = (whole * (12_956 // len(whole) + 1))[:12_956]
    for lag in (1, 2):
        for place in ("peeled", "cipher"):
            for n in ("phi(p_n)", "p_n", "DIVINITY"):
                c = encipher(long, k=STREAMS[n], off=0, form=(lag, 1, place), rng=rng)
                dbl = sum(a == b for a, b in itertools.pairwise(c))
                print(f"sim lag {lag} {place} {n}: ioc {lp.ioc(c):.4f}, doublets {dbl}", flush=True)
    best, reach, runs = -99.0, 0, 0
    for n in STREAMS:
        for lag in (1, 2):
            for place in ("peeled", "cipher"):
                f, got = (n, lag, 1, place, 1), []
                for _ in range(5):
                    s0, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
                    c = encipher(PLAIN[3][s0 : s0 + d2.HEAD], k=STREAMS[n], off=off, form=f[1:4], rng=rng)
                    got.append(search(c, [f], HELD)[f][0])
                best, reach, runs = max(best, *got), reach + sum(g >= -4.5 for g in got), runs + 5
                print(
                    f"control {n} lag {lag} {place}: {sum(g >= -4.5 for g in got)} of 5, worst {min(got):.3f}",
                    flush=True,
                )
    print(f"controls reach {reach} of {runs}, best {best:.3f}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    chunks = [forms[j : j + CHUNK] for j in range(0, len(forms), CHUNK)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        items = [(i, c, cn, ch) for ch in chunks for i, c, cn in d2.CIPHERS]
        rows = [r for part in pool.map(_work, items) for r in part]
    k1.report(label=f"#503 totient feedback ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
