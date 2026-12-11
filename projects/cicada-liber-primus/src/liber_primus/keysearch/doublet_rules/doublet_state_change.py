"""Round #398: a would-be doublet changes the key state and the change persists: the sign flips, the stream reverses,
or it jumps by the previous cipher rune. A beam branches where the event is consistent, φ(p), p and the primers.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.doublet_rules.doublet_state_change
"""

import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN, PRE, TOP
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

RULES, BEAM, HEAD, RATE = ("flip", "reverse", "jump"), 6, 200, 0.81


def event(rule: str, *, j: int, step: int, sign: int, prev: int) -> tuple[int, int, int]:
    """Return the state after a would-be doublet: j is the key index just used, not yet advanced."""
    if rule == "flip":
        return j + step, step, -sign
    if rule == "reverse":
        return j - step, -step, sign
    return j + prev + step, step, sign


def encipher(plain: list[int], *, k: np.ndarray, off: int, rule: str, rng: random.Random) -> list[int]:
    """Encipher with a would-be doublet changing the key state under the given rule."""
    out: list[int] = []
    j, step, sign = off, 1, 1
    for p in plain:
        c = (p + sign * int(k[j % len(k)])) % lp.N
        if out and c == out[-1] and rng.random() < RATE:
            j, step, sign = event(rule, j=j, step=step, sign=sign, prev=out[-1])
            c = (p + sign * int(k[j % len(k)])) % lp.N
        j += step
        out.append(c)
    return out


def decrypt(c: list[int], *, k: np.ndarray, off: int, sign: int, rule: str, model: lp.NGram) -> tuple[float, tuple]:
    """Decrypt by beam branching where a doublet event would change the key state."""
    n = len(k)
    beams = [(0.0, off, 1, sign, ())]
    for i, ci in enumerate(c):
        nxt = []
        for sc, j, step, s, p in beams:
            opts = [((ci - s * int(k[j % n])) % lp.N, j + step, step, s)]
            if i and ci != c[i - 1]:
                q = (c[i - 1] - s * int(k[j % n])) % lp.N
                j2, step2, s2 = event(rule, j=j, step=step, sign=s, prev=c[i - 1])
                if (q + s2 * int(k[j2 % n])) % lp.N == ci:
                    opts.append((q, j2 + step2, step2, s2))
            for r, j3, step3, s3 in opts:
                inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r]
                nxt.append((sc + float(inc), j3, step3, s3, (*p, r)))
        beams = sorted(nxt, key=lambda b: -b[0])[:BEAM]
    return beams[0][0] / len(c), beams[0][4]


def search(c: list[int], k: np.ndarray, rule: str, sign: int, model: lp.NGram) -> tuple[float, str]:
    """Return the best score and decrypt over offsets, prefiltered then beamed, for one rule."""
    win = np.lib.stride_tricks.sliding_window_view(k[: OFFSETS + PRE - 1], PRE)
    pre = model.score_batch((np.array(c[:PRE])[None, :] - sign * win) % lp.N)
    best = (-99.0, "")
    for j in np.argsort(-pre)[:TOP]:
        sc, p = decrypt(c, k=k, off=int(j), sign=sign, rule=rule, model=model)
        if sc > best[0]:
            best = (float(sc), f"offset {int(j)} :: {lp.latin(list(p)[:30])}")
    return best


def _work(item: tuple) -> tuple:
    name, rule, sign, i, c, cn, k = item
    real, null = search(c, k, rule, sign, d2.MODEL), search(cn, k, rule, sign, d2.MODEL)
    return real[0], null[0], f"{rule} {name} {sign:+d}", i, real[1]


def main() -> None:
    """Run the planted controls, then every state-change rule on the heads and permuted copies."""
    ks = keys()
    print(f"python {sys.version.split()[0]}; streams {len(ks)}", flush=True)
    py = random.Random(398)
    rng = np.random.default_rng(398)
    best = []
    for rule in RULES:
        runs = []
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - HEAD)), int(rng.integers(0, 4000))
            plant = encipher(PLAIN[3][s : s + HEAD], k=ks["phi(p_n)"], off=off, rule=rule, rng=py)
            runs.append(search(plant, ks["phi(p_n)"], rule, 1, HELD)[0])
        print(f"controls {rule}: {sorted(round(r, 3) for r in runs)}", flush=True)
        best.append(max(runs))
    if os.environ.get("CONTROLS_ONLY"):
        return
    items = [(n, r, s, i, c, cn, k) for n, k in ks.items() for r in RULES for s in (1, -1) for i, c, cn in d2.CIPHERS]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(_work, items, chunksize=8))
    k1.report(label=f"#398 key state ({len(rows)} searches)", rows=rows, ctrl=min(best))


if __name__ == "__main__":
    main()
