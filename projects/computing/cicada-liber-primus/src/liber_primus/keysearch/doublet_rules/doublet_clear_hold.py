"""Round #453: on a would-be doublet the rune goes in clear, the key held or spent. First the solved pages: would each
clear F, enciphered at its key, have equalled the rune before it? Then a beam that may read a rune clear only where
the rule allows, c_i + k_j = c_(i-1), so about 1 rune in 29 branches.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.doublet_rules.doublet_clear_hold
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import OFFSETS, WINDOWS
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN, PRE, TOP
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

BEAM, RATE, WIDTH, N = 4, 0.81, 64, lp.N
KEYS = {1: "D I U I N I T Y", 5: "F I R F U M F E R E N F E"}


def solved() -> None:
    """Check on the solved pages whether each clear F, enciphered at its key, would have doubled."""
    segs = lp.segments()
    for i in (1, 5, 16):
        c = [r for w in segs[i][0] for r in w]
        k = [lp.LATIN.index(x) for x in KEYS[i].split()] if i in KEYS else lp.key_stream(len(c), kind="totient")
        runs = []
        for s in (1, -1):
            sk = [s * x for x in k]
            plain, held = lp.beam_decrypt(cipher=c, sign=1, shift=0, key=sk, model=d2.MODEL, width=WIDTH)
            runs.append((d2.MODEL.score(plain), sk, plain, held))
        score, sk, _, held = max(runs, key=lambda r: r[0])
        before = after = 0
        for h in sorted(held):
            v = (lp.F + sk[(h - sum(x < h for x in held)) % len(sk)]) % N
            before += h > 0 and v == c[h - 1]
            after += h + 1 < len(c) and v == c[h + 1]
        print(
            f"solved {i}: {len(c)} runes, score {score:.3f}, clear F {len(held)}, equal before {before}, after {after}"
        )


def decrypt(c: list[int], *, k: np.ndarray, sign: int, hold: bool, model: lp.NGram) -> tuple[float, tuple]:
    """Decrypt by beam that may read a rune clear where it equals the previous cipher rune."""
    beams: list[tuple] = [(0.0, 0, ())]
    for i, ci in enumerate(c):
        nxt = []
        for sc, j, p in beams:
            kj = int(k[j % len(k)])
            opts = [((ci - sign * kj) % N, j + 1)]
            if i and (ci + sign * kj) % N == c[i - 1]:
                opts.append((ci, j if hold else j + 1))
            for r, j2 in opts:
                inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r]
                nxt.append((sc + float(inc), j2, (*p, r)))
        beams = sorted(nxt, key=lambda b: -b[0])[:BEAM]
    return beams[0][0] / len(c), beams[0][2]


def search(c: list[int], ks: dict[str, np.ndarray], hold: bool, model: lp.NGram) -> dict[str, tuple[float, str]]:
    """#442's three windows; a clear rune leaves the key behind the text, so a later window tries entries ahead."""
    out, a = {}, np.array(c)
    for name, k in ks.items():
        win = np.lib.stride_tricks.sliding_window_view(k[: OFFSETS + PRE + 60], PRE)
        for sign in (1, -1):
            starts = set()
            for w in WINDOWS:
                pre = model.score_batch((a[w : w + PRE][None, :] - sign * win) % N)
                starts |= {int(j) - w + b for j in np.argsort(-pre)[:TOP] for b in range(w // 20 + 1) if int(j) >= w}
            best = (-99.0, "")
            for j in starts:
                sc, p = decrypt(c, k=k[j:], sign=sign, hold=hold, model=model)
                if sc > best[0]:
                    best = (sc, f"offset {j} :: {lp.latin(list(p[:30]))}")
            out[f"{name}, sign {sign:+d}"] = best
    return out


def encipher(plain: list[int], *, k: np.ndarray, hold: bool, rng: np.random.Generator) -> list[int]:
    """Encipher with a would-be doublet written in clear, the key held or spent."""
    out: list[int] = []
    j = 0
    for p in plain:
        v = (p + int(k[j])) % N
        if out and v == out[-1] and rng.random() < RATE:
            out.append(p)
            j += 0 if hold else 1
            continue
        out.append(v)
        j += 1
    return out


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks, hold = item
    real, null = search(c, ks, hold, d2.MODEL), search(cn, ks, hold, d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Run the solved-page check and controls, then the clear-hold search on the heads and copies."""
    ks = keys()
    rng = np.random.default_rng(453)
    if not os.environ.get("CONTROLS_ONLY"):
        solved()
    best = {True: -99.0, False: -99.0}
    for name, k in ks.items():
        for hold in (True, False):
            runs = []
            for _ in range(10):
                s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
                plant = encipher(PLAIN[3][s : s + d2.HEAD], k=k[off:], hold=hold, rng=rng)
                runs.append(search(plant, {name: k}, hold, HELD)[f"{name}, sign +1"][0])
            best[hold] = max(best[hold], *runs)
            print(f"controls {name} hold {hold}: {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    for hold in (True, False):
        with ProcessPoolExecutor(max_workers=8) as pool:
            rows = [r for part in pool.map(_work, [(i, c, cn, ks, hold) for i, c, cn in d2.CIPHERS]) for r in part]
        k1.report(label=f"#453 clear rune, key held {hold} ({len(rows)} searches)", rows=rows, ctrl=best[hold])


if __name__ == "__main__":
    sys.exit(main())
