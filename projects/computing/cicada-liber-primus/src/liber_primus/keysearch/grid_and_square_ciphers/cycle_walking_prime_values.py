"""Round #286: cycle-walking on the Gematria prime values, v = P(p) + s mod M repeated until v is a Gematria prime, for
M of 113, 127 and 128 under the totients and the solved keys' prime values, with a skip beam over the step tables.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.grid_and_square_ciphers.cycle_walking_prime_values
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import BEAM

PRE, TOP, OFFSETS, MODULI = 30, 8, 5000, (113, 127, 128)
GP = lp.primes(lp.N)
TOT = np.array(lp.primes(OFFSETS + 2 * d2.HEAD + 400), dtype=np.int64) - 1
WORDS = {w: np.array([GP[r] for r in runes(w)], dtype=np.int64) for w in ("DIVINITY", "FIRFUMFERENFE")}
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def tables(m: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the encipher and decipher tables of the cycle-walk for a modulus."""
    pos = {v: r for r, v in enumerate(GP)}
    enc = np.tile(np.arange(lp.N), (m, 1))
    for s in range(1, m):
        for r in range(lp.N):
            v = (GP[r] + s) % m
            while v not in pos:
                v = (v + s) % m
            enc[s, r] = pos[v]
    return enc, np.argsort(enc, axis=1)


TABLES = {m: tables(m) for m in MODULI}


def streams(m: int, sign: int, length: int) -> dict[str, np.ndarray]:
    """Return the totient and solved-key step streams mod M as windows of a given length."""
    out = {"totients": np.lib.stride_tricks.sliding_window_view(sign * TOT[: OFFSETS + length - 1], length) % m}
    for w, v in WORDS.items():
        out[w] = sign * v[(np.arange(len(v))[:, None] + np.arange(length)) % len(v)] % m
    return out


def decrypt(c: list[int], *, s: np.ndarray, enc: np.ndarray, dec: np.ndarray, model: lp.NGram) -> tuple[float, tuple]:
    """Decrypt by skip beam over the cycle-walk step tables."""
    beams = [(0.0, 0, ())]
    for i, ci in enumerate(c):
        nxt = []
        for sc, j, p in beams:
            opts = [(int(dec[s[j], ci]), j + 1)]
            if i and ci != c[i - 1]:
                q = int(dec[s[j + 1], ci])
                if enc[s[j], q] == c[i - 1]:
                    opts.append((q, j + 2))
            for r, j2 in opts:
                inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r]
                nxt.append((sc + float(inc), j2, (*p, r)))
        beams = sorted(nxt, key=lambda b: -b[0])[:BEAM]
    return beams[0][0] / len(c), beams[0][2]


def search(c: list[int], model: lp.NGram) -> dict[str, tuple[float, str]]:
    """Return the best score and decrypt per stream over all moduli and signs."""
    out = {}
    for m, (enc, dec) in TABLES.items():
        for sign in (1, -1):
            short, full = streams(m=m, sign=sign, length=PRE), streams(m=m, sign=sign, length=len(c) + 400)
            for name, st in short.items():
                pre = model.score_batch(dec[st, np.array(c[:PRE])[None, :]])
                best = (-99.0, "")
                for j in np.argpartition(-pre, min(TOP, len(pre) - 1))[:TOP]:
                    sc, p = decrypt(c=c, s=full[name][j], enc=enc, dec=dec, model=model)
                    if sc > best[0]:
                        best = (sc, f"offset {int(j)} :: {lp.latin(p[:30])}")
                out[f"M {m}, {name}, sign {sign:+d}"] = best
    return out


def _work(item: tuple[int, list[int], list[int]]) -> list[tuple]:
    i, c, cn = item
    real, null = search(c=c, model=d2.MODEL), search(c=cn, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Run the planted control, then the cycle-walking search on the heads and permuted copies."""
    enc = TABLES[127][0]
    s, out, j = TOT[2000:] % 127, [], 0
    for pr in PLAIN[3][: d2.HEAD]:
        c = int(enc[s[j], pr])
        j += 1
        if out and c == out[-1] and avoid.RNG.random() < 0.81:
            c = int(enc[s[j], pr])
            j += 1
        out.append(c)
    ctrl = search(c=out, model=HELD)["M 127, totients, sign +1"][0]
    print(f"python {sys.version.split()[0]}; control {ctrl:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, d2.CIPHERS) for r in rs]

    k1.report(label=f"#286 cycle-walking on prime values, skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
