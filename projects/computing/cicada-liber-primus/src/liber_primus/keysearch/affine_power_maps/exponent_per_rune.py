"""Round #289: c = p^e + k mod 29 with the exponent e a unit mod 28 and k both set per rune by the prime stream, three
variants at offsets to 4,999, a 30-rune prefilter then #286's skip beam over the step tables, beside permuted
copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.affine_power_maps.exponent_per_rune
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.grid_and_square_ciphers.cycle_walking_prime_values import decrypt
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

PRE, TOP, OFFSETS = 30, 8, 5000
UNITS = np.array([e for e in range(1, 28) if np.gcd(e, 28) == 1])
TOT = np.array(lp.primes(OFFSETS + 2 * (d2.HEAD + 400) + 2), dtype=np.int64) - 1
ENC = np.array([[pow(p, int(e), lp.N) + k for p in range(lp.N)] for e in UNITS for k in range(lp.N)]) % lp.N
DEC = np.argsort(ENC, axis=1)
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def steps(variant: str, sign: int, length: int) -> np.ndarray:
    """Return the per-rune exponent and key step tables for a variant and sign over all offsets."""
    o, j = np.arange(OFFSETS)[:, None], np.arange(length)[None, :]
    if variant == "pairs":
        e, k = TOT[o + 2 * j], TOT[o + 2 * j + 1]
    else:
        e = k = TOT[o + j]
    k = np.zeros_like(k) if variant == "pure" else sign * k
    return e % len(UNITS) * lp.N + k % lp.N


def search(c: list[int], model: lp.NGram) -> dict[str, tuple[float, str]]:
    """Search the three variants and signs with the prefilter and the skip beam."""
    out = {}
    for variant, signs in (("same prime", (1, -1)), ("pairs", (1, -1)), ("pure", (1,))):
        for sign in signs:
            pre = model.score_batch(DEC[steps(variant=variant, sign=sign, length=PRE), np.array(c[:PRE])[None, :]])
            full = steps(variant=variant, sign=sign, length=len(c) + 400)
            best = (-99.0, "")
            for j in np.argpartition(-pre, TOP)[:TOP]:
                sc, p = decrypt(c=c, s=full[j], enc=ENC, dec=DEC, model=model)
                if sc > best[0]:
                    best = (sc, f"offset {int(j)} :: {lp.latin(p[:30])}")
            out[f"{variant}, sign {sign:+d}"] = best
    return out


def _work(item: tuple[int, list[int], list[int]]) -> list[tuple]:
    i, c, cn = item
    real, null = search(c=c, model=d2.MODEL), search(c=cn, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Run the planted control and the search on the unsolved heads and permuted copies."""
    s, out, j = steps(variant="pairs", sign=1, length=d2.HEAD + 400)[1500], [], 0
    for pr in PLAIN[3][: d2.HEAD]:
        c = int(ENC[s[j], pr])
        j += 1
        if out and c == out[-1] and avoid.RNG.random() < 0.81:
            c = int(ENC[s[j], pr])
            j += 1
        out.append(c)
    ctrl = search(c=out, model=HELD)["pairs, sign +1"][0]
    print(f"python {sys.version.split()[0]}; units {UNITS.tolist()}; control {ctrl:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, d2.CIPHERS) for r in rs]
    k1.report(label=f"#289 stream-set exponents, skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
