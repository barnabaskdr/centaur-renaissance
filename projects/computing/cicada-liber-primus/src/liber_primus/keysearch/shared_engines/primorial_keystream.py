"""Round #304: base-29 digits of 3301#, 1033#, 3301^3301, 3301^1033 and 2^3301, from either end, as a running key at
offsets to min(4,999, digits - 260); a 30-rune prefilter then the skip beam on the eight heads and permuted copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.shared_engines.primorial_keystream
"""

import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prime_digit_expansions.mersenne_digits import PLAIN, base29
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt

PRE, TOP, OFFSETS, NEED = 30, 8, 5000, 260
_SIEVE = np.ones(3302, dtype=bool)
_SIEVE[:2] = False
for _q in range(2, 58):
    if _SIEVE[_q]:
        _SIEVE[_q * _q :: _q] = False
NUMBERS = {
    "3301#": math.prod(int(p) for p in np.flatnonzero(_SIEVE)),
    "1033#": math.prod(int(p) for p in np.flatnonzero(_SIEVE[:1034])),
    "3301^3301": 3301**3301,
    "3301^1033": 3301**1033,
    "2^3301": 2**3301,
}
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def streams() -> dict[str, np.ndarray]:
    """Return each number's base-29 digit stream read from its top end and from its low end."""
    out = {}
    for name, n in NUMBERS.items():
        d = base29(n, length=8000)
        d = d[: len(np.trim_zeros(d, "b"))]
        out[f"{name} top end"] = np.array(d[::-1], dtype=np.int64)
        out[f"{name} low end"] = np.array(np.trim_zeros(d, "f"), dtype=np.int64)
    return out


def search(c: list[int], keys: dict[str, np.ndarray], model: lp.NGram) -> dict[str, tuple[float, str]]:
    """Prefilter each stream's offsets and signs, then skip-decode the top candidates."""
    out = {}
    for name, k in keys.items():
        n = max(1, min(OFFSETS, len(k) - NEED))
        win = np.lib.stride_tricks.sliding_window_view(k[: n + PRE - 1], PRE)
        for sign in (1, -1):
            pre = model.score_batch((np.array(c[:PRE])[None, :] - sign * win) % lp.N)
            best = (-99.0, "")
            for j in np.argsort(-pre)[:TOP]:
                sc, p = decrypt(c, k=k[int(j) :], off=0, sign=sign, model=model)
                if sc > best[0]:
                    best = (sc, f"offset {int(j)} :: {lp.latin(p[:30])}")
            out[f"{name}, sign {sign:+d}"] = best
    return out


def _work(item: tuple[int, list[int], list[int], dict[str, np.ndarray]]) -> list[tuple]:
    i, c, cn, keys = item
    real, null = search(c=c, keys=keys, model=d2.MODEL), search(c=cn, keys=keys, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Plant a control in 3301^3301, then search every head and permuted copy over a pool."""
    keys = streams()
    name = "3301^3301 top end"
    plant = k1.encipher(plain=PLAIN[3][: d2.HEAD], k=keys[name][1234:], off=0)
    ctrl = search(c=plant, keys={name: keys[name]}, model=HELD)[f"{name}, sign +1"][0]
    sizes = ", ".join(f"{k} {len(v)}" for k, v in keys.items())
    print(f"python {sys.version.split()[0]}; {sizes}; control {ctrl:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, [(i, c, cn, keys) for i, c, cn in d2.CIPHERS]) for r in rs]
    k1.report(label=f"#304 primorial and power digits, skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
