"""Round #290: base-29 digits of the ten largest Mersenne primes known in 2014, from either end, as a running key at
offsets to 4,999, a 30-rune prefilter then the skip beam on the eight heads beside permuted copies, with a plant.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prime_digit_expansions.mersenne_digits
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal, localcontext

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt

PRE, TOP, OFFSETS, DIGITS, PREC = 30, 8, 5000, 5600, 8600
EXPONENTS = (57885161, 43112609, 42643801, 37156667, 32582657, 30402457, 25964951, 24036583, 20996011, 13466917)
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def base29(n: int, *, length: int) -> list[int]:
    """Return the first LENGTH base-29 digits of n, least significant first."""
    out = []
    for _ in range(length):
        n, d = divmod(n, lp.N)
        out.append(d)
    return out


def low(p: int, length: int) -> list[int]:
    """Return the low-end base-29 digits of 2^p - 1."""
    return base29((pow(2, p, lp.N**length) - 1) % lp.N**length, length=length)


def high(p: int, length: int) -> list[int]:
    """Return the high-end base-29 digits of 2^p, via logarithms at fixed precision, reversed."""
    with localcontext() as ctx:
        ctx.prec = PREC
        ln29 = Decimal(lp.N).ln()
        x = p * Decimal(2).ln() / ln29
        total = int(x) + 1
        n = int(((x - (total - length)) * ln29).exp())
    return base29(n, length=length)[::-1]


def search(c: list[int], keys: dict[str, np.ndarray], model: lp.NGram) -> dict[str, tuple[float, str]]:
    """Prefilter each key at both signs and offsets, then decrypt the best and return scores."""
    out = {}
    for name, k in keys.items():
        win = np.lib.stride_tricks.sliding_window_view(k[: OFFSETS + PRE - 1], PRE)
        for sign in (1, -1):
            pre = model.score_batch((np.array(c[:PRE])[None, :] - sign * win) % lp.N)
            best = (-99.0, "")
            for j in np.argpartition(-pre, TOP)[:TOP]:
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
    """Check the digit routines, run the planted control, then search the heads and copies."""
    check = True
    for p in (521, 607, 1279):
        exact = base29(2**p - 1, length=10_000)
        n = len(np.trim_zeros(exact, "b"))
        check &= low(p, n) == exact[:n] and high(p, n) == exact[:n][::-1]
    keys = {}
    for p in EXPONENTS:
        keys[f"2^{p}-1 low end"] = np.array(low(p, DIGITS), dtype=np.int64)
        keys[f"2^{p}-1 high end"] = np.array(high(p, DIGITS), dtype=np.int64)
    k = keys["2^43112609-1 low end"][1234:]
    ctrl_keys = {"2^43112609-1 low end": keys["2^43112609-1 low end"]}
    ctrl = search(c=k1.encipher(plain=PLAIN[3][: d2.HEAD], k=k, off=0), keys=ctrl_keys, model=HELD)
    ctrl_sc = ctrl["2^43112609-1 low end, sign +1"][0]
    print(f"python {sys.version.split()[0]}; digit check {check}; control {ctrl_sc:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, [(i, c, cn, keys) for i, c, cn in d2.CIPHERS]) for r in rs]
    k1.report(label=f"#290 Mersenne prime digits, skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl_sc)


if __name__ == "__main__":
    main()
