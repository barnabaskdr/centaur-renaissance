"""Round #458: a key from wrapped or rounded arithmetic, hidden from any exact-arithmetic search. Powers in doubles via
fmod; powers, Fibonacci and the primorial wrapped at 32 or 64 bits, unsigned or signed with a floored remainder; the
last two in doubles up to infinity. Read through #442's search; the expected cipher IoC comes from the solved text.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.number_theory_streams.overflow_arithmetic_key
"""

import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import search
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, NEED, PLAIN
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

LENGTH, N = 5600, lp.N
SOLVED = np.bincount(np.concatenate([np.array(x) for x in PLAIN]), minlength=N) / sum(map(len, PLAIN))


def wrap(x: int, bits: int, signed: bool) -> int:
    """Return x wrapped to a fixed-width unsigned or signed integer."""
    v = x & ((1 << bits) - 1)
    return v - (1 << bits) if signed and v >> (bits - 1) else v


def wrapped(step: list[int], *, bits: int, signed: bool) -> np.ndarray:
    """Return the wrapped values of a sequence at a bit width, mod 29."""
    return np.array([wrap(x, bits, signed) % N for x in step], dtype=np.int64)


def trimmed(vals: list[float]) -> np.ndarray:
    """Return the finite doubles mod 29, followed by zeros once the sequence overflows."""
    live = [int(math.fmod(v, N)) for v in vals if math.isfinite(v)]
    return np.r_[np.array(live, dtype=np.int64), np.zeros(NEED, dtype=np.int64)]


def fibonacci(n: int) -> list[int]:
    """Return the first n Fibonacci numbers."""
    out, a, b = [], 1, 1
    for _ in range(n):
        out.append(a)
        a, b = b, a + b
    return out


def primorial(ps: list[int]) -> list[int]:
    """Return the running products of the primes as exact integers."""
    return list(np.cumprod(np.array(ps, dtype=object)))


def doubles(step, *, n: int) -> list[float]:
    """Return n terms in doubles of the Fibonacci or the running product of a step."""
    out, a, b = [], 1.0, 1.0
    for x in range(n):
        out.append(a)
        a, b = (b, a + b) if step is None else (a * step[x], b)
    return out


def streams() -> dict[str, np.ndarray]:
    """Return every wrapped and double-precision power, Fibonacci and primorial key stream."""
    ps = [int(p) for p in P[:LENGTH]]
    base = {"p": ps, "phi(p)": [p - 1 for p in ps]}
    out = {}
    for name, b in base.items():
        for j in range(4, 10):
            out[f"{name}^{j} double"] = np.array([int(math.fmod(float(x) ** j, N)) for x in b], dtype=np.int64)
        for bits, jays in ((32, range(3, 10)), (64, range(5, 10))):
            for j in jays:
                for signed in (False, True):
                    out[f"{name}^{j} {'i' if signed else 'u'}{bits}"] = wrapped(
                        [x**j for x in b], bits=bits, signed=signed
                    )
    fib, prim = fibonacci(LENGTH), primorial(ps)
    for bits in (32, 64):
        for signed in (False, True):
            tag = f"{'i' if signed else 'u'}{bits}"
            out[f"fibonacci {tag}"], out[f"primorial {tag}"] = (
                wrapped(fib, bits=bits, signed=signed),
                wrapped(prim, bits=bits, signed=signed),
            )
    out["fibonacci double"] = trimmed(doubles(None, n=LENGTH))
    out["primorial double"] = trimmed(doubles(ps, n=LENGTH))
    return out


def cipher_ioc(k: np.ndarray) -> float:
    """Return the expected cipher index of coincidence of the key stream under the solved text."""
    key = np.bincount(k, minlength=N) / len(k)
    c = np.array([SOLVED[(i - np.arange(N)) % N] @ key for i in range(N)])
    return float(N * c @ c)


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Run planted controls per stream, then search every head and report against the best control."""
    ks = streams()
    print(f"streams {len(ks)}", flush=True)
    rng = np.random.default_rng(458)
    best = -99.0
    for name, k in ks.items():
        runs = []
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, max(1, len(k) - 2 * NEED)))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=k[off:], off=0)
            runs.append(search(c=plant, keys={name: k}, model=HELD)[f"{name}, sign +1"][0])
        best = max(best, *runs)
        r = sorted(round(x, 3) for x in runs)
        reach = sum(x >= -4.5 for x in r)
        print(f"controls {name}, len {len(k)}, cipher ioc {cipher_ioc(k):.4f}: {reach}, {r[0]}, {r[-1]}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    k1.report(label=f"#458 overflow and float artefacts ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
