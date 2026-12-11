"""Round #442: one key rune per prime, the multiplicative order of a base modulo p_n or its index (p_n - 1)/order, mod
29, through #304's skip search on the eight heads. An order divides φ(p). A prime dividing the base gives 0.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.number_theory_streams.multiplicative_orders
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, NEED, OFFSETS, PLAIN, PRE, TOP
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

BASES = (2, 3301, 1033)
SIZE = OFFSETS + NEED
WINDOWS = (0, 30, 60)


def order(a: int, p: int) -> int:
    """Return the multiplicative order of a modulo the prime p, or 0 if p divides a."""
    if a % p == 0:
        return 0
    n, m, q = p - 1, p - 1, 2
    while q * q <= m:
        if m % q == 0:
            while m % q == 0:
                m //= q
            while n % q == 0 and pow(a, n // q, p) == 1:
                n //= q
        q += 1
    if m > 1 and pow(a, n // m, p) == 1:
        n //= m
    return n


def streams() -> dict[str, np.ndarray]:
    """Return the order and index key streams per base, mod 29."""
    out = {}
    for a in BASES:
        ords = [order(a, p) for p in P[:SIZE].tolist()]
        out[f"ord(a={a})"] = np.array(ords, dtype=np.int64) % lp.N
        out[f"index(a={a})"] = (
            np.array([(p - 1) // o if o else 0 for p, o in zip(P[:SIZE].tolist(), ords, strict=True)], dtype=np.int64)
            % lp.N
        )
    return out


def search(c: list[int], keys: dict[str, np.ndarray], model: lp.NGram) -> dict[str, tuple[float, str]]:
    """#304's search over three windows, so a skip in the first can miss; a later window tries the entry 0 to 3 back."""
    out, a = {}, np.array(c)
    for name, k in keys.items():
        win = np.lib.stride_tricks.sliding_window_view(k[: OFFSETS + PRE + 60], PRE)
        for sign in (1, -1):
            starts = set()
            for w in WINDOWS:
                pre = model.score_batch((a[w : w + PRE][None, :] - sign * win) % lp.N)
                starts |= {
                    int(j) - w - b for j in np.argsort(-pre)[:TOP] for b in range(w // 20 + 1) if int(j) >= w + b
                }
            best = (-99.0, "")
            for j in starts:
                sc, p = decrypt(c, k=k[j:], off=0, sign=sign, model=model)
                if sc > best[0]:
                    best = (sc, f"offset {j} :: {lp.latin(p[:30])}")
            out[f"{name}, sign {sign:+d}"] = best
    return out


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Run planted controls per stream, then search every head and report against the best control."""
    ks = streams()
    print(f"python {sys.version.split()[0]}; streams {len(ks)}; shortest {min(map(len, ks.values()))}", flush=True)
    rng = np.random.default_rng(442)
    best = -99.0
    for name, k in ks.items():
        runs = []
        print(f"{name}: ioc {lp.ioc(k):.3f}", flush=True)
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=k[off:], off=0)
            runs.append(search(c=plant, keys={name: k}, model=HELD)[f"{name}, sign +1"][0])
        best = max(best, *runs)
        print(f"controls {name}: {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    k1.report(label=f"#442 multiplicative orders ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
