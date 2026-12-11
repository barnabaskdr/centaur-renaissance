"""Round #455: forward text under a key read downward. φ(p_n) and p_n from every index, down to 2 and reflecting, or
bouncing between 2 and a book prime; primers reversed or as a pendulum. Read through #442's search.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.totient_stream_variants.descending_prime_stream
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import search
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

LENGTH, LOW, PEAKS = 5600, 2800, (3301, 1033, 761)


def triangle(top: int, *, n: int) -> np.ndarray:
    """Indices rising 0 to top and falling back to 0, repeated to length n."""
    wave = np.r_[np.arange(top + 1), np.arange(top - 1, 0, -1)]
    return wave[np.arange(n) % len(wave)]


def streams() -> dict[str, np.ndarray]:
    """Return the descending, reflecting, bouncing, reversed and pendulum key streams."""
    out = {}
    for name, k in keys().items():
        if name in ("phi(p_n)", "p_n"):
            out[f"{name} down"] = k[:LENGTH][::-1]
            out[f"{name} down, reflecting"] = np.r_[k[:LOW][::-1], k[1:LOW]]
            for q in PEAKS:
                out[f"{name} bouncing at {q}"] = k[triangle(int(np.searchsorted(P, q)), n=LENGTH)]
        else:
            n = next(j for j in range(1, len(k)) if (k[:-j] == k[j:]).all())
            out[f"{name} reversed"] = k[:n][::-1][np.arange(LENGTH) % n]
            out[f"{name} pendulum"] = k[triangle(n - 1, n=LENGTH)]
    return out


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Plant ten controls per stream, then search the heads and permuted copies for hits."""
    ks = streams()
    print(f"streams {len(ks)}, shortest {min(map(len, ks.values()))}", flush=True)
    rng = np.random.default_rng(455)
    best = -99.0
    for name, k in ks.items():
        runs = []
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=k[off:], off=0)
            runs.append(search(c=plant, keys={name: k}, model=HELD)[f"{name}, sign +1"][0])
        best = max(best, *runs)
        print(f"controls {name}, ioc {lp.ioc(k):.3f}: {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    k1.report(label=f"#455 descending and bouncing keys ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
