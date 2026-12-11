"""Round #291: Collatz trajectories from 3301 and 1033 chained over successive starts, or one start's trajectory
repeated, mod 29 as the key, a 30-rune prefilter then the skip beam on the eight heads beside permuted copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.modular_orbit_keys.collatz_trajectories
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt

PRE, TOP, OFFSETS, LENGTH = 30, 8, 1000, 1000 + 2 * d2.HEAD + 400
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def trajectory(n: int) -> list[int]:
    """Return the Collatz trajectory of n down to 1."""
    out = [n]
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        out.append(n)
    return out


def chained(n: int) -> np.ndarray:
    """Return Collatz trajectories chained over successive starts from n, mod 29, to the key length."""
    out = []
    while len(out) < LENGTH:
        out += trajectory(n)
        n += 1
    return np.array(out[:LENGTH]) % lp.N


def repeated(n: int) -> np.ndarray:
    """Return one start's Collatz trajectory repeated to the key length, mod 29."""
    t = trajectory(n)
    return np.array((t * (LENGTH // len(t) + 1))[:LENGTH]) % lp.N


STREAMS = {f"chained from {n}": chained(n) for n in (3301, 1033)} | {
    f"{n} repeated": repeated(n) for n in (3301, 1033, 761, 167)
}


def search(c: list[int], model: lp.NGram) -> dict[str, tuple[float, str]]:
    """Prefilter each Collatz stream at both signs and offsets, then decrypt the best offsets."""
    out = {}
    for name, k in STREAMS.items():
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


def _work(item: tuple[int, list[int], list[int]]) -> list[tuple]:
    i, c, cn = item
    real, null = search(c=c, model=d2.MODEL), search(c=cn, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Plant a control on the chained stream, then search every head and report against it."""
    k = STREAMS["chained from 3301"][400:]
    ctrl = search(c=k1.encipher(plain=PLAIN[3][: d2.HEAD], k=k, off=0), model=HELD)["chained from 3301, sign +1"][0]
    lens = {n: len(trajectory(n)) for n in (3301, 1033, 761, 167)}
    print(f"python {sys.version.split()[0]}; trajectory lengths {lens}; control {ctrl:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, d2.CIPHERS) for r in rs]
    k1.report(label=f"#291 Collatz trajectories, skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
