"""Round #324: Python 3 `random.seed` (SHA-512 string seeding) on D2's phrases and in-book integers, `randint(0, 28)`
or `int(random() * 29)`, a 30-rune prefilter then the skip beam on the 64 best per head and sign, against copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_era_generators.python_seed_streams
"""

import random
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt

PRE, TOP, LENGTH = 30, 64, 400
INTS = (3301, 1033, 761, 167, 1231507051321, 845145127, 1595277641, int.from_bytes(k1.DWH, "big"))


def stream(seed: bytes | int | str, mapping: str) -> np.ndarray:
    """Return LENGTH draws of Python's random for a seed, as randint or int(random()*29)."""
    g = random.Random(seed)
    if mapping == "randint":
        return np.array([g.randint(0, 28) for _ in range(LENGTH)], dtype=np.int64)
    return np.array([int(g.random() * 29) for _ in range(LENGTH)], dtype=np.int64)


def keys() -> tuple[list[str], np.ndarray]:
    """Return the names and key array for every seed and mapping."""
    names, ks = [], []
    for seed in [*d2.seeds(), *INTS]:
        for mapping in ("randint", "random*29"):
            names.append(f"{str(seed)[:40]} {mapping}")
            ks.append(stream(seed=seed, mapping=mapping))
    return names, np.array(ks)


def search(c: list[int], names: list[str], ks: np.ndarray, model: lp.NGram) -> tuple[float, str]:
    """Prefilter every key at both signs, then decrypt the best and return the top score."""
    out = (-99.0, "")
    for sign in (1, -1):
        pre = model.score_batch((np.array(c[:PRE])[None, :] - sign * ks[:, :PRE]) % lp.N)
        for j in np.argsort(-pre)[:TOP]:
            sc, p = decrypt(c, k=ks[j], off=0, sign=sign, model=model)
            if sc > out[0]:
                out = (sc, f"{names[j]} sign {sign:+d} :: {lp.latin(p[:30])}")
    return out


def _work(item: tuple[int, list[int], list[int]]) -> tuple:
    i, c, cn = item
    names, ks = keys()
    r, n = search(c=c, names=names, ks=ks, model=d2.MODEL), search(c=cn, names=names, ks=ks, model=d2.MODEL)
    return (r[0], n[0], "python 3 seed", i, r[1])


def main() -> None:
    """Run the planted control, then search the heads and permuted copies and report."""
    names, ks = keys()
    plant = k1.encipher(plain=PLAIN[3][: d2.HEAD], k=stream(seed="DIVINITY", mapping="randint"), off=0)
    ctrl = search(c=plant, names=names, ks=ks, model=HELD)[0]
    print(f"python {sys.version.split()[0]}; keys {len(names)}; control {ctrl:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_work, [(i, list(c), list(cn)) for i, c, cn in d2.CIPHERS]))
    k1.report(label=f"#324 Python 3 seeded random keys, skip rule ({len(rows)} heads)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
