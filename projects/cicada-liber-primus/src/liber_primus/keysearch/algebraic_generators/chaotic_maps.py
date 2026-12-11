"""Round #335: logistic (r 4, 3.99) and tent (μ 1.9999) maps from 0.3301, 0.1033 and 0.761, digits ⌊29·frac(10^k·x)⌋
for k 0 to 8, through #304's prefilter and skip beam at offsets to 4,999 on the eight heads and copies, with a
plant.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.algebraic_generators.chaotic_maps
"""

import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN, _work, search

COUNT = 8000
MAPS = {
    "logistic 4": lambda x: 4.0 * x * (1.0 - x),
    "logistic 3.99": lambda x: 3.99 * x * (1.0 - x),
    "tent 1.9999": lambda x: 1.9999 * min(x, 1.0 - x),
}


def orbit(f, *, x: float) -> list[float]:
    """Return the orbit of a map from a starting value."""
    out = []
    for _ in range(COUNT):
        x = f(x)
        out.append(x)
    return out


def streams() -> dict[str, np.ndarray]:
    """Return the digit streams of every map, start value and digit position."""
    out = {}
    for name, f in MAPS.items():
        for x0 in (0.3301, 0.1033, 0.761):
            xs = orbit(f=f, x=x0)
            for k in range(9):
                d = [int(29 * math.modf(10**k * x)[0]) for x in xs]
                out[f"{name} x0 {x0} k {k}"] = np.array(d, dtype=np.int64)
    return out


def main() -> None:
    """Run the planted control and the chaotic-map search on the heads and copies."""
    keys = streams()
    name = "logistic 4 x0 0.3301 k 3"
    plant = k1.encipher(plain=PLAIN[3][: d2.HEAD], k=keys[name], off=777)
    ctrl = search(c=plant, keys={name: keys[name]}, model=HELD)[f"{name}, sign +1"][0]
    flat = min(len(set(v[-1000:].tolist())) for v in keys.values())
    print(
        f"python {sys.version.split()[0]}; streams {len(keys)}; fewest distinct digits in a tail {flat}; "
        f"control {ctrl:.3f}",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, [(i, c, cn, keys) for i, c, cn in d2.CIPHERS]) for r in rs]
    k1.report(label=f"#335 logistic and tent map keys, skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
