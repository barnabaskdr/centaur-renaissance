"""Roadmap #090: #089's search on the sums and differences of two named streams at offsets 4,096 to 13,999, and on
their products mod 29 at offsets 0 to 13,999. Shared rule, trials clause per part, two controls.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.named_numeric_streams.pair_sums_and_products
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import combinations

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.named_numeric_streams import late_offset_pairs as r89
from liber_primus.keysearch.named_numeric_streams import plain_numeric_streams as r80
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

WHOLE = (0, 14_000)


@cache
def _model() -> lp.NGram:
    return lp.NGram([[r for w in ws for r in w] for ws in lp.plain_segments()])


@cache
def products() -> dict[str, np.ndarray]:
    """Return the product mod 29 of every pair of named streams."""
    ks = r89.streams()
    return {f"{a} * {b}": (ks[a] * ks[b]) % lp.N for a, b in combinations(ks, 2)}


def _work(item: tuple[str, str, int, list[int], list[int]]) -> tuple[float, float, str, str, str, int]:
    part, name, i, c, cn = item
    k, span = (r89.pairs()[name], r89.LATE) if part == "late" else (products()[name], WHOLE)
    m = _model()
    real, null = r89.search(c=c, k=k, span=span, model=m), r89.search(c=cn, k=k, span=span, model=m)
    return real[0], null[0], real[1], part, name, i


def report(label: str, *, rows: list[tuple]) -> None:
    """Print the real and null maxima, hit counts, trials clause and the top four searches."""
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(
        f"#090 {label}: searches {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}; "
        f"real hits {int((real >= r80.HIT).sum())}, null hits {int((null >= r80.HIT).sum())}; "
        f"trials clause (real max > null max): {real.max() > null.max()}"
    )
    for r in sorted(rows, reverse=True)[:4]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[4]} | segment {r[5]} {r[2]}")


def main() -> None:
    """Run both controls, then search the pair sums and products on every head and report."""
    rng = np.random.default_rng(3301)
    segs = lp.segments()
    plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    print(f"python {sys.version.split()[0]}; pairs {len(r89.pairs())}; products {len(products())}")
    r89.control(label="primes + Fibonacci", k=r89.pairs()["primes + Fibonacci"], off=9_000, span=r89.LATE, plain=plain)
    r89.control(label="primes * phi(n)", k=products()["primes * phi(n)"], off=5_000, span=WHOLE, plain=plain)
    items = []
    for i in lp.UNSOLVED:
        c = [r for w in segs[i][0] for r in w][: r80.HEAD]
        if len(c) == r80.HEAD:
            cn = [int(x) for x in dshuffle(c=np.array(c), rng=rng)]
            items += [("late", name, i, c, cn) for name in r89.pairs()]
            items += [("products", name, i, c, cn) for name in products()]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(_work, items))
    report(label="stream pairs, late", rows=[r for r in rows if r[3] == "late"])
    report(label="stream products", rows=[r for r in rows if r[3] == "products"])


if __name__ == "__main__":
    main()
