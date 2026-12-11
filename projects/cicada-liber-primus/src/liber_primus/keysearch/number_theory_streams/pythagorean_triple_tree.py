"""Round #569: Berggren's tree of primitive Pythagorean triples from (3, 4, 5), read breadth-first or depth-first (pre-
order, children A, B, C, depth capped at 10 or 11). Values mod 29: odd leg, even leg, hypotenuse, smaller or larger
leg, or each triple's three in turn. #006.4's skip beam to 64 KiB. Stages: control, real.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.number_theory_streams.pythagorean_triple_tree
"""

import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N = lp.N
K = e4.SPAN + 3 * d2.HEAD
BERGGREN = (
    ((1, -2, 2), (2, -1, 2), (2, -2, 3)),
    ((1, 2, 2), (2, 1, 2), (2, 2, 3)),
    ((-1, 2, 2), (-2, 1, 2), (-2, 2, 3)),
)


def children(t: tuple[int, int, int]) -> list[tuple[int, int, int]]:
    """Return the three Berggren children of a primitive Pythagorean triple."""
    a, b, c = t
    return [
        (x[0] * a + x[1] * b + x[2] * c, y[0] * a + y[1] * b + y[2] * c, z[0] * a + z[1] * b + z[2] * c)
        for x, y, z in BERGGREN
    ]


def breadth(n: int) -> list[tuple[int, int, int]]:
    """Return the first n triples of the tree in breadth-first order."""
    out, q = [], deque([(3, 4, 5)])
    while len(out) < n:
        t = q.popleft()
        out.append(t)
        q.extend(children(t))
    return out


def depth(cap: int) -> list[tuple[int, int, int]]:
    """Return the tree's triples in pre-order down to the depth cap."""
    out, stack = [], [((3, 4, 5), 0)]
    while stack:
        t, d = stack.pop()
        out.append(t)
        if d < cap:
            stack.extend((c, d + 1) for c in reversed(children(t)))
    return out


def streams() -> dict[str, np.ndarray]:
    """Return the key streams from each reading order and triple component, mod 29."""
    out = {}
    for order, ts in (
        ("breadth-first", breadth(K)),
        ("depth-first cap 10", depth(10)),
        ("depth-first cap 11", depth(11)),
    ):
        if len(ts) < K:
            raise ValueError(f"{order}: only {len(ts)} triples")
        for a, b, c in ts:
            if a * a + b * b != c * c or a % 2 == 0:
                raise ValueError(f"not a primitive triple with odd first leg: {a, b, c}")
        t = np.array(ts[:K], dtype=object)
        a, b, c = (np.array([int(x) % N for x in t[:, j]]) for j in range(3))
        lo = np.array([min(x, y) % N for x, y, _ in ts[:K]])
        hi = np.array([max(x, y) % N for x, y, _ in ts[:K]])
        vals = {
            "odd leg": a,
            "even leg": b,
            "hypotenuse": c,
            "smaller leg": lo,
            "larger leg": hi,
            "odd, even, hypotenuse in turn": np.stack([a, b, c], axis=1).ravel()[:K],
            "smaller, larger, hypotenuse in turn": np.stack([lo, hi, c], axis=1).ravel()[:K],
        }
        for v, k in vals.items():
            out[f"{order}, {v}"] = k.astype(np.int64)
    return out


def work(job: tuple[str, np.ndarray]) -> list[tuple]:
    """Search one key on every head and its permuted copy and return the real and null rows."""
    name, k = job
    out = []
    for i, c, cn in d2.CIPHERS:
        real, desc = e4.search(c, k, d2.MODEL)
        null, _ = e4.search(cn, k, d2.MODEL)
        out.append((real, null, name, i, desc))
    return out


def main() -> None:
    """Run the two controls and, at the real stage, search every tree stream on every head."""
    stage = os.environ["STAGE"]
    print(f"first level: {children((3, 4, 5))}", flush=True)
    ks = streams()
    print(f"streams {len(ks)}; length {K}", flush=True)
    held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
    for name, off in (("breadth-first, hypotenuse", 40), ("depth-first cap 10, odd, even, hypotenuse in turn", 40000)):
        k = ks[name]
        ct = k1.encipher(plain=d2.plain[3][: d2.HEAD], k=k, off=off)
        sc, desc = e4.search(ct, k, held)
        print(f"control {name} at offset {off}: {sc:.3f} ({desc[:24]}); hit {sc >= d2.HIT}", flush=True)
    if stage != "real":
        return
    rules_clean("569")
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(work, list(ks.items())) for r in rs]
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(f"searches {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}, hits {(real >= d2.HIT).sum()}")
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"  {r[0]:.3f} (null {r[1]:.3f}) seg {r[3]} {r[2]} {r[4]}", flush=True)


if __name__ == "__main__":
    main()
