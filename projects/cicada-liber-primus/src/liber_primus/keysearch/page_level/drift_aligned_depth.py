"""Round #274: one key stream reused between two segments under the skip rule, found by local alignment of c_A -/+ c_B
zeros with a drift move per skip, over all pairs of the long unsolved segments beside permuted nulls, with a plant.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.page_level.drift_aligned_depth
"""

import math
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

MATCH, MISS, GAP = math.log2(0.066 / 0.0345), math.log2(0.934 / 0.9655), math.log2(36)
REPS, Q, SLICE = 50, 0.99, 1500


def align(a: np.ndarray, *, b: np.ndarray, sign: int) -> float:
    """Return the best local-alignment score of the zeros of a minus signed b, with a gap per skip."""
    prev, best, j = np.zeros(len(b) + 1), 0.0, np.arange(len(b) + 1)
    for x in a:
        s = np.where((x - sign * b) % lp.N == 0, MATCH, MISS)
        v = np.maximum(0.0, np.maximum(np.r_[0.0, prev[:-1] + s], prev - GAP))
        row = np.maximum.accumulate(v + GAP * j) - GAP * j
        best, prev = max(best, float(row.max())), row
    return best


def _work(item: tuple[list[np.ndarray], int]) -> list[float]:
    segs, seed = item
    rng = np.random.default_rng(max(seed, 0))
    pool = segs if seed < 0 else [np.array(dshuffle(s, rng=rng)) for s in segs]
    out = []
    for x in range(len(segs)):
        for y in range(x + 1, len(segs)):
            out += [align(a=segs[x], b=pool[y], sign=sign) for sign in (1, -1)]
    return out


def main() -> None:
    """Plant a reused key, then align every pair of unsolved segments beside permuted nulls and report."""
    rng = np.random.default_rng(274)
    ids = [i for i in lp.UNSOLVED if sum(map(len, lp.segments()[i][0])) >= 200]
    segs = [np.array([r for w in lp.segments()[i][0] for r in w]) for i in ids]
    text = next(iter(k1.raw_texts().values()))
    g = [r for w in re.findall(r"[A-Z]+", text.upper()) for r in runes(w)]
    key = rng.integers(0, lp.N, size=4 * SLICE)
    pa = np.array(k1.encipher(plain=g[:SLICE], k=key, off=0))
    pb = np.array(k1.encipher(plain=g[5 * SLICE : 6 * SLICE], k=key, off=200))
    ctrl = align(a=pa, b=pb, sign=1)
    print(f"python {sys.version.split()[0]}; segments {[len(s) for s in segs]}; control {ctrl:.1f}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        res = list(pool.map(_work, [(segs, -1)] + [(segs, 274_000 + r) for r in range(REPS)]))
    real, nulls = np.array(res[0]), np.array([max(r) for r in res[1:]])
    line = float(np.quantile(nulls, Q))
    pairs = [
        (ids[x], ids[y], f)
        for x in range(len(segs))
        for y in range(x + 1, len(segs))
        for f in ("c_A - c_B", "c_A + c_B")
    ]
    print(
        f"#274 drifting depth ({len(real)} pair-forms, {REPS} null replicates): control {ctrl:.1f} (passes {ctrl > line});"
        f" real max {real.max():.1f}, null line {line:.1f} (null max {nulls.max():.1f}); above {real.max() > line}"
    )
    for k in np.argsort(-real)[:5]:
        print(f"   {real[k]:.1f} segments {pairs[k][0]} and {pairs[k][1]}, {pairs[k][2]}")


if __name__ == "__main__":
    main()
