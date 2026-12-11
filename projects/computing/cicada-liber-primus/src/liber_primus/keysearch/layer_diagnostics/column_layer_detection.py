"""Roadmap #174: can a column test see a periodic key layer? A layer shifts each key-index column's rune histogram by a
constant. The test is the period-P column table's heterogeneity chi-square against position-shuffled copies; its
power is measured on held-text plants with FIRFUMFERENFE and DIVINITY layers, then applied to the unsolved segments.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.layer_diagnostics.column_layer_detection
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

from liber_primus.bounds.other_ciphers import primitive_compositions as e1
from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.layer_search import tied_phase_layer as r154
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

LAYERS = {"FIRFUMFERENFE": 13, "DIVINITY": 8}
SHUFFLES, PLANTS, ALPHA = 1_000, 200, 0.05
LENGTH = 1_232


def chi2(c: np.ndarray, period: int) -> float:
    """Return the heterogeneity chi-square of the period-P column table of a cipher."""
    t = np.zeros((period, lp.N))
    np.add.at(t, (np.arange(len(c)) % period, c), 1)
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    ok = e > 0
    return float(((t - e)[ok] ** 2 / e[ok]).sum())


def pvalue(c: np.ndarray, period: int, seed: int) -> float:
    """Return the permutation p-value of the column chi-square against shuffled copies."""
    rng, real = np.random.default_rng(seed), chi2(c=c, period=period)
    return (1 + sum(chi2(c=rng.permutation(c), period=period) >= real for _ in range(SHUFFLES))) / (1 + SHUFFLES)


@cache
def _streams() -> dict[str, np.ndarray]:
    return r154.forward()


def plant(seed: int, n: int, layer: str | None) -> np.ndarray:
    """Return n runes of one held text's runes plus another held stream, a layer and the skip rule, F left out."""
    rng = np.random.default_rng((174, seed))
    st = _streams()
    texts = [k for name, k in st.items() if name.endswith(" :: rune") and len(k) > 4 * n]
    keys = [k for k in st.values() if len(k) > 4 * n]
    p, k = texts[rng.integers(len(texts))], keys[rng.integers(len(keys))].astype(np.int64)
    p = p[(a := int(rng.integers(len(p) - n))) : a + n].astype(np.int64)
    lay = e1.key_array(name=layer, n=len(layer)) if layer else np.zeros(1, dtype=np.int64)
    j, out = int(rng.integers(len(k) - 3 * n)), []
    for r in p:
        x = (r + k[j] + lay[j % len(lay)]) % lp.N
        while out and x == out[-1] and rng.random() < ws.SKIP_Q:
            j += 1
            x = (r + k[j] + lay[j % len(lay)]) % lp.N
        out.append(x)
        j += 1
    return np.array(out)


def _plant_p(item: tuple[int, int, str | None, int]) -> float:
    seed, n, layer, period = item
    return pvalue(c=plant(seed=seed, n=n, layer=layer), period=period, seed=seed)


def main() -> None:
    """Measure the test power on layered plants, then apply it to each unsolved segment."""
    segs = lp.segments()
    real = {i: r100.whole(words=segs[i][0])[0] for i in lp.UNSOLVED}
    real = {i: c[c != lp.F] for i, c in real.items() if len(c) >= r91.HEAD}
    tests = len(real) * len(LAYERS)
    cut = ALPHA / tests
    print(f"python {sys.version.split()[0]}; segments {[len(c) for c in real.values()]}; per-test alpha {cut:.5f}")
    with ProcessPoolExecutor(max_workers=6) as pool:
        for period in sorted(set(LAYERS.values())):
            for layer in [None, *[name for name, p in LAYERS.items() if p == period]]:
                items = [(s, LENGTH, layer, period) for s in range(PLANTS)]
                ps = np.array(list(pool.map(_plant_p, items, chunksize=8)))
                print(
                    f"   period {period}, layer {layer}: {PLANTS} plants of {LENGTH} runes; rejected at the cut "
                    f"{(ps <= cut).mean():.3f}, at 0.05 {(ps <= ALPHA).mean():.3f}; median p {np.median(ps):.3f}",
                    flush=True,
                )
        for i, c in real.items():
            row = [f"period {p}: p {pvalue(c=c, period=p, seed=i):.4f}" for p in sorted(set(LAYERS.values()))]
            print(f"   segment {i} ({len(c)} runes): " + "; ".join(row), flush=True)


if __name__ == "__main__":
    main()
