"""Round #214: each unsolved segment alone, the column IoC at periods 2-100 and the coincidence rate at lags 2-1,000 as
z-scores from its own frequencies; the maximum against 1,000 difference-permuted copies, family-wise over the
segments. Ten periodic-key plants gate the scan; ten more under the skip rule are reported.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.lag_and_period_scans.segment_period_scan
"""

import sys
import time

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

PERIODS, LAGS, COPIES, LEVEL, PLANTS, GATE = 100, 1000, 1000, 0.01, 10, 8


def coincidences(s: np.ndarray) -> np.ndarray:
    """Return C[L], the number of i with s[i] = s[i + L], for every lag L below len(s)."""
    n = len(s)
    size = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(np.eye(lp.N)[s].T, n=size, axis=1)
    return np.rint(np.fft.irfft(f * f.conj(), n=size, axis=1)[:, :n].sum(axis=0)).astype(np.int64)


def statistic(s: np.ndarray) -> tuple[float, str]:
    """Return the largest period or lag z of a segment with its location."""
    n = len(s)
    c = coincidences(s=s)
    freq = np.bincount(s, minlength=lp.N) / n
    p0 = float((freq**2).sum())
    lags = np.arange(2, min(LAGS, n - 50) + 1)
    pairs = n - lags
    zl = (c[lags] - pairs * p0) / np.sqrt(pairs * p0 * (1 - p0))
    periods = np.arange(2, min(PERIODS, n // 4) + 1)
    w = np.array([c[p::p].sum() for p in periods])
    t = np.array([(n - np.arange(p, n, p)).sum() for p in periods])
    zp = (w - t * p0) / np.sqrt(t * p0 * (1 - p0))
    if zl.max() >= zp.max():
        return float(zl.max()), f"lag {int(lags[zl.argmax()])}"
    return float(zp.max()), f"period {int(periods[zp.argmax()])}"


def pvalue(s: np.ndarray, rng: np.random.Generator) -> tuple[float, float, str]:
    """Return the real statistic, its p against difference-permuted copies and its location."""
    real, where = statistic(s=s)
    null = np.array([statistic(s=np.array(dshuffle(s, rng=rng)))[0] for _ in range(COPIES)])
    return real, float((null >= real).mean()), where


def main() -> None:
    """Scan each segment, gated by ten periodic-key plants and ten skip-rule plants."""
    rng = np.random.default_rng(214)
    t = time.time()
    segs = {i: np.array([r for w in lp.segments()[i][0] for r in w]) for i in lp.UNSOLVED}
    print(f"python {sys.version.split()[0]}; segments { {i: len(s) for i, s in segs.items()} }; copies {COPIES}")
    plain = np.array([r for ws in lp.plain_segments() for w in ws for r in w])
    found = {"plain": 0, "skip": 0}
    for kind in found:
        for j in range(PLANTS):
            n = len(segs[int(rng.choice([i for i, s in segs.items() if len(s) > 500]))])
            period = int(rng.integers(20, 101))
            key = rng.integers(lp.N, size=period)
            p = np.resize(plain, n)
            c = (
                (p + key[np.arange(n) % period]) % lp.N
                if kind == "plain"
                else np.array(k1.encipher(plain=list(p), k=key, off=0))
            )
            z, pv, where = pvalue(s=c, rng=rng)
            found[kind] += pv < LEVEL
            print(f"   plant {kind} {j}: length {n}, period {period}; max z {z:.2f} at {where}; p {pv:.4f}", flush=True)
    gate = found["plain"] >= GATE
    print(f"plants found: plain {found['plain']} of {PLANTS}, skip rule {found['skip']} of {PLANTS}; gate {gate}")
    line = LEVEL / len(segs)
    hits = 0
    for i, s in segs.items():
        if len(s) < 200:
            print(f"segment {i}: length {len(s)}, too short to scan; counted in the family-wise line")
            continue
        z, pv, where = pvalue(s=s, rng=rng)
        hits += pv < line
        print(f"segment {i}: length {len(s)}; max z {z:.2f} at {where}; p {pv:.4f}; hit {pv < line}", flush=True)
    print(f"{'void' if not gate else f'hits {hits} of {len(segs)}'} at p < {line:.5f}; {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
