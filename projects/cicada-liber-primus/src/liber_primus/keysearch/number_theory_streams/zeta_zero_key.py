"""Round #449: k_n = floor(10^d γ_n) mod 29, γ_n the imaginary parts of the zeta zeros, computed here by Euler-
Maclaurin on Z(t) in double precision, counted against θ(t)/π + 1, read through #442's search. A second truncation
bounds the error, which fixes the largest d.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.number_theory_streams.zeta_zero_key
"""

import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from math import comb, factorial

import numpy as np
from numba import njit

from liber_primus.core import gematria as lp
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import SIZE, search
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN

TOP_T, STEP, CHUNKS, TERMS = 5720.0, 0.04, 64, 16


def bernoulli(m: int) -> np.ndarray:
    """B_2k / (2k)! for k from 1 to m."""
    b = [Fraction(1)]
    for n in range(1, 2 * m + 1):
        b.append(Fraction(-sum(comb(n + 1, r) * b[r] for r in range(n)), n + 1))
    return np.array([float(b[2 * k] / factorial(2 * k)) for k in range(1, m + 1)])


COEF = bernoulli(TERMS)


@njit(cache=True)
def theta(t):
    """Im ln Γ(1/4 + it/2) − (t/2) ln π, Stirling after shifting z up by 8."""
    z = complex(0.25, t / 2)
    shift = 0.0
    for j in range(8):
        shift += np.angle(z + j)
    w = z + 8
    v = (w - 0.5) * np.log(w) - w + 0.5 * np.log(2 * np.pi)
    v += 1 / (12 * w) - 1 / (360 * w**3) + 1 / (1260 * w**5) - 1 / (1680 * w**7)
    return v.imag - shift - t / 2 * np.log(np.pi)


@njit(cache=True)
def zee(t, factor, coef, logs):
    """Z(t), the sum to N = factor·t + 20 and the Bernoulli tail."""
    s, n = complex(0.5, t), int(factor * t) + 20
    total = 0j
    for m in range(1, n):
        total += np.exp(-s * logs[m])
    big = np.exp(-s * logs[n])
    total += big * n / (s - 1) + big / 2
    term = s * big / n
    for k in range(len(coef)):
        total += coef[k] * term
        term *= (s + 2 * k + 1) * (s + 2 * k + 2) / n**2
    return (np.exp(1j * theta(t)) * total).real


@njit(cache=True)
def chunk(a, b, step, factor, coef, logs):
    """Return the zeros of Z(t) in [a, b] by sign changes at a step, refined by bisection and secant."""
    out, x, fx = [], a, zee(a, factor=factor, coef=coef, logs=logs)
    while x < b:
        y = min(x + step, b)
        fy = zee(y, factor=factor, coef=coef, logs=logs)
        if fx * fy < 0:
            lo, hi, flo, fhi = x, y, fx, fy
            for _ in range(60):
                mid = hi - fhi * (hi - lo) / (fhi - flo) if _ % 2 else (lo + hi) / 2
                fm = zee(mid, factor=factor, coef=coef, logs=logs)
                if flo * fm <= 0:
                    hi, fhi = mid, fm
                else:
                    lo, flo = mid, fm
                if hi - lo < 1e-12:
                    break
            out.append((lo + hi) / 2)
        x, fx = y, fy
    return np.array(out)


def _chunk(item: tuple) -> np.ndarray:
    a, b, factor = item
    logs = np.log(np.maximum(1, np.arange(int(factor * TOP_T) + 40, dtype=float)))
    return chunk(a, b, STEP, factor, COEF, logs)


def zeros(pool: ProcessPoolExecutor, factor: float) -> np.ndarray:
    """Return all zeros up to the top height, computed in parallel chunks."""
    edges = np.linspace(10.0, TOP_T, CHUNKS + 1)
    jobs = [(float(a), float(b), factor) for a, b in itertools.pairwise(edges)]
    return np.concatenate(list(pool.map(_chunk, jobs)))


def streams(gamma: np.ndarray, top: int) -> dict[str, np.ndarray]:
    """Return the key streams floor(10^d γ_n) mod 29 for d up to the given top."""
    out = {}
    for d in range(top + 1):
        out[f"10^{d}"] = np.array([int(g * 10**d) % lp.N for g in gamma[:SIZE].tolist()], dtype=np.int64)
    return out


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Compute the zeros twice, check counts and error, run controls, then search every head."""
    with ProcessPoolExecutor(max_workers=8) as pool:
        g = zeros(pool, 0.5)
        h = zeros(pool, 0.8)
        n = len(g)
        last = float(g[-1])
        print(f"python {sys.version.split()[0]}; zeros {n}, {len(h)}; last {last:.6f}", flush=True)
        print(f"count check θ(T)/π + 1 at {last + 0.01:.3f}: {theta(last + 0.01) / np.pi + 1:.3f}", flush=True)
        print(f"γ_1 {g[0]:.12f}, γ_2 {g[1]:.12f}, γ_1000 {g[999]:.10f}, γ_5000 {g[4999]:.10f}", flush=True)
        worst = float(np.abs(g[: min(n, len(h))] - h[: min(n, len(h))]).max())
        print(f"largest gap between the truncations {worst:.3e}", flush=True)
        top = min(9, int(np.floor(-np.log10(worst))) - 1)
        ks = streams(g, top)
        print(f"digits to {top}; ioc {[round(lp.ioc(k), 3) for k in ks.values()]}", flush=True)
        rng = np.random.default_rng(449)
        best = -99.0
        for name in list(ks)[:: max(1, top // 2)]:
            k, runs = ks[name], []
            for _ in range(10):
                s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
                plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=k[off:], off=0)
                runs.append(search(c=plant, keys={name: k}, model=HELD)[f"{name}, sign +1"][0])
            best = max(best, *runs)
            print(f"controls {name}: {sorted(round(r, 3) for r in runs)}", flush=True)
        if os.environ.get("CONTROLS_ONLY"):
            return
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    k1.report(label=f"#449 zeta zeros ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
