"""Round #435: ciphertext feedback c_i = p_i + s·c_(i−l_j), l cycling up to eight primes or φ(p) in each order, or read
from the prime stream reduced to a lag. Skip: a would-be doublet advances j. Trigram beam on the eight heads;
whole-segment IoC of the inverse for the skipless forms.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.autokey_feedback.ciphertext_lag_feedback
"""

import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

PRIMES = (2, 3, 5, 7, 11, 13, 17, 19)
PHIS = (1, 2, 4, 6, 10, 12, 16, 18)
MODS = (29, 60)
N, SKIP, BEAM = lp.N, 0.81, 4


def cycles(values: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Every ordered selection as flat lags and start offsets; each rotation is its own entry, so phase 0 only."""
    rows = [t for k in range(1, 9) for t in itertools.permutations(values, k)]
    starts = np.r_[0, np.cumsum([len(t) for t in rows])]
    return np.array([x for t in rows for x in t], dtype=np.int64), starts


@njit(cache=True)
def beam(c, lags, s, e, off, sign, lt, lu):
    """Score the head from position max(lags) on; a skip at i needs the current lag to give a doublet."""
    k, top = e - s, 0
    for x in range(s, e):
        top = max(top, lags[x])
    sc, jj, a, b = np.full(BEAM, -1e18), np.zeros(BEAM, np.int64), np.full(BEAM, -1), np.full(BEAM, -1)
    sc[0], jj[0] = 0.0, off
    live = 1
    ns, nj, na, nb = (
        np.zeros(2 * BEAM),
        np.zeros(2 * BEAM, np.int64),
        np.zeros(2 * BEAM, np.int64),
        np.zeros(2 * BEAM, np.int64),
    )
    n = len(c)
    for i in range(top, n):
        m = 0
        for t in range(live):
            j = jj[t]
            ci = c[i]
            r = (ci - sign * c[i - lags[s + j % k]]) % N
            ns[m] = sc[t] + (lt[a[t], b[t], r] if a[t] >= 0 else lu[r])
            nj[m], na[m], nb[m] = j + 1, b[t], r
            m += 1
            if ci != c[i - 1]:
                q = (ci - sign * c[i - lags[s + (j + 1) % k]]) % N
                if (q + sign * c[i - lags[s + j % k]]) % N == c[i - 1]:
                    ns[m] = sc[t] + (lt[a[t], b[t], q] if a[t] >= 0 else lu[q])
                    nj[m], na[m], nb[m] = j + 2, b[t], q
                    m += 1
        order = np.argsort(-ns[:m])[:BEAM]
        live = len(order)
        for t in range(live):
            o = order[t]
            sc[t], jj[t], a[t], b[t] = ns[o], nj[o], na[o], nb[o]
    return sc[0] / (n - top)


@njit(cache=True)
def cycle_best(c, lags, starts, sign, lt, lu):
    """Return the best beam score over the cycle starts of a lag family."""
    best, at = -1e18, 0
    for f in range(len(starts) - 1):
        v = beam(c, lags, starts[f], starts[f + 1], 0, sign, lt, lu)
        if v > best:
            best, at = v, f
    return best, at


@njit(cache=True)
def stream_best(c, lags, offsets, sign, lt, lu):
    """Return the best beam score over the offsets of a lag stream."""
    best, at = -1e18, 0
    for off in range(offsets):
        v = beam(c, lags, off, off + 400, 0, sign, lt, lu)
        if v > best:
            best, at = v, off
    return best, at


@njit(cache=True)
def ioc_of(c, lags, s, e, off, sign):
    """Return the IoC of the inverse of the lag feedback over one cycle."""
    k, top = e - s, 0
    for x in range(s, e):
        top = max(top, lags[x])
    f = np.zeros(N, np.int64)
    for i in range(top, len(c)):
        f[(c[i] - sign * c[i - lags[s + (i + off) % k]]) % N] += 1
    m = len(c) - top
    return (f * (f - 1)).sum() / (m * (m - 1)) * N


@njit(cache=True)
def ioc_cycles(c, lags, starts, sign):
    """Return the best inverse IoC over the cycles of a lag family."""
    best = 0.0
    for f in range(len(starts) - 1):
        best = max(best, ioc_of(c, lags=lags, s=starts[f], e=starts[f + 1], off=0, sign=sign))
    return best


@njit(cache=True)
def ioc_stream(c, lags, offsets, sign):
    """Return the best inverse IoC over the offsets of a lag stream."""
    best = 0.0
    for off in range(offsets):
        top = lags[off : off + len(c)].max()
        f = np.zeros(N, np.int64)
        for i in range(top, len(c)):
            f[(c[i] - sign * c[i - lags[off + i]]) % N] += 1
        m = len(c) - top
        best = max(best, (f * (f - 1)).sum() / (m * (m - 1)) * N)
    return best


def streams() -> dict[str, np.ndarray]:
    """Lags to index OFFSETS + the longest segment, past r313's P; numba does not bounds-check."""
    sieve = np.ones(100_000, dtype=bool)
    sieve[:2] = False
    for x in range(2, 317):
        if sieve[x]:
            sieve[x * x :: x] = False
    P = np.flatnonzero(sieve)
    out = {}
    for m in MODS:
        out[f"1 + φ(p_n) mod {m}"] = 1 + (P - 1) % m
        out[f"1 + p_n mod {m}"] = 1 + P % m
    return out


def encipher(plain: list[int], *, lags: np.ndarray, sign: int, redraw: bool, rng: np.random.Generator) -> np.ndarray:
    """Enciphers with random first runes; a would-be doublet is skipped at SKIP's rate, by redrawing or by advancing."""
    top = int(lags[: len(plain) + 40].max()) if len(lags) > 8 else int(lags.max())
    c, j = rng.integers(0, N, top).tolist(), 0
    for p in plain:
        i = len(c)
        r = (p + sign * c[i - lags[j % len(lags)]]) % N
        j += 1
        while r == c[-1] and rng.random() < SKIP:
            if redraw:
                r = int(rng.integers(0, N))
            else:
                r = (p + sign * c[i - lags[j % len(lags)]]) % N
                j += 1
        c.append(int(r))
    return np.array(c, dtype=np.int64)


def _beam_work(item: tuple) -> list[tuple]:
    i, c, cn, fams, strs = item
    c, cn = np.array(c, dtype=np.int64), np.array(cn, dtype=np.int64)
    rows = []
    for name, (lags, starts) in fams.items():
        for sign in (1, -1):
            r, at = cycle_best(c, lags=lags, starts=starts, sign=sign, lt=d2.MODEL.lt, lu=d2.MODEL.lu)
            nl, _ = cycle_best(cn, lags=lags, starts=starts, sign=sign, lt=d2.MODEL.lt, lu=d2.MODEL.lu)
            rows.append((r, nl, f"{name}, sign {sign:+d}", i, tuple(lags[starts[at] : starts[at + 1]].tolist())))
    for name, lags in strs.items():
        for sign in (1, -1):
            r, at = stream_best(c, lags=lags, offsets=OFFSETS, sign=sign, lt=d2.MODEL.lt, lu=d2.MODEL.lu)
            nl, _ = stream_best(cn, lags=lags, offsets=OFFSETS, sign=sign, lt=d2.MODEL.lt, lu=d2.MODEL.lu)
            rows.append((r, nl, f"{name}, sign {sign:+d}", i, f"offset {at}"))
    return rows


def _ioc_work(item: tuple) -> tuple:
    i, c, fams, strs, seed = item
    rng = np.random.default_rng(seed)
    copies = [c] + [np.array(dshuffle(c, rng=rng), dtype=np.int64) for _ in range(3)]
    vals = []
    for x in copies:
        v = 0.0
        for sign in (1, -1):
            v = max(v, *(ioc_cycles(x, lags=a, starts=b, sign=sign) for a, b in fams.values()))
            v = max(v, *(ioc_stream(x, lags=s, offsets=OFFSETS, sign=sign) for s in strs.values()))
        vals.append(float(v))
    return i, len(c), vals


def controls(fams: dict, strs: dict, rng: np.random.Generator) -> float:
    """Plant lag-feedback controls and return the best score the search recovers."""
    best = -99.0
    for name, (lags, starts) in fams.items():
        for t in (3, 8):
            runs = []
            for _ in range(10):
                f = (
                    int(rng.integers(0, len(starts) - 1))
                    if t == 3
                    else int(rng.integers(len(starts) - 1 - 40320, len(starts) - 1))
                )
                cyc = lags[starts[f] : starts[f + 1]]
                s = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD))
                c = encipher(PLAIN[3][s : s + d2.HEAD], lags=cyc, sign=1, redraw=False, rng=rng)
                runs.append(cycle_best(c, lags=cyc, starts=np.array([0, len(cyc)]), sign=1, lt=HELD.lt, lu=HELD.lu)[0])
            best = max(best, *runs)
            print(
                f"controls {name}, {'any' if t == 3 else 'eight'}: {sorted(round(float(r), 3) for r in runs)}",
                flush=True,
            )
    for name, lags in strs.items():
        runs = []
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            c = encipher(PLAIN[3][s : s + d2.HEAD], lags=lags[off:], sign=1, redraw=False, rng=rng)
            runs.append(beam(c, lags[off:], 0, 400, 0, 1, HELD.lt, HELD.lu))
        best = max(best, *runs)
        print(f"controls {name}: {sorted(round(float(r), 3) for r in runs)}", flush=True)
    return best


def ioc_controls(fams: dict, *, rng: np.random.Generator) -> None:
    """Plant skipless lag-feedback controls and report the inverse IoC they reach."""
    for length in (250, 500):
        for name, (lags, starts) in fams.items():
            runs = []
            for _ in range(10):
                f = int(rng.integers(0, len(starts) - 1))
                cyc = lags[starts[f] : starts[f + 1]]
                s = int(rng.integers(0, len(PLAIN[3]) - length))
                c = encipher(PLAIN[3][s : s + length], lags=cyc, sign=1, redraw=True, rng=rng)
                runs.append(float(ioc_of(c, lags=cyc, s=0, e=len(cyc), off=-int(cyc.max()) % len(cyc), sign=1)))
            print(f"ioc controls {name}, {length}: {sorted(round(r, 3) for r in runs)}", flush=True)


def main() -> None:
    """Run the controls, then the beam and inverse IoC searches on the heads and nulls."""
    fams = {"prime lags": cycles(PRIMES), "φ lags": cycles(PHIS)}
    strs = streams()
    forms = sum(len(s) - 1 for _, s in fams.values())
    print(f"python {sys.version.split()[0]}; cycles {forms}; streams {len(strs)}; offsets {OFFSETS}", flush=True)
    rng = np.random.default_rng(435)
    best = controls(fams, strs, rng)
    ioc_controls(fams, rng=rng)
    if os.environ.get("CONTROLS_ONLY"):
        return
    segs = {i: np.array([r for w in lp.segments()[i][0] for r in w], dtype=np.int64) for i, _, _ in d2.CIPHERS}
    with ProcessPoolExecutor(max_workers=8) as pool:
        tab = list(pool.map(_ioc_work, [(i, c, fams, strs, 435 + i) for i, c in segs.items()]))
        rows = [r for part in pool.map(_beam_work, [(i, c, cn, fams, strs) for i, c, cn in d2.CIPHERS]) for r in part]
    for i, n, vals in tab:
        print(f"ioc segment {i} ({n}): real {vals[0]:.3f}, nulls {[round(v, 3) for v in vals[1:]]}")
    k1.report(label=f"#435 cycling-lag feedback ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
