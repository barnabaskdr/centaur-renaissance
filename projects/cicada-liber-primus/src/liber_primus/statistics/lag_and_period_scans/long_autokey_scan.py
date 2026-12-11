"""Round #222: per segment, coincidences of c_i -/+ c_(i-L) at lags 1-3,000 and against the same line and column on the
previous page, as a max z against 200 difference-permuted copies, family-wise; ten autokey plants gate it.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.lag_and_period_scans.long_autokey_scan
"""

import sys
import time

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

LAGS, COPIES, LEVEL, PLANTS, GATE, SHORT = 3000, 200, 0.01, 10, 8, 200


def layout() -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Return, per unsolved segment, its runes and each rune's partner index on the previous page (-1 for none)."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    body = text[text.index("\n\n", text.index("Page")) :].split("$")
    out = {}
    for i in lp.UNSOLVED:
        runes, place, page, line, col = [], {}, 0, 0, 0
        for ch in body[i]:
            if ch in lp.IDX:
                place[(page, line, col)] = len(runes)
                runes.append(lp.IDX[ch])
                col += 1
            elif ch == "/":
                line, col = line + 1, 0
            elif ch == "%":
                page, line, col = page + 1, 0, 0
        partner = np.full(len(runes), -1)
        for (pg, ln, cl), j in place.items():
            partner[j] = place.get((pg - 1, ln, cl), -1)
        out[i] = (np.array(runes), partner)
    return out


def _z(d: np.ndarray) -> float:
    f = np.bincount(d, minlength=lp.N)
    pairs = len(d) * (len(d) - 1) / 2
    return float((f @ (f - 1) / 2 - pairs / lp.N) / np.sqrt(pairs / lp.N))


def zmax(c: np.ndarray, *, partner: np.ndarray) -> tuple[float, str]:
    """Return the largest coincidence z over lags and the previous page partner."""
    best = (-99.0, "")
    for sign in (1, -1):
        for lag in range(1, min(LAGS, len(c) - 100) + 1):
            z = _z(d=(c[lag:] - sign * c[:-lag]) % lp.N)
            if z > best[0]:
                best = (z, f"lag {lag} sign {sign:+d}")
        has = partner >= 0
        if has.sum() > 50:
            z = _z(d=(c[has] - sign * c[partner[has]]) % lp.N)
            if z > best[0]:
                best = (z, f"page-aligned sign {sign:+d} ({int(has.sum())} pairs)")
    return best


def pvalue(c: np.ndarray, partner: np.ndarray, rng: np.random.Generator) -> tuple[float, float, str]:
    """Return the real z, its p against difference-permuted copies and its location."""
    real, where = zmax(c=c, partner=partner)
    null = np.array([zmax(c=np.array(dshuffle(c, rng=rng)), partner=partner)[0] for _ in range(COPIES)])
    return real, float((null >= real).mean()), where


def main() -> None:
    """Test each segment and gate with ten autokey plants."""
    rng = np.random.default_rng(222)
    t = time.time()
    segs = layout()
    line = LEVEL / len(segs)
    print(f"python {sys.version.split()[0]}; segments { {i: len(c) for i, (c, _) in segs.items()} }; line {line:.5f}")
    plain = np.array([r for ws in lp.plain_segments() for w in ws for r in w])
    found = 0
    for j in range(PLANTS):
        i = int(rng.choice([i for i, (c, _) in segs.items() if len(c) > 2100]))
        n, lag = len(segs[i][0]), int(rng.integers(50, 2001))
        p = np.resize(plain, n)
        c = rng.integers(lp.N, size=n)
        for k in range(lag, n):
            c[k] = (p[k] + c[k - lag]) % lp.N
        z, pv, where = pvalue(c=c, partner=segs[i][1], rng=rng)
        found += pv < line
        print(f"   plant {j}: segment {i} length {n}, lag {lag}; max z {z:.2f} at {where}; p {pv:.4f}", flush=True)
    gate = found >= GATE
    print(f"plants found {found} of {PLANTS}; gate {gate}", flush=True)
    hits = 0
    for i, (c, partner) in segs.items():
        if len(c) < SHORT:
            print(f"segment {i}: length {len(c)}, too short to scan; counted in the family-wise line")
            continue
        z, pv, where = pvalue(c=c, partner=partner, rng=rng)
        hits += pv < line
        print(f"segment {i}: length {len(c)}; max z {z:.2f} at {where}; p {pv:.4f}; hit {pv < line}", flush=True)
    print(f"{'void' if not gate else f'hits {hits} of {len(segs)}'} at p < {line:.5f}; {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
