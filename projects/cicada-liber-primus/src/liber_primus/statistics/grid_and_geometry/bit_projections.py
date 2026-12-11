"""Round #262: the unsolved runes read as one bit each through four projections, the frame values at widths 5, 7 and 8
and every phase by chi-square against bit shuffles, with ASCII and letter-index plants.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.grid_and_geometry.bit_projections
"""

import re
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

WIDTHS, SHUFFLES = (5, 7, 8), 200
PRIMES = lp.primes(lp.N)
QR = {(i * i) % lp.N for i in range(1, lp.N)}
TWIN = {p for p in PRIMES if lp.primes(200).count(p - 2) or lp.primes(200).count(p + 2)}
PROJECTIONS = {
    "quadratic residue": [int(i in QR) for i in range(lp.N)],
    "index odd": [i % 2 for i in range(lp.N)],
    "prime 1 mod 4": [int(p % 4 == 1) for p in PRIMES],
    "twin prime": [int(p in TWIN) for p in PRIMES],
}
Q = 1 - 0.01 / (len(PROJECTIONS) * len(WIDTHS))


def frames(bits: np.ndarray, width: int) -> float:
    """Return the best chi-square over phases of the bit stream width-bit frame values."""
    best = 0.0
    for ph in range(width):
        b = bits[ph:]
        b = b[: len(b) // width * width].reshape(-1, width)
        v = np.bincount(b @ (1 << np.arange(width)[::-1]), minlength=1 << width)
        e = v.sum() / len(v)
        best = max(best, float(((v - e) ** 2 / e).sum()))
    return best


def cell(bits: np.ndarray, width: int, rng: np.random.Generator) -> tuple[float, float]:
    """Return the frame statistic and the shuffle null quantile for one projection and width."""
    null = [frames(bits=rng.permutation(bits), width=width) for _ in range(SHUFFLES)]
    return frames(bits=bits, width=width), float(np.quantile(null, Q))


def plant_bits(text: str, *, width: int, n: int) -> np.ndarray:
    """Return n bits of the text as ASCII or letter-index values at the given width."""
    if width == 5:
        vals = [ord(ch) - 65 for ch in re.sub(r"[^A-Z]", "", text.upper())]
    else:
        vals = [ord(ch) for ch in re.sub(r"\s+", " ", text) if ord(ch) < 1 << width]
    bits = [(v >> s) & 1 for v in vals for s in range(width - 1, -1, -1)]
    return np.array(bits[:n], dtype=np.int64)


def main() -> None:
    """Run each projection and width against bit shuffles with ASCII and letter-index plants."""
    rng = np.random.default_rng(262)
    c = np.array([r for i in lp.UNSOLVED for w in lp.segments()[i][0] for r in w])
    print(f"python {sys.version.split()[0]}; runes {len(c)}; cells {len(PROJECTIONS) * len(WIDTHS)}", flush=True)
    text = next(iter(k1.raw_texts().values()))
    proj = np.array(PROJECTIONS["quadratic residue"])
    ok = 0
    for w in WIDTHS:
        bits = plant_bits(text=text, width=w, n=len(c))
        runes_ = [int(rng.choice(np.flatnonzero(proj == b))) for b in bits]
        real, line = cell(bits=proj[runes_], width=w, rng=rng)
        ok += real > line
        print(f"   control width {w}: chi-square {real:.0f} against line {line:.0f}; passes {real > line}", flush=True)
    print(f"controls passing: {ok} of {len(WIDTHS)}", flush=True)
    hits = []
    for name, p in PROJECTIONS.items():
        bits = np.array(p)[c]
        for w in WIDTHS:
            real, line = cell(bits=bits, width=w, rng=rng)
            hits += [(name, w)] if real > line else []
            print(f"#262 {name}, width {w}: bias {bits.mean():.3f}; chi-square {real:.1f} against line {line:.1f}")
    print(f"#262 cells above the line: {hits or 'none'}")


if __name__ == "__main__":
    main()
