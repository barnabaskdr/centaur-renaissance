"""Round #233: the share of the unsolved ciphertext's clauses, sentences and lines whose Gematria sum is prime, against
10,000 rune shuffles keeping unit lengths; ten plants per unit kind, a quarter of units forced prime by their last
rune, gate the test.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.prime_numerology.cipher_unit_prime_sums
"""

import re
import sys

import numpy as np

from liber_primus.core import gematria as lp

SHUFFLES, LEVEL, PLANTS, GATE, FORCE = 10_000, 0.01 / 3, 10, 8, 0.25
BREAKS = {"clauses": r"[.,;:$]", "sentences": r"[.$]", "lines": r"[/%$]"}
GP = np.array(lp.primes(lp.N))
SIEVE = np.ones(1_000_000, dtype=bool)
SIEVE[:2] = False
for _q in range(2, 1000):
    if SIEVE[_q]:
        SIEVE[_q * _q :: _q] = False


def units(kind: str) -> list[np.ndarray]:
    """Split the unsolved ciphertext into clauses, sentences or lines of runes."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    segs = text[text.index("\n\n", text.index("Page")) :].split("$")[:-1]
    out = []
    for i in lp.UNSOLVED:
        for part in re.split(BREAKS[kind], segs[i] + "$"):
            r = np.array([lp.IDX[c] for c in part if c in lp.IDX], dtype=np.int64)
            if len(r) >= 2:
                out.append(r)
    return out


def share(flat: np.ndarray, starts: np.ndarray) -> float:
    """Return the share of units whose Gematria sum is prime."""
    return float(SIEVE[np.add.reduceat(GP[flat], starts)].mean())


def pvalue(flat: np.ndarray, starts: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Return the real share and its p against rune shuffles that keep unit lengths."""
    real = share(flat=flat, starts=starts)
    null = np.array([share(flat=rng.permutation(flat), starts=starts) for _ in range(SHUFFLES)])
    return real, float((null >= real).mean())


def plant(flat: np.ndarray, starts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Shuffle the runes and force a quarter of units prime by their last rune."""
    out = rng.permutation(flat)
    ends = np.r_[starts[1:], len(out)] - 1
    for a, e in zip(starts, ends, strict=True):
        if rng.random() < FORCE:
            rest = int(GP[out[a:e]].sum())
            ok = [v for v in range(lp.N) if SIEVE[rest + GP[v]]]
            if ok:
                out[e] = min(ok, key=lambda v: abs(v - int(out[e])))
    return out


def main() -> None:
    """Test each unit kind and gate with ten plants per kind."""
    rng = np.random.default_rng(233)
    print(f"python {sys.version.split()[0]}; shuffles {SHUFFLES}; line p < {LEVEL:.5f}", flush=True)
    for kind in BREAKS:
        us = units(kind=kind)
        flat = np.concatenate(us)
        starts = np.r_[0, np.cumsum([len(u) for u in us])[:-1]]
        found = 0
        for _ in range(PLANTS):
            _, p = pvalue(flat=plant(flat=flat, starts=starts, rng=rng), starts=starts, rng=rng)
            found += p < LEVEL
        real, p = pvalue(flat=flat, starts=starts, rng=rng)
        gate = found >= GATE
        print(
            f"{kind}: units {len(us)}, runes {len(flat)}; plants found {found} of {PLANTS}, gate {gate}; "
            f"prime share {real:.3f}, p {p:.4f}; {'void' if not gate else f'departs {p < LEVEL}'}",
            flush=True,
        )


if __name__ == "__main__":
    main()
