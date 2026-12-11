"""Round #529: which unit of the solved plaintext 3301 wrote to prime Gematria sums: word, clause, sentence, line, page
or segment. Each kind's prime share is set against length-keeping shuffles of the solved runes; plants force a
quarter of units prime. Stages: plants, real.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.prime_numerology.prime_constraint_unit
"""

import os

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.statistics.doublet_avoidance_rules import doublets_at_prime_sums as r368
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

SHUFFLES, PLANTS, FORCE = 10_000, 10, 0.25
KINDS = ("word", "clause", "sentence", "line", "page", "segment")
LEVEL = 0.01 / len(KINDS)
GP = np.array(lp.primes(lp.N))
SIEVE = r368._S


def solved() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The solved plaintext as one stream, and each rune's unit number per kind, numbered across segments."""
    flat, unit, base = [], {k: [] for k in KINDS}, dict.fromkeys(KINDS, 0)
    for n, i in enumerate(lp.SOLVED_PLAIN):
        runes, seen = r368.units(r368.TEXTS[i])
        plain = [r for w in lp.plain_segments()[n] for r in w]
        if len(plain) != len(runes):
            raise SystemExit(f"segment {i}: {len(plain)} plaintext runes against {len(runes)} cipher runes")
        flat += plain
        for k in KINDS:
            unit[k] += [u + base[k] for u in seen[k]]
            base[k] = unit[k][-1] + 1
    return np.array(flat, dtype=np.int64), {k: np.array(v) for k, v in unit.items()}


def starts(u: np.ndarray) -> np.ndarray:
    """Return the start index of each unit."""
    return np.flatnonzero(np.r_[True, u[1:] != u[:-1]])


def share(flat: np.ndarray, at: np.ndarray, keep: np.ndarray) -> float:
    """Return the share of prime Gematria sums over the kept units."""
    return float(SIEVE[np.add.reduceat(GP[flat], at)][keep].mean())


def test(flat: np.ndarray, at: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """Real share, shuffled mean and one-sided p over units of two runes or more."""
    keep = np.diff(np.r_[at, len(flat)]) >= 2
    real = share(flat, at, keep)
    null = np.array([share(rng.permutation(flat), at, keep) for _ in range(SHUFFLES)])
    return real, float(null.mean()), float((np.sum(null >= real) + 1) / (SHUFFLES + 1))


def forced(flat: np.ndarray, at: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Shuffled runes with a quarter of units made prime by redrawing their last rune where one rune can."""
    out = rng.permutation(flat)
    ends = np.r_[at[1:], len(out)] - 1
    for lo, hi in zip(at, ends, strict=True):
        if hi > lo and rng.random() < FORCE:
            rest = int(GP[out[lo:hi]].sum())
            ok = [r for r in range(lp.N) if SIEVE[rest + GP[r]]]
            if ok:
                out[hi] = ok[int(rng.integers(len(ok)))]
    return out


def main() -> None:
    """Run the STAGE env stage: plants or real."""
    stage = os.environ["STAGE"]
    rng = np.random.default_rng(5290)
    flat, unit = solved()
    print(f"{len(flat)} solved runes; units per kind", {k: len(starts(u)) for k, u in unit.items()}, flush=True)
    if stage == "plants":
        for k in KINDS:
            at = starts(unit[k])
            hits = sum(test(forced(flat, at, rng), at, rng)[2] < LEVEL for _ in range(PLANTS))
            print(f"plants {k}: {hits}/{PLANTS} under p {LEVEL:.4f}", flush=True)
        return
    rules_clean("529")
    for k in KINDS:
        real, null, pv = test(flat, starts(unit[k]), rng)
        print(f"{k}: prime share {real:.3f}, shuffled {null:.3f}, p {pv:.5f}", flush=True)


if __name__ == "__main__":
    main()
